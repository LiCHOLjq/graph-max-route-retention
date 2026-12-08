"""Frozen Cora checkpoint: propagate winner changes through ReLU and the projection.

The forward checkpoint uses float32. Given the archived float32 closed-layer
cross-entropy upstream, all VJP accumulation below uses float64. This computes
one backward pass (no parameter update). Requires only numpy and workloads.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from workloads import iter_workloads


def scatter(winners, upstream):
    result=np.zeros_like(upstream, dtype=np.float64)
    np.add.at(result,(winners,np.arange(result.shape[1])),upstream)
    return result


def projection_vjp(g_z, training):
    """Return normalized term matrix transpose times g_z, from original CSR."""
    ptr=training["indptr"]
    col=training["indices"]
    data=training["data"]
    result=np.zeros((training["shape"][1],g_z.shape[1]),dtype=np.float64)
    for i,(a,b) in enumerate(zip(ptr,ptr[1:])):
        result[col[a:b]] += data[a:b,None]*g_z[i]
    return result


def relative(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def classifier(y,head,labels,train):
    logits=y@head
    a=logits[train].copy()
    a-=a.max(axis=1,keepdims=True)
    p=np.exp(a)
    z=p.sum(axis=1,keepdims=True)
    loss=float(np.mean(np.log(z[:,0])-a[np.arange(len(train)),labels[train]]))
    p/=z
    p[np.arange(len(train)),labels[train]]-=1
    grad=np.zeros_like(logits)
    grad[train]=p/len(train)
    return logits,loss,grad


def simulate(case, execution, priority, closed_pool):
    closed=case["closed"]
    x=case["X"]
    n,width=x.shape
    cols=np.arange(width)
    rank=np.argsort(priority)
    pos=np.argsort(execution)
    rows=[np.array(sorted(row,key=lambda v:rank[v])) for row in closed]
    reference=np.empty((n,width),dtype=np.int32)
    current=x.copy()
    physical=np.full_like(reference,-1)
    traced=np.full_like(reference,-1)
    tagged=np.full_like(reference,-1)
    for i in execution:
        row=rows[i]
        reference[i]=row[np.argmax(x[row],axis=0)]
        values=x[row].copy()
        chain=np.broadcast_to(row[:,None],values.shape).copy()
        tags=chain.copy()
        # Independently replay the value-safe plan. Immutable x[row] supplies
        # each mandatory original; this probe measures gradients, not space.
        for j,u in enumerate(row):
            if pos[u]<pos[i] and closed[u]<=closed[i]:
                values[j]=current[u]
                chain[j]=traced[u]
                tags[j]=tagged[u]
        physical_arg=values.argmax(axis=0)
        physical[i]=row[physical_arg]
        traced[i]=chain[physical_arg,cols]
        current[i]=values[physical_arg,cols]
        tagged_arg=np.where(values==current[i],rank[tags],n).argmin(axis=0)
        tagged[i]=tags[tagged_arg,cols]
    assert np.array_equal(current,closed_pool)
    assert np.array_equal(reference,tagged)
    # The head receives the same pooled feature values in every implementation.
    # Recompute rather than assuming its gradient is identical.
    train=case["training"]
    logits,loss,dl=classifier(current,train["head"],train["y"],train["train"])
    target_logits,target_loss,target_dl=classifier(closed_pool,train["head"],train["y"],train["train"])
    assert np.array_equal(logits,target_logits) and loss==target_loss
    delta_head=relative(current.astype(float).T@dl,closed_pool.astype(float).T@target_dl)
    upstream=case["upstream"].astype(float)
    original_act=scatter(reference,upstream)
    original_z=original_act*(x>0)
    original_w=projection_vjp(original_z,train)
    result={}
    for name,winners in (("physical_naive",physical),("traced_naive",traced),("tagged",tagged)):
        actual_act=scatter(winners,upstream)
        actual_z=actual_act*(x>0)
        actual_w=projection_vjp(actual_z,train)
        result[name]={
            "edited_winners":int(np.count_nonzero(winners!=reference)),
            "edited_positive_max_winners":int(np.count_nonzero((winners!=reference)&(closed_pool>0))),
            "edited_winners_nonzero_upstream":int(np.count_nonzero((winners!=reference)&(upstream!=0))),
            "pool_input_grad_relative_l2":relative(actual_act,original_act),
            "pre_relu_grad_relative_l2":relative(actual_z,original_z),
            "projection_W_grad_relative_l2":relative(actual_w,original_w),
            "head_grad_relative_l2":delta_head,
        }
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    case=next(w for w in iter_workloads() if w["mode"]=="trained64")
    x=case["X"]
    t=case["training"]
    y=np.stack([x[list(row)].max(axis=0) for row in case["closed"]])
    logits,loss,dl=classifier(y,t["head"],t["y"],t["train"])
    rebuilt=dl@t["head"].T
    maxdiff=float(np.max(np.abs(rebuilt-case["upstream"])))
    assert np.allclose(rebuilt,case["upstream"],atol=1.e-8,rtol=1.e-4)
    assert np.isclose(loss,float(t["loss"]),atol=1.e-7,rtol=1.e-6)
    runs=[]
    for e in ("id","degree","rcm"):
        for p in ("id","minimax"):
            result=simulate(case,case["orders"][e],case["orders"][p],y)
            runs.append({"execution":e,"priority":p,"modes":result})
    res={
        "case":case["name"],"classification":"closed-neighborhood, frozen Cora 107/ID after 25 original training epochs",
        "method":"Actual dLoss/dY from packed training-label mean cross entropy. Float64 accumulation of routes, ReLU (strict z>0) and normalized sparse input-transpose product. Reconstructs the output head gradient using the same float32 classifier at each pooled matrix. Orders change only the receiving cells' backward destinations. No retraining.",
        "train_count":len(t["train"]),"test_count":len(t["test"]),"train_loss":loss,
        "train_correct":int(np.sum(logits[t["train"]].argmax(axis=1)==t["y"][t["train"]])),
        "test_correct":int(np.sum(logits[t["test"]].argmax(axis=1)==t["y"][t["test"]])),
        "upstream_nonzero_cells":int(np.count_nonzero(case["upstream"])),
        "rebuilt_archived_upstream_max_abs":maxdiff,"runs":runs,
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(res,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"Verified {len(runs)} order pairs on {case['name']}")


if __name__=="__main__":
    main()
