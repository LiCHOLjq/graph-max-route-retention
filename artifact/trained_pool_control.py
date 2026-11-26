"""Paired full-batch graph max-pooling training and direct route replay."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.sparse import csr_matrix
from data import load_graph, load_labels


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SEEDS = (107, 211, 337)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def setup():
    adj, x = load_graph("cora")
    y = load_labels("cora")
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-20)
    train = []
    rng = np.random.default_rng(17019)
    for c in np.unique(y):
        ids = rng.permutation(np.flatnonzero(y == c))
        train.extend(ids[:len(ids)//2])
    train = np.sort(train)
    test = np.setdiff1d(np.arange(len(y)), train)
    assert all(len(row) for row in adj)
    degree = np.array([len(row) for row in adj])
    start = np.r_[0, np.cumsum(degree)[:-1]]
    orders = dict(id=np.arange(len(y)), degree=np.argsort(degree, kind="stable"))
    return adj, csr_matrix(x), y, train, test, np.concatenate(adj), start, orders


def forward(x, w, out_w, source, start, key, order):
    z = x @ w
    acts = np.maximum(z, 0)
    messages = acts[source]
    pooled = np.maximum.reduceat(messages, start, axis=0)
    degree = np.diff(start, append=len(source))
    mask = messages == np.repeat(pooled, degree, axis=0)
    ranks = np.minimum.reduceat(np.where(mask, key[source, None], len(order)), start, axis=0)
    winners = order[ranks]
    return z, pooled, winners, mask, pooled @ out_w


def cross_entropy(logits, labels, train):
    g = np.zeros_like(logits)
    a = logits[train].copy()
    a -= a.max(axis=1, keepdims=True)
    exp = np.exp(a)
    denom = exp.sum(axis=1, keepdims=True)
    p = exp / denom
    idx = np.arange(len(train))
    loss = (np.log(denom[:, 0])-a[idx, labels[train]]).mean()
    p[idx, labels[train]] -= 1
    g[train] = p / len(train)
    return float(loss), g


def backprop(x, w_out, logits_grad, z, pool, owners):
    upstream = logits_grad @ w_out.T
    g_act = np.zeros_like(z)
    np.add.at(g_act, (owners, np.arange(z.shape[1])), upstream)
    g_z = g_act * (z > 0)
    return x.T @ g_z, pool.T @ logits_grad, g_act, g_z, upstream


def adam(params, grads, moment, variance, epoch):
    for p, g, m, v in zip(params, grads, moment, variance):
        m *= .9
        m += .1*g
        v *= .999
        v += .001*(g*g)
        p -= .01 * (m / (1 - .9**epoch)) / (np.sqrt(v / (1 - .999**epoch)) + 1.e-8)


def initial(x, labels, seed):
    rng = np.random.default_rng(seed)
    dims = [(x.shape[1], 64), (64, int(labels.max())+1)]
    return [np.asarray(rng.normal(0, np.sqrt(2/a), (a,b)), dtype=np.float32) for a,b in dims]


def fit(data, params, rule, epochs):
    _, x, y, train, _, source, start, orders = data
    params = [p.copy() for p in params]
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    order = orders[rule]
    key = np.argsort(order)
    begin = perf_counter()
    for ep in range(1, epochs+1):
        z, pool, winners, _, logits = forward(x, *params, source, start, key, order)
        _, g = cross_entropy(logits, y, train)
        grad = backprop(x, params[1], g, z, pool, winners)
        adam(params, grad[:2], m, v, ep)
    return params, perf_counter()-begin


def compare_direct(adj, x, params, order):
    z = x @ params[0]
    acts = np.maximum(z, 0)
    rank = np.argsort(order)
    pooled, selected = [], []
    for nb in adj:
        nbr = nb[np.argsort(rank[nb])]
        h = acts[nbr]
        pooled.append(h.max(axis=0))
        selected.append(nbr[h.argmax(axis=0)])
    return np.stack(pooled) @ params[1], np.stack(selected)


def peak(owner, selected=None):
    linear = owner * owner.shape[1] + np.arange(owner.shape[1])
    codes = linear.ravel() if selected is None else linear[selected]
    return int(np.bincount(codes).max(initial=0))


def relative(a, b):
    base = np.linalg.norm(a.astype(float))
    return float(np.linalg.norm(a.astype(float)-b) / base) if base else None


def diagnose(data, seed, final_id):
    adj, x, y, train, _, src, start, orders = data
    params = initial(x, y, seed)
    mom, var = [[np.zeros_like(p) for p in params] for _ in range(2)]
    history = []
    oldmask = oldties = None
    for epoch in range(1, 26):
        z,pool,ids,mask,logits = forward(x, *params, src, start, orders["id"], orders["id"])
        degree = orders["degree"]
        _,pool_d,deg,_,log_d = forward(x, *params, src, start, np.argsort(degree), degree)
        assert np.array_equal(pool,pool_d) and np.array_equal(logits,log_d)
        if epoch in (1, 25):
            for name,w in (("id",ids),("degree",deg)):
                direct, winners = compare_direct(adj,x,params,orders[name])
                assert np.array_equal(w,winners) and np.array_equal(logits,direct)
        loss, g = cross_entropy(logits,y,train)
        g_id = backprop(x,params[1],g,z,pool,ids)
        g_degree = backprop(x,params[1],g,z,pool,deg)
        ties = np.add.reduceat(mask, start, axis=0) >= 2
        eq = np.logical_and.reduceat(mask == oldmask, start, axis=0) if epoch > 1 else None
        nz = g_id[4] != 0
        changed = ids != deg
        history.append(dict(seed=seed,epoch=epoch,loss=loss,cells=int(pool.size),
            zero_ties=int(np.sum(ties & (pool==0))),positive_ties=int(np.sum(ties & (pool>0))),
            changed=int(changed.sum()),changed_positive=int(np.sum(changed & (pool>0))),
            id_peak=peak(ids),degree_peak=peak(deg),id_nonzero_peak=peak(ids,nz),
            degree_nonzero_peak=peak(deg,nz),act_rel=relative(g_id[2],g_degree[2]),
            pre_relu_rel=relative(g_id[3],g_degree[3]),projection_rel=relative(g_id[0],g_degree[0]),
            tie_prev=int(oldties.sum()) if epoch>1 else 0,
            tie_same=int((oldties & eq).sum()) if epoch>1 else 0))
        oldmask, oldties = mask, ties
        adam(params,g_id[:2],mom,var,epoch)
    assert all(np.array_equal(p, q) for p,q in zip(final_id,params))
    return history


def toy_check():
    # In a constant-winner differentiability region, use central differences
    # of the scalar loss as a check independent of scatter and matrix gradients.
    x=csr_matrix([[1., .2],[.3, 1.],[.7,.8]])
    w=np.array([[1.1, .8],[.2,-.5]])
    q=np.array([[.3,-.5],[.7,.2]])
    src=np.array([1,2,0,2,0,1]); start=np.array([0,2,4]); ids=np.arange(3)
    labels=np.array([0,1,0])
    def evaluate():
        z,p,winner,_,l=forward(x,w,q,src,start,ids,ids)
        loss,g=cross_entropy(l,labels,ids)
        return loss,backprop(x,q,g,z,p,winner)[:2]
    _,analytic=evaluate()
    error=0.
    for a,target in zip((w,q),analytic):
        for ij in np.ndindex(a.shape):
            old=a[ij]; a[ij]=old+1.e-5; hi=evaluate()[0]; a[ij]=old-1.e-5; lo=evaluate()[0]; a[ij]=old
            error=max(error,abs((hi-lo)/2.e-5-target[ij]))
    if error>1.e-8: raise AssertionError(error)
    return error


def summary(runs, rows):
    def med(field): return float(np.median([r[field] for r in rows]))
    return dict(runs=len(runs),snapshots=len(rows),persistent=sum(r['tie_same'] for r in rows),
        previously_tied=sum(r['tie_prev'] for r in rows),cells=sum(r['cells'] for r in rows),
        zero_ties=sum(r['zero_ties'] for r in rows),positive_ties=sum(r['positive_ties'] for r in rows),
        changed_positive=sum(r['changed_positive'] for r in rows),changed=sum(r['changed'] for r in rows),
        medians={field:med(field) for field in ('id_peak','degree_peak','id_nonzero_peak',
            'degree_nonzero_peak','act_rel','pre_relu_rel','projection_rel')},
        maximum_projection_rel=max(r['projection_rel'] for r in rows))


def save(name, obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    data=setup(); adj,x,y,train,test,src,start,orders=data
    err=toy_check()
    file=OUT/'trained_pool_parameters.npz'
    log=OUT/'trained_pool_raw.json'
    if args.audit:
        raw=json.loads(log.read_text())
        with np.load(file,allow_pickle=False) as a:
            assert np.array_equal(train,a['train']) and np.array_equal(test,a['test'])
            for r in raw['runs']:
                key=f"{r['seed']}_{r['rule']}"
                logits,w=compare_direct(adj,x,[a[key+'_w'],a[key+'_q']],orders[r['rule']])
                pred=logits.argmax(axis=1)
                assert np.array_equal(pred,a[key+'_pred'])
                assert int((pred[test]==y[test]).sum())==r['test_correct']
                assert int((pred[train]==y[train]).sum())==r['train_correct']
                assert peak(w)==r['final_peak']
        assert summary(raw['runs'],raw['epochs'])==json.loads((OUT/'trained_pool_summary.json').read_text())['measures']
        save('trained_pool_audit.json',dict(status='pass',replayed_runs=6,
            direct_test_predictions_per_run=len(test),epochs_checked=len(raw['epochs']),
            finite_difference_max_abs=err,parameters_sha256=digest(file),raw_sha256=digest(log)))
        print('audit passed',flush=True)
        return
    env=dict(cpu=sorted(os.sched_getaffinity(0)),numpy=np.__version__,scipy=scipy.__version__,
        python=platform.python_version(),input_sha256=digest(HERE/'inputs'/'cora.tgz'),
        protocol_sha256=digest(HERE/'trained_pool_protocol.md'),code_sha256=digest(Path(__file__)),
        OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'),OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS'))
    if len(env['cpu']) != 1:
        raise ValueError("Pin the training process to one available logical CPU (for example with taskset).")
    entries=[]; epochs=[]; snapshots=dict(train=train,test=test)
    for i,seed in enumerate(SEEDS):
        params=initial(x,y,seed)
        rules=('id','degree') if i%2==0 else ('degree','id')
        for rule in rules:
            fit(data,params,rule,1)
            final,t=fit(data,params,rule,25)
            logits,w=compare_direct(adj,x,final,orders[rule])
            pred=logits.argmax(axis=1)
            key=f'{seed}_{rule}'
            snapshots.update({key+'_w':final[0],key+'_q':final[1],key+'_pred':pred})
            if rule=='id': id_final=final
            entries.append(dict(seed=seed,rule=rule,seconds=t,test_correct=int(np.sum(pred[test]==y[test])),
                        train_correct=int(np.sum(pred[train]==y[train])),test_n=len(test),train_n=len(train),
                        final_peak=peak(w),train_ce=cross_entropy(logits,y,train)[0]))
            print('trained',entries[-1],flush=True)
        epochs.extend(diagnose(data,seed,id_final))
    np.savez_compressed(file,**snapshots)
    save(log.name,dict(runs=entries,epochs=epochs))
    save('trained_pool_summary.json',dict(environment=env,finite_difference_max_abs=err,
                                          measures=summary(entries,epochs)))


if __name__=='__main__':
    main()
