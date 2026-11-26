// Bounded local search for a low-edit order. All candidate moves are scored
// against the actual winner rule. Only orders within the peak cap are saved.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
using std::vector;

struct Cell { int channel; vector<int> sources; };
struct Change { int row, old, next; };

int main(int argc, char** argv) {
    if (argc != 4) return 1;
    std::ifstream input(argv[1]);
    int n, channels, cap, rows, seed;
    input >> n >> channels >> cap >> rows >> seed;
    vector<Cell> cells(rows);
    vector<vector<int>> incident(n);
    vector<int> editable;
    for (int r=0; r<rows; ++r) {
        int size;
        input >> cells[r].channel >> size;
        cells[r].sources.resize(size);
        for (int& v : cells[r].sources) { input >> v; incident[v].push_back(r); }
        if (size>1) editable.push_back(r);
    }
    vector<int> order(n), rank(n), winner(rows), counts(n*channels);
    for (int& v : order) input >> v;
    if (!input || editable.empty()) return 2;
    vector<int> best = order;
    vector<int> changed, slot(rows, -1);
    auto toggle = [&](int r, bool moved) {
        if (moved && slot[r]<0) { slot[r]=changed.size(); changed.push_back(r); }
        if (!moved && slot[r]>=0) {
            int last=changed.back();
            changed[slot[r]]=last; slot[last]=slot[r]; changed.pop_back(); slot[r]=-1;
        }
    };
    auto restore = [&]() {
        order=best;
        for (int i=0;i<n;++i) rank[order[i]]=i;
        std::fill(counts.begin(),counts.end(),0);
        std::fill(slot.begin(),slot.end(),-1); changed.clear();
        for (int r=0;r<rows;++r) {
            const auto& g=cells[r].sources;
            int w=*std::min_element(g.begin(),g.end(),[&](int a,int b){return rank[a]<rank[b];});
            winner[r]=w; ++counts[w*channels+cells[r].channel]; toggle(r,w!=g.front());
        }
    };
    restore();
    if (*std::max_element(counts.begin(),counts.end())>cap) return 3;
    int best_cost=changed.size(), excess=0;
    std::mt19937 rng(seed);
    auto pick = [&](int k){return static_cast<int>(std::uniform_int_distribution<int>(0,k-1)(rng));};
    auto uniform = [&](){return std::generate_canonical<double,32>(rng);};
    vector<int> row_stamp(rows,-1), address_stamp(n*channels,-1), delta(n*channels);
    vector<int> affected, touched;
    vector<Change> updates;
    const int epoch=16000;
    int attempts=0, accepted=0, improvements=0;
    const auto start=std::chrono::steady_clock::now();
    const double budget=std::stod(argv[3]);
    for (;; ++attempts) {
        if (attempts%512==0 && std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>=budget) break;
        if (attempts%epoch==0) { restore(); excess=0; }
        int r=(!changed.empty() && pick(100)<72) ? changed[pick(changed.size())] : editable[pick(editable.size())];
        const auto& g=cells[r].sources;
        int v=(pick(100)<58)?g.front():g[pick(g.size())], anchor=winner[r];
        if (v==anchor) anchor=g[pick(g.size())];
        if (pick(100)<18) { v=g[pick(g.size())]; anchor=pick(n); }
        if (anchor==v) continue;
        const int kind=pick(100);
        const bool swap=(kind<35), before=(kind<87);
        int old_rank=rank[v], target_rank=rank[anchor];
        auto key = [&](int w) {
            if (w==v) return 2*target_rank + (swap?0:(before?-1:1));
            if (swap && w==anchor) return 2*old_rank;
            return 2*rank[w];
        };
        affected.clear(); touched.clear(); updates.clear();
        auto gather = [&](int source){
            for(int i:incident[source]) if(row_stamp[i]!=attempts && cells[i].sources.size()>1){
                row_stamp[i]=attempts; affected.push_back(i);
            }
        };
        auto charge = [&](int address,int step){
            if(address_stamp[address]!=attempts){address_stamp[address]=attempts;delta[address]=0;touched.push_back(address);}
            delta[address]+=step;
        };
        gather(v); if(swap) gather(anchor);
        int edits=0, overload=0;
        for(int i:affected){
            const auto& group=cells[i].sources;
            int old=winner[i], next=old, least=key(old);
            for(int u:group) if(key(u)<least){ next=u; least=key(u); }
            if(next==old) continue;
            updates.push_back({i,old,next});
            edits+=(next!=group.front())-(old!=group.front());
            charge(old*channels+cells[i].channel,-1); charge(next*channels+cells[i].channel,1);
        }
        for(int a:touched)
            overload+=std::max(0,counts[a]+delta[a]-cap)-std::max(0,counts[a]-cap);
        double progress=double(attempts%epoch)/epoch;
        const double penalties[]={1.5,4.,12.,32.};
        double weight=penalties[(attempts/epoch)%4];
        double temperature=(.06+1.7*(1.-progress)*(1.-progress));
        double score=edits+weight*overload;
        if(score>0 && uniform()>=std::exp(-score/temperature)) continue;
        if(updates.empty() && pick(100)<75) continue;
        if(swap){std::swap(order[old_rank],order[target_rank]);std::swap(rank[v],rank[anchor]);}
        else{
            int where=target_rank+(!before)-(old_rank<target_rank);
            if(where==old_rank) continue;
            if(where<old_rank) std::move_backward(order.begin()+where,order.begin()+old_rank,order.begin()+old_rank+1);
            else std::move(order.begin()+old_rank+1,order.begin()+where+1,order.begin()+old_rank);
            order[where]=v;
            for(int j=std::min(where,old_rank);j<=std::max(where,old_rank);++j) rank[order[j]]=j;
        }
        ++accepted; excess+=overload;
        for(int a:touched) counts[a]+=delta[a];
        for(auto z:updates){winner[z.row]=z.next;toggle(z.row,z.next!=cells[z.row].sources.front());}
        if(!excess && int(changed.size())<best_cost){
            best_cost=changed.size();best=order;++improvements;
        }
    }
    restore();
    if (int(changed.size())!=best_cost || *std::max_element(counts.begin(),counts.end())>cap) return 4;
    std::ofstream saved(argv[2]); for(int v:best) saved<<v<<"\n";
    std::cout<<best_cost<<" "<<attempts<<" "<<accepted<<" "<<improvements<<"\n";
}
