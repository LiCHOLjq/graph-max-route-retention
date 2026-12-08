// Single-threaded prepared-plan CPU replay. Native memory sizes and read plans
// are supplied by native_bench.py. All timings use the monotonic clock.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>

#if defined(_WIN32)
#define JQ_EXPORT extern "C" __declspec(dllexport)
#else
#define JQ_EXPORT extern "C"
#endif

using I = std::int32_t;
using Clock = std::chrono::steady_clock;

template<bool InPlace, bool Tagged>
static void forward(I n, I c, const I* ptr, const I* idx, const I* exec,
                    const I* rank, const I* read_at, const I* save_at,
                    float* data, float* out, float* scratch, I* tape) {
    for (I i=0; i<n; ++i) {
        I v=exec[i];
        auto base=static_cast<std::size_t>(v)*c;
        float* best=InPlace ? scratch : out+base;
        I* winner=tape+base;
        std::fill(best,best+c,-std::numeric_limits<float>::infinity());
        for (I j=ptr[v]; j<ptr[v+1]; ++j) {
            I u=idx[j];
            I address=InPlace ? read_at[j] : u;
            bool tagged=Tagged && address<0;
            if (tagged) address=-1-address;
            const float* candidate=data+static_cast<std::size_t>(address)*c;
            // Candidate IDs are implicit on fresh and saved original rows.
            const I* origins=tagged ? tape+static_cast<std::size_t>(u)*c : nullptr;
            for (I k=0; k<c; ++k) {
                if constexpr (Tagged) {
                    I origin=tagged ? origins[k] : u;
                    if (candidate[k]>best[k] ||
                        (candidate[k]==best[k] && rank[origin]<rank[winner[k]])) {
                        best[k]=candidate[k];
                        winner[k]=origin;
                    }
                } else {
                    // CSR rows are sorted in the priority order.
                    if (candidate[k]>best[k]) {
                        best[k]=candidate[k];
                        winner[k]=u;
                    }
                }
            }
        }
        if constexpr (InPlace) {
            // The plan reassigns a last-used slot only AFTER this row's reads.
            if (save_at[v]>=0) {
                float* slot=data+static_cast<std::size_t>(n+save_at[v])*c;
                std::copy_n(data+base,c,slot);
            }
            std::copy_n(best,c,data+base);
        }
    }
}

JQ_EXPORT void replay(I mode, I n, I c, const I* ptr, const I* idx,
                      const I* exec, const I* rank, const I* read_at,
                      const I* save_at, float* data, float* out,
                      float* scratch, I* tape, const float* upstream,
                      float* gradient, std::int64_t* ns) {
    auto start=Clock::now();
    if (mode==0) {
        forward<false,false>(n,c,ptr,idx,exec,rank,read_at,save_at,data,out,scratch,tape);
    } else if (mode==3) {
        forward<true,true>(n,c,ptr,idx,exec,rank,read_at,save_at,data,out,scratch,tape);
    } else {
        forward<true,false>(n,c,ptr,idx,exec,rank,read_at,save_at,data,out,scratch,tape);
    }
    auto middle=Clock::now();
    for (I v=0; v<n; ++v) {
        auto base=static_cast<std::size_t>(v)*c;
        for (I k=0; k<c; ++k) {
            gradient[static_cast<std::size_t>(tape[base+k])*c+k]+=upstream[base+k];
        }
    }
    auto end=Clock::now();
    ns[0]=std::chrono::duration_cast<std::chrono::nanoseconds>(middle-start).count();
    ns[1]=std::chrono::duration_cast<std::chrono::nanoseconds>(end-middle).count();
}
