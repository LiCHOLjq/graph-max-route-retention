// The four reference modes retain their original code and inner timers.
#define replay replay_historical
#include "native.cpp"
#undef replay

JQ_EXPORT void replay(I mode, I n, I c, const I* ptr, const I* idx,
                      const I* exec, const I* rank, const I* read_at,
                      const I* save_at, float* data, float* out, float* scratch,
                      I* tape, const float* upstream, float* gradient,
                      std::int64_t* ns) {
    if (mode != 4) {
        replay_historical(mode,n,c,ptr,idx,exec,rank,read_at,save_at,
                          data,out,scratch,tape,upstream,gradient,ns);
        return;
    }
    auto start = Clock::now();
    for (I i = 0; i < n; ++i) {
        const I v = exec[i];
        const auto base = static_cast<std::size_t>(v) * c;
        std::fill_n(scratch, c, -std::numeric_limits<float>::infinity());
        for (I j = ptr[v]; j < ptr[v+1]; ++j) {
            const I u = idx[j];
            const I address = read_at[j];
            const bool live = address < 0;
            const auto offset = static_cast<std::size_t>(live ? -1-address : address) * c;
            const I* donor = live ? tape + static_cast<std::size_t>(u) * c : nullptr;
            for (I k = 0; k < c; ++k) {
                // Live rows participate only where their own original won.
                // Priority-sorted CSR then permits a strict value comparison.
                if ((!live || donor[k] == u) && data[offset+k] > scratch[k]) {
                    scratch[k] = data[offset+k];
                    tape[base+k] = u;
                }
            }
        }
        if (save_at[v] >= 0) {
            std::copy_n(data+base, c, data+static_cast<std::size_t>(n+save_at[v])*c);
        }
        std::copy_n(scratch, c, data+base);
    }
    auto middle = Clock::now();
    for (I v = 0; v < n; ++v) {
        const auto base = static_cast<std::size_t>(v) * c;
        for (I k = 0; k < c; ++k) {
            gradient[static_cast<std::size_t>(tape[base+k])*c+k] += upstream[base+k];
        }
    }
    auto end = Clock::now();
    ns[0] = std::chrono::duration_cast<std::chrono::nanoseconds>(middle-start).count();
    ns[1] = std::chrono::duration_cast<std::chrono::nanoseconds>(end-middle).count();
}
