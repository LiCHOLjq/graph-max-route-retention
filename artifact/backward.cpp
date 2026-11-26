#include <algorithm>
#include <chrono>
#include <cstdint>
#include <omp.h>
#include <sched.h>

// Each output row represents one pooling destination. Feature-wise winners
// redirect its upstream gradient to the corresponding source-channel address.
extern "C" double backward(const std::int32_t* winners, const float* upstream,
                           float* gradient, const std::int64_t sources,
                           const std::int64_t rows, const int channels,
                           const int threads) {
    std::fill_n(gradient, sources * channels, 0.0f);
    const auto begin = std::chrono::steady_clock::now();
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (std::int64_t row = 0; row < rows; ++row) {
        for (int channel = 0; channel < channels; ++channel) {
            const auto offset = row * channels + channel;
            const auto address = std::int64_t(winners[offset]) * channels + channel;
            #pragma omp atomic update
            gradient[address] += upstream[offset];
        }
    }
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(end - begin).count();
}

extern "C" int observed_cpus(int threads, int* cpus) {
    int observed = 0;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp single
        observed = omp_get_num_threads();
        cpus[omp_get_thread_num()] = sched_getcpu();
    }
    return observed;
}
