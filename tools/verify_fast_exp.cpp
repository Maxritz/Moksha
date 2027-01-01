// Exhaustive bit-exactness check for src/core/fast_exp.h against std::exp(float).
//
// Usage: build and run manually:
//   g++ -std=c++20 -O2 -I. tools/verify_fast_exp.cpp -o verify_fast_exp && ./verify_fast_exp
//
// Checks all 2^32 float bit patterns: for every x,
//   fast_expf(x)  bits == std::exp(x) bits
// and groups of 4 through fast_expf4() match too. Reports the first mismatches.
#include "src/core/fast_exp.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

static inline uint32_t fbits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

int main() {
    const unsigned n_threads = std::thread::hardware_concurrency();
    const uint64_t total = 0x100000000ULL;
    std::atomic<uint64_t> next{0};
    std::atomic<uint64_t> mismatches{0};
    std::atomic<uint64_t> f4_mismatches{0};
    std::atomic<uint64_t> checked{0};

    auto worker = [&]() {
        for (;;) {
            const uint64_t start = next.fetch_add(1ULL << 20);
            if (start >= total) break;
            const uint64_t end = (start + (1ULL << 20) < total) ? (start + (1ULL << 20)) : total;
            uint64_t local_mis = 0, local_f4 = 0;
            for (uint64_t base = start; base < end; base += 4) {
                float xs[4];
                uint32_t refb[4];
                for (int j = 0; j < 4 && base + j < end; ++j) {
                    uint32_t bits = static_cast<uint32_t>(base + j);
                    std::memcpy(&xs[j], &bits, sizeof(float));
                    refb[j] = fbits(std::exp(xs[j]));
                    const uint32_t got = fbits(moksha::fast_expf(xs[j]));
                    if (got != refb[j]) {
                        if (local_mis < 8) {
                            std::printf("[MISMATCH scalar] x=%08x (%g) got=%08x ref=%08x\n",
                                        bits, (double)xs[j], got, refb[j]);
                        }
                        ++local_mis;
                    }
                }
                float out4[4];
                moksha::fast_expf4(xs, out4);
                for (int j = 0; j < 4 && base + j < end; ++j) {
                    const uint32_t got = fbits(out4[j]);
                    if (got != refb[j]) {
                        if (local_f4 < 8) {
                            std::printf("[MISMATCH vec4]   x=%08x (%g) got=%08x ref=%08x\n",
                                        (uint32_t)(base + j), (double)xs[j], got, refb[j]);
                        }
                        ++local_f4;
                    }
                }
            }
            mismatches.fetch_add(local_mis);
            f4_mismatches.fetch_add(local_f4);
            checked.fetch_add(end - start);
        }
    };

    std::vector<std::thread> ths;
    for (unsigned i = 0; i < n_threads; ++i) ths.emplace_back(worker);
    for (auto& t : ths) t.join();

    std::printf("checked %llu float bit patterns on %u threads: scalar mismatches=%llu vec4 mismatches=%llu\n",
                (unsigned long long)checked.load(), n_threads,
                (unsigned long long)mismatches.load(), (unsigned long long)f4_mismatches.load());
    return (mismatches.load() == 0 && f4_mismatches.load() == 0) ? 0 : 1;
}
