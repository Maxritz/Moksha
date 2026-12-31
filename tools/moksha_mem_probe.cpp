// ============================================================================
// moksha-mem-probe -- map the host's ACHIEVABLE read bandwidth as a function
// of (threads, streams-per-thread, software-prefetch distance).
//
// Why this exists (user rule: probe HW capabilities before judging kernels):
// the harness's ceiling(1T read) is ONE number measured one way -- a single
// thread scanning one contiguous strip. Kernel GB/s is reported against it.
// But that number is not DRAM: on Zen 3 it is the per-core limit set by
// outstanding L2 misses (line fill buffers). The questions this tool answers
// with evidence:
//   Q1  Does one core go faster with 2/4 concurrent streams than 1?  (MLP)
//   Q2  Does software prefetch distance raise the single-core wall?
//   Q3  What is the AGGREGATE ceiling when all cores read concurrently?
//       (This is the wall prefill/batch kernels can actually chase.)
//
// Method: 256 MiB strips from a multi-GiB arena (>> L3, so DRAM-bound);
// each worker round-robins its strips in 4 KiB chunks of 8x __m256i loads,
// XOR-accumulating to defeat dead-code elimination. Contiguous strips are
// already channel-interleaved by the IMC at 256 B granularity -- there is no
// programmable "channel selection"; streams here model outstanding misses.
// Median of 3 reps per config. Every config prints its aggregate GB/s.
//
// No SDK, no libmoksha; std::thread + chrono only.
// ============================================================================
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cstdlib>
#endif

namespace {

std::atomic<uint64_t> g_sink{0};
std::atomic<int>      g_go{0};
std::atomic<int>      g_done{0};

// Config for the run in flight (set by main, read by workers after go).
int      g_threads   = 1;
int      g_streams   = 1;
int      g_pf_lines  = 0;   // software prefetch distance in 64B lines
uint8_t* g_arena     = nullptr;
size_t   g_arena_sz  = 0;
constexpr size_t kRegion    = size_t(64) << 20;  // per-stream strip: >> L3 (32 MiB),
                                                 // and 12T x 4S x 64 MiB = 3 GiB fits
                                                 // the 4 GiB arena WITHOUT wrap-around
                                                 // (overlapping strips shared L3-resident
                                                 // lines and inflated earlier numbers)
constexpr size_t kChunk     = 4096;              // 64 lines x 64B
constexpr size_t kLineBytes = 64;

void worker(int id) {
    for (;;) {
        // 0 = idle, 1 = run, 2 = exit. (A previous version "parked" workers
        // with g_go=2 while they spun on (g_go != 0) -- infinite spin, hang.)
        while (g_go.load(std::memory_order_acquire) == 0) std::this_thread::yield();
        if (g_go.load(std::memory_order_acquire) == 2) return;
        uint64_t acc = 0;
        // CRITICAL: only the first g_threads workers participate. Without this
        // gate every spawned worker ran every config, polluting the measurement
        // (a "1 thread" config was actually 12 threads fighting over DRAM --
        // produced impossible numbers like 500 GB/s from one core on DDR4-3200,
        // whose SYSTEM peak is 51.2 GB/s). Idle workers just fall through to
        // the done handshake so run_config's join stays simple.
        if (id < g_threads) {
            for (int s = 0; s < g_streams; ++s) {
                const size_t base = ((size_t)(id * g_streams + s) * kRegion) % g_arena_sz;
                for (size_t off = 0; off < kRegion; off += kChunk) {
                    if (g_pf_lines > 0) {
                        const size_t pf_off = off + (size_t)g_pf_lines * kLineBytes;
                        if (pf_off + kChunk <= kRegion) {
                            const char* pf = reinterpret_cast<const char*>(g_arena + base + pf_off);
                            _mm_prefetch(pf,              _MM_HINT_T0);
                            _mm_prefetch(pf + kChunk / 2, _MM_HINT_T0);
                        }
                    }
                    const __m256i* p = reinterpret_cast<const __m256i*>(g_arena + base + off);
                    __m256i a0 = _mm256_load_si256(p + 0), a1 = _mm256_load_si256(p + 1);
                    __m256i a2 = _mm256_load_si256(p + 2), a3 = _mm256_load_si256(p + 3);
                    __m256i a4 = _mm256_load_si256(p + 4), a5 = _mm256_load_si256(p + 5);
                    __m256i a6 = _mm256_load_si256(p + 6), a7 = _mm256_load_si256(p + 7);
                    a0 = _mm256_xor_si256(a0, a1); a2 = _mm256_xor_si256(a2, a3);
                    a4 = _mm256_xor_si256(a4, a5); a6 = _mm256_xor_si256(a6, a7);
                    a0 = _mm256_xor_si256(a0, a2); a4 = _mm256_xor_si256(a4, a6);
                    acc ^= (uint64_t)_mm256_extract_epi64(a0, 0) ^ (uint64_t)_mm256_extract_epi64(a4, 0);
                }
            }
        }
        g_sink.fetch_add(acc, std::memory_order_relaxed);
        g_done.fetch_add(1, std::memory_order_release);
        while (g_go.load(std::memory_order_relaxed) != 0) std::this_thread::yield();
    }
}

double run_config(int threads, int streams, int pf_lines, int reps,
                  const std::vector<std::thread>& pool) {
    std::vector<double> secs;
    const int all = (int)pool.size();
    for (int r = 0; r < reps; ++r) {
        g_threads = threads; g_streams = streams; g_pf_lines = pf_lines;
        g_done.store(0, std::memory_order_relaxed);
        const auto t0 = std::chrono::steady_clock::now();
        g_go.store(1, std::memory_order_release);
        // Timing stops when the PARTICIPATING workers are done; then wait for
        // the remaining (idle) workers to check in before the next rep, so a
        // late waker can never straddle two configs and pollute the next one.
        while (g_done.load(std::memory_order_acquire) < all) std::this_thread::yield();
        const auto t1 = std::chrono::steady_clock::now();
        g_go.store(0, std::memory_order_release);
        secs.push_back(std::chrono::duration<double>(t1 - t0).count());
    }
    std::sort(secs.begin(), secs.end());
    const double med = secs[secs.size() / 2];
    const double bytes = double(threads) * double(streams) * double(kRegion);
    return bytes / med / 1e9;
}

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("moksha-mem-probe -- achievable read bandwidth map (threads x streams x prefetch)\n\n");

    unsigned hw = std::thread::hardware_concurrency();
    std::printf("hardware threads: %u\n", hw);

    // Arena: 4 GiB, or 50% of physical RAM if smaller. Must exceed L3 by far.
    size_t want = size_t(4) << 30;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        const size_t half = (size_t)(ms.ullTotalPhys / 2) & ~(size_t(64) << (20 - 1));
        if (half < want) want = half;
    }
#endif
    if (want < (size_t(1) << 30)) { std::printf("[FAIL] not enough RAM for probe\n"); return 1; }
#if defined(_WIN32)
    g_arena = static_cast<uint8_t*>(_aligned_malloc(want, 4096));
#else
    g_arena = static_cast<uint8_t*>(aligned_alloc(4096, want));
#endif
    if (!g_arena) { std::printf("[FAIL] arena alloc (%zu MiB)\n", want >> 20); return 1; }
    g_arena_sz = want;
    std::memset(g_arena, 0x5A, g_arena_sz); // touch all pages (commit + populate)
    std::printf("arena: %zu MiB (strip = %zu MiB per stream, DRAM-bound by design)\n\n",
                g_arena_sz >> 20, kRegion >> 20);

    // Spawn the worker pool ONCE; run_config only flips the go/done flags.
    const int pool_n = (int)std::min<size_t>(hw ? hw : 1, 12);
    std::vector<std::thread> pool;
    pool.reserve(pool_n);
    for (int i = 0; i < pool_n; ++i) pool.emplace_back(worker, i);

    const int max_t = pool_n;
    int tlist[] = {1, 2, 4, 6, 12};
    int n_t = 0;
    for (int t : tlist) if (t <= max_t) ++n_t;

    std::printf("%7s %8s %6s | %10s\n", "threads", "streams", "pf", "GB/s");
    std::printf("--------------------------------------\n");
    double best = 0.0; int best_t = 0, best_s = 0, best_pf = 0;
    for (int ti = 0; ti < n_t; ++ti) {
        const int T = tlist[ti];
        for (int S : {1, 2, 4}) {
            for (int pf : {0, 8}) {
                const double gbs = run_config(T, S, pf, 3, pool);
                std::printf("%7d %8d %6d | %10.2f\n", T, S, pf, gbs);
                if (gbs > best) { best = gbs; best_t = T; best_s = S; best_pf = pf; }
                std::fflush(stdout);
            }
        }
    }
    std::printf("\nbest aggregate: %.2f GB/s  (threads=%d streams=%d pf=%d)\n",
                best, best_t, best_s, best_pf);
    g_sink.fetch_add(1); // keep sink alive; defeats whole-program DCE
    g_go.store(2, std::memory_order_release); // tell workers to exit
    for (auto& t : pool) t.join();
#if defined(_WIN32)
    _aligned_free(g_arena);
#else
    free(g_arena);
#endif
    return 0;
}
