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

// Config for the run in flight (passed per-thread now, not via globals).
// kChunk = bytes consumed per inner iteration: 8 x 32B ymm loads = 256 B.
// (It was 4096 while the body consumed only 256 B -- the loop skipped 15/16
// of every chunk and every GB/s reading was inflated exactly 16x. The
// '500 GB/s single thread' that triggered this investigation, the 512 GB/s
// aggregates: all divide by 16 into sane DDR4 numbers, e.g. 13.1 GB/s 1T.)
constexpr size_t kChunk     = 256;               // 8 lines x 32B
constexpr size_t kLineBytes = 64;

// One worker's full pass over its `streams` strips. Self-contained: takes all
// config as arguments. Spawn-per-config + join -- no shared flags. (Two earlier
// versions used a persistent pool with go/done atomic handshakes; both hung or
// polluted measurements. Rewritten per skill rule 10.)
//
// base_rot: per-rep rotation of the strip start. WITHOUT it, consecutive reps
// re-scan the same strip and the L3 (32 MiB) keeps ~half of a small strip hot
// -- a 1T config then measured 210 GB/s (L3 speed) instead of ~15 GB/s
// (DRAM speed). Each rep must read cold memory.
void scan_strips(int id, int streams, int pf_lines, int rep,
                 size_t strip, size_t footprint,
                 uint8_t* arena, size_t arena_sz) {
    // Self-timing (diagnostic): the thread measures its own scan with QPC.
    // If inner-time and outer-time disagree, the defect is outside the loop
    // (thread startup, join, or the clock); if they agree, the loop itself
    // is not doing the work it claims.
    uint64_t acc = 0;
#if defined(_WIN32)
    // (self-timing diagnostic removed after root-cause: the q0/q1/qf locals
    // remain only as the documented chronology of the investigation)
#endif
    for (int s = 0; s < streams; ++s) {
        size_t base = (((size_t)(id * streams + s) * strip)
                       + (size_t)rep * footprint) % arena_sz;
        // Clamp the strip to the arena end: the rep-rotation modulo can place
        // base such that base+strip crosses the 4 GiB arena boundary (the last
        // strips of a rotated layout do); reading past it is an access
        // violation. (Seen live at 6T x 4S after the strip-alignment fix.)
        if (base + strip > arena_sz) base = 0;
        for (size_t off = 0; off < strip; off += kChunk) {
            if (pf_lines > 0) {
                const size_t pf_off = off + (size_t)pf_lines * kLineBytes;
                if (pf_off + kChunk <= strip) {
                    const char* pf = reinterpret_cast<const char*>(arena + base + pf_off);
                    _mm_prefetch(pf,              _MM_HINT_T0);
                }
            }
            const __m256i* p = reinterpret_cast<const __m256i*>(arena + base + off);
            // Each load is XORed into a live accumulator CHAIN in the same
            // step it arrives: the value is data-dependent, so the compiler
            // cannot sink-load-fold it away. (The previous form -- 8 loads
            // then XOR-reduce -- let GCC prove the loads unused and emit a
            // register-only loop: 500 GB/s of fiction.)
            __m256i a = _mm256_load_si256(p + 0);
            a = _mm256_xor_si256(a, _mm256_load_si256(p + 1));
            a = _mm256_xor_si256(a, _mm256_load_si256(p + 2));
            a = _mm256_xor_si256(a, _mm256_load_si256(p + 3));
            a = _mm256_xor_si256(a, _mm256_load_si256(p + 4));
            a = _mm256_xor_si256(a, _mm256_load_si256(p + 5));
            a = _mm256_xor_si256(a, _mm256_load_si256(p + 6));
            a = _mm256_xor_si256(a, _mm256_load_si256(p + 7));
            acc ^= (uint64_t)_mm256_extract_epi64(a, 0) ^ (uint64_t)_mm256_extract_epi64(a, 3);
        }
    }
    g_sink.fetch_add(acc, std::memory_order_relaxed);
}

// Spawn EXACTLY `threads` workers, each doing `streams` strips, join, return
// median GB/s over `reps` rounds. Strip is sized per config so that
// threads*streams*strip fits the 4 GiB arena WITHOUT overlap (overlapping
// strips share L3-resident lines), capped at 256 MiB (>> L3, DRAM-bound).
double run_config(int threads, int streams, int pf_lines, int reps,
                  uint8_t* arena, size_t arena_sz) {
    const size_t strip  = std::min(size_t(256) << 20, arena_sz / size_t(threads * streams))
                          & ~size_t(4095); // 4096-align: arena/(12*1) is not even
                                           // 32-byte aligned, and the aligned
                                           // ymm loads fault on it (seen live:
                                           // 12T configs crashed, 1-6T did not)
    const size_t footprint = strip * size_t(threads * streams);
    std::vector<double> secs;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> ts;
        ts.reserve(threads);
        for (int i = 0; i < threads; ++i)
            ts.emplace_back(scan_strips, i, streams, pf_lines, r, strip, footprint, arena, arena_sz);
        for (auto& t : ts) t.join();
        const auto t1 = std::chrono::steady_clock::now();
        secs.push_back(std::chrono::duration<double>(t1 - t0).count());
    }
    std::sort(secs.begin(), secs.end());
    const double bytes = double(threads) * double(streams) * double(strip);
    return bytes / secs[secs.size() / 2] / 1e9;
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
    uint8_t* arena = nullptr;
    size_t arena_sz = 0;
#if defined(_WIN32)
    arena = static_cast<uint8_t*>(_aligned_malloc(want, 4096));
#else
    arena = static_cast<uint8_t*>(aligned_alloc(4096, want));
#endif
    if (!arena) { std::printf("[FAIL] arena alloc (%zu MiB)\n", want >> 20); return 1; }
    arena_sz = want;
    std::memset(arena, 0x5A, arena_sz); // touch all pages (commit + populate)

    // ---- INSTRUMENT SELF-CALIBRATION (skill rule: validate the instrument
    // before trusting any reading). Two known-workload checks:
    //  1. sleep_for(100ms) must measure ~100 ms  -> clock scale is right.
    //  2. memset of the 4 GiB arena is DRAM-write-bound: expect ~10-20 GB/s
    //     on DDR4-3200 dual-channel (51.2 GB/s theoretical). Anything far
    //     above 51.2 means the measurement is fiction (bad clock, folded
    //     work, or cache effects) and every table row is void.
    {
        const auto s0 = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const auto s1 = std::chrono::steady_clock::now();
        const double sleep_ms = std::chrono::duration<double>(s1 - s0).count() * 1e3;
        std::printf("clock check: sleep(100ms) measured %.2f ms %s\n", sleep_ms,
                    (sleep_ms > 90.0 && sleep_ms < 130.0) ? "OK" : "** CLOCK BROKEN **");

        const auto m0 = std::chrono::steady_clock::now();
        std::memset(arena, 0xA5, arena_sz);
        const auto m1 = std::chrono::steady_clock::now();
        const double set_gbs = double(arena_sz) / std::chrono::duration<double>(m1 - m0).count() / 1e9;
        std::printf("memset check: %zu MiB write at %.2f GB/s %s (ceiling 51.2)\n\n",
                    arena_sz >> 20, set_gbs,
                    set_gbs < 51.2 ? "OK" : "** IMPOSSIBLE -- readings void **");
        std::fflush(stdout);
    }
    std::printf("arena: %zu MiB (strip sized per config: fits arena, > L3)\n\n",
                arena_sz >> 20);

    // Spawn-per-config + join: the config loop below creates exactly the
    // threads it needs per round. No persistent pool, no idle workers, no
    // go/done handshakes (two generations of that protocol hung; rule 10).
    int tlist[] = {1, 2, 4, 6, 12};
    const int max_t = (int)std::min<size_t>(hw ? hw : 1, 12);
    const int n_t = [&]{ int n = 0; for (int t : tlist) if (t <= max_t) ++n; return n; }();

    std::printf("%7s %8s %6s | %10s\n", "threads", "streams", "pf", "GB/s");
    std::printf("--------------------------------------\n");
    double best = 0.0; int best_t = 0, best_s = 0, best_pf = 0;
    for (int ti = 0; ti < n_t; ++ti) {
        const int T = tlist[ti];
        for (int S : {1, 2, 4}) {
            for (int pf : {0, 8}) {
                const double gbs = run_config(T, S, pf, 3, arena, arena_sz);
                std::printf("%7d %8d %6d | %10.2f\n", T, S, pf, gbs);
                if (gbs > best) { best = gbs; best_t = T; best_s = S; best_pf = pf; }
                std::fflush(stdout);
            }
        }
    }
    std::printf("\nbest aggregate: %.2f GB/s  (threads=%d streams=%d pf=%d)\n",
                best, best_t, best_s, best_pf);
    g_sink.fetch_add(1); // keep sink alive; defeats whole-program DCE
#if defined(_WIN32)
    _aligned_free(arena);
#else
    free(arena);
#endif
    return 0;
}
