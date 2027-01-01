// ============================================================================
// Component-perf harness: tokenizer / KV cache / sampler / loader.
//
// AGENTS.md working rule: "every component is an absolute piece with a
// harness/test measuring time, bytes, throughput, calls/streams, correctness".
// The correctness gates (test_gate0_tokenizer, test_kv_mrr, test_gateD,
// test_gateAD) own correctness; THIS harness owns the numbers. Each section
// prints time, bytes and a derived rate; nothing here gates on speed - the
// values are the baseline record for the next person.
//
// Sections:
//   1. tokenizer : encode MB/s + detokenize MB/s (synthetic BPE vocab)
//   2. sampler   : full-stack sample_logits Mtok/s (top-k/top-p/min-p/XTC)
//   3. kv cache  : store_kv GB/s + attention_decode GB/s per KV mode
//   4. loader    : moksha_open wall time + parse MB/s (synthetic GGUF)
//
// Run: build-win/bin/test_component_perf.exe
// ============================================================================
#include "include/moksha.h"
#include "src/core/topology.h"
#include "src/gguf/gguf_reader.h"
#include "src/kernels/dispatch.h"
#include "src/kv/kv_cache.h"
#include "src/tokenizer/sampler.h"
#include "tests/synthetic_gguf.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#endif

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    std::printf("=== Component Perf Harness (time | bytes | throughput) ===\n");
    const uint32_t n_threads = 6;

    const std::string gguf_s = moksha::test::temp_file_path("moksha_cperf.gguf");
    moksha::test::SynthModelSpec spec{};
    spec.arch      = "qwen3";
    spec.n_layers  = 4;
    spec.d_model   = 256;
    spec.n_heads   = 4;
    spec.n_kv_heads = 2;
    spec.head_dim_override = 64;
    spec.n_ff      = 768;
    spec.n_experts = 0;               // dense: loader + KV focus, no router noise
    spec.include_mtp = true;
    CHECK(moksha::test::write_synthetic_model_gguf(gguf_s.c_str(), spec), "synth gguf");

    // ------------------------------------------------------------------
    // 4. Loader: moksha_open wall time (mapped + arena + tokenizer init).
    //    The open includes cold page-cache effects on the first run; report
    //    the median of 5 opens.
    // ------------------------------------------------------------------
    double open_ms[5] = {};
    uint64_t file_bytes = 0;
    {
        WIN32_FILE_ATTRIBUTE_DATA fa{};
        if (GetFileAttributesExA(gguf_s.c_str(), GetFileExInfoStandard, &fa)) {
            file_bytes = (static_cast<uint64_t>(fa.nFileSizeHigh) << 32) | fa.nFileSizeLow;
        }
    }
    for (int it = 0; it < 5; ++it) {
        const auto t0 = Clock::now();
        moksha_context_t* ctx = nullptr;
        const moksha_status_t st = moksha_open(gguf_s.c_str(), nullptr, &ctx);
        CHECK(st == MOKSHA_OK && ctx != nullptr, "moksha_open failed");
        open_ms[it] = ms_since(t0);
        moksha_close(ctx);
    }
    for (int i = 1; i < 5; ++i) {  // insertion sort of 5
        double v = open_ms[i];
        int j = i - 1;
        while (j >= 0 && open_ms[j] > v) { open_ms[j + 1] = open_ms[j]; --j; }
        open_ms[j + 1] = v;
    }
    const double open_med = open_ms[2];
    std::printf("  [loader  ] %.3f MB GGUF: median open %.2f ms | %.0f MB/s parse+map\n",
                file_bytes / 1048576.0, open_med, file_bytes / 1048576.0 / (open_med / 1000.0));

    // Everything below runs on one long-lived context.
    moksha_context_t* ctx = nullptr;
    CHECK(moksha_open(gguf_s.c_str(), nullptr, &ctx) == MOKSHA_OK, "moksha_open");
    const uint32_t n_vocab = moksha_vocab_size(ctx);

    // ------------------------------------------------------------------
    // 1. Tokenizer: encode + detokenize throughput (median of 5).
    // ------------------------------------------------------------------
    {
        std::string corpus;
        corpus.reserve(1u << 20);
        const char* words[] = {"the", "model", "streams", "weights", "quant", "kv",
                               "cache", "prefill", "decode", "moksha", "2027", "fast"};
        uint64_t rng = 0x12345678;
        while (corpus.size() < (1u << 20) - 64) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            corpus += words[(rng >> 33) % 12];
            corpus += (rng & 1) ? " " : ((rng >> 3) & 1) ? ", " : ". ";
        }

        std::vector<int32_t> ids(corpus.size() + 16);
        int32_t n_ids = 0;
        double best_ms = 1e30;
        for (int it = 0; it < 8; ++it) {
            const auto t0 = Clock::now();
            n_ids = moksha_tokenize(ctx, corpus.data(), corpus.size(), true,
                                    ids.data(), static_cast<uint32_t>(ids.size()));
            const double ms = ms_since(t0);
            if (it >= 2 && ms < best_ms) best_ms = ms;
        }
        CHECK(n_ids > 0, "tokenize produced nothing");
        std::printf("  [tokenizer] encode: %.2f MB -> %d ids in %.2f ms | %.1f MB/s | %.0f ktok/s\n",
                    corpus.size() / 1048576.0, n_ids, best_ms,
                    corpus.size() / 1048576.0 / (best_ms / 1000.0),
                    double(n_ids) / 1000.0 / (best_ms / 1000.0));

        // Detokenize: walk the ids back to text.
        std::vector<char> out(corpus.size() + 4096);
        size_t out_len = 0;
        double best_dt = 1e30;
        for (int it = 0; it < 8; ++it) {
            const auto t0 = Clock::now();
            out_len = 0;
            for (int32_t i = 1; i < n_ids; ++i) {
                const int32_t pl = moksha_detokenize_one(ctx, ids[i], out.data() + out_len,
                                                         out.size() - out_len);
                CHECK(pl >= 0, "detokenize_one negative");
                out_len += static_cast<size_t>(pl);
            }
            const double ms = ms_since(t0);
            if (it >= 2 && ms < best_dt) best_dt = ms;
        }
        std::printf("  [tokenizer] detok : %d ids -> %.2f MB in %.2f ms | %.1f MB/s\n",
                    n_ids, double(out_len) / 1048576.0, best_dt,
                    double(out_len) / 1048576.0 / (best_dt / 1000.0));
    }

    // ------------------------------------------------------------------
    // 2. Sampler: full-stack sample_logits over a n_vocab distribution.
    // ------------------------------------------------------------------
    {
        std::vector<float> logits(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i)
            logits[i] = std::sin(float(i) * 0.37f) * 3.0f;

        moksha_sample_params_t sp;
        moksha_default_sample_params(&sp);
        sp.temperature     = 0.8f;
        sp.top_k           = 40;
        sp.top_p           = 0.95f;
        sp.min_p           = 0.05f;
        sp.xtc_probability = 0.3f;
        sp.repeat_penalty  = 1.1f;
        sp.rng_seed        = 0x5EEDULL;

        const int32_t recent[8] = {3, 9, 14, 21, 5, 30, 2, 8};
        std::vector<moksha::CandToken> scratch(n_vocab);

        constexpr int kIters = 200000;
        moksha::SplitMix64 rng(sp.rng_seed);
        const auto t0 = Clock::now();
        uint64_t sink = 0;
        for (int i = 0; i < kIters; ++i) {
            sink += static_cast<uint32_t>(
                moksha::sample_logits(logits.data(), n_vocab, sp, rng, recent, 8, scratch.data()));
        }
        const double ms = ms_since(t0);
        CHECK((sink ^ (sink >> 32)) != 0xDEADBEEFULL, "sampler sink");
        std::printf("  [sampler ] %d full-stack samples in %.2f ms | %.0f Msamples/s (%.1f ns/sample)\n",
                    kIters, ms, double(kIters) / 1e6 / (ms / 1000.0), ms * 1e6 / kIters);

        // Realistic-vocab case: top_k=40 selection cost scales with n_vocab.
        // SHERLOCK-samp: the k<=128 partial sort is O(k*n) selection; measure
        // it at a Qwen-class vocab before and after any selection change.
        {
            constexpr uint32_t kBigV = 151936;
            std::vector<float> big(kBigV);
            for (uint32_t i = 0; i < kBigV; ++i)
                big[i] = std::sin(float(i) * 0.37f) * 3.0f + std::cos(float(i % 997) * 1.1f);
            std::vector<moksha::CandToken> big_scratch(kBigV);
            moksha::SplitMix64 brng(sp.rng_seed);
            constexpr int kBigIters = 2000;
            const auto bt0 = Clock::now();
            uint64_t bsink = 0;
            for (int i = 0; i < kBigIters; ++i) {
                bsink += static_cast<uint32_t>(
                    moksha::sample_logits(big.data(), kBigV, sp, brng, recent, 8, big_scratch.data()));
            }
            const double bms = ms_since(bt0);
            CHECK(bsink != 0, "big-vocab sampler sink");
            std::printf("  [sampler ] vocab %u, top_k=%u: %d samples in %.2f ms | %.0f us/sample\n",
                        kBigV, sp.top_k, kBigIters, bms, bms * 1000.0 / kBigIters);
        }
    }

    // ------------------------------------------------------------------
    // 3. KV cache: store_kv + attention_decode per mode (correctness owned
    //    by test_kv_mrr; here we own ns/store and GB/s of attention read).
    // ------------------------------------------------------------------
    {
        moksha::ModelHParams hp{};
        hp.n_layers   = 1;
        hp.n_heads    = 4;
        hp.n_kv_heads = 2;
        hp.head_dim   = 64;
        hp.d_model    = 256;

        moksha::ThreadPool pool;
        CHECK(pool.init(n_threads), "pool");
        const moksha::KernelTable& kernels = moksha::get_optimal_kernels();

        constexpr uint32_t kSeq = 4096;
        std::vector<float> k_data(kSeq * 2 * 64), v_data(kSeq * 2 * 64);
        moksha::SplitMix64 rng(0xA11CE);
        for (size_t i = 0; i < k_data.size(); ++i) {
            k_data[i] = rng.next_f32_01() * 2.f - 1.f;
            v_data[i] = rng.next_f32_01() * 2.f - 1.f;
        }
        std::vector<float> q(hp.d_model), attn(hp.d_model);

        for (moksha_kv_mode_t mode :
             {MOKSHA_KV_FP16, MOKSHA_KV_ROTO4, MOKSHA_KV_TURBO4}) {
            static const char* kModeName[] = {"FP16", "ROTO4", "ROTO3", "TURBO4", "TURBO3"};
            moksha::StaticArena arena;
            CHECK(arena.init(256ULL << 20), "kv arena");
            moksha::KvCache kv;
            CHECK(kv.init(hp, kSeq, mode, arena), "kv init");
            const size_t fp = kv.footprint_bytes();

            // Warm the store path once, then time.
            double best_st = 1e30;
            for (int it = 0; it < 3; ++it) {
                const auto t0 = Clock::now();
                for (uint32_t t = 0; t < kSeq; ++t) {
                    kv.store_kv(0, t, k_data.data() + t * 128, v_data.data() + t * 128);
                }
                const double ms = ms_since(t0);
                if (ms < best_st) best_st = ms;
            }
            const double st_bytes = double(kSeq) * 2 * 64 * 2 * 4.0;  // k+v, 2 heads, fp32 src
            std::printf("  [kv %-6s] store: %u tok in %.2f ms | %.0f ns/tok | %.2f GB/s (src) | foot %.2f MB\n",
                        kModeName[mode], kSeq, best_st, best_st * 1e6 / kSeq,
                        st_bytes / 1e9 / (best_st / 1000.0), fp / 1048576.0);

            // attention_decode over the full 4096 span.
            double best_at = 1e30;
            for (int it = 0; it < 5; ++it) {
                const auto t0 = Clock::now();
                kv.attention_decode(0, kSeq - 1, kernels, pool, q.data(), attn.data());
                const double ms = ms_since(t0);
                if (ms < best_at) best_at = ms;
            }
            // KV read traffic: span * 2 heads * 64 dims * bytes/dim (k+v).
            const size_t per_dim = (mode == MOKSHA_KV_FP16) ? 2u : 2u;
            const double at_bytes = double(kSeq) * 2 * 64 * 2 * per_dim;
            std::printf("  [kv %-6s] attn : span %u in %.2f ms | %.1f ns/attend | %.2f GB/s (kv)\n",
                        kModeName[mode], kSeq, best_at, best_at * 1e6 / kSeq,
                        at_bytes / 1e9 / (best_at / 1000.0));
        }
    }

    moksha_close(ctx);
    (void)std::remove(gguf_s.c_str());
    std::printf("=== COMPONENT PERF HARNESS PASSED ===\n");
    return 0;
}
