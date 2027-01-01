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
//   2. sampler   : full-stack sample_logits ns/sample (top-k/top-p/min-p/XTC)
//   3. kv cache  : store_kv GB/s + attention_decode GB/s per KV mode
//   4. loader    : moksha_open wall time + parse MB/s (synthetic GGUF)
//   5. MoE exec  : synthetic 8-expert/top-2 MoE prefill + decode tok/s, slot hits
//   6. server    : in-process OpenAI server: /health req/s, /v1/completions latency
//
// Run: build-win/bin/test_component_perf.exe
// ============================================================================
#include "include/moksha.h"
#include "src/core/topology.h"
#include "src/gguf/gguf_reader.h"
#include "src/kernels/dispatch.h"
#include "src/kv/kv_cache.h"
#include "src/tokenizer/sampler.h"
#include "src/pal/pal.h"
#include "src/server/chat_template.h"
#include "src/server/json.h"
#include "src/server/openai_server.h"
#include "tests/synthetic_gguf.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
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

    // ------------------------------------------------------------------
    // 5. MoE exec: synthetic 2-layer 8-expert/top-2 MoE model: prefill +
    //    decode throughput and expert-routing counters.
    // ------------------------------------------------------------------
    {
        const std::string moe_s = moksha::test::temp_file_path("moksha_cperf_moe.gguf");
        moksha::test::SynthModelSpec mspec{};
        mspec.arch             = "qwen3moe";
        mspec.n_layers         = 2;
        mspec.d_model          = 256;
        mspec.n_heads          = 4;
        mspec.n_kv_heads       = 2;
        mspec.head_dim_override = 64;
        mspec.n_ff             = 512;
        mspec.n_ff_exp         = 256;
        mspec.n_experts        = 8;
        mspec.n_experts_used   = 2;
        mspec.n_shared_experts = 1;
        CHECK(moksha::test::write_synthetic_model_gguf(moe_s.c_str(), mspec), "moe synth gguf");

        moksha_config_t mcfg;
        moksha_default_config(&mcfg);
        mcfg.n_compute_threads = n_threads;
        mcfg.enable_speculative = false;
        mcfg.max_seq_len        = 512;
        moksha_context_t* mctx = nullptr;
        CHECK(moksha_open(moe_s.c_str(), &mcfg, &mctx) == MOKSHA_OK, "moe context open");
        std::vector<float> mlogits(moksha_vocab_size(mctx));
        const int32_t toks[32] = {3,10,17,24,31,38,45,52,59,66,73,80,87,94,101,108,
                                    5,12,19,26,33,40,47,54,61,68,75,82,89,96,103,110};
        // warmup
        CHECK(moksha_prefill(mctx, toks, 32, mlogits.data()) == MOKSHA_OK, "moe warmup prefill");
        moksha_reset_kv(mctx);
        const auto mt0 = Clock::now();
        CHECK(moksha_prefill(mctx, toks, 32, mlogits.data()) == MOKSHA_OK, "moe prefill");
        const double mpre_ms = ms_since(mt0);

        const auto md0 = Clock::now();
        for (int i = 0; i < 16; ++i) {
            CHECK(moksha_decode_step(mctx, toks[i], mlogits.data()) == MOKSHA_OK, "moe decode");
        }
        const double mdec_ms = ms_since(md0);
        moksha_stats_t mst;
        moksha_get_stats(mctx, &mst);
        std::printf("  [moe     ] prefill 32 tok in %.2f ms (%.0f tok/s) | decode 16 tok in %.2f ms (%.0f tok/s) | slot hits %llu misses %llu\n",
                    mpre_ms, 32.0 / (mpre_ms / 1000.0), mdec_ms, 16.0 / (mdec_ms / 1000.0),
                    (unsigned long long)mst.physical_slot_hits, (unsigned long long)mst.physical_slot_misses);
        moksha_close(mctx);
        (void)std::remove(moe_s.c_str());
    }

    // ------------------------------------------------------------------
    // 6. Server: OpenAI-compatible HTTP server in-process (Windows
    //    implementation via http_win32.cpp). Measure request parsing +
    //    dispatch + response rendering for /health and /v1/completions.
    // ------------------------------------------------------------------
    {
        moksha_config_t scfg;
        moksha_default_config(&scfg);
        scfg.n_compute_threads = n_threads;
        scfg.enable_speculative = false;
        scfg.max_seq_len        = 512;
        moksha_context_t* sctx = nullptr;
        CHECK(moksha_open(gguf_s.c_str(), &scfg, &sctx) == MOKSHA_OK, "server ctx open");

        moksha::server::ServerOptions opts;
        opts.model_path = gguf_s.c_str();
        opts.model_id   = "cperf";
        opts.host       = "127.0.0.1";
        opts.port       = 0;
        opts.max_tokens_cap     = 8;
        opts.default_max_tokens = 1;

        moksha::server::OpenAIServer server;
        char serr[256] = {0};
        CHECK(server.start(sctx, opts, serr, sizeof(serr)), "server start");
        const uint16_t sport = server.port();
        std::thread serve_th([&server]() { server.serve_loop(); });

#if defined(_WIN32)
        WSADATA wsa{};
        (void)::WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
        auto http_call = [](uint16_t port, const char* method, const char* path,
                             const char* body) -> std::pair<int, std::string> {
            int fd = -1;
            for (int attempt = 0; attempt < 200 && fd < 0; ++attempt) {
#if defined(_WIN32)
                SOCKET s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
                if (s == INVALID_SOCKET) break;
                sockaddr_in a{};
                a.sin_family = AF_INET;
                a.sin_port   = htons(port);
                a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) fd = static_cast<int>(s);
                else { ::closesocket(s); ::Sleep(2); }
#else
                int s = ::socket(AF_INET, SOCK_STREAM, 0);
                if (s < 0) break;
                sockaddr_in a{};
                a.sin_family = AF_INET;
                a.sin_port   = htons(port);
                a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) fd = s;
                else { ::close(s); ::usleep(2000); }
#endif
            }
            if (fd < 0) return {-1, ""};
            std::string req;
            req += method; req += " "; req += path; req += " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
            if (body) {
                req += "Content-Type: application/json\r\nContent-Length: ";
                req += std::to_string(std::strlen(body));
                req += "\r\n";
            }
            req += "\r\n";
            if (body) req += body;
            size_t off = 0;
            while (off < req.size()) {
#if defined(_WIN32)
                const int n = ::send(static_cast<SOCKET>(fd), req.data() + off, (int)(req.size() - off), 0);
#else
                const int n = (int)::send(fd, req.data() + off, req.size() - off, 0);
#endif
                if (n <= 0) break;
                off += (size_t)n;
            }
            std::string raw;
            char buf[4096];
            for (;;) {
#if defined(_WIN32)
                const int n = ::recv(static_cast<SOCKET>(fd), buf, sizeof(buf), 0);
#else
                const int n = (int)::recv(fd, buf, sizeof(buf), 0);
#endif
                if (n <= 0) break;
                raw.append(buf, (size_t)n);
            }
#if defined(_WIN32)
            ::closesocket(static_cast<SOCKET>(fd));
#else
            ::close(fd);
#endif
            int status = 0;
            const size_t sp = raw.find(' ');
            if (sp != std::string::npos) status = std::atoi(raw.c_str() + sp + 1);
            const size_t hdr = raw.find("\r\n\r\n");
            return {status, hdr == std::string::npos ? raw : raw.substr(hdr + 4)};
        };

        // Warm-up one of each so lazy allocations are not timed.
        {
            auto h = http_call(sport, "GET", "/health", nullptr);
            CHECK(h.first == 200, "server /health warmup");
        }
        constexpr int kHealthIters = 200;
        const auto ht0 = Clock::now();
        for (int i = 0; i < kHealthIters; ++i) {
            auto h = http_call(sport, "GET", "/health", nullptr);
            CHECK(h.first == 200, "server /health");
        }
        const double hms = ms_since(ht0);
        std::printf("  [server  ] GET /health: %d req in %.2f ms | %.1f us/req | %.0f req/s\n",
                    kHealthIters, hms, hms * 1000.0 / kHealthIters, kHealthIters / (hms / 1000.0));

        const char* cbody = "{\"model\":\"cperf\",\"prompt\":\"the model\",\"max_tokens\":1,\"temperature\":0}";
        constexpr int kCompIters = 10;
        std::vector<double> comp_us;
        for (int i = 0; i < kCompIters; ++i) {
            const auto t0 = Clock::now();
            auto r = http_call(sport, "POST", "/v1/completions", cbody);
            CHECK(r.first == 200, "server /v1/completions");
            comp_us.push_back(ms_since(t0) * 1000.0);
        }
        std::sort(comp_us.begin(), comp_us.end());
        std::printf("  [server  ] POST /v1/completions (max_tokens=1): %d req | median %.1f us | %.0f req/s\n",
                    kCompIters, comp_us[comp_us.size() / 2], 1e6 / comp_us[comp_us.size() / 2]);

        server.request_stop();
        serve_th.join();
#if defined(_WIN32)
        ::WSACleanup();
#endif
        moksha_close(sctx);
    }

    // ------------------------------------------------------------------
    // 7. ThreadPool: empty-task dispatch latency, barrier cost, scaling
    //    across 1/2/4/6/12 threads, and the dispatch-latency histogram.
    // ------------------------------------------------------------------
    {
        static std::atomic<uint64_t> g_sink{0};
        auto noop = [](uint32_t, uint32_t, void*) noexcept {};
        // Fixed total workload across all threads: 48 tiles x 100k FMA iters.
        auto work = [](uint32_t, uint32_t, void*) noexcept {
            float a = 1.0f, b = 1.000001f;
            for (int i = 0; i < 100000; ++i) { a = a * b + 0.0000001f; }
            if (a == 1234.5f) g_sink.fetch_add(1);
        };
        constexpr uint32_t kWorkTiles = 48;
        double t1_work_ms = 0.0;
        for (uint32_t thr : {1u, 2u, 4u, 6u, 12u}) {
            moksha::ThreadPool pool;
            CHECK(pool.init(thr), "threadpool init");

            // Empty single-tile dispatch (calling thread only: trivial early path).
            moksha::threadpool_reset_stats();
            constexpr int kEmptyIters = 2000;
            const auto e0 = Clock::now();
            for (int i = 0; i < kEmptyIters; ++i) pool.parallel_for_tiles(1u, noop, nullptr);
            const double empty_us = ms_since(e0) * 1000.0 / kEmptyIters;

            // Barrier cost: one dispatch with `thr` no-op tiles (full wake + sync).
            constexpr int kBarIters = 2000;
            const auto b0 = Clock::now();
            for (int i = 0; i < kBarIters; ++i) pool.parallel_for_tiles(thr, noop, nullptr);
            const double barrier_us = ms_since(b0) * 1000.0 / kBarIters;

            uint64_t buckets[moksha::kThreadPoolLatencyBuckets] = {};
            uint64_t max_ns = 0, total_ns = 0, ndisp = 0, nfutex = 0;
            moksha::threadpool_latency_histogram(buckets, &max_ns, &total_ns);
            moksha::threadpool_stats(&ndisp, &nfutex);
            CHECK(ndisp == (uint64_t)(kEmptyIters + kBarIters), "threadpool dispatch counter");

            // Compute-bound scaling over a fixed total workload.
            constexpr int kWorkIters = 5;
            const auto w0 = Clock::now();
            for (int i = 0; i < kWorkIters; ++i) pool.parallel_for_tiles(kWorkTiles, work, nullptr);
            const double wms = ms_since(w0) / kWorkIters;
            if (thr == 1) t1_work_ms = wms;
            std::printf("  [tp %2u T] empty(1 tile) %.2f us | barrier(%u tiles) %.2f us | work %u tiles %.3f ms (%.2fx) | hist_ns =",
                        thr, empty_us, thr, barrier_us, kWorkTiles, wms, t1_work_ms / wms);
            for (uint32_t b = 0; b < moksha::kThreadPoolLatencyBuckets; ++b) {
                std::printf(" %llu", (unsigned long long)buckets[b]);
            }
            std::printf("\n");
            pool.shutdown();
        }
        (void)g_sink.load();
    }

    // ------------------------------------------------------------------
    // 8. PAL microbenchmarks: monotonic_ns overhead, mmap/pread throughput,
    //    futex wake round-trip. Covers COMPONENT_AUDIT §1.1/§1.2 items.
    // ------------------------------------------------------------------
    {
        constexpr int kClockIters = 1000000;
        uint64_t cs = 0;
        const auto ct0 = Clock::now();
        for (int i = 0; i < kClockIters; ++i) cs += moksha::pal::monotonic_ns();
        const double cns = ms_since(ct0) * 1e6 / kClockIters;
        CHECK(cs != 0, "monotonic_ns sink");
        std::printf("  [pal     ] monotonic_ns: %.1f ns/call\n", cns);

        // mmap + pread throughput on a 16 MiB temp file.
        const std::string pal_path = moksha::test::temp_file_path("moksha_cperf_pal.bin");
        constexpr size_t kPalBytes = 16u << 20;
        {
            FILE* f = std::fopen(pal_path.c_str(), "wb");
            std::vector<uint8_t> chunk(1u << 20);
            for (size_t i = 0; i < chunk.size(); ++i) chunk[i] = (uint8_t)(i * 131u + 7u);
            bool ok = f != nullptr;
            for (size_t off = 0; ok && off < kPalBytes; off += chunk.size()) {
                ok = std::fwrite(chunk.data(), 1, chunk.size(), f) == chunk.size();
            }
            if (f) std::fclose(f);
            CHECK(ok, "pal bench file write");
        }
        moksha::pal::FileHandle fh{};
        CHECK(moksha::pal::file_open(pal_path.c_str(), /*enable_mmap=*/true, /*try_direct_io=*/false, &fh),
              "pal file_open");
        if (fh.mapped_base) {
            uint64_t sink = 0;
            double best_gbs = 0;
            for (int it = 0; it < 5; ++it) {
                const auto t0 = Clock::now();
                const uint8_t* p = static_cast<const uint8_t*>(fh.mapped_base);
                for (size_t i = 0; i < kPalBytes; i += 64) sink += p[i];
                const double ms = ms_since(t0);
                const double gbs = (double)kPalBytes / 1e9 / (ms / 1000.0);
                if (gbs > best_gbs) best_gbs = gbs;
            }
            std::printf("  [pal     ] mmap read: %.2f MiB in best run | %.2f GB/s (sum sink=%llu)\n",
                        kPalBytes / 1048576.0, best_gbs, (unsigned long long)sink);
        } else {
            std::printf("  [pal     ] mmap read: not available (no mapped_base)\n");
        }
        {
            std::vector<uint8_t> buf(1u << 20);
            double best_gbs = 0;
            bool ok = true;
            for (int it = 0; it < 5; ++it) {
                const auto t0 = Clock::now();
                for (size_t off = 0; off < kPalBytes; off += buf.size()) {
                    ok &= moksha::pal::file_pread_sync(&fh, buf.data(), buf.size(), off, false);
                }
                const double ms = ms_since(t0);
                const double gbs = (double)kPalBytes / 1e9 / (ms / 1000.0);
                if (gbs > best_gbs) best_gbs = gbs;
            }
            CHECK(ok, "pal file_pread_sync");
            std::printf("  [pal     ] pread(1 MiB chunks): %.2f MiB | %.2f GB/s\n",
                        kPalBytes / 1048576.0, best_gbs);
        }
        moksha::pal::file_close(&fh);
        (void)std::remove(pal_path.c_str());

        // futex wake round-trip (two threads ping-pong).
        {
            std::atomic<uint32_t> turn{0};
            std::atomic<bool> ready{false};
            constexpr int kPingPong = 2000;
            auto wait_until = [&turn](uint32_t want) {
                for (;;) {
                    const uint32_t v = turn.load(std::memory_order_acquire);
                    if (v == want) return;
                    moksha::pal::futex_wait(reinterpret_cast<volatile uint32_t*>(&turn), v);
                }
            };
            std::thread worker([&]() {
                ready.store(true, std::memory_order_release);
                for (int i = 0; i < kPingPong; ++i) {
                    const uint32_t want = (uint32_t)(2 * i + 1);
                    wait_until(want);
                    turn.store(want + 1, std::memory_order_release);
                    moksha::pal::futex_wake_one(reinterpret_cast<volatile uint32_t*>(&turn));
                }
            });
            while (!ready.load(std::memory_order_acquire)) {}
            const auto ft0 = Clock::now();
            for (int i = 0; i < kPingPong; ++i) {
                const uint32_t want = (uint32_t)(2 * i + 1);
                turn.store(want, std::memory_order_release);
                moksha::pal::futex_wake_one(reinterpret_cast<volatile uint32_t*>(&turn));
                wait_until(want + 1);
            }
            worker.join();
            const double ns = ms_since(ft0) * 1e6 / (2.0 * kPingPong);
            std::printf("  [pal     ] futex ping-pong: %.0f ns per wake round-trip\n", ns);
        }
    }

    // ------------------------------------------------------------------
    // 9. Server parse / render cost: JSON chat request parse, chat
    //    template render and JSON response writer.
    // ------------------------------------------------------------------
    {
        const char* chat_req =
            "{\"model\":\"m\",\"messages\":["
            "{\"role\":\"system\",\"content\":\"You are a helpful assistant.\"},"
            "{\"role\":\"user\",\"content\":\"Explain Hadamard KV caches and quantization in detail.\"}],"
            "\"temperature\":0.7,\"top_p\":0.95,\"max_tokens\":256,\"stream\":false}";
        const size_t req_len = std::strlen(chat_req);
        constexpr int kParseIters = 50000;
        char jerr[128];
        moksha::json::Doc doc;
        const auto jp0 = Clock::now();
        for (int i = 0; i < kParseIters; ++i) {
            CHECK(doc.parse(chat_req, req_len, jerr, sizeof(jerr)), "server JSON parse");
            doc.reset();
        }
        const double jpns = ms_since(jp0) * 1e6 / kParseIters;
        std::printf("  [server  ] JSON parse %.0f B request: %.0f ns/req (%.0f MB/s)\n",
                    (double)req_len, jpns, (double)req_len / (jpns * 1e-9) / 1e6);

        const char sys_c[] = "You are a helpful assistant.";
        const char usr_c[] = "Explain Hadamard KV caches and quantization in detail.";
        const moksha::server::MessageIn msgs[2] = {
            {"system", 6, sys_c, sizeof(sys_c) - 1},
            {"user", 4, usr_c, sizeof(usr_c) - 1},
        };
        moksha::server::RenderOptions ropts{};
        moksha::server::StringBuilder sb;
        constexpr int kRenderIters = 50000;
        size_t rendered_len = 0;
        const auto rr0 = Clock::now();
        for (int i = 0; i < kRenderIters; ++i) {
            sb.len = 0;
            CHECK(moksha::server::render(msgs, 2, moksha::server::ChatStyle::ChatML, ropts, &sb, nullptr),
                  "chat template render");
            rendered_len = sb.len;
        }
        const double rrns = ms_since(rr0) * 1e6 / kRenderIters;
        sb.destroy();
        std::printf("  [server  ] chat template render (%zu B, ChatML): %.0f ns/req\n", rendered_len, rrns);

        constexpr int kWriteIters = 50000;
        const char* tok_txt = " Paris is the capital of France.";
        moksha::json::Writer w;
        const auto jw0 = Clock::now();
        for (int i = 0; i < kWriteIters; ++i) {
            w.clear();
            w.raw("{\"id\":\"cmpl-0001\",\"object\":\"text_completion\",\"created\":1700000000,");
            w.raw("\"model\":\"cperf\",\"choices\":[{\"index\":0,\"text\":");
            w.write_string(tok_txt, std::strlen(tok_txt));
            w.raw(",\"logprobs\":null,\"finish_reason\":\"length\"}],");
            w.raw("\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":8,\"total_tokens\":19}}");
        }
        const size_t resp_len = w.size();
        const double jwns = ms_since(jw0) * 1e6 / kWriteIters;
        std::printf("  [server  ] JSON response write (%zu B): %.0f ns/req\n", resp_len, jwns);
    }

    (void)std::remove(gguf_s.c_str());
    std::printf("=== COMPONENT PERF HARNESS PASSED ===\n");
    return 0;
}
