#include "include/moksha.h"
#include "src/pal/pal.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double ms_since(uint64_t t0) { return (double)(moksha::pal::monotonic_ns() - t0) * 1e-6; }

static void usage() {
    std::fprintf(stderr,
        "usage: moksha-perf-harness --model <gguf> [--threads N] [--ctx N] [--prefill N] [--decode N] [--prompt \"text\"] [--no-spec]\n");
}

int main(int argc, char** argv) {
    std::string model, prompt = "Hello, how are you?";
    uint32_t threads = 4, ctx_len = 4096, n_prefill = 0, n_decode = 32;
    bool no_spec = true;
    bool vulkan_uma = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i+1 < argc) model = argv[++i];
        else if (std::strcmp(argv[i], "--prompt") == 0 && i+1 < argc) prompt = argv[++i];
        else if (std::strcmp(argv[i], "--threads") == 0 && i+1 < argc) threads = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ctx") == 0 && i+1 < argc) ctx_len = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--prefill") == 0 && i+1 < argc) n_prefill = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--decode") == 0 && i+1 < argc) n_decode = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--no-spec") == 0) no_spec = true;
        else if (std::strcmp(argv[i], "--vulkan-uma") == 0) vulkan_uma = true;
        else if (std::strcmp(argv[i], "--help") == 0) { usage(); return 0; }
    }
    if (model.empty()) { usage(); return 2; }

    std::fprintf(stderr, "=== Moksha perf harness ===\n");
    std::fprintf(stderr, "model: %s\n", model.c_str());
    std::fprintf(stderr, "threads=%u ctx=%u decode=%u no_spec=%d vulkan_uma=%d\n", threads, ctx_len, n_decode, (int)no_spec, (int)vulkan_uma);

    moksha_config_t cfg{};
    moksha_default_config(&cfg);
    cfg.n_compute_threads = threads;
    cfg.max_seq_len = ctx_len;
    cfg.enable_speculative = no_spec ? false : true;
    cfg.enable_vulkan_uma = vulkan_uma;

    uint64_t t0 = moksha::pal::monotonic_ns();
    moksha_mem_plan_t plan{};
    moksha_status_t ps = moksha_plan_memory(model.c_str(), &cfg, &plan);
    double plan_ms = ms_since(t0);
    std::fprintf(stderr, "[STAGE] plan_memory: %.2f ms status=%d\n", plan_ms, (int)ps);
    if (ps == MOKSHA_OK) {
        std::fprintf(stderr, "  weights=%llu MB kv=%llu MB arena=%llu MB regime=%d\n",
            (unsigned long long)(plan.weights_bytes/1024/1024),
            (unsigned long long)(plan.kv_cache_bytes/1024/1024),
            (unsigned long long)(plan.arena_capacity_bytes/1024/1024),
            (int)plan.paged_regime);
    }

    t0 = moksha::pal::monotonic_ns();
    moksha_context_t* ctx = nullptr;
    moksha_status_t os = moksha_open(model.c_str(), &cfg, &ctx);
    double open_ms = ms_since(t0);
    std::fprintf(stderr, "[STAGE] open: %.2f ms status=%d\n", open_ms, (int)os);
    if (os != MOKSHA_OK || !ctx) {
        std::fprintf(stderr, "open failed: %s\n", moksha_status_string(os));
        return 1;
    }
    const char* warns = moksha_open_warnings(ctx);
    if (warns && warns[0]) std::fprintf(stderr, "[WARN] %s\n", warns);

    // tokenize prompt via simple fallback: use prefill on prompt bytes? No - need tokenizer.
    // Use moksha C API doesn't expose tokenize directly; run through prefill by encoding manually is hard.
    // So we prefill a small synthetic token list (BOS + prompt-like ids) for measurement.
    // Better: use the server/cli path. Instead, measure decode-only by prefilling 1 token.
    std::vector<int32_t> prompt_tokens;
    // simple: use token 1 as BOS-like seed; real prompt tokenization not exposed in C ABI here.
    prompt_tokens.push_back(1);
    for (int i = 0; i < 7; ++i) prompt_tokens.push_back(100 + i);
    if (n_prefill > 0 && n_prefill < prompt_tokens.size()) prompt_tokens.resize(n_prefill);
    if (n_prefill > prompt_tokens.size()) {
        while (prompt_tokens.size() < n_prefill) prompt_tokens.push_back((int32_t)(100 + (prompt_tokens.size()%1000)));
    }

    t0 = moksha::pal::monotonic_ns();
    moksha_status_t pfs = moksha_prefill(ctx, prompt_tokens.data(), (uint32_t)prompt_tokens.size(), nullptr);
    double prefill_ms = ms_since(t0);
    std::fprintf(stderr, "[STAGE] prefill: %.2f ms tokens=%zu tok/s=%.2f status=%d\n",
        prefill_ms, prompt_tokens.size(), prompt_tokens.size() / (prefill_ms/1000.0), (int)pfs);

    // decode loop
    std::vector<int32_t> generated;
    int32_t cur = prompt_tokens.back();
    uint64_t t_decode0 = moksha::pal::monotonic_ns();
    double first_token_ms = 0.0;
    for (uint32_t i = 0; i < n_decode; ++i) {
        float logits_stack[1]; // not used directly; we use greedy via decode_speculative path
        (void)logits_stack;
        uint64_t t_step = moksha::pal::monotonic_ns();
        int32_t accepted[8] = {};
        int32_t nacc = moksha_decode_speculative(ctx, cur, nullptr, accepted, 8);
        int32_t next = (nacc > 0) ? accepted[nacc-1] : -1;
        double step_ms = ms_since(t_step);
        if (i == 0) first_token_ms = ms_since(t_decode0);
        if (next < 0) {
            std::fprintf(stderr, "[STAGE] decode_step_%u: error %d\n", i, (int)next);
            break;
        }
        generated.push_back(next);
        cur = next;
        if (i < 5 || i == n_decode-1) {
            std::fprintf(stderr, "[STAGE] decode_step[%u]: %.2f ms token=%d\n", i, step_ms, (int)next);
        }
    }
    double decode_ms = ms_since(t_decode0);
    double decode_tps = generated.empty() ? 0.0 : (double)generated.size() / (decode_ms/1000.0);

    std::fprintf(stderr, "\n=== SUMMARY ===\n");
    std::fprintf(stderr, "open_ms=%.2f\n", open_ms);
    std::fprintf(stderr, "plan_ms=%.2f\n", plan_ms);
    std::fprintf(stderr, "prefill_tokens=%zu prefill_ms=%.2f prefill_tok_s=%.2f\n", prompt_tokens.size(), prefill_ms, prompt_tokens.size()/(prefill_ms/1000.0));
    std::fprintf(stderr, "decode_tokens=%zu decode_ms=%.2f decode_tok_s=%.2f first_token_ms=%.2f\n", generated.size(), decode_ms, decode_tps, first_token_ms);

    moksha_close(ctx);
    return 0;
}
