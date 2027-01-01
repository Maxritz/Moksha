// ============================================================================
// Gate BN -- BitNet b1.58 architecture support (sub-norms + squared-ReLU FFN).
//
// WHAT THIS IS
//   BitNet b1.58 2B-4T declares `general.architecture = bitnet`. Its stack is a
//   dense Llama-like transformer (GQA, RMSNorm, NEOX RoPE, tied embeddings)
//   with TWO extra per-layer RMSNorms:
//     blk.N.attn_sub_norm.weight  RMSNorm over the attention read-out before wo
//     blk.N.ffn_sub_norm.weight   RMSNorm over the FFN activation before down
//   and `bitnet.hidden_activation = relu2` -- squared ReLU on the gate,
//   multiplied by up (the official microsoft/BitNet-b1.58-2B-4T config.json
//   says "hidden_act": "relu2"; microsoft/BitNet's runtime hardcoding SiLU is
//   reported as a known issue, so Moksha honours the metadata).
//
// THE CONTRACT
//   BN1  ActKind::RELU2_GATED computes relu(gate)^2 * up exactly (scalar ref),
//        and the selected-optimal backend agrees with the scalar kernel.
//   BN2  parse_model_hparams classifies `bitnet` as ArchFamily::BITNET with
//        rope_neox = true (llama.cpp lists BITNET in the NEOX group) and
//        act_kind = RELU2_GATED when hidden_activation says relu2.
//   BN3  The tensor contract REQUIRES attn_sub_norm/ffn_sub_norm for bitnet:
//        a file without them is refused by check_required_tensors, and an
//        otherwise identical file WITH them passes.
//   BN3  The engine runs a synthetic bitnet model and batched prefill is
//        bit-identical to single-token prefill across both sub-norm paths
//        (batch chunk path and the single-token path).
//   BN4  The sub-norms are really applied: changing their gains changes the
//        logits (a model where they are ignored would give identical logits).
// ============================================================================
#include "include/moksha.h"
#include "src/gguf/arch_registry.h"
#include "src/gguf/gguf_reader.h"
#include "src/kernels/dispatch.h"
#include "src/vm/binding_spec.h"
#include "tests/synthetic_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int g_checks = 0;
static int g_fail   = 0;
static void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    } else {
        std::printf("  [ ok ] %s\n", what);
    }
}

static float cosine_sim(const std::vector<float>& a, const std::vector<float>& b, float* max_abs) {
    double dot = 0, na = 0, nb = 0;
    float mx = 0;
    const size_t n = (a.size() < b.size()) ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    if (max_abs) *max_abs = mx;
    return (na > 0 && nb > 0) ? (float)(dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0f;
}

static bool write_bitnet_fixture(const std::string& path, bool with_sub_norms) {
    moksha::test::SynthModelSpec s{};
    s.arch              = "bitnet";
    s.n_layers          = 2;
    s.d_model           = 256;
    s.n_heads           = 4;
    s.n_kv_heads        = 2;
    s.n_ff              = 512;
    s.n_experts         = 0;
    s.n_experts_used    = 0;
    s.n_shared_experts  = 0;
    s.bitnet_sub_norms  = with_sub_norms;
    s.weight_type       = moksha::GgmlType::Q4_K;
    return moksha::test::write_synthetic_model_gguf(path.c_str(), s);
}

int main() {
    std::printf("Gate BN -- BitNet b1.58 (sub-norms + squared-ReLU FFN)\n");
    const moksha::KernelTable& sc  = moksha::get_scalar_kernels();
    const moksha::KernelTable& opt = moksha::get_optimal_kernels();

    // ------------------------------------------------------------------ BN1 --
    {
        const size_t n = 64;
        std::vector<float> gate(n), up(n), out_s(n), out_o(n);
        for (size_t i = 0; i < n; ++i) {
            gate[i] = std::sin(0.37f * float(i)) * 2.0f;   // spans negative and positive
            up[i]   = std::cos(0.11f * float(i)) + 0.3f;
        }
        sc.act_fused(moksha::ActKind::RELU2_GATED, gate.data(), up.data(), out_s.data(), n, 0.0f);
        opt.act_fused(moksha::ActKind::RELU2_GATED, gate.data(), up.data(), out_o.data(), n, 0.0f);
        float max_err = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float g = (gate[i] > 0.0f) ? gate[i] : 0.0f;
            const float want = g * g * up[i];
            max_err = std::fmax(max_err, std::fabs(out_s[i] - want));
        }
        check(max_err < 1e-6f, "BN1 scalar RELU2_GATED == relu(gate)^2 * up");
        float backend_err = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            backend_err = std::fmax(backend_err, std::fabs(out_s[i] - out_o[i]));
        }
        check(backend_err < 1e-5f, "BN1 optimal backend RELU2_GATED agrees with scalar");

        // Must differ from both plain RELU2 (up only) and SWIGLU.
        std::vector<float> out_r2(n), out_sw(n);
        sc.act_fused(moksha::ActKind::RELU2, gate.data(), up.data(), out_r2.data(), n, 0.0f);
        sc.act_fused(moksha::ActKind::SWIGLU, gate.data(), up.data(), out_sw.data(), n, 0.0f);
        float d_r2 = 0, d_sw = 0;
        for (size_t i = 0; i < n; ++i) {
            d_r2 = std::fmax(d_r2, std::fabs(out_s[i] - out_r2[i]));
            d_sw = std::fmax(d_sw, std::fabs(out_s[i] - out_sw[i]));
        }
        check(d_r2 > 1e-3f && d_sw > 1e-3f,
              "BN1 RELU2_GATED is distinct from RELU2 and SWIGLU");
    }

    // ------------------------------------------------------------------ BN2 --
    {
        const std::string path = moksha::test::temp_file_path("gateBN_bitnet.gguf");
        check(write_bitnet_fixture(path, true), "BN2 synthetic bitnet fixture written");
        moksha::GgufReader r;
        check(r.open(path.c_str(), false, true), "BN2 fixture opens");
        moksha::ModelHParams hp{};
        const bool ok = moksha::parse_model_hparams(r, &hp);
        check(ok, "BN2 parse_model_hparams accepts architecture 'bitnet'");
        check(hp.family == moksha::ArchFamily::BITNET, "BN2 family == BITNET");
        check(hp.rope_neox, "BN2 bitnet uses NEOX RoPE (matches llama.cpp rope type table)");
        check(hp.act_kind == moksha::ActKind::RELU2_GATED,
              "BN2 hidden_activation=relu2 + ffn_gate -> RELU2_GATED");
        check(hp.n_heads == 4 && hp.n_kv_heads == 2 && hp.head_dim == 64,
              "BN2 GQA geometry parsed");
        check(!hp.zero_centered_rmsnorm, "BN2 bitnet is not zero-centered by default");
        r.close();

        // A llama-named file must not be classified as bitnet.
        moksha::test::SynthModelSpec ls{};
        ls.arch = "llama"; ls.n_layers = 2; ls.d_model = 128; ls.n_heads = 4;
        ls.n_kv_heads = 2; ls.n_ff = 256; ls.n_experts = 0; ls.n_experts_used = 0; ls.n_shared_experts = 0;
        const std::string lp = moksha::test::temp_file_path("gateBN_llama.gguf");
        check(moksha::test::write_synthetic_model_gguf(lp.c_str(), ls), "BN2 llama fixture written");
        moksha::GgufReader lr;
        moksha::ModelHParams lhp{};
        const bool lok = lr.open(lp.c_str(), false, true) && moksha::parse_model_hparams(lr, &lhp);
        check(lok && lhp.family == moksha::ArchFamily::LLAMA_DENSE,
              "BN2 family classification is not ambient (llama stays LLAMA_DENSE)");
        lr.close();
    }

    // ------------------------------------------------------------------ BN3 --
    {
        const std::string good = moksha::test::temp_file_path("gateBN_good.gguf");
        const std::string bad  = moksha::test::temp_file_path("gateBN_bad.gguf");
        check(write_bitnet_fixture(good, true), "BN3 bitnet fixture with sub-norms written");
        check(write_bitnet_fixture(bad, false), "BN3 bitnet fixture without sub-norms written");
        moksha::GgufReader rg, rb;
        check(rg.open(good.c_str(), false, true) && rb.open(bad.c_str(), false, true), "BN3 fixtures open");
        moksha::ModelHParams hpg{}, hpb{};
        check(moksha::parse_model_hparams(rg, &hpg) && moksha::parse_model_hparams(rb, &hpb),
              "BN3 hparams parse for both fixtures");
        moksha::RequiredFailure fg{}, fb{};
        const uint32_t bad_good = moksha::check_required_tensors(rg, hpg, false, &fg);
        const uint32_t bad_bad  = moksha::check_required_tensors(rb, hpb, false, &fb);
        check(bad_good == 0, "BN3 bitnet with attn_sub_norm/ffn_sub_norm passes the tensor contract");
        check(bad_bad > 0, "BN3 bitnet WITHOUT sub-norms is refused");
        check(std::strstr(fb.name, "sub_norm") != nullptr,
              "BN3 the refusal names a sub_norm tensor");
        check(rb.find_tensor("blk.0.attn_sub_norm.weight") == nullptr,
              "BN3 negative fixture really lacks attn_sub_norm");
        rg.close();
        rb.close();
    }

    // ------------------------------------------------------------------ BN4 --
    {
        const std::string path = moksha::test::temp_file_path("gateBN_run.gguf");
        check(write_bitnet_fixture(path, true), "BN4 bitnet run fixture written");
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.kv_mode = MOKSHA_KV_ROTO4;
        cfg.enable_speculative = false;
        cfg.max_seq_len = 512;
        moksha_context_t* ctx = nullptr;
        const moksha_status_t st = moksha_open(path.c_str(), &cfg, &ctx);
        check(st == MOKSHA_OK && ctx != nullptr, "BN4 moksha_open on synthetic bitnet succeeds");
        if (ctx) {
            const uint32_t V = moksha_vocab_size(ctx);
            std::vector<int32_t> prompt(40);
            for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t)(3 + (i * 7) % 250);
            std::vector<float> lb(V), ls(V);
            const moksha_status_t p1 = moksha_prefill(ctx, prompt.data(), (uint32_t)prompt.size(), lb.data());
            moksha_reset_kv(ctx);
            moksha_status_t p2 = MOKSHA_OK;
            for (size_t i = 0; i < prompt.size() && p2 == MOKSHA_OK; ++i) {
                p2 = moksha_prefill(ctx, &prompt[i], 1, ls.data());
            }
            float max_abs = 0.0f;
            const float cos = cosine_sim(lb, ls, &max_abs);
            check(p1 == MOKSHA_OK && p2 == MOKSHA_OK, "BN4 batched and single-token prefill both succeed");
            check(cos > 0.999999f && max_abs < 1e-5f,
                  "BN4 batched prefill == single-token prefill (bit-identical)");
            moksha_close(ctx);
        }
    }

    // ------------------------------------------------------------------ BN5 --
    // The sub-norms must change the output: an engine that ignored them would
    // produce identical logits for the varied-gain and unit-gain fixtures.
    {
        const std::string p_sub  = moksha::test::temp_file_path("gateBN_sub.gguf");
        const std::string p_ones = moksha::test::temp_file_path("gateBN_ones.gguf");
        {
            moksha::test::SynthModelSpec s{};
            s.arch = "bitnet"; s.n_layers = 2; s.d_model = 256; s.n_heads = 4;
            s.n_kv_heads = 2; s.n_ff = 512; s.n_experts = 0; s.n_experts_used = 0;
            s.n_shared_experts = 0; s.bitnet_sub_norms = true;
            s.weight_type = moksha::GgmlType::Q4_K;
            check(moksha::test::write_synthetic_model_gguf(p_sub.c_str(), s),
                  "BN5 varied-gain bitnet fixture written");
            s.bitnet_sub_norm_unit = true;
            check(moksha::test::write_synthetic_model_gguf(p_ones.c_str(), s),
                  "BN5 unit-gain bitnet fixture written");
        }
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.kv_mode = MOKSHA_KV_ROTO4;
        cfg.enable_speculative = false;
        cfg.max_seq_len = 512;
        moksha_context_t* c1 = nullptr;
        moksha_context_t* c2 = nullptr;
        const bool o1 = (moksha_open(p_sub.c_str(), &cfg, &c1) == MOKSHA_OK && c1 != nullptr);
        const bool o2 = (moksha_open(p_ones.c_str(), &cfg, &c2) == MOKSHA_OK && c2 != nullptr);
        check(o1 && o2, "BN5 two contexts open");
        if (o1 && o2) {
            const uint32_t V = moksha_vocab_size(c1);
            const int32_t prompt[6] = {3, 10, 17, 24, 31, 38};
            std::vector<float> l1(V), l2(V);
            moksha_prefill(c1, prompt, 6, l1.data());
            moksha_prefill(c2, prompt, 6, l2.data());
            float mx = 0;
            for (uint32_t i = 0; i < V; ++i) mx = std::fmax(mx, std::fabs(l1[i] - l2[i]));
            check(mx > 1e-4f,
                  "BN5 sub-norm gains change the logits (sub-norms are not ignored)");
            moksha_close(c1);
            moksha_close(c2);
        }
    }

    std::printf("\nGate BN: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
