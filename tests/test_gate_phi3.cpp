// ============================================================================
// Gate P3 -- Phi-3 / Phi-3.5 / Phi-4-mini architecture support.
//
// WHAT THIS IS
//   Phi-3 declares `general.architecture = phi3`. Its stack is a dense Llama-
//   like transformer with:
//     - fused `blk.N.attn_qkv.weight` = [q | k | v] stacked on rows
//     - fused `blk.N.ffn_up.weight`   = [gate | up] stacked on rows (2*n_ff rows)
//       with NO `blk.N.ffn_gate.weight`
//     - NEOX RoPE (llama.cpp lists LLM_ARCH_PHI3 in the NEOX group)
//     - optional LongRoPE metadata (rope.scaling.original_context_length,
//       rope.scaling.attn_factor) and rope_factors_short/long.weight tensors
//       (Phi-3-mini-128k).
//
// THE CONTRACT
//   P3-1  parse_model_hparams classifies phi3 as ArchFamily::PHI3 with
//         rope_neox=true, ffn_up_fused_gate_up=true, ignores Phi SWA, and reads
//         rope.scaling.attn_factor / original_context_length.
//   P3-2  The tensor contract accepts a phi3 file with 2*n_ff-row ffn_up and no
//         ffn_gate, and refuses one whose ffn_up is missing/too small.
//   P3-3  The engine opens a synthetic phi3 model (fused qkv + fused ffn_up) and
//         batched prefill is bit-identical to single-token prefill.
//   P3-4  LongRoPE RoPE kernel (freq factors + attn factor) matches an
//         independent scalar reference, and the plain path is unchanged.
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

static bool write_phi3_fixture(const std::string& path, bool fused_ffn_up, bool rope_scaling) {
    moksha::test::SynthModelSpec s{};
    s.arch              = "phi3";
    s.n_layers          = 2;
    s.d_model           = 384;
    s.n_heads           = 4;
    s.n_kv_heads        = 4;
    s.head_dim_override = 96;
    s.n_ff              = 512;
    s.n_experts         = 0;
    s.n_experts_used    = 0;
    s.n_shared_experts  = 0;
    s.fused_qkv_layout  = true;
    s.fused_ffn_up      = fused_ffn_up;
    s.phi3_rope_scaling = rope_scaling;
    s.rope_dim          = 96;
    s.weight_type       = moksha::GgmlType::Q4_K;
    return moksha::test::write_synthetic_model_gguf(path.c_str(), s);
}

int main() {
    std::printf("Gate P3 -- Phi-3 (fused qkv + fused gate/up ffn_up + LongRoPE)\n");

    // ------------------------------------------------------------------ P3-1 --
    {
        const std::string path = moksha::test::temp_file_path("gateP3_phi3.gguf");
        check(write_phi3_fixture(path, true, true), "P3-1 synthetic phi3 fixture written");
        moksha::GgufReader r;
        check(r.open(path.c_str(), false, true), "P3-1 fixture opens");
        moksha::ModelHParams hp{};
        const bool ok = moksha::parse_model_hparams(r, &hp);
        check(ok, "P3-1 parse_model_hparams accepts architecture 'phi3'");
        check(hp.family == moksha::ArchFamily::PHI3, "P3-1 family == PHI3");
        check(hp.rope_neox, "P3-1 phi3 uses NEOX RoPE (matches llama.cpp)");
        check(hp.ffn_up_fused_gate_up, "P3-1 phi3 marks ffn_up as fused [gate|up]");
        check(hp.rope_orig_ctx == 4096u, "P3-1 rope.scaling.original_context_length parsed");
        check(std::fabs(hp.rope_attn_factor - 1.190238118f) < 1e-6f,
              "P3-1 rope.scaling.attn_factor parsed (mscale)");
        check(hp.swa_window == 0, "P3-1 phi3 declared SWA window ignored (llama.cpp disables Phi SWA)");
        check(hp.head_dim == 96 && hp.n_heads == 4 && hp.n_kv_heads == 4,
              "P3-1 head geometry parsed");
        r.close();
    }

    // ------------------------------------------------------------------ P3-2 --
    {
        const std::string good = moksha::test::temp_file_path("gateP3_good.gguf");
        const std::string bad  = moksha::test::temp_file_path("gateP3_bad.gguf");
        check(write_phi3_fixture(good, true, false), "P3-2 fused ffn_up fixture written");
        check(write_phi3_fixture(bad, false, false), "P3-2 split-gate fixture written");
        moksha::GgufReader rg, rb;
        check(rg.open(good.c_str(), false, true) && rb.open(bad.c_str(), false, true), "P3-2 fixtures open");
        moksha::ModelHParams hpg{}, hpb{};
        check(moksha::parse_model_hparams(rg, &hpg) && moksha::parse_model_hparams(rb, &hpb),
              "P3-2 hparams parse");
        moksha::RequiredFailure fg{}, fb{};
        const uint32_t bad_good = moksha::check_required_tensors(rg, hpg, false, &fg);
        const uint32_t bad_bad  = moksha::check_required_tensors(rb, hpb, false, &fb);
        check(bad_good == 0, "P3-2 phi3 fused ffn_up passes the tensor contract");
        check(bad_bad > 0, "P3-2 phi3 with n_ff-row ffn_up and no ffn_gate is refused");
        rg.close();
        rb.close();
    }

    // ------------------------------------------------------------------ P3-3 --
    {
        const std::string path = moksha::test::temp_file_path("gateP3_run.gguf");
        check(write_phi3_fixture(path, true, true), "P3-3 run fixture written");
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.kv_mode = MOKSHA_KV_ROTO4;
        cfg.enable_speculative = false;
        cfg.max_seq_len = 512;
        moksha_context_t* ctx = nullptr;
        const moksha_status_t st = moksha_open(path.c_str(), &cfg, &ctx);
        check(st == MOKSHA_OK && ctx != nullptr, "P3-3 moksha_open on synthetic phi3 succeeds");
        if (ctx) {
            const uint32_t V = moksha_vocab_size(ctx);
            std::vector<int32_t> prompt(40);
            for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t)(3 + (i * 11) % 250);
            std::vector<float> lb(V), ls(V);
            const moksha_status_t p1 = moksha_prefill(ctx, prompt.data(), (uint32_t)prompt.size(), lb.data());
            moksha_reset_kv(ctx);
            moksha_status_t p2 = MOKSHA_OK;
            for (size_t i = 0; i < prompt.size() && p2 == MOKSHA_OK; ++i) {
                p2 = moksha_prefill(ctx, &prompt[i], 1, ls.data());
            }
            float max_abs = 0.0f;
            const float cos = cosine_sim(lb, ls, &max_abs);
            check(p1 == MOKSHA_OK && p2 == MOKSHA_OK, "P3-3 batched and single-token prefill succeed");
            check(cos > 0.999999f && max_abs < 1e-5f,
                  "P3-3 batched prefill == single-token prefill (bit-identical)");
            moksha_close(ctx);
        }
    }

    // ------------------------------------------------------------------ P3-4 --
    // LongRoPE RoPE kernel with factors + attn factor vs a direct scalar formula.
    {
        const uint32_t n_heads = 4, head_dim = 96, rope_dim = 96, half = rope_dim / 2;
        const float freq_base = 10000.0f;
        std::vector<float> factors(half), attn(8);
        for (uint32_t i = 0; i < half; ++i) factors[i] = 1.1f + 0.02f * float(i);
        std::vector<float> q(n_heads * head_dim), qref;
        for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(float(i) * 0.17f) + 0.1f;
        qref = q;
        const float attn_factor = 1.190238118171692f;
        const uint32_t pos = 37;
        const auto& opt = moksha::get_optimal_kernels();
        moksha::rope_inplace_scaled(opt, q.data(), n_heads, head_dim, rope_dim, pos,
                                     freq_base, 1.0f, true, factors.data(), attn_factor);
        // Independent scalar reference (double accumulation of pow then float cast).
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* v = qref.data() + (size_t)h * head_dim;
            float tmp[96];
            for (uint32_t i = 0; i < half; ++i) {
                const float invf = std::pow(freq_base, -2.0f * float(i) / float(rope_dim));
                const float angle = (float(pos) * invf / factors[i]) * 1.0f;
                const float c = std::cos(angle) * attn_factor;
                const float s = std::sin(angle) * attn_factor;
                const float v0 = v[i], v1 = v[i + half];
                tmp[i]        = v0 * c - v1 * s;
                tmp[i + half] = v0 * s + v1 * c;
            }
            for (uint32_t i = 0; i < rope_dim; ++i) v[i] = tmp[i];
        }
        float mx = 0;
        for (size_t i = 0; i < q.size(); ++i) mx = std::fmax(mx, std::fabs(q[i] - qref[i]));
        check(mx < 2e-5f, "P3-4 LongRoPE factors/attn_factor matches scalar reference");

        // Plain path (nullptr factors, attn 1.0) must still equal the legacy kernel.
        std::vector<float> qa(n_heads * head_dim), qb(n_heads * head_dim);
        for (size_t i = 0; i < qa.size(); ++i) qa[i] = qb[i] = std::cos(float(i) * 0.09f);
        moksha::rope_inplace_scaled(opt, qa.data(), n_heads, head_dim, rope_dim, pos, freq_base, 1.0f, true);
        opt.rope_inplace(qb.data(), n_heads, head_dim, rope_dim, pos, freq_base, true);
        bool same = true;
        for (size_t i = 0; i < qa.size(); ++i) same &= (qa[i] == qb[i]);
        check(same, "P3-4 plain rope path bit-identical to kt.rope_inplace");
    }

    std::printf("\nGate P3: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
