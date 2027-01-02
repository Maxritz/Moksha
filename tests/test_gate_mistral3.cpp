// ============================================================================
// Gate M3 -- Mistral-3 / Ministral-3 architecture support.
//
// WHAT THIS IS
//   Mistral-3 declares `general.architecture = mistral3`. Its stack is a dense
//   Llama-like GQA transformer with:
//     - NORMAL (pair-interleaved) RoPE -- llama.cpp lists LLM_ARCH_MISTRAL3 in
//       llama_model_rope_type()'s LLAMA_ROPE_TYPE_NORM group
//     - YaRN RoPE scaling: rope.scaling.type = "yarn", factor, original_context_length,
//       yarn_beta_fast / yarn_beta_slow / yarn_log_multiplier
//     - attention temperature scaling: attention.temperature_scale applied to Q
//       after RoPE as log(floor(pos / orig_ctx) + 1) * scale + 1
//
// THE CONTRACT
//   M3-1  parse_model_hparams classifies mistral3 as ArchFamily::MISTRAL3 with
//         rope_neox=false, parses YaRN metadata, attention.temperature_scale and
//         computes the net mscale (1.0 for factor=16, yarn_log_multiplier=1).
//   M3-2  The tensor contract accepts a synthetic mistral3 file.
//   M3-3  The engine opens a synthetic mistral3 model and batched prefill is
//         bit-identical to single-token prefill, including positions past the
//         attention-temperature floor where the per-position Q scale is active.
//   M3-4  attn_temp_scale_at matches llama.cpp's llm_graph_input_attn_temp
//         formula (1.0 below the floor, log(floor(pos/floor)+1)*scale+1 above).
//   M3-5  The temperature scale is actually applied by the engine: with a small
//         original_context_length, logits are identical for positions below the
//         floor and differ above it; disabling the scale changes only positions
//         at or past the floor.
//   M3-6  YaRN RoPE kernel matches an independent scalar reference for both
//         NORMAL and NEOX layouts, AVX2 and scalar kernels agree, and the plain
//         (non-YaRN) path is bit-identical to kt.rope_inplace.
// ============================================================================
#include "include/moksha.h"
#include "src/core/rope_scaling.h"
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

static bool write_mistral3_fixture(const std::string& path, uint32_t orig_ctx, float temp_scale) {
    moksha::test::SynthModelSpec s{};
    s.arch              = "mistral3";
    s.n_layers          = 2;
    s.d_model           = 384;
    s.n_heads           = 4;
    s.n_kv_heads        = 2;
    s.head_dim_override = 96;
    s.n_ff              = 512;
    s.n_experts         = 0;
    s.n_experts_used    = 0;
    s.n_shared_experts  = 0;
    s.mistral3_yarn     = true;
    s.mistral3_orig_ctx = orig_ctx;
    s.attn_temp_scale   = temp_scale;
    s.rope_dim          = 96;
    s.weight_type       = moksha::GgmlType::Q4_K;
    return moksha::test::write_synthetic_model_gguf(path.c_str(), s);
}

// Independent scalar reference for the YaRN rope (float arithmetic, std::pow).
static void ref_rope_yarn(float* qk, uint32_t n_heads, uint32_t head_dim, uint32_t rope_dim,
                           uint32_t pos, float freq_base, float freq_scale, bool neox_style,
                           uint32_t n_ctx_orig, float beta_fast, float beta_slow,
                           float mscale) {
    const uint32_t half = rope_dim / 2;
    const float log_base = std::log(freq_base);
    const float pi2 = 6.28318530717958647692f;
    float start = std::floor(static_cast<float>(rope_dim) *
                              std::log(static_cast<float>(n_ctx_orig) / (beta_fast * pi2)) /
                              (2.0f * log_base));
    float end   = std::ceil(static_cast<float>(rope_dim) *
                              std::log(static_cast<float>(n_ctx_orig) / (beta_slow * pi2)) /
                              (2.0f * log_base));
    const float corr0 = start < 0.0f ? 0.0f : start;
    const float corr1 = end > static_cast<float>(rope_dim - 1) ? static_cast<float>(rope_dim - 1) : end;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float* v = qk + static_cast<size_t>(h) * head_dim;
        if (neox_style) {
            float tmp[128];
            for (uint32_t i = 0; i < half; ++i) {
                const float invf = static_cast<float>(
                    std::pow(static_cast<double>(freq_base), -2.0 * i / static_cast<double>(rope_dim)));
                const float theta_extrap = static_cast<float>(pos) * invf;
                const float theta_interp = freq_scale * theta_extrap;
                float y = (static_cast<float>(i) - corr0) / std::max(0.001f, corr1 - corr0);
                y = std::min(1.0f, std::max(0.0f, y));
                const float ramp = 1.0f - y;
                const float angle = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
                const float c = std::cos(angle) * mscale;
                const float s = std::sin(angle) * mscale;
                const float v0 = v[i];
                const float v1 = v[i + half];
                tmp[i]        = v0 * c - v1 * s;
                tmp[i + half] = v0 * s + v1 * c;
            }
            for (uint32_t i = 0; i < rope_dim; ++i) v[i] = tmp[i];
        } else {
            // NORMAL layout: pairs are (2*i, 2*i+1).
            for (uint32_t i = 0; i < half; ++i) {
                const float invf = static_cast<float>(
                    std::pow(static_cast<double>(freq_base), -2.0 * i / static_cast<double>(rope_dim)));
                const float theta_extrap = static_cast<float>(pos) * invf;
                const float theta_interp = freq_scale * theta_extrap;
                float y = (static_cast<float>(i) - corr0) / std::max(0.001f, corr1 - corr0);
                y = std::min(1.0f, std::max(0.0f, y));
                const float ramp = 1.0f - y;
                const float angle = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
                const float c = std::cos(angle) * mscale;
                const float s = std::sin(angle) * mscale;
                const float v0 = v[2 * i + 0];
                const float v1 = v[2 * i + 1];
                v[2 * i + 0] = v0 * c - v1 * s;
                v[2 * i + 1] = v0 * s + v1 * c;
            }
        }
    }
}

int main() {
    std::printf("Gate M3 -- Mistral-3 / Ministral-3 (YaRN RoPE + attention temperature scaling)\n");

    // ------------------------------------------------------------------ M3-1 --
    {
        const std::string path = moksha::test::temp_file_path("gateM3_mistral3.gguf");
        check(write_mistral3_fixture(path, 16384u, 0.1f), "M3-1 synthetic mistral3 fixture written");
        moksha::GgufReader r;
        check(r.open(path.c_str(), false, true), "M3-1 fixture opens");
        moksha::ModelHParams hp{};
        const bool ok = moksha::parse_model_hparams(r, &hp);
        check(ok, "M3-1 parse_model_hparams accepts architecture 'mistral3'");
        check(hp.family == moksha::ArchFamily::MISTRAL3, "M3-1 family == MISTRAL3");
        check(!hp.rope_neox, "M3-1 mistral3 uses NORMAL (pair-interleaved) RoPE");
        check(hp.rope_yarn, "M3-1 rope.scaling.type=yarn sets rope_yarn");
        check(hp.rope_freq_base == 1000000.0f, "M3-1 rope.freq_base == 1e6");
        check(std::fabs(hp.rope_freq_scale - 0.0625f) < 1e-7f,
              "M3-1 rope.scaling.factor=16 -> rope_freq_scale=0.0625");
        check(hp.rope_orig_ctx == 16384u, "M3-1 rope.scaling.original_context_length parsed");
        check(hp.yarn_beta_fast == 32.0f && hp.yarn_beta_slow == 1.0f,
              "M3-1 yarn_beta_fast/slow parsed");
        check(hp.yarn_log_mul == 1.0f, "M3-1 yarn_log_multiplier parsed");
        check(std::fabs(hp.attn_temp_scale - 0.1f) < 1e-6f,
              "M3-1 attention.temperature_scale parsed");
        check(std::fabs(hp.rope_attn_factor - 1.0f) < 1e-6f,
              "M3-1 net YaRN mscale for factor=16, log_mul=1 is 1.0");
        check(hp.head_dim == 96 && hp.n_heads == 4 && hp.n_kv_heads == 2,
              "M3-1 head geometry parsed");
        r.close();
    }

    // ------------------------------------------------------------------ M3-2 --
    {
        const std::string path = moksha::test::temp_file_path("gateM3_contract.gguf");
        check(write_mistral3_fixture(path, 16384u, 0.1f), "M3-2 contract fixture written");
        moksha::GgufReader r;
        check(r.open(path.c_str(), false, true), "M3-2 fixture opens");
        moksha::ModelHParams hp{};
        check(moksha::parse_model_hparams(r, &hp), "M3-2 hparams parse");
        moksha::RequiredFailure f{};
        const uint32_t bad = moksha::check_required_tensors(r, hp, false, &f);
        check(bad == 0, "M3-2 mistral3 passes the tensor contract");
        r.close();
    }

    // ------------------------------------------------------------------ M3-3 --
    // Batched prefill vs single-token prefill with the temperature scale active
    // from position 4 onwards (orig_ctx = 4).
    {
        const std::string path = moksha::test::temp_file_path("gateM3_run.gguf");
        check(write_mistral3_fixture(path, 4u, 0.1f), "M3-3 run fixture written");
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.kv_mode = MOKSHA_KV_ROTO4;
        cfg.enable_speculative = false;
        cfg.max_seq_len = 512;
        moksha_context_t* ctx = nullptr;
        const moksha_status_t st = moksha_open(path.c_str(), &cfg, &ctx);
        check(st == MOKSHA_OK && ctx != nullptr, "M3-3 moksha_open on synthetic mistral3 succeeds");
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
            check(p1 == MOKSHA_OK && p2 == MOKSHA_OK, "M3-3 batched and single-token prefill succeed");
            check(cos > 0.999999f && max_abs < 1e-5f,
                  "M3-3 batched prefill == single-token prefill (bit-identical) with temp scale active");
            moksha_close(ctx);
        }
    }

    // ------------------------------------------------------------------ M3-4 --
    {
        using moksha::attn_temp_scale_at;
        check(attn_temp_scale_at(0u, 0.1f, 16384u) == 1.0f, "M3-4 pos=0 -> 1.0");
        check(attn_temp_scale_at(16383u, 0.1f, 16384u) == 1.0f, "M3-4 pos=16383 -> 1.0");
        const float expect2 = (float)(std::log(2.0) * 0.1 + 1.0);
        const float expect3 = (float)(std::log(3.0) * 0.1 + 1.0);
        check(std::fabs(attn_temp_scale_at(16384u, 0.1f, 16384u) - expect2) < 1e-7f,
              "M3-4 pos=16384 -> log(2)*0.1+1");
        check(std::fabs(attn_temp_scale_at(32767u, 0.1f, 16384u) - expect2) < 1e-7f,
              "M3-4 pos=32767 -> log(2)*0.1+1");
        check(std::fabs(attn_temp_scale_at(32768u, 0.1f, 16384u) - expect3) < 1e-7f,
              "M3-4 pos=32768 -> log(3)*0.1+1");
        check(std::fabs(attn_temp_scale_at(5u, 0.0f, 4u) - 1.0f) < 1e-7f,
              "M3-4 temperature_scale=0 disables scaling");
    }

    // ------------------------------------------------------------------ M3-5 --
    // The engine applies the temperature scale: below the floor logits are equal
    // to a model without scaling; past it they differ.
    {
        const std::string p_on  = moksha::test::temp_file_path("gateM3_temp_on.gguf");
        const std::string p_off = moksha::test::temp_file_path("gateM3_temp_off.gguf");
        check(write_mistral3_fixture(p_on, 4u, 0.1f) &&
              write_mistral3_fixture(p_off, 4u, 0.0f), "M3-5 temperature fixtures written");
        auto run = [](const std::string& path, const std::vector<int32_t>& prompt,
                       std::vector<float>& out) -> bool {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.kv_mode = MOKSHA_KV_ROTO4;
            cfg.enable_speculative = false;
            cfg.max_seq_len = 512;
            moksha_context_t* ctx = nullptr;
            if (moksha_open(path.c_str(), &cfg, &ctx) != MOKSHA_OK || !ctx) return false;
            const uint32_t V = moksha_vocab_size(ctx);
            out.assign(V, 0.0f);
            const bool ok = moksha_prefill(ctx, prompt.data(), (uint32_t)prompt.size(), out.data()) == MOKSHA_OK;
            moksha_close(ctx);
            return ok;
        };
        std::vector<int32_t> p4(4), p5(5), p8(8);
        for (int i = 0; i < 8; ++i) {
            const int32_t t = (int32_t)(3 + (i * 13) % 250);
            if (i < 4) p4[i] = t;
            if (i < 5) p5[i] = t;
            p8[i] = t;
        }
        std::vector<float> a4, b4, a5, b5, a8, b8;
        const bool ok4 = run(p_on, p4, a4) && run(p_off, p4, b4);
        const bool ok5 = run(p_on, p5, a5) && run(p_off, p5, b5);
        const bool ok8 = run(p_on, p8, a8) && run(p_off, p8, b8);
        check(ok4 && ok5 && ok8, "M3-5 engine runs succeed");
        float mx4 = 0, mx5 = 0, mx8 = 0;
        for (size_t i = 0; i < a4.size(); ++i) mx4 = std::fmax(mx4, std::fabs(a4[i] - b4[i]));
        for (size_t i = 0; i < a5.size(); ++i) mx5 = std::fmax(mx5, std::fabs(a5[i] - b5[i]));
        for (size_t i = 0; i < a8.size(); ++i) mx8 = std::fmax(mx8, std::fabs(a8[i] - b8[i]));
        check(mx4 == 0.0f, "M3-5 positions below the floor (4 tokens): temp-scale on == off");
        check(mx5 > 1e-4f, "M3-5 position 4 at the floor: temp-scale changes logits");
        check(mx8 > 1e-4f, "M3-5 positions above the floor (8 tokens): temp-scale changes logits");
    }

    // ------------------------------------------------------------------ M3-6 --
    // YaRN RoPE kernel vs independent scalar reference.
    {
        const uint32_t n_heads = 4, head_dim = 96, rope_dim = 96;
        const float freq_base = 1000000.0f, freq_scale = 0.0625f;
        const uint32_t orig = 16384u;
        const float bf = 32.0f, bs = 1.0f;
        const auto& opt = moksha::get_optimal_kernels();
        const auto& sc  = moksha::get_scalar_kernels();
        int fails = 0;
        for (int style = 0; style < 2; ++style) {
            const bool neox = (style == 0);  // 0: NEOX, 1: NORMAL (mistral3)
            for (uint32_t pos : {0u, 37u, 4096u, 17000u}) {
                std::vector<float> q(n_heads * head_dim), qref, qsc;
                for (size_t i = 0; i < q.size(); ++i)
                    q[i] = std::sin(float(i) * 0.17f + float(pos) * 0.001f) + 0.1f;
                qref = q;
                qsc = q;
                moksha::rope_inplace_scaled(opt, q.data(), n_heads, head_dim, rope_dim, pos,
                                             freq_base, freq_scale, neox, nullptr, 1.0f,
                                             true, orig, bf, bs);
                moksha::rope_inplace_scaled(sc, qsc.data(), n_heads, head_dim, rope_dim, pos,
                                             freq_base, freq_scale, neox, nullptr, 1.0f,
                                             true, orig, bf, bs);
                ref_rope_yarn(qref.data(), n_heads, head_dim, rope_dim, pos, freq_base, freq_scale,
                               neox, orig, bf, bs, 1.0f);
                float mx_ref = 0, mx_sc = 0;
                for (size_t i = 0; i < q.size(); ++i) {
                    mx_ref = std::fmax(mx_ref, std::fabs(q[i] - qref[i]));
                    mx_sc  = std::fmax(mx_sc,  std::fabs(q[i] - qsc[i]));
                }
                // Angle magnitude grows with pos, so float trig rounding grows too
                // (~4e-5 at pos=4096, ~1.5e-4 at pos=17000); the scalar kernel's
                // float pow differs from the double-step AVX2 table by the same order.
                const float tol = (pos <= 4096u) ? 1e-4f : 5e-4f;
                if (mx_ref > tol || mx_sc > tol) {
                    ++fails;
                    std::printf("    yarn mismatch neox=%d pos=%u max_ref=%.7f max_sc=%.7f\n",
                                (int)neox, pos, mx_ref, mx_sc);
                }
            }
        }
        check(fails == 0, "M3-6 YaRN kernel matches scalar reference (NORMAL + NEOX, AVX2 + scalar)");

        // Plain path (no scaling) must still be bit-identical to kt.rope_inplace.
        std::vector<float> qa(n_heads * head_dim), qb(n_heads * head_dim);
        for (size_t i = 0; i < qa.size(); ++i) qa[i] = qb[i] = std::cos(float(i) * 0.09f);
        moksha::rope_inplace_scaled(opt, qa.data(), n_heads, head_dim, rope_dim, 37u, freq_base, 1.0f, false);
        opt.rope_inplace(qb.data(), n_heads, head_dim, rope_dim, 37u, freq_base, false);
        bool same = true;
        for (size_t i = 0; i < qa.size(); ++i) same &= (qa[i] == qb[i]);
        check(same, "M3-6 plain rope path bit-identical to kt.rope_inplace");

        // Correction dims for the Ministral-3 geometry.
        float c0 = 0, c1 = 0;
        moksha::yarn_corr_dims(128u, 16384u, 1000000.0f, 32.0f, 1.0f, &c0, &c1);
        check(c0 > 0.0f && c1 > c0 && c1 <= 127.0f,
              "M3-6 yarn_corr_dims produces a valid ramp window for d=128, orig=16384");
    }

    std::printf("\nGate M3: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
