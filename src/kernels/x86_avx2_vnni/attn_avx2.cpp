#if defined(__x86_64__) || defined(_M_X64)

#include "src/kernels/dispatch.h"
#include "src/core/rope_scaling.h"
#include <cmath>
#include <immintrin.h>

namespace moksha {

#if defined(__GNUC__) || defined(__clang__)
#define MOKSHA_TARGET_AVX2 __attribute__((target("avx2,fma,f16c,bmi2")))
#else
#define MOKSHA_TARGET_AVX2
#endif

MOKSHA_TARGET_AVX2 void avx2_rmsnorm(float* dst, const float* x, const float* weight,
                                     size_t d, float eps) noexcept {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        const __m256 v0 = _mm256_loadu_ps(x + i);
        const __m256 v1 = _mm256_loadu_ps(x + i + 8);
        sum0 = _mm256_fmadd_ps(v0, v0, sum0);
        sum1 = _mm256_fmadd_ps(v1, v1, sum1);
    }
    __m256 s = _mm256_add_ps(sum0, sum1);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 r  = _mm_add_ps(lo, hi);
    r         = _mm_hadd_ps(r, r);
    r         = _mm_hadd_ps(r, r);
    float ss  = _mm_cvtss_f32(r);
    for (; i < d; ++i) ss += x[i] * x[i];

    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(d) + eps);
    const __m256 vscale = _mm256_set1_ps(scale);

    size_t j = 0;
    if (weight) {
        for (; j + 8 <= d; j += 8) {
            const __m256 xv = _mm256_loadu_ps(x + j);
            const __m256 wv = _mm256_loadu_ps(weight + j);
            _mm256_storeu_ps(dst + j, _mm256_mul_ps(_mm256_mul_ps(xv, vscale), wv));
        }
        for (; j < d; ++j) dst[j] = x[j] * scale * weight[j];
    } else {
        for (; j + 8 <= d; j += 8) {
            _mm256_storeu_ps(dst + j, _mm256_mul_ps(_mm256_loadu_ps(x + j), vscale));
        }
        for (; j < d; ++j) dst[j] = x[j] * scale;
    }
}

// Zero-centered variant: gain is (1 + w). Same structure as avx2_rmsnorm so the two can be
// compared line by line; the only differences are the +1 and the absent-weight case.
MOKSHA_TARGET_AVX2 void avx2_rmsnorm_zc(float* dst, const float* x, const float* weight,
                                        size_t d, float eps) noexcept {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        const __m256 v0 = _mm256_loadu_ps(x + i);
        const __m256 v1 = _mm256_loadu_ps(x + i + 8);
        sum0 = _mm256_fmadd_ps(v0, v0, sum0);
        sum1 = _mm256_fmadd_ps(v1, v1, sum1);
    }
    __m256 s = _mm256_add_ps(sum0, sum1);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 r  = _mm_add_ps(lo, hi);
    r         = _mm_hadd_ps(r, r);
    r         = _mm_hadd_ps(r, r);
    float ss  = _mm_cvtss_f32(r);
    for (; i < d; ++i) ss += x[i] * x[i];

    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(d) + eps);
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 vone   = _mm256_set1_ps(1.0f);

    size_t j = 0;
    if (weight) {
        for (; j + 8 <= d; j += 8) {
            const __m256 xv = _mm256_loadu_ps(x + j);
            const __m256 wv = _mm256_add_ps(vone, _mm256_loadu_ps(weight + j));
            _mm256_storeu_ps(dst + j, _mm256_mul_ps(_mm256_mul_ps(xv, vscale), wv));
        }
        for (; j < d; ++j) dst[j] = x[j] * scale * (1.0f + weight[j]);
    } else {
        for (; j + 8 <= d; j += 8) {
            _mm256_storeu_ps(dst + j, _mm256_mul_ps(_mm256_loadu_ps(x + j), vscale));
        }
        for (; j < d; ++j) dst[j] = x[j] * scale;
    }
}

MOKSHA_TARGET_AVX2 void avx2_rope_inplace_scaled(float* qk, uint32_t n_heads, uint32_t head_dim,
                                                 uint32_t rope_dim, uint32_t pos, float freq_base,
                                                 float freq_scale, bool neox_style,
                                                 const float* freq_factors,
                                                 float attn_factor,
                                                 bool yarn, uint32_t n_ctx_orig,
                                                 float yarn_beta_fast,
                                                 float yarn_beta_slow) noexcept {
    const uint32_t rdim = (rope_dim == 0 || rope_dim > head_dim) ? head_dim : (rope_dim & ~1u);
    if (rdim == 0) return;
    const uint32_t half = rdim / 2;
    if (half > 512) {
        rope_inplace_scaled(get_scalar_kernels(), qk, n_heads, head_dim, rdim, pos,
                            freq_base, freq_scale, neox_style, freq_factors, attn_factor,
                            yarn, n_ctx_orig, yarn_beta_fast, yarn_beta_slow);
        return;
    }

    // Per-thread cached inverse-frequency table: eliminates 64 std::pow calls on every layer/token!
    struct RopeFreqCache {
        uint32_t rdim      = 0;
        float    freq_base = 0.0f;
        float    inv_freq[512];
    };
    thread_local RopeFreqCache tl_cache{};
    if (tl_cache.rdim != rdim || tl_cache.freq_base != freq_base) {
        tl_cache.rdim      = rdim;
        tl_cache.freq_base = freq_base;
        const double step  = std::pow(static_cast<double>(freq_base), -2.0 / static_cast<double>(rdim));
        double cur         = 1.0;
        for (uint32_t i = 0; i < half; ++i) {
            tl_cache.inv_freq[i] = static_cast<float>(cur);
            cur *= step;
        }
    }

    // Per-thread cos/sin cache (64 entries, direct-mapped by pos & 63).
    // MinGW's std::cos/std::sin cost ~27 ns per pair; a prefill chunk of 64
    // tokens reuses the same positions across all layers (and decode reuses one
    // position across all layers), so caching the tables removes ~97% of the
    // trig calls. Values are computed with exactly the same expressions, so the
    // results are bit-identical.
    struct RopeTrigEntry {
        uint32_t pos        = 0xFFFFFFFFu;
        uint32_t rdim       = 0;
        float    freq_base  = 0.0f;
        float    freq_scale = 0.0f;
        const float* freq_factors = nullptr;
        float    attn_factor  = 1.0f;
        bool     yarn        = false;
        uint32_t n_ctx_orig  = 0;
        float    yarn_beta_fast = 0.0f;
        float    yarn_beta_slow = 0.0f;
        alignas(32) float cos_tbl[512];
        alignas(32) float sin_tbl[512];
    };
    thread_local RopeTrigEntry tl_trig[64];
    RopeTrigEntry& te = tl_trig[pos & 63u];
    bool trig_hit = te.pos == pos && te.rdim == rdim && te.freq_base == freq_base &&
                     te.freq_scale == freq_scale && te.freq_factors == freq_factors &&
                     te.attn_factor == attn_factor && te.yarn == yarn;
    if (trig_hit && yarn) {
        trig_hit = te.n_ctx_orig == n_ctx_orig && te.yarn_beta_fast == yarn_beta_fast &&
                   te.yarn_beta_slow == yarn_beta_slow;
    }
    if (!trig_hit) {
        te.pos        = pos;
        te.rdim       = rdim;
        te.freq_base  = freq_base;
        te.freq_scale = freq_scale;
        te.freq_factors = freq_factors;
        te.attn_factor  = attn_factor;
        te.yarn          = yarn;
        te.n_ctx_orig    = n_ctx_orig;
        te.yarn_beta_fast = yarn_beta_fast;
        te.yarn_beta_slow = yarn_beta_slow;
        const float pos_f = static_cast<float>(pos);
        const float eff_pos = pos_f * freq_scale;
        // YaRN correction dims (llama.cpp ggml_rope_yarn_corr_dims, truncate=true).
        float corr0 = 0.0f, corr1 = 0.0f;
        if (yarn) yarn_corr_dims(rdim, n_ctx_orig, freq_base, yarn_beta_fast, yarn_beta_slow,
                                  &corr0, &corr1);
        for (uint32_t i = 0; i < half; ++i) {
            float angle;
            if (yarn) {
                // YaRN: theta_extrap = pos * inv_freq / factor; interpolate between
                // theta_interp = freq_scale * theta_extrap and theta_extrap by ramp.
                float theta_extrap = pos_f * tl_cache.inv_freq[i];
                if (freq_factors) theta_extrap /= freq_factors[i];
                const float theta_interp = freq_scale * theta_extrap;
                float y = (static_cast<float>(i) - corr0) / std::max(0.001f, corr1 - corr0);
                if (y < 0.0f) y = 0.0f;
                if (y > 1.0f) y = 1.0f;
                const float ramp = 1.0f - y;
                angle = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
            } else if (freq_factors) {
                // LongRoPE (Phi-3 128k): theta_i = (pos * inv_freq[i]) / factor[i],
                // then apply freq_scale (identical to llama.cpp's rope cache init
                // for Phi-3 where freq_scale == 1).
                angle = ((pos_f * tl_cache.inv_freq[i]) / freq_factors[i]) * freq_scale;
            } else {
                angle = eff_pos * tl_cache.inv_freq[i];
            }
            float c = std::cos(angle);
            float s = std::sin(angle);
            if (attn_factor != 1.0f) {
                c *= attn_factor;
                s *= attn_factor;
            }
            te.cos_tbl[i] = c;
            te.sin_tbl[i] = s;
        }
    }
    const float* cos_tbl = te.cos_tbl;
    const float* sin_tbl = te.sin_tbl;

    if (neox_style) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* v = qk + static_cast<size_t>(h) * head_dim;
            uint32_t i = 0;
            for (; i + 8 <= half; i += 8) {
                const __m256 v0 = _mm256_loadu_ps(v + i);
                const __m256 v1 = _mm256_loadu_ps(v + half + i);
                const __m256 c  = _mm256_load_ps(cos_tbl + i);
                const __m256 s  = _mm256_load_ps(sin_tbl + i);
                _mm256_storeu_ps(v + i,        _mm256_fnmadd_ps(v1, s, _mm256_mul_ps(v0, c)));
                _mm256_storeu_ps(v + half + i, _mm256_fmadd_ps(v0, s, _mm256_mul_ps(v1, c)));
            }
            for (; i < half; ++i) {
                const float v0 = v[i], v1 = v[half + i];
                v[i]        = v0 * cos_tbl[i] - v1 * sin_tbl[i];
                v[half + i] = v0 * sin_tbl[i] + v1 * cos_tbl[i];
            }
        }
    } else {
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* v = qk + static_cast<size_t>(h) * head_dim;
            for (uint32_t i = 0; i < half; ++i) {
                const float v0 = v[2 * i], v1 = v[2 * i + 1];
                v[2 * i]     = v0 * cos_tbl[i] - v1 * sin_tbl[i];
                v[2 * i + 1] = v0 * sin_tbl[i] + v1 * cos_tbl[i];
            }
        }
    }
}

MOKSHA_TARGET_AVX2 void avx2_rope_inplace(float* qk, uint32_t n_heads, uint32_t head_dim,
                                          uint32_t rope_dim, uint32_t pos, float freq_base,
                                          bool neox_style) noexcept {
    avx2_rope_inplace_scaled(qk, n_heads, head_dim, rope_dim, pos, freq_base, 1.0f, neox_style);
}

} // namespace moksha

#endif // __x86_64__ || _M_X64
