#ifndef MOKSHA_CORE_ROPE_SCALING_H
#define MOKSHA_CORE_ROPE_SCALING_H

// RoPE scaling helpers shared by the scalar and AVX2 RoPE kernels and by the
// engine (attention temperature scaling). Keeping them in one header means the
// kernels and the tests exercise the exactly same arithmetic.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace moksha {

/**
 * @brief Mistral-3 / llama-4 attention temperature scaling for one position.
 *
 * Matches llama.cpp's `llm_graph_input_attn_temp::set_input` (non-power form):
 * @code
 *   scale(pos) = log(floor(pos / floor_scale) + 1.0) * temperature_scale + 1.0
 * @endcode
 * The multiplier is applied to the query after RoPE. For positions below
 * `floor_scale` the log term is zero and the multiplier is exactly 1.0.
 *
 * @param pos               Token position (0-based).
 * @param temperature_scale <arch>.attention.temperature_scale (0 disables).
 * @param floor_scale       <arch>.rope.scaling.original_context_length.
 * @return Query multiplier (>= 1.0).
 */
inline float attn_temp_scale_at(uint32_t pos, float temperature_scale,
                                  uint32_t floor_scale) noexcept {
    if (temperature_scale == 0.0f || floor_scale == 0u) return 1.0f;
    const double p = static_cast<double>(pos);
    return static_cast<float>(
        std::log(std::floor(p / static_cast<double>(floor_scale)) + 1.0) *
            static_cast<double>(temperature_scale) +
        1.0);
}

/**
 * @brief YaRN correction dimensions (start/end) as used by ggml.
 *
 * Mirrors `ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast,
 * beta_slow, truncate=true, dims)`:
 * @code
 *   corr_dim(n_rot) = n_dims * log(n_ctx_orig / (n_rot * 2*pi)) / (2 * log(freq_base))
 *   start = floor(corr_dim(beta_fast)), end = ceil(corr_dim(beta_slow))
 *   dims[0] = max(0, start), dims[1] = min(n_dims - 1, end)
 * @endcode
 *
 * @param n_dims     RoPE dimension count (e.g. 128).
 * @param n_ctx_orig Original context length used for scaling (e.g. 16384).
 * @param freq_base  RoPE frequency base (e.g. 1e6).
 * @param beta_fast  Fast-correction beta (default 32).
 * @param beta_slow  Slow-correction beta (default 1).
 * @param corr0      [out] Low correction dim.
 * @param corr1      [out] High correction dim.
 */
inline void yarn_corr_dims(uint32_t n_dims, uint32_t n_ctx_orig, float freq_base,
                            float beta_fast, float beta_slow,
                            float* corr0, float* corr1) noexcept {
    constexpr float kTwoPi = 6.28318530717958647692f;
    if (n_dims == 0 || n_ctx_orig == 0) {
        if (corr0) *corr0 = 0.0f;
        if (corr1) *corr1 = 0.0f;
        return;
    }
    const float log_base = std::log(freq_base);
    if (log_base == 0.0f) {
        if (corr0) *corr0 = 0.0f;
        if (corr1) *corr1 = 0.0f;
        return;
    }
    const float nd = static_cast<float>(n_dims);
    const float nc = static_cast<float>(n_ctx_orig);
    float start = std::floor(nd * std::log(nc / (beta_fast * kTwoPi)) / (2.0f * log_base));
    float end   = std::ceil(nd * std::log(nc / (beta_slow * kTwoPi)) / (2.0f * log_base));
    if (corr0) *corr0 = (start < 0.0f) ? 0.0f : start;
    if (corr1) *corr1 = (end > nd - 1.0f) ? (nd - 1.0f) : end;
}

} // namespace moksha

#endif // MOKSHA_CORE_ROPE_SCALING_H
