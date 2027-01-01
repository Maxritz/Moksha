// ============================================================================
// Gate RR -- RoPE cos/sin cache bit-exactness.
//
// src/kernels/x86_avx2_vnni/attn_avx2.cpp caches the per-position cos/sin
// tables in a 64-entry direct-mapped thread_local cache (keyed by pos, rdim,
// freq_base, freq_scale). This test compares the kernel against a local copy
// of the original (uncached) implementation over:
//   - a 64-token prefill pattern (positions reused across 28 layers)
//   - neox and non-neox styles
//   - partial RoPE (rope_dim < head_dim)
//   - differing freq_base / freq_scale (cache invalidation)
//   - positions > 64 to exercise wrap/replacement in the direct-mapped cache
// Run: build-win/bin/test_rope_cache.exe
// ============================================================================
#include "include/moksha.h"
#include "src/kernels/dispatch.h"
#include <immintrin.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace moksha;

#if defined(__GNUC__) || defined(__clang__)
#define TGT __attribute__((target("avx2,fma,f16c,bmi2")))
#else
#define TGT
#endif

// Original (pre-cache) avx2_rope_inplace_scaled, computed from scratch.
TGT static void ref_rope_scaled(float* qk, uint32_t n_heads, uint32_t head_dim,
                                 uint32_t rope_dim, uint32_t pos, float freq_base,
                                 float freq_scale, bool neox_style) {
    const uint32_t rdim = (rope_dim == 0 || rope_dim > head_dim) ? head_dim : (rope_dim & ~1u);
    if (rdim == 0) return;
    const uint32_t half = rdim / 2;
    const double step = std::pow(static_cast<double>(freq_base), -2.0 / static_cast<double>(rdim));
    double cur = 1.0;
    alignas(32) float inv_freq[512];
    for (uint32_t i = 0; i < half; ++i) { inv_freq[i] = (float)cur; cur *= step; }
    alignas(32) float cos_tbl[512];
    alignas(32) float sin_tbl[512];
    const float eff_pos = static_cast<float>(pos) * freq_scale;
    for (uint32_t i = 0; i < half; ++i) {
        const float angle = eff_pos * inv_freq[i];
        cos_tbl[i] = std::cos(angle);
        sin_tbl[i] = std::sin(angle);
    }
    if (neox_style) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* v = qk + (size_t)h * head_dim;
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
            float* v = qk + (size_t)h * head_dim;
            for (uint32_t i = 0; i < half; ++i) {
                const float v0 = v[2 * i], v1 = v[2 * i + 1];
                v[2 * i]     = v0 * cos_tbl[i] - v1 * sin_tbl[i];
                v[2 * i + 1] = v0 * sin_tbl[i] + v1 * cos_tbl[i];
            }
        }
    }
}

int main() {
    std::printf("Gate RR -- RoPE cos/sin cache bit-exactness\n");
    const uint32_t n_heads = 16, head_dim = 128;
    struct Case { uint32_t rope_dim; float freq_base; float freq_scale; bool neox; const char* name; };
    const Case cases[] = {
        {128, 1000000.0f, 1.0f, true,  "full rope neox base=1e6"},
        {64,  1000000.0f, 1.0f, true,  "partial rope (64) neox"},
        {128, 500000.0f,  1.0f, true,  "full rope neox base=5e5"},
        {128, 1000000.0f, 0.5f, true,  "full rope neox scale=0.5"},
        {128, 10000.0f,   1.0f, false, "full rope non-neox base=1e4"},
    };
    int failures = 0;
    for (const Case& cs : cases) {
        int mismatches = 0;
        // Prefill-like pattern: chunks of 64 positions reused across layers, then
        // additional positions to wrap the 64-entry direct-mapped cache.
        for (uint32_t chunk_base = 0; chunk_base < 192; chunk_base += 64) {
            for (int lay = 0; lay < 8; ++lay) {
                for (uint32_t pos = chunk_base; pos < chunk_base + 64; ++pos) {
                    std::vector<float> q((size_t)n_heads * head_dim), qref;
                    for (size_t i = 0; i < q.size(); ++i)
                        q[i] = std::sin(float(i) * 0.13f + pos * 0.01f + lay * 0.37f);
                    qref = q;
                    rope_inplace_scaled(get_optimal_kernels(), q.data(), n_heads, head_dim,
                                         cs.rope_dim, pos, cs.freq_base, cs.freq_scale, cs.neox);
                    ref_rope_scaled(qref.data(), n_heads, head_dim, cs.rope_dim, pos,
                                     cs.freq_base, cs.freq_scale, cs.neox);
                    for (size_t i = 0; i < q.size(); ++i) {
                        uint32_t a, b;
                        std::memcpy(&a, &q[i], 4);
                        std::memcpy(&b, &qref[i], 4);
                        if (a != b) ++mismatches;
                    }
                }
            }
        }
        std::printf("  %-34s mismatches=%d\n", cs.name, mismatches);
        if (mismatches != 0) ++failures;
    }
    std::printf("%s\n", failures == 0 ? "PASS rope cache parity" : "FAIL rope cache parity");
    return failures == 0 ? 0 : 1;
}
