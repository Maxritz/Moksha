#ifndef MOKSHA_KV_PREFILL_TILE_H
#define MOKSHA_KV_PREFILL_TILE_H

// ============================================================================
// Key-tiled prefill attention helpers (x86 AVX2 + FMA + F16C).
//
// Shared-unpack design (SHERLOCK-PF): for each key position t the compressed
// K and V are unpacked ONCE into stack buffers and reused across every query
// (token row x GQA head) in the pool task. The per-query arithmetic is
// bit-identical to the single-token path in turbo_roto_kv.cpp:
//
//   ROTO4 dot  : int8 Lloyd-Max centroids (kLloydMax4_S8) dotted with the Q8
//                 query using the same vpmaddubsw / vpmaddwd / horizontal-add
//                 sequence as avx2_dot_roto4, scaled in the exact left-to-right
//                 order (dq * sigma) * kLloydMax4_S8Scale.
//   ROTO4 madd : raw kLloydMax4_F32 centroids unpacked once; per query
//                 ws = weight * sigma then fmadd(ws, centroid, acc), exactly
//                 as avx2_madd_roto4 -> avx2_madd_lloyd4_block32.
//   FP16        : fp16->fp32 once per key (cvtph_ps is exact), then the same
//                 fmadd chain + horizontal-add order as avx2_dot_fp16 and
//                 avx2_madd_fp16.
//
// The order of multiplication matters for IEEE-754 bit-identity: sigma is kept
// raw per 32-dim block (NOT pre-multiplied into the centroid) so that
// weight * sigma is computed before the FMA, and the dot keeps the original
// ((dq * sigma) * scale) parenthesisation.
// ============================================================================

#include "src/core/types.h"
#include "src/kv/turbo_roto_kv.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace moksha::prefill {

#if defined(__x86_64__) || defined(_M_X64)

#if defined(__GNUC__) || defined(__clang__)
#define MOKSHA_PF_TARGET __attribute__((target("avx2,fma,f16c")))
#else
#define MOKSHA_PF_TARGET
#endif

// Maximum head dim supported by the stack-unpack path.  kMaxHeadDim is 1024
// but the engine fast path gates dim <= 256 (16 KB of stack scratch).
static constexpr uint32_t kPfMaxDim = 256;

struct UnpackedRoto4Key {
    MOKSHA_ALIGN64 int8_t k_s8[kPfMaxDim];   // signed Lloyd-Max int8 centroids
    MOKSHA_ALIGN64 int8_t k_abs[kPfMaxDim];  // |k_s8|, hoisted from the dot
    MOKSHA_ALIGN64 float  k_sigma[kPfMaxDim / 32]; // fp16_to_fp32(block sigma)
};

struct UnpackedRoto4Val {
    MOKSHA_ALIGN64 float v_cent[kPfMaxDim];  // raw kLloydMax4_F32 centroids
    MOKSHA_ALIGN64 float v_sigma[kPfMaxDim / 32]; // fp16_to_fp32(block sigma)
};

// Unpack one compressed ROTO4 key vector into int8 centroids + raw block sigma.
MOKSHA_PF_TARGET inline void unpack_roto4_key(const BlockRoto4* k_r4, uint32_t nb,
                                               UnpackedRoto4Key& out) noexcept {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLloydMax4_S8));
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m128i m0f    = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < nb; ++b) {
        out.k_sigma[b]    = fp16_to_fp32(k_r4[b].sigma_fp16);
        const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(k_r4[b].nibbles));
        const __m128i qlo = _mm_and_si128(q16, m0f);
        const __m128i qhi = _mm_and_si128(_mm_srli_epi16(q16, 4), m0f);
        const __m256i idx = _mm256_set_m128i(qhi, qlo);
        const __m256i ks  = _mm256_shuffle_epi8(lut256, idx);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out.k_s8 + b * 32), ks);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out.k_abs + b * 32), _mm256_abs_epi8(ks));
    }
}

// Dot one Q8 query against an unpacked ROTO4 key.  Same integer ops, same
// block order, same scaling order as avx2_dot_roto4 -> bit-identical.
MOKSHA_PF_TARGET inline float dot_roto4_q8(const block_q8_0* q_q8, const float* q_dq,
                                            const UnpackedRoto4Key& uk,
                                            uint32_t nb) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const __m256i k_s8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(uk.k_s8 + b * 32));
        const __m256i ak   = _mm256_load_si256(reinterpret_cast<const __m256i*>(uk.k_abs + b * 32));
        const __m256i q_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_q8[b].qs));
        const __m256i sq   = _mm256_sign_epi8(q_s8, k_s8);
        const __m256i p32  = _mm256_madd_epi16(_mm256_maddubs_epi16(ak, sq), ones16);

        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
        s          = _mm_hadd_epi32(s, s);
        s          = _mm_hadd_epi32(s, s);
        // Exact same parenthesisation as avx2_dot_roto4: (dq * sigma) * scale.
        total += (q_dq[b] * uk.k_sigma[b] * kLloydMax4_S8Scale) *
                 static_cast<float>(_mm_cvtsi128_si32(s));
    }
    return total;
}

// Unpack one compressed ROTO4 value vector into raw float centroids + sigma.
MOKSHA_PF_TARGET inline void unpack_roto4_val(const BlockRoto4* v_r4, uint32_t nb,
                                               UnpackedRoto4Val& out) noexcept {
    const __m256  lut_lo = _mm256_loadu_ps(kLloydMax4_F32 + 0);
    const __m256  lut_hi = _mm256_loadu_ps(kLloydMax4_F32 + 8);
    const __m128i m0f    = _mm_set1_epi8(0x0F);

    auto decode8 = [&](__m128i idx8, float* dst) MOKSHA_PF_TARGET {
        const __m256i idx32 = _mm256_cvtepu8_epi32(idx8);
        const __m256  clo   = _mm256_permutevar8x32_ps(lut_lo, idx32);
        const __m256  chi   = _mm256_permutevar8x32_ps(lut_hi, idx32);
        const __m256  sel   = _mm256_castsi256_ps(_mm256_slli_epi32(idx32, 28));
        _mm256_store_ps(dst, _mm256_blendv_ps(clo, chi, sel));
    };

    for (uint32_t b = 0; b < nb; ++b) {
        out.v_sigma[b]    = fp16_to_fp32(v_r4[b].sigma_fp16);
        const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v_r4[b].nibbles));
        const __m128i qlo = _mm_and_si128(q16, m0f);
        const __m128i qhi = _mm_and_si128(_mm_srli_epi16(q16, 4), m0f);
        float* dst        = out.v_cent + b * 32;
        decode8(qlo, dst + 0);
        decode8(_mm_srli_si128(qlo, 8), dst + 8);
        decode8(qhi, dst + 16);
        decode8(_mm_srli_si128(qhi, 8), dst + 24);
    }
}

// acc += weight * value where the value centroids are already unpacked.
// Preserves ws = weight * sigma then fmadd(ws, centroid, acc).
MOKSHA_PF_TARGET inline void madd_roto4_cent(float weight, const UnpackedRoto4Val& uv,
                                              uint32_t nb, float* acc) noexcept {
    for (uint32_t b = 0; b < nb; ++b) {
        const __m256  vws  = _mm256_set1_ps(weight * uv.v_sigma[b]);
        const float*  cent = uv.v_cent + b * 32;
        float*         dst  = acc + b * 32;
        _mm256_storeu_ps(dst + 0,
                           _mm256_fmadd_ps(vws, _mm256_load_ps(cent + 0), _mm256_loadu_ps(dst + 0)));
        _mm256_storeu_ps(dst + 8,
                           _mm256_fmadd_ps(vws, _mm256_load_ps(cent + 8), _mm256_loadu_ps(dst + 8)));
        _mm256_storeu_ps(dst + 16,
                           _mm256_fmadd_ps(vws, _mm256_load_ps(cent + 16), _mm256_loadu_ps(dst + 16)));
        _mm256_storeu_ps(dst + 24,
                           _mm256_fmadd_ps(vws, _mm256_load_ps(cent + 24), _mm256_loadu_ps(dst + 24)));
    }
}

// fp16 -> fp32 for a whole vector via cvtph_ps (exact, same values the
// avx2_dot_fp16 / avx2_madd_fp16 loops convert on the fly per query).
MOKSHA_PF_TARGET inline void unpack_fp16(const uint16_t* src, uint32_t dim,
                                          float* dst) noexcept {
    uint32_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        _mm256_store_ps(dst + i,
                         _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
    }
    for (; i < dim; ++i) dst[i] = fp16_to_fp32(src[i]);
}

// Same accumulation order as avx2_dot_fp16: one 8-wide accumulator over the
// dims, lo+hi, hadd, hadd, then scalar tail.
MOKSHA_PF_TARGET inline float dot_f32(const float* a, const float* b,
                                       uint32_t dim) noexcept {
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_load_ps(b + i), acc);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s        = _mm_hadd_ps(s, s);
    s        = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

// Same operation as avx2_madd_fp16 with the fp16 conversion hoisted.
MOKSHA_PF_TARGET inline void madd_f32_avx2(float w, const float* v, uint32_t dim,
                                            float* acc) noexcept {
    const __m256 vw = _mm256_set1_ps(w);
    uint32_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        _mm256_storeu_ps(acc + i,
                          _mm256_fmadd_ps(vw, _mm256_load_ps(v + i), _mm256_loadu_ps(acc + i)));
    }
    for (; i < dim; ++i) acc[i] += w * v[i];
}

// Element-wise rescale of an accumulator (same rounding as the scalar loop).
MOKSHA_PF_TARGET inline void scale_vec(float* a, float alpha, uint32_t dim) noexcept {
    const __m256 va = _mm256_set1_ps(alpha);
    uint32_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), va));
    }
    for (; i < dim; ++i) a[i] *= alpha;
}

#undef MOKSHA_PF_TARGET

#endif // x86_64

} // namespace moksha::prefill

#endif // MOKSHA_KV_PREFILL_TILE_H
