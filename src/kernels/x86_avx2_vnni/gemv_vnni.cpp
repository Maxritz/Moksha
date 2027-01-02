#if defined(__x86_64__) || defined(_M_X64)

#include "src/kernels/dispatch.h"
#include "src/kernels/ggml_iq_tables.h"
#include <immintrin.h>
#include <cstring>
#include <cstdio>
#include <cstdlib> // getenv: MOKSHA_NO_Q6K_BATCH A/B gate
#include <vector>

namespace moksha {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define MOKSHA_TARGET_AVX2     __attribute__((target("avx2,fma,f16c,bmi2")))
#define MOKSHA_TARGET_AVX_VNNI __attribute__((target("avx2,fma,f16c,avxvnni,bmi2")))
#else
#define MOKSHA_TARGET_AVX2
#define MOKSHA_TARGET_AVX_VNNI
#endif

MOKSHA_TARGET_AVX2 inline float hsum256_ps(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s  = _mm_add_ps(lo, hi);
    s         = _mm_hadd_ps(s, s);
    s         = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

MOKSHA_TARGET_AVX2 inline int32_t hsum256_epi32(__m256i v) noexcept {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i s  = _mm_add_epi32(lo, hi);
    s          = _mm_hadd_epi32(s, s);
    s          = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// sign(x)*abs(y) semantics: dot of int8 x with sign-flipped y (GGML
// mul_add_epi8); used by the IQ1_S/IQ1_M grid dots.
#ifndef IQ1S_DELTA
#define IQ1S_DELTA 0.125f
#endif
#ifndef IQ1M_DELTA
#define IQ1M_DELTA 0.125f
#endif
MOKSHA_TARGET_AVX2 inline __m256i mul_add_epi8(const __m256i x, const __m256i y) noexcept {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}

// Broadcast byte i of a 16-byte scale vector into every byte of a 128-bit lane.
// Used to expand IQ2_XS per-32 sub-block scales before cvtepi8_epi16.
MOKSHA_TARGET_AVX2 inline __m128i scale_shuffle_epi8(int i) noexcept {    static const uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
    };
    return _mm_loadu_si128((const __m128i*)k_shuffle + i);
}

// Broadcast byte pair (i even: bytes 2i,2i+1 of the low half) into 16-bit
// lanes of a 256-bit vector, replicating the pattern across both 128-bit
// halves. Used for IQ2_S nibble-scale expansion.
MOKSHA_TARGET_AVX2 inline __m256i scale_shuffle_k4(int i) noexcept {
    static const uint8_t k_shuffle[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    };
    return _mm256_loadu_si256((const __m256i*)k_shuffle + i);
}

MOKSHA_FORCE_INLINE void unpack_k4_sc_min(int j, const uint8_t* q, uint8_t* d, uint8_t* m) noexcept {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

MOKSHA_TARGET_AVX2 inline __m256i load256_maybe_stream(const void* ptr, bool cold_stream) noexcept {
    if (cold_stream && ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0)) {
        _mm_prefetch(static_cast<const char*>(ptr) + 256, _MM_HINT_NTA);
        return _mm256_stream_load_si256(static_cast<const __m256i*>(ptr));
    }
    return _mm256_loadu_si256(static_cast<const __m256i*>(ptr));
}

// Pure AVX2 unsigned u8 (<=63) * signed s8 (in [-127..127]) -> int32 accumulate (zero saturation!)
MOKSHA_TARGET_AVX2 inline __m256i avx2_dpbusd_u6_s8(__m256i acc, __m256i u8_w, __m256i s8_x) noexcept {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i p16  = _mm256_maddubs_epi16(u8_w, s8_x);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
}

// Pure AVX2 signed s8 (in [-127..127]) * signed s8 (in [-127..127]) -> int32 accumulate (zero saturation!)
// Invariant: activation quantizers clamp to [-127,127] (never -128), so
// _mm256_sign_epi8 cannot hit the INT8_MIN negation overflow case.
MOKSHA_TARGET_AVX2 inline __m256i avx2_dpbssd_s8(__m256i acc, __m256i s8_w, __m256i s8_x) noexcept {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i aw   = _mm256_abs_epi8(s8_w);
    const __m256i sx   = _mm256_sign_epi8(s8_x, s8_w);
    const __m256i p16  = _mm256_maddubs_epi16(aw, sx);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
}

MOKSHA_TARGET_AVX2 inline void hsum4x256_epi32(__m256i a0, __m256i a1, __m256i a2, __m256i a3,
                                               __m128i* out4) noexcept {
    const __m256i s01 = _mm256_hadd_epi32(a0, a1);
    const __m256i s23 = _mm256_hadd_epi32(a2, a3);
    const __m256i s   = _mm256_hadd_epi32(s01, s23);
    *out4             = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

// ============================================================================
// Pure AVX2 + FMA3 + F16C GEMV Implementation (Fallback when VEX AVX-VNNI absent)
// ============================================================================
MOKSHA_TARGET_AVX2 void avx2_gemv_rows(GgmlType w_type, const void* MOKSHA_RESTRICT w_rows,
                                       const float* MOKSHA_RESTRICT x_f32,
                                       const block_q8_K* MOKSHA_RESTRICT x_q8k,
                                       const block_q8_0* MOKSHA_RESTRICT x_q80,
                                       float* MOKSHA_RESTRICT y_out,
                                       size_t n_rows, size_t k,
                                       uint64_t exact_zero_mask, bool is_cold_stream) noexcept {
    // Contract: exact_zero_mask skips blocks only when the activation block is exactly zero.
    // This is bit-exact for finite weights. Non-finite weights (NaN/inf) are not a supported
    // contract; skipping may differ from ref_scalar in that case.
    if (w_type == GgmlType::IQ4_NL || w_type == GgmlType::IQ4_XS ||
        w_type == GgmlType::Q4_1   || w_type == GgmlType::Q5_0   || w_type == GgmlType::Q5_1   ||
        w_type == GgmlType::TQ1_0  || w_type == GgmlType::TQ2_0  || w_type == GgmlType::Q2_K   ||
        w_type == GgmlType::Q3_K   ||
        w_type == GgmlType::Q1_0   || w_type == GgmlType::PQ1_0  || w_type == GgmlType::Q2_0   ||
        w_type == GgmlType::PQ2_0  || w_type == GgmlType::PTQ1_0 ) {
        if (avx2_lut_gemv_rows(w_type, w_rows, x_q8k, x_q80, y_out, n_rows, k, exact_zero_mask)) {
            return;
        }
    }

    const size_t row_bytes = ggml_row_bytes(w_type, k);
    const auto* w_base     = static_cast<const uint8_t*>(w_rows);
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    // ------------------------------------------------------------------------
    // IQ3_S: true AVX2 q8_K dot (from scratch, replaces the scalar-decode
    // fallback). Grid indices and sign words are unpacked with plain byte
    // loads (no type-punning, no cross-lane store/extract), then the dot
    // runs on maddubs->madd. Lane integer math is exact and each 256-block
    // result accumulates in double, so this stays bit-exact vs ref_scalar.
    // Requires k % QK_K == 0 and x_q8k (same contract as the scalar q8_K
    // path; block-exact-zero skipping is not applied, matching ref_scalar
    // for IQ types).
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ3_S && x_q8k && (k % QK_K) == 0) {
        static const uint8_t k_sign_sel[32] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
                                               2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
        static const uint8_t k_sign_bit[32] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
                                               1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
        const __m256i sign_sel  = _mm256_loadu_si256((const __m256i*)k_sign_sel);
        const __m256i sign_bit  = _mm256_loadu_si256((const __m256i*)k_sign_bit);
        const size_t nb = k / QK_K;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq3_s*>(w_base + r * row_bytes);
            double sumf = 0.0;
            for (size_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(b[i].d) * x_q8k[i].d;
                const uint8_t*  qs    = b[i].qs;
                const uint8_t*  qh    = b[i].qh;
                const uint8_t*  sp    = b[i].signs;
                const int8_t*   q8    = x_q8k[i].qs;
                __m256i sumi1 = _mm256_setzero_si256();
                __m256i sumi2 = _mm256_setzero_si256();
                for (int ib32 = 0; ib32 < (int)(QK_K/32); ib32 += 2) {
                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    // Grid index for lane m: qs[m] | ((qh << (8-m)) & 256)
                    alignas(32) uint32_t ix[16];
                    for (int m = 0; m < 8; ++m) {
                        ix[m]   = (uint32_t)qs[m]     | (((uint32_t)qh[ib32+0] << (8 - m)) & 256u);
                        ix[8+m] = (uint32_t)qs[8+m]   | (((uint32_t)qh[ib32+1] << (8 - m)) & 256u);
                    }
                    const __m256i q2_1 = _mm256_set_epi32((int)iq3s_grid[ix[ 7]], (int)iq3s_grid[ix[ 6]],
                                                          (int)iq3s_grid[ix[ 5]], (int)iq3s_grid[ix[ 4]],
                                                          (int)iq3s_grid[ix[ 3]], (int)iq3s_grid[ix[ 2]],
                                                          (int)iq3s_grid[ix[ 1]], (int)iq3s_grid[ix[ 0]]);
                    const __m256i q2_2 = _mm256_set_epi32((int)iq3s_grid[ix[15]], (int)iq3s_grid[ix[14]],
                                                          (int)iq3s_grid[ix[13]], (int)iq3s_grid[ix[12]],
                                                          (int)iq3s_grid[ix[11]], (int)iq3s_grid[ix[10]],
                                                          (int)iq3s_grid[ix[ 9]], (int)iq3s_grid[ix[ 8]]);
                    // Sign bits: byte p of group l is negative iff bit p of signs byte l is set.
                    // Per 64-lane iteration (2 sub-blocks): aux1 packs sign bytes 0-3
                    // (sub-block A), aux2 packs bytes 4-7 (sub-block B); byte k of the
                    // 32-bit word feeds lanes 8k..8k+7 via the pshufb selector.
                    __m256i aux = _mm256_set1_epi32((int)((uint32_t)sp[0] | ((uint32_t)sp[1] << 8) |
                                                          ((uint32_t)sp[2] << 16) | ((uint32_t)sp[3] << 24)));
                    aux = _mm256_and_si256(_mm256_shuffle_epi8(aux, sign_sel), sign_bit);
                    const __m256i s2_1  = _mm256_cmpeq_epi8(aux, sign_bit);
                    const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
                    aux = _mm256_set1_epi32((int)((uint32_t)sp[4] | ((uint32_t)sp[5] << 8) |
                                                  ((uint32_t)sp[6] << 16) | ((uint32_t)sp[7] << 24)));
                    aux = _mm256_and_si256(_mm256_shuffle_epi8(aux, sign_sel), sign_bit);
                    const __m256i s2_2  = _mm256_cmpeq_epi8(aux, sign_bit);
                    const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
                    sp += 8;
                    const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
                    const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
                    const short ls1 = (short)(2u * (uint32_t)(b[i].scales[ib32/2] & 0xf) + 1u);
                    const short ls2 = (short)(2u * (uint32_t)(b[i].scales[ib32/2] >> 4) + 1u);
                    sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, _mm256_set1_epi16(ls1)));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, _mm256_set1_epi16(ls2)));
                    qs += 16;
                }
                const __m256i sum12 = _mm256_add_epi32(sumi1, sumi2);
                sumf += (double)d * (double)hsum256_epi32(sum12);
            }
            y_out[r] = (float)sumf;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ3_XXS: true AVX2 q8_K dot (from scratch, replaces the scalar-decode
    // fallback). Grid via set_epi32; sign bytes expanded through the 64-bit
    // keven table (ksigns64 == GGML keven_signs_q2xs) and sign_epi8; dot via
    // maddubs->madd with scale 2*ls+1. Integer part is exact; block results
    // accumulate in double and the row is scaled by 0.25 (GGML-verified;
    // also fixes the old scalar 0.125 2x error). Requires k % QK_K == 0 and
    // x_q8k. Block-exact-zero skipping is not applied, matching ref_scalar
    // for IQ types.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ3_XXS && x_q8k && (k % QK_K) == 0) {
        const size_t nb = k / QK_K;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq3_xxs*>(w_base + r * row_bytes);
            double sumf = 0.0;
            for (size_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(b[i].d) * x_q8k[i].d;
                const uint8_t* q3  = b[i].qs;
                const uint8_t* gas = b[i].qs + QK_K/4;
                const int8_t*  q8  = x_q8k[i].qs;
                __m256i sumi1 = _mm256_setzero_si256();
                __m256i sumi2 = _mm256_setzero_si256();
                for (int ib32 = 0; ib32 < (int)(QK_K/32); ib32 += 2) {
                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    const __m256i q2_1 = _mm256_set_epi32((int)iq3xxs_grid[q3[7]], (int)iq3xxs_grid[q3[6]],
                                                          (int)iq3xxs_grid[q3[5]], (int)iq3xxs_grid[q3[4]],
                                                          (int)iq3xxs_grid[q3[3]], (int)iq3xxs_grid[q3[2]],
                                                          (int)iq3xxs_grid[q3[1]], (int)iq3xxs_grid[q3[0]]);
                    q3 += 8;
                    const __m256i q2_2 = _mm256_set_epi32((int)iq3xxs_grid[q3[7]], (int)iq3xxs_grid[q3[6]],
                                                          (int)iq3xxs_grid[q3[5]], (int)iq3xxs_grid[q3[4]],
                                                          (int)iq3xxs_grid[q3[3]], (int)iq3xxs_grid[q3[2]],
                                                          (int)iq3xxs_grid[q3[1]], (int)iq3xxs_grid[q3[0]]);
                    q3 += 8;
                    uint32_t aux32[2];
                    std::memcpy(aux32, gas, 8); gas += 8;
                    const __m256i s2_1 = _mm256_set_epi64x((long long)ksigns64[(aux32[0] >> 21) & 127],
                                                           (long long)ksigns64[(aux32[0] >> 14) & 127],
                                                           (long long)ksigns64[(aux32[0] >>  7) & 127],
                                                           (long long)ksigns64[(aux32[0] >>  0) & 127]);
                    const __m256i s2_2 = _mm256_set_epi64x((long long)ksigns64[(aux32[1] >> 21) & 127],
                                                           (long long)ksigns64[(aux32[1] >> 14) & 127],
                                                           (long long)ksigns64[(aux32[1] >>  7) & 127],
                                                           (long long)ksigns64[(aux32[1] >>  0) & 127]);
                    // ksigns64 bytes are 0x00/0xff: negate via xor/sub (sign_epi8
                    // would treat 0x00 as "zero", not "positive").
                    const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
                    const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
                    const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
                    const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
                    const short ls1 = (short)(2u * (aux32[0] >> 28) + 1u);
                    const short ls2 = (short)(2u * (aux32[1] >> 28) + 1u);
                    sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, _mm256_set1_epi16(ls1)));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, _mm256_set1_epi16(ls2)));
                }
                const __m256i sum12 = _mm256_add_epi32(sumi1, sumi2);
                sumf += (double)d * (double)hsum256_epi32(sum12);
            }
            y_out[r] = (float)(0.25 * sumf);
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ1_S: true AVX2 q8_K dot (from scratch, replaces the scalar-decode
    // fallback). Grid indices qs[l] | ((qh >> 3l & 7) << 8) per 32 lanes;
    // grid dot via mul_add_epi8 (sign_epi8 + maddubs), per-32 scale
    // ls = 2*((qh>>12)&7)+1; the delta correction uses q8 block sums
    // (bsums) scaled by IQ1S_DELTA with sign from qh bit 15. Integer parts
    // are exact; block results accumulate in double. Requires k % QK_K == 0
    // and x_q8k; block-exact-zero skipping is not applied, matching
    // ref_scalar for IQ types.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ1_S && x_q8k && (k % QK_K) == 0) {
        const size_t nb = k / QK_K;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq1_s*>(w_base + r * row_bytes);
            double sumf = 0.0;
            for (size_t i = 0; i < nb; ++i) {
                const int8_t*  q8 = x_q8k[i].qs;
                const uint8_t* qs = b[i].qs;
                const uint16_t* qh = b[i].qh;
                __m256i sumi = _mm256_setzero_si256();
                int sumi1 = 0;
                for (int ib = 0; ib < (int)(QK_K/32); ib += 2) {
                    const __m256i q1b_1 = _mm256_set_epi64x((long long)iq1s_grid[qs[3] | ((qh[ib+0] >> 1) & 0x700)], (long long)iq1s_grid[qs[2] | ((qh[ib+0] << 2) & 0x700)],
                                                            (long long)iq1s_grid[qs[1] | ((qh[ib+0] << 5) & 0x700)], (long long)iq1s_grid[qs[0] | ((qh[ib+0] << 8) & 0x700)]);
                    const __m256i q1b_2 = _mm256_set_epi64x((long long)iq1s_grid[qs[7] | ((qh[ib+1] >> 1) & 0x700)], (long long)iq1s_grid[qs[6] | ((qh[ib+1] << 2) & 0x700)],
                                                            (long long)iq1s_grid[qs[5] | ((qh[ib+1] << 5) & 0x700)], (long long)iq1s_grid[qs[4] | ((qh[ib+1] << 8) & 0x700)]);
                    qs += 8;
                    const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    const __m256i dot1 = mul_add_epi8(q1b_1, q8b_1);
                    const __m256i dot2 = mul_add_epi8(q1b_2, q8b_2);
                    const int16_t ls1 = (int16_t)(2*((qh[ib+0] >> 12) & 7) + 1);
                    const int16_t ls2 = (int16_t)(2*((qh[ib+1] >> 12) & 7) + 1);
                    const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(ls1));
                    const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(ls2));
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p1, p2));
                    sumi1 += (x_q8k[i].bsums[2*ib+0] + x_q8k[i].bsums[2*ib+1]) * ((qh[ib+0] & 0x8000) ? -1 : 1) * ls1
                           + (x_q8k[i].bsums[2*ib+2] + x_q8k[i].bsums[2*ib+3]) * ((qh[ib+1] & 0x8000) ? -1 : 1) * ls2;
                }
                const float d = x_q8k[i].d * fp16_to_fp32(b[i].d);
                sumf += (double)d * ((double)hsum256_epi32(sumi) + (double)IQ1S_DELTA * (double)sumi1);
            }
            y_out[r] = (float)sumf;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ1_M: true AVX2 q8_K dot (from scratch, replaces the scalar-decode
    // fallback). Grid indices qs[l] | ((qh[l/2] << (8-4*(l%2))) & 0x700);
    // 3-bit scales decoded once per block with srlv + idx-walk (GGML x86
    // form); delta correction (sign from qh bits 3/7, scaled by
    // IQ1M_DELTA) accumulated in a second integer lane group. Integer
    // parts are exact; block results accumulate in double. Requires
    // k % QK_K == 0 and x_q8k; block-exact-zero skipping is not applied,
    // matching ref_scalar for IQ types.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ1_M && x_q8k && (k % QK_K) == 0) {
        const __m256i mask3 = _mm256_set1_epi16(0x7);
        const __m256i mone16 = _mm256_set1_epi16(1);
        const __m256i mone8 = _mm256_set1_epi8(1);
        const __m256i mtwo8 = _mm256_set1_epi8(2);
        // VPSHUFB cannot cross 128-bit lanes so odd shifts go to upper half.
        const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
        const size_t nb = k / QK_K;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq1_m*>(w_base + r * row_bytes);
            double sumf = 0.0;
            for (size_t i = 0; i < nb; ++i) {
                const int8_t*  q8 = x_q8k[i].qs;
                const uint8_t* qs = b[i].qs;
                const uint8_t* qh = b[i].qh;
                const uint16_t* sc = (const uint16_t*)b[i].scales;
                iq1m_scale_t scale;
                scale.u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
                __m256i scales = _mm256_set1_epi64x(*(const uint64_t*)sc);
                scales = _mm256_srlv_epi64(scales, scales_shift);
                scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask3), 1), mone16);
                __m256i scales_idx1 = _mm256_set1_epi16(0x0100);
                __m256i scales_idx2 = _mm256_add_epi8(scales_idx1, _mm256_set1_epi8(8));
                __m256i sumi1 = _mm256_setzero_si256();
                __m256i sumi2 = _mm256_setzero_si256();
                for (int ib = 0; ib < (int)(QK_K/32); ib += 2) {
                    const __m256i q1b_1 = _mm256_set_epi64x(
                            (long long)iq1s_grid[qs[3] | (((uint16_t)qh[1] << 4) & 0x700)], (long long)iq1s_grid[qs[2] | (((uint16_t)qh[1] << 8) & 0x700)],
                            (long long)iq1s_grid[qs[1] | (((uint16_t)qh[0] << 4) & 0x700)], (long long)iq1s_grid[qs[0] | (((uint16_t)qh[0] << 8) & 0x700)]);
                    const __m256i q1b_2 = _mm256_set_epi64x(
                            (long long)iq1s_grid[qs[7] | (((uint16_t)qh[3] << 4) & 0x700)], (long long)iq1s_grid[qs[6] | (((uint16_t)qh[3] << 8) & 0x700)],
                            (long long)iq1s_grid[qs[5] | (((uint16_t)qh[2] << 4) & 0x700)], (long long)iq1s_grid[qs[4] | (((uint16_t)qh[2] << 8) & 0x700)]);
                    const __m256i delta1 = _mm256_set_epi64x(qh[1] & 0x80 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101,
                                                             qh[1] & 0x08 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101,
                                                             qh[0] & 0x80 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101,
                                                             qh[0] & 0x08 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101);
                    const __m256i delta2 = _mm256_set_epi64x(qh[3] & 0x80 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101,
                                                             qh[3] & 0x08 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101,
                                                             qh[2] & 0x80 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101,
                                                             qh[2] & 0x08 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101);
                    const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    const __m256i dot1 = mul_add_epi8(q1b_1, q8b_1);
                    const __m256i dot2 = mul_add_epi8(q1b_2, q8b_2);
                    const __m256i dot3 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_1, delta1));
                    const __m256i dot4 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_2, delta2));
                    const __m256i scale1 = _mm256_shuffle_epi8(scales, scales_idx1);
                    const __m256i scale2 = _mm256_shuffle_epi8(scales, scales_idx2);
                    scales_idx1 = _mm256_add_epi8(scales_idx1, mtwo8);
                    scales_idx2 = _mm256_add_epi8(scales_idx2, mtwo8);
                    const __m256i p1 = _mm256_madd_epi16(dot1, scale1);
                    const __m256i p2 = _mm256_madd_epi16(dot2, scale2);
                    const __m256i p3 = _mm256_madd_epi16(dot3, scale1);
                    const __m256i p4 = _mm256_madd_epi16(dot4, scale2);
                    sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p1, p2));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(p3, p4));
                    qs += 8; qh += 4;
                }
                const float d = x_q8k[i].d * fp16_to_fp32(scale.f16);
                sumf += (double)d * ((double)hsum256_epi32(sumi1) + (double)IQ1M_DELTA * (double)hsum256_epi32(sumi2));
            }
            y_out[r] = (float)sumf;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ2_XXS: true AVX2 q8_K dot (from scratch, replaces the scalar-decode
    // fallback). Grid indices are the low bytes of aux32[0] (8 grids per
    // 32-lane half); 7-bit sign codes expand through ksigns64 (0x00/0xff
    // bytes) with the xor/sub negate idiom. Dot via maddubs->madd with
    // scale 2*ls+1 where ls = aux32[1/3] >> 28. Integer part is exact;
    // block results accumulate in double and the row is scaled by 0.125
    // (GGML-verified; identical to ref_scalar). Requires k % QK_K == 0 and
    // x_q8k; block-exact-zero skipping is not applied, matching ref_scalar
    // for IQ types.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ2_XXS && x_q8k && (k % QK_K) == 0) {
        const size_t nb = k / QK_K;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq2_xxs*>(w_base + r * row_bytes);
            double sumf = 0.0;
            for (size_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(b[i].d) * x_q8k[i].d;
                const uint16_t* q2 = b[i].qs;
                const int8_t*  q8  = x_q8k[i].qs;
                __m256i sumi1 = _mm256_setzero_si256();
                __m256i sumi2 = _mm256_setzero_si256();
                for (int ib32 = 0; ib32 < (int)(QK_K/32); ib32 += 2) {
                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    uint32_t aux32[4];
                    std::memcpy(aux32, q2, 4 * sizeof(uint32_t)); q2 += 8;
                    const uint8_t* aux8 = (const uint8_t*)aux32;
                    const __m256i q2_1 = _mm256_set_epi64x((long long)iq2xxs_grid[aux8[3]], (long long)iq2xxs_grid[aux8[2]],
                                                           (long long)iq2xxs_grid[aux8[1]], (long long)iq2xxs_grid[aux8[0]]);
                    const __m256i q2_2 = _mm256_set_epi64x((long long)iq2xxs_grid[aux8[11]], (long long)iq2xxs_grid[aux8[10]],
                                                           (long long)iq2xxs_grid[aux8[9]], (long long)iq2xxs_grid[aux8[8]]);
                    const __m256i s2_1 = _mm256_set_epi64x((long long)ksigns64[(aux32[1] >> 21) & 127], (long long)ksigns64[(aux32[1] >> 14) & 127],
                                                           (long long)ksigns64[(aux32[1] >>  7) & 127], (long long)ksigns64[(aux32[1] >>  0) & 127]);
                    const __m256i s2_2 = _mm256_set_epi64x((long long)ksigns64[(aux32[3] >> 21) & 127], (long long)ksigns64[(aux32[3] >> 14) & 127],
                                                           (long long)ksigns64[(aux32[3] >>  7) & 127], (long long)ksigns64[(aux32[3] >>  0) & 127]);
                    const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
                    const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
                    const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
                    const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
                    const uint16_t ls1 = (uint16_t)(aux32[1] >> 28);
                    const uint16_t ls2 = (uint16_t)(aux32[3] >> 28);
                    sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, _mm256_set1_epi16((short)(2 * ls1 + 1))));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, _mm256_set1_epi16((short)(2 * ls2 + 1))));
                }
                const __m256i sum12 = _mm256_add_epi32(sumi1, sumi2);
                sumf += 0.125 * (double)d * (double)hsum256_epi32(sum12);
            }
            y_out[r] = (float)sumf;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ2_S: true AVX2 q8_K dot (from scratch, replaces the scalar-decode
    // fallback). Grid indices are qs[l] | ((qh << (8-2l)) & 0x300) per 32
    // lanes; sign words (uint16 pairs) expand through pshufb+cmpeq exactly
    // like the IQ3_S path; nibble scales (2s+1) broadcast per sub-block via
    // scale_shuffle_k4. Integer part is exact; block results accumulate in
    // double and the row is scaled by 0.125 (GGML-verified; identical to
    // ref_scalar). Requires k % QK_K == 0 and x_q8k; block-exact-zero
    // skipping is not applied, matching ref_scalar for IQ types.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ2_S && x_q8k && (k % QK_K) == 0) {
        static const uint8_t k_mask1[32] = {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00, 0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
                                            0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02, 0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03};
        static const uint8_t k_mask2[32] = {0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80, 0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,
                                            0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80, 0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80};
        const __m128i m4 = _mm_set1_epi8(0xf);
        const __m128i m1 = _mm_set1_epi8(1);
        const __m256i mask1 = _mm256_loadu_si256((const __m256i*)k_mask1);
        const __m256i mask2 = _mm256_loadu_si256((const __m256i*)k_mask2);

        const size_t nb = k / QK_K;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq2_s*>(w_base + r * row_bytes);
            double sumf = 0.0;
            for (size_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(b[i].d) * x_q8k[i].d;
                const uint8_t* qs = b[i].qs;
                const uint8_t* qh = b[i].qh;
                const uint16_t* signs = (const uint16_t*)(b[i].qs + QK_K/8);
                const int8_t* q8  = x_q8k[i].qs;

                uint64_t aux64;
                std::memcpy(&aux64, b[i].scales, 8);
                const __m128i scales8 = _mm_add_epi8(_mm_slli_epi16(_mm_and_si128(_mm_set_epi64x((long long)(aux64 >> 4), (long long)aux64), m4), 1), m1);
                const __m256i scales16 = _mm256_cvtepi8_epi16(scales8);

                __m256i sumi1 = _mm256_setzero_si256();
                __m256i sumi2 = _mm256_setzero_si256();
                for (int ib32 = 0; ib32 < (int)(QK_K/32); ib32 += 2) {
                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    const __m256i q2_1 = _mm256_set_epi64x((long long)iq2s_grid[qs[3] | ((qh[ib32+0] << 2) & 0x300)],
                                                           (long long)iq2s_grid[qs[2] | ((qh[ib32+0] << 4) & 0x300)],
                                                           (long long)iq2s_grid[qs[1] | ((qh[ib32+0] << 6) & 0x300)],
                                                           (long long)iq2s_grid[qs[0] | ((qh[ib32+0] << 8) & 0x300)]);
                    const __m256i q2_2 = _mm256_set_epi64x((long long)iq2s_grid[qs[7] | ((qh[ib32+1] << 2) & 0x300)],
                                                           (long long)iq2s_grid[qs[6] | ((qh[ib32+1] << 4) & 0x300)],
                                                           (long long)iq2s_grid[qs[5] | ((qh[ib32+1] << 6) & 0x300)],
                                                           (long long)iq2s_grid[qs[4] | ((qh[ib32+1] << 8) & 0x300)]);
                    qs += 8;

                    __m256i aux256 = _mm256_set1_epi32(signs[0] | ((uint32_t)signs[1] << 16));
                    aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
                    const __m256i s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
                    const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);

                    aux256 = _mm256_set1_epi32(signs[2] | ((uint32_t)signs[3] << 16));
                    aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
                    const __m256i s2_2 = _mm256_cmpeq_epi8(aux256, mask2);
                    const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);

                    signs += 4;

                    const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
                    const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);

                    const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_shuffle_epi8(scales16, scale_shuffle_k4(ib32+0)));
                    const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_shuffle_epi8(scales16, scale_shuffle_k4(ib32+1)));
                    sumi1 = _mm256_add_epi32(sumi1, p1);
                    sumi2 = _mm256_add_epi32(sumi2, p2);
                }
                const __m256i sum12 = _mm256_add_epi32(sumi1, sumi2);
                sumf += 0.125 * (double)d * (double)hsum256_epi32(sum12);
            }
            y_out[r] = (float)sumf;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ2_XS: true AVX2 q8_K dot (from scratch, replaces the scalar-decode
    // fallback). Grid indices come from the 9 low bits of each uint16 code;
    // the 7-bit sign code is expanded to 8 sign bits with the popcount-trick
    // parity helper (bit_helper + srli16/xor/shuffle), then applied to q8
    // with sign_epi8 (cmpeq yields 0x00/0xff, so "or 1" keeps positives at
    // +1). Dot via maddubs->madd with 2*ls+1 scales broadcast per 32-lane
    // sub-block. Integer part is exact; block results accumulate in double.
    // Requires k % QK_K == 0 and x_q8k; block-exact-zero skipping is not
    // applied, matching ref_scalar for IQ types.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ2_XS && x_q8k && (k % QK_K) == 0) {
        static const char k_bss1[32] = {
            0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00, 0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02,
            0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04, 0x06,0x06,0x06,0x06,0x06,0x06,0x06,0x06 };
        static const char k_bss2[32] = {
            0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08, 0x0a,0x0a,0x0a,0x0a,0x0a,0x0a,0x0a,0x0a,
            0x0c,0x0c,0x0c,0x0c,0x0c,0x0c,0x0c,0x0c, 0x0e,0x0e,0x0e,0x0e,0x0e,0x0e,0x0e,0x0e };
        static const uint8_t k_bsm[32] = {
            0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80, 0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,
            0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80, 0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80 };
        static const uint8_t k_kbh[32] = {
            0x00,0x80,0x80,0x00,0x80,0x00,0x00,0x80, 0x80,0x00,0x00,0x80,0x00,0x80,0x80,0x00,
            0x00,0x80,0x80,0x00,0x80,0x00,0x00,0x80, 0x80,0x00,0x00,0x80,0x00,0x80,0x80,0x00 };
        const __m256i bit_selector_mask    = _mm256_loadu_si256((const __m256i*)k_bsm);
        const __m256i block_sign_shuffle_1 = _mm256_loadu_si256((const __m256i*)k_bss1);
        const __m256i block_sign_shuffle_2 = _mm256_loadu_si256((const __m256i*)k_bss2);
        const __m256i bit_helper           = _mm256_loadu_si256((const __m256i*)k_kbh);
        const __m256i mone = _mm256_set1_epi8(1);
        const __m256i m511 = _mm256_set1_epi16(511);
        const __m128i m4 = _mm_set1_epi8(0xf);
        const __m128i m1 = _mm_set1_epi8(1);

        const size_t nb = k / QK_K;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq2_xs*>(w_base + r * row_bytes);
            double sumf = 0.0;
            for (size_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(b[i].d) * x_q8k[i].d;
                const uint16_t* q2 = b[i].qs;
                const int8_t*  q8  = x_q8k[i].qs;
                uint64_t aux64;
                std::memcpy(&aux64, b[i].scales, 8);
                __m128i stmp = _mm_set1_epi64x((long long)aux64);
                stmp = _mm_unpacklo_epi8(_mm_and_si128(stmp, m4), _mm_and_si128(_mm_srli_epi16(stmp, 4), m4));
                const __m128i scales = _mm_add_epi8(_mm_slli_epi16(stmp, 1), m1);

                __m256i sumi1 = _mm256_setzero_si256();
                __m256i sumi2 = _mm256_setzero_si256();
                for (int ib32 = 0; ib32 < (int)(QK_K/32); ib32 += 4) {
                    const __m256i q2_data = _mm256_loadu_si256((const __m256i*)q2); q2 += 16;
                    const __m256i aux_gindex = _mm256_and_si256(q2_data, m511);
                    const uint16_t* gindex = (const uint16_t*)&aux_gindex;
                    const __m256i partial_sign_bits        = _mm256_srli_epi16(q2_data, 9);
                    const __m256i partial_sign_bits_upper  = _mm256_srli_epi16(q2_data, 13);
                    const __m256i partial_sign_bits_for_counting = _mm256_xor_si256(partial_sign_bits, partial_sign_bits_upper);
                    const __m256i odd_bits = _mm256_shuffle_epi8(bit_helper, partial_sign_bits_for_counting);
                    const __m256i full_sign_bits = _mm256_or_si256(partial_sign_bits, odd_bits);

                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                    const __m256i q8_4 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

                    const __m256i q2_1 = _mm256_set_epi64x((long long)iq2xs_grid[gindex[3]], (long long)iq2xs_grid[gindex[2]], (long long)iq2xs_grid[gindex[1]], (long long)iq2xs_grid[gindex[0]]);
                    const __m256i q2_2 = _mm256_set_epi64x((long long)iq2xs_grid[gindex[7]], (long long)iq2xs_grid[gindex[6]], (long long)iq2xs_grid[gindex[5]], (long long)iq2xs_grid[gindex[4]]);
                    const __m256i q2_3 = _mm256_set_epi64x((long long)iq2xs_grid[gindex[11]], (long long)iq2xs_grid[gindex[10]], (long long)iq2xs_grid[gindex[9]], (long long)iq2xs_grid[gindex[8]]);
                    const __m256i q2_4 = _mm256_set_epi64x((long long)iq2xs_grid[gindex[15]], (long long)iq2xs_grid[gindex[14]], (long long)iq2xs_grid[gindex[13]], (long long)iq2xs_grid[gindex[12]]);

                    const __m128i full_signs_l = _mm256_castsi256_si128(full_sign_bits);
                    const __m128i full_signs_h = _mm256_extractf128_si256(full_sign_bits, 1);
                    const __m256i full_signs_1 = _mm256_set_m128i(full_signs_l, full_signs_l);
                    const __m256i full_signs_2 = _mm256_set_m128i(full_signs_h, full_signs_h);

                    __m256i signs;
                    signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_1);
                    signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
                    const __m256i q8s_1 = _mm256_sign_epi8(q8_1, _mm256_or_si256(signs, mone));
                    signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_2);
                    signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
                    const __m256i q8s_2 = _mm256_sign_epi8(q8_2, _mm256_or_si256(signs, mone));
                    signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_1);
                    signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
                    const __m256i q8s_3 = _mm256_sign_epi8(q8_3, _mm256_or_si256(signs, mone));
                    signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_2);
                    signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
                    const __m256i q8s_4 = _mm256_sign_epi8(q8_4, _mm256_or_si256(signs, mone));

                    const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
                    const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
                    const __m256i dot3 = _mm256_maddubs_epi16(q2_3, q8s_3);
                    const __m256i dot4 = _mm256_maddubs_epi16(q2_4, q8s_4);

                    const __m256i sc1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_epi8(ib32+0)));
                    const __m256i sc2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_epi8(ib32+1)));
                    const __m256i sc3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_epi8(ib32+2)));
                    const __m256i sc4 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_epi8(ib32+3)));

                    sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, sc1));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, sc2));
                    sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot3, sc3));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot4, sc4));
                }
                const __m256i sum12 = _mm256_add_epi32(sumi1, sumi2);
                // Factor 0.125: (2s+1)*0.125 == dequant (0.5+s)*0.25, matching
                // GGML vec_dot_iq2_xs_q8_K and ref_scalar.
                sumf += 0.125 * (double)d * (double)hsum256_epi32(sum12);
            }
            y_out[r] = (float)sumf;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Fast 4-Row Simultaneous Q4_K Microkernel (4x L1D x_q8k reuse + F16C + 1x hadd/sb!)
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::Q4_K && n_rows >= 4) {
        const size_t nb = k / 256;
        size_t r = 0;
        for (; r + 4 <= n_rows; r += 4) {
            const auto* wb0 = reinterpret_cast<const block_q4_K*>(w_base + (r + 0) * row_bytes);
            const auto* wb1 = reinterpret_cast<const block_q4_K*>(w_base + (r + 1) * row_bytes);
            const auto* wb2 = reinterpret_cast<const block_q4_K*>(w_base + (r + 2) * row_bytes);
            const auto* wb3 = reinterpret_cast<const block_q4_K*>(w_base + (r + 3) * row_bytes);
            __m128 tot4 = _mm_setzero_ps();

            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                // Prefetch next block (b+1) qs+0 and qs+32 per row (64B of 144B block).
                // Distance is 1 block; full-span/larger-distance prefetch is unbenchmarked.
                if (b + 1 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(wb0[b + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb0[b + 1].qs + 32), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb1[b + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb1[b + 1].qs + 32), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb2[b + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb2[b + 1].qs + 32), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb3[b + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb3[b + 1].qs + 32), _MM_HINT_T0);
                }
                __m256i acc0 = _mm256_setzero_si256();
                __m256i acc1 = _mm256_setzero_si256();
                __m256i acc2 = _mm256_setzero_si256();
                __m256i acc3 = _mm256_setzero_si256();
                int32_t msum0 = 0, msum1 = 0, msum2 = 0, msum3 = 0;

                // 2-chunk unrolled: load 8 weight chunks (4 rows x 2 chunks) before
                // processing any. Scale/min decoded once per row per block with the
                // GGML vector utmp decode (replaces 8 scalar unpacks per row).
                uint16_t scs[4][8], mns[4][8];
                const block_q4_K* wbs[4] = {wb0, wb1, wb2, wb3};
                for (int row = 0; row < 4; ++row) {
                    uint32_t utmp[4];
                    std::memcpy(utmp, wbs[row][b].scales, 12);
                    utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0fu) | (((utmp[1] >> 6) & 0x03030303u) << 4);
                    const uint32_t uaux = utmp[1] & 0x3f3f3f3fu;
                    utmp[1] = (utmp[2] & 0x0f0f0f0fu) | (((utmp[0] >> 6) & 0x03030303u) << 4);
                    utmp[2] = uaux;
                    utmp[0] &= 0x3f3f3f3fu;
                    const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
                        _mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]));
                    _mm_storeu_si128((__m128i*)scs[row], _mm256_castsi256_si128(mins_and_scales));
                    _mm_storeu_si128((__m128i*)mns[row], _mm256_extracti128_si256(mins_and_scales, 1));
                }

                for (int chunk = 0; chunk < 4; chunk += 2) {
                    const __m256i x0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64));
                    const __m256i x1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64 + 32));
                    const __m256i x0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + (chunk + 1) * 64));
                    const __m256i x1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + (chunk + 1) * 64 + 32));
                    const int32_t bs_lo_a = x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1];
                    const int32_t bs_hi_a = x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3];
                    const int32_t bs_lo_b = x_q8k[b].bsums[4 * (chunk + 1) + 0] + x_q8k[b].bsums[4 * (chunk + 1) + 1];
                    const int32_t bs_hi_b = x_q8k[b].bsums[4 * (chunk + 1) + 2] + x_q8k[b].bsums[4 * (chunk + 1) + 3];

                    const __m256i qp0a = load256_maybe_stream(wb0[b].qs + chunk * 32, is_cold_stream);
                    const __m256i qp0b = load256_maybe_stream(wb0[b].qs + (chunk + 1) * 32, is_cold_stream);
                    const __m256i qp1a = load256_maybe_stream(wb1[b].qs + chunk * 32, is_cold_stream);
                    const __m256i qp1b = load256_maybe_stream(wb1[b].qs + (chunk + 1) * 32, is_cold_stream);
                    const __m256i qp2a = load256_maybe_stream(wb2[b].qs + chunk * 32, is_cold_stream);
                    const __m256i qp2b = load256_maybe_stream(wb2[b].qs + (chunk + 1) * 32, is_cold_stream);
                    const __m256i qp3a = load256_maybe_stream(wb3[b].qs + chunk * 32, is_cold_stream);
                    const __m256i qp3b = load256_maybe_stream(wb3[b].qs + (chunk + 1) * 32, is_cold_stream);

                    // --- Process chunk A (rows 0-3) ---
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qp0a, low_mask), x0a), _mm256_set1_epi16(scs[0][2*chunk+0])));
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qp0a, 4), low_mask), x1a), _mm256_set1_epi16(scs[0][2*chunk+1])));
                    msum0 += mns[0][2*chunk+0] * bs_lo_a + mns[0][2*chunk+1] * bs_hi_a;
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qp1a, low_mask), x0a), _mm256_set1_epi16(scs[1][2*chunk+0])));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qp1a, 4), low_mask), x1a), _mm256_set1_epi16(scs[1][2*chunk+1])));
                    msum1 += mns[1][2*chunk+0] * bs_lo_a + mns[1][2*chunk+1] * bs_hi_a;
                    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qp2a, low_mask), x0a), _mm256_set1_epi16(scs[2][2*chunk+0])));
                    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qp2a, 4), low_mask), x1a), _mm256_set1_epi16(scs[2][2*chunk+1])));
                    msum2 += mns[2][2*chunk+0] * bs_lo_a + mns[2][2*chunk+1] * bs_hi_a;
                    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qp3a, low_mask), x0a), _mm256_set1_epi16(scs[3][2*chunk+0])));
                    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qp3a, 4), low_mask), x1a), _mm256_set1_epi16(scs[3][2*chunk+1])));
                    msum3 += mns[3][2*chunk+0] * bs_lo_a + mns[3][2*chunk+1] * bs_hi_a;

                    // --- Process chunk B (rows 0-3) ---
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qp0b, low_mask), x0b), _mm256_set1_epi16(scs[0][2*(chunk+1)+0])));
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qp0b, 4), low_mask), x1b), _mm256_set1_epi16(scs[0][2*(chunk+1)+1])));
                    msum0 += mns[0][2*(chunk+1)+0] * bs_lo_b + mns[0][2*(chunk+1)+1] * bs_hi_b;
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qp1b, low_mask), x0b), _mm256_set1_epi16(scs[1][2*(chunk+1)+0])));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qp1b, 4), low_mask), x1b), _mm256_set1_epi16(scs[1][2*(chunk+1)+1])));
                    msum1 += mns[1][2*(chunk+1)+0] * bs_lo_b + mns[1][2*(chunk+1)+1] * bs_hi_b;
                    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qp2b, low_mask), x0b), _mm256_set1_epi16(scs[2][2*(chunk+1)+0])));
                    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qp2b, 4), low_mask), x1b), _mm256_set1_epi16(scs[2][2*(chunk+1)+1])));
                    msum2 += mns[2][2*(chunk+1)+0] * bs_lo_b + mns[2][2*(chunk+1)+1] * bs_hi_b;
                    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qp3b, low_mask), x0b), _mm256_set1_epi16(scs[3][2*(chunk+1)+0])));
                    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qp3b, 4), low_mask), x1b), _mm256_set1_epi16(scs[3][2*(chunk+1)+1])));
                    msum3 += mns[3][2*(chunk+1)+0] * bs_lo_b + mns[3][2*(chunk+1)+1] * bs_hi_b;
                }

                __m128i dot4;
                hsum4x256_epi32(acc0, acc1, acc2, acc3, &dot4);
                const __m128i dm_h = _mm_setr_epi16(
                    wb0[b].d, wb1[b].d, wb2[b].d, wb3[b].d,
                    wb0[b].dmin, wb1[b].dmin, wb2[b].dmin, wb3[b].dmin);
                const __m256 dm_f = _mm256_mul_ps(_mm256_cvtph_ps(dm_h), _mm256_set1_ps(x_q8k[b].d));
                const __m128 d4   = _mm256_castps256_ps128(dm_f);
                const __m128 m4   = _mm256_extractf128_ps(dm_f, 1);
                const __m128 minv = _mm_cvtepi32_ps(_mm_setr_epi32(msum0, msum1, msum2, msum3));
                tot4              = _mm_add_ps(tot4, _mm_fmsub_ps(d4, _mm_cvtepi32_ps(dot4), _mm_mul_ps(m4, minv)));
            }
            _mm_storeu_ps(y_out + r, tot4);
        }
        if (r == n_rows) return;
        w_base += r * row_bytes;
        y_out  += r;
        n_rows -= r;
    }

    // ------------------------------------------------------------------------
    // 4-Row IQ2_XXS (shared x_q8k decode amortized across 4 weight rows)
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ2_XXS && n_rows >= 4 && x_q8k) {
        const size_t nb = k / QK_K;
        size_t r = 0;
        for (; r + 4 <= n_rows; r += 4) {
            const auto* b0 = reinterpret_cast<const block_iq2_xxs*>(w_base + (r+0)*row_bytes);
            const auto* b1 = reinterpret_cast<const block_iq2_xxs*>(w_base + (r+1)*row_bytes);
            const auto* b2 = reinterpret_cast<const block_iq2_xxs*>(w_base + (r+2)*row_bytes);
            const auto* b3 = reinterpret_cast<const block_iq2_xxs*>(w_base + (r+3)*row_bytes);
            double s0=0.0,s1=0.0,s2=0.0,s3=0.0;
            for (size_t i = 0; i < nb; ++i) {
                const block_q8_K* yb = &x_q8k[i];
                const float d0 = fp16_to_fp32(b0[i].d) * yb->d;
                const float d1 = fp16_to_fp32(b1[i].d) * yb->d;
                const float d2 = fp16_to_fp32(b2[i].d) * yb->d;
                const float d3 = fp16_to_fp32(b3[i].d) * yb->d;
                const int8_t* q8 = yb->qs;
                int32_t bs0=0,bs1=0,bs2=0,bs3=0;
                const uint16_t* q20 = reinterpret_cast<const uint16_t*>(b0[i].qs);
                const uint16_t* q21 = reinterpret_cast<const uint16_t*>(b1[i].qs);
                const uint16_t* q22 = reinterpret_cast<const uint16_t*>(b2[i].qs);
                const uint16_t* q23 = reinterpret_cast<const uint16_t*>(b3[i].qs);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t a0[2],a1[2],a2[2],a3[2];
                    std::memcpy(a0,q20+4*ib32,8); std::memcpy(a1,q21+4*ib32,8); std::memcpy(a2,q22+4*ib32,8); std::memcpy(a3,q23+4*ib32,8);
                    const uint32_t ls0=2u*(a0[1]>>28)+1u, ls1=2u*(a1[1]>>28)+1u, ls2=2u*(a2[1]>>28)+1u, ls3=2u*(a3[1]>>28)+1u;
                    const uint8_t* x0=(const uint8_t*)a0; const uint8_t* x1=(const uint8_t*)a1; const uint8_t* x2=(const uint8_t*)a2; const uint8_t* x3=(const uint8_t*)a3;
                    int32_t su0=0,su1=0,su2=0,su3=0;
                    for (int l=0;l<4;l++){
                        const uint8_t* g0=(const uint8_t*)(iq2xxs_grid+x0[l]); const uint8_t sg0=ksigns_iq2xs[(a0[1]>>(7*l))&127];
                        const uint8_t* g1=(const uint8_t*)(iq2xxs_grid+x1[l]); const uint8_t sg1=ksigns_iq2xs[(a1[1]>>(7*l))&127];
                        const uint8_t* g2=(const uint8_t*)(iq2xxs_grid+x2[l]); const uint8_t sg2=ksigns_iq2xs[(a2[1]>>(7*l))&127];
                        const uint8_t* g3=(const uint8_t*)(iq2xxs_grid+x3[l]); const uint8_t sg3=ksigns_iq2xs[(a3[1]>>(7*l))&127];
                        for(int j=0;j<8;j++){
                            int qv=(int)q8[l*8+j];
                            su0 += (int)g0[j]*qv*((sg0&kmask_iq2xs[j])?-1:1);
                            su1 += (int)g1[j]*qv*((sg1&kmask_iq2xs[j])?-1:1);
                            su2 += (int)g2[j]*qv*((sg2&kmask_iq2xs[j])?-1:1);
                            su3 += (int)g3[j]*qv*((sg3&kmask_iq2xs[j])?-1:1);
                        }
                    }
                    bs0 += su0*(int32_t)ls0; bs1 += su1*(int32_t)ls1; bs2 += su2*(int32_t)ls2; bs3 += su3*(int32_t)ls3;
                    q8 += 32;
                }
                s0 += (double)d0*(double)bs0; s1 += (double)d1*(double)bs1; s2 += (double)d2*(double)bs2; s3 += (double)d3*(double)bs3;
            }
            y_out[r+0]=(float)(0.125*s0); y_out[r+1]=(float)(0.125*s1); y_out[r+2]=(float)(0.125*s2); y_out[r+3]=(float)(0.125*s3);
        }
        if (r == n_rows) return;
        w_base += r * row_bytes; y_out += r; n_rows -= r;
    }

    // ------------------------------------------------------------------------
    // 4-Row IQ2_XS (shared x_q8k decode amortized across 4 weight rows)
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ2_XS && n_rows >= 4 && x_q8k) {
        const size_t nb = k / QK_K;
        size_t r = 0;
        for (; r + 4 <= n_rows; r += 4) {
            const auto* b0 = reinterpret_cast<const block_iq2_xs*>(w_base + (r+0)*row_bytes);
            const auto* b1 = reinterpret_cast<const block_iq2_xs*>(w_base + (r+1)*row_bytes);
            const auto* b2 = reinterpret_cast<const block_iq2_xs*>(w_base + (r+2)*row_bytes);
            const auto* b3 = reinterpret_cast<const block_iq2_xs*>(w_base + (r+3)*row_bytes);
            double s0=0,s1=0,s2=0,s3=0;
            for (size_t i = 0; i < nb; ++i) {
                const block_q8_K* yb = &x_q8k[i];
                const float d0=fp16_to_fp32(b0[i].d)*yb->d, d1=fp16_to_fp32(b1[i].d)*yb->d, d2=fp16_to_fp32(b2[i].d)*yb->d, d3=fp16_to_fp32(b3[i].d)*yb->d;
                const int8_t* q8 = yb->qs;
                int32_t bs0=0,bs1=0,bs2=0,bs3=0;
                const uint16_t* q20=b0[i].qs; const uint16_t* q21=b1[i].qs; const uint16_t* q22=b2[i].qs; const uint16_t* q23=b3[i].qs;
                const uint8_t* sc0=b0[i].scales; const uint8_t* sc1=b1[i].scales; const uint8_t* sc2=b2[i].scales; const uint8_t* sc3=b3[i].scales;
                for (int ib32=0; ib32<8; ++ib32){
                    const int ls0a=2*((int)sc0[ib32]&0xf)+1, ls0b=2*((int)sc0[ib32]>>4)+1;
                    const int ls1a=2*((int)sc1[ib32]&0xf)+1, ls1b=2*((int)sc1[ib32]>>4)+1;
                    const int ls2a=2*((int)sc2[ib32]&0xf)+1, ls2b=2*((int)sc2[ib32]>>4)+1;
                    const int ls3a=2*((int)sc3[ib32]&0xf)+1, ls3b=2*((int)sc3[ib32]>>4)+1;
                    int32_t su0=0,su1=0,su2=0,su3=0;
                    for(int l=0;l<4;l++){
                        const uint16_t v0=q20[4*ib32+l], v1=q21[4*ib32+l], v2=q22[4*ib32+l], v3=q23[4*ib32+l];
                        const uint8_t* g0=(const uint8_t*)(iq2xs_grid+(v0&511)); const uint8_t sg0=ksigns_iq2xs[v0>>9];
                        const uint8_t* g1=(const uint8_t*)(iq2xs_grid+(v1&511)); const uint8_t sg1=ksigns_iq2xs[v1>>9];
                        const uint8_t* g2=(const uint8_t*)(iq2xs_grid+(v2&511)); const uint8_t sg2=ksigns_iq2xs[v2>>9];
                        const uint8_t* g3=(const uint8_t*)(iq2xs_grid+(v3&511)); const uint8_t sg3=ksigns_iq2xs[v3>>9];
                        int32_t a0=0,a1=0,a2=0,a3=0;
                        for(int j=0;j<8;j++){ int qv=(int)q8[l*8+j]; a0+=(int)g0[j]*qv*((sg0&kmask_iq2xs[j])?-1:1); a1+=(int)g1[j]*qv*((sg1&kmask_iq2xs[j])?-1:1); a2+=(int)g2[j]*qv*((sg2&kmask_iq2xs[j])?-1:1); a3+=(int)g3[j]*qv*((sg3&kmask_iq2xs[j])?-1:1); }
                        const int ls0=(l<2)?ls0a:ls0b, ls1=(l<2)?ls1a:ls1b, ls2=(l<2)?ls2a:ls2b, ls3=(l<2)?ls3a:ls3b;
                        su0+=a0*ls0; su1+=a1*ls1; su2+=a2*ls2; su3+=a3*ls3;
                    }
                    bs0+=su0; bs1+=su1; bs2+=su2; bs3+=su3; q8+=32;
                }
                s0 += (double)d0*(double)bs0; s1 += (double)d1*(double)bs1; s2 += (double)d2*(double)bs2; s3 += (double)d3*(double)bs3;
            }
            y_out[r+0]=(float)(0.125*s0); y_out[r+1]=(float)(0.125*s1); y_out[r+2]=(float)(0.125*s2); y_out[r+3]=(float)(0.125*s3);
        }
        if (r == n_rows) return;
        w_base += r * row_bytes; y_out += r; n_rows -= r;
    }

    // ------------------------------------------------------------------------
    // Fast 4-Row Simultaneous Q8_0 Microkernel (4x L1D x_q80 reuse + F16C!)
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::Q8_0 && n_rows >= 4) {
        const size_t nb = k / 32;
        size_t r = 0;
        for (; r + 4 <= n_rows; r += 4) {
            const auto* wb0 = reinterpret_cast<const block_q8_0*>(w_base + (r + 0) * row_bytes);
            const auto* wb1 = reinterpret_cast<const block_q8_0*>(w_base + (r + 1) * row_bytes);
            const auto* wb2 = reinterpret_cast<const block_q8_0*>(w_base + (r + 2) * row_bytes);
            const auto* wb3 = reinterpret_cast<const block_q8_0*>(w_base + (r + 3) * row_bytes);
            __m128 tot4 = _mm_setzero_ps();

            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                // Block-level software prefetch for the NEXT 2 Q8_0 blocks (32 bytes/row each).
                if (b + 2 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(wb0[b + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb1[b + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb2[b + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb3[b + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb0[b + 2].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb1[b + 2].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb2[b + 2].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb3[b + 2].qs), _MM_HINT_T0);
                }
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                const __m256i p0 = avx2_dpbssd_s8(_mm256_setzero_si256(), load256_maybe_stream(wb0[b].qs, is_cold_stream), xv);
                const __m256i p1 = avx2_dpbssd_s8(_mm256_setzero_si256(), load256_maybe_stream(wb1[b].qs, is_cold_stream), xv);
                const __m256i p2 = avx2_dpbssd_s8(_mm256_setzero_si256(), load256_maybe_stream(wb2[b].qs, is_cold_stream), xv);
                const __m256i p3 = avx2_dpbssd_s8(_mm256_setzero_si256(), load256_maybe_stream(wb3[b].qs, is_cold_stream), xv);
                __m128i dot4;
                hsum4x256_epi32(p0, p1, p2, p3, &dot4);
                const __m128i dh = _mm_setr_epi16(wb0[b].d, wb1[b].d, wb2[b].d, wb3[b].d, x_q80[b].d, 0, 0, 0);
                const __m256 df  = _mm256_cvtph_ps(dh);
                const __m128 dw4 = _mm256_castps256_ps128(df);
                const __m128 dx  = _mm_broadcastss_ps(_mm256_extractf128_ps(df, 1));
                tot4             = _mm_fmadd_ps(_mm_mul_ps(dw4, dx), _mm_cvtepi32_ps(dot4), tot4);
            }
            _mm_storeu_ps(y_out + r, tot4);
        }
        if (r == n_rows) return;
        w_base += r * row_bytes;
        y_out  += r;
        n_rows -= r;
    }

    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t* wr = w_base + r * row_bytes;

        if (w_type == GgmlType::F32) {
            const auto* wf = reinterpret_cast<const float*>(wr);
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            size_t i = 0;
            if (k % 256 == 0) {
                for (size_t sb = 0; sb < k / 256; ++sb) {
                    if (sb < 64 && ((exact_zero_mask >> sb) & 1ULL)) continue;
                    for (size_t j = 0; j < 256; j += 16) {
                        const size_t idx = sb * 256 + j;
                        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wf + idx), _mm256_loadu_ps(x_f32 + idx), acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(wf + idx + 8), _mm256_loadu_ps(x_f32 + idx + 8), acc1);
                    }
                }
                y_out[r] = hsum256_ps(_mm256_add_ps(acc0, acc1));
                continue;
            }
            for (; i + 16 <= k; i += 16) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wf + i), _mm256_loadu_ps(x_f32 + i), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(wf + i + 8), _mm256_loadu_ps(x_f32 + i + 8), acc1);
            }
            float tail = hsum256_ps(_mm256_add_ps(acc0, acc1));
            for (; i < k; ++i) tail += wf[i] * x_f32[i];
            y_out[r] = tail;
            continue;
        }

        if (w_type == GgmlType::F16) {
            const auto* wh = reinterpret_cast<const uint16_t*>(wr);
            __m256 acc = _mm256_setzero_ps();
            size_t i = 0;
            for (; i + 8 <= k; i += 8) {
                if ((i % 256 == 0) && (i / 256) < 64 && ((exact_zero_mask >> (i / 256)) & 1ULL)) {
                    i += 248;
                    continue;
                }
                __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wh + i));
                acc = _mm256_fmadd_ps(_mm256_cvtph_ps(h8), _mm256_loadu_ps(x_f32 + i), acc);
            }
            float sum = hsum256_ps(acc);
            for (; i < k; ++i) sum += fp16_to_fp32(wh[i]) * x_f32[i];
            y_out[r] = sum;
            continue;
        }

        if (w_type == GgmlType::Q8_0) {
            const auto* wb = reinterpret_cast<const block_q8_0*>(wr);
            const size_t nb = k / 32;
            __m256 accf = _mm256_setzero_ps();
            float sum_s = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * fp16_to_fp32(x_q80[b].d);
                const __m256i wv = load256_maybe_stream(wb[b].qs, is_cold_stream);
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                const __m256i p32 = avx2_dpbssd_s8(_mm256_setzero_si256(), wv, xv);
                accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d), accf);
            }
            sum_s += hsum256_ps(accf);
            y_out[r] = sum_s;
            continue;
        }

        if (w_type == GgmlType::Q4_0) {
            const size_t nb = k / 32;
            const __m256i ones8 = _mm256_set1_epi8(1);
            const __m128i lo_mask = _mm_set1_epi8(0x0F);
            size_t r = 0;
            for (; r + 4 <= n_rows; r += 4) {
                const auto* wb0 = reinterpret_cast<const block_q4_0*>(w_base + (r+0)*row_bytes);
                const auto* wb1 = reinterpret_cast<const block_q4_0*>(w_base + (r+1)*row_bytes);
                const auto* wb2 = reinterpret_cast<const block_q4_0*>(w_base + (r+2)*row_bytes);
                const auto* wb3 = reinterpret_cast<const block_q4_0*>(w_base + (r+3)*row_bytes);
                __m128 tot4 = _mm_setzero_ps();
                for (size_t b = 0; b < nb; ++b) {
                    if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                    const float dx = fp16_to_fp32(x_q80[b].d);
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                    const __m256i xs = avx2_dpbusd_u6_s8(_mm256_setzero_si256(), ones8, xv);
                    const int32_t x_sum = hsum256_epi32(xs);
                    const __m128i q0=_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb0[b].qs));
                    const __m128i q1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb1[b].qs));
                    const __m128i q2=_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb2[b].qs));
                    const __m128i q3=_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb3[b].qs));
                    const __m256i w0=_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q0,4),lo_mask),_mm_and_si128(q0,lo_mask));
                    const __m256i w1=_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q1,4),lo_mask),_mm_and_si128(q1,lo_mask));
                    const __m256i w2=_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q2,4),lo_mask),_mm_and_si128(q2,lo_mask));
                    const __m256i w3=_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q3,4),lo_mask),_mm_and_si128(q3,lo_mask));
                    const int32_t u0=hsum256_epi32(avx2_dpbusd_u6_s8(_mm256_setzero_si256(), w0, xv));
                    const int32_t u1=hsum256_epi32(avx2_dpbusd_u6_s8(_mm256_setzero_si256(), w1, xv));
                    const int32_t u2=hsum256_epi32(avx2_dpbusd_u6_s8(_mm256_setzero_si256(), w2, xv));
                    const int32_t u3=hsum256_epi32(avx2_dpbusd_u6_s8(_mm256_setzero_si256(), w3, xv));
                    const float dw0=fp16_to_fp32(wb0[b].d), dw1=fp16_to_fp32(wb1[b].d), dw2=fp16_to_fp32(wb2[b].d), dw3=fp16_to_fp32(wb3[b].d);
                    const __m128 v = _mm_setr_ps(dx*dw0*((float)u0-8.f*(float)x_sum), dx*dw1*((float)u1-8.f*(float)x_sum), dx*dw2*((float)u2-8.f*(float)x_sum), dx*dw3*((float)u3-8.f*(float)x_sum));
                    tot4 = _mm_add_ps(tot4, v);
                }
                _mm_storeu_ps(y_out + r, tot4);
            }
            for (; r < n_rows; ++r) {
                const auto* wb = reinterpret_cast<const block_q4_0*>(w_base + r * row_bytes);
                float sum_s = 0.0f;
                for (size_t b = 0; b < nb; ++b) {
                    if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                    const float d = fp16_to_fp32(wb[b].d) * fp16_to_fp32(x_q80[b].d);
                    const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
                    const __m256i w_u4 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q16, 4), lo_mask), _mm_and_si128(q16, lo_mask));
                    const __m256i xv   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                    const __m256i ud = avx2_dpbusd_u6_s8(_mm256_setzero_si256(), w_u4, xv);
                    const __m256i xs = avx2_dpbusd_u6_s8(_mm256_setzero_si256(), ones8, xv);
                    sum_s += d * (float)hsum256_epi32(_mm256_sub_epi32(ud, _mm256_slli_epi32(xs, 3)));
                }
                y_out[r] = sum_s;
            }
            return;
        }

        if (w_type == GgmlType::Q4_K) {
            const auto* wb = reinterpret_cast<const block_q4_K*>(wr);
            const size_t nb = k / 256;
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                int32_t sum_sc = 0, sum_min = 0;
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc0, m0, sc1, m1;
                    unpack_k4_sc_min(2 * chunk + 0, wb[b].scales, &sc0, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb[b].scales, &sc1, &m1);
                    const __m256i qp = load256_maybe_stream(wb[b].qs + chunk * 32, is_cold_stream);
                    const __m256i w0 = _mm256_and_si256(qp, low_mask);
                    const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(qp, 4), low_mask);
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64 + 32));
                    const int32_t dot0 = hsum256_epi32(avx2_dpbusd_u6_s8(_mm256_setzero_si256(), w0, x0));
                    const int32_t dot1 = hsum256_epi32(avx2_dpbusd_u6_s8(_mm256_setzero_si256(), w1, x1));
                    sum_sc  += sc0 * dot0 + sc1 * dot1;
                    sum_min += m0 * (x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1]) +
                               m1 * (x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3]);
                }
                total += d * static_cast<float>(sum_sc) - dmin * static_cast<float>(sum_min);
            }
            y_out[r] = total;
            continue;
        }

        if (w_type == GgmlType::Q5_K) {
            const auto* wb = reinterpret_cast<const block_q5_K*>(wr);
            const size_t nb = k / 256;
            static constexpr uint32_t kmask1 = 0x3f3f3f3f;
            static constexpr uint32_t kmask2 = 0x0f0f0f0f;
            static constexpr uint32_t kmask3 = 0x03030303;
            const __m256i m4   = _mm256_set1_epi8(0xF);
            const __m128i mzero = _mm_setzero_si128();
            const __m256i mone = _mm256_set1_epi8(1);
            __m256 acc = _mm256_setzero_ps();
            float summs = 0.0f;
            uint32_t utmp[4];
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d    = x_q8k[b].d * fp16_to_fp32(wb[b].d);
                const float dmin = -x_q8k[b].d * fp16_to_fp32(wb[b].dmin);

                // 12 scale bytes -> 8 scales (low 128 of mins_and_scales) +
                // 8 mins (high 128), one vector decode as in GGML x86 quants.c.
                std::memcpy(utmp, wb[b].scales, 12);
                utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
                const uint32_t uaux = utmp[1] & kmask1;
                utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
                utmp[2] = uaux;
                utmp[0] &= kmask1;
                const __m256i mins_and_scales =
                    _mm256_cvtepu8_epi16(_mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]));

                // min correction: dmin * sum(min_j * sum16(x)_j) in one madd.
                const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].bsums));
                const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                                   _mm256_extracti128_si256(q8sums, 1));
                const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
                const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
                summs += dmin * (float)_mm_extract_epi32(hsum, 0);

                const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
                const __m256i scales = _mm256_set_m128i(sc128, sc128);

                const __m256i hbits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qh));
                __m256i hmask = mone;
                __m256i sumi = _mm256_setzero_si256();
                const uint8_t* q5 = wb[b].qs;
                const int8_t* q8 = x_q8k[b].qs;
                int bit = 0;
                for (int j = 0; j < 4; ++j) {
                    const __m256i scale_0 = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2*j+0));
                    const __m256i scale_1 = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2*j+1));
                    const __m256i q5bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q5)); q5 += 32;

                    const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
                    const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
                    const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
                    hmask = _mm256_slli_epi16(hmask, 1);

                    const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
                    const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
                    const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);
                    hmask = _mm256_slli_epi16(hmask, 1);

                    const __m256i q8_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8)); q8 += 32;
                    const __m256i q8_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8)); q8 += 32;

                    __m256i p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
                    __m256i p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);
                    p16_0 = _mm256_madd_epi16(scale_0, p16_0);
                    p16_1 = _mm256_madd_epi16(scale_1, p16_1);
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
                }
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
            }
            const __m128 lo = _mm256_castps256_ps128(acc);
            const __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            y_out[r] = _mm_cvtss_f32(s) + summs;
            continue;
        }

        if (w_type == GgmlType::Q6_K) {
            const auto* wb = reinterpret_cast<const block_q6_K*>(wr);
            const size_t nb = k / 256;
            const __m256i mask_hi2 = _mm256_set1_epi8(0x30);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                int32_t isum = 0;
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* ql = wb[b].ql + half * 64;
                    const uint8_t* qh = wb[b].qh + half * 32;
                    const int8_t*  sc = wb[b].scales + half * 8;
                    const int8_t*  xq = x_q8k[b].qs + half * 128;
                    const int16_t* bs = x_q8k[b].bsums + half * 8;

                    const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 0));
                    const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                    const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));

                    const __m256i w1 = _mm256_or_si256(_mm256_and_si256(ql0, low_mask),
                                                       _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask_hi2));
                    const __m256i w2 = _mm256_or_si256(_mm256_and_si256(ql1, low_mask),
                                                       _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask_hi2));
                    const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), low_mask),
                                                       _mm256_and_si256(qhv, mask_hi2));
                    const __m256i w4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), low_mask),
                                                       _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_hi2));

                    auto dot_16x2 = [&](__m256i wu6, const int8_t* xp, int s_lo, int s_hi, int b_lo, int b_hi) MOKSHA_TARGET_AVX2 -> int32_t {
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp));
                        const __m256i p32 = avx2_dpbusd_u6_s8(_mm256_setzero_si256(), wu6, xv);
                        const __m256i sv = _mm256_set_epi32(s_hi,s_hi,s_hi,s_hi, s_lo,s_lo,s_lo,s_lo);
                        return hsum256_epi32(_mm256_mullo_epi32(p32, sv)) - 32 * (s_lo * b_lo + s_hi * b_hi);
                    };

                    isum += dot_16x2(w1, xq + 0,  sc[0], sc[1], bs[0], bs[1]);
                    isum += dot_16x2(w2, xq + 32, sc[2], sc[3], bs[2], bs[3]);
                    isum += dot_16x2(w3, xq + 64, sc[4], sc[5], bs[4], bs[5]);
                    isum += dot_16x2(w4, xq + 96, sc[6], sc[7], bs[6], bs[7]);
                }
                total += d * static_cast<float>(isum);
            }
            y_out[r] = total;
            continue;
        }

        if (w_type == GgmlType::BF16) {
            const auto* wb = reinterpret_cast<const uint16_t*>(wr);
            __m256 acc0    = _mm256_setzero_ps();
            __m256 acc1    = _mm256_setzero_ps();
            size_t i = 0;
            for (; i + 16 <= k; i += 16) {
                if ((i >> 8) < 64 && ((exact_zero_mask >> (i >> 8)) & 1ULL)) {
                    i = ((i >> 8) + 1) * 256 - 16;
                    continue;
                }
                const __m256 w0 = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + i))), 16));
                const __m256 w1 = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + i + 8))), 16));
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_f32 + i), acc0);
                acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_f32 + i + 8), acc1);
            }
            const __m256 sum256 = _mm256_add_ps(acc0, acc1);
            const __m128 lo     = _mm256_castps256_ps128(sum256);
            const __m128 hi     = _mm256_extractf128_ps(sum256, 1);
            __m128 s            = _mm_add_ps(lo, hi);
            s                   = _mm_hadd_ps(s, s);
            s                   = _mm_hadd_ps(s, s);
            float total         = _mm_cvtss_f32(s);
            for (; i < k; ++i) {
                if ((i >> 8) < 64 && ((exact_zero_mask >> (i >> 8)) & 1ULL)) continue;
                total += bf16_to_fp32(wb[i]) * x_f32[i];
            }
            y_out[r] = total;
            continue;
        }

        get_scalar_kernels().gemv_rows(w_type, wr, x_f32, x_q8k, x_q80, &y_out[r], 1, k,
                                       exact_zero_mask, is_cold_stream);
    }
}

// ============================================================================
// Intel Core Ultra 5 135H / 235U Native 256-bit VEX AVX-VNNI GEMV
// Uses _mm256_dpbusd_avx_epi32 (32 INT8 MACs/cycle, strictly NO AVX-512!)
// ============================================================================
MOKSHA_TARGET_AVX_VNNI void avx_vnni_gemv_rows(GgmlType w_type, const void* MOKSHA_RESTRICT w_rows,
                                               const float* MOKSHA_RESTRICT x_f32,
                                               const block_q8_K* MOKSHA_RESTRICT x_q8k,
                                               const block_q8_0* MOKSHA_RESTRICT x_q80,
                                               float* MOKSHA_RESTRICT y_out,
                                               size_t n_rows, size_t k,
                                               uint64_t exact_zero_mask, bool is_cold_stream) noexcept {
    if (w_type != GgmlType::Q4_K && w_type != GgmlType::Q5_K && w_type != GgmlType::Q6_K &&
        w_type != GgmlType::Q4_0 && w_type != GgmlType::Q8_0) {
        avx2_gemv_rows(w_type, w_rows, x_f32, x_q8k, x_q80, y_out, n_rows, k, exact_zero_mask, is_cold_stream);
        return;
    }

    const size_t row_bytes = ggml_row_bytes(w_type, k);
    const auto* w_base     = static_cast<const uint8_t*>(w_rows);
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    if (w_type == GgmlType::Q4_K && n_rows >= 4) {
        const size_t nb = k / 256;
        size_t r = 0;
        for (; r + 4 <= n_rows; r += 4) {
            const auto* wb0 = reinterpret_cast<const block_q4_K*>(w_base + (r + 0) * row_bytes);
            const auto* wb1 = reinterpret_cast<const block_q4_K*>(w_base + (r + 1) * row_bytes);
            const auto* wb2 = reinterpret_cast<const block_q4_K*>(w_base + (r + 2) * row_bytes);
            const auto* wb3 = reinterpret_cast<const block_q4_K*>(w_base + (r + 3) * row_bytes);
            __m128 tot4 = _mm_setzero_ps();

            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                int32_t s_sc0 = 0, s_sc1 = 0, s_sc2 = 0, s_sc3 = 0;
                int32_t msum0 = 0, msum1 = 0, msum2 = 0, msum3 = 0;

                for (int chunk = 0; chunk < 4; ++chunk) {
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64 + 32));
                    const int32_t bs_lo = x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1];
                    const int32_t bs_hi = x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3];
                    const __m256i z = _mm256_setzero_si256();

                    uint8_t m0, m1;
                    uint8_t sc0_r0, sc1_r0, sc0_r1, sc1_r1, sc0_r2, sc1_r2, sc0_r3, sc1_r3;

                    unpack_k4_sc_min(2 * chunk + 0, wb0[b].scales, &sc0_r0, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb0[b].scales, &sc1_r0, &m1);
                    const __m256i qp0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb0[b].qs + chunk * 32));
                    const __m256i p0a = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(qp0, low_mask), x0);
                    const __m256i p0b = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(_mm256_srli_epi16(qp0, 4), low_mask), x1);
                    msum0 += m0 * bs_lo + m1 * bs_hi;

                    unpack_k4_sc_min(2 * chunk + 0, wb1[b].scales, &sc0_r1, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb1[b].scales, &sc1_r1, &m1);
                    const __m256i qp1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb1[b].qs + chunk * 32));
                    const __m256i p1a = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(qp1, low_mask), x0);
                    const __m256i p1b = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(_mm256_srli_epi16(qp1, 4), low_mask), x1);
                    msum1 += m0 * bs_lo + m1 * bs_hi;

                    unpack_k4_sc_min(2 * chunk + 0, wb2[b].scales, &sc0_r2, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb2[b].scales, &sc1_r2, &m1);
                    const __m256i qp2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb2[b].qs + chunk * 32));
                    const __m256i p2a = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(qp2, low_mask), x0);
                    const __m256i p2b = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(_mm256_srli_epi16(qp2, 4), low_mask), x1);
                    msum2 += m0 * bs_lo + m1 * bs_hi;

                    unpack_k4_sc_min(2 * chunk + 0, wb3[b].scales, &sc0_r3, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb3[b].scales, &sc1_r3, &m1);
                    const __m256i qp3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb3[b].qs + chunk * 32));
                    const __m256i p3a = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(qp3, low_mask), x0);
                    const __m256i p3b = _mm256_dpbusd_avx_epi32(z, _mm256_and_si256(_mm256_srli_epi16(qp3, 4), low_mask), x1);
                    msum3 += m0 * bs_lo + m1 * bs_hi;

                    __m128i da, db;
                    hsum4x256_epi32(p0a, p1a, p2a, p3a, &da);
                    hsum4x256_epi32(p0b, p1b, p2b, p3b, &db);
                    s_sc0 += sc0_r0 * _mm_cvtsi128_si32(da)    + sc1_r0 * _mm_cvtsi128_si32(db);
                    s_sc1 += sc0_r1 * _mm_extract_epi32(da, 1) + sc1_r1 * _mm_extract_epi32(db, 1);
                    s_sc2 += sc0_r2 * _mm_extract_epi32(da, 2) + sc1_r2 * _mm_extract_epi32(db, 2);
                    s_sc3 += sc0_r3 * _mm_extract_epi32(da, 3) + sc1_r3 * _mm_extract_epi32(db, 3);
                }

                const __m128i dm_h = _mm_setr_epi16(
                    wb0[b].d, wb1[b].d, wb2[b].d, wb3[b].d,
                    wb0[b].dmin, wb1[b].dmin, wb2[b].dmin, wb3[b].dmin);
                const __m256 dm_f = _mm256_mul_ps(_mm256_cvtph_ps(dm_h), _mm256_set1_ps(x_q8k[b].d));
                const __m128 d4   = _mm256_castps256_ps128(dm_f);
                const __m128 m4   = _mm256_extractf128_ps(dm_f, 1);
                const __m128 scv  = _mm_cvtepi32_ps(_mm_setr_epi32(s_sc0, s_sc1, s_sc2, s_sc3));
                const __m128 minv = _mm_cvtepi32_ps(_mm_setr_epi32(msum0, msum1, msum2, msum3));
                tot4              = _mm_add_ps(tot4, _mm_fmsub_ps(d4, scv, _mm_mul_ps(m4, minv)));
            }
            _mm_storeu_ps(y_out + r, tot4);
        }
        if (r == n_rows) return;
        w_base += r * row_bytes;
        y_out  += r;
        n_rows -= r;
    }

    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t* wr = w_base + r * row_bytes;

        if (w_type == GgmlType::Q4_K) {
            const auto* wb = reinterpret_cast<const block_q4_K*>(wr);
            const size_t nb = k / 256;
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                int32_t sum_sc = 0, sum_min = 0;
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc0, m0, sc1, m1;
                    unpack_k4_sc_min(2 * chunk + 0, wb[b].scales, &sc0, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb[b].scales, &sc1, &m1);
                    const __m256i qp = (is_cold_stream && ((reinterpret_cast<uintptr_t>(wb[b].qs + chunk * 32) & 31u) == 0))
                                           ? _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(wb[b].qs + chunk * 32))
                                           : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs + chunk * 32));
                    const __m256i w0 = _mm256_and_si256(qp, low_mask);
                    const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(qp, 4), low_mask);
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64 + 32));

                    const __m256i p0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, x0);
                    const __m256i p1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w1, x1);
                    sum_sc  += sc0 * hsum256_epi32(p0) + sc1 * hsum256_epi32(p1);
                    sum_min += m0 * (x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1]) +
                               m1 * (x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3]);
                }
                total += d * static_cast<float>(sum_sc) - dmin * static_cast<float>(sum_min);
            }
            y_out[r] = total;
            continue;
        }

        if (w_type == GgmlType::Q8_0) {
            const auto* wb = reinterpret_cast<const block_q8_0*>(wr);
            const size_t nb = k / 32;
            const __m256i bias128 = _mm256_set1_epi8(-128);
            const __m256i ones8   = _mm256_set1_epi8(1);
            float sum_s = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float d    = fp16_to_fp32(wb[b].d) * fp16_to_fp32(x_q80[b].d);
                const __m256i ws = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs));
                const __m256i wu = _mm256_xor_si256(ws, bias128); // s8 + 128 -> u8 [0..255]
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                const int32_t u_dot = hsum256_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wu, xv));
                const int32_t x_sum = hsum256_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones8, xv));
                sum_s += d * static_cast<float>(u_dot - 128 * x_sum);
            }
            y_out[r] = sum_s;
            continue;
        }

        if (w_type == GgmlType::Q4_0) {
            const auto* wb = reinterpret_cast<const block_q4_0*>(wr);
            const size_t nb = k / 32;
            const __m256i ones8 = _mm256_set1_epi8(1);
            float sum_s = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float d     = fp16_to_fp32(wb[b].d) * fp16_to_fp32(x_q80[b].d);
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
                const __m128i qlo = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
                const __m128i qhi = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
                const __m256i wu  = _mm256_set_m128i(qhi, qlo);
                const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                const int32_t u_dot = hsum256_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wu, xv));
                const int32_t x_sum = hsum256_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones8, xv));
                sum_s += d * static_cast<float>(u_dot - 8 * x_sum);
            }
            y_out[r] = sum_s;
            continue;
        }

        if (w_type == GgmlType::Q5_K) {
            const auto* wb = reinterpret_cast<const block_q5_K*>(wr);
            const size_t nb = k / 256;
            const __m256i bit16 = _mm256_set1_epi8(16);
            const __m256i zero8 = _mm256_setzero_si256();
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qh));
                int32_t sum_sc = 0, sum_min = 0;
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc0, m0, sc1, m1;
                    unpack_k4_sc_min(2 * chunk + 0, wb[b].scales, &sc0, &m0);
                    unpack_k4_sc_min(2 * chunk + 1, wb[b].scales, &sc1, &m1);
                    const __m256i qp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs + chunk * 32));
                    const __m256i mask0 = _mm256_set1_epi8(static_cast<char>(1u << (2 * chunk + 0)));
                    const __m256i mask1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * chunk + 1)));
                    const __m256i h0 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mask0), zero8), bit16);
                    const __m256i h1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mask1), zero8), bit16);
                    const __m256i w0 = _mm256_or_si256(_mm256_and_si256(qp, low_mask), h0);
                    const __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qp, 4), low_mask), h1);
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + chunk * 64 + 32));
                    const __m256i p0 = _mm256_dpbusd_avx_epi32(zero8, w0, x0);
                    const __m256i p1 = _mm256_dpbusd_avx_epi32(zero8, w1, x1);
                    sum_sc  += sc0 * hsum256_epi32(p0) + sc1 * hsum256_epi32(p1);
                    sum_min += m0 * (x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1]) +
                               m1 * (x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3]);
                }
                total += d * static_cast<float>(sum_sc) - dmin * static_cast<float>(sum_min);
            }
            y_out[r] = total;
            continue;
        }

        // Q6_K via VEX AVX-VNNI _mm256_dpbusd_avx_epi32 (unsigned 6-bit [0..63] - 32 * bsums!)
        {
            const auto* wb = reinterpret_cast<const block_q6_K*>(wr);
            const size_t nb = k / 256;
            const __m128i m0f = _mm_set1_epi8(0x0F);
            const __m128i m30 = _mm_set1_epi8(0x30);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                int32_t isum  = 0;
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* ql     = wb[b].ql + half * 64;
                    const uint8_t* qh     = wb[b].qh + half * 32;
                    const int8_t*  sc     = wb[b].scales + half * 8;
                    const int8_t*  xq     = x_q8k[b].qs + half * 128;
                    const int16_t* bsums  = x_q8k[b].bsums + half * 8;
                    for (int g = 0; g < 2; ++g) {
                        const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + g * 16));
                        const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 32 + g * 16));
                        const __m128i qhv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + g * 16));

                        const __m128i u0 = _mm_or_si128(_mm_and_si128(ql0, m0f), _mm_and_si128(_mm_slli_epi16(qhv, 4), m30));
                        const __m128i u1 = _mm_or_si128(_mm_and_si128(ql1, m0f), _mm_and_si128(_mm_slli_epi16(qhv, 2), m30));
                        const __m128i u2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m0f), _mm_and_si128(qhv, m30));
                        const __m128i u3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m0f), _mm_and_si128(_mm_srli_epi16(qhv, 2), m30));

                        const __m256i u01 = _mm256_set_m128i(u1, u0);
                        const __m256i u23 = _mm256_set_m128i(u3, u2);
                        const __m256i x01 = _mm256_set_m128i(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xq + 32 + g * 16)),
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xq + g * 16)));
                        const __m256i x23 = _mm256_set_m128i(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xq + 96 + g * 16)),
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xq + 64 + g * 16)));

                        const __m256i p01 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u01, x01);
                        const __m256i p23 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u23, x23);

                        alignas(32) int32_t v01[8], v23[8];
                        _mm256_store_si256(reinterpret_cast<__m256i*>(v01), p01);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(v23), p23);

                        const int32_t d0 = (v01[0] + v01[1] + v01[2] + v01[3]) - 32 * bsums[g];
                        const int32_t d1 = (v01[4] + v01[5] + v01[6] + v01[7]) - 32 * bsums[2 + g];
                        const int32_t d2 = (v23[0] + v23[1] + v23[2] + v23[3]) - 32 * bsums[4 + g];
                        const int32_t d3 = (v23[4] + v23[5] + v23[6] + v23[7]) - 32 * bsums[6 + g];

                        isum += sc[g] * d0 + sc[2 + g] * d1 + sc[4 + g] * d2 + sc[6 + g] * d3;
                    }
                }
                total += d * static_cast<float>(isum);
            }
            y_out[r] = total;
        }
    }
}

} // namespace

// ============================================================================
// Register-Blocked Multi-Token AVX2 + FMA3 + F16C Batched GEMM Microkernel
// Unpacks each quantized weight superblock ONCE into YMM registers and sweeps
// 4 tokens at a time from L1D-resident x_q8k_batch / x_q80_batch!
// ============================================================================
MOKSHA_TARGET_AVX2 void avx2_gemm_batch_rows(const KernelTable& kt, GgmlType w_type, const void* w_rows,
                                             const float* x_f32_batch, size_t x_f32_stride,
                                             const block_q8_K* x_q8k_batch, const block_q8_0* x_q80_batch,
                                             float* y_batch, size_t y_stride, size_t batch_m,
                                             size_t n_rows, size_t k, const uint64_t* zero_masks) noexcept {
    const size_t row_bytes  = ggml_row_bytes(w_type, k);
    const auto*  w_base     = static_cast<const uint8_t*>(w_rows);
    const size_t q8k_stride = (k % QK_K == 0) ? (k / QK_K) : 0;
    const size_t q80_stride = (k % QK8_0 == 0) ? (k / QK8_0) : 0;
    // Default ON: verified bit-identical (tests/test_pf_math.cpp FP64 oracle, 11
    // pf_matrix fixtures, real models s1-mini / Qwen3.5-9B / Ternary-Bonsai /
    // Tiny-Moe hash-identical). MOKSHA_PF_WIDE=0 or MOKSHA_NO_PF_WIDE=1 disables.
    static const bool wide=[] {
        const char* p=std::getenv("MOKSHA_PF_WIDE");
        if (p && *p=='0') return false;
        const char* n=std::getenv("MOKSHA_NO_PF_WIDE");
        if (n && *n!='0') return false;
        return true;
    }();

    // ------------------------------------------------------------------------
    // F32 batch GEMM (prefill path). Was a per-token GEMV fallthrough
    // (measured 101-174 GF vs ~560 llama CPU ref).
    // Bit-exactness contract vs the F32 GEMV (line ~935): the GEMV walks
    // 16-float steps with an even/odd pair of sub-accumulators (acc0/acc1)
    // per row and hsums acc0+acc1 at the end; the batch kernel keeps one
    // such pair per (row, token) and walks i in the identical order, so
    // every (row, token) fp32 add sequence equals a B=1 run.
    // Microkernel: 4 rows x 1 token x 2 sub-accumulators = 8 independent
    // FMA chains (Zen3 FMA latency 4-5 cycles needs >=10-12 for pure
    // throughput; 8 chains x the x0/x1 loads shared across 4 rows breaks
    // the 2-chain latency bound of the per-token GEMV without spilling -
    // a 4x2-token variant needs 16 accumulator regs + x regs and spills).
    // Rows are processed in 4-row groups with GROUP-LOCAL accumulator
    // pairs (the Q5_K/Q6_K batch lesson: accumulators must never span
    // groups - caught there by the B=8 batch-vs-gemv probe).
    // B=1 routes to kt.gemv_rows in gemm_batch_rows (ref_scalar.cpp), so
    // the B=1-vs-gemv probe stays meaningful.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::F32 && x_f32_batch != nullptr) {
        // Hot case: 2 rows x 4 tokens with NAMED accumulators (16 YMM) so the
        // compiler keeps every accumulator in a register - the array-indexed
        // variant measured 176 GF at B=32 because acc[rr][tt][..] with
        // runtime rr/tt spills to memory, and a 1r x 8t variant measured
        // 173 GF (8 x-loads per weight load starves the L1 ports).
        // Weight traffic = B/4 x W (per-token fallthrough: B x W = 101 GF).
        for (size_t r = 0; r + 2 <= n_rows; r += 2) {
            const float* wA = reinterpret_cast<const float*>(w_base + r * row_bytes);
            const float* wB = wA + row_bytes / sizeof(float);
            size_t t = 0;
            for (; t + 4 <= batch_m; t += 4) {
                const float* xa = x_f32_batch + (t + 0) * x_f32_stride;
                const float* xb = x_f32_batch + (t + 1) * x_f32_stride;
                const float* xc = x_f32_batch + (t + 2) * x_f32_stride;
                const float* xd = x_f32_batch + (t + 3) * x_f32_stride;
                __m256 aA0 = _mm256_setzero_ps(), aA1 = _mm256_setzero_ps();
                __m256 aB0 = _mm256_setzero_ps(), aB1 = _mm256_setzero_ps();
                __m256 aC0 = _mm256_setzero_ps(), aC1 = _mm256_setzero_ps();
                __m256 aD0 = _mm256_setzero_ps(), aD1 = _mm256_setzero_ps();
                __m256 bA0 = _mm256_setzero_ps(), bA1 = _mm256_setzero_ps();
                __m256 bB0 = _mm256_setzero_ps(), bB1 = _mm256_setzero_ps();
                __m256 bC0 = _mm256_setzero_ps(), bC1 = _mm256_setzero_ps();
                __m256 bD0 = _mm256_setzero_ps(), bD1 = _mm256_setzero_ps();
                size_t i = 0;
                for (; i + 16 <= k; i += 16) {
                    const __m256 wv0 = _mm256_loadu_ps(wA + i);
                    const __m256 wv1 = _mm256_loadu_ps(wA + i + 8);
                    const __m256 wu0 = _mm256_loadu_ps(wB + i);
                    const __m256 wu1 = _mm256_loadu_ps(wB + i + 8);
                    const __m256 xa0 = _mm256_loadu_ps(xa + i);
                    const __m256 xa1 = _mm256_loadu_ps(xa + i + 8);
                    aA0 = _mm256_fmadd_ps(wv0, xa0, aA0); aA1 = _mm256_fmadd_ps(wv1, xa1, aA1);
                    bA0 = _mm256_fmadd_ps(wu0, xa0, bA0); bA1 = _mm256_fmadd_ps(wu1, xa1, bA1);
                    const __m256 xb0 = _mm256_loadu_ps(xb + i);
                    const __m256 xb1 = _mm256_loadu_ps(xb + i + 8);
                    aB0 = _mm256_fmadd_ps(wv0, xb0, aB0); aB1 = _mm256_fmadd_ps(wv1, xb1, aB1);
                    bB0 = _mm256_fmadd_ps(wu0, xb0, bB0); bB1 = _mm256_fmadd_ps(wu1, xb1, bB1);
                    const __m256 xc0 = _mm256_loadu_ps(xc + i);
                    const __m256 xc1 = _mm256_loadu_ps(xc + i + 8);
                    aC0 = _mm256_fmadd_ps(wv0, xc0, aC0); aC1 = _mm256_fmadd_ps(wv1, xc1, aC1);
                    bC0 = _mm256_fmadd_ps(wu0, xc0, bC0); bC1 = _mm256_fmadd_ps(wu1, xc1, bC1);
                    const __m256 xd0 = _mm256_loadu_ps(xd + i);
                    const __m256 xd1 = _mm256_loadu_ps(xd + i + 8);
                    aD0 = _mm256_fmadd_ps(wv0, xd0, aD0); aD1 = _mm256_fmadd_ps(wv1, xd1, aD1);
                    bD0 = _mm256_fmadd_ps(wu0, xd0, bD0); bD1 = _mm256_fmadd_ps(wu1, xd1, bD1);
                }
                const float tails[2][4] = {
                    {hsum256_ps(_mm256_add_ps(aA0, aA1)), hsum256_ps(_mm256_add_ps(aB0, aB1)),
                     hsum256_ps(_mm256_add_ps(aC0, aC1)), hsum256_ps(_mm256_add_ps(aD0, aD1))},
                    {hsum256_ps(_mm256_add_ps(bA0, bA1)), hsum256_ps(_mm256_add_ps(bB0, bB1)),
                     hsum256_ps(_mm256_add_ps(bC0, bC1)), hsum256_ps(_mm256_add_ps(bD0, bD1))}};
                for (size_t tt = 0; tt < 4; ++tt) {
                    const float* xrow = x_f32_batch + (t + tt) * x_f32_stride;
                    // GEMV order: hsum(acc0+acc1) then scalar tail.
                    float ta = tails[0][tt];
                    float tb = tails[1][tt];
                    for (; i < k; ++i) {
                        ta += wA[i] * xrow[i];
                        tb += wB[i] * xrow[i];
                    }
                    y_batch[(t + tt) * y_stride + r + 0] = ta;
                    y_batch[(t + tt) * y_stride + r + 1] = tb;
                }
            }
            // Tail tokens: 1 row pair x 1 token, same accumulator pair layout
            // as the GEMV (bit-identical order).
            for (; t < batch_m; ++t) {
                const float* xrow = x_f32_batch + t * x_f32_stride;
                __m256 aA0 = _mm256_setzero_ps(), aA1 = _mm256_setzero_ps();
                __m256 bA0 = _mm256_setzero_ps(), bA1 = _mm256_setzero_ps();
                size_t i = 0;
                for (; i + 16 <= k; i += 16) {
                    const __m256 x0 = _mm256_loadu_ps(xrow + i);
                    const __m256 x1 = _mm256_loadu_ps(xrow + i + 8);
                    aA0 = _mm256_fmadd_ps(_mm256_loadu_ps(wA + i), x0, aA0);
                    aA1 = _mm256_fmadd_ps(_mm256_loadu_ps(wA + i + 8), x1, aA1);
                    bA0 = _mm256_fmadd_ps(_mm256_loadu_ps(wB + i), x0, bA0);
                    bA1 = _mm256_fmadd_ps(_mm256_loadu_ps(wB + i + 8), x1, bA1);
                }
                float ta = hsum256_ps(_mm256_add_ps(aA0, aA1));
                float tb = hsum256_ps(_mm256_add_ps(bA0, bA1));
                for (; i < k; ++i) {
                    ta += wA[i] * xrow[i];
                    tb += wB[i] * xrow[i];
                }
                y_batch[t * y_stride + r + 0] = ta;
                y_batch[t * y_stride + r + 1] = tb;
            }
        }
        // Odd trailing row: plain per-token GEMV-order dot (bit-identical).
        if (n_rows & 1) {
            const size_t r = n_rows - 1;
            const float* wr = reinterpret_cast<const float*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) {
                const float* xrow = x_f32_batch + t * x_f32_stride;
                __m256 aA0 = _mm256_setzero_ps(), aA1 = _mm256_setzero_ps();
                size_t i = 0;
                for (; i + 16 <= k; i += 16) {
                    aA0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + i),     _mm256_loadu_ps(xrow + i),     aA0);
                    aA1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + i + 8), _mm256_loadu_ps(xrow + i + 8), aA1);
                }
                float tail = hsum256_ps(_mm256_add_ps(aA0, aA1));
                for (; i < k; ++i) tail += wr[i] * xrow[i];
                y_batch[t * y_stride + r] = tail;
            }
        }
        return;
    }

    if (w_type == GgmlType::Q4_K && x_q8k_batch != nullptr) {
        const size_t nb        = k / 256;
        const __m256i low_mask = _mm256_set1_epi8(0x0F);

        // Two weight rows x four tokens per pass: every activation block
        // loaded for the token group is reused by both rows, halving x
        // traffic and keeping 8 independent integer accumulators live. Per
        // (row, token) integer sums and the per-superblock fp32 update order
        // are unchanged, so the result stays bit-exact vs the B=1 GEMV.
        size_t r = 0;
        for (; r + 2 <= n_rows; r += 2) {
            const auto* wbA = reinterpret_cast<const block_q4_K*>(w_base + (r + 0) * row_bytes);
            const auto* wbB = reinterpret_cast<const block_q4_K*>(w_base + (r + 1) * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) {
                y_batch[t * y_stride + r + 0] = 0.0f;
                y_batch[t * y_stride + r + 1] = 0.0f;
            }

            for (size_t sb = 0; sb < nb; ++sb) {
                const __m128 dfA = _mm256_castps256_ps128(
                    _mm256_cvtph_ps(_mm_setr_epi16(wbA[sb].d, wbA[sb].dmin, 0, 0, 0, 0, 0, 0)));
                const float dwA  = _mm_cvtss_f32(dfA);
                const float dmwA = _mm_cvtss_f32(_mm_shuffle_ps(dfA, dfA, 1));
                const __m128 dfB = _mm256_castps256_ps128(
                    _mm256_cvtph_ps(_mm_setr_epi16(wbB[sb].d, wbB[sb].dmin, 0, 0, 0, 0, 0, 0)));
                const float dwB  = _mm_cvtss_f32(dfB);
                const float dmwB = _mm_cvtss_f32(_mm_shuffle_ps(dfB, dfB, 1));
                if (dwA == 0.0f && dmwA == 0.0f && dwB == 0.0f && dmwB == 0.0f) continue;

                uint8_t scA[8], mnA[8], scB[8], mnB[8];
                __m256i wuA[8], sc_vA[8], wuB[8], sc_vB[8];
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const int i0 = 2 * chunk + 0;
                    const int i1 = 2 * chunk + 1;
                    unpack_k4_sc_min(i0, wbA[sb].scales, &scA[i0], &mnA[i0]);
                    unpack_k4_sc_min(i1, wbA[sb].scales, &scA[i1], &mnA[i1]);
                    unpack_k4_sc_min(i0, wbB[sb].scales, &scB[i0], &mnB[i0]);
                    unpack_k4_sc_min(i1, wbB[sb].scales, &scB[i1], &mnB[i1]);
                    const __m256i qpA = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wbA[sb].qs + chunk * 32));
                    const __m256i qpB = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wbB[sb].qs + chunk * 32));
                    wuA[i0] = _mm256_and_si256(qpA, low_mask);
                    wuA[i1] = _mm256_and_si256(_mm256_srli_epi16(qpA, 4), low_mask);
                    wuB[i0] = _mm256_and_si256(qpB, low_mask);
                    wuB[i1] = _mm256_and_si256(_mm256_srli_epi16(qpB, 4), low_mask);
                    sc_vA[i0] = _mm256_set1_epi16(scA[i0]);
                    sc_vA[i1] = _mm256_set1_epi16(scA[i1]);
                    sc_vB[i0] = _mm256_set1_epi16(scB[i0]);
                    sc_vB[i1] = _mm256_set1_epi16(scB[i1]);
                }

                const auto m8A = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)mnA));
                const auto mvA = _mm256_set_m128i(_mm_unpackhi_epi16(m8A, m8A), _mm_unpacklo_epi16(m8A, m8A));
                const auto m8B = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)mnB));
                const auto mvB = _mm256_set_m128i(_mm_unpackhi_epi16(m8B, m8B), _mm_unpacklo_epi16(m8B, m8B));

                size_t t = 0;
                for (; t + 4 <= batch_m; t += 4) {
                    if (sb < 64 && zero_masks) {
                        const uint64_t all_z = zero_masks[t + 0] & zero_masks[t + 1] &
                                               zero_masks[t + 2] & zero_masks[t + 3];
                        if ((all_z >> sb) & 1ULL) continue;
                    }
                    const block_q8_K& xb0 = x_q8k_batch[(t + 0) * q8k_stride + sb];
                    const block_q8_K& xb1 = x_q8k_batch[(t + 1) * q8k_stride + sb];
                    const block_q8_K& xb2 = x_q8k_batch[(t + 2) * q8k_stride + sb];
                    const block_q8_K& xb3 = x_q8k_batch[(t + 3) * q8k_stride + sb];

                    __m256i a0 = _mm256_setzero_si256();
                    __m256i a1 = _mm256_setzero_si256();
                    __m256i a2 = _mm256_setzero_si256();
                    __m256i a3 = _mm256_setzero_si256();
                    __m256i b0 = _mm256_setzero_si256();
                    __m256i b1 = _mm256_setzero_si256();
                    __m256i b2 = _mm256_setzero_si256();
                    __m256i b3 = _mm256_setzero_si256();

#define MOKSHA_Q4K_2R_SUB(SUB) do { \
                        const __m256i wA = wuA[SUB]; \
                        const __m256i sA = sc_vA[SUB]; \
                        const __m256i wB = wuB[SUB]; \
                        const __m256i sB = sc_vB[SUB]; \
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb0.qs + (SUB) * 32)); \
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb1.qs + (SUB) * 32)); \
                        const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb2.qs + (SUB) * 32)); \
                        const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb3.qs + (SUB) * 32)); \
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wA, x0), sA)); \
                        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(wA, x1), sA)); \
                        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(wA, x2), sA)); \
                        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(wA, x3), sA)); \
                        b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(_mm256_maddubs_epi16(wB, x0), sB)); \
                        b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(_mm256_maddubs_epi16(wB, x1), sB)); \
                        b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(_mm256_maddubs_epi16(wB, x2), sB)); \
                        b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(_mm256_maddubs_epi16(wB, x3), sB)); \
                    } while (0)
                    MOKSHA_Q4K_2R_SUB(0);
                    MOKSHA_Q4K_2R_SUB(1);
                    MOKSHA_Q4K_2R_SUB(2);
                    MOKSHA_Q4K_2R_SUB(3);
                    MOKSHA_Q4K_2R_SUB(4);
                    MOKSHA_Q4K_2R_SUB(5);
                    MOKSHA_Q4K_2R_SUB(6);
                    MOKSHA_Q4K_2R_SUB(7);
#undef MOKSHA_Q4K_2R_SUB

                    {
                        __m128i dot4;
                        hsum4x256_epi32(a0, a1, a2, a3, &dot4);
                        const __m128 xb_d4 = _mm_setr_ps(xb0.d, xb1.d, xb2.d, xb3.d);
                        const __m128 d4    = _mm_mul_ps(_mm_set1_ps(dwA), xb_d4);
                        const __m128 dmin4 = _mm_mul_ps(_mm_set1_ps(dmwA), xb_d4);
                        __m128i correction;
                        hsum4x256_epi32(_mm256_madd_epi16(mvA,_mm256_loadu_si256((const __m256i*)xb0.bsums)),
                                        _mm256_madd_epi16(mvA,_mm256_loadu_si256((const __m256i*)xb1.bsums)),
                                        _mm256_madd_epi16(mvA,_mm256_loadu_si256((const __m256i*)xb2.bsums)),
                                        _mm256_madd_epi16(mvA,_mm256_loadu_si256((const __m256i*)xb3.bsums)),&correction);
                        const __m128 ms4 = _mm_cvtepi32_ps(correction);
                        const __m128 cur4  = _mm_setr_ps(y_batch[(t + 0) * y_stride + r + 0],
                                                         y_batch[(t + 1) * y_stride + r + 0],
                                                         y_batch[(t + 2) * y_stride + r + 0],
                                                         y_batch[(t + 3) * y_stride + r + 0]);
                        const __m128 res4  = _mm_add_ps(cur4, _mm_fmsub_ps(d4, _mm_cvtepi32_ps(dot4), _mm_mul_ps(dmin4, ms4)));
                        alignas(16) float r_arr[4];
                        _mm_store_ps(r_arr, res4);
                        y_batch[(t + 0) * y_stride + r + 0] = r_arr[0];
                        y_batch[(t + 1) * y_stride + r + 0] = r_arr[1];
                        y_batch[(t + 2) * y_stride + r + 0] = r_arr[2];
                        y_batch[(t + 3) * y_stride + r + 0] = r_arr[3];
                    }
                    {
                        __m128i dot4;
                        hsum4x256_epi32(b0, b1, b2, b3, &dot4);
                        const __m128 xb_d4 = _mm_setr_ps(xb0.d, xb1.d, xb2.d, xb3.d);
                        const __m128 d4    = _mm_mul_ps(_mm_set1_ps(dwB), xb_d4);
                        const __m128 dmin4 = _mm_mul_ps(_mm_set1_ps(dmwB), xb_d4);
                        __m128i correction;
                        hsum4x256_epi32(_mm256_madd_epi16(mvB,_mm256_loadu_si256((const __m256i*)xb0.bsums)),
                                        _mm256_madd_epi16(mvB,_mm256_loadu_si256((const __m256i*)xb1.bsums)),
                                        _mm256_madd_epi16(mvB,_mm256_loadu_si256((const __m256i*)xb2.bsums)),
                                        _mm256_madd_epi16(mvB,_mm256_loadu_si256((const __m256i*)xb3.bsums)),&correction);
                        const __m128 ms4 = _mm_cvtepi32_ps(correction);
                        const __m128 cur4  = _mm_setr_ps(y_batch[(t + 0) * y_stride + r + 1],
                                                         y_batch[(t + 1) * y_stride + r + 1],
                                                         y_batch[(t + 2) * y_stride + r + 1],
                                                         y_batch[(t + 3) * y_stride + r + 1]);
                        const __m128 res4  = _mm_add_ps(cur4, _mm_fmsub_ps(d4, _mm_cvtepi32_ps(dot4), _mm_mul_ps(dmin4, ms4)));
                        alignas(16) float r_arr[4];
                        _mm_store_ps(r_arr, res4);
                        y_batch[(t + 0) * y_stride + r + 1] = r_arr[0];
                        y_batch[(t + 1) * y_stride + r + 1] = r_arr[1];
                        y_batch[(t + 2) * y_stride + r + 1] = r_arr[2];
                        y_batch[(t + 3) * y_stride + r + 1] = r_arr[3];
                    }
                }

                for (; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_K& xb = x_q8k_batch[t * q8k_stride + sb];
                    __m256i a0 = _mm256_setzero_si256();
                    __m256i b0 = _mm256_setzero_si256();
                    int32_t msA0 = 0, msB0 = 0;
                    for (int sub = 0; sub < 8; ++sub) {
                        const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub * 32));
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wuA[sub], qv), sc_vA[sub]));
                        b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(_mm256_maddubs_epi16(wuB[sub], qv), sc_vB[sub]));
                        msA0 += mnA[sub] * (xb.bsums[2 * sub + 0] + xb.bsums[2 * sub + 1]);
                        msB0 += mnB[sub] * (xb.bsums[2 * sub + 0] + xb.bsums[2 * sub + 1]);
                    }
                    {
                        const __m128 dv  = _mm_set_ss(dwA * xb.d);
                        const __m128 dmv = _mm_set_ss(dmwA * xb.d);
                        const __m128 cv  = _mm_set_ss(y_batch[t * y_stride + r + 0]);
                        y_batch[t * y_stride + r + 0] = _mm_cvtss_f32(
                            _mm_add_ss(cv, _mm_fmsub_ss(dv, _mm_set_ss(static_cast<float>(hsum256_epi32(a0))),
                                                        _mm_mul_ss(dmv, _mm_set_ss(static_cast<float>(msA0))))));
                    }
                    {
                        const __m128 dv  = _mm_set_ss(dwB * xb.d);
                        const __m128 dmv = _mm_set_ss(dmwB * xb.d);
                        const __m128 cv  = _mm_set_ss(y_batch[t * y_stride + r + 1]);
                        y_batch[t * y_stride + r + 1] = _mm_cvtss_f32(
                            _mm_add_ss(cv, _mm_fmsub_ss(dv, _mm_set_ss(static_cast<float>(hsum256_epi32(b0))),
                                                        _mm_mul_ss(dmv, _mm_set_ss(static_cast<float>(msB0))))));
                    }
                }
            }
        }

        // Odd trailing row.
        for (; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q4_K*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) {
                y_batch[t * y_stride + r] = 0.0f;
            }

            for (size_t sb = 0; sb < nb; ++sb) {
                if (sb + 2 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(wb[sb + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb[sb + 2].qs), _MM_HINT_T0);
                }
                const __m128 df_pair = _mm256_castps256_ps128(
                    _mm256_cvtph_ps(_mm_setr_epi16(wb[sb].d, wb[sb].dmin, 0, 0, 0, 0, 0, 0)));
                const float dw   = _mm_cvtss_f32(df_pair);
                const float dmw  = _mm_cvtss_f32(_mm_shuffle_ps(df_pair, df_pair, 1));
                if (dw == 0.0f && dmw == 0.0f) continue;

                uint8_t sc[8], mn[8];
                __m256i wu[8];
                __m256i sc_v[8];
                for (int chunk = 0; chunk < 4; ++chunk) {
                    unpack_k4_sc_min(2 * chunk + 0, wb[sb].scales, &sc[2 * chunk + 0], &mn[2 * chunk + 0]);
                    unpack_k4_sc_min(2 * chunk + 1, wb[sb].scales, &sc[2 * chunk + 1], &mn[2 * chunk + 1]);
                    const __m256i qp    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[sb].qs + chunk * 32));
                    wu[2 * chunk + 0]   = _mm256_and_si256(qp, low_mask);
                    wu[2 * chunk + 1]   = _mm256_and_si256(_mm256_srli_epi16(qp, 4), low_mask);
                    sc_v[2 * chunk + 0] = _mm256_set1_epi16(sc[2 * chunk + 0]);
                    sc_v[2 * chunk + 1] = _mm256_set1_epi16(sc[2 * chunk + 1]);
                }

                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_K& xb = x_q8k_batch[t * q8k_stride + sb];
                    __m256i a0 = _mm256_setzero_si256();
                    int32_t ms0 = 0;
                    for (int sub = 0; sub < 8; ++sub) {
                        a0   = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wu[sub], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub * 32))), sc_v[sub]));
                        ms0 += mn[sub] * (xb.bsums[2 * sub + 0] + xb.bsums[2 * sub + 1]);
                    }
                    const __m128 dv  = _mm_set_ss(dw * xb.d);
                    const __m128 dmv = _mm_set_ss(dmw * xb.d);
                    const __m128 cv  = _mm_set_ss(y_batch[t * y_stride + r]);
                    y_batch[t * y_stride + r] = _mm_cvtss_f32(
                        _mm_add_ss(cv, _mm_fmsub_ss(dv, _mm_set_ss(static_cast<float>(hsum256_epi32(a0))),
                                                    _mm_mul_ss(dmv, _mm_set_ss(static_cast<float>(ms0))))));
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Q3_K batch GEMM (prefill path). Was a per-token fallthrough to the
    // LUT GEMV (gemv_lut_pshufb.cpp Q3_K): each token re-decoded the
    // superblock's 8 three-bit weight planes (srl + and + cmpeq high-bit
    // fold) and the 16 6-bit scales. Same decode-once structure as the
    // Q4_K branch above: per (row, superblock) decode wu3[8] (2-bit plane
    // | 4*high-bit, i.e. the value-4 bias folded in) and the per-pair
    // scale broadcasts sv[8] ONCE, then per token only maddubs/madd/mullo.
    // Bit-exactness contract vs the GEMV: per token the fp32 chain is
    // total[t] += d * (float)(hsum(acc) - corr) per superblock, in the
    // same block order, with acc reset per superblock (group-local
    // accumulators - the Q5_K/Q6_K lesson) and the same idx order
    // (chunk*4+shift, sb0 = 2*idx). corr = 4*(sc0*bsums0 + sc1*bsums1)
    // exactly as the GEMV's isum_corr.
    // A/B gate: MOKSHA_NO_Q3K_BATCH=1 disables THIS branch - the call then
    // falls through to the per-token GEMV path (the "before").
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::Q3_K && x_q8k_batch != nullptr && !getenv("MOKSHA_NO_Q3K_BATCH")) {
        const size_t nb     = k / 256;
        const __m256i mask2 = _mm256_set1_epi8(0x03);
        const __m256i val4  = _mm256_set1_epi8(4);
        const __m256i ones16 = _mm256_set1_epi16(1);

        // Same 6-bit scale expansion as the GEMV's unpack_q3_sc.
        auto unpack_q3_sc_local = [](const uint8_t scales[12], int8_t out_sc[16]) noexcept {
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo0 = scales[j] & 0x0F;
                const uint8_t lo1 = scales[j] >> 4;
                const uint8_t hi0 = (scales[8 + (j % 4)] >> (2 * (j / 4))) & 3;
                const uint8_t hi1 = (scales[8 + (j % 4)] >> (2 * (j / 4 + 2))) & 3;
                out_sc[j]     = static_cast<int8_t>((lo0 | (hi0 << 4)) - 32);
                out_sc[j + 8] = static_cast<int8_t>((lo1 | (hi1 << 4)) - 32);
            }
        };

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q3_K*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) {
                y_batch[t * y_stride + r] = 0.0f;
            }

            for (size_t sb = 0; sb < nb; ++sb) {
                if (sb + 2 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(wb[sb + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb[sb + 2].qs), _MM_HINT_T0);
                }
                // Decode this superblock's weight planes + scales ONCE.
                const float d = fp16_to_fp32(wb[sb].d);
                int8_t sc[16];
                unpack_q3_sc_local(wb[sb].scales, sc);
                const __m256i hmv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[sb].hmask));
                __m256i wu3[8];
                __m256i sv[8];
                for (int idx = 0; idx < 8; ++idx) {
                    const int chunk = idx / 4;
                    const int shift = idx % 4;
                    const __m256i qp   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[sb].qs + chunk * 32));
                    const __m256i hbit = _mm256_set1_epi8(static_cast<char>(1u << (chunk * 4 + shift)));
                    const __m256i hi   = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hmv, hbit), hbit), val4);
                    wu3[idx] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qp, 2 * shift), mask2), hi);
                    const int sb0 = 2 * idx;
                    // set_epi32 puts the FIRST arg in the HIGHEST lane: lanes
                    // 0-3 = sc0 (first 16 weights), lanes 4-7 = sc1.
                    sv[idx] = _mm256_set_epi32(sc[sb0 + 1], sc[sb0 + 1], sc[sb0 + 1], sc[sb0 + 1],
                                               sc[sb0],     sc[sb0],     sc[sb0],     sc[sb0]);
                }

                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_K& xb = x_q8k_batch[t * q8k_stride + sb];
                    __m256i acc = _mm256_setzero_si256();
                    int32_t corr = 0;
                    for (int idx = 0; idx < 8; ++idx) {
                        const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + (2 * idx) * 16));
                        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu3[idx], xv), ones16);
                        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(p32, sv[idx]));
                        corr += 4 * (sc[2 * idx] * (int)xb.bsums[2 * idx] +
                                     sc[2 * idx + 1] * (int)xb.bsums[2 * idx + 1]);
                    }
                    // GEMV order: d_full = dw * xb.d FIRST (fp32), then
                    // total += d_full * (float)(hsum - corr), per block.
                    const float d_full = d * xb.d;
                    y_batch[t * y_stride + r] +=
                        d_full * static_cast<float>(hsum256_epi32(acc) - corr);
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Q2_K batch GEMM (prefill path). Was a per-token fallthrough to the LUT
    // GEMV (gemv_lut_pshufb.cpp Q2_K). Decode-once structure (Q3_K/Q4_K
    // pattern): per (row, superblock) decode the 8 two-bit weight planes and
    // the per-pair scale broadcasts ONCE, then per token only
    // maddubs/madd/mullo plus the scalar min-correction.
    // Bit-exactness contract vs the GEMV: per token per block,
    //   total += d*(float)hsum(acc_sc) - dmin*(float)sum_min
    // with d = fp16(w.d)*x.d and dmin = fp16(w.dmin)*x.d each formed as ONE
    // fp32 product first (association caught by the B=8 parity gate on
    // Q3_K - same rule here), acc reset per block (group-local), same
    // idx order (chunk*4+shift, sb0 = 2*idx), sc = scales[sb]&0xF,
    // mn = scales[sb]>>4.
    // A/B gate: MOKSHA_NO_Q2K_BATCH=1 disables THIS branch - the call then
    // falls through to the per-token GEMV path (the "before").
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::Q2_K && x_q8k_batch != nullptr && !getenv("MOKSHA_NO_Q2K_BATCH")) {
        const size_t nb      = k / 256;
        const __m256i mask2  = _mm256_set1_epi8(0x03);
        const __m256i ones16 = _mm256_set1_epi16(1);

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q2_K*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) {
                y_batch[t * y_stride + r] = 0.0f;
            }

            for (size_t sb = 0; sb < nb; ++sb) {
                if (sb + 2 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(wb[sb + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb[sb + 2].qs), _MM_HINT_T0);
                }
                // Decode this superblock's 2-bit planes + scale broadcasts ONCE.
                const float dw   = fp16_to_fp32(wb[sb].d);
                const float dmw  = fp16_to_fp32(wb[sb].dmin);
                __m256i w2p[8];
                __m256i sv[8];
                int     mn[16];
                for (int idx = 0; idx < 8; ++idx) {
                    const int chunk = idx / 4;
                    const int shift = idx % 4;
                    const __m256i qp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[sb].qs + chunk * 32));
                    w2p[idx] = _mm256_and_si256(_mm256_srli_epi16(qp, 2 * shift), mask2);
                    const int sb0 = 2 * idx;
                    const int sc0 = wb[sb].scales[sb0] & 0x0F;
                    const int sc1 = wb[sb].scales[sb0 + 1] & 0x0F;
                    // set_epi32 puts the FIRST arg in the HIGHEST lane: lanes
                    // 0-3 = sc0 (first 16 weights), lanes 4-7 = sc1.
                    sv[idx] = _mm256_set_epi32(sc1, sc1, sc1, sc1, sc0, sc0, sc0, sc0);
                    mn[2 * idx]     = wb[sb].scales[sb0] >> 4;
                    mn[2 * idx + 1] = wb[sb].scales[sb0 + 1] >> 4;
                }

                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_K& xb = x_q8k_batch[t * q8k_stride + sb];
                    __m256i acc = _mm256_setzero_si256();
                    int32_t sum_min = 0;
                    for (int idx = 0; idx < 8; ++idx) {
                        const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + (2 * idx) * 16));
                        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w2p[idx], xv), ones16);
                        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(p32, sv[idx]));
                        sum_min += mn[2 * idx] * xb.bsums[2 * idx] +
                                   mn[2 * idx + 1] * xb.bsums[2 * idx + 1];
                    }
                    // GEMV order: d and dmin formed as fp32 products FIRST.
                    const float d    = dw * xb.d;
                    const float dmin = dmw * xb.d;
                    y_batch[t * y_stride + r] +=
                        d * static_cast<float>(hsum256_epi32(acc)) - dmin * static_cast<float>(sum_min);
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // TQ2_0 batch GEMM (prefill path; BitNet b1.58 / TQ2_0 models). Was a
    // per-token fallthrough to the LUT GEMV (gemv_lut_pshufb.cpp TQ2_0).
    // Decode-once structure: per (row, superblock) extract the 8 two-bit
    // weight planes (chunk*4+shift) ONCE, then per token only maddubs/madd and
    // the bsum pair correction. Bit-exactness contract vs the GEMV:
    //   per token per superblock, isum = sum_{idx=0..7} (int_dot(wu[idx], x)
    //   - xb.bsums[2*idx] - xb.bsums[2*idx+1]); d = dw * xb.d formed first;
    //   total += d * (float)isum, accumulated over superblocks in order.
    // A/B gate: MOKSHA_NO_TQ2K_BATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::TQ2_0 && x_q8k_batch != nullptr &&
        !getenv("MOKSHA_NO_TQ2K_BATCH")) {
        const size_t nb      = k / 256;
        const __m256i mask2  = _mm256_set1_epi8(0x03);
        const __m256i ones16 = _mm256_set1_epi16(1);

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_tq2_0*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) {
                y_batch[t * y_stride + r] = 0.0f;
            }

            for (size_t sb = 0; sb < nb; ++sb) {
                const float dw = fp16_to_fp32(wb[sb].d);
                // Decode the 8 two-bit planes of this superblock once.
                __m256i wu[8];
                for (int chunk = 0; chunk < 2; ++chunk) {
                    const __m256i qp = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(wb[sb].qs + chunk * 32));
                    for (int shift = 0; shift < 4; ++shift) {
                        wu[chunk * 4 + shift] =
                            _mm256_and_si256(_mm256_srli_epi16(qp, 2 * shift), mask2);
                    }
                }

                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_K& xb = x_q8k_batch[t * q8k_stride + sb];
                    // Integer sums are exact, so accumulate all 8 planes in one
                    // vector and horizontal-sum ONCE (the GEMV sums each plane
                    // then adds - same integer value).
                    __m256i acc = _mm256_setzero_si256();
                    int32_t bsum = 0;
                    for (int idx = 0; idx < 8; ++idx) {
                        const int sb0 = 2 * idx;
                        const __m256i xv = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(xb.qs + sb0 * 16));
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(wu[idx], xv), ones16));
                        bsum += xb.bsums[sb0] + xb.bsums[sb0 + 1];
                    }
                    const int32_t isum = hsum256_epi32(acc) - bsum;
                    const float d = dw * xb.d;
                    y_batch[t * y_stride + r] += d * static_cast<float>(isum);
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // TQ1_0 batch GEMM (prefill path; BitNet b1.58 TQ1_0 models). Was a per-token
    // fallthrough to the LUT GEMV (gemv_lut_pshufb.cpp TQ1_0). Decode-once: per
    // (row, superblock) unpack the 256 base-3 trits ONCE into unsigned 0..2 bytes,
    // then per token only maddubs/madd and the sum(x) correction. Bit-exactness
    // contract vs the GEMV: isum = hsum(madd(maddubs(u, x), ones16)) - sum(x);
    // total += (dw * dx) * float(isum); total accumulated over superblocks in order.
    // A/B gate: MOKSHA_NO_TQ1K_BATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::TQ1_0 && x_q8k_batch != nullptr &&
        !getenv("MOKSHA_NO_TQ1K_BATCH")) {
        static constexpr uint16_t kPow3[5] = {1, 3, 9, 27, 81};
        static const uint8_t (*lut)[256] = []() -> const uint8_t (*)[256] {
            static uint8_t tbl[5][256];
            for (int n = 0; n < 5; ++n) {
                int p = 1;
                for (int j = 0; j < n; ++j) p *= 3;
                for (int v = 0; v < 256; ++v) {
                    const uint8_t q = static_cast<uint8_t>(v * p);
                    tbl[n][v] = static_cast<uint8_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                }
            }
            return tbl;
        }();
        const size_t nb      = k / 256;
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m128i m_byte = _mm_set1_epi16(0x00FF);
        const __m128i mul3   = _mm_set1_epi16(3);
        alignas(32) uint8_t u_trits[256];

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_tq1_0*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) {
                y_batch[t * y_stride + r] = 0.0f;
            }
            for (size_t sb = 0; sb < nb; ++sb) {
                const float dw = fp16_to_fp32(wb[sb].d);
                {
                    const __m128i q0 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[sb].qs + 0)));
                    const __m128i q1 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[sb].qs + 8)));
                    const __m128i q2 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[sb].qs + 16)));
                    const __m128i q3 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[sb].qs + 24)));
                    const __m128i q4 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[sb].qs + 32)));
                    const __m128i q5 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[sb].qs + 40)));
                    for (int n = 0; n < 5; ++n) {
                        const __m128i p = _mm_set1_epi16(static_cast<short>(kPow3[n]));
                        const auto mag = [&](const __m128i q) MOKSHA_TARGET_AVX2 {
                            return _mm_srli_epi16(
                                _mm_mullo_epi16(
                                    _mm_and_si128(_mm_mullo_epi16(q, p), m_byte), mul3), 8);
                        };
                        _mm_store_si128(reinterpret_cast<__m128i*>(u_trits + n * 32 + 0),
                                         _mm_packus_epi16(mag(q0), mag(q1)));
                        _mm_store_si128(reinterpret_cast<__m128i*>(u_trits + n * 32 + 16),
                                         _mm_packus_epi16(mag(q2), mag(q3)));
                        _mm_store_si128(reinterpret_cast<__m128i*>(u_trits + 160 + n * 16),
                                         _mm_packus_epi16(mag(q4), mag(q5)));
                    }
                    for (int n = 0; n < 4; ++n) {
                        u_trits[240 + n * 4 + 0] = lut[n][wb[sb].qh[0]];
                        u_trits[240 + n * 4 + 1] = lut[n][wb[sb].qh[1]];
                        u_trits[240 + n * 4 + 2] = lut[n][wb[sb].qh[2]];
                        u_trits[240 + n * 4 + 3] = lut[n][wb[sb].qh[3]];
                    }
                }

                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_K& xb = x_q8k_batch[t * q8k_stride + sb];
                    __m256i acc = _mm256_setzero_si256();
                    for (int c = 0; c < 8; ++c) {
                        const __m256i u = _mm256_load_si256(
                            reinterpret_cast<const __m256i*>(u_trits + c * 32));
                        const __m256i x = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(xb.qs + c * 32));
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(u, x), ones16));
                    }
                    // sum(x) over the 256 values == sum of the 16 int16 bsums.
                    int32_t xsum = 0;
                    for (int j = 0; j < 16; ++j) xsum += xb.bsums[j];
                    const int32_t isum = hsum256_epi32(acc) - xsum;
                    y_batch[t * y_stride + r] += (dw * xb.d) * static_cast<float>(isum);
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ3_S batch GEMM (prefill path). The GEMV IQ3_S kernel above spends
    // most of its work on ROW data: 9-bit grid-index assembly + 512-entry
    // iq3s_grid gather + sign expansion. In the batch path that work is
    // done ONCE per (row, superblock) and reused across all batch_m tokens'
    // q8_K activations, so the per-token cost drops to 2 loads + 2
    // maddubs + 2 madd per 32-lane pair. Accumulation contract matches the
    // GEMV kernel bit-for-bit: int32 lanes via maddubs->madd with the same
    // per-sub-block scale multiply, block results accumulated in double.
    // B=1 still routes to kt.gemv_rows (dispatch in gemm_batch_rows), so
    // the B=1-vs-gemv bit-exactness probe stays meaningful.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ3_S && x_q8k_batch != nullptr && (k % QK_K) == 0) {
        // One dispatch decision per row range, outside the superblock loop.
        // Default ON: FP64-oracle exact (pf_compare), bit-identical on all 11
        // pf_matrix fixtures and on real models; +6.5% s1-mini prefill.
        // MOKSHA_IQ3_X4=0 or MOKSHA_NO_IQ3_X4=1 disables.
        const char* flag = std::getenv("MOKSHA_IQ3_X4");
        const char* no_flag = std::getenv("MOKSHA_NO_IQ3_X4");
        const bool four = !(flag && *flag == '0') && !(no_flag && *no_flag != '0') && batch_m >= 4;
        if (four) {
            static const bool reported = [] {
                const char* trace=std::getenv("MOKSHA_TRACE");
                if (trace && *trace=='1') std::fprintf(stderr,"[SHERLOCK-PF] IQ3_S x4 active\n");
                return true;
            }();
            (void)reported;
        }
        static const uint8_t k_sign_sel[32] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
                                               2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
        static const uint8_t k_sign_bit[32] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
                                               1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
        const __m256i sign_sel = _mm256_loadu_si256((const __m256i*)k_sign_sel);
        const __m256i sign_bit = _mm256_loadu_si256((const __m256i*)k_sign_bit);
        const size_t nb = k / QK_K;
        // Tokens are processed in chunks of at most 64 so the per-row block
        // decode (the expensive grid gather) can live in a fixed stack
        // accumulator window while keeping the double-precision accumulation
        // the GEMV kernel uses (block sums accumulate in double, one final
        // cast to float). The engine's prefill chunk is 64.
        constexpr size_t kTokChunk = 64;

        // Decode one row's superblock into 8 grid vectors, 8 cmpeq sign masks
        // and 8 odd scales, exactly as the GEMV kernel builds them.
        auto decode_sb = [&](const block_iq3_s& blk, __m256i grid[8], __m256i sgn[8], short ls[8]) noexcept {
            const uint8_t* qs = blk.qs;
            const uint8_t* qh = blk.qh;
            const uint8_t* sp = blk.signs;
            for (int ib32 = 0; ib32 < (int)(QK_K/32); ib32 += 2) {
                alignas(32) uint32_t ix[16];
                for (int m = 0; m < 8; ++m) {
                    ix[m]   = (uint32_t)qs[m]   | (((uint32_t)qh[ib32+0] << (8 - m)) & 256u);
                    ix[8+m] = (uint32_t)qs[8+m] | (((uint32_t)qh[ib32+1] << (8 - m)) & 256u);
                }
                const int pair = ib32 / 2; // 0..3 indexes the 4 sub-block pairs
                grid[2*pair+0] = _mm256_set_epi32((int)iq3s_grid[ix[ 7]], (int)iq3s_grid[ix[ 6]],
                                                  (int)iq3s_grid[ix[ 5]], (int)iq3s_grid[ix[ 4]],
                                                  (int)iq3s_grid[ix[ 3]], (int)iq3s_grid[ix[ 2]],
                                                  (int)iq3s_grid[ix[ 1]], (int)iq3s_grid[ix[ 0]]);
                grid[2*pair+1] = _mm256_set_epi32((int)iq3s_grid[ix[15]], (int)iq3s_grid[ix[14]],
                                                  (int)iq3s_grid[ix[13]], (int)iq3s_grid[ix[12]],
                                                  (int)iq3s_grid[ix[11]], (int)iq3s_grid[ix[10]],
                                                  (int)iq3s_grid[ix[ 9]], (int)iq3s_grid[ix[ 8]]);
                __m256i aux = _mm256_set1_epi32((int)((uint32_t)sp[0] | ((uint32_t)sp[1] << 8) |
                                                      ((uint32_t)sp[2] << 16) | ((uint32_t)sp[3] << 24)));
                aux = _mm256_and_si256(_mm256_shuffle_epi8(aux, sign_sel), sign_bit);
                sgn[2*pair+0] = _mm256_cmpeq_epi8(aux, sign_bit);
                aux = _mm256_set1_epi32((int)((uint32_t)sp[4] | ((uint32_t)sp[5] << 8) |
                                              ((uint32_t)sp[6] << 16) | ((uint32_t)sp[7] << 24)));
                aux = _mm256_and_si256(_mm256_shuffle_epi8(aux, sign_sel), sign_bit);
                sgn[2*pair+1] = _mm256_cmpeq_epi8(aux, sign_bit);
                sp += 8;
                qs += 16;
            }
            for (int ib32 = 0; ib32 < (int)(QK_K/32); ib32 += 2) {
                ls[ib32+0] = (short)(2u * (uint32_t)(blk.scales[ib32/2] & 0xf) + 1u);
                ls[ib32+1] = (short)(2u * (uint32_t)(blk.scales[ib32/2] >> 4) + 1u);
            }
        };

        // Two weight rows x four activations per pass: the four activation
        // loads are shared by both rows. Per (row, token) integer sums and the
        // double-precision accumulation order (ascending superblock) are
        // unchanged, so every row stays bit-exact vs the B=1 GEMV.
        size_t r = 0;
        for (; r + 2 <= n_rows; r += 2) {
            const auto* bA = reinterpret_cast<const block_iq3_s*>(w_base + (r + 0) * row_bytes);
            const auto* bB = reinterpret_cast<const block_iq3_s*>(w_base + (r + 1) * row_bytes);
            for (size_t t0 = 0; t0 < batch_m; t0 += kTokChunk) {
                const size_t tc = (batch_m - t0 < kTokChunk) ? (batch_m - t0) : kTokChunk;
                double accA[kTokChunk];
                double accB[kTokChunk];
                for (size_t t = 0; t < tc; ++t) { accA[t] = 0.0; accB[t] = 0.0; }

                for (size_t i = 0; i < nb; ++i) {
                    __m256i gridA[8], sgnA[8], gridB[8], sgnB[8];
                    short lsA[8], lsB[8];
                    decode_sb(bA[i], gridA, sgnA, lsA);
                    decode_sb(bB[i], gridB, sgnB, lsB);

                    /** Process four activations per decoded weight block.
                     * psignb reproduces xor/sub, including wrapping -128.
                     * Only integer reduction is regrouped. Preserve FP32 scale
                     * rounding and FP64 accumulation in ascending block order.
                     */
                    size_t t = 0;
                    if (four) {
                        const float dwA = fp16_to_fp32(bA[i].d);
                        const float dwB = fp16_to_fp32(bB[i].d);
                        __m256i signA[8], signB[8];
                        for (unsigned j=0; j<8; ++j) {
                            signA[j]=_mm256_or_si256(sgnA[j],_mm256_set1_epi8(1));
                            signB[j]=_mm256_or_si256(sgnB[j],_mm256_set1_epi8(1));
                        }
                        for (; t+4<=tc; t+=4) {
                            const auto* x=x_q8k_batch+(t0+t)*q8k_stride+i;
                            __m256i sumA[4]{};
                            __m256i sumB[4]{};
                            for (unsigned j=0; j<8; ++j) {
                                const auto scaleA=_mm256_set1_epi16(lsA[j]);
                                const auto scaleB=_mm256_set1_epi16(lsB[j]);
                                for (unsigned u=0; u<4; ++u) {
                                    const auto q=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                                        x[u*q8k_stride].qs+j*32));
                                    sumA[u]=_mm256_add_epi32(sumA[u],
                                        _mm256_madd_epi16(_mm256_maddubs_epi16(gridA[j],
                                            _mm256_sign_epi8(q,signA[j])),scaleA));
                                    sumB[u]=_mm256_add_epi32(sumB[u],
                                        _mm256_madd_epi16(_mm256_maddubs_epi16(gridB[j],
                                            _mm256_sign_epi8(q,signB[j])),scaleB));
                                }
                            }
                            __m128i dotsA, dotsB;
                            hsum4x256_epi32(sumA[0],sumA[1],sumA[2],sumA[3],&dotsA);
                            hsum4x256_epi32(sumB[0],sumB[1],sumB[2],sumB[3],&dotsB);
                            const auto dx=_mm_set_ps(x[3*q8k_stride].d,x[2*q8k_stride].d,x[q8k_stride].d,x->d);
                            const auto dA=_mm256_cvtps_pd(_mm_mul_ps(_mm_set1_ps(dwA),dx));
                            const auto dB=_mm256_cvtps_pd(_mm_mul_ps(_mm_set1_ps(dwB),dx));
                            _mm256_storeu_pd(accA+t,_mm256_add_pd(_mm256_loadu_pd(accA+t),
                                _mm256_mul_pd(dA,_mm256_cvtepi32_pd(dotsA))));
                            _mm256_storeu_pd(accB+t,_mm256_add_pd(_mm256_loadu_pd(accB+t),
                                _mm256_mul_pd(dB,_mm256_cvtepi32_pd(dotsB))));
                        }
                    }
                    for (; t < tc; ++t) {
                        const block_q8_K& xb = x_q8k_batch[(t0 + t) * q8k_stride + i];
                        const int8_t* q8 = xb.qs;
                        __m256i sumA1 = _mm256_setzero_si256();
                        __m256i sumA2 = _mm256_setzero_si256();
                        __m256i sumB1 = _mm256_setzero_si256();
                        __m256i sumB2 = _mm256_setzero_si256();
                        for (int pair = 0; pair < 4; ++pair) {
                            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i qA1 = _mm256_sub_epi8(_mm256_xor_si256(sgnA[2*pair+0], q8_1), sgnA[2*pair+0]);
                            const __m256i qA2 = _mm256_sub_epi8(_mm256_xor_si256(sgnA[2*pair+1], q8_2), sgnA[2*pair+1]);
                            const __m256i qB1 = _mm256_sub_epi8(_mm256_xor_si256(sgnB[2*pair+0], q8_1), sgnB[2*pair+0]);
                            const __m256i qB2 = _mm256_sub_epi8(_mm256_xor_si256(sgnB[2*pair+1], q8_2), sgnB[2*pair+1]);
                            sumA1 = _mm256_add_epi32(sumA1, _mm256_madd_epi16(_mm256_maddubs_epi16(gridA[2*pair+0], qA1), _mm256_set1_epi16(lsA[2*pair+0])));
                            sumA2 = _mm256_add_epi32(sumA2, _mm256_madd_epi16(_mm256_maddubs_epi16(gridA[2*pair+1], qA2), _mm256_set1_epi16(lsA[2*pair+1])));
                            sumB1 = _mm256_add_epi32(sumB1, _mm256_madd_epi16(_mm256_maddubs_epi16(gridB[2*pair+0], qB1), _mm256_set1_epi16(lsB[2*pair+0])));
                            sumB2 = _mm256_add_epi32(sumB2, _mm256_madd_epi16(_mm256_maddubs_epi16(gridB[2*pair+1], qB2), _mm256_set1_epi16(lsB[2*pair+1])));
                        }
                        const float dblkA = fp16_to_fp32(bA[i].d) * xb.d; // float first, as the GEMV kernel's `d` (line ~178)
                        const float dblkB = fp16_to_fp32(bB[i].d) * xb.d;
                        accA[t] += (double)dblkA * (double)hsum256_epi32(_mm256_add_epi32(sumA1, sumA2));
                        accB[t] += (double)dblkB * (double)hsum256_epi32(_mm256_add_epi32(sumB1, sumB2));
                    }
                }
                for (size_t t = 0; t < tc; ++t) {
                    y_batch[(t0 + t) * y_stride + r + 0] = (float)accA[t];
                    y_batch[(t0 + t) * y_stride + r + 1] = (float)accB[t];
                }
            }
        }

        // Odd trailing row.
        for (; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq3_s*>(w_base + r * row_bytes);
            for (size_t t0 = 0; t0 < batch_m; t0 += kTokChunk) {
                const size_t tc = (batch_m - t0 < kTokChunk) ? (batch_m - t0) : kTokChunk;
                double acc[kTokChunk];
                for (size_t t = 0; t < tc; ++t) acc[t] = 0.0;

                for (size_t i = 0; i < nb; ++i) {
                    __m256i grid[8], sgn[8];
                    short ls[8];
                    decode_sb(b[i], grid, sgn, ls);

                    /** Process four activations per decoded weight block.
                     * psignb reproduces xor/sub, including wrapping -128.
                     * Only integer reduction is regrouped. Preserve FP32 scale
                     * rounding and FP64 accumulation in ascending block order.
                     */
                    size_t t = 0;
                    if (four) {
                        const float dw = fp16_to_fp32(b[i].d);
                        __m256i sign[8];
                        for (unsigned j=0; j<8; ++j)
                            sign[j]=_mm256_or_si256(sgn[j],_mm256_set1_epi8(1));
                        for (; t+4<=tc; t+=4) {
                            const auto* x=x_q8k_batch+(t0+t)*q8k_stride+i;
                            __m256i sum[4]{};
                            for (unsigned j=0; j<8; ++j) {
                                const auto scale=_mm256_set1_epi16(ls[j]);
                                for (unsigned u=0; u<4; ++u) {
                                    const auto q=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                                        x[u*q8k_stride].qs+j*32));
                                    const auto p=_mm256_maddubs_epi16(grid[j],_mm256_sign_epi8(q,sign[j]));
                                    sum[u]=_mm256_add_epi32(sum[u],_mm256_madd_epi16(p,scale));
                                }
                            }
                            __m128i dots;
                            hsum4x256_epi32(sum[0],sum[1],sum[2],sum[3],&dots);
                            const auto dx=_mm_set_ps(x[3*q8k_stride].d,x[2*q8k_stride].d,x[q8k_stride].d,x->d);
                            const auto d=_mm256_cvtps_pd(_mm_mul_ps(_mm_set1_ps(dw),dx));
                            const auto prod=_mm256_mul_pd(d,_mm256_cvtepi32_pd(dots));
                            _mm256_storeu_pd(acc+t,_mm256_add_pd(_mm256_loadu_pd(acc+t),prod));
                        }
                    }
                    for (; t < tc; ++t) {
                        const block_q8_K& xb = x_q8k_batch[(t0 + t) * q8k_stride + i];
                        const int8_t* q8 = xb.qs;
                        __m256i sumi1 = _mm256_setzero_si256();
                        __m256i sumi2 = _mm256_setzero_si256();
                        for (int pair = 0; pair < 4; ++pair) {
                            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(sgn[2*pair+0], q8_1), sgn[2*pair+0]);
                            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(sgn[2*pair+1], q8_2), sgn[2*pair+1]);
                            const __m256i dot1 = _mm256_maddubs_epi16(grid[2*pair+0], q8s_1);
                            const __m256i dot2 = _mm256_maddubs_epi16(grid[2*pair+1], q8s_2);
                            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, _mm256_set1_epi16(ls[2*pair+0])));
                            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, _mm256_set1_epi16(ls[2*pair+1])));
                        }
                        const float dblk = fp16_to_fp32(b[i].d) * xb.d; // float first, as the GEMV kernel's `d` (line ~178)
                        acc[t] += (double)dblk * (double)hsum256_epi32(_mm256_add_epi32(sumi1, sumi2));
                    }
                }
                for (size_t t = 0; t < tc; ++t) y_batch[(t0 + t) * y_stride + r] = (float)acc[t];
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ3_XXS batch GEMM (prefill path). Decode-once: per (row, superblock)
    // build the 8 grid vectors, 8 sign masks and 8 scales once; per token only
    // maddubs/madd and the double accumulation the GEMV uses.
    // Contract: per token, acc += (double)(fp16(w.d)*x.d) * (double)hsum(sum12)
    // over superblocks in order; y = (float)(0.25 * acc).
    // A/B gate: MOKSHA_NO_IQ3XXS_BATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ3_XXS && x_q8k_batch != nullptr && (k % QK_K) == 0 &&
        !getenv("MOKSHA_NO_IQ3XXS_BATCH")) {
        const size_t nb = k / QK_K;
        constexpr size_t kTokChunk = 64;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq3_xxs*>(w_base + r * row_bytes);
            for (size_t t0 = 0; t0 < batch_m; t0 += kTokChunk) {
                const size_t tc = (batch_m - t0 < kTokChunk) ? (batch_m - t0) : kTokChunk;
                double acc[kTokChunk];
                for (size_t t = 0; t < tc; ++t) acc[t] = 0.0;
                for (size_t i = 0; i < nb; ++i) {
                    const uint8_t* q3  = b[i].qs;
                    const uint8_t* gas = b[i].qs + QK_K/4;
                    __m256i grid[8];
                    __m256i sgn[8];
                    short   ls[8];
                    for (int p = 0; p < 4; ++p) {
                        grid[2*p+0] = _mm256_set_epi32((int)iq3xxs_grid[q3[7]], (int)iq3xxs_grid[q3[6]],
                                                       (int)iq3xxs_grid[q3[5]], (int)iq3xxs_grid[q3[4]],
                                                       (int)iq3xxs_grid[q3[3]], (int)iq3xxs_grid[q3[2]],
                                                       (int)iq3xxs_grid[q3[1]], (int)iq3xxs_grid[q3[0]]);
                        q3 += 8;
                        grid[2*p+1] = _mm256_set_epi32((int)iq3xxs_grid[q3[7]], (int)iq3xxs_grid[q3[6]],
                                                       (int)iq3xxs_grid[q3[5]], (int)iq3xxs_grid[q3[4]],
                                                       (int)iq3xxs_grid[q3[3]], (int)iq3xxs_grid[q3[2]],
                                                       (int)iq3xxs_grid[q3[1]], (int)iq3xxs_grid[q3[0]]);
                        q3 += 8;
                        uint32_t aux32[2];
                        std::memcpy(aux32, gas, 8); gas += 8;
                        sgn[2*p+0] = _mm256_set_epi64x((long long)ksigns64[(aux32[0] >> 21) & 127],
                                                       (long long)ksigns64[(aux32[0] >> 14) & 127],
                                                       (long long)ksigns64[(aux32[0] >>  7) & 127],
                                                       (long long)ksigns64[(aux32[0] >>  0) & 127]);
                        sgn[2*p+1] = _mm256_set_epi64x((long long)ksigns64[(aux32[1] >> 21) & 127],
                                                       (long long)ksigns64[(aux32[1] >> 14) & 127],
                                                       (long long)ksigns64[(aux32[1] >>  7) & 127],
                                                       (long long)ksigns64[(aux32[1] >>  0) & 127]);
                        ls[2*p+0] = (short)(2u * (aux32[0] >> 28) + 1u);
                        ls[2*p+1] = (short)(2u * (aux32[1] >> 28) + 1u);
                    }
                    const float dw = fp16_to_fp32(b[i].d);
                    for (size_t t = 0; t < tc; ++t) {
                        const block_q8_K& xb = x_q8k_batch[(t0 + t) * q8k_stride + i];
                        const int8_t* q8 = xb.qs;
                        __m256i sumi1 = _mm256_setzero_si256();
                        __m256i sumi2 = _mm256_setzero_si256();
                        for (int p = 0; p < 4; ++p) {
                            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(sgn[2*p+0], q8_1), sgn[2*p+0]);
                            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(sgn[2*p+1], q8_2), sgn[2*p+1]);
                            const __m256i dot1 = _mm256_maddubs_epi16(grid[2*p+0], q8s_1);
                            const __m256i dot2 = _mm256_maddubs_epi16(grid[2*p+1], q8s_2);
                            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, _mm256_set1_epi16(ls[2*p+0])));
                            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, _mm256_set1_epi16(ls[2*p+1])));
                        }
                        const __m256i sum12 = _mm256_add_epi32(sumi1, sumi2);
                        const float d = dw * xb.d;
                        acc[t] += (double)d * (double)hsum256_epi32(sum12);
                    }
                }
                for (size_t t = 0; t < tc; ++t) {
                    y_batch[(t0 + t) * y_stride + r] = (float)(0.25 * acc[t]);
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ2_XXS batch GEMM (prefill path). Decode-once grid/sign/scale per
    // (row, superblock).
    // Contract: acc += 0.125 * (double)(fp16(w.d)*x.d) * (double)hsum(sum12);
    // y = (float)acc.
    // A/B gate: MOKSHA_NO_IQ2XXS_BATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ2_XXS && x_q8k_batch != nullptr && (k % QK_K) == 0 &&
        !getenv("MOKSHA_NO_IQ2XXS_BATCH")) {
        const size_t nb = k / QK_K;
        constexpr size_t kTokChunk = 64;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq2_xxs*>(w_base + r * row_bytes);
            for (size_t t0 = 0; t0 < batch_m; t0 += kTokChunk) {
                const size_t tc = (batch_m - t0 < kTokChunk) ? (batch_m - t0) : kTokChunk;
                double acc[kTokChunk];
                for (size_t t = 0; t < tc; ++t) acc[t] = 0.0;
                for (size_t i = 0; i < nb; ++i) {
                    const uint16_t* q2 = b[i].qs;
                    __m256i grid[8];
                    __m256i sgn[8];
                    short   ls[8];
                    for (int p = 0; p < 4; ++p) {
                        uint32_t aux32[4];
                        std::memcpy(aux32, q2, 4 * sizeof(uint32_t)); q2 += 8;
                        const uint8_t* aux8 = (const uint8_t*)aux32;
                        grid[2*p+0] = _mm256_set_epi64x((long long)iq2xxs_grid[aux8[3]], (long long)iq2xxs_grid[aux8[2]],
                                                       (long long)iq2xxs_grid[aux8[1]], (long long)iq2xxs_grid[aux8[0]]);
                        grid[2*p+1] = _mm256_set_epi64x((long long)iq2xxs_grid[aux8[11]], (long long)iq2xxs_grid[aux8[10]],
                                                       (long long)iq2xxs_grid[aux8[9]], (long long)iq2xxs_grid[aux8[8]]);
                        sgn[2*p+0] = _mm256_set_epi64x((long long)ksigns64[(aux32[1] >> 21) & 127],
                                                       (long long)ksigns64[(aux32[1] >> 14) & 127],
                                                       (long long)ksigns64[(aux32[1] >>  7) & 127],
                                                       (long long)ksigns64[(aux32[1] >>  0) & 127]);
                        sgn[2*p+1] = _mm256_set_epi64x((long long)ksigns64[(aux32[3] >> 21) & 127],
                                                       (long long)ksigns64[(aux32[3] >> 14) & 127],
                                                       (long long)ksigns64[(aux32[3] >>  7) & 127],
                                                       (long long)ksigns64[(aux32[3] >>  0) & 127]);
                        ls[2*p+0] = (short)(2u * (aux32[1] >> 28) + 1u);
                        ls[2*p+1] = (short)(2u * (aux32[3] >> 28) + 1u);
                    }
                    const float dw = fp16_to_fp32(b[i].d);
                    for (size_t t = 0; t < tc; ++t) {
                        const block_q8_K& xb = x_q8k_batch[(t0 + t) * q8k_stride + i];
                        const int8_t* q8 = xb.qs;
                        __m256i sumi1 = _mm256_setzero_si256();
                        __m256i sumi2 = _mm256_setzero_si256();
                        for (int p = 0; p < 4; ++p) {
                            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(sgn[2*p+0], q8_1), sgn[2*p+0]);
                            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(sgn[2*p+1], q8_2), sgn[2*p+1]);
                            const __m256i dot1 = _mm256_maddubs_epi16(grid[2*p+0], q8s_1);
                            const __m256i dot2 = _mm256_maddubs_epi16(grid[2*p+1], q8s_2);
                            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, _mm256_set1_epi16(ls[2*p+0])));
                            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, _mm256_set1_epi16(ls[2*p+1])));
                        }
                        const __m256i sum12 = _mm256_add_epi32(sumi1, sumi2);
                        const float d = dw * xb.d;
                        acc[t] += 0.125 * (double)d * (double)hsum256_epi32(sum12);
                    }
                }
                for (size_t t = 0; t < tc; ++t) y_batch[(t0 + t) * y_stride + r] = (float)acc[t];
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ2_XS batch GEMM (prefill path). Decode-once grid/sign/scale per
    // (row, superblock).
    // Contract: acc += 0.125 * (double)(fp16(w.d)*x.d) * (double)hsum(sum12);
    // y = (float)acc.
    // A/B gate: MOKSHA_NO_IQ2XS_BATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ2_XS && x_q8k_batch != nullptr && (k % QK_K) == 0 &&
        !getenv("MOKSHA_NO_IQ2XS_BATCH")) {
        static const char k_bss1[32] = {
            0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00, 0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02,
            0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04, 0x06,0x06,0x06,0x06,0x06,0x06,0x06,0x06 };
        static const char k_bss2[32] = {
            0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08, 0x0a,0x0a,0x0a,0x0a,0x0a,0x0a,0x0a,0x0a,
            0x0c,0x0c,0x0c,0x0c,0x0c,0x0c,0x0c,0x0c, 0x0e,0x0e,0x0e,0x0e,0x0e,0x0e,0x0e,0x0e };
        static const uint8_t k_bsm[32] = {
            0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80, 0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,
            0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80, 0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80 };
        static const uint8_t k_kbh[32] = {
            0x00,0x80,0x80,0x00,0x80,0x00,0x00,0x80, 0x80,0x00,0x00,0x80,0x00,0x80,0x80,0x00,
            0x00,0x80,0x80,0x00,0x80,0x00,0x00,0x80, 0x80,0x00,0x00,0x80,0x00,0x80,0x80,0x00 };
        const __m256i bit_selector_mask    = _mm256_loadu_si256((const __m256i*)k_bsm);
        const __m256i block_sign_shuffle_1 = _mm256_loadu_si256((const __m256i*)k_bss1);
        const __m256i block_sign_shuffle_2 = _mm256_loadu_si256((const __m256i*)k_bss2);
        const __m256i bit_helper           = _mm256_loadu_si256((const __m256i*)k_kbh);
        const __m256i mone = _mm256_set1_epi8(1);
        const __m256i m511 = _mm256_set1_epi16(511);
        const __m128i m4 = _mm_set1_epi8(0xf);
        const __m128i m1 = _mm_set1_epi8(1);
        const size_t nb = k / QK_K;
        constexpr size_t kTokChunk = 64;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq2_xs*>(w_base + r * row_bytes);
            for (size_t t0 = 0; t0 < batch_m; t0 += kTokChunk) {
                const size_t tc = (batch_m - t0 < kTokChunk) ? (batch_m - t0) : kTokChunk;
                double acc[kTokChunk];
                for (size_t t = 0; t < tc; ++t) acc[t] = 0.0;
                for (size_t i = 0; i < nb; ++i) {
                    const uint16_t* q2 = b[i].qs;
                    uint64_t aux64;
                    std::memcpy(&aux64, b[i].scales, 8);
                    __m128i stmp = _mm_set1_epi64x((long long)aux64);
                    stmp = _mm_unpacklo_epi8(_mm_and_si128(stmp, m4), _mm_and_si128(_mm_srli_epi16(stmp, 4), m4));
                    const __m128i scales = _mm_add_epi8(_mm_slli_epi16(stmp, 1), m1);

                    __m256i grid[8];
                    __m256i signs_all[8];
                    __m256i sc_vec[8];
                    for (int p = 0; p < 2; ++p) {
                        const __m256i q2_data = _mm256_loadu_si256((const __m256i*)q2); q2 += 16;
                        const __m256i aux_gindex = _mm256_and_si256(q2_data, m511);
                        const uint16_t* gindex = (const uint16_t*)&aux_gindex;
                        const __m256i partial_sign_bits        = _mm256_srli_epi16(q2_data, 9);
                        const __m256i partial_sign_bits_upper  = _mm256_srli_epi16(q2_data, 13);
                        const __m256i partial_sign_bits_for_counting = _mm256_xor_si256(partial_sign_bits, partial_sign_bits_upper);
                        const __m256i odd_bits = _mm256_shuffle_epi8(bit_helper, partial_sign_bits_for_counting);
                        const __m256i full_sign_bits = _mm256_or_si256(partial_sign_bits, odd_bits);
                        grid[4*p+0] = _mm256_set_epi64x((long long)iq2xs_grid[gindex[3]], (long long)iq2xs_grid[gindex[2]], (long long)iq2xs_grid[gindex[1]], (long long)iq2xs_grid[gindex[0]]);
                        grid[4*p+1] = _mm256_set_epi64x((long long)iq2xs_grid[gindex[7]], (long long)iq2xs_grid[gindex[6]], (long long)iq2xs_grid[gindex[5]], (long long)iq2xs_grid[gindex[4]]);
                        grid[4*p+2] = _mm256_set_epi64x((long long)iq2xs_grid[gindex[11]], (long long)iq2xs_grid[gindex[10]], (long long)iq2xs_grid[gindex[9]], (long long)iq2xs_grid[gindex[8]]);
                        grid[4*p+3] = _mm256_set_epi64x((long long)iq2xs_grid[gindex[15]], (long long)iq2xs_grid[gindex[14]], (long long)iq2xs_grid[gindex[13]], (long long)iq2xs_grid[gindex[12]]);
                        const __m128i full_signs_l = _mm256_castsi256_si128(full_sign_bits);
                        const __m128i full_signs_h = _mm256_extractf128_si256(full_sign_bits, 1);
                        const __m256i full_signs_1 = _mm256_set_m128i(full_signs_l, full_signs_l);
                        const __m256i full_signs_2 = _mm256_set_m128i(full_signs_h, full_signs_h);
                        __m256i signs;
                        signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_1);
                        signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
                        signs_all[4*p+0] = _mm256_or_si256(signs, mone);
                        signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_2);
                        signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
                        signs_all[4*p+1] = _mm256_or_si256(signs, mone);
                        signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_1);
                        signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
                        signs_all[4*p+2] = _mm256_or_si256(signs, mone);
                        signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_2);
                        signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
                        signs_all[4*p+3] = _mm256_or_si256(signs, mone);
                        for (int j = 0; j < 4; ++j) {
                            sc_vec[4*p+j] = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_epi8(4*p+j)));
                        }
                    }
                    const float dw = fp16_to_fp32(b[i].d);
                    for (size_t t = 0; t < tc; ++t) {
                        const block_q8_K& xb = x_q8k_batch[(t0 + t) * q8k_stride + i];
                        const int8_t* q8 = xb.qs;
                        __m256i sumi1 = _mm256_setzero_si256();
                        __m256i sumi2 = _mm256_setzero_si256();
                        for (int j = 0; j < 8; ++j) {
                            const __m256i xv = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i q8s = _mm256_sign_epi8(xv, signs_all[j]);
                            const __m256i dot = _mm256_maddubs_epi16(grid[j], q8s);
                            if (j & 1) sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot, sc_vec[j]));
                            else        sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot, sc_vec[j]));
                        }
                        const __m256i sum12 = _mm256_add_epi32(sumi1, sumi2);
                        const float d = dw * xb.d;
                        acc[t] += 0.125 * (double)d * (double)hsum256_epi32(sum12);
                    }
                }
                for (size_t t = 0; t < tc; ++t) y_batch[(t0 + t) * y_stride + r] = (float)acc[t];
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ2_S batch GEMM (prefill path). Decode-once grid/sign/scale per
    // (row, superblock).
    // Contract: acc += 0.125 * (double)(fp16(w.d)*x.d) * (double)hsum(sum12);
    // y = (float)acc.
    // A/B gate: MOKSHA_NO_IQ2S_BATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ2_S && x_q8k_batch != nullptr && (k % QK_K) == 0 &&
        !getenv("MOKSHA_NO_IQ2S_BATCH")) {
        static const uint8_t k_mask1[32] = {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00, 0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
                                            0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02, 0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03};
        static const uint8_t k_mask2[32] = {0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80, 0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,
                                            0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80, 0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80};
        const __m128i m4 = _mm_set1_epi8(0xf);
        const __m128i m1 = _mm_set1_epi8(1);
        const __m256i mask1 = _mm256_loadu_si256((const __m256i*)k_mask1);
        const __m256i mask2 = _mm256_loadu_si256((const __m256i*)k_mask2);
        const size_t nb = k / QK_K;
        constexpr size_t kTokChunk = 64;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq2_s*>(w_base + r * row_bytes);
            for (size_t t0 = 0; t0 < batch_m; t0 += kTokChunk) {
                const size_t tc = (batch_m - t0 < kTokChunk) ? (batch_m - t0) : kTokChunk;
                double acc[kTokChunk];
                for (size_t t = 0; t < tc; ++t) acc[t] = 0.0;
                for (size_t i = 0; i < nb; ++i) {
                    const uint8_t* qs = b[i].qs;
                    const uint8_t* qh = b[i].qh;
                    const uint16_t* signs = (const uint16_t*)(b[i].qs + QK_K/8);
                    uint64_t aux64;
                    std::memcpy(&aux64, b[i].scales, 8);
                    const __m128i scales8 = _mm_add_epi8(_mm_slli_epi16(_mm_and_si128(_mm_set_epi64x((long long)(aux64 >> 4), (long long)aux64), m4), 1), m1);
                    const __m256i scales16 = _mm256_cvtepi8_epi16(scales8);

                    __m256i grid[8];
                    __m256i sgn[8];
                    __m256i sc_vec[8];
                    for (int pair = 0; pair < 4; ++pair) {
                        const int ib32 = 2 * pair;
                        const __m256i q2_1 = _mm256_set_epi64x((long long)iq2s_grid[qs[3] | ((qh[ib32+0] << 2) & 0x300)],
                                                               (long long)iq2s_grid[qs[2] | ((qh[ib32+0] << 4) & 0x300)],
                                                               (long long)iq2s_grid[qs[1] | ((qh[ib32+0] << 6) & 0x300)],
                                                               (long long)iq2s_grid[qs[0] | ((qh[ib32+0] << 8) & 0x300)]);
                        const __m256i q2_2 = _mm256_set_epi64x((long long)iq2s_grid[qs[7] | ((qh[ib32+1] << 2) & 0x300)],
                                                               (long long)iq2s_grid[qs[6] | ((qh[ib32+1] << 4) & 0x300)],
                                                               (long long)iq2s_grid[qs[5] | ((qh[ib32+1] << 6) & 0x300)],
                                                               (long long)iq2s_grid[qs[4] | ((qh[ib32+1] << 8) & 0x300)]);
                        qs += 8;
                        __m256i aux256 = _mm256_set1_epi32(signs[0] | ((uint32_t)signs[1] << 16));
                        aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
                        sgn[2*pair+0] = _mm256_cmpeq_epi8(aux256, mask2);
                        aux256 = _mm256_set1_epi32(signs[2] | ((uint32_t)signs[3] << 16));
                        aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
                        sgn[2*pair+1] = _mm256_cmpeq_epi8(aux256, mask2);
                        signs += 4;
                        grid[2*pair+0] = q2_1;
                        grid[2*pair+1] = q2_2;
                        sc_vec[2*pair+0] = _mm256_shuffle_epi8(scales16, scale_shuffle_k4(ib32+0));
                        sc_vec[2*pair+1] = _mm256_shuffle_epi8(scales16, scale_shuffle_k4(ib32+1));
                    }
                    const float dw = fp16_to_fp32(b[i].d);
                    for (size_t t = 0; t < tc; ++t) {
                        const block_q8_K& xb = x_q8k_batch[(t0 + t) * q8k_stride + i];
                        const int8_t* q8 = xb.qs;
                        __m256i sumi1 = _mm256_setzero_si256();
                        __m256i sumi2 = _mm256_setzero_si256();
                        for (int j = 0; j < 8; ++j) {
                            const __m256i xv = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i q8s = _mm256_sub_epi8(_mm256_xor_si256(sgn[j], xv), sgn[j]);
                            const __m256i dot = _mm256_maddubs_epi16(grid[j], q8s);
                            if (j & 1) sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot, sc_vec[j]));
                            else       sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot, sc_vec[j]));
                        }
                        const __m256i sum12 = _mm256_add_epi32(sumi1, sumi2);
                        const float d = dw * xb.d;
                        acc[t] += 0.125 * (double)d * (double)hsum256_epi32(sum12);
                    }
                }
                for (size_t t = 0; t < tc; ++t) y_batch[(t0 + t) * y_stride + r] = (float)acc[t];
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ1_S batch GEMM (prefill path). Decode-once grid/scale/sign per
    // (row, superblock).
    // Contract: per token and block,
    //   acc += (double)d * ((double)hsum(sumi) + (double)IQ1S_DELTA *
    //                         (double)sumi1)
    // with d = fp32(x.d * fp32(w.d)) and the bsum delta corrections in sumi1;
    // y = (float)acc.
    // A/B gate: MOKSHA_NO_IQ1S_BATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ1_S && x_q8k_batch != nullptr && (k % QK_K) == 0 &&
        !getenv("MOKSHA_NO_IQ1S_BATCH")) {
        const size_t nb = k / QK_K;
        constexpr size_t kTokChunk = 64;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq1_s*>(w_base + r * row_bytes);
            for (size_t t0 = 0; t0 < batch_m; t0 += kTokChunk) {
                const size_t tc = (batch_m - t0 < kTokChunk) ? (batch_m - t0) : kTokChunk;
                double acc[kTokChunk];
                for (size_t t = 0; t < tc; ++t) acc[t] = 0.0;
                for (size_t i = 0; i < nb; ++i) {
                    const uint8_t* qs = b[i].qs;
                    const uint16_t* qh = b[i].qh;
                    __m256i grid[8];
                    short   ls[8];
                    int     sgn1[8];
                    for (int p = 0; p < 4; ++p) {
                        const int ib = 2 * p;
                        const uint8_t* qsp = qs + 8 * p;
                        grid[2*p+0] = _mm256_set_epi64x((long long)iq1s_grid[qsp[3] | ((qh[ib+0] >> 1) & 0x700)], (long long)iq1s_grid[qsp[2] | ((qh[ib+0] << 2) & 0x700)],
                                                       (long long)iq1s_grid[qsp[1] | ((qh[ib+0] << 5) & 0x700)], (long long)iq1s_grid[qsp[0] | ((qh[ib+0] << 8) & 0x700)]);
                        grid[2*p+1] = _mm256_set_epi64x((long long)iq1s_grid[qsp[7] | ((qh[ib+1] >> 1) & 0x700)], (long long)iq1s_grid[qsp[6] | ((qh[ib+1] << 2) & 0x700)],
                                                       (long long)iq1s_grid[qsp[5] | ((qh[ib+1] << 5) & 0x700)], (long long)iq1s_grid[qsp[4] | ((qh[ib+1] << 8) & 0x700)]);
                        ls[2*p+0] = (short)(2 * ((qh[ib+0] >> 12) & 7) + 1);
                        ls[2*p+1] = (short)(2 * ((qh[ib+1] >> 12) & 7) + 1);
                        sgn1[2*p+0] = (qh[ib+0] & 0x8000) ? -1 : 1;
                        sgn1[2*p+1] = (qh[ib+1] & 0x8000) ? -1 : 1;
                    }
                    const float dw = fp16_to_fp32(b[i].d);
                    for (size_t t = 0; t < tc; ++t) {
                        const block_q8_K& xb = x_q8k_batch[(t0 + t) * q8k_stride + i];
                        const int8_t* q8 = xb.qs;
                        __m256i sumi = _mm256_setzero_si256();
                        int sumi1 = 0;
                        for (int p = 0; p < 4; ++p) {
                            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i dot1 = mul_add_epi8(grid[2*p+0], q8b_1);
                            const __m256i dot2 = mul_add_epi8(grid[2*p+1], q8b_2);
                            const __m256i pl1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(ls[2*p+0]));
                            const __m256i pl2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(ls[2*p+1]));
                            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl1, pl2));
                            sumi1 += (xb.bsums[2*(2*p)+0] + xb.bsums[2*(2*p)+1]) * sgn1[2*p+0] * ls[2*p+0]
                                   + (xb.bsums[2*(2*p)+2] + xb.bsums[2*(2*p)+3]) * sgn1[2*p+1] * ls[2*p+1];
                        }
                        const float d = xb.d * dw;
                        acc[t] += (double)d * ((double)hsum256_epi32(sumi) + (double)IQ1S_DELTA * (double)sumi1);
                    }
                }
                for (size_t t = 0; t < tc; ++t) y_batch[(t0 + t) * y_stride + r] = (float)acc[t];
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ1_M batch GEMM (prefill path). Decode-once grid/scale/delta per
    // (row, superblock).
    // Contract: acc += (double)d * ((double)hsum(sumi1) +
    //                                  (double)IQ1M_DELTA * (double)hsum(sumi2))
    // with d = fp32(x.d * fp32(scale.f16)); y = (float)acc.
    // A/B gate: MOKSHA_NO_IQ1M_BATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ1_M && x_q8k_batch != nullptr && (k % QK_K) == 0 &&
        !getenv("MOKSHA_NO_IQ1M_BATCH")) {
        const __m256i mask3 = _mm256_set1_epi16(0x7);
        const __m256i mone16 = _mm256_set1_epi16(1);
        const __m256i mone8 = _mm256_set1_epi8(1);
        const __m256i mtwo8 = _mm256_set1_epi8(2);
        const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
        const size_t nb = k / QK_K;
        constexpr size_t kTokChunk = 64;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* b = reinterpret_cast<const block_iq1_m*>(w_base + r * row_bytes);
            for (size_t t0 = 0; t0 < batch_m; t0 += kTokChunk) {
                const size_t tc = (batch_m - t0 < kTokChunk) ? (batch_m - t0) : kTokChunk;
                double acc[kTokChunk];
                for (size_t t = 0; t < tc; ++t) acc[t] = 0.0;
                for (size_t i = 0; i < nb; ++i) {
                    const uint8_t* qs = b[i].qs;
                    const uint8_t* qh = b[i].qh;
                    const uint16_t* sc = (const uint16_t*)b[i].scales;
                    iq1m_scale_t scale;
                    scale.u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
                    __m256i scales = _mm256_set1_epi64x(*(const uint64_t*)sc);
                    scales = _mm256_srlv_epi64(scales, scales_shift);
                    scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask3), 1), mone16);
                    __m256i scales_idx1 = _mm256_set1_epi16(0x0100);
                    __m256i scales_idx2 = _mm256_add_epi8(scales_idx1, _mm256_set1_epi8(8));

                    __m256i grid[8];
                    __m256i delta[8];
                    __m256i sc_vec[8];
                    for (int p = 0; p < 4; ++p) {
                        const uint8_t* qsp = qs + 8 * p;
                        const uint8_t* qhp = qh + 4 * p;
                        grid[2*p+0] = _mm256_set_epi64x((long long)iq1s_grid[qsp[3] | (((uint16_t)qhp[1] << 4) & 0x700)], (long long)iq1s_grid[qsp[2] | (((uint16_t)qhp[1] << 8) & 0x700)],
                                                       (long long)iq1s_grid[qsp[1] | (((uint16_t)qhp[0] << 4) & 0x700)], (long long)iq1s_grid[qsp[0] | (((uint16_t)qhp[0] << 8) & 0x700)]);
                        grid[2*p+1] = _mm256_set_epi64x((long long)iq1s_grid[qsp[7] | (((uint16_t)qhp[3] << 4) & 0x700)], (long long)iq1s_grid[qsp[6] | (((uint16_t)qhp[3] << 8) & 0x700)],
                                                       (long long)iq1s_grid[qsp[5] | (((uint16_t)qhp[2] << 4) & 0x700)], (long long)iq1s_grid[qsp[4] | (((uint16_t)qhp[2] << 8) & 0x700)]);
                        delta[2*p+0] = _mm256_set_epi64x(qhp[1] & 0x80 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101,
                                                       qhp[1] & 0x08 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101,
                                                       qhp[0] & 0x80 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101,
                                                       qhp[0] & 0x08 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101);
                        delta[2*p+1] = _mm256_set_epi64x(qhp[3] & 0x80 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101,
                                                       qhp[3] & 0x08 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101,
                                                       qhp[2] & 0x80 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101,
                                                       qhp[2] & 0x08 ? (long long)0xffffffffffffffff : (long long)0x0101010101010101);
                        sc_vec[2*p+0] = _mm256_shuffle_epi8(scales, scales_idx1);
                        sc_vec[2*p+1] = _mm256_shuffle_epi8(scales, scales_idx2);
                        scales_idx1 = _mm256_add_epi8(scales_idx1, mtwo8);
                        scales_idx2 = _mm256_add_epi8(scales_idx2, mtwo8);
                    }
                    const float dw = fp16_to_fp32(scale.f16);
                    for (size_t t = 0; t < tc; ++t) {
                        const block_q8_K& xb = x_q8k_batch[(t0 + t) * q8k_stride + i];
                        const int8_t* q8 = xb.qs;
                        __m256i sumi1 = _mm256_setzero_si256();
                        __m256i sumi2 = _mm256_setzero_si256();
                        for (int p = 0; p < 4; ++p) {
                            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                            const __m256i dot1 = mul_add_epi8(grid[2*p+0], q8b_1);
                            const __m256i dot2 = mul_add_epi8(grid[2*p+1], q8b_2);
                            const __m256i dot3 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_1, delta[2*p+0]));
                            const __m256i dot4 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_2, delta[2*p+1]));
                            const __m256i q1 = _mm256_madd_epi16(dot1, sc_vec[2*p+0]);
                            const __m256i q2 = _mm256_madd_epi16(dot2, sc_vec[2*p+1]);
                            const __m256i q3 = _mm256_madd_epi16(dot3, sc_vec[2*p+0]);
                            const __m256i q4 = _mm256_madd_epi16(dot4, sc_vec[2*p+1]);
                            sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(q1, q2));
                            sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(q3, q4));
                        }
                        const float d = xb.d * dw;
                        acc[t] += (double)d * ((double)hsum256_epi32(sumi1) + (double)IQ1M_DELTA * (double)hsum256_epi32(sumi2));
                    }
                }
                for (size_t t = 0; t < tc; ++t) y_batch[(t0 + t) * y_stride + r] = (float)acc[t];
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ4_NL batch GEMM (prefill path). Decode-once pshufb LUT per (row, block).
    // Contract: y += (fp16(w.d)*fp16(x.d)) * float(hsum(p32)) in ascending
    // block order, same as avx2_lut_gemv_rows IQ4_NL.
    // A/B gate: MOKSHA_NO_IQ4NL_BATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ4_NL && x_q80_batch != nullptr &&
        !getenv("MOKSHA_NO_IQ4NL_BATCH")) {
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIQ4NL));
        const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
        const size_t nb = k / 32;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_iq4_nl*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const float dw = fp16_to_fp32(wb[b].d);
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
                const __m128i qlo = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
                const __m128i qhi = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
                const __m256i idx = _mm256_set_m128i(qhi, qlo);
                const __m256i w_s8 = _mm256_shuffle_epi8(lut256, idx);
                const __m256i aw = _mm256_abs_epi8(w_s8);
                const size_t sb = b / 8;
                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_0& xb = x_q80_batch[t * q80_stride + b];
                    const float d = dw * fp16_to_fp32(xb.d);
                    const __m256i x_s8 = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(xb.qs));
                    const __m256i sx = _mm256_sign_epi8(x_s8, w_s8);
                    const __m256i p32 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(aw, sx), ones16);
                    y_batch[t * y_stride + r] += d * static_cast<float>(hsum256_epi32(p32));
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // IQ4_XS batch GEMM (prefill path; 256-value superblocks, q8_K).
    // Decode-once the 8 32-value LUT blocks and their signed scales per
    // (row, superblock).
    // Contract: isum = sum_ib (ls-32) * int_dot(ib); y += (fp16(w.d)*x.d) *
    // float(isum) in ascending superblock order, same as avx2_lut_gemv_rows.
    // A/B gate: MOKSHA_NO_IQ4XS_BATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::IQ4_XS && x_q8k_batch != nullptr && (k % QK_K) == 0 &&
        !getenv("MOKSHA_NO_IQ4XS_BATCH")) {
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIQ4NL));
        const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
        const size_t nb = k / QK_K;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_iq4_xs*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const float dw = fp16_to_fp32(wb[b].d);
                __m256i aw[8];
                __m256i ws[8];
                int sc[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((wb[b].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                                   (((wb[b].scales_h >> (2 * ib)) & 3) << 4);
                    sc[ib] = ls - 32;
                    const __m128i q16 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(wb[b].qs + ib * 16));
                    const __m128i qlo = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
                    const __m128i qhi = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
                    const __m256i idx = _mm256_set_m128i(qhi, qlo);
                    ws[ib] = _mm256_shuffle_epi8(lut256, idx);
                    aw[ib] = _mm256_abs_epi8(ws[ib]);
                }
                for (size_t t = 0; t < batch_m; ++t) {
                    const block_q8_K& xb = x_q8k_batch[t * q8k_stride + b];
                    const float d = dw * xb.d;
                    int32_t isum = 0;
                    for (int ib = 0; ib < 8; ++ib) {
                        const __m256i x_s8 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(xb.qs + ib * 32));
                        const __m256i sx = _mm256_sign_epi8(x_s8, ws[ib]);
                        const __m256i p32 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(aw[ib], sx), ones16);
                        isum += sc[ib] * hsum256_epi32(p32);
                    }
                    y_batch[t * y_stride + r] += d * static_cast<float>(isum);
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Q4_1 batch GEMM (prefill path; q8_0 activations).
    // Contract: y += dx*(dw*(float)u + mw*(float)x_sum) per 32-block, ascending.
    // A/B gate: MOKSHA_NO_Q41_BATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::Q4_1 && x_q80_batch != nullptr &&
        !getenv("MOKSHA_NO_Q41_BATCH")) {
        const __m128i lo_mask = _mm_set1_epi8(0x0F);
        const __m256i ones8 = _mm256_set1_epi8(1);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const size_t nb = k / 32;
        // Row-invariant activation side: dx and sum(x) per (token, block).
        std::vector<float>   dxs(batch_m * nb);
        std::vector<int32_t> xsums(batch_m * nb);
        for (size_t t = 0; t < batch_m; ++t) {
            for (size_t b = 0; b < nb; ++b) {
                const block_q8_0& xb = x_q80_batch[t * q80_stride + b];
                dxs[t * nb + b] = fp16_to_fp32(xb.d);
                const __m256i xv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xb.qs));
                xsums[t * nb + b] = hsum256_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16));
            }
        }
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q4_1*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const size_t sb = b / 8;
                const float dw = fp16_to_fp32(wb[b].d);
                const float mw = fp16_to_fp32(wb[b].m);
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
                const __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q16, 4), lo_mask),
                                                     _mm_and_si128(q16, lo_mask));
                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_0& xb = x_q80_batch[t * q80_stride + b];
                    const float dx = dxs[t * nb + b];
                    const __m256i xv = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(xb.qs));
                    const int32_t u = hsum256_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(wu, xv), ones16));
                    y_batch[t * y_stride + r] += dx * (dw * static_cast<float>(u) +
                                                        mw * static_cast<float>(xsums[t * nb + b]));
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Q5_0 / Q5_1 batch GEMM (prefill path; q8_0 activations).
    // Decode-once the 5-bit weight vector (high bit from qh folded into the
    // low nibbles) per (row, block).
    // Contract: Q5_0 y += dx*dw*(float)hsum(ud - (xs<<4));
    //           Q5_1 y += dx*(dw*(float)hsum(ud) + mw*(float)hsum(xs)).
    // A/B gate: MOKSHA_NO_Q5XBATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if ((w_type == GgmlType::Q5_0 || w_type == GgmlType::Q5_1) &&
        x_q80_batch != nullptr && !getenv("MOKSHA_NO_Q5XBATCH")) {
        const __m256i shuf_qh = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
        const __m256i bit_sel = _mm256_setr_epi8(1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
        const __m256i bit16 = _mm256_set1_epi8(0x10);
        const __m128i lo4 = _mm_set1_epi8(0x0F);
        const __m256i ones8 = _mm256_set1_epi8(1);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const bool is_q51 = (w_type == GgmlType::Q5_1);
        const size_t nb = k / 32;
        // Row-invariant activation side: dx and sum(x) per (token, block).
        std::vector<float>   dxs(batch_m * nb);
        std::vector<int32_t> xsums(batch_m * nb);
        for (size_t t = 0; t < batch_m; ++t) {
            for (size_t b = 0; b < nb; ++b) {
                const block_q8_0& xb = x_q80_batch[t * q80_stride + b];
                dxs[t * nb + b] = fp16_to_fp32(xb.d);
                const __m256i xv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xb.qs));
                xsums[t * nb + b] = hsum256_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16));
            }
        }
        for (size_t r = 0; r < n_rows; ++r) {
            const uint8_t* wr = w_base + r * row_bytes;
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const size_t sb = b / 8;
                float dw = 0.0f, mw = 0.0f;
                uint32_t qh_u32 = 0;
                const uint8_t* qs_ptr = nullptr;
                if (!is_q51) {
                    const auto* wb = reinterpret_cast<const block_q5_0*>(wr) + b;
                    dw = fp16_to_fp32(wb->d);
                    std::memcpy(&qh_u32, wb->qh, sizeof(uint32_t));
                    qs_ptr = wb->qs;
                } else {
                    const auto* wb = reinterpret_cast<const block_q5_1*>(wr) + b;
                    dw = fp16_to_fp32(wb->d);
                    mw = fp16_to_fp32(wb->m);
                    std::memcpy(&qh_u32, wb->qh, sizeof(uint32_t));
                    qs_ptr = wb->qs;
                }
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_ptr));
                const __m256i wu4 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q16, 4), lo4),
                                                      _mm_and_si128(q16, lo4));
                const __m256i hi5 = _mm256_and_si256(_mm256_cmpeq_epi8(
                    _mm256_and_si256(
                        _mm256_shuffle_epi8(_mm256_set1_epi32((int32_t)qh_u32), shuf_qh),
                        bit_sel), bit_sel), bit16);
                const __m256i wu5 = _mm256_or_si256(wu4, hi5);
                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_0& xb = x_q80_batch[t * q80_stride + b];
                    const float dx = dxs[t * nb + b];
                    const __m256i xv = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(xb.qs));
                    const __m256i ud = _mm256_madd_epi16(_mm256_maddubs_epi16(wu5, xv), ones16);
                    if (!is_q51) {
                        const float contrib = dx * dw * static_cast<float>(
                            hsum256_epi32(ud) - (xsums[t * nb + b] << 4));
                        // Explicit add (no FMA contraction): the LUT GEMV accumulates
                        // with _mm_add_ps on tot4, so a contracted mul-add would differ
                        // in the last bit.
                        float* dst = &y_batch[t * y_stride + r];
                        _mm_store_ss(dst, _mm_add_ss(_mm_load_ss(dst), _mm_set_ss(contrib)));
                    } else {
                        const float contrib = dx * (dw * static_cast<float>(hsum256_epi32(ud)) +
                                                     mw * static_cast<float>(xsums[t * nb + b]));
                        float* dst = &y_batch[t * y_stride + r];
                        _mm_store_ss(dst, _mm_add_ss(_mm_load_ss(dst), _mm_set_ss(contrib)));
                    }
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Q1_0 / PQ1_0 batch GEMM (prefill path; q8_0 activations).
    // Decode-once the sign mask per (row, block, 32-sub-block); precompute the
    // activation dx/xsum per (token, sub-block).
    // Contract:
    //   total += (dw * dx) * float(xsum + 2*nd) in ascending block order, same
    //   as avx2_lut_gemv_rows Q1_0/PQ1_0.
    // A/B gate: MOKSHA_NO_Q1XBATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if ((w_type == GgmlType::Q1_0 || w_type == GgmlType::PQ1_0) &&
        x_q80_batch != nullptr && !getenv("MOKSHA_NO_Q1XBATCH")) {
        const __m256i shuf_b = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
        const __m256i bit_sel = _mm256_setr_epi8(
            1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
            1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
        const __m256i zero8 = _mm256_setzero_si256();
        const __m256i ones8 = _mm256_set1_epi8(1);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const bool   is_q1   = (w_type == GgmlType::Q1_0);
        const size_t blck    = is_q1 ? 128 : 64;
        const size_t n_sub   = blck / 32;
        const size_t nb      = k / blck;

        // Row-invariant activation side: dx and sum(x) per (token, 32-block).
        std::vector<float>   dxs(batch_m * nb * n_sub);
        std::vector<int32_t> xsums(batch_m * nb * n_sub);
        for (size_t t = 0; t < batch_m; ++t) {
            for (size_t idx = 0; idx < nb * n_sub; ++idx) {
                const block_q8_0& xb = x_q80_batch[t * q80_stride + idx];
                dxs[t * nb * n_sub + idx] = fp16_to_fp32(xb.d);
                const __m256i xv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xb.qs));
                xsums[t * nb * n_sub + idx] = hsum256_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16));
            }
        }

        for (size_t r = 0; r < n_rows; ++r) {
            const uint8_t* wr = w_base + r * row_bytes;
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const size_t sb256 = (b * blck) / 256;
                uint16_t d_bits = 0;
                const uint8_t* qs_base = nullptr;
                if (is_q1) {
                    const auto* wb = reinterpret_cast<const block_q1_0*>(wr) + b;
                    d_bits = wb->d; qs_base = wb->qs;
                } else {
                    const auto* wb = reinterpret_cast<const block_pq1_0*>(wr) + b;
                    d_bits = wb->d; qs_base = wb->qs;
                }
                const float dw = fp16_to_fp32(d_bits);
                for (size_t sub = 0; sub < n_sub; ++sub) {
                    uint32_t raw32;
                    std::memcpy(&raw32, qs_base + sub * 4, 4);
                    const __m256i rep = _mm256_shuffle_epi8(
                        _mm256_broadcastd_epi32(_mm_cvtsi32_si128((int)raw32)), shuf_b);
                    const __m256i mask = _mm256_cmpeq_epi8(
                        _mm256_and_si256(rep, bit_sel), zero8);
                    const size_t idx = b * n_sub + sub;
                    for (size_t t = 0; t < batch_m; ++t) {
                        if (sb256 < 64 && zero_masks && ((zero_masks[t] >> sb256) & 1ULL)) continue;
                        const block_q8_0& xb = x_q80_batch[t * q80_stride + idx];
                        const __m256i xv = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(xb.qs));
                        const __m256i neg = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(xv, mask)), ones16);
                        const float dx = dxs[t * nb * n_sub + idx];
                        const int32_t nd = hsum256_epi32(neg);
                        y_batch[t * y_stride + r] += (dw * dx) *
                            static_cast<float>(xsums[t * nb * n_sub + idx] + 2 * nd);
                    }
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Q2_0 / PQ2_0 batch GEMM (prefill path; q8_0 activations).
    // Decode-once the 2-bit weights per (row, block, 32-sub-block).
    // Contract: y += (dw * dx) * float(u_dot - x_sum), same as
    // avx2_lut_gemv_rows Q2_0/PQ2_0.
    // A/B gate: MOKSHA_NO_Q2X0BATCH=1 disables THIS branch.
    // ------------------------------------------------------------------------
    if ((w_type == GgmlType::Q2_0 || w_type == GgmlType::PQ2_0) &&
        x_q80_batch != nullptr && !getenv("MOKSHA_NO_Q2X0BATCH")) {
        const __m128i m03 = _mm_set1_epi8(0x03);
        const __m256i ones8 = _mm256_set1_epi8(1);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const bool   is_pq2  = (w_type == GgmlType::PQ2_0);
        const size_t blck    = is_pq2 ? 128 : 64;
        const size_t n_sub   = blck / 32;
        const size_t nb      = k / blck;

        // Row-invariant activation side: dx and sum(x) per (token, 32-block).
        std::vector<float>   dxs(batch_m * nb * n_sub);
        std::vector<int32_t> xsums(batch_m * nb * n_sub);
        for (size_t t = 0; t < batch_m; ++t) {
            for (size_t idx = 0; idx < nb * n_sub; ++idx) {
                const block_q8_0& xb = x_q80_batch[t * q80_stride + idx];
                dxs[t * nb * n_sub + idx] = fp16_to_fp32(xb.d);
                const __m256i xv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xb.qs));
                xsums[t * nb * n_sub + idx] = hsum256_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16));
            }
        }

        for (size_t r = 0; r < n_rows; ++r) {
            const uint8_t* wr = w_base + r * row_bytes;
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const size_t sb256 = (b * blck) / 256;
                uint16_t d_bits = 0;
                const uint8_t* qs_base = nullptr;
                if (is_pq2) {
                    const auto* wb = reinterpret_cast<const block_pq2_0*>(wr) + b;
                    d_bits = wb->d; qs_base = wb->qs;
                } else {
                    const auto* wb = reinterpret_cast<const block_q2_0*>(wr) + b;
                    d_bits = wb->d; qs_base = wb->qs;
                }
                const float dw = fp16_to_fp32(d_bits);
                for (size_t sub = 0; sub < n_sub; ++sub) {
                    const __m128i q8 = _mm_loadl_epi64(
                        reinterpret_cast<const __m128i*>(qs_base + sub * 8));
                    const __m128i s0 = _mm_and_si128(q8, m03);
                    const __m128i s1 = _mm_and_si128(_mm_srli_epi16(q8, 2), m03);
                    const __m128i s2 = _mm_and_si128(_mm_srli_epi16(q8, 4), m03);
                    const __m128i s3 = _mm_and_si128(_mm_srli_epi16(q8, 6), m03);
                    const __m128i p01 = _mm_unpacklo_epi8(s0, s1);
                    const __m128i p23 = _mm_unpacklo_epi8(s2, s3);
                    const __m256i wu2 = _mm256_set_m128i(_mm_unpackhi_epi16(p01, p23),
                                                          _mm_unpacklo_epi16(p01, p23));
                    const size_t idx = b * n_sub + sub;
                    for (size_t t = 0; t < batch_m; ++t) {
                        if (sb256 < 64 && zero_masks && ((zero_masks[t] >> sb256) & 1ULL)) continue;
                        const block_q8_0& xb = x_q80_batch[t * q80_stride + idx];
                        const __m256i xv = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(xb.qs));
                        const int32_t u_dot = hsum256_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(wu2, xv), ones16));
                        const float dx = dxs[t * nb * n_sub + idx];
                        y_batch[t * y_stride + r] += (dw * dx) * static_cast<float>(
                            u_dot - xsums[t * nb * n_sub + idx]);
                    }
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Q5_K batch GEMM (prefill path; attn_v/ffn_down in K-quant mixtures).
    // Structure (measured): SUPERBLOCK-OUTER / token-inner - the (row,
    // superblock) weight plane is decoded exactly once (high bits folded
    // into nibbles -> 8 unsigned 5-bit vectors + scales/mins) and reused
    // across ALL batch tokens; per-token fp32 accumulators (acc/summs
    // arrays) live across the superblock loop, so each token's fp32 add
    // sequence is block-ordered and bit-identical to the B=1 GEMV kernel.
    // A/B gate: MOKSHA_NO_Q5K_BATCH=1 disables THIS branch - the call then
    // falls through to the per-token GEMV-tile path (the "before").
    if (w_type == GgmlType::Q5_K && x_q8k_batch != nullptr && !getenv("MOKSHA_NO_Q5K_BATCH")) {
        const size_t nb       = k / 256;
        const __m256i low_mask = _mm256_set1_epi8(0x0F);
        const __m256i bit16   = _mm256_set1_epi8(16);
        const __m256i zero8   = _mm256_setzero_si256();
        constexpr size_t kTokChunk = 64;

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q5_K*>(w_base + r * row_bytes);
            for (size_t t0 = 0; t0 < batch_m; t0 += kTokChunk) {
                const size_t tc = (batch_m - t0 < kTokChunk) ? (batch_m - t0) : kTokChunk;
                alignas(32) __m256 acc[kTokChunk];
                float summs[kTokChunk];
                for (size_t t = 0; t < tc; ++t) {
                    acc[t]   = _mm256_setzero_ps();
                    summs[t] = 0.0f;
                }

                for (size_t sb = 0; sb < nb; ++sb) {
                    if (sb + 2 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(wb[sb + 1].qs), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(wb[sb + 2].qs), _MM_HINT_T0);
                    }
                    const float d    = fp16_to_fp32(wb[sb].d);
                    const float dmin = fp16_to_fp32(wb[sb].dmin);
                    if (d == 0.0f && dmin == 0.0f) continue;

                    // Decode the (row, superblock) weight plane ONCE for the
                    // whole token chunk: high bits folded into the nibbles
                    // -> 8 unsigned 5-bit [0..31] vectors.
                    const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[sb].qh));
                    __m256i wu[8];
                    for (int chunk = 0; chunk < 4; ++chunk) {
                        const __m256i qp    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[sb].qs + chunk * 32));
                        const __m256i mask0 = _mm256_set1_epi8(static_cast<char>(1u << (2 * chunk + 0)));
                        const __m256i mask1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * chunk + 1)));
                        const __m256i h0 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mask0), zero8), bit16);
                        const __m256i h1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mask1), zero8), bit16);
                        wu[2 * chunk + 0] = _mm256_or_si256(_mm256_and_si256(qp, low_mask), h0);
                        wu[2 * chunk + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qp, 4), low_mask), h1);
                    }

                    uint8_t sc[8], mn[8];
                    for (int chunk = 0; chunk < 4; ++chunk) {
                        unpack_k4_sc_min(2 * chunk + 0, wb[sb].scales, &sc[2 * chunk + 0], &mn[2 * chunk + 0]);
                        unpack_k4_sc_min(2 * chunk + 1, wb[sb].scales, &sc[2 * chunk + 1], &mn[2 * chunk + 1]);
                    }

                    for (size_t t = 0; t < tc; ++t) {
                        if (sb < 64 && zero_masks && ((zero_masks[t0 + t] >> sb) & 1ULL)) continue;
                        const block_q8_K& xb = x_q8k_batch[(t0 + t) * q8k_stride + sb];
                        __m256i sumi = _mm256_setzero_si256();
                        int32_t ms = 0;
                        for (int sub = 0; sub < 8; ++sub) {
                            const __m256i sv = _mm256_set1_epi16(sc[sub]);
                            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(wu[sub], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub * 32))), sv));
                            ms += (int32_t)mn[sub] * (xb.bsums[2 * sub + 0] + xb.bsums[2 * sub + 1]);
                        }
                        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * xb.d), _mm256_cvtepi32_ps(sumi), acc[t]);
                        summs[t] -= dmin * xb.d * (float)ms;
                    }
                }

                for (size_t t = 0; t < tc; ++t) {
                    const __m128 lo = _mm256_castps256_ps128(acc[t]);
                    const __m128 hi = _mm256_extractf128_ps(acc[t], 1);
                    __m128 s = _mm_add_ps(lo, hi);
                    s = _mm_hadd_ps(s, s);
                    s = _mm_hadd_ps(s, s);
                    y_batch[(t0 + t) * y_stride + r] = _mm_cvtss_f32(s) + summs[t];
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Q6_K batch GEMM (prefill path; ffn_down in Q4_K_M mixtures). A/B gate:
    // MOKSHA_NO_Q6K_BATCH=1 disables THIS branch - the pre-existing
    // per-superblock/unpack-per-token branch further below then serves the
    // call (that is the "before" of the A/B).
    // ------------------------------------------------------------------------
    // Q6_K batch GEMM (prefill path; ffn_down in Q4_K_M mixtures).
    //
    // Two weight rows x four tokens per pass. The 6-bit weights are decoded
    // once per (row, superblock) into 8 unsigned 32-byte vectors. Per token
    // and sub-block the dot is the same maddubs -> madd_epi16 chain Q4_K uses,
    // with a pre-built int16 scale vector [s_lo x8 | s_hi x8] instead of the
    // old per-token mullo_epi32 + set_epi32 construction. The -32*sum(x)
    // correction rides in one extra madd_epi16 against (-32 * scales) and the
    // token's bsums. Integer sums are exact; the per-superblock float update
    // `totals[t] += (dw * xb.d) * (float)isum` and its ascending-sb order are
    // unchanged, so every row stays bit-identical to the B=1 GEMV kernel.
    // A/B gate: MOKSHA_NO_Q6K_BATCH=1 disables THIS branch (the older
    // per-superblock branch below then serves the call).
    // ------------------------------------------------------------------------
    if (w_type == GgmlType::Q6_K && x_q8k_batch != nullptr && !getenv("MOKSHA_NO_Q6K_BATCH")) {
        const size_t nb = k / 256;
        const __m256i low_mask6 = _mm256_set1_epi8(0x0F);
        const __m256i mask_hi26 = _mm256_set1_epi8(0x30);
        constexpr size_t kTokChunk = 64;

        auto decode_q6_sb = [&](const block_q6_K& blk, __m256i wv[8], __m256i sv16[8],
                                  __m256i& neg32_scales) noexcept {
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = blk.ql + half * 64;
                const uint8_t* qh = blk.qh + half * 32;
                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 0));
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                wv[half * 4 + 0] = _mm256_or_si256(_mm256_and_si256(ql0, low_mask6),
                                                   _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask_hi26));
                wv[half * 4 + 1] = _mm256_or_si256(_mm256_and_si256(ql1, low_mask6),
                                                   _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask_hi26));
                wv[half * 4 + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), low_mask6),
                                                   _mm256_and_si256(qhv, mask_hi26));
                wv[half * 4 + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), low_mask6),
                                                   _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_hi26));
            }
            const int8_t* sc = blk.scales;
            alignas(32) int16_t ns[16];
            for (int j = 0; j < 8; ++j) {
                sv16[j] = _mm256_set_m128i(_mm_set1_epi16(sc[2 * j + 1]),
                                            _mm_set1_epi16(sc[2 * j + 0]));
            }
            for (int i = 0; i < 16; ++i) ns[i] = static_cast<int16_t>(-32 * static_cast<int>(sc[i]));
            neg32_scales = _mm256_load_si256(reinterpret_cast<const __m256i*>(ns));
        };

        size_t r = 0;
        for (; r + 2 <= n_rows; r += 2) {
            const auto* wbA = reinterpret_cast<const block_q6_K*>(w_base + (r + 0) * row_bytes);
            const auto* wbB = reinterpret_cast<const block_q6_K*>(w_base + (r + 1) * row_bytes);
            for (size_t t0 = 0; t0 < batch_m; t0 += kTokChunk) {
                const size_t tc = (batch_m - t0 < kTokChunk) ? (batch_m - t0) : kTokChunk;
                float totalsA[kTokChunk];
                float totalsB[kTokChunk];
                for (size_t t = 0; t < tc; ++t) { totalsA[t] = 0.0f; totalsB[t] = 0.0f; }

                for (size_t sb = 0; sb < nb; ++sb) {
                    if (sb + 2 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(wbA[sb + 1].ql), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(wbA[sb + 2].ql), _MM_HINT_T0);
                    }
                    const float dwA = fp16_to_fp32(wbA[sb].d);
                    const float dwB = fp16_to_fp32(wbB[sb].d);
                    if (dwA == 0.0f && dwB == 0.0f) continue;

                    __m256i wvA[8], svA[8], wvB[8], svB[8];
                    __m256i nsA, nsB;
                    decode_q6_sb(wbA[sb], wvA, svA, nsA);
                    decode_q6_sb(wbB[sb], wvB, svB, nsB);

                    size_t t = 0;
                    for (; t + 4 <= tc; t += 4) {
                        if (sb < 64 && zero_masks) {
                            const uint64_t all_z = zero_masks[t0 + t + 0] & zero_masks[t0 + t + 1] &
                                                   zero_masks[t0 + t + 2] & zero_masks[t0 + t + 3];
                            if ((all_z >> sb) & 1ULL) continue;
                        }
                        const block_q8_K& xb0 = x_q8k_batch[(t0 + t + 0) * q8k_stride + sb];
                        const block_q8_K& xb1 = x_q8k_batch[(t0 + t + 1) * q8k_stride + sb];
                        const block_q8_K& xb2 = x_q8k_batch[(t0 + t + 2) * q8k_stride + sb];
                        const block_q8_K& xb3 = x_q8k_batch[(t0 + t + 3) * q8k_stride + sb];

                        __m256i a0 = _mm256_setzero_si256();
                        __m256i a1 = _mm256_setzero_si256();
                        __m256i a2 = _mm256_setzero_si256();
                        __m256i a3 = _mm256_setzero_si256();
                        __m256i b0 = _mm256_setzero_si256();
                        __m256i b1 = _mm256_setzero_si256();
                        __m256i b2 = _mm256_setzero_si256();
                        __m256i b3 = _mm256_setzero_si256();

#define MOKSHA_Q6K_2R_SUB(J) do { \
                            const __m256i wA_ = wvA[J]; \
                            const __m256i sA_ = svA[J]; \
                            const __m256i wB_ = wvB[J]; \
                            const __m256i sB_ = svB[J]; \
                            const __m256i x0_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb0.qs + (J) * 32)); \
                            const __m256i x1_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb1.qs + (J) * 32)); \
                            const __m256i x2_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb2.qs + (J) * 32)); \
                            const __m256i x3_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb3.qs + (J) * 32)); \
                            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wA_, x0_), sA_)); \
                            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(wA_, x1_), sA_)); \
                            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(wA_, x2_), sA_)); \
                            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(wA_, x3_), sA_)); \
                            b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(_mm256_maddubs_epi16(wB_, x0_), sB_)); \
                            b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(_mm256_maddubs_epi16(wB_, x1_), sB_)); \
                            b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(_mm256_maddubs_epi16(wB_, x2_), sB_)); \
                            b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(_mm256_maddubs_epi16(wB_, x3_), sB_)); \
                        } while (0)
                        MOKSHA_Q6K_2R_SUB(0);
                        MOKSHA_Q6K_2R_SUB(1);
                        MOKSHA_Q6K_2R_SUB(2);
                        MOKSHA_Q6K_2R_SUB(3);
                        MOKSHA_Q6K_2R_SUB(4);
                        MOKSHA_Q6K_2R_SUB(5);
                        MOKSHA_Q6K_2R_SUB(6);
                        MOKSHA_Q6K_2R_SUB(7);
#undef MOKSHA_Q6K_2R_SUB

                        // -32 * sum(x) correction, one madd per token per row.
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(nsA, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb0.bsums))));
                        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(nsA, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb1.bsums))));
                        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(nsA, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb2.bsums))));
                        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(nsA, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb3.bsums))));
                        b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(nsB, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb0.bsums))));
                        b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(nsB, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb1.bsums))));
                        b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(nsB, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb2.bsums))));
                        b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(nsB, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb3.bsums))));

                        __m128i dotA, dotB;
                        hsum4x256_epi32(a0, a1, a2, a3, &dotA);
                        hsum4x256_epi32(b0, b1, b2, b3, &dotB);
                        const __m128 dx = _mm_setr_ps(xb0.d, xb1.d, xb2.d, xb3.d);
                        const __m128 fA = _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(dwA), dx), _mm_cvtepi32_ps(dotA));
                        const __m128 fB = _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(dwB), dx), _mm_cvtepi32_ps(dotB));
                        const __m128 curA = _mm_setr_ps(totalsA[t + 0], totalsA[t + 1], totalsA[t + 2], totalsA[t + 3]);
                        const __m128 curB = _mm_setr_ps(totalsB[t + 0], totalsB[t + 1], totalsB[t + 2], totalsB[t + 3]);
                        alignas(16) float oA[4], oB[4];
                        _mm_store_ps(oA, _mm_add_ps(curA, fA));
                        _mm_store_ps(oB, _mm_add_ps(curB, fB));
                        totalsA[t + 0] = oA[0]; totalsA[t + 1] = oA[1]; totalsA[t + 2] = oA[2]; totalsA[t + 3] = oA[3];
                        totalsB[t + 0] = oB[0]; totalsB[t + 1] = oB[1]; totalsB[t + 2] = oB[2]; totalsB[t + 3] = oB[3];
                    }

                    for (; t < tc; ++t) {
                        if (sb < 64 && zero_masks && ((zero_masks[t0 + t] >> sb) & 1ULL)) continue;
                        const block_q8_K& xb = x_q8k_batch[(t0 + t) * q8k_stride + sb];
                        __m256i a0 = _mm256_setzero_si256();
                        __m256i b0 = _mm256_setzero_si256();
                        for (int j = 0; j < 8; ++j) {
                            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + j * 32));
                            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wvA[j], xv), svA[j]));
                            b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(_mm256_maddubs_epi16(wvB[j], xv), svB[j]));
                        }
                        const __m256i bs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.bsums));
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(nsA, bs));
                        b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(nsB, bs));
                        totalsA[t] += (dwA * xb.d) * static_cast<float>(hsum256_epi32(a0));
                        totalsB[t] += (dwB * xb.d) * static_cast<float>(hsum256_epi32(b0));
                    }
                }

                for (size_t t = 0; t < tc; ++t) {
                    y_batch[(t0 + t) * y_stride + r + 0] = totalsA[t];
                    y_batch[(t0 + t) * y_stride + r + 1] = totalsB[t];
                }
            }
        }

        // Odd trailing row.
        for (; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q6_K*>(w_base + r * row_bytes);
            for (size_t t0 = 0; t0 < batch_m; t0 += kTokChunk) {
                const size_t tc = (batch_m - t0 < kTokChunk) ? (batch_m - t0) : kTokChunk;
                float totals[kTokChunk];
                for (size_t t = 0; t < tc; ++t) totals[t] = 0.0f;
                for (size_t sb = 0; sb < nb; ++sb) {
                    const float dw = fp16_to_fp32(wb[sb].d);
                    if (dw == 0.0f) continue;
                    __m256i wv[8], sv16[8];
                    __m256i ns;
                    decode_q6_sb(wb[sb], wv, sv16, ns);
                    for (size_t t = 0; t < tc; ++t) {
                        if (sb < 64 && zero_masks && ((zero_masks[t0 + t] >> sb) & 1ULL)) continue;
                        const block_q8_K& xb = x_q8k_batch[(t0 + t) * q8k_stride + sb];
                        __m256i a0 = _mm256_setzero_si256();
                        for (int j = 0; j < 8; ++j) {
                            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + j * 32));
                            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wv[j], xv), sv16[j]));
                        }
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(ns, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.bsums))));
                        totals[t] += (dw * xb.d) * static_cast<float>(hsum256_epi32(a0));
                    }
                }
                for (size_t t = 0; t < tc; ++t) {
                    y_batch[(t0 + t) * y_stride + r] = totals[t];
                }
            }
        }
        return;
    }

    if (w_type == GgmlType::Q8_0 && x_q80_batch != nullptr) {
        // B-blocking (MEASURED, kernel probe 8192x2048 12T): the 4x4
        // microkernel peaks at B=8 (356 GFLOP/s) and regresses ~20% at
        // B>=16 (281/284). Blocking the batch into 8-token sub-batches
        // keeps the y-scatter working set and the t-group loop in the
        // measured sweet spot; weight traffic is unchanged (W is re-read
        // once per sub-batch, but sub-batches of 8 still amortize it 8x).
        if (batch_m > 8) {
            for (size_t s = 0; s < batch_m; s += 8) {
                const size_t sub = (batch_m - s < 8) ? (batch_m - s) : 8;
                avx2_gemm_batch_rows(kt, w_type, w_rows,
                                     x_f32_batch ? x_f32_batch + s * x_f32_stride : nullptr,
                                     x_f32_stride,
                                     x_q8k_batch, x_q80_batch ? x_q80_batch + s * q80_stride : nullptr,
                                     y_batch + s * y_stride, y_stride, sub,
                                     n_rows, k, zero_masks ? zero_masks + s : nullptr);
            }
            return;
        }
        const size_t nb       = k / 32;
        const __m256i ones16  = _mm256_set1_epi16(1);
        // 4-row x 4-token microkernel (REWRITE of the 2-row version, which
        // REGRESSED at B=32: 314 -> 228 GFLOP/s, the prefill chunk size).
        // Mechanism: per block, the 2-row kernel reloaded each activation
        // line for every row-pair (B x k activation bytes per row-pair) and
        // kept only 2 concurrent maddubs chains. The 4-row kernel serves 4
        // rows from the same 4 activation loads (halves activation traffic
        // per weight byte) and runs 4 concurrent weight streams x 4 token
        // streams = 16 independent maddubs chains of ILP, matching the
        // structure that makes the Q4_K batch kernel scale with B.
        size_t r = 0;
        for (; r + 4 <= n_rows; r += 4) {
            const auto* wb0 = reinterpret_cast<const block_q8_0*>(w_base + (r + 0) * row_bytes);
            const auto* wb1 = reinterpret_cast<const block_q8_0*>(w_base + (r + 1) * row_bytes);
            const auto* wb2 = reinterpret_cast<const block_q8_0*>(w_base + (r + 2) * row_bytes);
            const auto* wb3 = reinterpret_cast<const block_q8_0*>(w_base + (r + 3) * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) {
                y_batch[t * y_stride + r + 0] = 0.0f;
                y_batch[t * y_stride + r + 1] = 0.0f;
                y_batch[t * y_stride + r + 2] = 0.0f;
                y_batch[t * y_stride + r + 3] = 0.0f;
            }

            for (size_t b = 0; b < nb; ++b) {
                // Block-level software prefetch for the NEXT 2 blocks (4 rows).
                if (b + 2 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(wb0[b + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb1[b + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb2[b + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb3[b + 1].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb0[b + 2].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb1[b + 2].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb2[b + 2].qs), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wb3[b + 2].qs), _MM_HINT_T0);
                }
                const float dw0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb0[b].d)));
                const float dw1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb1[b].d)));
                const float dw2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb2[b].d)));
                const float dw3 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb3[b].d)));
                if (dw0 == 0.0f && dw1 == 0.0f && dw2 == 0.0f && dw3 == 0.0f) continue;
                const __m256i ws0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb0[b].qs));
                const __m256i ws1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb1[b].qs));
                const __m256i ws2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb2[b].qs));
                const __m256i ws3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb3[b].qs));
                const __m256i aw0 = _mm256_abs_epi8(ws0);
                const __m256i aw1 = _mm256_abs_epi8(ws1);
                const __m256i aw2 = _mm256_abs_epi8(ws2);
                const __m256i aw3 = _mm256_abs_epi8(ws3);

                const size_t sb = b >> 3;
                size_t t = 0;
                for (; t + 4 <= batch_m; t += 4) {
                    if (sb < 64 && zero_masks) {
                        const uint64_t all_z = zero_masks[t + 0] & zero_masks[t + 1] &
                                               zero_masks[t + 2] & zero_masks[t + 3];
                        if ((all_z >> sb) & 1ULL) continue;
                    }
                    const block_q8_0& xb0 = x_q80_batch[(t + 0) * q80_stride + b];
                    const block_q8_0& xb1 = x_q80_batch[(t + 1) * q80_stride + b];
                    const block_q8_0& xb2 = x_q80_batch[(t + 2) * q80_stride + b];
                    const block_q8_0& xb3 = x_q80_batch[(t + 3) * q80_stride + b];

                    const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb0.qs));
                    const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb1.qs));
                    const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb2.qs));
                    const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb3.qs));

                    // 4x4 dot products: p[row][tok]; 16 independent chains.
                    const __m256i p00 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(xv0, ws0)), ones16);
                    const __m256i p01 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(xv1, ws0)), ones16);
                    const __m256i p02 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(xv2, ws0)), ones16);
                    const __m256i p03 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(xv3, ws0)), ones16);
                    const __m256i p10 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(xv0, ws1)), ones16);
                    const __m256i p11 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(xv1, ws1)), ones16);
                    const __m256i p12 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(xv2, ws1)), ones16);
                    const __m256i p13 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(xv3, ws1)), ones16);
                    const __m256i p20 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw2, _mm256_sign_epi8(xv0, ws2)), ones16);
                    const __m256i p21 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw2, _mm256_sign_epi8(xv1, ws2)), ones16);
                    const __m256i p22 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw2, _mm256_sign_epi8(xv2, ws2)), ones16);
                    const __m256i p23 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw2, _mm256_sign_epi8(xv3, ws2)), ones16);
                    const __m256i p30 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw3, _mm256_sign_epi8(xv0, ws3)), ones16);
                    const __m256i p31 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw3, _mm256_sign_epi8(xv1, ws3)), ones16);
                    const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw3, _mm256_sign_epi8(xv2, ws3)), ones16);
                    const __m256i p33 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw3, _mm256_sign_epi8(xv3, ws3)), ones16);

                    __m128i d0, d1, d2, d3;
                    hsum4x256_epi32(p00, p01, p02, p03, &d0);
                    hsum4x256_epi32(p10, p11, p12, p13, &d1);
                    hsum4x256_epi32(p20, p21, p22, p23, &d2);
                    hsum4x256_epi32(p30, p31, p32, p33, &d3);
                    // Convert the 4x4 dot matrix (d_row = 4 tokens) and transpose
                    // to token-major so each vector is [dot(row0..row3)] for one
                    // token. Then accumulate with _mm_fmadd_ps exactly like the
                    // 4-row GEMV path (tot4 = fmadd(dw4*dx, dot4, tot4)): one
                    // fused multiply-add per block instead of mul-then-add, which
                    // removes the 3e-5 batch-vs-gemv difference.
                    __m128 f0 = _mm_cvtepi32_ps(d0);
                    __m128 f1 = _mm_cvtepi32_ps(d1);
                    __m128 f2 = _mm_cvtepi32_ps(d2);
                    __m128 f3 = _mm_cvtepi32_ps(d3);
                    _MM_TRANSPOSE4_PS(f0, f1, f2, f3);
                    const __m128 dwv = _mm_set_ps(dw3, dw2, dw1, dw0);
                    const __m128 dx0 = _mm256_castps256_ps128(_mm256_cvtph_ps(_mm_setr_epi16(xb0.d, xb1.d, xb2.d, xb3.d, 0, 0, 0, 0)));
                    const __m128 sc0 = _mm_mul_ps(dwv, _mm_shuffle_ps(dx0, dx0, 0x00));
                    const __m128 sc1 = _mm_mul_ps(dwv, _mm_shuffle_ps(dx0, dx0, 0x55));
                    const __m128 sc2 = _mm_mul_ps(dwv, _mm_shuffle_ps(dx0, dx0, 0xAA));
                    const __m128 sc3 = _mm_mul_ps(dwv, _mm_shuffle_ps(dx0, dx0, 0xFF));
                    float* dst = y_batch + t * y_stride + r;
                    _mm_storeu_ps(dst,            _mm_fmadd_ps(sc0, f0, _mm_loadu_ps(dst)));
                    _mm_storeu_ps(dst + y_stride, _mm_fmadd_ps(sc1, f1, _mm_loadu_ps(dst + y_stride)));
                    _mm_storeu_ps(dst + 2 * y_stride, _mm_fmadd_ps(sc2, f2, _mm_loadu_ps(dst + 2 * y_stride)));
                    _mm_storeu_ps(dst + 3 * y_stride, _mm_fmadd_ps(sc3, f3, _mm_loadu_ps(dst + 3 * y_stride)));
                }
                for (; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_0& xb = x_q80_batch[t * q80_stride + b];
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    const float dx = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(xb.d)));
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(xv, ws0)), ones16);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(xv, ws1)), ones16);
                    const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw2, _mm256_sign_epi8(xv, ws2)), ones16);
                    const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw3, _mm256_sign_epi8(xv, ws3)), ones16);
                    __m128i d0;
                    hsum4x256_epi32(p0, p1, p2, p3, &d0);
                    const __m128 f = _mm_cvtepi32_ps(d0);
                    const __m128 dwv = _mm_set_ps(dw3, dw2, dw1, dw0);
                    const __m128 sc = _mm_mul_ps(dwv, _mm_set1_ps(dx));
                    float* dst = y_batch + t * y_stride + r;
                    _mm_storeu_ps(dst, _mm_fmadd_ps(sc, f, _mm_loadu_ps(dst)));
                }
            }
        }
        // Tail: remaining rows (n_rows mod 4) via the proven 2-row kernel
        // structure, then single-row tail.
        for (; r + 2 <= n_rows; r += 2) {
            const auto* wb0 = reinterpret_cast<const block_q8_0*>(w_base + (r + 0) * row_bytes);
            const auto* wb1 = reinterpret_cast<const block_q8_0*>(w_base + (r + 1) * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) {
                y_batch[t * y_stride + r + 0] = 0.0f;
                y_batch[t * y_stride + r + 1] = 0.0f;
            }
            for (size_t b = 0; b < nb; ++b) {
                const float dw0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb0[b].d)));
                const float dw1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb1[b].d)));
                if (dw0 == 0.0f && dw1 == 0.0f) continue;
                const __m256i ws0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb0[b].qs));
                const __m256i ws1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb1[b].qs));
                const __m256i aw0 = _mm256_abs_epi8(ws0);
                const __m256i aw1 = _mm256_abs_epi8(ws1);
                const size_t sb = b >> 3;
                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_0& xb = x_q80_batch[t * q80_stride + b];
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    const float dx = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(xb.d)));
                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(xv, ws0)), ones16);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(xv, ws1)), ones16);
                    y_batch[t * y_stride + r + 0] += (dw0 * dx) * static_cast<float>(hsum256_epi32(p0));
                    y_batch[t * y_stride + r + 1] += (dw1 * dx) * static_cast<float>(hsum256_epi32(p1));
                }
            }
        }
        for (; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q8_0*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb[b].d)));
                if (dw == 0.0f) continue;
                const __m256i ws = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs));
                const __m256i aw = _mm256_abs_epi8(ws);
                const size_t sb = b >> 3;
                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_0& xb = x_q80_batch[t * q80_stride + b];
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    const float dx = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(xb.d)));
                    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, ws)), ones16);
                    y_batch[t * y_stride + r] += (dw * dx) * static_cast<float>(hsum256_epi32(p));
                }
            }
        }
        return;
    }

    /** Unpack one 32-element group for all tokens. Integer centring
     * precedes the sole horizontal reduction. Pair sums fit int16 even
     * for -128 activations. Preserve scale order, block masks and tails.
     */
    if (x_q80_batch && batch_m>=4 && wide &&
        ((w_type==GgmlType::PTQ1_0 && k%128==0) || (w_type==GgmlType::Q4_0 && k%32==0))) {
        const bool ternary=w_type==GgmlType::PTQ1_0;
        const auto ones=_mm256_set1_epi16(1);
        const auto centre=_mm256_set1_epi8(ternary?1:8);
        for(size_t r=0;r<n_rows;++r) {
            const auto* row=w_base+r*row_bytes;
            for(size_t t0=0;t0<batch_m;t0+=32) {
                const size_t count=batch_m-t0<32?batch_m-t0:32;
                alignas(32) float sums[32]{};
                for(size_t b=0;b<k/(ternary?128:32);++b) {
                    alignas(32) uint8_t trits[128];
                    __m256i nibbles=_mm256_setzero_si256();
                    float dw;
                    if(ternary) {
                        const auto& w=reinterpret_cast<const block_ptq1_0*>(row)[b];
                        dw=fp16_to_fp32(w.d);
                        const auto a=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)w.qs));
                        const auto c=_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(w.qs+16)));
                        for(int j=0,p=1;j<5;++j,p*=3) {
                            const auto x=_mm256_and_si256(_mm256_mullo_epi16(a,_mm256_set1_epi16(p)),_mm256_set1_epi16(255));
                            const auto y=_mm256_mulhi_epu16(x,_mm256_set1_epi16(768));
                            _mm_storeu_si128((__m128i*)(trits+16*j),_mm_packus_epi16(
                                _mm256_castsi256_si128(y),_mm256_extracti128_si256(y,1)));
                            const auto u=_mm_and_si128(_mm_mullo_epi16(c,_mm_set1_epi16(p)),_mm_set1_epi16(255));
                            const auto v=_mm_mulhi_epu16(u,_mm_set1_epi16(768));
                            _mm_storel_epi64((__m128i*)(trits+80+j*8),_mm_packus_epi16(v,v));
                            if(j<4) for(int z=0;z<2;++z)
                                trits[120+2*j+z]=((w.qh[z]*p & 255)*3)>>8;
                        }
                    } else {
                        const auto& w=reinterpret_cast<const block_q4_0*>(row)[b];
                        dw=fp16_to_fp32(w.d);
                        if(dw==0.f)continue;
                        const auto x=_mm_loadu_si128((const __m128i*)w.qs);
                        nibbles=_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(x,4),x),_mm256_set1_epi8(15));
                    }
                    for(unsigned j=0;j<(ternary?4u:1u);++j) {
                        const auto wu=ternary?_mm256_load_si256((const __m256i*)(trits+32*j)):nibbles;
                        const size_t block=ternary?4*b+j:b;
                        const auto* x=x_q80_batch+t0*q80_stride+block;
                        size_t t=0;
                        for(;t+4<=count;t+=4) {
                            __m256i dots[4];
                            for(unsigned lane=0;lane<4;++lane) {
                                const auto q=_mm256_loadu_si256((const __m256i*)x[(t+lane)*q80_stride].qs);
                                const auto pairs=_mm256_sub_epi16(_mm256_maddubs_epi16(wu,q),_mm256_maddubs_epi16(centre,q));
                                dots[lane]=_mm256_madd_epi16(pairs,ones);
                            }
                            __m128i four;
                            hsum4x256_epi32(dots[0],dots[1],dots[2],dots[3],&four);
                            const auto* a=x+t*q80_stride;
                            const auto dx=_mm_cvtph_ps(_mm_setr_epi16(a[0].d,a[q80_stride].d,
                                a[2*q80_stride].d,a[3*q80_stride].d,0,0,0,0));
                            const auto old=_mm_load_ps(sums+t);
                            auto next=_mm_add_ps(old,_mm_mul_ps(_mm_mul_ps(dx,_mm_set1_ps(dw)),_mm_cvtepi32_ps(four)));
                            if(zero_masks && block/8<64) {
                                for(unsigned lane=0;lane<4;++lane)
                                    if((zero_masks[t0+t+lane]>>(block/8))&1)
                                        next=_mm_blendv_ps(next,old,_mm_castsi128_ps(_mm_cmpeq_epi32(
                                            _mm_setr_epi32(0,1,2,3),_mm_set1_epi32(lane))));
                            }
                            _mm_store_ps(sums+t,next);
                        }
                        for(;t<count;++t) {
                            if(zero_masks && block/8<64 && ((zero_masks[t0+t]>>(block/8))&1))continue;
                            const auto& a=x[t*q80_stride];
                            const auto q=_mm256_loadu_si256((const __m256i*)a.qs);
                            const auto pairs=_mm256_sub_epi16(_mm256_maddubs_epi16(wu,q),_mm256_maddubs_epi16(centre,q));
                            sums[t]+=(dw*fp16_to_fp32(a.d))*float(hsum256_epi32(_mm256_madd_epi16(pairs,ones)));
                        }
                    }
                }
                for(size_t t=0;t<count;++t)y_batch[(t0+t)*y_stride+r]=sums[t];
            }
        }
        return;
    }
    if (w_type == GgmlType::Q4_0 && x_q80_batch != nullptr) {
        const size_t nb      = k / 32;
        const __m128i m0f    = _mm_set1_epi8(0x0F);
        const __m256i ones8  = _mm256_set1_epi8(1);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q4_0*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;

            for (size_t b = 0; b < nb; ++b) {
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb[b].d)));
                if (dw == 0.0f) continue;
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
                const __m256i wu  = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q16, 4), m0f),
                                                     _mm_and_si128(q16, m0f));
                const size_t sb   = b >> 3;
                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_0& xb = x_q80_batch[t * q80_stride + b];
                    const float dx       = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(xb.d)));
                    const __m256i xv     = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    const int32_t u_dot  = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, xv), ones16));
                    const int32_t x_sum  = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16));
                    y_batch[t * y_stride + r] += (dw * dx) * static_cast<float>(u_dot - 8 * x_sum);
                }
            }
        }
        return;
    }

    if (w_type == GgmlType::Q6_K && x_q8k_batch != nullptr) {
        const size_t nb       = k / 256;
        const __m256i m0f     = _mm256_set1_epi8(0x0F);
        const __m256i m30     = _mm256_set1_epi8(0x30);
        const __m256i ones16  = _mm256_set1_epi16(1);
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q6_K*>(w_base + r * row_bytes);
            for (size_t t = 0; t < batch_m; ++t) y_batch[t * y_stride + r] = 0.0f;

            for (size_t sb = 0; sb < nb; ++sb) {
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb[sb].d)));
                if (dw == 0.0f) continue;

                // Unpack all 8 32-element unsigned 6-bit sub-blocks of Q6_K ONCE across all batch_m tokens!
                __m256i wu6[8];
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* ql = wb[sb].ql + half * 64;
                    const uint8_t* qh = wb[sb].qh + half * 32;
                    const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 0));
                    const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                    const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                    wu6[half * 4 + 0] = _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_and_si256(_mm256_slli_epi16(qhv, 4), m30));
                    wu6[half * 4 + 1] = _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_and_si256(_mm256_slli_epi16(qhv, 2), m30));
                    wu6[half * 4 + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_and_si256(qhv, m30));
                    wu6[half * 4 + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(qhv, 2), m30));
                }
                const int8_t* sc = wb[sb].scales;

                for (size_t t = 0; t < batch_m; ++t) {
                    if (sb < 64 && zero_masks && ((zero_masks[t] >> sb) & 1ULL)) continue;
                    const block_q8_K& xb = x_q8k_batch[t * q8k_stride + sb];
                    int32_t isum = 0;
                    for (int sub = 0; sub < 8; ++sub) {
                        const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub * 32));
                        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu6[sub], xv), ones16);
                        const __m128i plo = _mm256_castsi256_si128(p32);
                        const __m128i phi = _mm256_extracti128_si256(p32, 1);
                        __m128i slo = _mm_hadd_epi32(plo, plo); slo = _mm_hadd_epi32(slo, slo);
                        __m128i shi = _mm_hadd_epi32(phi, phi); shi = _mm_hadd_epi32(shi, shi);
                        const int32_t d_lo = _mm_cvtsi128_si32(slo) - 32 * xb.bsums[2 * sub + 0];
                        const int32_t d_hi = _mm_cvtsi128_si32(shi) - 32 * xb.bsums[2 * sub + 1];
                        isum += sc[2 * sub + 0] * d_lo + sc[2 * sub + 1] * d_hi;
                    }
                    y_batch[t * y_stride + r] += (dw * xb.d) * static_cast<float>(isum);
                }
            }
        }
        return;
    }

    if ((w_type == GgmlType::F16 || w_type == GgmlType::BF16) && x_f32_batch != nullptr) {
        const bool is_bf16 = (w_type == GgmlType::BF16);
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const uint16_t*>(w_base + r * row_bytes);
            // Four independent rows of X share one weight conversion.
            size_t t=0;
            if (is_bf16) {
                // Mirror the BF16 GEMV's two-accumulator 16-wide order (acc0/acc1,
                // added before the horizontal sum) so batch is bit-identical.
                for(;wide && t+4<=batch_m;t+=4) {
                    __m256 acc0[4]{}, acc1[4]{};
                    size_t i=0;
                    for(;i+16<=k;i+=16) {
                        const auto w0=_mm_loadu_si128((const __m128i*)(wb+i));
                        const auto w1=_mm_loadu_si128((const __m128i*)(wb+i+8));
                        const auto wf0=_mm256_castsi256_ps(_mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(w0),16));
                        const auto wf1=_mm256_castsi256_ps(_mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(w1),16));
                        for(unsigned u=0;u<4;++u) {
                            const float* xp=x_f32_batch+(t+u)*x_f32_stride+i;
                            acc0[u]=_mm256_fmadd_ps(wf0,_mm256_loadu_ps(xp),acc0[u]);
                            acc1[u]=_mm256_fmadd_ps(wf1,_mm256_loadu_ps(xp+8),acc1[u]);
                        }
                    }
                    for(unsigned u=0;u<4;++u) {
                        float sum=hsum256_ps(_mm256_add_ps(acc0[u],acc1[u]));
                        for(size_t z=i;z<k;++z)sum+=bf16_to_fp32(wb[z])*
                            x_f32_batch[(t+u)*x_f32_stride+z];
                        y_batch[(t+u)*y_stride+r]=sum;
                    }
                }
            } else {
                for(;wide && t+4<=batch_m;t+=4) {
                    __m256 acc[4]{};
                    size_t i=0;
                    for(;i+8<=k;i+=8) {
                        const auto w=_mm_loadu_si128((const __m128i*)(wb+i));
                        const auto wf=_mm256_cvtph_ps(w);
                        for(unsigned u=0;u<4;++u)
                            acc[u]=_mm256_fmadd_ps(wf,_mm256_loadu_ps(x_f32_batch+(t+u)*x_f32_stride+i),acc[u]);
                    }
                    for(unsigned u=0;u<4;++u) {
                        float sum=hsum256_ps(acc[u]);
                        for(size_t z=i;z<k;++z)sum+=fp16_to_fp32(wb[z])*
                            x_f32_batch[(t+u)*x_f32_stride+z];
                        y_batch[(t+u)*y_stride+r]=sum;
                    }
                }
            }
            for (; t < batch_m; ++t) {
                __m256 acc = _mm256_setzero_ps();
                size_t i = 0;
                for (; i + 8 <= k; i += 8) {
                    const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + i));
                    const __m256  wf = is_bf16
                                           ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h8), 16))
                                           : _mm256_cvtph_ps(h8);
                    const __m256 xf = _mm256_loadu_ps(x_f32_batch + t * x_f32_stride + i);
                    acc = _mm256_fmadd_ps(wf, xf, acc);
                }
                const __m128 lo = _mm256_castps256_ps128(acc);
                const __m128 hi = _mm256_extractf128_ps(acc, 1);
                __m128 s = _mm_add_ps(lo, hi);
                s = _mm_hadd_ps(s, s);
                s = _mm_hadd_ps(s, s);
                float sum = _mm_cvtss_f32(s);
                for (; i < k; ++i) {
                    const float wv = is_bf16 ? bf16_to_fp32(wb[i]) : fp16_to_fp32(wb[i]);
                    sum += wv * x_f32_batch[t * x_f32_stride + i];
                }
                y_batch[t * y_stride + r] = sum;
            }
        }
        return;
    }

    for (size_t b = 0; b < batch_m; ++b) {
        kt.gemv_rows(w_type, w_rows,
                     x_f32_batch ? (x_f32_batch + b * x_f32_stride) : nullptr,
                     x_q8k_batch ? (x_q8k_batch + b * q8k_stride) : nullptr,
                     x_q80_batch ? (x_q80_batch + b * q80_stride) : nullptr,
                     y_batch + b * y_stride, n_rows, k,
                     zero_masks ? zero_masks[b] : 0ULL, false);
    }
}

void fill_avx2_kernels(KernelTable* tbl) noexcept {
    tbl->backend_name   = "x86_avx2_fma_f16c_lut";
    tbl->quantize_q8_K  = &avx2_quantize_row_q8_K;
    tbl->quantize_q8_0  = &avx2_quantize_row_q8_0;
    tbl->gemv_rows      = &avx2_gemv_rows;
    tbl->rmsnorm        = &avx2_rmsnorm;
    tbl->rmsnorm_zc     = &avx2_rmsnorm_zc;
    tbl->rope_inplace   = &avx2_rope_inplace;
    tbl->act_fused      = &avx2_act_fused;
    tbl->fused_gate_up  = &avx2_fused_gate_up;
}

void fill_avx_vnni_kernels(KernelTable* tbl) noexcept {
    tbl->backend_name   = "x86_avx_vnni_256_135H_235U";
    tbl->quantize_q8_K  = &avx2_quantize_row_q8_K;
    tbl->quantize_q8_0  = &avx2_quantize_row_q8_0;
    tbl->gemv_rows      = &avx_vnni_gemv_rows;
    tbl->rmsnorm        = &avx2_rmsnorm;
    tbl->rmsnorm_zc     = &avx2_rmsnorm_zc;
    tbl->rope_inplace   = &avx2_rope_inplace;
    tbl->act_fused      = &avx2_act_fused;
    tbl->fused_gate_up  = &avx2_fused_gate_up;
}

} // namespace moksha

#endif // __x86_64__ || _M_X64
