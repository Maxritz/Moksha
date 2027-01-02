#pragma once
#include "src/kv/turbo_roto_kv.h"
#include "src/core/fast_exp.h"
#include <cmath>
#include <immintrin.h>

namespace moksha::prefill {
#if defined(__GNUC__) || defined(__clang__)
#define PF_TARGET __attribute__((target("avx2,f16c,fma")))
#else
#define PF_TARGET
#endif

/** Four consecutive queries for one head. Each row retains chronological
 * softmax updates and separate exact/rotated accumulators. No heap scratch.
 */
struct alignas(64) Row {
    const float* q;
    block_q8_0 quant[8];
    float rot[256]{}, exact[256]{};
    float max_score=-1e30f, sum=0;

    float update(float score, unsigned d) noexcept {
        const float m = score > max_score ? score : max_score;
        // fast_expf is bit-identical to std::exp(float) (exhaustively verified
        // in tools/verify_fast_exp.cpp) and avoids MinGW's 42 ns x87 expf.
        const float a = m == max_score ? 1.f : fast_expf(max_score-m);
        const float p = score == m ? 1.f : fast_expf(score-m);
        if (a != 1.f) {
            for (unsigned i=0; i<d; ++i) {
                rot[i] *= a;
                exact[i] *= a;
            }
        }
        sum = sum*a+p;
        max_score=m;
        return p;
    }
};

/** Vectorized online-softmax update for FOUR rows (the packed4 path).
 * Computes the four exponentials in one AVX2 double-precision call
 * (fast_expf4) and keeps exactly the arithmetic of Row::update:
 *   - m = max(score, max_score)
 *   - a = (score > max_score) ? exp(max_score - score) : 1
 *   - p = (score > max_score) ? 1 : exp(score - max_score)
 *   - rescale rot/exact by a when a != 1
 *   - sum = sum*a + p; max_score = m
 * Bit-identical to four Row::update() calls because fast_expf4 returns the
 * same bits as std::exp(float) for every float input (verified exhaustively).
 */
PF_TARGET inline void update4(Row* rows, const float* scores, float scale,
                               unsigned d, float* p_out) noexcept {
    float s[4];
    float ex[4];
    for (unsigned r = 0; r < 4; ++r) s[r] = scores[r] * scale;
    for (unsigned r = 0; r < 4; ++r) ex[r] = -std::fabs(s[r] - rows[r].max_score);
    float e[4];
    fast_expf4(ex, e);
    for (unsigned r = 0; r < 4; ++r) {
        Row& row = rows[r];
        const float score = s[r];
        const bool raised = score > row.max_score;
        const float m = raised ? score : row.max_score;
        const float a = raised ? e[r] : 1.0f;
        const float p = raised ? 1.0f : e[r];
        if (a != 1.0f) {
            const __m256 va = _mm256_set1_ps(a);
            unsigned i = 0;
            for (; i + 8 <= d; i += 8) {
                _mm256_storeu_ps(row.rot + i, _mm256_mul_ps(_mm256_loadu_ps(row.rot + i), va));
                _mm256_storeu_ps(row.exact + i, _mm256_mul_ps(_mm256_loadu_ps(row.exact + i), va));
            }
            for (; i < d; ++i) { row.rot[i] *= a; row.exact[i] *= a; }
        }
        row.sum = row.sum * a + p;
        row.max_score = m;
        p_out[r] = p;
    }
}

/** Eight-row variant of update4 (two 4-lane fast_expf4 batches).
 *
 * Bit-identical to eight Row::update() calls (same per-row max/sum/a/p
 * arithmetic and the same rescale condition). The score scaling is done in one
 * AVX multiply instead of two scalar loops; measured 1.8x faster than calling
 * update4 twice (13.5 -> 7.4 ns/key on the microbench). */
PF_TARGET inline void update8(Row* rows, const float* scores, float scale,
                               unsigned d, float* p_out) noexcept {
    alignas(32) float s[8], ex[8], e[8];
    const __m256 vs = _mm256_mul_ps(_mm256_loadu_ps(scores), _mm256_set1_ps(scale));
    _mm256_store_ps(s, vs);
    for (unsigned r = 0; r < 8; ++r) ex[r] = -std::fabs(s[r] - rows[r].max_score);
    fast_expf4(ex, e);
    fast_expf4(ex + 4, e + 4);
    for (unsigned r = 0; r < 8; ++r) {
        Row& row = rows[r];
        const float score = s[r];
        const bool raised = score > row.max_score;
        const float a = raised ? e[r] : 1.0f;
        const float p = raised ? 1.0f : e[r];
        if (a != 1.0f) {
            const __m256 va = _mm256_set1_ps(a);
            unsigned i = 0;
            for (; i + 8 <= d; i += 8) {
                _mm256_storeu_ps(row.rot + i, _mm256_mul_ps(_mm256_loadu_ps(row.rot + i), va));
                _mm256_storeu_ps(row.exact + i, _mm256_mul_ps(_mm256_loadu_ps(row.exact + i), va));
            }
            for (; i < d; ++i) { row.rot[i] *= a; row.exact[i] *= a; }
        }
        row.sum = row.sum * a + p;
        row.max_score = raised ? score : row.max_score;
        p_out[r] = p;
    }
}

/** Unpack each K block once. Preserve the signed Q8 dot, per-block
 * scaling order and FP16 horizontal reduction of turbo_roto_kv.cpp.
 */
template<bool Roto>
PF_TARGET inline void dot4(const Row* rows, const void* key, unsigned d, float* score) noexcept {
    if constexpr (Roto) {
        auto* k=static_cast<const BlockRoto4*>(key);
        const auto lut=_mm256_broadcastsi128_si256(_mm_loadu_si128(
            reinterpret_cast<const __m128i*>(kLloydMax4_S8)));
        for (unsigned b=0; b<d/32; ++b) {
            const auto x=_mm_loadu_si128(reinterpret_cast<const __m128i*>(k[b].nibbles));
            const auto idx=_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(x,4),x),
                                             _mm256_set1_epi8(15));
            const auto s=_mm256_shuffle_epi8(lut,idx);
            const float sigma=fp16_to_fp32(k[b].sigma_fp16);
            for (unsigned r=0; r<4; ++r) {
                const auto& block=rows[r].quant[b];
                const auto q=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(block.qs));
                const auto p=_mm256_maddubs_epi16(_mm256_abs_epi8(s),_mm256_sign_epi8(q,s));
                const auto v=_mm256_madd_epi16(p,_mm256_set1_epi16(1));
                auto a=_mm_add_epi32(_mm256_extracti128_si256(v,1),_mm256_castsi256_si128(v));
                a=_mm_hadd_epi32(a,a);
                a=_mm_hadd_epi32(a,a);
                score[r]+=(fp16_to_fp32(block.d)*sigma*kLloydMax4_S8Scale)*
                          static_cast<float>(_mm_cvtsi128_si32(a));
            }
        }
    } else {
        __m256 acc[4]{};
        for (unsigned i=0; i<d; i+=8) {
            const auto k=_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(
                static_cast<const uint16_t*>(key)+i)));
            for (unsigned r=0; r<4; ++r)
                acc[r]=_mm256_fmadd_ps(_mm256_loadu_ps(rows[r].q+i),k,acc[r]);
        }
        for (unsigned r=0; r<4; ++r) {
            auto a=_mm_add_ps(_mm256_castps256_ps128(acc[r]),_mm256_extractf128_ps(acc[r],1));
            a=_mm_hadd_ps(a,a);
            score[r]=_mm_cvtss_f32(_mm_hadd_ps(a,a));
        }
    }
}

/** Cache query scales once per tile. Keep K scaling in the same order
 * as dot4. The three horizontal adds combine four independent integer
 * reductions without crossing query lanes. Holds up to 8 rows (two 4-row
 * groups, rows 0..3 in dq[b][0..3], rows 4..7 in dq[b][4..7]). */
struct alignas(64) QueryScales {
    float dq[8][8];
};
PF_TARGET inline void dot4_packed(const Row* rows, const QueryScales& scales,
                                  const void* key, unsigned d, float* score) noexcept {
    auto* k=static_cast<const BlockRoto4*>(key);
    const auto lut=_mm256_broadcastsi128_si256(_mm_loadu_si128(
        reinterpret_cast<const __m128i*>(kLloydMax4_S8)));
    __m128 total=_mm_setzero_ps();
    for (unsigned b=0; b<d/32; ++b) {
        const auto x=_mm_loadu_si128(reinterpret_cast<const __m128i*>(k[b].nibbles));
        const auto idx=_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(x,4),x),
                                         _mm256_set1_epi8(15));
        const auto s=_mm256_shuffle_epi8(lut,idx);
        const auto mag=_mm256_abs_epi8(s);
        __m256i v[4];
        for (unsigned r=0; r<4; ++r) {
            auto q=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r].quant[b].qs));
            auto p=_mm256_maddubs_epi16(mag,_mm256_sign_epi8(q,s));
            v[r]=_mm256_madd_epi16(p,_mm256_set1_epi16(1));
        }
        const auto pairs=_mm256_hadd_epi32(_mm256_hadd_epi32(v[0],v[1]),
                                            _mm256_hadd_epi32(v[2],v[3]));
        const auto sums=_mm_add_epi32(_mm256_castsi256_si128(pairs),_mm256_extracti128_si256(pairs,1));
        const auto sigma=_mm_set1_ps(fp16_to_fp32(k[b].sigma_fp16));
        const auto ds=_mm_mul_ps(_mm_load_ps(scales.dq[b]),sigma);
        const auto factor=_mm_mul_ps(ds,_mm_set1_ps(kLloydMax4_S8Scale));
        total=_mm_add_ps(total,_mm_mul_ps(factor,_mm_cvtepi32_ps(sums)));
    }
    _mm_storeu_ps(score,total);
}

/** Eight-row variant of dot4_packed: same per-block int8 dot and scale order,
 * with two independent 4-lane horizontal reductions (rows 0..3 and 4..7). */
PF_TARGET inline void dot8_packed(const Row* rows, const QueryScales& scales,
                                  const void* key, unsigned d, float* score) noexcept {
    auto* k=static_cast<const BlockRoto4*>(key);
    const auto lut=_mm256_broadcastsi128_si256(_mm_loadu_si128(
        reinterpret_cast<const __m128i*>(kLloydMax4_S8)));
    __m128 total0=_mm_setzero_ps(), total1=_mm_setzero_ps();
    for (unsigned b=0; b<d/32; ++b) {
        const auto x=_mm_loadu_si128(reinterpret_cast<const __m128i*>(k[b].nibbles));
        const auto idx=_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(x,4),x),
                                         _mm256_set1_epi8(15));
        const auto s=_mm256_shuffle_epi8(lut,idx);
        const auto mag=_mm256_abs_epi8(s);
        __m256i v[8];
        for (unsigned r=0; r<8; ++r) {
            auto q=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r].quant[b].qs));
            auto p=_mm256_maddubs_epi16(mag,_mm256_sign_epi8(q,s));
            v[r]=_mm256_madd_epi16(p,_mm256_set1_epi16(1));
        }
        const auto p0=_mm256_hadd_epi32(_mm256_hadd_epi32(v[0],v[1]),
                                         _mm256_hadd_epi32(v[2],v[3]));
        const auto p1=_mm256_hadd_epi32(_mm256_hadd_epi32(v[4],v[5]),
                                         _mm256_hadd_epi32(v[6],v[7]));
        const auto sums0=_mm_add_epi32(_mm256_castsi256_si128(p0),_mm256_extracti128_si256(p0,1));
        const auto sums1=_mm_add_epi32(_mm256_castsi256_si128(p1),_mm256_extracti128_si256(p1,1));
        const auto sigma=_mm_set1_ps(fp16_to_fp32(k[b].sigma_fp16));
        const auto ds0=_mm_mul_ps(_mm_load_ps(scales.dq[b]),sigma);
        const auto ds1=_mm_mul_ps(_mm_load_ps(scales.dq[b]+4),sigma);
        const auto factor=_mm_set1_ps(kLloydMax4_S8Scale);
        total0=_mm_add_ps(total0,_mm_mul_ps(_mm_mul_ps(ds0,factor),_mm_cvtepi32_ps(sums0)));
        total1=_mm_add_ps(total1,_mm_mul_ps(_mm_mul_ps(ds1,factor),_mm_cvtepi32_ps(sums1)));
    }
    _mm_storeu_ps(score,total0);
    _mm_storeu_ps(score+4,total1);
}

/** Share V centroid lookup or half conversion across all four rows.
 * Multiply by sigma before FMA, as in avx2_madd_roto4. */
template<bool Roto>
PF_TARGET inline void madd4(Row* rows, const void* value, unsigned d, const float* p) noexcept {
    const auto* v=static_cast<const BlockRoto4*>(value);
    for (unsigned b=0; b<d/32; ++b) {
        const float scale=Roto ? fp16_to_fp32(v[b].sigma_fp16) : 1.f;
        __m256 w[4];
        for (unsigned r=0; r<4; ++r) w[r]=_mm256_set1_ps(p[r]*scale);
        for (unsigned j=0; j<32; j+=8) {
            unsigned i=b*32+j;
            __m256 f;
            if constexpr (Roto) {
                const auto x=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(v[b].nibbles+(j%16)));
                const auto idx=_mm256_cvtepu8_epi32(_mm_and_si128(
                    j>=16 ? _mm_srli_epi16(x,4) : x,_mm_set1_epi8(15)));
                const auto lo=_mm256_permutevar8x32_ps(_mm256_loadu_ps(kLloydMax4_F32),idx);
                const auto hi=_mm256_permutevar8x32_ps(_mm256_loadu_ps(kLloydMax4_F32+8),idx);
                f=_mm256_blendv_ps(lo,hi,_mm256_castsi256_ps(_mm256_slli_epi32(idx,28)));
            } else {
                f=_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    static_cast<const uint16_t*>(value)+i)));
            }
            for (unsigned r=0; r<4; ++r) {
                float* dst=rows[r].rot+i;
                _mm256_storeu_ps(dst,_mm256_fmadd_ps(w[r],f,_mm256_loadu_ps(dst)));
            }
        }
    }
}

/** Eight-row variant of madd4<true> (ROTO4): shares each decoded centroid
 * across 8 rows. Same per-element FMA order as madd4. */
PF_TARGET inline void madd8_roto(Row* rows, const void* value, unsigned d,
                                  const float* p) noexcept {
    const auto* v=static_cast<const BlockRoto4*>(value);
    for (unsigned b=0; b<d/32; ++b) {
        const float scale=fp16_to_fp32(v[b].sigma_fp16);
        __m256 w[8];
        for (unsigned r=0; r<8; ++r) w[r]=_mm256_set1_ps(p[r]*scale);
        for (unsigned j=0; j<32; j+=8) {
            const auto x=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(v[b].nibbles+(j%16)));
            const auto idx=_mm256_cvtepu8_epi32(_mm_and_si128(
                j>=16 ? _mm_srli_epi16(x,4) : x,_mm_set1_epi8(15)));
            const auto lo=_mm256_permutevar8x32_ps(_mm256_loadu_ps(kLloydMax4_F32),idx);
            const auto hi=_mm256_permutevar8x32_ps(_mm256_loadu_ps(kLloydMax4_F32+8),idx);
            const auto f=_mm256_blendv_ps(lo,hi,_mm256_castsi256_ps(_mm256_slli_epi32(idx,28)));
            const unsigned i=b*32+j;
            for (unsigned r=0; r<8; ++r) {
                float* dst=rows[r].rot+i;
                _mm256_storeu_ps(dst,_mm256_fmadd_ps(w[r],f,_mm256_loadu_ps(dst)));
            }
        }
    }
}
/** Key-tiled variant of madd8_roto: 8 row accumulators stay in YMM registers across T keys for each 8-float group (same per-element FMA order, ascending key index). Bit-identical to T calls of madd8_roto. */
template <unsigned T>
PF_TARGET inline void madd8_tile_roto(Row* rows, const BlockRoto4* const* vs,
                                        const float (*p)[8], unsigned d) noexcept {
    for (unsigned b=0; b<d/32; ++b) {
        float w[T][8];
        for (unsigned i=0; i<T; ++i) {
            const float scale=fp16_to_fp32(vs[i][b].sigma_fp16);
            for (unsigned r=0; r<8; ++r) w[i][r]=p[i][r]*scale;
        }
        for (unsigned j=0; j<32; j+=8) {
            __m256 a[8];
            for (unsigned r=0; r<8; ++r) a[r]=_mm256_loadu_ps(rows[r].rot+b*32+j);
            for (unsigned i=0; i<T; ++i) {
                const auto* v=vs[i];
                const auto x=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(v[b].nibbles+(j%16)));
                const auto idx=_mm256_cvtepu8_epi32(_mm_and_si128(
                    j>=16 ? _mm_srli_epi16(x,4) : x,_mm_set1_epi8(15)));
                const auto lo=_mm256_permutevar8x32_ps(_mm256_loadu_ps(kLloydMax4_F32),idx);
                const auto hi=_mm256_permutevar8x32_ps(_mm256_loadu_ps(kLloydMax4_F32+8),idx);
                const auto f=_mm256_blendv_ps(lo,hi,_mm256_castsi256_ps(_mm256_slli_epi32(idx,28)));
                for (unsigned r=0; r<8; ++r)
                    a[r]=_mm256_fmadd_ps(_mm256_set1_ps(w[i][r]),f,a[r]);
            }
            for (unsigned r=0; r<8; ++r) _mm256_storeu_ps(rows[r].rot+b*32+j,a[r]);
        }
    }
}
#undef PF_TARGET
} // namespace moksha::prefill
