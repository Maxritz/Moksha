#if defined(__x86_64__) || defined(_M_X64)

#include "src/kernels/dispatch.h"
#include "src/kernels/ggml_iq_tables.h"
#include <immintrin.h>
#include <vector>

namespace moksha {

namespace {

static const int8_t k_iq2_sign_mask[128][8] = {
    {1,1,1,1,1,1,1,1},
    {-1,1,1,1,1,1,1,1},
    {1,-1,1,1,1,1,1,1},
    {-1,-1,1,1,1,1,1,1},
    {1,1,-1,1,1,1,1,1},
    {-1,1,-1,1,1,1,1,1},
    {1,-1,-1,1,1,1,1,1},
    {-1,-1,-1,1,1,1,1,1},
    {1,1,1,-1,1,1,1,1},
    {-1,1,1,-1,1,1,1,1},
    {1,-1,1,-1,1,1,1,1},
    {-1,-1,1,-1,1,1,1,1},
    {1,1,-1,-1,1,1,1,1},
    {-1,1,-1,-1,1,1,1,1},
    {1,-1,-1,-1,1,1,1,1},
    {-1,-1,-1,-1,1,1,1,1},
    {1,1,1,1,-1,1,1,1},
    {-1,1,1,1,-1,1,1,1},
    {1,-1,1,1,-1,1,1,1},
    {-1,-1,1,1,-1,1,1,1},
    {1,1,-1,1,-1,1,1,1},
    {-1,1,-1,1,-1,1,1,1},
    {1,-1,-1,1,-1,1,1,1},
    {-1,-1,-1,1,-1,1,1,1},
    {1,1,1,-1,-1,1,1,1},
    {-1,1,1,-1,-1,1,1,1},
    {1,-1,1,-1,-1,1,1,1},
    {-1,-1,1,-1,-1,1,1,1},
    {1,1,-1,-1,-1,1,1,1},
    {-1,1,-1,-1,-1,1,1,1},
    {1,-1,-1,-1,-1,1,1,1},
    {-1,-1,-1,-1,-1,1,1,1},
    {1,1,1,1,1,-1,1,1},
    {-1,1,1,1,1,-1,1,1},
    {1,-1,1,1,1,-1,1,1},
    {-1,-1,1,1,1,-1,1,1},
    {1,1,-1,1,1,-1,1,1},
    {-1,1,-1,1,1,-1,1,1},
    {1,-1,-1,1,1,-1,1,1},
    {-1,-1,-1,1,1,-1,1,1},
    {1,1,1,-1,1,-1,1,1},
    {-1,1,1,-1,1,-1,1,1},
    {1,-1,1,-1,1,-1,1,1},
    {-1,-1,1,-1,1,-1,1,1},
    {1,1,-1,-1,1,-1,1,1},
    {-1,1,-1,-1,1,-1,1,1},
    {1,-1,-1,-1,1,-1,1,1},
    {-1,-1,-1,-1,1,-1,1,1},
    {1,1,1,1,-1,-1,1,1},
    {-1,1,1,1,-1,-1,1,1},
    {1,-1,1,1,-1,-1,1,1},
    {-1,-1,1,1,-1,-1,1,1},
    {1,1,-1,1,-1,-1,1,1},
    {-1,1,-1,1,-1,-1,1,1},
    {1,-1,-1,1,-1,-1,1,1},
    {-1,-1,-1,1,-1,-1,1,1},
    {1,1,1,-1,-1,-1,1,1},
    {-1,1,1,-1,-1,-1,1,1},
    {1,-1,1,-1,-1,-1,1,1},
    {-1,-1,1,-1,-1,-1,1,1},
    {1,1,-1,-1,-1,-1,1,1},
    {-1,1,-1,-1,-1,-1,1,1},
    {1,-1,-1,-1,-1,-1,1,1},
    {-1,-1,-1,-1,-1,-1,1,1},
    {1,1,1,1,1,1,-1,1},
    {-1,1,1,1,1,1,-1,1},
    {1,-1,1,1,1,1,-1,1},
    {-1,-1,1,1,1,1,-1,1},
    {1,1,-1,1,1,1,-1,1},
    {-1,1,-1,1,1,1,-1,1},
    {1,-1,-1,1,1,1,-1,1},
    {-1,-1,-1,1,1,1,-1,1},
    {1,1,1,-1,1,1,-1,1},
    {-1,1,1,-1,1,1,-1,1},
    {1,-1,1,-1,1,1,-1,1},
    {-1,-1,1,-1,1,1,-1,1},
    {1,1,-1,-1,1,1,-1,1},
    {-1,1,-1,-1,1,1,-1,1},
    {1,-1,-1,-1,1,1,-1,1},
    {-1,-1,-1,-1,1,1,-1,1},
    {1,1,1,1,-1,1,-1,1},
    {-1,1,1,1,-1,1,-1,1},
    {1,-1,1,1,-1,1,-1,1},
    {-1,-1,1,1,-1,1,-1,1},
    {1,1,-1,1,-1,1,-1,1},
    {-1,1,-1,1,-1,1,-1,1},
    {1,-1,-1,1,-1,1,-1,1},
    {-1,-1,-1,1,-1,1,-1,1},
    {1,1,1,-1,-1,1,-1,1},
    {-1,1,1,-1,-1,1,-1,1},
    {1,-1,1,-1,-1,1,-1,1},
    {-1,-1,1,-1,-1,1,-1,1},
    {1,1,-1,-1,-1,1,-1,1},
    {-1,1,-1,-1,-1,1,-1,1},
    {1,-1,-1,-1,-1,1,-1,1},
    {-1,-1,-1,-1,-1,1,-1,1},
    {1,1,1,1,1,-1,-1,1},
    {-1,1,1,1,1,-1,-1,1},
    {1,-1,1,1,1,-1,-1,1},
    {-1,-1,1,1,1,-1,-1,1},
    {1,1,-1,1,1,-1,-1,1},
    {-1,1,-1,1,1,-1,-1,1},
    {1,-1,-1,1,1,-1,-1,1},
    {-1,-1,-1,1,1,-1,-1,1},
    {1,1,1,-1,1,-1,-1,1},
    {-1,1,1,-1,1,-1,-1,1},
    {1,-1,1,-1,1,-1,-1,1},
    {-1,-1,1,-1,1,-1,-1,1},
    {1,1,-1,-1,1,-1,-1,1},
    {-1,1,-1,-1,1,-1,-1,1},
    {1,-1,-1,-1,1,-1,-1,1},
    {-1,-1,-1,-1,1,-1,-1,1},
    {1,1,1,1,-1,-1,-1,1},
    {-1,1,1,1,-1,-1,-1,1},
    {1,-1,1,1,-1,-1,-1,1},
    {-1,-1,1,1,-1,-1,-1,1},
    {1,1,-1,1,-1,-1,-1,1},
    {-1,1,-1,1,-1,-1,-1,1},
    {1,-1,-1,1,-1,-1,-1,1},
    {-1,-1,-1,1,-1,-1,-1,1},
    {1,1,1,-1,-1,-1,-1,1},
    {-1,1,1,-1,-1,-1,-1,1},
    {1,-1,1,-1,-1,-1,-1,1},
    {-1,-1,1,-1,-1,-1,-1,1},
    {1,1,-1,-1,-1,-1,-1,1},
    {-1,1,-1,-1,-1,-1,-1,1},
    {1,-1,-1,-1,-1,-1,-1,1},
    {-1,-1,-1,-1,-1,-1,-1,1},
};


#if defined(__GNUC__) || defined(__clang__)
#define MOKSHA_TARGET_AVX2 __attribute__((target("avx2,fma,f16c,bmi2")))
#else
#define MOKSHA_TARGET_AVX2
#endif

MOKSHA_TARGET_AVX2 inline int32_t hsum256_i32(__m256i v) noexcept {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i s  = _mm_add_epi32(lo, hi);
    s          = _mm_hadd_epi32(s, s);
    s          = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// ---------------------------------------------------------------------------
// TQ1_0 trit LUT.
//
// A TQ1_0 byte holds five base-3 digits, so digit n of a byte is a pure
// function of (n, byte):
//
//     q          = (uint8_t)(byte * 3^n)      // deliberate uint8_t wrap
//     magnitude  = ((uint16_t)q * 3u) >> 8    // 0..2
//
// Precomputing it turns two multiplies and a shift per weight into a gather --
// and, more importantly, the table IS the reference expression evaluated once,
// so the kernel cannot disagree with ref_scalar by a rounding differently
// computed digit. The table is built once on first use and never written again.
// ---------------------------------------------------------------------------
MOKSHA_FORCE_INLINE const uint8_t (*trit_byte_lut() noexcept)[256] {
    struct Table {
        uint8_t v[5][256];
        Table() noexcept {
            static constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
            for (int n = 0; n < 5; ++n) {
                for (int byte = 0; byte < 256; ++byte) {
                    const uint8_t  q = static_cast<uint8_t>(byte * kPow3[n]);
                    v[n][byte]       = static_cast<uint8_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                }
            }
        }
    };
    static const Table table{};
    return table.v;
}

MOKSHA_FORCE_INLINE void unpack_q3_sc(const uint8_t scales[12], int8_t out_sc[16]) noexcept {
    for (int j = 0; j < 8; ++j) {
        const uint8_t lo0 = scales[j] & 0x0F;
        const uint8_t lo1 = scales[j] >> 4;
        const uint8_t hi0 = (scales[8 + (j % 4)] >> (2 * (j / 4))) & 3;
        const uint8_t hi1 = (scales[8 + (j % 4)] >> (2 * (j / 4 + 2))) & 3;
        out_sc[j]     = static_cast<int8_t>((lo0 | (hi0 << 4)) - 32);
        out_sc[j + 8] = static_cast<int8_t>((lo1 | (hi1 << 4)) - 32);
    }
}

} // namespace

// ============================================================================
// Demoscene In-Register _mm256_shuffle_epi8 (vpshufb) LUT Kernels
// Decodes 32 non-linear IQ4_NL codebook weights in 1 single clock cycle, and
// vectorizes Q2_K / Q3_K sub-4-bit bitplane unpacking + dot products!
// ============================================================================
MOKSHA_TARGET_AVX2 bool avx2_lut_gemv_rows(GgmlType w_type, const void* w_rows,
                                           const block_q8_K* x_q8k, const block_q8_0* x_q80,
                                           float* y_out, size_t n_rows, size_t k,
                                           uint64_t exact_zero_mask) noexcept {
    const size_t row_bytes = ggml_row_bytes(w_type, k);
    const auto* w_base     = static_cast<const uint8_t*>(w_rows);
    const __m256i ones16   = _mm256_set1_epi16(1);

    if (w_type == GgmlType::IQ4_NL) {
        const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIQ4NL));
        const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
        const size_t nb      = k / 32;

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_iq4_nl*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float d     = fp16_to_fp32(wb[b].d) * fp16_to_fp32(x_q80[b].d);
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
                const __m128i qlo = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
                const __m128i qhi = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
                const __m256i idx = _mm256_set_m128i(qhi, qlo);

                // 1-cycle 32-way parallel codebook lookup via vpshufb!
                const __m256i w_s8 = _mm256_shuffle_epi8(lut256, idx);
                const __m256i x_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));

                // Exact saturation-free s8 * s8 dot product (|kValuesIQ4NL| <= 127, |x_s8| <= 127)
                const __m256i aw  = _mm256_abs_epi8(w_s8);
                const __m256i sx  = _mm256_sign_epi8(x_s8, w_s8);
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
                total += d * static_cast<float>(hsum256_i32(p32));
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::IQ4_XS) {
        const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIQ4NL));
        const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
        const size_t nb      = k / 256;

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_iq4_xs*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d  = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                int32_t isum   = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((wb[b].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                                   (((wb[b].scales_h >> (2 * ib)) & 3) << 4);
                    const int sc = ls - 32;
                    const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs + ib * 16));
                    const __m128i qlo = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
                    const __m128i qhi = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
                    const __m256i idx = _mm256_set_m128i(qhi, qlo);

                    const __m256i w_s8 = _mm256_shuffle_epi8(lut256, idx);
                    const __m256i x_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + ib * 32));
                    const __m256i aw   = _mm256_abs_epi8(w_s8);
                    const __m256i sx   = _mm256_sign_epi8(x_s8, w_s8);
                    const __m256i p32  = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
                    isum += sc * hsum256_i32(p32);
                }
                total += d * static_cast<float>(isum);
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::Q4_1) {
        const __m256i ones8 = _mm256_set1_epi8(1);
        const __m128i lo_mask = _mm_set1_epi8(0x0F);
        const size_t nb     = k / 32;
        size_t r = 0;
        for (; r + 4 <= n_rows; r += 4) {
            const auto* wb0 = reinterpret_cast<const block_q4_1*>(w_base + (r+0)*row_bytes);
            const auto* wb1 = reinterpret_cast<const block_q4_1*>(w_base + (r+1)*row_bytes);
            const auto* wb2 = reinterpret_cast<const block_q4_1*>(w_base + (r+2)*row_bytes);
            const auto* wb3 = reinterpret_cast<const block_q4_1*>(w_base + (r+3)*row_bytes);
            __m128 tot4 = _mm_setzero_ps();
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float dx = fp16_to_fp32(x_q80[b].d);
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                const __m256i xs = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16);
                const int32_t x_sum = hsum256_i32(xs);
                // row 0
                const __m128i q0=_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb0[b].qs));
                const __m256i w0=_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q0,4),lo_mask),_mm_and_si128(q0,lo_mask));
                const int32_t u0=hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(w0,xv),ones16));
                // row 1
                const __m128i q1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb1[b].qs));
                const __m256i w1=_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q1,4),lo_mask),_mm_and_si128(q1,lo_mask));
                const int32_t u1=hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(w1,xv),ones16));
                // row 2
                const __m128i q2=_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb2[b].qs));
                const __m256i w2=_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q2,4),lo_mask),_mm_and_si128(q2,lo_mask));
                const int32_t u2=hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(w2,xv),ones16));
                // row 3
                const __m128i q3=_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb3[b].qs));
                const __m256i w3=_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q3,4),lo_mask),_mm_and_si128(q3,lo_mask));
                const int32_t u3=hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(w3,xv),ones16));

                const float dw0=fp16_to_fp32(wb0[b].d), mw0=fp16_to_fp32(wb0[b].m);
                const float dw1=fp16_to_fp32(wb1[b].d), mw1=fp16_to_fp32(wb1[b].m);
                const float dw2=fp16_to_fp32(wb2[b].d), mw2=fp16_to_fp32(wb2[b].m);
                const float dw3=fp16_to_fp32(wb3[b].d), mw3=fp16_to_fp32(wb3[b].m);
                const __m128 v = _mm_setr_ps(dx*(dw0*(float)u0 + mw0*(float)x_sum), dx*(dw1*(float)u1 + mw1*(float)x_sum), dx*(dw2*(float)u2 + mw2*(float)x_sum), dx*(dw3*(float)u3 + mw3*(float)x_sum));
                tot4 = _mm_add_ps(tot4, v);
            }
            _mm_storeu_ps(y_out + r, tot4);
        }
        for (; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q4_1*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float dw = fp16_to_fp32(wb[b].d), mw = fp16_to_fp32(wb[b].m), dx = fp16_to_fp32(x_q80[b].d);
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
                const __m256i wu  = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q16, 4), lo_mask), _mm_and_si128(q16, lo_mask));
                const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                const int32_t u_dot = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, xv), ones16));
                const int32_t x_sum = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16));
                total += (dw * dx) * (float)u_dot + (mw * dx) * (float)x_sum;
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::Q5_0 || w_type == GgmlType::Q5_1) {
        const __m256i shuf_qh = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
        const __m256i bit_sel = _mm256_setr_epi8(1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
        const __m256i bit16 = _mm256_set1_epi8(0x10);
        const __m256i ones8 = _mm256_set1_epi8(1);
        const __m128i lo4 = _mm_set1_epi8(0x0F);
        const size_t nb = k / 32;
        size_t r = 0;
        for (; r + 4 <= n_rows; r += 4) {
            const uint8_t* wr0 = w_base + (r+0)*row_bytes;
            const uint8_t* wr1 = w_base + (r+1)*row_bytes;
            const uint8_t* wr2 = w_base + (r+2)*row_bytes;
            const uint8_t* wr3 = w_base + (r+3)*row_bytes;
            __m128 tot4 = _mm_setzero_ps();
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                const float dx = fp16_to_fp32(x_q80[b].d);
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                auto row_dot = [&](const uint8_t* wr) MOKSHA_TARGET_AVX2 -> float {
                    float dw=0.0f,mw=0.0f; uint32_t qh_u32=0; const uint8_t* qs_ptr=nullptr;
                    if (w_type == GgmlType::Q5_0) { const auto* wb=reinterpret_cast<const block_q5_0*>(wr)+b; dw=fp16_to_fp32(wb->d); std::memcpy(&qh_u32,wb->qh,sizeof(uint32_t)); qs_ptr=wb->qs; }
                    else { const auto* wb=reinterpret_cast<const block_q5_1*>(wr)+b; dw=fp16_to_fp32(wb->d); mw=fp16_to_fp32(wb->m); std::memcpy(&qh_u32,wb->qh,sizeof(uint32_t)); qs_ptr=wb->qs; }
                    const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_ptr));
                    const __m256i wu4 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q16,4),lo4), _mm_and_si128(q16,lo4));
                    const __m256i hi5 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int32_t)qh_u32), shuf_qh), bit_sel), bit_sel), bit16);
                    const __m256i wu5 = _mm256_or_si256(wu4, hi5);
                    const __m256i ud = _mm256_madd_epi16(_mm256_maddubs_epi16(wu5, xv), ones16);
                    const __m256i xs = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16);
                    if (w_type == GgmlType::Q5_0) return dx*dw*(float)hsum256_i32(_mm256_sub_epi32(ud,_mm256_slli_epi32(xs,4)));
                    return dx*(dw*(float)hsum256_i32(ud) + mw*(float)hsum256_i32(xs));
                };
                const __m128 v = _mm_setr_ps(row_dot(wr0), row_dot(wr1), row_dot(wr2), row_dot(wr3));
                tot4 = _mm_add_ps(tot4, v);
            }
            _mm_storeu_ps(y_out + r, tot4);
        }
        for (; r < n_rows; ++r) {
            const uint8_t* wr = w_base + r * row_bytes;
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                float dw=0.0f,mw=0.0f; uint32_t qh_u32=0; const uint8_t* qs_ptr=nullptr;
                if (w_type == GgmlType::Q5_0) { const auto* wb=reinterpret_cast<const block_q5_0*>(wr)+b; dw=fp16_to_fp32(wb->d); std::memcpy(&qh_u32,wb->qh,sizeof(uint32_t)); qs_ptr=wb->qs; }
                else { const auto* wb=reinterpret_cast<const block_q5_1*>(wr)+b; dw=fp16_to_fp32(wb->d); mw=fp16_to_fp32(wb->m); std::memcpy(&qh_u32,wb->qh,sizeof(uint32_t)); qs_ptr=wb->qs; }
                const float dx = fp16_to_fp32(x_q80[b].d);
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_ptr));
                const __m256i wu4 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q16,4),lo4), _mm_and_si128(q16,lo4));
                const __m256i hi5 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int32_t)qh_u32), shuf_qh), bit_sel), bit_sel), bit16);
                const __m256i wu5 = _mm256_or_si256(wu4, hi5);
                const __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q80[b].qs));
                const __m256i ud = _mm256_madd_epi16(_mm256_maddubs_epi16(wu5, xv), ones16);
                const __m256i xs = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16);
                if (w_type == GgmlType::Q5_0) total += dx*dw*(float)hsum256_i32(_mm256_sub_epi32(ud,_mm256_slli_epi32(xs,4)));
                else total += dx*(dw*(float)hsum256_i32(ud) + mw*(float)hsum256_i32(xs));
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::TQ2_0) {
        const __m256i mask2 = _mm256_set1_epi8(0x03);
        const size_t nb     = k / 256;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_tq2_0*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                int32_t isum = 0;
                for (int chunk = 0; chunk < 2; ++chunk) {
                    const __m256i qp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs + chunk * 32));
                    for (int shift = 0; shift < 4; ++shift) {
                        const int sb0    = chunk * 8 + shift * 2;
                        const __m256i wu = _mm256_and_si256(_mm256_srli_epi16(qp, 2 * shift), mask2);
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + sb0 * 16));
                        const int32_t ud = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, xv), ones16));
                        isum += ud - (x_q8k[b].bsums[sb0] + x_q8k[b].bsums[sb0 + 1]);
                    }
                }
                total += d * static_cast<float>(isum);
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::Q2_K) {
        const __m256i mask2 = _mm256_set1_epi8(0x03);
        const size_t nb     = k / 256;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q2_K*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                __m256i acc_sc = _mm256_setzero_si256();
                int32_t sum_min = 0;

                for (int chunk = 0; chunk < 2; ++chunk) {
                    const __m256i qp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs + chunk * 32));
                    for (int shift = 0; shift < 4; ++shift) {
                        const int sb0 = chunk * 8 + shift * 2 + 0;
                        const int sb1 = chunk * 8 + shift * 2 + 1;
                        const __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(qp, 2 * shift), mask2);
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + sb0 * 16));
                        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w2, xv), ones16);
                        const int sc0 = (wb[b].scales[sb0] & 0x0F);
                        const int sc1 = (wb[b].scales[sb1] & 0x0F);
                        const __m256i sv = _mm256_set_epi32(sc1,sc1,sc1,sc1, sc0,sc0,sc0,sc0);
                        acc_sc = _mm256_add_epi32(acc_sc, _mm256_mullo_epi32(p32, sv));
                        sum_min += (wb[b].scales[sb0] >> 4) * x_q8k[b].bsums[sb0] +
                                   (wb[b].scales[sb1] >> 4) * x_q8k[b].bsums[sb1];
                    }
                }
                total += d * (float)hsum256_i32(acc_sc) - dmin * (float)sum_min;
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::Q3_K) {
        const __m256i mask2 = _mm256_set1_epi8(0x03);
        const __m256i val4  = _mm256_set1_epi8(4);
        const size_t nb     = k / 256;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_q3_K*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                int8_t sc[16];
                unpack_q3_sc(wb[b].scales, sc);
                const __m256i hmv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].hmask));
                __m256i acc = _mm256_setzero_si256();
                int32_t isum_corr = 0;

                for (int chunk = 0; chunk < 2; ++chunk) {
                    const __m256i qp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs + chunk * 32));
                    for (int shift = 0; shift < 4; ++shift) {
                        const int sb0 = chunk * 8 + shift * 2 + 0;
                        const int sb1 = chunk * 8 + shift * 2 + 1;
                        const __m256i hbit = _mm256_set1_epi8(static_cast<char>(1u << (chunk * 4 + shift)));
                        const __m256i hi   = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hmv, hbit), hbit), val4);
                        const __m256i wu3  = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qp, 2 * shift), mask2), hi);
                        const __m256i xv   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8k[b].qs + sb0 * 16));
                        const __m256i p32  = _mm256_madd_epi16(_mm256_maddubs_epi16(wu3, xv), ones16);
                        const int sc0 = sc[sb0];
                        const int sc1 = sc[sb1];
                        const __m256i sv = _mm256_set_epi32(sc1,sc1,sc1,sc1, sc0,sc0,sc0,sc0);
                        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(p32, sv));
                        isum_corr += 4 * (sc0 * (int)x_q8k[b].bsums[sb0] + sc1 * (int)x_q8k[b].bsums[sb1]);
                    }
                }
                total += d * (float)(hsum256_i32(acc) - isum_corr);
            }
            y_out[r] = total;
        }
        return true;
    }

    // ========================================================================
    // Q1_0 / PQ1_0 — 1-bit sign blocks (group 128 / 64).
    //
    // Identity used: weight w = 2b-1 in {-1,+1}, so
    //     dot(w, x) = sum(x) - 2 * sum_{b==0}(x)
    // and sign_epi8(x, mask) with mask = 0x00/0xFF per bit returns exactly
    // -x where the bit is 0 and 0 elsewhere — one op, no ±1 reconstruction
    // (the old path built w_s8 with an extra `or` and a full sign multiply).
    // sum(x) per 32-weight sub-block and the activation scale dx are
    // row-invariant and hoisted out of the row loop.
    //
    // Bit expansion: the 4 sign bytes of a sub-block are broadcast with
    // vbroadcastd and fanned out by one pshufb (shuf_b maps byte i to lanes
    // 8i..8i+7), then AND with bit_sel + cmpeq gives the 0x00/0xFF mask.
    //
    // Why this cannot reach the 30+ GB/s byte ceiling of Q8_0: the harness
    // metric counts packed bytes (0.125 B/weight here), so 30 GB/s would be
    // 240 Gweights/s (~52 weights/cycle). The format is compute-bound: the
    // honest AVX2 limit is ~0.3 ops/weight => ~3-4 GB/s. This rewrite targets
    // that limit.
    // ========================================================================
    if (w_type == GgmlType::Q1_0 || w_type == GgmlType::PQ1_0) {
        const __m256i shuf_b = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
        const __m256i bit_sel = _mm256_setr_epi8(
            1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
            1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
        const __m256i zero8  = _mm256_setzero_si256();
        const __m256i ones8  = _mm256_set1_epi8(1);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const size_t blck   = (w_type == GgmlType::Q1_0) ? 128 : 64;
        const size_t n_sub  = blck / 32;
        const size_t nb     = k / blck;

        // Row-invariant activation side: dx (fp16 scale) and sum(x) per
        // 32-weight sub-block, computed once for all rows.
        std::vector<float>   dxs(nb * n_sub);
        std::vector<int32_t> xsums(nb * n_sub);
        for (size_t b = 0; b < nb; ++b) {
            for (size_t sub = 0; sub < n_sub; ++sub) {
                const block_q8_0& xb = x_q80[b * n_sub + sub];
                dxs[b * n_sub + sub] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(xb.d)));
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                xsums[b * n_sub + sub] =
                    hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16));
            }
        }

        for (size_t r = 0; r < n_rows; ++r) {
            const uint8_t* wr = w_base + r * row_bytes;
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const size_t sb256 = (b * blck) / 256;
                if (sb256 < 64 && ((exact_zero_mask >> sb256) & 1ULL)) continue;
                uint16_t d_bits = 0;
                const uint8_t* qs_base = nullptr;
                if (w_type == GgmlType::Q1_0) {
                    const auto* wb = reinterpret_cast<const block_q1_0*>(wr) + b;
                    d_bits  = wb->d;
                    qs_base = wb->qs;
                } else {
                    const auto* wb = reinterpret_cast<const block_pq1_0*>(wr) + b;
                    d_bits  = wb->d;
                    qs_base = wb->qs;
                }
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_bits)));

                for (size_t sub = 0; sub < n_sub; ++sub) {
                    const block_q8_0& xb = x_q80[b * n_sub + sub];
                    uint32_t raw32;
                    std::memcpy(&raw32, qs_base + sub * 4, 4);
                    // 4 sign bytes -> 32 lanes: byte i at lanes 8i..8i+7.
                    const __m256i rep  = _mm256_shuffle_epi8(
                        _mm256_broadcastd_epi32(_mm_cvtsi32_si128((int)raw32)), shuf_b);
                    // mask = 0xFF where bit == 0.
                    const __m256i mask = _mm256_cmpeq_epi8(_mm256_and_si256(rep, bit_sel), zero8);
                    const __m256i xv   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    // neg = sum_{bit==0}(-x) as i32.
                    const __m256i neg  = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(xv, mask)), ones16);
                    const int32_t nd   = hsum256_i32(neg);
                    // dot = sum(x) - 2*sum_{bit==0}(x) = xsum + 2*nd (nd <= 0).
                    total += (dw * dxs[b * n_sub + sub])
                           * static_cast<float>(xsums[b * n_sub + sub] + 2 * nd);
                }
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::Q2_0 || w_type == GgmlType::PQ2_0) {
        const __m128i m03   = _mm_set1_epi8(0x03);
        const __m256i ones8 = _mm256_set1_epi8(1);
        const size_t blck   = (w_type == GgmlType::PQ2_0) ? 128 : 64;
        const size_t n_sub  = blck / 32;
        const size_t nb     = k / blck;

        for (size_t r = 0; r < n_rows; ++r) {
            const uint8_t* wr = w_base + r * row_bytes;
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                const size_t sb256 = (b * blck) / 256;
                if (sb256 < 64 && ((exact_zero_mask >> sb256) & 1ULL)) continue;
                uint16_t d_bits = 0;
                const uint8_t* qs_base = nullptr;
                if (w_type == GgmlType::PQ2_0) {
                    const auto* wb = reinterpret_cast<const block_pq2_0*>(wr) + b;
                    d_bits  = wb->d;
                    qs_base = wb->qs;
                } else {
                    const auto* wb = reinterpret_cast<const block_q2_0*>(wr) + b;
                    d_bits  = wb->d;
                    qs_base = wb->qs;
                }
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_bits)));

                for (size_t sub = 0; sub < n_sub; ++sub) {
                    const block_q8_0& xb = x_q80[b * n_sub + sub];
                    const float dx       = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(xb.d)));
                    const __m128i q8     = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs_base + sub * 8));
                    const __m128i s0     = _mm_and_si128(q8, m03);
                    const __m128i s1     = _mm_and_si128(_mm_srli_epi16(q8, 2), m03);
                    const __m128i s2     = _mm_and_si128(_mm_srli_epi16(q8, 4), m03);
                    const __m128i s3     = _mm_and_si128(_mm_srli_epi16(q8, 6), m03);
                    const __m128i p01    = _mm_unpacklo_epi8(s0, s1);
                    const __m128i p23    = _mm_unpacklo_epi8(s2, s3);
                    const __m256i wu2    = _mm256_set_m128i(_mm_unpackhi_epi16(p01, p23),
                                                            _mm_unpacklo_epi16(p01, p23));
                    const __m256i xv     = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));

                    const int32_t u_dot = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu2, xv), ones16));
                    const int32_t x_sum = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16));
                    total += (dw * dx) * static_cast<float>(u_dot - x_sum);
                }
            }
            y_out[r] = total;
        }
        return true;
    }

    // ========================================================================
    // TQ1_0 — BitNet's 256-value ternary block, and the only format in the type
    // enum with no vector dot at all. It fell through to ref_scalar, which
    // dequantises all 256 weights to f32 and multiplies them: the exact
    // anti-pattern this file exists to delete, on the format whose dot is the
    // cheapest of any here (one f16 scale, no bias term, no auxiliary sum(x)
    // sidecar, and no multiply in the inner loop).
    //
    // Layout (54 B) — note the 48 base-3 bytes are REUSED across digit groups,
    // which is what makes the block fit in 54 bytes:
    //
    //   qs[0..31]  -> group n, 32 trits each, at n*32          (160 trits)
    //   qs[32..47] -> group n, 16 trits each, at 160 + n*16     ( 80 trits)
    //   qh[0..3]   -> group n<4, 4 trits each, at 240 + n*4     ( 16 trits)
    //
    // x_q8_K supplies 256 int8 values with ONE scale per block, so the whole
    // block reduces to one integer sum and a single multiply — bit-identical to
    // the reference, whose per-element `xi = u - 1` sum is the same integer
    // value computed in a different order (both fit int32: |xi*x| <= 128, and
    // 256 of those is 32768).
    //
    // x is never negated: `maddubs` takes an UNSIGNED first operand, so the 0..2
    // magnitude rides there and subtracting sum(x) applies the -1. That also
    // keeps x = -128 exact, which a sign_epi8 trick cannot.
    // ========================================================================
    if (w_type == GgmlType::TQ1_0) {
        static_assert(sizeof(block_tq1_0) == 54, "TQ1_0 block layout changed");
        static_assert(QK_K == 256, "TQ1_0 grouping assumes 256-value blocks");
        static constexpr uint16_t kPow3[5] = {1, 3, 9, 27, 81};
        const __m256i ones8      = _mm256_set1_epi8(1);
        const uint8_t (*lut)[256] = trit_byte_lut();
        const size_t nb           = k / 256;
        alignas(32) uint8_t u_trits[256];

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_tq1_0*>(w_base + r * row_bytes);
            float total = 0.0f;
            for (size_t b = 0; b < nb; ++b) {
                if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb[b].d)));
                const float dx = x_q8k[b].d;
                const int8_t* xq = x_q8k[b].qs;

                // SIMD base-3 unpack, the same two-step the PTQ1_0 path above
                // uses: widen to 16-bit lanes, multiply by 3^n, mask to a byte,
                // multiply by 3 and take the high half. That is exactly
                // ((uint8_t)(byte*3^n) * 3) >> 8, i.e. the reference magnitude,
                // computed 16 lanes at a time instead of 1.
                {
                    // _mm_cvtepu8_epi16 widens EIGHT bytes to eight i16 lanes, so
                    // the 32 bytes of qs[0..31] need four loads and two packus.
                    const __m128i m_byte = _mm_set1_epi16(0x00FF);
                    const __m128i mul3   = _mm_set1_epi16(3);
                    const __m128i q0 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 0)));
                    const __m128i q1 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 8)));
                    const __m128i q2 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 16)));
                    const __m128i q3 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 24)));
                    const __m128i q4 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 32)));
                    const __m128i q5 = _mm_cvtepu8_epi16(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb[b].qs + 40)));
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
                        const uint8_t g = lut[n][wb[b].qh[0]];
                        const uint8_t h = lut[n][wb[b].qh[1]];
                        const uint8_t i = lut[n][wb[b].qh[2]];
                        const uint8_t j = lut[n][wb[b].qh[3]];
                        u_trits[240 + n * 4 + 0] = g;
                        u_trits[240 + n * 4 + 1] = h;
                        u_trits[240 + n * 4 + 2] = i;
                        u_trits[240 + n * 4 + 3] = j;
                    }
                }

                __m256i acc = _mm256_setzero_si256();
                __m256i xs  = _mm256_setzero_si256();
                for (int c = 0; c < 8; ++c) {
                    const __m256i u = _mm256_load_si256(
                        reinterpret_cast<const __m256i*>(u_trits + c * 32));
                    const __m256i x = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(xq + c * 32));
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), ones16));
                    xs  = _mm256_add_epi32(xs,  _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x), ones16));
                }
                const int32_t isum = hsum256_i32(acc) - hsum256_i32(xs);
                total += (dw * dx) * static_cast<float>(isum);
            }
            y_out[r] = total;
        }
        return true;
    }

    // ========================================================================
    // PTQ1_0 — 128-value base-3 block (PrismML/upstream ternary, group 128).
    //
    // Layout (28 B): qs[0..15] -> stage 1, digit n of byte m = trit n*16+m
    // (80 trits); qs[16..23] -> stage 2, trit 80 + n*8 + m (40 trits); qh[0..1]
    // -> 4 trits each at 120..127 (8 trits); d = trailing FP16 scale. Digit n
    // of a byte is ((byte*3^n) & 0xFF)*3 >> 8 in 0..2, folded here into one
    // mulhi_epu16 against 0x0300; the dot subtracts 1 per trit in the FLOAT
    // domain, so the integer side stays unsigned and feeds `maddubs` directly.
    //
    // The per-chunk activation scales (dx) and quantized sums (xs) depend only
    // on x, never on the row: they are computed ONCE for all blocks before the
    // row loop. (A block-outer/row-inner order was measured 1.47 vs 1.94 GB/s —
    // strided weight access costs more than the hoisted math saves — so the
    // row-streaming order is kept and only the row-invariant work is hoisted.)
    //
    // Overflow: u in 0..2 times int8 x gives |pair| <= 512 in the maddubs i16
    // lanes; the madd to i32 and the per-row float accumulation stay exact.
    // ========================================================================
    if (w_type == GgmlType::PTQ1_0) {
        static_assert(sizeof(block_ptq1_0) == 28, "PTQ1_0 block layout changed");
        static constexpr uint16_t kPow3[5] = {1, 3, 9, 27, 81};
        const __m256i ones8v  = _mm256_set1_epi8(1);
        const __m256i ones16  = _mm256_set1_epi16(1);
        const __m256i m_byte_w = _mm256_set1_epi16(0x00FF);
        const __m256i mul3_hi  = _mm256_set1_epi16(0x0300); // (t*0x300)>>16 == (t*3)>>8 for t <= 255
        const __m128i m_byte   = _mm_set1_epi16(0x00FF);
        const __m128i mul3_hi_s = _mm_set1_epi16(0x0300);
        const uint8_t (*lut)[256] = trit_byte_lut();
        const size_t nb = k / 128;

        // Row-invariant activation side: 4 q8_0 chunks per 128-trit block.
        std::vector<float>   dx4(nb * 4);
        std::vector<int32_t> xs4(nb * 4);
        for (size_t b = 0; b < nb; ++b) {
            for (int j = 0; j < 4; ++j) {
                const block_q8_0& xb = x_q80[b * 4 + j];
                dx4[b * 4 + j] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(xb.d)));
                const __m256i xv = _mm256_loadu_si256((const __m256i*)xb.qs);
                xs4[b * 4 + j] = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8v, xv), ones16));
            }
        }

        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_ptq1_0*>(w_base + r * row_bytes);
            float total = 0.0f;
            alignas(32) uint8_t u0[128], u1[128];
            size_t b = 0;
            auto unpack = [&](size_t blk, uint8_t* u_trits) MOKSHA_TARGET_AVX2 {
                {
                    const __m256i q16w = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)wb[blk].qs));
                    const __m128i q8w  = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(wb[blk].qs + 16)));
                    for (int n = 0; n < 5; ++n) {
                        const __m256i p = _mm256_set1_epi16(static_cast<short>(kPow3[n]));
                        const __m256i mag = _mm256_mulhi_epu16(
                            _mm256_and_si256(_mm256_mullo_epi16(q16w, p), m_byte_w), mul3_hi);
                        _mm_storeu_si128((__m128i*)(u_trits + n * 16),
                            _mm_packus_epi16(_mm256_castsi256_si128(mag), _mm256_extracti128_si256(mag, 1)));
                        const __m128i ps = _mm_set1_epi16(static_cast<short>(kPow3[n]));
                        const __m128i mag2 = _mm_mulhi_epu16(
                            _mm_and_si128(_mm_mullo_epi16(q8w, ps), m_byte), mul3_hi_s);
                        _mm_storel_epi64((__m128i*)(u_trits + 80 + n * 8), _mm_packus_epi16(mag2, mag2));
                    }
                    for (int n = 0; n < 4; ++n) {
                        u_trits[120 + n * 2 + 0] = lut[n][wb[blk].qh[0]];
                        u_trits[120 + n * 2 + 1] = lut[n][wb[blk].qh[1]];
                    }
                }
            };
            auto dot = [&](size_t blk, const uint8_t* u_trits) MOKSHA_TARGET_AVX2 {
                const float dwb = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(wb[blk].d)));
                for (int j = 0; j < 4; ++j) {
                    const __m256i wu = _mm256_load_si256((const __m256i*)(u_trits + j * 32));
                    const __m256i xv = _mm256_loadu_si256((const __m256i*)x_q80[blk * 4 + j].qs);
                    const int32_t dotu = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, xv), ones16));
                    total += dx4[blk * 4 + j] * dwb * static_cast<float>(dotu - xs4[blk * 4 + j]);
                }
            };
            for (; b + 2 <= nb; b += 2) {
                if (!((b / 2) < 64 && ((exact_zero_mask >> (b / 2)) & 1ULL))) unpack(b, u0);
                if (!(((b+1) / 2) < 64 && ((exact_zero_mask >> ((b+1) / 2)) & 1ULL))) unpack(b + 1, u1);
                if (!((b / 2) < 64 && ((exact_zero_mask >> (b / 2)) & 1ULL))) dot(b, u0);
                if (!(((b+1) / 2) < 64 && ((exact_zero_mask >> ((b+1) / 2)) & 1ULL))) dot(b + 1, u1);
            }
            for (; b < nb; ++b) {
                if ((b / 2) < 64 && ((exact_zero_mask >> (b / 2)) & 1ULL)) continue;
                unpack(b, u0); dot(b, u0);
            }
            y_out[r] = total;
        }
        return true;
    }

    if (w_type == GgmlType::IQ2_XXS) {
        if (!x_q8k) return false;
        const size_t nb = k / QK_K;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto* wb = reinterpret_cast<const block_iq2_xxs*>(w_base + r * row_bytes);
            double sumf = 0.0;
            for (size_t i = 0; i < nb; ++i) {
                const block_q8_K* yb = &x_q8k[i];
                const float d = fp16_to_fp32(wb[i].d) * yb->d;
                const uint16_t* q2 = reinterpret_cast<const uint16_t*>(wb[i].qs);
                const int8_t* q8 = yb->qs;
                int32_t bsum = 0;
                for (int ib32 = 0; ib32 < (int)(QK_K/32); ++ib32) {
                    uint32_t aux32[2];
                    std::memcpy(aux32, q2, 2*sizeof(uint32_t));
                    q2 += 4;
                    const uint32_t ls = 2u*(aux32[1] >> 28) + 1u;
                    const uint8_t* aux8p = reinterpret_cast<const uint8_t*>(aux32);
                    // staggered: prefetch/load all 4 groups, then interleave dot ops
                    const uint8_t* g0 = reinterpret_cast<const uint8_t*>(iq2xxs_grid + aux8p[0]);
                    const uint8_t* g1 = reinterpret_cast<const uint8_t*>(iq2xxs_grid + aux8p[1]);
                    const uint8_t* g2 = reinterpret_cast<const uint8_t*>(iq2xxs_grid + aux8p[2]);
                    const uint8_t* g3 = reinterpret_cast<const uint8_t*>(iq2xxs_grid + aux8p[3]);
                    const __m128i sm0 = _mm_loadl_epi64((const __m128i*)k_iq2_sign_mask[ksigns_iq2xs[(aux32[1] >> 0) & 127]]);
                    const __m128i sm1 = _mm_loadl_epi64((const __m128i*)k_iq2_sign_mask[ksigns_iq2xs[(aux32[1] >> 7) & 127]]);
                    const __m128i sm2 = _mm_loadl_epi64((const __m128i*)k_iq2_sign_mask[ksigns_iq2xs[(aux32[1] >> 14) & 127]]);
                    const __m128i sm3 = _mm_loadl_epi64((const __m128i*)k_iq2_sign_mask[ksigns_iq2xs[(aux32[1] >> 21) & 127]]);
                    const __m128i qv0 = _mm_loadl_epi64((const __m128i*)(q8 + 0));
                    const __m128i qv1 = _mm_loadl_epi64((const __m128i*)(q8 + 8));
                    const __m128i qv2 = _mm_loadl_epi64((const __m128i*)(q8 + 16));
                    const __m128i qv3 = _mm_loadl_epi64((const __m128i*)(q8 + 24));
                    const __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_sign_epi8(_mm_loadl_epi64((const __m128i*)g0), sm0)), _mm256_cvtepi8_epi16(qv0));
                    const __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_sign_epi8(_mm_loadl_epi64((const __m128i*)g1), sm1)), _mm256_cvtepi8_epi16(qv1));
                    const __m256i p2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_sign_epi8(_mm_loadl_epi64((const __m128i*)g2), sm2)), _mm256_cvtepi8_epi16(qv2));
                    const __m256i p3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_sign_epi8(_mm_loadl_epi64((const __m128i*)g3), sm3)), _mm256_cvtepi8_epi16(qv3));
                    const __m256i acc = _mm256_add_epi32(_mm256_add_epi32(p0,p1), _mm256_add_epi32(p2,p3));
                    bsum += hsum256_i32(acc) * (int32_t)ls;
                    q8 += 32;
                }
                sumf += (double)d * (double)bsum;
            }
            y_out[r] = (float)(0.125 * sumf);
        }
        return true;
    }

    return false;
}

} // namespace moksha

#endif // __x86_64__ || _M_X64
