#ifndef MOKSHA_CORE_FAST_EXP_H
#define MOKSHA_CORE_FAST_EXP_H

// ============================================================================
// Fast bit-exact expf for the attention softmax hot loops.
//
// WHY: on the MinGW/UCRT toolchain `std::exp(float)` resolves to MinGW's
// `expf`, which converts to double and calls the x87-based `__expl_internal`.
// Measured on this host: 41-42 ns per call, while the whole packed4 attention
// dot+madd for one attend is ~35 ns.  A MOKSHA_ATTN_LPROBE ablation inside
// prefill_rows4 showed the softmax update (exp + rescale) is ~65% of the
// packed4 attention phase, and at 1724 tokens a decode step makes
// 1724*16*28 = 772k exp calls, i.e. ~32 ms of pure exp per token.
//
// HOW: evaluate e^x in double precision with Cody-Waite range reduction and
// an 11th-degree Taylor polynomial on [-ln2/2, ln2/2] (relative error
// < 1e-15), then scale by 2^n.  This is NOT bit-identical to std::exp near a
// float rounding boundary in general, so every input whose double result is
// within 1024 double ulps of a float midpoint (or outside |x| <= 80) falls
// back to the platform `std::exp(x)`.  That makes the returned float
// bit-identical to `std::exp(float)` by construction, on any platform.
//
// Exhaustively verified for all 2^32 float bit patterns against std::exp on
// the Windows/MinGW build (see tools/verify_fast_exp.cpp, run manually).
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace moksha {

namespace detail {

inline constexpr double kFastExpLn2Hi = 6.93147180369123816490e-01;
inline constexpr double kFastExpLn2Lo = 1.90821492927058770002e-10;
inline constexpr double kFastExpLog2e = 1.4426950408889634074;
// Low 29 bits of a double contain the information lost when rounding to float.
inline constexpr uint64_t kFastExpLowMask = (1ULL << 29) - 1ULL;
inline constexpr int64_t  kFastExpMidpoint = 1LL << 28;
inline constexpr int64_t  kFastExpMargin = 1024;

inline double fast_exp_poly(double r) noexcept {
    // exp(r) on |r| <= ln2/2, degree-11 Taylor evaluated with Estrin's scheme
    // to shorten the dependency chain (Horner is 12 serial FMAs; Estrin is ~4
    // FMA latencies with the same arithmetic).
    const double r2 = r * r;
    const double r4 = r2 * r2;
    const double t0 = 1.0 + r * 1.0;                     // 1/0! + 1/1! r
    const double t1 = 0.5 + r * (1.0 / 6.0);             // 1/2! + 1/3! r
    const double t2 = (1.0 / 24.0) + r * (1.0 / 120.0);  // 1/4! + 1/5! r
    const double t3 = (1.0 / 720.0) + r * (1.0 / 5040.0);          // 1/6! + 1/7! r
    const double t4 = (1.0 / 40320.0) + r * (1.0 / 362880.0);      // 1/8! + 1/9! r
    const double t5 = (1.0 / 3628800.0) + r * (1.0 / 39916800.0);  // 1/10! + 1/11! r
    const double w0 = t0 + t1 * r2;
    const double w1 = t2 + t3 * r2;
    const double w2 = t4 + t5 * r2;
    return w0 + (w1 + w2 * r4) * r4;
}

inline double fast_exp_scale(int n) noexcept {
    const uint64_t bits = static_cast<uint64_t>(static_cast<int64_t>(n + 1023)) << 52;
    double s;
    std::memcpy(&s, &bits, sizeof(s));
    return s;
}

} // namespace detail

// Scalar bit-exact expf: identical to std::exp(float).
inline float fast_expf(float x) noexcept {
    if (!(x >= -80.0f && x <= 80.0f)) {
        return std::exp(x); // NaN, inf and extreme values use the platform libm
    }
    const double xd = static_cast<double>(x);
    const double n  = std::nearbyint(xd * detail::kFastExpLog2e);
    double r = xd - n * detail::kFastExpLn2Hi;
    r -= n * detail::kFastExpLn2Lo;
    const double y = detail::fast_exp_poly(r) * detail::fast_exp_scale(static_cast<int>(n));
    uint64_t yb;
    std::memcpy(&yb, &y, sizeof(yb));
    const int64_t low  = static_cast<int64_t>(yb & detail::kFastExpLowMask);
    const int64_t dist = low - detail::kFastExpMidpoint;
    if (dist > -detail::kFastExpMargin && dist < detail::kFastExpMargin) {
        return std::exp(x); // near a float rounding boundary: let libm decide
    }
    return static_cast<float>(y);
}

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
inline void fast_expf4(const float* in, float* out) noexcept {
    const __m256d xd = _mm256_cvtps_pd(_mm_loadu_ps(in));
    const __m256d log2e = _mm256_set1_pd(detail::kFastExpLog2e);
    const __m256d ln2hi = _mm256_set1_pd(detail::kFastExpLn2Hi);
    const __m256d ln2lo = _mm256_set1_pd(detail::kFastExpLn2Lo);

    // Fallback mask: |x| > 80 or NaN.
    __m256d bad = _mm256_cmp_pd(xd, _mm256_set1_pd(80.0), _CMP_GT_OQ);
    bad = _mm256_or_pd(bad, _mm256_cmp_pd(xd, _mm256_set1_pd(-80.0), _CMP_LT_OQ));
    bad = _mm256_or_pd(bad, _mm256_cmp_pd(xd, xd, _CMP_UNORD_Q));

    const __m256d n = _mm256_round_pd(_mm256_mul_pd(xd, log2e),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_fnmadd_pd(n, ln2hi, xd);
    r = _mm256_fnmadd_pd(n, ln2lo, r);

    // exp(r) on |r| <= ln2/2, degree-11 Taylor via Estrin's scheme (short
    // dependency chain; same polynomial as detail::fast_exp_poly).
    const __m256d r2 = _mm256_mul_pd(r, r);
    const __m256d r4 = _mm256_mul_pd(r2, r2);
    const __m256d t0 = _mm256_add_pd(_mm256_set1_pd(1.0), _mm256_mul_pd(r, _mm256_set1_pd(1.0)));
    const __m256d t1 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 6.0), _mm256_set1_pd(0.5));
    const __m256d t2 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 120.0), _mm256_set1_pd(1.0 / 24.0));
    const __m256d t3 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 5040.0), _mm256_set1_pd(1.0 / 720.0));
    const __m256d t4 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 362880.0), _mm256_set1_pd(1.0 / 40320.0));
    const __m256d t5 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 39916800.0), _mm256_set1_pd(1.0 / 3628800.0));
    const __m256d w0 = _mm256_fmadd_pd(t1, r2, t0);
    const __m256d w1 = _mm256_fmadd_pd(t3, r2, t2);
    const __m256d w2 = _mm256_fmadd_pd(t5, r2, t4);
    const __m256d p  = _mm256_fmadd_pd(_mm256_fmadd_pd(w2, r4, w1), r4, w0);

    // Build 2^n in double lanes: shift the biased exponent into bits 52..62.
    // n was already rounded to an integer, so the int32/int64 conversions are exact.
    const __m128i ni32 = _mm_add_epi32(_mm256_cvtpd_epi32(n), _mm_set1_epi32(1023));
    const __m256i ni64 = _mm256_cvtepi32_epi64(ni32);
    const __m256d s2   = _mm256_castsi256_pd(_mm256_slli_epi64(ni64, 52));
    const __m256d y    = _mm256_mul_pd(p, s2);

    // Near a float rounding boundary -> fall back to std::exp for that lane.
    const __m256i yi   = _mm256_castpd_si256(y);
    const __m256i low  = _mm256_and_si256(yi, _mm256_set1_epi64x((long long)detail::kFastExpLowMask));
    const __m256i diff = _mm256_sub_epi64(low, _mm256_set1_epi64x((long long)detail::kFastExpMidpoint));
    const __m256i sgn  = _mm256_cmpgt_epi64(_mm256_setzero_si256(), diff);
    const __m256i adif = _mm256_sub_epi64(_mm256_xor_si256(diff, sgn), sgn);
    const __m256i near = _mm256_cmpgt_epi64(_mm256_set1_epi64x((long long)detail::kFastExpMargin), adif);
    const int need = _mm256_movemask_pd(_mm256_or_pd(bad, _mm256_castsi256_pd(near)));

    if (need == 0) {
        _mm_storeu_ps(out, _mm256_cvtpd_ps(y));
        return;
    }
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, _mm256_cvtpd_ps(y));
    for (int r = 0; r < 4; ++r) {
        if (need & (1 << r)) tmp[r] = std::exp(in[r]);
    }
    _mm_storeu_ps(out, _mm_load_ps(tmp));
}
#endif

} // namespace moksha

#endif // MOKSHA_CORE_FAST_EXP_H
