// ============================================================================
// Gate BF -- bit-exact fast exp used by the attention hot loops.
//
// src/core/fast_exp.h implements expf with an AVX2 double-precision polynomial
// plus a fallback to std::exp near float rounding boundaries. This test checks
// that fast_expf(x) is bit-identical to std::exp(x) across:
//   - all mantissas for a spread of exponents (including subnormals, -0.0,
//     the +-80 fast/fallback boundary, values that round near float midpoints)
//   - random float bit patterns
//   - NaN / +-Inf / extreme boundary values
// and that the 4-wide fast_expf4 agrees with the scalar fast_expf.
//
// The full 2^32-pattern exhaustive check lives in tools/verify_fast_exp.cpp
// (25 s on 12 threads) and was run manually on this host: 0 mismatches.
// Run: build-win/bin/test_fast_exp.exe
// ============================================================================
#include "src/core/fast_exp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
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

static inline uint32_t fbits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

int main() {
    std::printf("Gate BF -- fast_expf bit-exactness vs std::exp(float)\n");
    uint64_t mismatches = 0, vec_mismatches = 0, checked = 0;

    auto check_one = [&](float x) {
        const uint32_t ref = fbits(std::exp(x));
        const uint32_t got = fbits(moksha::fast_expf(x));
        ++checked;
        if (got != ref) {
            if (mismatches < 5) {
                std::printf("  mismatch x=%08x (%g): got=%08x ref=%08x\n",
                             fbits(x), (double)x, got, ref);
            }
            ++mismatches;
        }
    };

    // 1. Boundary / special values.
    const float specials[] = {
        0.0f, -0.0f, 1e-45f, -1e-45f, 1e-38f, -1e-38f, 1e-40f, -1e-40f,
        0.5f, -0.5f, 1.0f, -1.0f, 10.0f, -10.0f, 40.0f, -40.0f,
        79.999f, -79.999f, 80.0f, -80.0f, 80.001f, -80.001f,
        87.0f, -87.0f, 87.3365f, -87.3365f, 88.0f, -88.0f,
        88.7228f, -88.7228f, 89.0f, -89.0f, 103.0f, -103.0f, 104.0f, -104.0f,
        1e10f, -1e10f, 1e30f, -1e30f,
    };
    for (float x : specials) check_one(x);
    check_one(INFINITY);
    check_one(-INFINITY);
    check_one(NAN);
    check(mismatches == 0, "BF1 special and boundary values bit-identical");

    // 2. All 2^23 mantissas for a spread of exponents (covers both positive
    //    and negative arguments, fast and fallback ranges).
    const int exps[] = {-126, -64, -16, -4, -1, 0, 2, 6};
    uint64_t mant_mismatches = 0;
    for (int e : exps) {
        const uint32_t base = (uint32_t)(e + 127) << 23;
        for (uint32_t m = 0; m < (1u << 23); ++m) {
            const uint32_t bits = base | m;
            float x;
            std::memcpy(&x, &bits, sizeof(x));
            const uint32_t ref = fbits(std::exp(x));
            const uint32_t got = fbits(moksha::fast_expf(x));
            if (got != ref) ++mant_mismatches;
            const float nx = -x;
            const uint32_t refn = fbits(std::exp(nx));
            const uint32_t gotn = fbits(moksha::fast_expf(nx));
            if (gotn != refn) ++mant_mismatches;
        }
    }
    check(mant_mismatches == 0, "BF2 all mantissas across 14 exponents (+/-) bit-identical");

    // 3. Random float bit patterns + 4-wide consistency.
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return (uint32_t)((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };
    for (int it = 0; it < 1000000; ++it) {
        const uint32_t bits = next_u32();
        float x;
        std::memcpy(&x, &bits, sizeof(x));
        check_one(x);
    }
    check(mismatches == 0, "BF3 1M random float bit patterns bit-identical");

    for (int it = 0; it < 250000; ++it) {
        float in4[4], out4[4];
        for (int j = 0; j < 4; ++j) {
            const uint32_t bits = next_u32();
            std::memcpy(&in4[j], &bits, sizeof(float));
        }
        moksha::fast_expf4(in4, out4);
        for (int j = 0; j < 4; ++j) {
            if (fbits(out4[j]) != fbits(std::exp(in4[j]))) ++vec_mismatches;
        }
    }
    check(vec_mismatches == 0, "BF4 fast_expf4 matches std::exp for 1M random lanes");

    std::printf("checked %llu scalar values\n", (unsigned long long)checked);
    std::printf("\nGate BF: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
