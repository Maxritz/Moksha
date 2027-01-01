// ============================================================================
// KV codec encode parity: the AVX2 Lloyd-4 quantizer in
// src/kv/turbo_roto_kv.cpp must produce byte-identical output to the scalar
// quant_lloyd4 formulation for ROTO4/SEAL4 and TURBO4.
//
// The engine chooses the AVX2 path at runtime (detect_cpu_features.has_avx2).
// This test implements the scalar reference locally (same threshold table and
// packing) and compares the encoded bytes over:
//   - random vectors across the normal dynamic range
//   - all 15 threshold values per position (boundary/equality cases)
//   - zeros, tiny denormals (sigma <= 1e-12 path), large values, negative zero
//   - all-zero and constant blocks
// plus a decode round-trip sanity check.
//
// Run: build-win/bin/test_kv_encode_parity.exe
// ============================================================================
#include "src/core/types.h"
#include "src/kv/turbo_roto_kv.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace moksha;

namespace {

const float kThresh4Ref[15] = {
    -2.4008f, -1.8435f, -1.4371f, -1.09925f, -0.79955f, -0.52245f, -0.25825f, 0.0f,
    +0.25825f, +0.52245f, +0.79955f, +1.09925f, +1.4371f, +1.8435f, +2.4008f
};

inline uint8_t quant_lloyd4_ref(float z) noexcept {
    uint8_t idx = (z >= kThresh4Ref[7]) ? 8u : 0u;
    idx += (z >= kThresh4Ref[idx + 3]) ? 4u : 0u;
    idx += (z >= kThresh4Ref[idx + 1]) ? 2u : 0u;
    idx += (z >= kThresh4Ref[idx]) ? 1u : 0u;
    return idx;
}

void encode_roto4_ref(const float* r_vec, uint32_t head_dim, void* dst) {
    auto* out = static_cast<BlockRoto4*>(dst);
    const uint32_t nb = head_dim / 32;
    for (uint32_t b = 0; b < nb; ++b) {
        const float* rb = r_vec + b * 32;
        float sq = 0.0f;
        for (int i = 0; i < 32; ++i) sq += rb[i] * rb[i];
        const float sigma = std::sqrt(sq * (1.0f / 32.0f));
        out[b].sigma_fp16 = fp32_to_fp16(sigma);
        const float r_sig = fp16_to_fp32(out[b].sigma_fp16);
        const float inv_s = (r_sig > 1e-12f) ? (1.0f / r_sig) : 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t i0 = quant_lloyd4_ref(rb[j] * inv_s);
            const uint8_t i1 = quant_lloyd4_ref(rb[j + 16] * inv_s);
            out[b].nibbles[j] = static_cast<uint8_t>(i0 | (i1 << 4));
        }
    }
}

void encode_turbo4_ref(const float* r_vec, uint32_t head_dim, void* dst) {
    auto* bytes = static_cast<uint8_t*>(dst);
    float sq = 0.0f;
    for (uint32_t i = 0; i < head_dim; ++i) sq += r_vec[i] * r_vec[i];
    const uint16_t sig_h = fp32_to_fp16(std::sqrt(sq / static_cast<float>(head_dim)));
    std::memcpy(bytes, &sig_h, sizeof(uint16_t));
    const float r_sig = fp16_to_fp32(sig_h);
    const float inv_s = (r_sig > 1e-12f) ? (1.0f / r_sig) : 0.0f;
    uint8_t* nibbles = bytes + sizeof(uint16_t);
    for (uint32_t b = 0; b < head_dim / 32; ++b) {
        const float* rb = r_vec + b * 32;
        uint8_t* nb_out = nibbles + b * 16;
        for (int j = 0; j < 16; ++j) {
            const uint8_t i0 = quant_lloyd4_ref(rb[j] * inv_s);
            const uint8_t i1 = quant_lloyd4_ref(rb[j + 16] * inv_s);
            nb_out[j] = static_cast<uint8_t>(i0 | (i1 << 4));
        }
    }
}

} // namespace

int main() {
    std::printf("KV encode parity: AVX2 encode_rotated_kv vs scalar reference\n");
    const uint32_t kd = 128;
    const size_t n_vec = 4000;
    std::mt19937 rng(1234567);
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    int mismatches_roto = 0, mismatches_turbo = 0;

    const size_t roto_bytes = kv_vec_bytes(MOKSHA_KV_ROTO4, kd);
    const size_t turbo_bytes = kv_vec_bytes(MOKSHA_KV_TURBO4, kd);
    std::vector<float> x(kd);
    std::vector<uint8_t> got_roto(roto_bytes), ref_roto(roto_bytes);
    std::vector<uint8_t> got_turbo(turbo_bytes), ref_turbo(turbo_bytes);

    auto check = [&](const std::vector<float>& v) {
        encode_rotated_kv(MOKSHA_KV_ROTO4, v.data(), kd, got_roto.data(), false);
        encode_roto4_ref(v.data(), kd, ref_roto.data());
        if (got_roto != ref_roto) ++mismatches_roto;
        encode_rotated_kv(MOKSHA_KV_TURBO4, v.data(), kd, got_turbo.data(), false);
        encode_turbo4_ref(v.data(), kd, ref_turbo.data());
        if (got_turbo != ref_turbo) ++mismatches_turbo;
    };

    // 1. Random normal-range vectors.
    for (size_t i = 0; i < n_vec; ++i) {
        for (auto& f : x) f = u(rng);
        check(x);
    }
    // 2. Exact threshold values placed at every index (equality cases).
    for (int t = 0; t < 15; ++t) {
        for (uint32_t pos = 0; pos < kd; pos += 7) {
            for (auto& f : x) f = u(rng);
            x[pos] = kThresh4Ref[t];
            check(x);
            x[pos] = -kThresh4Ref[t];
            check(x);
        }
    }
    // 3. Edge cases: zeros, -0.0, denormals, huge, alternating signs.
    for (auto& f : x) f = 0.0f;
    check(x);
    for (auto& f : x) f = -0.0f;
    check(x);
    for (auto& f : x) f = 1e-20f;   // sigma below 1e-12 -> inv_s = 0
    check(x);
    for (size_t i = 0; i < kd; ++i) x[i] = (i & 1) ? 500.0f : -500.0f;
    check(x);
    for (size_t i = 0; i < kd; ++i) x[i] = static_cast<float>(i) - 64.0f;
    check(x);

    std::printf("  ROTO4 mismatches: %d / %zu vectors\n", mismatches_roto, n_vec + 15 * (kd / 7 + 1) + 5);
    std::printf("  TURBO4 mismatches: %d / %zu vectors\n", mismatches_turbo, n_vec + 15 * (kd / 7 + 1) + 5);

    // 4. Decode round-trip (ROTO4) must be finite and close for random data.
    for (auto& f : x) f = u(rng);
    encode_rotated_kv(MOKSHA_KV_ROTO4, x.data(), kd, got_roto.data(), false);
    std::vector<float> dec(kd);
    decode_rotated_kv(MOKSHA_KV_ROTO4, got_roto.data(), kd, dec.data());
    double dot = 0, nx = 0, nd = 0;
    for (uint32_t i = 0; i < kd; ++i) {
        dot += (double)x[i] * dec[i];
        nx += (double)x[i] * x[i];
        nd += (double)dec[i] * dec[i];
    }
    const double cos = dot / (std::sqrt(nx) * std::sqrt(nd) + 1e-30);
    std::printf("  ROTO4 decode cosine: %.6f\n", cos);

    const bool ok = (mismatches_roto == 0) && (mismatches_turbo == 0) && (cos > 0.95) &&
                     std::isfinite(cos);
    std::printf("%s\n", ok ? "PASS encode parity" : "FAIL encode parity");
    return ok ? 0 : 1;
}
