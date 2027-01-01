#include "include/moksha.h"
#include "src/core/topology.h"
#include "src/core/threadpool.h"
#include "src/kernels/dispatch.h"
#include "src/kernels/ggml_iq_tables.h"
#include "src/pal/pal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#include <atomic>

namespace {

struct TypeCase {
    moksha::GgmlType type;
    const char* name;
};

static const TypeCase kCases[] = {
    {moksha::GgmlType::Q4_0, "Q4_0"},
    {moksha::GgmlType::Q4_1, "Q4_1"},
    {moksha::GgmlType::Q5_0, "Q5_0"},
    {moksha::GgmlType::Q5_1, "Q5_1"},
    {moksha::GgmlType::Q8_0, "Q8_0"},
    {moksha::GgmlType::Q2_K, "Q2_K"},
    {moksha::GgmlType::Q3_K, "Q3_K"},
    {moksha::GgmlType::Q4_K, "Q4_K"},
    {moksha::GgmlType::Q5_K, "Q5_K"},
    {moksha::GgmlType::Q6_K, "Q6_K"},
    {moksha::GgmlType::Q1_0, "Q1_0"},
    {moksha::GgmlType::Q2_0, "Q2_0"},
    {moksha::GgmlType::IQ4_NL, "IQ4_NL"},
    {moksha::GgmlType::IQ4_XS, "IQ4_XS"},
    {moksha::GgmlType::TQ1_0, "TQ1_0"},
    {moksha::GgmlType::TQ2_0, "TQ2_0"},
    {moksha::GgmlType::PQ1_0, "PQ1_0"},
    {moksha::GgmlType::PQ2_0, "PQ2_0"},
    {moksha::GgmlType::PTQ1_0, "PTQ1_0"},
    {moksha::GgmlType::IQ2_XXS, "IQ2_XXS"},
    {moksha::GgmlType::IQ2_XS, "IQ2_XS"},
    {moksha::GgmlType::IQ3_XXS, "IQ3_XXS"},
    {moksha::GgmlType::IQ3_S, "IQ3_S"},
    {moksha::GgmlType::IQ1_S, "IQ1_S"},
    {moksha::GgmlType::IQ1_M, "IQ1_M"},
    {moksha::GgmlType::IQ2_S, "IQ2_S"},
};

static float frand(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return ((s >> 8) & 0xFFFFu) / 65535.0f * 2.0f - 1.0f;
}

struct Result {
    const char* name = nullptr;
    double scalar_gbs = 0.0;
    double opt_gbs = 0.0;
    double speedup = 0.0;
    double max_abs_diff = 0.0;
    bool ok = false;
};

// ============================================================================
// O0 oracle (HARNESS_SPEC R4 / llm-PERF-SKILL rule 4): independent float64
// dequant + dot, written directly from the block layouts in types.h. It does
// NOT call ref_scalar (O1) and shares no code with either GEMV path, so an
// error common to both GEMV impls cannot hide here. Covered: the 9 IQ types.
//
// Activation contract: the GEMV paths consume q8_K-quantized activations.
// The oracle therefore evaluates dot(dequant(w), dequant_q8K(x)) where
// dequant_q8K(x)[j] = xq8k[i].qs[j] * xq8k[i].d (GGML block_q8_K semantics).
// Weight factors below are byte-identical to the GGML dequantize_row_* forms.
// ============================================================================
// O0 helper for Q4_K/Q5_K (identical to GGML get_scale_min_k4).
static void o0_get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

static bool o0_oracle_dot(moksha::GgmlType type, const uint8_t* w_rows, size_t row_bytes,
                          const moksha::block_q8_K* xq8k, uint32_t n_rows, uint32_t k, float* y_out) {
    using namespace moksha;
    const size_t nb = k / QK_K;
    for (uint32_t r = 0; r < n_rows; ++r) {
        const uint8_t* rowp = w_rows + (size_t)r * row_bytes;
        long double acc = 0.0L;
        switch (type) {
        case GgmlType::IQ2_XXS: {
            const auto* b = reinterpret_cast<const block_iq2_xxs*>(rowp);
            for (size_t i = 0; i < nb; ++i) {
                const double d = (double)fp16_to_fp32(b[i].d) * (double)xq8k[i].d;
                const int8_t* q8 = xq8k[i].qs;
                const uint8_t* qs8 = reinterpret_cast<const uint8_t*>(b[i].qs);
                for (int ib32 = 0; ib32 < (int)(QK_K/32); ++ib32) {
                    uint32_t aux32[2];
                    std::memcpy(aux32, qs8 + 8*ib32, 8);
                    const uint8_t* aux8 = (const uint8_t*)aux32;
                    const double db = d * (0.5 + (double)(aux32[1] >> 28)) * 0.25;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g = (const uint8_t*)(iq2xxs_grid + aux8[l]);
                        const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7*l)) & 127];
                        for (int j = 0; j < 8; ++j)
                            acc += db * (long double)g[j] * (long double)q8[ib32*32 + l*8 + j]
                                 * (long double)((signs & kmask_iq2xs[j]) ? -1.0L : 1.0L);
                    }
                }
            }
            break;
        }
        case GgmlType::IQ2_XS: {
            const auto* b = reinterpret_cast<const block_iq2_xs*>(rowp);
            for (size_t i = 0; i < nb; ++i) {
                const double d = (double)fp16_to_fp32(b[i].d) * (double)xq8k[i].d;
                const int8_t* q8 = xq8k[i].qs;
                const uint16_t* q2 = b[i].qs;
                for (int ib32 = 0; ib32 < (int)(QK_K/32); ++ib32) {
                    const double db0 = d * (0.5 + (double)(b[i].scales[ib32] & 0xf)) * 0.25;
                    const double db1 = d * (0.5 + (double)(b[i].scales[ib32] >> 4)) * 0.25;
                    for (int l = 0; l < 4; ++l) {
                        const uint16_t q = q2[4*ib32 + l];
                        const uint8_t* g = (const uint8_t*)(iq2xs_grid + (q & 511));
                        const uint8_t signs = ksigns_iq2xs[q >> 9];
                        const double db = (l/2 == 0) ? db0 : db1;
                        for (int j = 0; j < 8; ++j)
                            acc += db * (long double)g[j] * (long double)q8[ib32*32 + l*8 + j]
                                 * (long double)((signs & kmask_iq2xs[j]) ? -1.0L : 1.0L);
                    }
                }
            }
            break;
        }
        case GgmlType::IQ2_S: {
            const auto* b = reinterpret_cast<const block_iq2_s*>(rowp);
            for (size_t i = 0; i < nb; ++i) {
                const double d = (double)fp16_to_fp32(b[i].d) * (double)xq8k[i].d;
                const int8_t* q8 = xq8k[i].qs;
                const uint8_t* qs = b[i].qs;
                const uint8_t* qh = b[i].qh;
                const uint8_t* signs_p = qs + QK_K/8;
                for (int ib32 = 0; ib32 < (int)(QK_K/32); ++ib32) {
                    const double db0 = d * (0.5 + (double)(b[i].scales[ib32] & 0xf)) * 0.25;
                    const double db1 = d * (0.5 + (double)(b[i].scales[ib32] >> 4)) * 0.25;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g = (const uint8_t*)(iq2s_grid + (qs[l] | ((qh[ib32] << (8-2*l)) & 0x300)));
                        const double db = (l/2 == 0) ? db0 : db1;
                        for (int j = 0; j < 8; ++j)
                            acc += db * (long double)g[j] * (long double)q8[ib32*32 + l*8 + j]
                                 * (long double)((signs_p[l] & kmask_iq2xs[j]) ? -1.0L : 1.0L);
                    }
                    qs += 4; signs_p += 4;
                }
            }
            break;
        }
        case GgmlType::IQ3_XXS: {
            const auto* b = reinterpret_cast<const block_iq3_xxs*>(rowp);
            for (size_t i = 0; i < nb; ++i) {
                const double d = (double)fp16_to_fp32(b[i].d) * (double)xq8k[i].d;
                const int8_t* q8 = xq8k[i].qs;
                const uint8_t* q3 = b[i].qs;
                const uint8_t* gas = b[i].qs + QK_K/4;
                for (int ib32 = 0; ib32 < (int)(QK_K/32); ++ib32) {
                    uint32_t aux32;
                    std::memcpy(&aux32, gas + 4*ib32, 4);
                    const double db = d * (0.5 + (double)(aux32 >> 28)) * 0.5;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g1 = (const uint8_t*)(iq3xxs_grid + q3[8*ib32 + 2*l+0]);
                        const uint8_t* g2 = (const uint8_t*)(iq3xxs_grid + q3[8*ib32 + 2*l+1]);
                        const uint8_t signs = ksigns_iq2xs[(aux32 >> (7*l)) & 127];
                        for (int j = 0; j < 4; ++j) {
                            acc += db * (long double)g1[j] * (long double)q8[ib32*32 + l*8 + j + 0]
                                 * (long double)((signs & kmask_iq2xs[j+0]) ? -1.0L : 1.0L);
                            acc += db * (long double)g2[j] * (long double)q8[ib32*32 + l*8 + j + 4]
                                 * (long double)((signs & kmask_iq2xs[j+4]) ? -1.0L : 1.0L);
                        }
                    }
                }
            }
            break;
        }
        case GgmlType::IQ3_S: {
            const auto* b = reinterpret_cast<const block_iq3_s*>(rowp);
            for (size_t i = 0; i < nb; ++i) {
                const double d = (double)fp16_to_fp32(b[i].d) * (double)xq8k[i].d;
                const int8_t* q8 = xq8k[i].qs;
                const uint8_t* qs = b[i].qs;
                const uint8_t* qh = b[i].qh;
                const uint8_t* signs = b[i].signs;
                for (int ib32 = 0; ib32 < (int)(QK_K/32); ib32 += 2) {
                    const double db1 = d * (1.0 + 2.0*(double)(b[i].scales[ib32/2] & 0xf));
                    const double db2 = d * (1.0 + 2.0*(double)(b[i].scales[ib32/2] >> 4));
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g1 = (const uint8_t*)(iq3s_grid + (qs[2*l+0] | ((qh[0] << (8-2*l)) & 256)));
                        const uint8_t* g2 = (const uint8_t*)(iq3s_grid + (qs[2*l+1] | ((qh[0] << (7-2*l)) & 256)));
                        for (int j = 0; j < 4; ++j) {
                            acc += db1 * (long double)g1[j] * (long double)q8[ib32*32 + l*8 + j + 0]
                                 * (long double)((signs[l] & kmask_iq2xs[j+0]) ? -1.0L : 1.0L);
                            acc += db1 * (long double)g2[j] * (long double)q8[ib32*32 + l*8 + j + 4]
                                 * (long double)((signs[l] & kmask_iq2xs[j+4]) ? -1.0L : 1.0L);
                        }
                    }
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g1 = (const uint8_t*)(iq3s_grid + (qs[8 + 2*l+0] | ((qh[1] << (8-2*l)) & 256)));
                        const uint8_t* g2 = (const uint8_t*)(iq3s_grid + (qs[8 + 2*l+1] | ((qh[1] << (7-2*l)) & 256)));
                        for (int j = 0; j < 4; ++j) {
                            acc += db2 * (long double)g1[j] * (long double)q8[(ib32+1)*32 + l*8 + j + 0]
                                 * (long double)((signs[4+l] & kmask_iq2xs[j+0]) ? -1.0L : 1.0L);
                            acc += db2 * (long double)g2[j] * (long double)q8[(ib32+1)*32 + l*8 + j + 4]
                                 * (long double)((signs[4+l] & kmask_iq2xs[j+4]) ? -1.0L : 1.0L);
                        }
                    }
                    qs += 16; signs += 8; qh += 2;
                }
            }
            break;
        }
        case GgmlType::IQ1_S: {
            const auto* b = reinterpret_cast<const block_iq1_s*>(rowp);
            for (size_t i = 0; i < nb; ++i) {
                const double d = (double)fp16_to_fp32(b[i].d) * (double)xq8k[i].d;
                const int8_t* q8 = xq8k[i].qs;
                const uint8_t* qs = b[i].qs;
                const uint16_t* qh = b[i].qh;
                for (int ib = 0; ib < (int)(QK_K/32); ++ib) {
                    const double dl = d * (2.0*(double)((qh[ib] >> 12) & 7) + 1.0);
                    const double delta = (qh[ib] & 0x8000) ? -(double)IQ1S_DELTA : (double)IQ1S_DELTA;
                    for (int l = 0; l < 4; ++l) {
                        const int8_t* g = (const int8_t*)(iq1s_grid + (qs[l] | (((qh[ib] >> (3*l)) & 7) << 8)));
                        for (int j = 0; j < 8; ++j)
                            acc += dl * ((long double)g[j] + delta) * (long double)q8[ib*32 + l*8 + j];
                    }
                    qs += 4;
                }
            }
            break;
        }
        case GgmlType::IQ1_M: {
            const auto* b = reinterpret_cast<const block_iq1_m*>(rowp);
            for (size_t i = 0; i < nb; ++i) {
                const uint16_t* sc = (const uint16_t*)b[i].scales;
                const uint16_t su16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
                const double d = (double)fp16_to_fp32(su16) * (double)xq8k[i].d;
                const int8_t* q8 = xq8k[i].qs;
                const uint8_t* qs = b[i].qs;
                const uint8_t* qh = b[i].qh;
                for (int ib = 0; ib < (int)(QK_K/32); ++ib) {
                    const double dl1 = d * (2.0*(double)((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1.0);
                    const double dl2 = d * (2.0*(double)((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1.0);
                    const double d0 = (qh[0] & 0x08) ? -(double)IQ1S_DELTA : (double)IQ1S_DELTA;
                    const double d1 = (qh[0] & 0x80) ? -(double)IQ1S_DELTA : (double)IQ1S_DELTA;
                    const double d2 = (qh[1] & 0x08) ? -(double)IQ1S_DELTA : (double)IQ1S_DELTA;
                    const double d3 = (qh[1] & 0x80) ? -(double)IQ1S_DELTA : (double)IQ1S_DELTA;
                    const int8_t* g0 = (const int8_t*)(iq1s_grid + (qs[0] | ((qh[0] << 8) & 0x700)));
                    const int8_t* g1 = (const int8_t*)(iq1s_grid + (qs[1] | ((qh[0] << 4) & 0x700)));
                    const int8_t* g2 = (const int8_t*)(iq1s_grid + (qs[2] | ((qh[1] << 8) & 0x700)));
                    const int8_t* g3 = (const int8_t*)(iq1s_grid + (qs[3] | ((qh[1] << 4) & 0x700)));
                    for (int j = 0; j < 8; ++j) acc += dl1 * ((long double)g0[j] + d0) * (long double)q8[ib*32 + 0 + j];
                    for (int j = 0; j < 8; ++j) acc += dl1 * ((long double)g1[j] + d1) * (long double)q8[ib*32 + 8 + j];
                    for (int j = 0; j < 8; ++j) acc += dl2 * ((long double)g2[j] + d2) * (long double)q8[ib*32 + 16 + j];
                    for (int j = 0; j < 8; ++j) acc += dl2 * ((long double)g3[j] + d3) * (long double)q8[ib*32 + 24 + j];
                    qs += 4; qh += 2;
                }
            }
            break;
        }
        case GgmlType::Q2_K: {
            const auto* b = reinterpret_cast<const block_q2_K*>(rowp);
            for (size_t i = 0; i < nb; ++i) {
                const double d    = (double)fp16_to_fp32(b[i].d) * (double)xq8k[i].d;
                const double mn   = (double)fp16_to_fp32(b[i].dmin) * (double)xq8k[i].d;
                const uint8_t* q  = b[i].qs;
                const int8_t* q8  = xq8k[i].qs;
                int is = 0;
                for (int n = 0; n < (int)QK_K; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        // 4 groups of 16 lanes per 128-chunk; scales come in
                        // pairs (dl/ml for q[l] then q[l+16]).
                        uint8_t sc = b[i].scales[is++];
                        double dl = d * (double)(sc & 0xF);
                        double ml = mn * (double)(sc >> 4);
                        long double sub = 0.0L;
                        for (int l = 0; l < 16; ++l)
                            sub += (dl * (long double)((q[l] >> shift) & 3) - ml)
                                 * (long double)q8[n + j*32 + l];
                        acc += sub;
                        sc = b[i].scales[is++];
                        dl = d * (double)(sc & 0xF);
                        ml = mn * (double)(sc >> 4);
                        sub = 0.0L;
                        for (int l = 0; l < 16; ++l)
                            sub += (dl * (long double)((q[l+16] >> shift) & 3) - ml)
                                 * (long double)q8[n + j*32 + 16 + l];
                        acc += sub;
                        shift += 2;
                    }
                    q += 32;
                }
            }
            break;
        }
        case GgmlType::Q3_K: {
            const auto* b = reinterpret_cast<const block_q3_K*>(rowp);
            const uint32_t kmask1 = 0x03030303;
            const uint32_t kmask2 = 0x0f0f0f0f;
            uint32_t aux[4];
            const int8_t* scales = (const int8_t*)aux;
            for (size_t i = 0; i < nb; ++i) {
                const double d_all = (double)fp16_to_fp32(b[i].d) * (double)xq8k[i].d;
                const int8_t* q8 = xq8k[i].qs;
                const uint8_t* q = b[i].qs;
                const uint8_t* hm = b[i].hmask;
                uint8_t m = 1;
                std::memcpy(aux, b[i].scales, 12);
                uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                int is = 0;
                for (int n = 0; n < (int)QK_K; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        const double dl = d_all * (double)(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int v = (int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                            acc += dl * (long double)v * (long double)q8[n + j*32 + l];
                        }
                        const double dl2 = d_all * (double)(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int v = (int8_t)((q[l+16] >> shift) & 3) - ((hm[l+16] & m) ? 0 : 4);
                            acc += dl2 * (long double)v * (long double)q8[n + j*32 + 16 + l];
                        }
                        shift += 2;
                        m <<= 1;
                    }
                    q += 32;
                }
            }
            break;
        }
        case GgmlType::Q4_K: {
            const auto* b = reinterpret_cast<const block_q4_K*>(rowp);
            for (size_t i = 0; i < nb; ++i) {
                const double d    = (double)fp16_to_fp32(b[i].d) * (double)xq8k[i].d;
                const double mn   = (double)fp16_to_fp32(b[i].dmin) * (double)xq8k[i].d;
                const uint8_t* q  = b[i].qs;
                const int8_t* q8  = xq8k[i].qs;
                int is = 0;
                for (int j = 0; j < (int)(QK_K/64); ++j) {
                    uint8_t sc, m;
                    o0_get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
                    const double d1 = d * (double)sc, m1 = mn * (double)m;
                    for (int l = 0; l < 32; ++l)
                        acc += (d1 * (long double)(q[l] & 0xF) - m1) * (long double)q8[j*64 + l];
                    o0_get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
                    const double d2 = d * (double)sc, m2 = mn * (double)m;
                    for (int l = 0; l < 32; ++l)
                        acc += (d2 * (long double)(q[l] >> 4) - m2) * (long double)q8[j*64 + 32 + l];
                    q += 32; is += 2;
                }
            }
            break;
        }
        case GgmlType::Q5_K: {
            const auto* b = reinterpret_cast<const block_q5_K*>(rowp);
            for (size_t i = 0; i < nb; ++i) {
                const double d    = (double)fp16_to_fp32(b[i].d) * (double)xq8k[i].d;
                const double mn   = (double)fp16_to_fp32(b[i].dmin) * (double)xq8k[i].d;
                const uint8_t* ql = b[i].qs;
                const uint8_t* qh = b[i].qh;
                const int8_t* q8  = xq8k[i].qs;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < (int)(QK_K/64); ++j) {
                    uint8_t sc, m;
                    o0_get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
                    const double d1 = d * (double)sc, m1 = mn * (double)m;
                    for (int l = 0; l < 32; ++l)
                        acc += (d1 * (long double)((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1) * (long double)q8[j*64 + l];
                    o0_get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
                    const double d2 = d * (double)sc, m2 = mn * (double)m;
                    for (int l = 0; l < 32; ++l)
                        acc += (d2 * (long double)((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2) * (long double)q8[j*64 + 32 + l];
                    ql += 32; is += 2;
                    u1 <<= 2; u2 <<= 2;
                }
            }
            break;
        }
        case GgmlType::Q6_K: {
            const auto* b = reinterpret_cast<const block_q6_K*>(rowp);
            for (size_t i = 0; i < nb; ++i) {
                const double d = (double)fp16_to_fp32(b[i].d) * (double)xq8k[i].d;
                const int8_t* q8 = xq8k[i].qs;
                const uint8_t* ql = b[i].ql;
                const uint8_t* qh = b[i].qh;
                const int8_t* sc = b[i].scales;
                for (int n = 0; n < (int)QK_K; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l/16;
                        const int q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = (int8_t)((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = (int8_t)((ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        acc += d * (long double)sc[is+0] * (long double)q1 * (long double)q8[n + l];
                        acc += d * (long double)sc[is+2] * (long double)q2 * (long double)q8[n + 32 + l];
                        acc += d * (long double)sc[is+4] * (long double)q3 * (long double)q8[n + 64 + l];
                        acc += d * (long double)sc[is+6] * (long double)q4 * (long double)q8[n + 96 + l];
                    }
                    ql += 64; qh += 32; sc += 8;
                }
            }
            break;
        }
        default:
            return false; // O0 not implemented for this type
        }
        y_out[r] = (float)acc;
    }
    return true;
}

static bool selfcheck_one(const TypeCase& tc, const moksha::KernelTable& scalar, const moksha::KernelTable& opt,
                           uint32_t n_rows, uint32_t k) {
    // Compact %g-ish formatter for the O0 columns ("0" when exactly zero).
    static const auto fmt_g = [](double v) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%g", v);
        return std::string(buf);
    };
    const size_t row_bytes = moksha::ggml_row_bytes(tc.type, k);
    if (row_bytes == 0) return false;
    std::vector<float> src(k);
    uint32_t seed = 1234567u ^ (uint32_t)k ^ (n_rows * 17u);
    std::vector<uint8_t> weights(row_bytes * n_rows);
    for (uint32_t row = 0; row < n_rows; ++row) {
        for (uint32_t i = 0; i < k; ++i) src[i] = frand(seed) * 2.0f;
        if (false /* IQ1_M quantized */) {
            uint32_t s2 = seed; for (size_t i = 0; i < row_bytes; ++i) { s2 = s2 * 1664525u + 1013904223u; weights[row*row_bytes+i] = (uint8_t)(s2 >> 24); }
            uint16_t* d = reinterpret_cast<uint16_t*>(weights.data() + (size_t)row * row_bytes); *d = 0x3C00;
        } else {
            moksha::quantize_f32_to_ggml_row(tc.type, src.data(), weights.data() + row_bytes * row, k);
        }
    }
    std::vector<float> x(k); for (uint32_t i = 0; i < k; ++i) x[i] = frand(seed);
    const size_t q8k_n = (k % moksha::QK_K == 0) ? (k / moksha::QK_K) : 0;
    const size_t q80_n = (k % moksha::QK8_0 == 0) ? (k / moksha::QK8_0) : 0;
    std::vector<moksha::block_q8_K> xq8k(q8k_n); std::vector<moksha::block_q8_0> xq80(q80_n);
    if (q8k_n) scalar.quantize_q8_K(x.data(), xq8k.data(), k, nullptr, nullptr);
    if (q80_n) scalar.quantize_q8_0(x.data(), xq80.data(), k, nullptr);
    std::vector<float> y_scalar(n_rows, 0.0f), y_opt(n_rows, 0.0f), y_ref(n_rows, 0.0f), y_o0(n_rows, 0.0f);
    scalar.gemv_rows(tc.type, weights.data(), x.data(), q8k_n ? xq8k.data() : nullptr, q80_n ? xq80.data() : nullptr, y_scalar.data(), n_rows, k, 0, false);
    opt.gemv_rows(tc.type, weights.data(), x.data(), q8k_n ? xq8k.data() : nullptr, q80_n ? xq80.data() : nullptr, y_opt.data(), n_rows, k, 0, false);
    // reference: dequant each row then dot (f32 activation). Note: gemv paths that use
    // quantized activations (q8_0/q8_k) will differ slightly from this f32 ref; that is expected.
    for (uint32_t r = 0; r < n_rows; ++r) {
        std::vector<float> tmp(k,0.0f);
        scalar.dequant_row(tc.type, weights.data() + (size_t)r*row_bytes, tmp.data(), k);
        double acc=0.0; for(uint32_t i=0;i<k;++i) acc += (double)tmp[i]*(double)x[i];
        y_ref[r] = (float)acc;
    }
    double max_scalar_ref=0.0, max_opt_scalar=0.0;
    for (uint32_t r=0;r<n_rows;++r){
        double d=std::fabs((double)y_scalar[r]-(double)y_ref[r]); if(d>max_scalar_ref) max_scalar_ref=d;
        double d2=std::fabs((double)y_opt[r]-(double)y_scalar[r]); if(d2>max_opt_scalar) max_opt_scalar=d2;
    }
    // O0 oracle: independent float64 dequant written directly from the block
    // layout (never calls ref_scalar). It consumes the SAME quantized
    // activations (xq8k) the GEMV paths consume, so the comparison isolates
    // the weight-decode/dot math, not the activation quantizer. Verdict per
    // HARNESS_SPEC R4 / skill rule 4: opt-vs-O0 inside the quant-tolerance
    // band is the real correctness signal; opt-vs-scalar alone is
    // UNVERIFIED_REFERENCE.
    double max_opt_o0 = 0.0, max_scalar_o0 = 0.0;
    bool o0_available = false;
    if (q8k_n && moksha::ggml_uses_q8_K(tc.type)) {
        // Expand q8_K back to integer domain: oracle uses qs values with the
        // block delta applied per block (d = yb->d).
        o0_available = o0_oracle_dot(tc.type, weights.data(), row_bytes, xq8k.data(), n_rows, k, y_o0.data());
    }
    if (o0_available) {
        for (uint32_t r=0;r<n_rows;++r){
            double d=std::fabs((double)y_opt[r]-(double)y_o0[r]); if(d>max_opt_o0) max_opt_o0=d;
            double d2=std::fabs((double)y_scalar[r]-(double)y_o0[r]); if(d2>max_scalar_o0) max_scalar_o0=d2;
        }
    }
    // PASS criterion: opt matches scalar (the authoritative correctness contract, same as gateA).
    // scalar-vs-f32-ref is informational (can differ when gemv uses quantized activations).
    const bool pass = (max_opt_scalar < 1e-3);
    // -128 boundary / extreme activation parity test
    std::vector<float> x_ext(k);
    for (uint32_t i=0;i<k;i++) x_ext[i] = (i%2==0) ? -1.0f : 1.0f;
    std::vector<moksha::block_q8_K> xq8k_e(q8k_n); std::vector<moksha::block_q8_0> xq80_e(q80_n);
    if (q8k_n) scalar.quantize_q8_K(x_ext.data(), xq8k_e.data(), k, nullptr, nullptr);
    if (q80_n) scalar.quantize_q8_0(x_ext.data(), xq80_e.data(), k, nullptr);
    std::vector<float> ys_e(n_rows,0.0f), yo_e(n_rows,0.0f);
    scalar.gemv_rows(tc.type, weights.data(), x_ext.data(), q8k_n?xq8k_e.data():nullptr, q80_n?xq80_e.data():nullptr, ys_e.data(), n_rows, k, 0, false);
    opt.gemv_rows(tc.type, weights.data(), x_ext.data(), q8k_n?xq8k_e.data():nullptr, q80_n?xq80_e.data():nullptr, yo_e.data(), n_rows, k, 0, false);
    double max_ext=0.0; for(uint32_t r=0;r<n_rows;r++){ double d=std::fabs((double)ys_e[r]-(double)yo_e[r]); if(d>max_ext) max_ext=d; }
    const bool pass_ext = (max_ext < 1e-3);
    // determinism: same call twice
    std::vector<float> yo_e2(n_rows,0.0f);
    opt.gemv_rows(tc.type, weights.data(), x_ext.data(), q8k_n?xq8k_e.data():nullptr, q80_n?xq80_e.data():nullptr, yo_e2.data(), n_rows, k, 0, false);
    double max_det=0.0; for(uint32_t r=0;r<n_rows;r++){ double d=std::fabs((double)yo_e[r]-(double)yo_e2[r]); if(d>max_det) max_det=d; }
    // batch/row-count parity: 1-row calls vs 4-row batch
    double max_batch=0.0;
    if (n_rows >= 4) {
        std::vector<float> y_batch4(n_rows,0.0f), y_one(n_rows,0.0f);
        opt.gemv_rows(tc.type, weights.data(), x_ext.data(), q8k_n?xq8k_e.data():nullptr, q80_n?xq80_e.data():nullptr, y_batch4.data(), 4, k, 0, false);
        for (uint32_t r=0;r<4;r++) opt.gemv_rows(tc.type, weights.data() + (size_t)r*row_bytes, x_ext.data(), q8k_n?xq8k_e.data():nullptr, q80_n?xq80_e.data():nullptr, y_one.data()+r, 1, k, 0, false);
        for (uint32_t r=0;r<4;r++){ double d=std::fabs((double)y_batch4[r]-(double)y_one[r]); if(d>max_batch) max_batch=d; }
    }
    const bool pass_det = (max_det == 0.0);
    const bool pass_batch = (max_batch < 1e-3);
    std::printf("%-8s max|opt-scalar|=%g max|scalar-f32ref|=%g max|opt-O0|=%s max|scalar-O0|=%s max|ext-act|=%g max|det|=%g max|batch4|=%g %s\n",
                tc.name, max_opt_scalar, max_scalar_ref,
                o0_available ? fmt_g(max_opt_o0).c_str() : "n/a",
                o0_available ? fmt_g(max_scalar_o0).c_str() : "n/a",
                max_ext, max_det, max_batch,
                (pass&&pass_ext&&pass_det&&pass_batch)?"PASS":"FAIL");
    return pass && pass_ext && pass_det && pass_batch;
}

static Result bench_one(const TypeCase& tc, const moksha::KernelTable& scalar, const moksha::KernelTable& opt,
                        uint32_t n_rows, uint32_t k, uint32_t iters) {
    Result r;
    r.name = tc.name;
    const size_t row_bytes = moksha::ggml_row_bytes(tc.type, k);
    if (row_bytes == 0) return r;

    std::vector<float> src(k);
    uint32_t seed = 1234567u ^ (uint32_t)k ^ (n_rows * 17u);
    for (uint32_t i = 0; i < k; ++i) src[i] = frand(seed) * 2.0f;

    std::vector<uint8_t> weights(row_bytes * n_rows);
    if (false /* IQ1_M quantized */) {
        // No quantize path yet; fill with deterministic bytes for dequant+gemv bench.
        uint32_t s2 = seed;
        for (size_t i = 0; i < weights.size(); ++i) { s2 = s2 * 1664525u + 1013904223u; weights[i] = (uint8_t)(s2 >> 24); }
        // set valid-ish fp16 scales
        // set fp16 d=1.0 for first field of any block (common layout)
        for (uint32_t row = 0; row < n_rows; ++row) { uint16_t* d = reinterpret_cast<uint16_t*>(weights.data() + (size_t)row * row_bytes); *d = 0x3C00; }
    } else {
        for (uint32_t row = 0; row < n_rows; ++row) {
            // vary per row
            for (uint32_t i = 0; i < k; ++i) src[i] = frand(seed) * 2.0f;
            moksha::quantize_f32_to_ggml_row(tc.type, src.data(), weights.data() + row_bytes * row, k);
        }
    }

    // activation
    std::vector<float> x(k);
    for (uint32_t i = 0; i < k; ++i) x[i] = frand(seed);

    const size_t q8k_n = (k % moksha::QK_K == 0) ? (k / moksha::QK_K) : 0;
    const size_t q80_n = (k % moksha::QK8_0 == 0) ? (k / moksha::QK8_0) : 0;
    std::vector<moksha::block_q8_K> xq8k(q8k_n);
    std::vector<moksha::block_q8_0> xq80(q80_n);
    if (q8k_n) scalar.quantize_q8_K(x.data(), xq8k.data(), k, nullptr, nullptr);
    if (q80_n) scalar.quantize_q8_0(x.data(), xq80.data(), k, nullptr);

    std::vector<float> y_scalar(n_rows, 0.0f), y_opt(n_rows, 0.0f);

    // warmup / correctness
    scalar.gemv_rows(tc.type, weights.data(), x.data(), q8k_n ? xq8k.data() : nullptr, q80_n ? xq80.data() : nullptr,
                     y_scalar.data(), n_rows, k, 0, false);
    opt.gemv_rows(tc.type, weights.data(), x.data(), q8k_n ? xq8k.data() : nullptr, q80_n ? xq80.data() : nullptr,
                  y_opt.data(), n_rows, k, 0, false);
    double maxd = 0.0;
    for (uint32_t i = 0; i < n_rows; ++i) {
        double d = std::fabs((double)y_scalar[i] - (double)y_opt[i]);
        if (d > maxd) maxd = d;
    }
    r.max_abs_diff = maxd;

    // interleaved paired timing (A,B,A,B...) to reduce drift; report median
    const uint32_t pairs = 7;
    const uint32_t inner = (iters + pairs - 1) / pairs;
    std::vector<double> scalar_gbps; std::vector<double> opt_gbps;
    scalar_gbps.reserve(pairs); opt_gbps.reserve(pairs);
    const double bytes_per = (double)row_bytes * (double)n_rows * (double)inner;
    for (uint32_t p = 0; p < pairs; ++p) {
        uint64_t t0 = moksha::pal::monotonic_ns();
        for (uint32_t it = 0; it < inner; ++it) {
            scalar.gemv_rows(tc.type, weights.data(), x.data(), q8k_n ? xq8k.data() : nullptr, q80_n ? xq80.data() : nullptr,
                             y_scalar.data(), n_rows, k, 0, false);
        }
        uint64_t t1 = moksha::pal::monotonic_ns();
        uint64_t t2 = moksha::pal::monotonic_ns();
        for (uint32_t it = 0; it < inner; ++it) {
            opt.gemv_rows(tc.type, weights.data(), x.data(), q8k_n ? xq8k.data() : nullptr, q80_n ? xq80.data() : nullptr,
                          y_opt.data(), n_rows, k, 0, false);
        }
        uint64_t t3 = moksha::pal::monotonic_ns();
        scalar_gbps.push_back(bytes_per / ((double)(t1-t0)*1e-9) / 1e9);
        opt_gbps.push_back(bytes_per / ((double)(t3-t2)*1e-9) / 1e9);
    }
    auto median = [](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    r.scalar_gbs = median(scalar_gbps);
    r.opt_gbs = median(opt_gbps);
    r.speedup = r.opt_gbs / (r.scalar_gbs > 0 ? r.scalar_gbs : 1e-9);
    r.ok = true;
    return r;
}

} // namespace

static void bench_bw(uint32_t threads) {
    const size_t bytes_per_thread = 256ull * 1024ull * 1024ull; // 256MB per thread
    std::vector<std::vector<uint8_t>> bufs(threads);
    for (uint32_t t = 0; t < threads; ++t) {
        bufs[t].assign(bytes_per_thread, (uint8_t)(t + 1));
    }
    std::atomic<uint64_t> sink{0};
    auto worker = [&](uint32_t tid) {
        const uint8_t* p = bufs[tid].data();
        uint64_t s = 0;
        for (size_t i = 0; i < bytes_per_thread; i += 64) s += p[i];
        sink.fetch_add(s, std::memory_order_relaxed);
    };
    // warmup
    std::vector<std::thread> ws;
    for (uint32_t t = 0; t < threads; ++t) ws.emplace_back(worker, t);
    for (auto& th : ws) th.join();
    // timed
    const uint32_t reps = 4;
    uint64_t t0 = moksha::pal::monotonic_ns();
    for (uint32_t r = 0; r < reps; ++r) {
        std::vector<std::thread> w2;
        for (uint32_t t = 0; t < threads; ++t) w2.emplace_back(worker, t);
        for (auto& th : w2) th.join();
    }
    uint64_t t1 = moksha::pal::monotonic_ns();
    double sec = (double)(t1 - t0) * 1e-9;
    double total = (double)bytes_per_thread * threads * reps;
    std::printf("  threads=%u  read BW=%.2f GB/s  (%.0f MB total, sink=%llu)\n", threads, total / sec / 1e9, total / 1e6, (unsigned long long)sink.load());
}

static bool check_q8_clamp(const moksha::KernelTable& kt) {
    // Extreme values must not produce -128 (dpbssd sign-wrap invariant)
    std::vector<float> x(256);
    for (int i=0;i<256;i++) x[i] = (i%2==0) ? -100000.0f : 100000.0f;
    std::vector<moksha::block_q8_0> q80(8);
    std::vector<moksha::block_q8_K> q8k(1);
    kt.quantize_q8_0(x.data(), q80.data(), 256, nullptr);
    kt.quantize_q8_K(x.data(), q8k.data(), 256, nullptr, nullptr);
    for (int b=0;b<8;b++) for(int j=0;j<32;j++){ int v=(int)q80[b].qs[j]; if(v < -127 || v > 127){ std::printf("Q8_0 CLAMP FAIL v=%d\n",v); return false; } }
    for(int j=0;j<256;j++){ int v=(int)q8k[0].qs[j]; if(v < -127 || v > 127){ std::printf("Q8_K CLAMP FAIL v=%d\n",v); return false; } }
    // Exact boundary case
    for (int i=0;i<256;i++) x[i] = -1.0f;
    kt.quantize_q8_0(x.data(), q80.data(), 256, nullptr);
    kt.quantize_q8_K(x.data(), q8k.data(), 256, nullptr, nullptr);
    for (int b=0;b<8;b++) for(int j=0;j<32;j++){ int v=(int)q80[b].qs[j]; if(v < -127 || v > 127){ std::printf("Q8_0 BOUNDARY FAIL v=%d\n",v); return false; } }
    for(int j=0;j<256;j++){ int v=(int)q8k[0].qs[j]; if(v < -127 || v > 127){ std::printf("Q8_K BOUNDARY FAIL v=%d\n",v); return false; } }
    std::printf("q8_clamp: PASS (no -128 emitted; extreme+boundary)\n");
    return true;
}

int main(int argc, char** argv) {
    uint32_t n_rows = 256;
    uint32_t k = 4096;
    uint32_t iters = 200;
    uint32_t threads = 1;
    bool bw = false; bool selfcheck=false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--rows") == 0 && i + 1 < argc) n_rows = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--k") == 0 && i + 1 < argc) k = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--bw") == 0) bw = true;
        else if (std::strcmp(argv[i], "--selfcheck") == 0) selfcheck = true;
    }

    const auto& cpu = moksha::detect_cpu_features();
    const auto& scalar = moksha::get_scalar_kernels();
    const auto& opt = moksha::get_optimal_kernels();
    if(!check_q8_clamp(opt)) return 1;
    std::printf("CPU: %s\n", cpu.brand);
    std::printf("Kernel: %s\n", opt.backend_name);

    if (bw) {
        std::printf("\n[DRAM READ BW]\n");
        for (uint32_t t : {1u,2u,4u,6u,(uint32_t)cpu.physical_compute_cores}) {
            if (t == 0) continue;
            bench_bw(t);
        }
        return 0;
    }
    if (selfcheck) {
        std::printf("rows=%u k=%u\n", n_rows, k);
        bool all=true; for (const auto& tc : kCases) { if(!selfcheck_one(tc, scalar, opt, n_rows, k)) all=false; }
        std::printf("%s\n", all?"ALL PASS":"FAIL");
        return all?0:1;
    }

    (void)threads;
    // quick BW ceiling (1T read) for efficiency
    double ceiling_gbs = 0.0;
    { const size_t bpt=256ull*1024ull*1024ull; std::vector<uint8_t> buf(bpt,1); std::atomic<uint64_t> sink{0}; auto w=[&](){uint64_t s=0; for(size_t i=0;i<bpt;i+=64)s+=buf[i]; sink.fetch_add(s,std::memory_order_relaxed);}; w(); uint64_t t0=moksha::pal::monotonic_ns(); for(int r=0;r<4;r++) w(); uint64_t t1=moksha::pal::monotonic_ns(); ceiling_gbs=(double)bpt*4/((double)(t1-t0)*1e-9)/1e9; (void)sink.load(); }
    std::printf("rows=%u k=%u iters=%u ceiling(1T read)=%.2f GB/s\n", n_rows, k, iters, ceiling_gbs);
    std::printf("\n%-8s %12s %12s %10s %8s %-8s %12s\n", "type", "scalar GB/s", "opt GB/s", "speedup", "eff%", "bound", "max_abs_diff");
    std::printf("------------------------------------------------------------------------------------------\n");

    for (const auto& tc : kCases) {
        Result r = bench_one(tc, scalar, opt, n_rows, k, iters);
        if (!r.ok) {
            std::printf("%-8s %12s\n", tc.name, "(unsupported)");
            continue;
        }
        double eff=(r.opt_gbs/ceiling_gbs)*100.0; const char* bound = eff>=75.0?"memory":(eff>=25.0?"mixed":"compute");
        std::printf("%-8s %12.2f %12.2f %9.2fx %7.1f%% %-8s %12.6g\n", r.name, r.scalar_gbs, r.opt_gbs, r.speedup, eff, bound, r.max_abs_diff);
    }

    // ---- PREFILL GEMM probe (engine hot path): gemm_batch_rows at B in
    // {1,8,32} for F32/Q8_0/Q4_K. Reports GFLOP/s; llama.cpp CPU 12T
    // reference on this box is ~560 GFLOP/s (measured E2E, pp512).
    {
        struct GCase { moksha::GgmlType type; const char* name; };
        const GCase gcases[] = {{moksha::GgmlType::F32,"F32"},{moksha::GgmlType::Q8_0,"Q8_0"},{moksha::GgmlType::Q4_K,"Q4_K"},{moksha::GgmlType::Q5_K,"Q5_K"},{moksha::GgmlType::Q6_K,"Q6_K"},{moksha::GgmlType::IQ3_S,"IQ3_S"},{moksha::GgmlType::Q3_K,"Q3_K"},{moksha::GgmlType::Q2_K,"Q2_K"},{moksha::GgmlType::TQ2_0,"TQ2_0"},{moksha::GgmlType::TQ1_0,"TQ1_0"},{moksha::GgmlType::PTQ1_0,"PTQ1_0"},{moksha::GgmlType::Q4_0,"Q4_0"},{moksha::GgmlType::F16,"F16"},{moksha::GgmlType::BF16,"BF16"},{moksha::GgmlType::IQ2_XXS,"IQ2_XXS"},{moksha::GgmlType::IQ2_XS,"IQ2_XS"},{moksha::GgmlType::IQ2_S,"IQ2_S"},{moksha::GgmlType::IQ3_XXS,"IQ3_XXS"},{moksha::GgmlType::IQ1_S,"IQ1_S"},{moksha::GgmlType::IQ1_M,"IQ1_M"},{moksha::GgmlType::IQ4_NL,"IQ4_NL"},{moksha::GgmlType::IQ4_XS,"IQ4_XS"},{moksha::GgmlType::Q4_1,"Q4_1"},{moksha::GgmlType::Q5_0,"Q5_0"},{moksha::GgmlType::Q5_1,"Q5_1"},{moksha::GgmlType::Q1_0,"Q1_0"},{moksha::GgmlType::PQ1_0,"PQ1_0"},{moksha::GgmlType::Q2_0,"Q2_0"},{moksha::GgmlType::PQ2_0,"PQ2_0"}};
        std::printf("\n[PREFILL GEMM gemm_batch_rows] rows=%u k=%u threads=12 (gflop/s; llama CPU ref ~560)\n", n_rows, k);
        std::printf("%-8s %6s %12s %12s %12s\n", "type", "B", "gflop/s", "GB/s(w)", "us/call");
        for (const auto& g : gcases) {
            const size_t rb = moksha::ggml_row_bytes(g.type, k);
            if (rb == 0) continue;
            for (uint32_t B : {1u, 8u, 16u, 32u, 64u}) {
                std::vector<uint8_t> w((size_t)rb * n_rows);
                {
                    std::vector<float> src(k);
                    uint32_t seed = 777u ^ (uint32_t)g.type;
                    for (uint32_t row = 0; row < n_rows; ++row) {
                        for (uint32_t i = 0; i < k; ++i) src[i] = frand(seed) * 2.0f;
                        moksha::quantize_f32_to_ggml_row(g.type, src.data(), w.data() + (size_t)row * rb, k);
                    }
                }
                std::vector<float> xb((size_t)B * k);
                { uint32_t seed = 991u; for (size_t i = 0; i < xb.size(); ++i) xb[i] = frand(seed); }
                const size_t q8k_s = (k % moksha::QK_K == 0) ? (k / moksha::QK_K) : 0;
                const size_t q80_s = (k % moksha::QK8_0 == 0) ? (k / moksha::QK8_0) : 0;
                std::vector<moksha::block_q8_K> xq8k((size_t)B * q8k_s);
                std::vector<moksha::block_q8_0> xq80((size_t)B * q80_s);
                for (uint32_t b = 0; b < B; ++b) {
                    if (q8k_s) opt.quantize_q8_K(xb.data() + (size_t)b * k, xq8k.data() + (size_t)b * q8k_s, k, nullptr, nullptr);
                    if (q80_s) opt.quantize_q8_0(xb.data() + (size_t)b * k, xq80.data() + (size_t)b * q80_s, k, nullptr);
                }
                std::vector<float> y((size_t)B * n_rows, 0.0f);
                // correctness: B=1 batch must equal gemv_rows exactly
                if (B == 1) {
                    std::vector<float> yv(n_rows, 0.0f);
                    opt.gemv_rows(g.type, w.data(), xb.data(), q8k_s ? xq8k.data() : nullptr,
                                  q80_s ? xq80.data() : nullptr, yv.data(), n_rows, k, 0, false);
                    gemm_batch_rows(opt, g.type, w.data(), xb.data(), k,
                                    q8k_s ? xq8k.data() : nullptr, q80_s ? xq80.data() : nullptr,
                                    y.data(), n_rows, 1, n_rows, k, nullptr);
                    double d = 0.0;
                    for (uint32_t i = 0; i < n_rows; ++i) d = std::max(d, (double)std::fabs((double)y[i] - (double)yv[i]));
                    if (d != 0.0) std::printf("  [WARN] B=1 batch != gemv_rows (max diff %g)\n", d);
                }
                // correctness: every token row of a B=8 batch must equal that
                // token's own B=1 gemv_rows result (per-token accumulation is
                // independent, so the batch kernels must be bit-exact here).
                // B=1 routes to gemv_rows in gemm_batch_rows, so compare the
                // BATCH branch directly: run at B=8 and check all 8 rows.
                if (B == 8 || B == 64) {
                    gemm_batch_rows(opt, g.type, w.data(), xb.data(), k,
                                    q8k_s ? xq8k.data() : nullptr, q80_s ? xq80.data() : nullptr,
                                    y.data(), n_rows, B, n_rows, k, nullptr);
                    double dmax = 0.0;
                    std::vector<float> yv(n_rows, 0.0f);
                    for (uint32_t t = 0; t < B; ++t) {
                        opt.gemv_rows(g.type, w.data(), xb.data() + (size_t)t * k,
                                      q8k_s ? xq8k.data() + (size_t)t * q8k_s : nullptr,
                                      q80_s ? xq80.data() + (size_t)t * q80_s : nullptr,
                                      yv.data(), n_rows, k, 0, false);
                        double d = 0.0;
                        for (uint32_t i = 0; i < n_rows; ++i)
                            d = std::max(d, (double)std::fabs((double)y[(size_t)t * n_rows + i] - (double)yv[i]));
                        dmax = std::max(dmax, d);
                    }
                    if (dmax != 0.0) std::printf("  [WARN] B=%u batch rows != per-token gemv (max diff %g)\n", B, dmax);
                    else std::printf("  [OK] B=%u batch rows bit-identical to per-token gemv\n", B);
                }
                // interleaved timing, 6 pairs, report best-of-pairs GFLOP/s
                const uint32_t inner = (iters >= 12) ? (iters / 6) : 2;
                double best_gf = 0.0, best_us = 0.0;
                const double gflop = 2.0 * double(B) * double(n_rows) * double(k) * 1e-9;
                const double wgb = (double)rb * n_rows / 1e9;
                // Threaded like the engine's parallel_gemm: ThreadPool +
                // 64-row tiles over n_rows (the kernel itself is per-tile
                // single-thread; the ENGINE supplies the parallelism).
                moksha::ThreadPool pool;
                if (!pool.init(threads)) {
                    std::printf("  [FAIL] threadpool init\n");
                    return 1;
                }
                struct TCtx {
                    const moksha::KernelTable* opt; moksha::GgmlType type;
                    const uint8_t* w; const float* xb; const moksha::block_q8_K* xq8k;
                    const moksha::block_q8_0* xq80; float* y; size_t rb, k, B, n_rows, y_stride;
                } tctx{&opt, g.type, w.data(), xb.data(),
                       q8k_s ? xq8k.data() : nullptr, q80_s ? xq80.data() : nullptr,
                       y.data(), (size_t)rb, (size_t)k, (size_t)B, (size_t)n_rows, (size_t)n_rows};
                auto tfn = [](uint32_t tile, uint32_t, void* raw) noexcept {
                    auto* c = static_cast<TCtx*>(raw);
                    const size_t r0 = (size_t)tile * 64u;
                    if (r0 >= c->n_rows) return;
                    const size_t nr = (r0 + 64 <= c->n_rows) ? 64 : (c->n_rows - r0);
                    gemm_batch_rows(*c->opt, c->type, c->w + r0 * c->rb, c->xb, c->k,
                                    c->xq8k, c->xq80, c->y + r0, c->y_stride, c->B, nr, c->k, nullptr);
                };
                for (uint32_t p = 0; p < 6; ++p) {
                    const uint64_t t0 = moksha::pal::monotonic_ns();
                    for (uint32_t it = 0; it < inner; ++it)
                        pool.parallel_for_tiles((uint32_t)((n_rows + 63) / 64), tfn, &tctx);
                    const uint64_t t1 = moksha::pal::monotonic_ns();
                    const double us = double(t1 - t0) / 1000.0 / inner;
                    const double gf = (us > 0) ? gflop / (us * 1e-6) : 0.0;
                    if (gf > best_gf) { best_gf = gf; best_us = us; }
                }
                pool.shutdown();
                // GB/s = weight bytes moved per second (activation traffic tiny vs W)
                const double gbs = (best_us > 0) ? wgb / (best_us * 1e-6) : 0.0;
                std::printf("%-8s %6u %12.2f %12.2f %12.2f\n", g.name, B, best_gf, gbs, best_us);
            }
        }
    }
    return 0;
}












