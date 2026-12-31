#include "src/kernels/iq_quantize.h"
#include "src/core/types.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace moksha {
namespace {

#ifndef GGML_RESTRICT
#  ifdef __GNUC__
#    define GGML_RESTRICT __restrict__
#  else
#    define GGML_RESTRICT
#  endif
#endif

static inline int nearest_int(float fval) {
    assert(std::fabs(fval) <= 4194303.f);
    float val = fval + 12582912.f;
    int i; std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

static inline float fp32_from_bits(uint32_t w) { float f; std::memcpy(&f,&w,4); return f; }

static constexpr float kGroupMaxEps = 1e-15f;

static float make_qp_quants(int n, int nmax, const float * GGML_RESTRICT x, uint8_t * GGML_RESTRICT L, const float * quant_weights) {
    float max = 0;
    for (int i = 0; i < n; ++i) max = std::max(max, x[i]);
    if (max < kGroupMaxEps) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.f;
    }
    float iscale = (float)nmax / max;
    for (int i = 0; i < n; ++i) L[i] = (uint8_t)nearest_int(iscale * x[i]);
    float scale = 1/iscale;
    float best_mse = 0;
    for (int i = 0; i < n; ++i) {
        float diff = x[i] - scale*L[i];
        float w = quant_weights[i];
        best_mse += w*diff*diff;
    }
    for (int is = -4; is <= 4; ++is) {
        if (is == 0) continue;
        float iscale_is = (0.1f*is + nmax)/max;
        float scale_is = 1/iscale_is;
        float mse = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale_is*x[i]);
            l = std::min(nmax, l);
            float diff = x[i] - scale_is*l;
            float w = quant_weights[i];
            mse += w*diff*diff;
        }
        if (mse < best_mse) { best_mse = mse; iscale = iscale_is; }
    }
    float sumlx = 0; float suml2 = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * x[i]);
        l = std::min(nmax, l);
        L[i] = (uint8_t)l;
        float w = quant_weights[i];
        sumlx += w*x[i]*l;
        suml2 += w*l*l;
    }
    for (int itry = 0; itry < 5; ++itry) {
        int n_changed = 0;
        for (int i = 0; i < n; ++i) {
            float w = quant_weights[i];
            float slx = sumlx - w*x[i]*L[i];
            float sl2 = suml2 - w*L[i]*L[i];
            if (slx > 0 && sl2 > 0) {
                int new_l = nearest_int(x[i] * sl2 / slx);
                new_l = std::min(nmax, new_l);
                if (new_l != (int)L[i]) {
                    slx += w*x[i]*new_l;
                    sl2 += w*new_l*new_l;
                    if (slx*slx*suml2 > sumlx*sumlx*sl2) {
                        L[i] = (uint8_t)new_l; sumlx = slx; suml2 = sl2; ++n_changed;
                    }
                }
            }
        }
        if (!n_changed) break;
    }
    return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
}
static int iq2_find_best_neighbour(const uint16_t * GGML_RESTRICT neighbours, const uint64_t * GGML_RESTRICT grid,
        const float * GGML_RESTRICT xval, const float * GGML_RESTRICT weight, float scale, int8_t * GGML_RESTRICT L) {
    int num_neighbors = neighbours[0];
    float best_d2 = 1e30f;
    int grid_index = -1;
    for (int j = 1; j <= num_neighbors; ++j) {
        const int8_t * pg = (const int8_t *)(grid + neighbours[j]);
        float d2 = 0;
        for (int i = 0; i < 8; ++i) {
            float q = (float)pg[i];
            float diff = scale*q - xval[i];
            d2 += weight[i]*diff*diff;
        }
        if (d2 < best_d2) { best_d2 = d2; grid_index = neighbours[j]; }
    }
    const int8_t * pg = (const int8_t *)(grid + grid_index);
    for (int i = 0; i < 8; ++i) L[i] = (int8_t)((pg[i] - 1)/2);
    return grid_index;
}

#define IQ2_NEIGHBOUR_CACHE_MAX 512

typedef struct {
    int pattern;
    int last_best;
    double sum_w, sum_wx, sum_wxx, sum_w1, sum_w1x, sum_w1xx;
    double lin_term[8][8], quad_term[8][8];
    double lin_coef[IQ2_NEIGHBOUR_CACHE_MAX];
    double quad_coef[IQ2_NEIGHBOUR_CACHE_MAX];
} iq2_neighbour_cache;

static void iq2_neighbour_cache_init(iq2_neighbour_cache * cache, const float * GGML_RESTRICT xval, const float * GGML_RESTRICT weight) {
    cache->pattern = -1;
    cache->sum_w = cache->sum_wx = cache->sum_wxx = cache->sum_w1 = cache->sum_w1x = cache->sum_w1xx = 0;
    for (int i = 0; i < 8; ++i) {
        const double w = (double)weight[i], x = (double)xval[i], abs_w = std::fabs(w), abs_x = std::fabs(x);
        cache->sum_w  += abs_w;     cache->sum_wx  += abs_w*abs_x;       cache->sum_wxx  += abs_w*abs_x*abs_x;
        cache->sum_w1 += 1 + abs_w; cache->sum_w1x += (1 + abs_w)*abs_x; cache->sum_w1xx += (1 + abs_w)*abs_x*abs_x;
        for (int q = 0; q < 8; ++q) { cache->lin_term[i][q]  = 2*w*x*q; cache->quad_term[i][q] = w*q*q; }
    }
}

static int iq2_count_at_most(const double * GGML_RESTRICT values, int n, double limit) {
    int count = 0; for (int j = 0; j < n; ++j) count += values[j] <= limit; return count;
}

static int iq2_find_best_neighbour_cached(iq2_neighbour_cache * cache, int pattern, const uint16_t * GGML_RESTRICT neighbours, const uint64_t * GGML_RESTRICT grid,
        const float * GGML_RESTRICT xval, const float * GGML_RESTRICT weight, float scale, int8_t * GGML_RESTRICT L) {
    const int num_neighbors = neighbours[0];
    const double scale_d = (double)scale;
    const double max_level = 7*scale_d;
    const double size           = max_level*max_level*cache->sum_w + 2*max_level*cache->sum_wx + cache->sum_wxx;
    const double size_subnormal = (1 + max_level)*(1 + max_level)*cache->sum_w1 + 2*(1 + max_level)*cache->sum_w1x + cache->sum_w1xx;
    const double tolerance = (0x1p-18*size + 0x1p-100*size_subnormal)/scale_d;
    if (num_neighbors <= 0 || num_neighbors > IQ2_NEIGHBOUR_CACHE_MAX || !(scale_d > 0 && size < 0x1p100 && size_subnormal < 0x1p100 && tolerance > 0)) {
        return iq2_find_best_neighbour(neighbours, grid, xval, weight, scale, L);
    }
    if (cache->pattern != pattern) {
        for (int j = 0; j < num_neighbors; ++j) {
            const int8_t * levels = (const int8_t *)(grid + neighbours[j+1]);
            double lin = 0, quad = 0;
            for (int i = 0; i < 8; ++i) { lin += cache->lin_term[i][levels[i]]; quad += cache->quad_term[i][levels[i]]; }
            cache->lin_coef[j] = lin; cache->quad_coef[j] = quad;
        }
        cache->pattern = pattern; cache->last_best = 0;
    }
    double score[IQ2_NEIGHBOUR_CACHE_MAX];
    for (int j = 0; j < num_neighbors; ++j) score[j] = scale_d*cache->quad_coef[j] - cache->lin_coef[j];
    int best = cache->last_best;
    if (iq2_count_at_most(score, num_neighbors, score[best] + tolerance) != 1) {
        for (int j = 0; j < num_neighbors; ++j) if (score[j] < score[best]) best = j;
        if (iq2_count_at_most(score, num_neighbors, score[best] + tolerance) != 1) {
            return iq2_find_best_neighbour(neighbours, grid, xval, weight, scale, L);
        }
        cache->last_best = best;
    }
    const int grid_index = neighbours[best+1];
    const int8_t * levels = (const int8_t *)(grid + grid_index);
    for (int i = 0; i < 8; ++i) L[i] = (int8_t)((levels[i] - 1)/2);
    return grid_index;
}

struct Iq2Data { uint64_t* grid=nullptr; int* map=nullptr; uint16_t* neighbours=nullptr; bool inited=false; };
static Iq2Data g_iq2_xxs;

static void iq2xs_init_impl_iq2xxs() {
    if (g_iq2_xxs.inited) return;
    const int grid_size = 256;
    const int kmap_size = 65536;
    static const uint16_t kgrid_2bit_256[256] = {
                0,     2,     5,     8,    10,    17,    20,    32,    34,    40,    42,    65,    68,    80,    88,    97,
              100,   128,   130,   138,   162,   257,   260,   272,   277,   320,   388,   408,   512,   514,   546,   642,
             1025,  1028,  1040,  1057,  1060,  1088,  1090,  1096,  1120,  1153,  1156,  1168,  1188,  1280,  1282,  1288,
             1312,  1350,  1385,  1408,  1425,  1545,  1552,  1600,  1668,  1700,  2048,  2053,  2056,  2068,  2088,  2113,
             2116,  2128,  2130,  2184,  2308,  2368,  2562,  2580,  4097,  4100,  4112,  4129,  4160,  4192,  4228,  4240,
             4245,  4352,  4360,  4384,  4432,  4442,  4480,  4644,  4677,  5120,  5128,  5152,  5157,  5193,  5248,  5400,
             5474,  5632,  5654,  6145,  6148,  6160,  6208,  6273,  6400,  6405,  6560,  6737,  8192,  8194,  8202,  8260,
             8289,  8320,  8322,  8489,  8520,  8704,  8706,  9217,  9220,  9232,  9280,  9302,  9472,  9537,  9572,  9872,
            10248, 10272, 10388, 10820, 16385, 16388, 16400, 16408, 16417, 16420, 16448, 16456, 16470, 16480, 16513, 16516,
            16528, 16640, 16672, 16737, 16768, 16773, 16897, 16912, 16968, 16982, 17000, 17408, 17416, 17440, 17536, 17561,
            17682, 17700, 17920, 18433, 18436, 18448, 18496, 18501, 18688, 18776, 18785, 18818, 19013, 19088, 20480, 20488,
            20497, 20505, 20512, 20608, 20616, 20740, 20802, 20900, 21137, 21648, 21650, 21770, 22017, 22100, 22528, 22545,
            22553, 22628, 22848, 23048, 24580, 24592, 24640, 24680, 24832, 24917, 25112, 25184, 25600, 25605, 25872, 25874,
            25988, 26690, 32768, 32770, 32778, 32833, 32898, 33028, 33048, 33088, 33297, 33793, 33796, 33808, 33813, 33856,
            33888, 34048, 34118, 34196, 34313, 34368, 34400, 34818, 35076, 35345, 36868, 36880, 36900, 36928, 37025, 37142,
            37248, 37445, 37888, 37922, 37956, 38225, 39041, 39200, 40962, 41040, 41093, 41225, 41472, 42008, 43088, 43268,
        };
    uint64_t * kgrid_q2xs = (uint64_t*)std::malloc(grid_size*sizeof(uint64_t));
    for (int i=0;i<grid_size;++i){ uint64_t v=kgrid_2bit_256[i]; /* expand 16-bit packed to 64-bit grid like ggml? */ kgrid_q2xs[i]=0; uint8_t* aux8=(uint8_t*)&kgrid_q2xs[i]; for(int k=0;k<8;++k){ uint16_t q=(v>>(2*k))&3; aux8[k]=(uint8_t)(2*q+1); } }
    int * kmap_q2xs = (int*)std::malloc(kmap_size*sizeof(int));
    for(int i=0;i<kmap_size;++i) kmap_q2xs[i]=-1;
    for (int i = 0; i < grid_size; ++i) {
        const uint8_t * aux8 = (const uint8_t *)&kgrid_q2xs[i];
        uint16_t index = 0;
        for (int k=0; k<8; ++k) { uint16_t q = (aux8[k] - 1)/2; index |= (q << 2*k); }
        kmap_q2xs[index] = i;
    }
    // build neighbours (single-threaded)
    int * n_per_i = (int *)std::malloc(kmap_size*sizeof(int));
    int num_neighbors = 0, num_not_in_map = 0;
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[8];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q2xs[i] >= 0) { n_per_i[i] = 0; continue; }
            ++num_not_in_map;
            for (int k = 0; k < 8; ++k) { int l = (i >> 2*k) & 0x3; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) {
                const int8_t * pg = (const int8_t *)(kgrid_q2xs + j);
                int d2 = 0; for (int k = 0; k < 8; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]);
                dist2[2*j+0] = d2; dist2[2*j+1] = j;
            }
            // simple sort
            for(int a=0;a<grid_size;a++) for(int b=a+1;b<grid_size;b++){ if(dist2[2*b]<dist2[2*a] || (dist2[2*b]==dist2[2*a] && dist2[2*b+1]<dist2[2*a+1])){ int t0=dist2[2*a],t1=dist2[2*a+1]; dist2[2*a]=dist2[2*b]; dist2[2*a+1]=dist2[2*b+1]; dist2[2*b]=t0; dist2[2*b+1]=t1; } }
            int n = 0; int d2 = dist2[0]; int nhave = 1; int nwant = 8;
            for (int j = 0; j < grid_size; ++j) { if (dist2[2*j] > d2) { if (nhave == nwant) break; d2 = dist2[2*j]; ++nhave; } ++n; }
            n_per_i[i] = n; num_neighbors += n;
        }
        std::free(dist2);
    }
    uint16_t * kneighbors_q2xs = (uint16_t *)std::malloc((num_neighbors + num_not_in_map)*sizeof(uint16_t));
    int * offsets = (int *)std::malloc(kmap_size*sizeof(int));
    int counter = 0;
    for (int i = 0; i < kmap_size; ++i) { if (kmap_q2xs[i] >= 0) { offsets[i] = -1; continue; } offsets[i] = counter; counter += 1 + n_per_i[i]; }
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[8];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q2xs[i] >= 0) continue;
            for (int k = 0; k < 8; ++k) { int l = (i >> 2*k) & 0x3; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q2xs + j); int d2 = 0; for (int k = 0; k < 8; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; }
            for(int a=0;a<grid_size;a++) for(int b=a+1;b<grid_size;b++){ if(dist2[2*b]<dist2[2*a] || (dist2[2*b]==dist2[2*a] && dist2[2*b+1]<dist2[2*a+1])){ int t0=dist2[2*a],t1=dist2[2*a+1]; dist2[2*a]=dist2[2*b]; dist2[2*a+1]=dist2[2*b+1]; dist2[2*b]=t0; dist2[2*b+1]=t1; } }
            int n = n_per_i[i];
            int off = offsets[i];
            kneighbors_q2xs[off] = (uint16_t)n;
            for (int j = 0; j < n; ++j) kneighbors_q2xs[off + 1 + j] = (uint16_t)dist2[2*j+1];
        }
        std::free(dist2);
    }
    std::free(n_per_i); std::free(offsets);
    g_iq2_xxs.grid = kgrid_q2xs; g_iq2_xxs.map = kmap_q2xs; g_iq2_xxs.neighbours = kneighbors_q2xs; g_iq2_xxs.inited=true;
}


static void quantize_row_iq2_xxs_impl(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t n) {
    iq2xs_init_impl_iq2xxs();
    const uint64_t * kgrid_q2xs      = g_iq2_xxs.grid;
    const int      * kmap_q2xs       = g_iq2_xxs.map;
    const uint16_t * kneighbors_q2xs = g_iq2_xxs.neighbours;
    const int kMaxQ = 3;
    const int64_t nbl = n / QK_K;
    block_iq2_xxs * y = (block_iq2_xxs*)vy;

    float scales[QK_K/32];
    float weight[32];
    float xval[32];
    int8_t L[32];
    int8_t Laux[32];
    float  waux[32];
    uint8_t block_signs[4];
    uint32_t q2[2*(QK_K/32)];
    iq2_neighbour_cache neighbour_cache[4];
    int8_t Laux_prev[32];

    for (int ibl = 0; ibl < nbl; ++ibl) {
        y[ibl].d = fp32_to_fp16(0.f);
        std::memset(q2, 0, sizeof(q2));
        float max_scale = 0;
        const float * xbl = x + QK_K*ibl;
        float sumx2 = 0; for (int i = 0; i < (int)QK_K; ++i) sumx2 += xbl[i]*xbl[i];
        float sigma2 = sumx2/QK_K;

        for (int ib = 0; ib < (int)(QK_K/32); ++ib) {
            const float * xb = xbl + 32*ib;
            for (int i = 0; i < 32; ++i) weight[i] = 1.0f * std::sqrt(sigma2 + xb[i]*xb[i]);
            for (int i = 0; i < 32; ++i) waux[i] = std::sqrt(weight[i]);
            for (int k = 0; k < 4; ++k) {
                int nflip = 0; uint8_t s = 0;
                for (int i = 0; i < 8; ++i) {
                    if (xb[8*k + i] >= 0) xval[8*k + i] = xb[8*k + i];
                    else { xval[8*k + i] = -xb[8*k + i]; ++nflip; s |= (uint8_t)(1 << i); }
                }
                if (nflip%2) {
                    int imin = 0; float minv = weight[8*k+imin]*xb[8*k+imin]*xb[8*k+imin];
                    for (int i = 1; i < 8; ++i) { float ax = weight[8*k+i]*xb[8*k+i]*xb[8*k+i]; if (ax < minv) { minv = ax; imin = i; } }
                    xval[8*k+imin] = -xval[8*k+imin]; s ^= (uint8_t)(1 << imin);
                }
                block_signs[k] = s & 127;
            }
            float maxv = xval[0]; for (int i = 1; i < 32; ++i) maxv = std::max(maxv, xval[i]);
            if (maxv < kGroupMaxEps) { scales[ib] = 0; std::memset(L, 0, 32); continue; }
            float scale = make_qp_quants(32, kMaxQ+1, xval, (uint8_t*)L, weight);
            float eff_max = scale*kMaxQ;
            if (eff_max <= 0) { scales[ib] = 0; std::memset(L, 0, 32); continue; }
            float best = 0;
            for (int k = 0; k < 4; ++k) iq2_neighbour_cache_init(&neighbour_cache[k], xval + 8*k, waux + 8*k);
            for (int is = -6; is <= 6; ++is) {
                float id = (2*kMaxQ-1+is*0.1f)/eff_max;
                float this_scale = 1/id;
                for (int k = 0; k < 4; ++k) {
                    for (int i = 0; i < 8; ++i) { int l = nearest_int(0.5f*(id*xval[8*k+i]-1)); Laux[8*k+i] = (int8_t)std::max(0, std::min(kMaxQ-1, l)); }
                    uint16_t u = 0; for (int i = 0; i < 8; ++i) u |= (uint16_t)(Laux[8*k+i] << 2*i);
                    int grid_index = kmap_q2xs[u];
                    if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour_cached(&neighbour_cache[k], u, neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, this_scale, Laux + 8*k); }
                }
                if (is > -6 && std::memcmp(Laux, Laux_prev, 32) == 0) continue;
                std::memcpy(Laux_prev, Laux, 32);
                float sumqx = 0, sumq2 = 0;
                for (int i = 0; i < 32; ++i) { float w = weight[i]; float q = 2*Laux[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0 && sumqx*sumqx > best*sumq2) { scale = sumqx/sumq2; best = scale*sumqx; std::memcpy(L, Laux, 32); }
            }
            if (scale > 0) {
                float id = 1/scale;
                for (int k = 0; k < 4; ++k) {
                    uint16_t u = 0; for (int i = 0; i < 8; ++i) { int l = nearest_int(0.5f*(id*xval[8*k+i]-1)); l = std::max(0, std::min(kMaxQ-1, l)); u |= (uint16_t)(l << 2*i); }
                    int grid_index = kmap_q2xs[u];
                    if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour_cached(&neighbour_cache[k], u, neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, scale, L + 8*k); }
                    const int8_t * pg = (const int8_t *)(kgrid_q2xs + grid_index);
                    for (int i = 0; i < 8; ++i) L[8*k+i] = (int8_t)((pg[i] - 1)/2);
                }
                float sumqx = 0, sumq2 = 0;
                for (int i = 0; i < 32; ++i) { float w = weight[i]; float q = 2*L[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0) scale = sumqx/sumq2;
            }
            if (scale < 0) { scale = -scale; for (int k = 0; k < 4; ++k) block_signs[k] = (~block_signs[k]) & 127; }
            for (int k = 0; k < 4; ++k) {
                uint16_t u = 0; for (int i = 0; i < 8; ++i) u |= (uint16_t)(L[8*k+i] << 2*i);
                int grid_index = kmap_q2xs[u];
                if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour(neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, scale > 0 ? scale : 1.0f, L + 8*k); }
                q2[2*ib+0] |= ((uint32_t) grid_index << 8*k);
                q2[2*ib+1] |= ((uint32_t)block_signs[k] << 7*k);
            }
            if (scale < 0) scale = 0; // safety
            scales[ib] = scale;
            max_scale = std::max(max_scale, scale);
        }
        if (!max_scale) { std::memset(y[ibl].qs, 0, QK_K/4); y[ibl].d = fp32_to_fp16(0.f); continue; }
        float d = max_scale/31;
        y[ibl].d = fp32_to_fp16(d);
        float id = 1/d;
        for (int ib = 0; ib < (int)(QK_K/32); ++ib) {
            int l = nearest_int(0.5f*(id*scales[ib]-1));
            l = std::max(0, std::min(15, l));
            q2[2*ib+1] |= ((uint32_t)l << 28);
        }
        std::memcpy(y[ibl].qs, q2, QK_K/4);
    }
}


static Iq2Data g_iq2_xs;

static void iq2xs_init_impl_iq2xs() {
    if (g_iq2_xs.inited) return;
    const int grid_size = 512;
    const int kmap_size = 65536;
    static const uint16_t kgrid_2bit_512[512] = {
                0,     2,     5,     8,    10,    17,    20,    22,    25,    32,    34,    37,    40,    65,    68,    70,
               73,    80,    82,    85,    88,    97,   100,   128,   130,   133,   136,   145,   148,   153,   160,   257,
              260,   262,   265,   272,   274,   277,   280,   282,   289,   292,   320,   322,   325,   328,   337,   340,
              352,   360,   385,   388,   400,   512,   514,   517,   520,   529,   532,   544,   577,   580,   592,   597,
              640,   650,  1025,  1028,  1030,  1033,  1040,  1042,  1045,  1048,  1057,  1060,  1088,  1090,  1093,  1096,
             1105,  1108,  1110,  1120,  1153,  1156,  1168,  1280,  1282,  1285,  1288,  1297,  1300,  1312,  1345,  1348,
             1360,  1377,  1408,  1537,  1540,  1552,  1574,  1600,  1602,  1668,  2048,  2050,  2053,  2056,  2058,  2065,
             2068,  2080,  2085,  2113,  2116,  2128,  2136,  2176,  2208,  2218,  2305,  2308,  2320,  2368,  2433,  2441,
             2560,  2592,  2600,  2710,  2720,  4097,  4100,  4102,  4105,  4112,  4114,  4117,  4120,  4129,  4132,  4160,
             4162,  4165,  4168,  4177,  4180,  4192,  4202,  4225,  4228,  4240,  4352,  4354,  4357,  4360,  4369,  4372,
             4384,  4417,  4420,  4432,  4480,  4500,  4502,  4609,  4612,  4614,  4624,  4672,  4704,  5120,  5122,  5125,
             5128,  5137,  5140,  5152,  5185,  5188,  5193,  5200,  5220,  5248,  5377,  5380,  5392,  5440,  5632,  5652,
             5705,  6145,  6148,  6160,  6162,  6208,  6228,  6278,  6400,  6405,  6502,  6737,  6825,  8192,  8194,  8197,
             8200,  8202,  8209,  8212,  8224,  8257,  8260,  8272,  8320,  8352,  8449,  8452,  8464,  8512,  8520,  8549,
             8704,  8738,  8832,  8872,  9217,  9220,  9232,  9257,  9280,  9472,  9537,  9554,  9625,  9729,  9754,  9894,
            10240, 10248, 10250, 10272, 10325, 10376, 10402, 10600, 10640, 10760, 10784, 10882, 10888, 10890, 16385, 16388,
            16390, 16393, 16400, 16402, 16405, 16408, 16417, 16420, 16448, 16450, 16453, 16456, 16458, 16465, 16468, 16480,
            16485, 16513, 16516, 16528, 16640, 16642, 16645, 16648, 16657, 16660, 16672, 16705, 16708, 16720, 16768, 16773,
            16802, 16897, 16900, 16912, 16914, 16937, 16960, 17408, 17410, 17413, 17416, 17425, 17428, 17433, 17440, 17473,
            17476, 17488, 17536, 17556, 17665, 17668, 17680, 17700, 17728, 17818, 17920, 17930, 17988, 18000, 18433, 18436,
            18448, 18496, 18501, 18516, 18530, 18688, 18705, 18756, 18768, 18793, 18948, 20480, 20482, 20485, 20488, 20497,
            20500, 20512, 20520, 20545, 20548, 20560, 20608, 20737, 20740, 20752, 20757, 20800, 20802, 20992, 21060, 21162,
            21505, 21508, 21520, 21537, 21568, 21600, 21633, 21665, 21760, 21768, 21888, 21896, 22049, 22120, 22177, 22528,
            22548, 22593, 22608, 22681, 22810, 22848, 22850, 23173, 24577, 24580, 24592, 24640, 24660, 24674, 24710, 24745,
            24832, 25124, 25162, 25234, 25600, 25622, 25872, 25920, 25925, 26020, 26625, 26730, 26917, 27142, 27220, 27234,
            32768, 32770, 32773, 32776, 32785, 32788, 32800, 32810, 32833, 32836, 32848, 32896, 32898, 32936, 32938, 33025,
            33028, 33030, 33040, 33088, 33105, 33113, 33280, 33312, 33408, 33410, 33440, 33448, 33793, 33796, 33808, 33810,
            33813, 33856, 33888, 33929, 34048, 34116, 34213, 34328, 34410, 34816, 34824, 34853, 34906, 34944, 34946, 34984,
            35078, 35362, 35456, 35464, 35478, 35496, 36865, 36868, 36880, 36928, 36950, 36996, 37120, 37154, 37220, 37462,
            37513, 37888, 37893, 37956, 37968, 37976, 38185, 38288, 38290, 38465, 38993, 39078, 39241, 39445, 39520, 40960,
            40962, 40968, 40970, 40992, 41002, 41120, 41297, 41305, 41382, 41472, 41474, 41480, 41514, 41600, 41632, 42048,
            42133, 42597, 42648, 43018, 43040, 43042, 43048, 43168, 43176, 43268, 43396, 43398, 43560, 43562, 43665, 43690,
        };
    uint64_t * kgrid_q2xs = (uint64_t*)std::malloc(grid_size*sizeof(uint64_t));
    for (int i=0;i<grid_size;++i){ uint64_t v=kgrid_2bit_512[i]; kgrid_q2xs[i]=0; uint8_t* aux8=(uint8_t*)&kgrid_q2xs[i]; for(int k=0;k<8;++k){ uint16_t q=(v>>(2*k))&3; aux8[k]=(uint8_t)(2*q+1); } }
    int * kmap_q2xs = (int*)std::malloc(kmap_size*sizeof(int));
    for(int i=0;i<kmap_size;++i) kmap_q2xs[i]=-1;
    for (int i = 0; i < grid_size; ++i) { const uint8_t * aux8 = (const uint8_t *)&kgrid_q2xs[i]; uint16_t index = 0; for (int k=0; k<8; ++k) { uint16_t q = (aux8[k] - 1)/2; index |= (q << 2*k); } kmap_q2xs[index] = i; }
    int * n_per_i = (int *)std::malloc(kmap_size*sizeof(int));
    int num_neighbors = 0, num_not_in_map = 0;
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[8];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q2xs[i] >= 0) { n_per_i[i] = 0; continue; }
            ++num_not_in_map;
            for (int k = 0; k < 8; ++k) { int l = (i >> 2*k) & 0x3; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q2xs + j); int d2 = 0; for (int k = 0; k < 8; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; }
            // sort by (d2, j)
            for(int a=0;a<grid_size;a++) for(int b=a+1;b<grid_size;b++){ if(dist2[2*b]<dist2[2*a] || (dist2[2*b]==dist2[2*a] && dist2[2*b+1]<dist2[2*a+1])){ int t0=dist2[2*a],t1=dist2[2*a+1]; dist2[2*a]=dist2[2*b]; dist2[2*a+1]=dist2[2*b+1]; dist2[2*b]=t0; dist2[2*b+1]=t1; } }
            int n = 0; int d2 = dist2[0]; int nhave = 1; int nwant = 2;
            for (int j = 0; j < grid_size; ++j) { if (dist2[2*j] > d2) { if (nhave == nwant) break; d2 = dist2[2*j]; ++nhave; } ++n; }
            n_per_i[i] = n; num_neighbors += n;
        }
        std::free(dist2);
    }
    uint16_t * kneighbors_q2xs = (uint16_t *)std::malloc((num_neighbors + num_not_in_map)*sizeof(uint16_t));
    int * offsets = (int *)std::malloc(kmap_size*sizeof(int));
    int counter = 0;
    for (int i = 0; i < kmap_size; ++i) { if (kmap_q2xs[i] >= 0) { offsets[i] = -1; continue; } offsets[i] = counter; counter += 1 + n_per_i[i]; }
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[8];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q2xs[i] >= 0) continue;
            for (int k = 0; k < 8; ++k) { int l = (i >> 2*k) & 0x3; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q2xs + j); int d2 = 0; for (int k = 0; k < 8; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; }
            for(int a=0;a<grid_size;a++) for(int b=a+1;b<grid_size;b++){ if(dist2[2*b]<dist2[2*a] || (dist2[2*b]==dist2[2*a] && dist2[2*b+1]<dist2[2*a+1])){ int t0=dist2[2*a],t1=dist2[2*a+1]; dist2[2*a]=dist2[2*b]; dist2[2*a+1]=dist2[2*b+1]; dist2[2*b]=t0; dist2[2*b+1]=t1; } }
            int n = n_per_i[i]; int off = offsets[i]; kneighbors_q2xs[off] = (uint16_t)n; for (int j = 0; j < n; ++j) kneighbors_q2xs[off + 1 + j] = (uint16_t)dist2[2*j+1];
        }
        std::free(dist2);
    }
    std::free(n_per_i); std::free(offsets);
    g_iq2_xs.grid = kgrid_q2xs; g_iq2_xs.map = kmap_q2xs; g_iq2_xs.neighbours = kneighbors_q2xs; g_iq2_xs.inited=true;
}

static void quantize_row_iq2_xs_impl(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t n) {
    iq2xs_init_impl_iq2xs();
    const uint64_t * kgrid_q2xs      = g_iq2_xs.grid;
    const int      * kmap_q2xs       = g_iq2_xs.map;
    const uint16_t * kneighbors_q2xs = g_iq2_xs.neighbours;
    const int kMaxQ = 3;
    const int64_t nbl = n/QK_K;
    block_iq2_xs * y = (block_iq2_xs*)vy;
    float scales[QK_K/16]; float weight[16]; float xval[16]; int8_t L[16]; int8_t Laux[16]; float waux[16];
    bool is_on_grid[2], is_on_grid_aux[2]; uint8_t block_signs[2]; uint16_t q2[2*(QK_K/16)];
    iq2_neighbour_cache neighbour_cache[2]; int8_t Laux_prev[16]; bool is_on_grid_prev[2];
    for (int ibl = 0; ibl < nbl; ++ibl) {
        y[ibl].d = fp32_to_fp16(0.f); std::memset(q2, 0, sizeof(q2)); std::memset(y[ibl].scales, 0, QK_K/32);
        float max_scale = 0; const float * xbl = x + QK_K*ibl;
        float sumx2 = 0; for (int i = 0; i < (int)QK_K; ++i) sumx2 += xbl[i]*xbl[i]; float sigma2 = sumx2/QK_K;
        for (int ib = 0; ib < (int)(QK_K/16); ++ib) {
            const float * xb = xbl + 16*ib;
            for (int i = 0; i < 16; ++i) weight[i] = 1.0f * std::sqrt(sigma2 + xb[i]*xb[i]);
            for (int i = 0; i < 16; ++i) waux[i] = std::sqrt(weight[i]);
            for (int k = 0; k < 2; ++k) {
                int nflip = 0; uint8_t sgn = 0;
                for (int i = 0; i < 8; ++i) { if (xb[8*k + i] >= 0) xval[8*k + i] = xb[8*k + i]; else { xval[8*k + i] = -xb[8*k + i]; ++nflip; sgn |= (uint8_t)(1 << i); } }
                if (nflip%2) { int imin = 0; float minv = weight[8*k+imin]*xb[8*k+imin]*xb[8*k+imin]; for (int i = 1; i < 8; ++i) { float ax = weight[8*k+i]*xb[8*k+i]*xb[8*k+i]; if (ax < minv) { minv = ax; imin = i; } } xval[8*k+imin] = -xval[8*k+imin]; sgn ^= (uint8_t)(1 << imin); }
                block_signs[k] = sgn & 127;
            }
            float maxv = xval[0]; for (int i = 1; i < 16; ++i) maxv = std::max(maxv, xval[i]); std::memset(L, 0, 16);
            if (maxv < kGroupMaxEps) { scales[ib] = 0; continue; }
            float best = 0; float scale = maxv/(2*kMaxQ-1); is_on_grid[0]=is_on_grid[1]=true;
            for (int k = 0; k < 2; ++k) iq2_neighbour_cache_init(&neighbour_cache[k], xval + 8*k, waux + 8*k);
            for (int is = -9; is <= 9; ++is) {
                float id = (2*kMaxQ-1+is*0.1f)/maxv; float this_scale = 1/id;
                for (int k = 0; k < 2; ++k) {
                    for (int i = 0; i < 8; ++i) { int l = nearest_int(0.5f*(id*xval[8*k+i]-1)); Laux[8*k+i] = (int8_t)std::max(0, std::min(kMaxQ-1, l)); }
                    uint16_t u = 0; for (int i = 0; i < 8; ++i) u |= (uint16_t)(Laux[8*k+i] << 2*i);
                    int grid_index = kmap_q2xs[u]; is_on_grid_aux[k] = true;
                    if (grid_index < 0) { is_on_grid_aux[k] = false; const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour_cached(&neighbour_cache[k], u, neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, this_scale, Laux + 8*k); }
                }
                if (is > -9 && std::memcmp(Laux, Laux_prev, 16) == 0 && is_on_grid_aux[0] == is_on_grid_prev[0] && is_on_grid_aux[1] == is_on_grid_prev[1]) continue;
                std::memcpy(Laux_prev, Laux, 16); is_on_grid_prev[0]=is_on_grid_aux[0]; is_on_grid_prev[1]=is_on_grid_aux[1];
                float sumqx = 0, sumq2 = 0; for (int i = 0; i < 16; ++i) { float w = weight[i]; float q = 2*Laux[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0 && sumqx*sumqx > best*sumq2) { scale = sumqx/sumq2; best = scale*sumqx; for (int i = 0; i < 16; ++i) L[i] = Laux[i]; for (int k = 0; k < 2; ++k) is_on_grid[k] = is_on_grid_aux[k]; }
            }
            int n_not_ongrid = 0; for (int k = 0; k < 2; ++k) if (!is_on_grid[k]) ++n_not_ongrid;
            if (n_not_ongrid > 0 && scale > 0) {
                float id = 1/scale;
                for (int k = 0; k < 2; ++k) {
                    if (is_on_grid[k]) continue;
                    uint16_t u = 0; for (int i = 0; i < 8; ++i) { int l = nearest_int(0.5f*(id*xval[8*k+i]-1)); l = std::max(0, std::min(kMaxQ-1, l)); u |= (uint16_t)(l << 2*i); L[8*k + i] = (int8_t)l; }
                    int grid_index = kmap_q2xs[u];
                    if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour_cached(&neighbour_cache[k], u, neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, scale, L + 8*k); }
                }
                float sumqx = 0, sumq2 = 0; for (int i = 0; i < 16; ++i) { float w = weight[i]; float q = 2*L[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0) scale = sumqx/sumq2;
            }
            if (scale < 0) { scale = -scale; for (int k = 0; k < 2; ++k) block_signs[k] = (~block_signs[k]) & 127; }
            for (int k = 0; k < 2; ++k) {
                uint16_t u = 0; for (int i = 0; i < 8; ++i) u |= (uint16_t)(L[8*k+i] << 2*i);
                int grid_index = kmap_q2xs[u];
                if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour(neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, scale > 0 ? scale : 1.0f, L + 8*k); }
                q2[2*ib+k] = (uint16_t)(grid_index | (block_signs[k] << 9));
            }
            if (scale < 0) scale = 0;
            scales[ib] = scale; max_scale = std::max(max_scale, scale);
        }
        if (!max_scale) { std::memset(y[ibl].qs, 0, QK_K/4); y[ibl].d = fp32_to_fp16(0.f); continue; }
        float d = max_scale/31; y[ibl].d = fp32_to_fp16(d); float id = 1/d;
        for (int ib = 0; ib < (int)(QK_K/16); ++ib) {
            int l = nearest_int(0.5f*(id*scales[ib]-1)); l = std::max(0, std::min(15, l));
            if (ib%2 == 0) y[ibl].scales[ib/2] = (uint8_t)l; else y[ibl].scales[ib/2] |= (uint8_t)(l << 4);
        }
        std::memcpy(y[ibl].qs, q2, QK_K/4);
    }
}

} // namespace

void quantize_row_iq2_xxs_ref(const float* src, void* dst, size_t n) { if (n % QK_K != 0) return; quantize_row_iq2_xxs_impl(src, dst, (int64_t)n); }
void quantize_row_iq2_xs_ref(const float* src, void* dst, size_t n)  { if (n % QK_K != 0) return; quantize_row_iq2_xs_impl(src, dst, (int64_t)n); }

} // namespace moksha
