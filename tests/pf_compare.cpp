/** Independent IQ3_S oracle and interleaved CPU prefill comparison.
 * Run in a dedicated process. Environment changes occur between dispatches.
 */
#include "include/moksha.h"
#include "src/kernels/dispatch.h"
#include "src/kernels/ggml_iq_tables.h"
#include "src/core/topology.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace moksha;
static void flag(const char* key,bool on) {
#ifdef _WIN32
    _putenv_s(key,on?"1":"0");
#else
    setenv(key,on?"1":"0",1);
#endif
}
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point s) {
    return std::chrono::duration<double,std::milli>(Clock::now()-s).count();
}
#if defined(__x86_64__) || defined(_M_X64)
/** Packed-index math using FP64 with exactly representable binary scales.
 * Test both full panels and tails. Real Q8_K range excludes -128 here.
 */
static bool verify(unsigned m) {
    constexpr unsigned n=37, blocks=6;
    std::mt19937 rng(42);
    std::vector<block_iq3_s> w(n*blocks);
    std::vector<block_q8_K> x(m*blocks);
    std::vector<float> ref(m*n),out(m*n);
    for(auto& v:w) {
        for(size_t j=0;j<sizeof(v);++j) reinterpret_cast<unsigned char*>(&v)[j]=rng()&255;
        v.d=0x2400; // 1/64
    }
    for(auto& a:x) {
        a.d=(rng()&1)?1.f/128:-1.f/128;
        for(auto& v:a.qs) v=int(rng()%255)-127;
    }
    for(unsigned r=0;r<n;++r) for(unsigned t=0;t<m;++t) {
        double y=0;
        for(unsigned b=0;b<blocks;++b) {
            auto& v=w[r*blocks+b]; auto& a=x[t*blocks+b];
            for(unsigned j=0;j<256;++j) {
                unsigned g=j/32;
                unsigned ix=v.qs[j/4]+256*((v.qh[g]>>((j/4)%8))&1);
                int mag=(iq3s_grid[ix]>>(8*(j%4)))&255;
                int sign=(v.signs[j/8]>>(j%8))&1?-1:1;
                int scale=1+2*((v.scales[g/2]>>(4*(g%2)))&15);
                y+=double(mag*sign*scale*a.qs[j])*a.d/64;
            }
        }
        ref[t*n+r]=float(y);
    }
    for(bool four:{false,true}) {
        flag("MOKSHA_IQ3_X4",four);
        std::fill(out.begin(),out.end(),NAN);
        avx2_gemm_batch_rows(get_optimal_kernels(),GgmlType::IQ3_S,w.data(),nullptr,blocks*256,
            x.data(),nullptr,out.data(),n,m,n,blocks*256,nullptr);
        if(std::memcmp(ref.data(),out.data(),out.size()*sizeof(float))) {
            std::fprintf(stderr,"IQ3_S failed M=%u x4=%d\n",m,int(four)); return false;
        }
    }
    return true;
}
#endif
int main(int argc,char** argv) {
#if defined(__x86_64__) || defined(_M_X64)
    const auto& cpu=detect_cpu_features();
    if(!cpu.has_avx2 || !cpu.has_f16c || !cpu.has_fma3 || !cpu.has_bmi2) return 5;
    for(unsigned m:{3,4,7,28,32,64,65,128,256}) if(!verify(m)) return 1;
    std::fprintf(stderr,"IQ3_S FP64 exact verification passed\n");
    if(argc==1) return 0;
    if(argc<3 || (std::strcmp(argv[1],"verify") && std::strcmp(argv[1],"benchmark"))) return 3;
    const bool bench=!std::strcmp(argv[1],"benchmark");
    moksha_config_t cfg{};
    moksha_default_config(&cfg);
    cfg.n_compute_threads=argc>3?std::atoi(argv[3]):2;
    cfg.enable_speculative=false;
    moksha_context_t* ctx=nullptr;
    if(moksha_open(argv[2],&cfg,&ctx)!=MOKSHA_OK) return 4;
    std::vector<float> logits(moksha_vocab_size(ctx)), ref;
    if(logits.size()<256) return 5;
    std::vector<int32_t> ids(argc>4?std::atoi(argv[4]):1024);
    std::mt19937 rng(42);
    for(auto& id:ids) id=3+rng()%250;
    flag("MOKSHA_NO_PF_TILE",false);
    flag("MOKSHA_ATTN_ABLATE",false);
    std::puts("pair,variant,ms");
    for(int pass=-2;pass<(bench?30:0);++pass) {
        for(int variant=pass==-2?-1:0;variant<5;++variant) {
            flag("MOKSHA_PF_TILE4",variant>=0);
            flag("MOKSHA_PF_GROUPED",variant==0);
            flag("MOKSHA_PF_DOT4",variant>=3);
            flag("MOKSHA_IQ3_X4",variant==2 || variant==4);
            moksha_reset_kv(ctx);
            std::fill(logits.begin(),logits.end(),NAN);
            auto start=Clock::now();
            if(moksha_prefill(ctx,ids.data(),uint32_t(ids.size()),logits.data())!=MOKSHA_OK) return 4;
            double ms=elapsed(start);
            for(float v:logits) if(!std::isfinite(v)) return 1;
            if(ref.empty()) ref=logits;
            if(std::memcmp(ref.data(),logits.data(),ref.size()*sizeof(float))) {
                std::fprintf(stderr,"Logit mismatch variant %d\n",variant); return 1;
            }
            if(pass>=0) std::printf("%d,%d,%.6f\n",pass,variant,ms);
        }
        std::fflush(stdout);
    }
    moksha_close(ctx);
    std::fprintf(stderr,"All final logits identical to untiled prefill, rows=%zu vocab=%zu\n",ids.size(),ref.size());
    return 0;
#else
    (void)argc; (void)argv;
    return 5;
#endif
}
