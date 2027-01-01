/** Independent dyadic FP64 oracle for the x86 batched projection kernels.
 * Random codes, mixed zero masks, padded output strides, row and token tails.
 * No engine dequantisers or timing-based tolerances.
 */
#include "src/kernels/dispatch.h"
#include "src/core/topology.h"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace moksha;
#if defined(__x86_64__) || defined(_M_X64)
static bool check(GgmlType type,unsigned m) {
    constexpr unsigned n=7,k=512,stride=n+3;
    std::mt19937 rng(83);
    std::vector<block_q8_0> x(m*k/32),w8(n*k/32);
    std::vector<block_q8_K> xk(m*k/256);
    std::vector<block_q4_0> w4(n*k/32);
    std::vector<block_ptq1_0> wt(n*k/128);
    std::vector<block_q4_K> wk(n*k/256);
    std::vector<uint16_t> wh(n*k);
    std::vector<float> xf(m*k),y(m*stride,-777.f);
    std::vector<uint64_t> masks(m);
    for(unsigned i=0;i<m;++i) {
        masks[i]=i%4;
        for(unsigned j=0;j<k;++j) {
            auto& q=x[i*k/32+j/32];
            auto& a=xk[i*k/256+j/256];
            int v=(masks[i]>>(j/256))&1 ? 0 : int(rng()%31)-15;
            q.d=0x2400; q.qs[j%32]=int8_t(v);
            a.d=1.f/64; a.qs[j%256]=int8_t(v); a.bsums[(j%256)/16]+=v;
            xf[i*k+j]=v/64.f;
        }
    }
    for(auto& w:w4){w.d=0x2400;for(auto& q:w.qs)q=rng()&255;}
    for(auto& w:wt){w.d=0x2400;for(auto& q:w.qs)q=rng()&255;for(auto& q:w.qh)q=rng()&255;}
    for(auto& w:w8){w.d=0x2400;for(auto& q:w.qs)q=int(rng()%255)-127;}
    for(auto& w:wk){
        w.d=0x2400;w.dmin=0x2400;
        for(auto& q:w.qs)q=rng()&255;
        for(auto& q:w.scales)q=rng()&255;
    }
    const unsigned half=type==GgmlType::F16?0x2400:0x3c80;
    for(auto& h:wh)h=half|((rng()&1)<<15);
    const void* w=wh.data();
    if(type==GgmlType::PTQ1_0) w=wt.data();
    if(type==GgmlType::Q4_0) w=w4.data();
    if(type==GgmlType::Q8_0) w=w8.data();
    if(type==GgmlType::Q4_K) w=wk.data();
    avx2_gemm_batch_rows(get_optimal_kernels(),type,w,xf.data(),k,xk.data(),x.data(),
                         y.data(),stride,m,n,k,masks.data());
    for(unsigned t=0;t<m;++t)for(unsigned r=0;r<stride;++r){
        double ref=r<n?0:-777;
        for(unsigned j=0;r<n && j<k;++j){
            const unsigned ix=r*k+j;
            int a=0;
            if(type==GgmlType::Q4_0) a=((w4[ix/32].qs[j%16]>>(4*((j/16)%2)))&15)-8;
            else if(type==GgmlType::Q8_0) a=w8[ix/32].qs[j%32];
            else if(type==GgmlType::PTQ1_0) {
                const auto& v=wt[ix/128];
                const unsigned i=j%128;
                unsigned z=i<80?v.qs[i%16]:i<120?v.qs[16+i%8]:v.qh[i%2];
                unsigned digit=i<80?i/16:i<120?(i-80)/8:(i-120)/2;
                for(unsigned h=0;h<digit;++h)z=(3*z)%256;
                a=int(3*z/256)-1;
            } else if(type==GgmlType::Q4_K) {
                const auto& v=wk[ix/256];
                const auto* s=v.scales;
                const unsigned g=(j/32)%8;
                const int sc=g<4?s[g]&63:(s[g+4]&15)+16*(s[g-4]>>6);
                const int mn=g<4?s[g+4]&63:(s[g+4]>>4)+16*(s[g]>>6);
                a=sc*((v.qs[(g/2)*32+j%32]>>(4*(g%2)))&15)-mn;
            } else a=wh[ix]&0x8000?-1:1;
            ref+=double(a)*xf[t*k+j]/64.;
        }
        if(y[t*stride+r]!=float(ref)){
            std::fprintf(stderr,"type=%u M=%u token=%u row=%u got=%a expected=%a\n",
                unsigned(type),m,t,r,y[t*stride+r],ref);
            return false;
        }
    }
    return true;
}
#endif
int main(){
#if defined(__x86_64__) || defined(_M_X64)
    const auto& cpu=detect_cpu_features();
    if(!cpu.has_avx2 || !cpu.has_f16c || !cpu.has_fma3 || !cpu.has_bmi2)return 5;
#ifdef _WIN32
    _putenv_s("MOKSHA_PF_WIDE","1");
#else
    setenv("MOKSHA_PF_WIDE","1",1);
#endif
    for(auto type:{GgmlType::PTQ1_0,GgmlType::Q4_0,GgmlType::Q8_0,GgmlType::Q4_K,GgmlType::F16,GgmlType::BF16})
        for(auto m:{4u,7u,16u,28u,32u,33u,65u})if(!check(type,m))return 1;
    std::puts("FP64 exact: 6 formats x 7 widths, padded stride and mixed zero panels");
    return 0;
#else
    return 5;
#endif
}
