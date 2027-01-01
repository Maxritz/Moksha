/** @file Verify batched causal attention against independent one-row calls.
 * Optional argument is the thread count for a 1724-row, one-layer timing run.
 * Bytes count inputs and outputs once, excluding internal KV traffic.
 */
#include "src/kv/kv_cache.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
using namespace moksha;
static bool check(ThreadPool& pool, unsigned d, unsigned n, unsigned heads,
                  unsigned kvh, moksha_kv_mode_t mode, unsigned batch, bool bench) {
    StaticArena arena;
    ModelHParams hp{};
    hp.n_layers=1; hp.n_heads=heads; hp.n_kv_heads=kvh; hp.head_dim=d; hp.d_model=d*heads;
    KvCache kv;
    if (!arena.init(64u<<20) || !kv.init(hp,n,mode,arena)) return false;
    const auto& kt=get_optimal_kernels();
    std::mt19937 rng(77);
    std::vector<float> q(n*d*heads), k(n*d*kvh), v(k.size()), out(q.size()), ref(q.size());
    for(auto* a : {&q,&k,&v}) for(auto& x:*a) x=(int(rng()%2001)-1000)*0.002f;
    arena.freeze();
    double times[5]{};
    for(unsigned pass=0;pass<(bench?6u:1u);++pass){
        double ms=0;
        for(unsigned b=0;b<n;b+=batch){
            unsigned rows=std::min(batch,n-b);
            for(unsigned i=b;i<b+rows;++i)
                kv.store_kv(0,i,&k[i*d*kvh],&v[i*d*kvh]);
            auto t=std::chrono::steady_clock::now();
            kv.attention_decode_batch(0,b,rows,kt,pool,&q[b*d*heads],&out[b*d*heads]);
            ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
            if(!pass) for(unsigned i=b;i<b+rows;++i)
                kv.attention_decode_batch(0,i,1,kt,pool,&q[i*d*heads],&ref[i*d*heads]);
        }
        if(std::memcmp(ref.data(),out.data(),out.size()*sizeof(float))){
            for(size_t i=0;i<out.size();++i) if(std::memcmp(&ref[i],&out[i],4)){
                std::fprintf(stderr,"Mismatch d=%u row=%zu index=%zu %a vs %a\n",d,i/(d*heads),i,ref[i],out[i]); break;
            }
            return false;
        }
        if(pass) times[pass-1]=ms;
    }
    if(bench){
        std::sort(times,times+5);
        std::printf("mode=%d d=%u threads=%u calls=%u bytes=%zu median_ms=%.3f rows/s=%.1f\n",
            int(mode),d,pool.num_threads(),(n+batch-1)/batch,8*(q.size()+k.size()),times[2],1000*n/times[2]);
    }
    return true;
}
int main(int argc,char** argv){
    if (!std::getenv("MOKSHA_PF_TILE4")) {
#ifdef _WIN32
        _putenv_s("MOKSHA_PF_TILE4","1");
#else
        setenv("MOKSHA_PF_TILE4","1",1);
#endif
    }
    ThreadPool pool;
    if(!pool.init(argc>1?std::atoi(argv[1]):2)) return 1;
    for(auto mode:{MOKSHA_KV_ROTO4,MOKSHA_KV_FP16}){
        for(unsigned d:{32,64,96,128,256}) {
            if(!check(pool,d,317,6,2,mode,32,false)) return 2;
            // The engine's prefill chunk is 64 (src/vm/engine.h kPrefillChunk);
            // exercise that width on the tile path too (chunks at base_pos>=64).
            if(!check(pool,d,317,6,2,mode,64,false)) return 2;
        }
        if(argc>1) for(unsigned d:{64,128})
            if(!check(pool,d,1724,8,4,mode,32,true)) return 3;
    }
    std::puts("PASS bitwise batch vs single row");
}
