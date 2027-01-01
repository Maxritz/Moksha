/** Cross-family prefill regression driver. Build against each revision separately.
 * verify writes all final logits plus three teacher-forced decode steps.
 * benchmark writes one timed prefill after an untimed warmup.
 */
#include "tests/synthetic_gguf.h"
#include "include/moksha.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace moksha;
int main(int argc,char** argv){
    if(argc<4) return 3;
    std::string id=argv[2];
    if(!std::strcmp(argv[1],"create")){
        test::SynthModelSpec s{};
        s.arch="qwen3"; s.n_layers=2; s.d_model=512; s.n_heads=8;
        s.n_kv_heads=4; s.head_dim_override=64; s.n_ff=1536; s.n_experts=0;
        if(id=="llama"){s.arch="llama";s.weight_type=GgmlType::Q8_0;}
        else if(id=="iq3") s.weight_type=GgmlType::IQ3_S;
        else if(id=="ptq") s.weight_type=GgmlType::PTQ1_0;
        else if(id=="q40") s.weight_type=GgmlType::Q4_0;
        else if(id=="f16") s.weight_type=GgmlType::F16;
        else if(id=="moe"){s.arch="qwen3moe";s.n_experts=8;s.n_ff_exp=512;s.expert_type=GgmlType::Q4_K;}
        else if(id=="gdn" || id=="split" || id=="gdnptq" || id=="gdnmoe"){
            s.arch="qwen35";s.gdn_stride=4;s.n_layers=4;
            s.include_full_gdn=true;s.gdn_real_geometry=true;s.fused_gdn_layout=id!="split";
            if(id=="gdnptq") s.weight_type=GgmlType::PTQ1_0;
            if(id=="gdnmoe"){s.arch="qwen35moe";s.n_experts=8;s.n_ff_exp=512;}
        } else if(id!="dense") return 3;
        return !test::write_synthetic_model_gguf(argv[3],s);
    }
    if(argc<7) return 3;
    moksha_config_t cfg{}; moksha_default_config(&cfg);
    cfg.n_compute_threads=std::atoi(argv[4]); cfg.enable_speculative=false;
    moksha_context_t* c=nullptr;
    if(moksha_open(argv[3],&cfg,&c)!=MOKSHA_OK) return 4;
    std::mt19937 rng(121);
    std::vector<int32_t> ids(std::atoi(argv[5]));
    for(auto& t:ids)t=3+rng()%250;
    std::vector<float> out(moksha_vocab_size(c));
    const bool bench=!std::strcmp(argv[1],"benchmark");
    if(bench){
        if(moksha_prefill(c,ids.data(),ids.size(),out.data())!=MOKSHA_OK)return 4;
        moksha_reset_kv(c);
    }
    const auto start=std::chrono::steady_clock::now();
    if(moksha_prefill(c,ids.data(),ids.size(),out.data())!=MOKSHA_OK)return 4;
    const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    auto* f=std::fopen(argv[6],"wb");
    if(!f)return 3;
    for(int j=0;j<4;++j){
        if(j && moksha_decode_step(c,12+j,out.data())!=MOKSHA_OK)return 4;
        for(auto x:out)if(!std::isfinite(x))return 1;
        if(std::fwrite(out.data(),sizeof(float),out.size(),f)!=out.size())return 3;
    }
    std::fclose(f);
    if(bench)std::printf("%.6f\n",ms);
    moksha_close(c);
}
