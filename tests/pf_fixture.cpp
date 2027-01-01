/** Generate a deterministic, dense, two-layer IQ3_S engine fixture. */
#include "tests/synthetic_gguf.h"
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    moksha::test::SynthModelSpec s{};
    s.arch="qwen3"; s.n_layers=2; s.n_heads=8; s.n_kv_heads=4;
    s.n_experts=0; s.d_model=512; s.n_ff=1536; s.head_dim_override=64;
    s.weight_type=moksha::GgmlType::IQ3_S;
    return !moksha::test::write_synthetic_model_gguf(argv[1],s);
}
