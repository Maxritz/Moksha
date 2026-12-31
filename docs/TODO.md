# Moksha TODO

**Primary TODO (piece-by-piece, Doxygen-style audit):** `docs/COMPONENT_AUDIT.md`  
Each component is an absolute piece with a harness/test measuring time, bytes, throughput, calls/streams, correctness. No component is "done" without a harness number.

## Scope (all pieces)
Every model type, every quant format, speculation/draft quantization, tokenizer, KV, attention, MoE/dense FFN, sampler, loader, server — CPU then GPU Vulkan for each component. Piece by piece.

## Workflow (per component, agnostic)
1. Baseline impl: implement/reference-compare, harness (time/bytes/throughput/calls/streams), correctness.
2. Candidate impl(s): same component/stage contract, any backend, harness, correctness vs baseline.
3. Record before/after, keep fastest correct.
4. Next component.

## References (use all, compare approaches, pick fastest/lowest-latency correct combo)
`C:\Users\rr\Desktop\sources\` (veltra-public, betelgeuse/ggml, llama.cpp, Strata, Edge0, bloodplugs, etc.). For each component, compare reference methods/approaches and keep the fastest correct one with before/after evidence.
Use `llama.cpp` binaries for reference logits/speed comparisons (same model/quant/settings) when validating correctness and performance.
For Vulkan/RDNA2 (and other backends), also check online/reference implementations beyond llama.cpp (llama.cpp Vulkan was not optimized for RDNA2).

## Active blockers / decisions
- IQ2_M / IQ3_M: no verified GGML layout/dequant/quantize reference found in local sources (betelgeuse/llama.cpp/bloodplugs/Edge0/Strata). Need reference/path.
- AVX2/NEON fast paths for new IQ types: IQ3_S AVX2 attempt regressed 0.77x and was reverted; needs proper SIMD design.
- "Fastest possible" target/metric: confirm target model + metric for before/after decode proof (e.g. Tiny-Moe decode tok/s 4T/12T, or Llama-3.2-1B Q8_0 4T).

