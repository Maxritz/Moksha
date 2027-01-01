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


## CPU prefill regression, 2027-01-01

- PF-ROW4 and PF-GROUP. Restored four-row default. Grouped mode uses bounded worker stack scratch. See results/prefill/gates.txt and verify1724.txt.
- PF-IQ3-X4. Independent FP64 IQ3_S test with 9 widths and random packed indices. See tests/pf_compare.cpp and results/prefill/verify.log.
- PF-ENGINE-1024. See results/prefill/engine.csv and summary.json. Full engine UNVERIFIED_REFERENCE. Pending real s1-mini paired runs, calibrated ceiling and independent full-model reference before promoting either candidate.

## R3 CPU prefill

PF-CROSS-256 covers eleven synthetic configurations at 30 pairs each. See RESULTS.md and results/cross/bench.csv. PF-MATH-42 covers six projection types and seven widths. PF-LENGTHS covers 33 short and boundary comparisons and five long checks. All matched R2 logits. Keep the new model-dependent paths gated pending production model parity, an independent model reference, calibration and Ryzen measurements. IQ3_S and Q8_0 timings are unresolved. MLA projections, NextN replay, sparse attention and low-occupancy routed experts still require separate measurements.
