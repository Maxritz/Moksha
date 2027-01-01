# R3 cross-model prefill results

Nine out of eleven synthetic configurations had a positive paired timing signal. IQ3_S and Llama Q8_0 remained inconclusive. These are CPU engine measurements using generated fixtures. They do not predict speed for a particular real GGUF.

## Method

- Base was R2 with rows4 attention. Both binaries inherited IQ3_S x4 enabled, so the IQ3 case measures the incremental R3 changes only. Candidate also used WIDE, GDN, SHARED and ROUTED. The R3 shape diagnostic was added after timing and checked separately. Each pair compared the same GGUF bytes, token IDs, worker count and output against the frozen reference. No approximate attention or speculation.
- Linux virtual Intel Xeon Platinum 8573C, GCC 14.2, -O3, two compute threads. Each sample opened a context, warmed up once, reset KV, then timed the public prefill call for 256 deterministic token IDs with final logits. Loading, warmup, reset, verification and decode were excluded from timing. Each sample also compared every final logit and three teacher-forced decode steps byte-for-byte. A mismatch aborts the benchmark.
- Interleaved A/B, 30 pairs per case. Paired reduction is the median of 100 × (A − B) / A for matched pairs. This can differ in magnitude or sign from comparing the two independent medians. The interval is a deterministic 10,000-resample percentile bootstrap of paired reductions. The timing threshold requires more than 5% median improvement and a lower bound above zero. This is not a model quality or promotion verdict.
- Shared host noise was considerable. Several samples were under the preferred 50 ms duration, particularly IQ3_S. No baseline-vs-baseline noise calibration, hardware ceiling or full-model FP64 reference was available. Aggregate status is UNVERIFIED_REFERENCE.

| Fixture | Base median ms | R3 median ms | Paired reduction | 95% interval | Timing |
|---|---:|---:|---:|---:|---|
| Qwen3.5 GDN + MoE | 487.0 | 253.3 | 51.3% | 42.9% to 53.9% | faster |
| Qwen3 PTQ1_0 | 180.8 | 84.6 | 54.0% | 50.4% to 60.4% | faster |
| Qwen3 Q4_0 | 202.2 | 66.2 | 63.1% | 59.2% to 67.5% | faster |
| Qwen3.5 fused GDN Q4_K | 167.5 | 123.9 | 29.7% | 23.2% to 36.5% | faster |
| Qwen3 F16 | 172.4 | 88.0 | 50.1% | 46.0% to 53.5% | faster |
| Qwen3.5 split GDN Q4_K | 161.2 | 114.8 | 29.2% | 20.9% to 34.9% | faster |
| Qwen3 MoE Q4_K | 139.4 | 79.7 | 42.2% | 37.9% to 52.5% | faster |
| Qwen3.5 GDN PTQ1_0 | 412.2 | 155.9 | 63.7% | 63.2% to 68.0% | faster |
| Qwen3 IQ3_S | 59.8 | 58.5 | -5.6% | -13.5% to 8.5% | inconclusive |
| Qwen3 Q4_K | 63.3 | 51.8 | 19.8% | 8.4% to 31.3% | faster |
| Llama Q8_0 | 70.4 | 71.7 | 10.3% | -0.7% to 25.2% | inconclusive |

All fixtures have hidden width 512, eight query heads and four KV heads. Standard cases use two layers. Hybrid cases have three GDN layers and one attention layer. The MoE cases have eight experts and select two. The actual code in tests/pf_matrix.cpp specifies the projection types, geometry and input generator. PTQ1_0 exercises the codec in a generated Qwen-shaped model. It is not a reproduction of any specific Bonsai checkpoint.

## What was verified

- tests/test_pf_math.cpp checks independent FP64 results on constructed packed PTQ1_0, Q4_0, Q4_K, Q8_0, F16 and BF16 inputs for seven widths including tails and padded strides. The separate pf_compare oracle covers IQ3_S at nine widths. These tests use exactly representable scales and are deliberately narrower than exhaustive numerical validation.
- results/cross/gates.txt lists all selected test executables run with the switches enabled. lengths.txt records 39, 256 and 257 rows for all 11 cases. long.txt records the selected 1,724-token regression checks. The reference is R2 throughout these comparisons. Text or logits on a production model still require local testing.
- results/cross/bench.csv contains the paired raw data. summary.json includes medians, MAD, CV and intervals. The trace files are diagnostic runs and are excluded from timing claims. shape-demo.log shows the layer-level report on the hybrid fixture.
- Recompute summary statistics with `node tests/cross_stats.mjs results/cross/bench.csv`. To repeat the Linux experiment, first build libmoksha.a from R2, then run `bash scripts/replay_prefill.sh` with the path to that static library as its argument. See CROSS_MODEL.md for the Windows procedure.
