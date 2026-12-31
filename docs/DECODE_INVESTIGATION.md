# Moksha decode investigation: corrected per-token breakdown

## Scope
One vCPU, shared VM, Q4_K dense-large fixture, resident regime. Everything below is for that setup only. Timings on virtualised/shared hosts are not comparable to bare metal.

## Correction
The earlier claim that decode attention projections run at about 2.2 GB/s was wrong. It came from dividing cumulative counters by the wrong token count.

## Corrected per-token breakdown (n=2, this run)
Using per-interval deltas from the phase trace (no dispersion repeated in this run; rerun with `--repeat 5` before relying on two significant figures):

| Component | Per token | Weight bytes (computed) | Effective rate |
|---|---:|---:|---:|
| qkv projection | 5.8 ms | ~28 MB | 4.9 GB/s |
| wo projection | 2.9 ms | ~14 MB | 4.9 GB/s |
| dense FFN | ~24 ms | ~118 MB | ~4.9 GB/s |
| logits | 0.9 ms | ~4.7 MB | ~5.2 GB/s |
| KV read-out | 2.0 ms | n/a | n/a |
| other (norms, RoPE, residuals, sampling) | ~3 ms | n/a | not measured separately |

The measured sum is about 36 ms per token, close to the 38.6 ms measured end-to-end. Weight-streaming components run at about the same rate (~4.9 GB/s). There is no single hot spot in the attention path.

Bytes note: FFN bytes are computed as 3 x (1024 x 2816) x 0.5625 B x 24 layers (~117 MB), not counted from the engine.

## What limits decode on this core
- Cold-streaming Q4_K GEMV: about 5 GB/s, using 24 distinct matrices as a real pass does. Each shape (1024x1024, 512x1024 / 512x2816 paths as applicable) showed the same rate.
- Software prefetch of the next matrix made things worse: 5.1 to 4.2 GB/s. Prefetching the whole matrix at once is a crude test, not proof that prefetch cannot help.

Working hypothesis (approximate, not proven): on this core, compute and memory are partly serialized. Time per byte is about 1/8.2 + 1/9 = 0.233 ns/B, which predicts about 4.3 GB/s; observed is 4.9 GB/s. The 8.2 GB/s figure is an in-cache rate (approximation, not a component measurement), and L3 size was not checked, so small-shape cold rates may include cache hits. If the hypothesis holds, decode speed on one core is set mostly by the dot kernel's instruction cost, not by DRAM alone. Confirming it needs hardware performance counters, which this sandbox does not expose.

Decode runs at roughly 55% of the streaming ceiling: about 27 tok/s measured against about 50 tok/s predicted from 9 GB/s and 165 MB per token.

## Prefill
About 80 tok/s was observed. This is roughly consistent with ~29 GFLOP/s-equivalent (bench convention, unverified); the MACs/cycle figure was not checked. The batched prefill path was not measured at pp=256. Batching may help, but per-weight unpack and reduction work is still expected per token group (hypothesis).

## Quant coverage (per-type GEMV, 1024x1024, engine kernel table; descending)
| Type | GB/s |
|---|---:|
| Q8_0 | 19.2 |
| Q4_K | 8.4 |
| Q6_K | 7.2 |
| IQ4_XS | 5.9 |
| Q5_K | 5.7 |
| Q2_K | 4.3 |
| TQ2_0 | 4.0 |
| Q3_K | 3.8 |
| Q4_0 | 3.7 |
| TQ1_0 | 1.4 |
| IQ3_XXS | 0.56 |
| IQ3_S | 0.55 |
| IQ2_S | 0.47 |
| IQ2_XS | 0.43 |
| IQ2_XXS | 0.37 |

IQ2/IQ3 types run at 0.37-0.56 GB/s, roughly 15 to 22 times slower than Q4_K. Q4_0 at 3.7 GB/s is about 2.3 times slower than Q4_K.

## Not yet tested / not isolated
- Multi-core. Thread pool, tile sizes, and oversubscription are untested; they could matter, but nothing here shows that.
- Vulkan. No GPU here.
- Whether IQ slowness is dominated by the scalar path or the sign-building loop (not isolated).
- Whether Q4_0 slowness is dominated by horizontal reduction or software fp16 conversion (not isolated).

## Next steps
1. Run `perf stat` for cycles, instructions, and cache misses on the cold GEMV to test the serialization hypothesis.
2. If the serialization hypothesis holds, shorten the Q4_K dot instruction path.
3. Measure threads 1, 2, 4, 8 for decode and prefill on a multi-core machine.
4. Fix IQ2/IQ3 with real SIMD kernels, or at least a table-driven scalar path.

## Files
- `moksha_build_fixes.patch`: three build fixes (self-recursive CLOSESOCK, missing lambda target attribute, iq_quantize.cpp missing from the Makefile).
- `moksha_ffn_trace_timer.patch`: FFN timer printed under `MOKSHA_TRACE=1` (diagnostic only).
- `experiments/`: four microbenchmarks (`gemv_shape`, `gemv_cold`, `gemv_cold_pf`, `gemv_types`). Build against `build/libmoksha.a` (no binaries committed).
