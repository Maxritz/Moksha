# Moksha Master Harness Spec (Line Tester)

## Purpose
A single master harness that tests the whole inference pipeline piece by piece.
At every stage we can load/swap a component implementation, run it with existing upstream/downstream pieces, and measure correctness + performance.

Goal: know exactly which piece is slow/broken before moving on.

## Design (pluggable line tester)

Pipeline (A -> B -> C -> D):

- **A. Load/plan/bind** — GGUF open, metadata, arch registry, tensor bind, arena plan, weight mapping.
- **B. Quant/pack/dequant** — per-quant dequant, quantize, pack/unpack, activation quant (Q8_K/Q8_0), layout transforms.
- **C. Compute kernels** — rmsnorm, rope, gemv/gemm, attention, ffn/moe, kv ops, sampler primitives.
- **D. End-to-end model** — prefill/decode/token loop on real models.

Each stage has:
- **Input contract** (what it consumes)
- **Output contract** (what it produces)
- **Reference implementation** (known-correct: scalar/ref or llama.cpp reference)
- **Candidate implementations** (scalar, AVX2, AVX-VNNI, NEON, Vulkan, AVX-512, OpenVINO, etc.)
- **Harness case** (fixed inputs/seeds/model slice)

## Piece interface (conceptual)

A piece is selectable by name at runtime:

```text
--stage B --piece q4_k --impl scalar|avx2|vnni|vulkan|ref
--baseline scalar
--candidate avx2
```

Rules:
- Same input -> compare output to reference/baseline.
- Same input -> measure perf.
- CPU first, then Vulkan for the same component, then next component.
- New backend (AVX-512/OpenVINO/etc.) is added as another `impl` for the same stage; no pipeline rewrite.

## Metrics (required per run)

Correctness:
- max abs diff / cosine / exact-match (per case)
- gate status (PASS/FAIL)

Performance:
- wall time (ns/us/ms)
- throughput (GB/s, elems/s, tok/s as applicable)
- bytes read/written
- calls/dispatches/tiles/streams
- threads used
- for model runs: prefill tok/s, decode tok/s, ms/token

Resource:
- RSS/arena bytes (where applicable)
- Vulkan device/queue/dispatch counts (where applicable)

## Report

For each run emit a table row:

```text
stage piece impl case threads  time_us  throughput  bytes  calls  max_diff  verdict
```

Also emit before/after comparison:

```text
baseline=scalar candidate=avx2  speedup=4.2x  max_diff=1e-5  PASS
```

If a candidate is faster, the report also shows upstream/downstream stage shares so we can see which feeding pipeline now limits throughput.

## Stage details

### A. Load/plan/bind
- Cases: small/medium/large GGUF, supported archs.
- Measure: open/parse/bind/plan time, bytes mapped/read, tensor count.
- Compare: engine vs llama.cpp load (where possible).

### B. Quant/pack/dequant
- Cases: every quant type, fixed shapes (e.g. 256x4096), fixed seeds.
- Measure: quantize us/GB/s, dequant us/GB/s, roundtrip error.
- Compare: scalar ref vs AVX2 vs NEON vs Vulkan vs external ref.

### C. Compute kernels
- GEMV/GEMM per quant, rmsnorm, rope, softmax/attn, swiglu, kv read/write, sampler.
- Measure: us, GB/s, bytes, calls.
- Compare: impls side-by-side on identical buffers.

### D. End-to-end
- Cases: supported models (Tiny-Moe, Llama-1B Q8_0, Bonsai PTQ1_0, s1-mini IQ3_S, Qwen2 IQ1_M, etc.).
- Measure: prefill/decode tok/s, ms/token, per-stage SHERLOCK breakdown.
- Compare: candidate pipeline vs baseline pipeline; optional llama.cpp reference.

## Pluggability rule (future backends)

Adding AVX-512/OpenVINO/another Vulkan backend means:
1. implement the same stage interface,
2. register as `impl=<name>`,
3. run harness with existing A/B/C/D pieces around it,
4. pass correctness + show before/after.

No ad-hoc benchmark scripts; the master harness is the gate.

## Existing tools to fold in

- `tools/moksha_kernel_harness.cpp` (GEMV/quant selfcheck + BW)
- `tools/moksha_component_harness.cpp` (component microbench)
- `tools/moksha_perf_harness.cpp` (model stage timing)
- `MOKSHA_TRACE=1` engine trace (per-op counters)
- `test_gateA_kernels` / `test_iq_kernels` (correctness)

These become stages/modes of the master harness.

## First implementation slice

1. Master CLI skeleton (`moksha-harness`) with stages A-D and `--impl/--baseline/--candidate`.
2. Stage B: quant/dequant/gemv for all existing quants (uses current kernel table).
3. Stage C: rmsnorm/rope/quantize/swiglu/attn.
4. Stage D: model prefill/decode with SHERLOCK breakdown.
5. Vulkan impl slots for the same stages (probe + Q8_0 first quant kernel).
