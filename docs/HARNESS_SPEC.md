# Moksha Master Harness Spec (Line Tester)

> **Revision 0.3.** Adds review-driven normative sections (end of file, Rev 0.3 additions); they win over earlier text. Rev 0.2 changes retained. **Revision 0.2.** Harness-owned verify; one adapter ABI; canonical case IDs and tolerance JSON; split exit codes; noise-aware regression gate; gated boundary checksums; numerics and determinism rules; power/host capture; adapter sandbox; coverage formula and scope tiers. Breaking: adapter `verify()` removed; case IDs use shape tokens.

## Purpose
A single master harness that tests the whole inference pipeline piece by piece.
It is **backend-agnostic**: any implementation (CPU SIMD variant, GPU API, accelerator, reference, external runtime) is a "piece" that plugs into the same stage contract.
At every stage we can load/swap a piece, run it with existing upstream/downstream pieces, and measure correctness + performance.

Goal: know exactly which piece is slow/broken before moving on.

## Design (pluggable line tester, agnostic)

Pipeline (A -> B -> C -> D -> E):

- **A. Load/plan/bind** — GGUF open, metadata, arch registry, tensor bind, arena plan, weight mapping.
- **B. Quant/pack/dequant** — per-quant dequant, quantize, pack/unpack, activation quant (Q8_K/Q8_0), layout transforms.
- **C. Compute kernels** — rmsnorm, rope, gemv/gemm, attention, ffn/moe, kv ops, sampler primitives.
- **D. Runtime/engine** — threadpool, arena, kv cache, prefill/decode loop, dispatch.
- **E. End-to-end model** — real model prefill/decode/token loop.

Each stage has:
- **Input contract** (what it consumes)
- **Output contract** (what it produces)
- **Reference implementation** (known-correct baseline for that stage)
- **Candidate implementations** (any backend/impl; not limited to any one)
- **Harness case** (fixed inputs/seeds/model slice)
- **JTAG/probe points** (named measurement points, backend-agnostic)

## Piece interface

```text
harness run --case C.gemv.q4_k.m256n1k4096.warm.t4 --impl scalar --threads 4
```

Rules:
- Same input -> compare output to reference/baseline.
- Same input -> measure perf.
- Any backend can be plugged in as `impl=<name>`; no pipeline rewrite.
- Candidate runs with existing upstream/downstream pieces: `A(existing) -> B(existing) -> C(new) -> D(existing)`.
- Per component: baseline impl -> candidate impl(s) -> keep the Pareto-best correct candidate that also passes the end-to-end gate -> next component.

## Piece contract (required)

Every piece implements the canonical adapter ABI (see "Adapter ABI (canonical)"): `describe`, `supports`, `prepare`, `run`, `measure`, `cleanup`.
Pieces do NOT implement verify. The harness compares output to the reference and owns the verdict.

Perf numbers are invalid unless verify passes.

## Observability (ideology)

- **Very light tracing**: tracing is gated/off by default; enabled only when requested (e.g. `MOKSHA_TRACE=1`). No hot-path overhead when off. Boundary checksums are gated by the same flag.
- **Nice telemetry block** (always-available summary, human-readable, backend-agnostic): context/KV/layer passes, prefill tok/s+ms, decode tok/s+ms, memory/arena used/cap, cache hits/misses/cold IO, speculation accepted, policy counters, route digest.
- **Deep trace on demand**: per-op/per-stage JTAG counters (bytes, calls, us, %) only when tracing enabled.

Example telemetry shape:

```text
--- Telemetry ---
  Context         : 4096 tokens (KV 46.45 MiB) | layer passes/token: 12 | loop x1
  Prefill         : 130 tok in 1396.01 ms (93.1 tok/s)
  Decode          : 31 tok in 785.31 ms (39.5 tok/s)
  Memory          : 49.94 MiB used / 200.30 MiB cap
  Cache           : L hits 1006/1008 | P hits 792, misses 0 | Cold I/O 0.00 MiB
  Speculation     : 23 verify steps | 8 accepted tokens
  Route Digest    : ...
```

## Metrics (required every run)

Correctness:
- max abs diff / cosine / exact-match / token match
- PASS/FAIL + tolerance mode

Performance:
- wall time ns/us/ms (median/min/p95/mean/stddev/CV%/n, warmup excluded)
- throughput (GB/s, elems/s, tok/s)
- bytes read/written
- calls/dispatches/tiles/streams
- threads / affinity
- prefill tok/s, decode tok/s, ms/token, TTFT, ITL p50/p95 (model runs)

Resources:
- arena/RSS bytes
- transfer bytes (host<->device)
- device/queue/dispatch counts (GPU/accelerator)
- GPU timing: device timestamp `kernel_ns` and host `submit_sync_ns` reported separately. Never CPU wall time alone.

## JTAG / probe points (global)

| JTAG | Where | What to capture |
|---|---|---|
| J-LOAD | GGUF open/parse/map | file bytes, parse ms, tensor count, mmap/open mode |
| J-PLAN | plan/bind/arena | arena bytes, kv bytes, scratch bytes, regime, bind ms |
| J-QUANT | quantize/dequant/pack | type, rows, cols, bytes in/out, us, GB/s, max_diff |
| J-GEMV | gemv/gemm dispatch | type, M/N/K, bytes, calls, us, GB/s, threads, tile size |
| J-ATTN | attention kernel | heads, head_dim, seq, kv_len, bytes, us, tok/s eq |
| J-FFN | dense/MoE ffn | layer, expert count, active experts, bytes, us, dispatches |
| J-KV | kv store/fetch | layer, seq pos, bytes, us, hit/miss |
| J-NORM | rmsnorm/layernorm | d, bytes, us, GB/s |
| J-ROPE | rope | heads, dim, pos, us |
| J-ACT | activation/quant_act | n, type, us, GB/s |
| J-SAMPLE | tokenizer/sampler | tokens/s, us/token, determinism |
| J-TP | threadpool | dispatch count, wait/futex, barrier us, idle us |
| J-STEP | decode/prefill step | prefill tok/s, decode tok/s, ms/token, per-stage % |
| J-MEM | alloc/copy/transfer | bytes, us, src/dst kind |
| J-DEVICE | GPU/accelerator (was J-VK) | init, device, pipeline, dispatch, bytes, us, correctness vs CPU; backend fields optional |

Probe record schema: `{name, stage, component, impl, case, bytes_in, bytes_out, calls, ns, checksum, aux}` plus the event fields in R13.

## Case model (deterministic)

Each case declares:
- `id`, `stage`, `component`, `quant` or `model`
- `model_sha256` for model cases. Display name is optional. Local paths live in env.json only, never in the baseline key.
- generator: seed, shape, distribution, alignment
- reference impl (float64 oracle preferred, see Numerics & determinism)
- tolerance: canonical JSON below. CLI shorthand `exact | abs:<e> | ulp:<n> | cosine:<min> | token_equal` parses to it.
  - `{"mode":"exact"}`, `{"mode":"abs","max":e}`, `{"mode":"ulp","max":n}`, `{"mode":"cosine","min":c}`, `{"mode":"token_equal"}`
- accepted layouts/conversions (conversions are measured stages)
- runs: `warmup`, `measure`, `max_runs` (auto-extend on high CV)

## Numerics & determinism

- Reference hierarchy: (1) float64 dequant-then-matmul oracle for quant kernels; (2) scalar reference impl for stage-level checks; (3) external runtime (llama.cpp) for logits/token sanity only. Matching only the scalar kernel does not prove correctness against the oracle.
- Record accumulation dtype per impl and FP flags (FMA on/off, FTZ/DAZ, rounding mode) in env.json.
- Same impl, same threads, run twice: outputs must be bit-identical, else `NONDETERMINISTIC`.
- Same impl, different thread counts: may differ only within tolerance. Case declares `reduction: fixed|thread_dependent`; thread_dependent cases use the tolerance accordingly.
- Canonical output bytes (used for checksums): little-endian, row-major, declared dtype.


## Report

Row:

```text
stage component impl case threads time_us throughput bytes calls streams max_diff verdict
```

Before/after:

```text
baseline=scalar candidate=avx2 speedup=4.2x max_diff=1e-5 PASS
upstream_share=... downstream_share=... bottleneck=...
```

The report must answer: **Is it correct? Is it faster? Where did time go? Which upstream/downstream stage now limits it?**

Verdicts (Rev 0.3 set; replaces the Rev 0.2 list):
- `PASS`: verify ok, no perf claim made or no regression beyond noise.
- `FAIL`: verify failed. See failure taxonomy.
- `IMPROVEMENT_CONFIRMED`: verify ok and paired CI excludes 0 with effect above threshold.
- `PERF_REGRESSION`: verify ok and paired CI excludes 0 with slowdown above threshold.
- `INCONCLUSIVE_NOISE`: verify ok, perf delta not statistically resolved. Not a win, not a regression.
- `ENVIRONMENT_MISMATCH`: baseline and run are not in the same comparable group. No perf verdict.
- `UNVERIFIED_REFERENCE`: no O0/O1/O2 reference available. Never PASS.
- `UNVERIFIED_COVERAGE`: case ran but its coverage dimension is not declared complete.

## Component-wise sections (what to test)

### 1. PAL / platform
Components: `pal.h`, `pal_windows.cpp`, `pal_linux.cpp`, `pal_android.cpp`
- JTAG: J-LOAD, J-TP, J-MEM.
- Test: monotonic_ns resolution/overhead; aligned alloc/free; file open/map/read/close; futex wait/wake latency; thread yield/sleep accuracy.
- Inputs: buffer sizes 4KB..256MB, thread counts 1..12.
- Pass: correct alignment, no leaks, monotonic clock, stable latency numbers.

### 2. Core types/topology/threadpool/arena
Components: `types.h`, `topology.cpp`, `threadpool.cpp`, `arena.cpp`, `telemetry.cpp`, `route_digest.cpp`
- JTAG: J-TP, J-PLAN, J-MEM.
- Test: fp16/bf16 roundtrip; ggml_row_bytes for all types; CPU feature detect; threadpool empty-task dispatch, barrier, scaling; arena alloc/reset/freeze/peak.
- Metrics: ns/op, us/dispatch, waits/token, bytes/arena.
- Pass: exact type sizes, correct CPU flags, no deadlock, expected scaling.

### 3. Config/binding
Component: `binder.cpp`
- JTAG: J-PLAN.
- Test: config parse/bind, invalid values, defaults.
- Pass: correct config, no hot-path cost.

### 4. GGUF/model load
Components: `gguf_reader.cpp`, `arch_registry.cpp`, `gguf_writer.cpp`, `bitplane_pack.cpp`, `tokenizer_retarget.cpp`
- JTAG: J-LOAD, J-PLAN.
- Test: parse GGUF header/metadata/tensors; arch detection; tensor contract; bitplane pack/unpack; writer roundtrip.
- Inputs: all local models (supported + unsupported matrix).
- Metrics: parse ms, bytes read, tensors, unsupported reason.
- Pass: supported models load/plan; unsupported give clear reason.

### 5. Tokenizer / sampler / decoder
Components: `tokenizer.cpp` (encode+decode), `sampler.cpp`, `bpe_train.cpp`, `eval_corpus.cpp`
- JTAG: J-SAMPLE.
- Test: tokenizer encode, tokenizer decode, roundtrip, long prompt, special tokens; sampler greedy/topk/topp/temp/minp/repeat penalty; deterministic seed.
- Metrics: tokens/s, us/token, bytes/s, allocs.
- Pass: deterministic for fixed seed; encode/decode roundtrip exact on canonically normalised text (normalisation defined per tokenizer in its reference spec).

### 6. Kernels (CPU) — per quant
Components: `ref_scalar.cpp`, `quant_act.cpp`, `iq_quantize.cpp`, `gemv_vnni.cpp`, `gemv_lut_pshufb.cpp`, `attn_avx2.cpp`, `swiglu_fused.cpp`, `dispatch.cpp`
- JTAG: J-QUANT, J-GEMV, J-ATTN, J-ACT, J-NORM, J-ROPE.
- Test all quants: Q4_0,Q4_1,Q5_0,Q5_1,Q8_0,Q2_K,Q3_K,Q4_K,Q5_K,Q6_K,Q8_K,IQ2_XXS,IQ2_XS,IQ2_S,IQ3_XXS,IQ3_S,IQ1_S,IQ1_M,IQ4_NL,IQ4_XS,TQ1_0,TQ2_0,IQ2_M,IQ3_M (when ref available), F16/F32/BF16 paths used.
- Per quant tests: dequant correctness, quantize roundtrip, gemv correctness scalar vs candidate, gemv throughput GB/s, prefill dot/gemm path.
- Per component tests: rmsnorm, rope, attn decode, swiglu/act fused.
- Pass: max_diff within tolerance, no regression.

### 7. Vulkan/GPU/accelerator — per same component
Components: `vk_loader.cpp`, `vk_uma_ctx.cpp`, `vk_spirv_gemm.h`, `vk_expert_affinity.cpp` (and future backends)
- JTAG: J-DEVICE plus same J-QUANT/J-GEMV/J-ATTN as CPU.
- Test: probe/init; buffer/upload; quantized GEMV/GEMM per quant; correctness vs CPU scalar; dispatch overhead.
- Metrics: device us, GB/s, dispatch count, transfer bytes.
- Pass: matches reference; measured speedup or explained fallback.

### 8. KV cache
Components: `kv_cache.cpp`, `kv_fetch.cpp`, `turbo_roto_kv.cpp`, `dual_band.cpp`
- JTAG: J-KV.
- Test: append/readback, long context, layout, fetch block, roto/turbo transform correctness.
- Metrics: bytes/token/layer, us/op.

### 9. MoE / dense FFN
Components: `moe_exec.cpp`, `expert_index.cpp`, `expert_policy.cpp`, `logical_cache.cpp`, `physical_store.cpp`, `dense_pingpong_store.cpp`, `predictor.cpp`, `embed_stream.h`
- JTAG: J-FFN, J-TP.
- Test: router logits, top-k/select, expert load/cache, expert gemm up/down, activation, reduce, shared expert, dense FFN, cache hit/miss, ping-pong overlap.
- Metrics: active experts, bytes, us, dispatches, overlap %, tokens/s impact.

### 10. VM/engine
Components: `engine.cpp`, `binding_spec.cpp`, `bytecode.cpp`, `tensor_accounting.cpp`, `drafter_capture.cpp`, `layer_trace.cpp`
- JTAG: J-STEP + all upstream JTAGs.
- Test: open/plan/bind, prefill, decode, speculative decode, trace overhead on/off.
- Metrics: ms/stage, tok/s, per-op %, dispatches/token.

### 11. ARD
Components: `ard_directory.cpp`, `ard_sketch.cpp`
- JTAG: J-FFN/J-STEP.
- Test: update/query cost, memory, correctness.

### 12. Server
Components: `http.cpp/http_win32.cpp`, `openai_server.cpp`, `chat_template.cpp`, `json.cpp`
- JTAG: J-STEP/network.
- Test: parse/render, request latency, streaming, concurrency.

### 13. End-to-end matrix
- All supported models: prefill/decode tok/s, memory, correctness smoke.
- Unsupported archs: explicit report.
- Reference compare: llama.cpp where available (and note backend-specific caveats).

## CLI (normative)

```text
harness list [--stage <A|B|C|D|E>] [--component <name>] [--impl <name>]
harness show --case <case_id>
harness run --case <case_id> --impl <name> [--threads N] [--affinity <list>] [--cache cold|warm] [--runs N] [--warmup N] [--out <dir>]
harness compare --case <case_id> --baseline <impl> --candidate <impl> [--threads N] [--runs N] [--warmup N] [--out <dir>]
harness pipeline --model <path|id> --swap <stage.component=impl>[,...] --baseline <impl|default> [--threads N] [--out <dir>]
harness report --in <run_dir|report.json> [--md <file>]
harness baseline save --in <run_dir> --name <baseline_name>
harness baseline check --in <run_dir> --against <baseline_name> [--threshold-pct N]
```

Defaults (normative): `--threads=1` (unless case sets), `--warmup=2`, `--runs=10`, `--cache=warm`, `--out=./harness_runs/<timestamp>_<case_id>/`, `--threshold-pct=5`.

## Feature integration workflow (external or internal)

1. **Map**: flow chart + component map to stage contract (A-E).
2. **Research queue**: record feature/ref/benefit/risk.
3. **Harness first**: add case, baseline, candidate; verify correctness + measure perf/bytes/latency.
4. **Integrate**: wire into engine only after harness/gate pass.
5. **Expose config**: add CLI flag/env/config with default and scope.
6. **Docs**: update `docs/USER_GUIDE.md` with “switch does X, default Y, use when Z” + example command.
7. **Re-measure**: end-to-end before/after; promote only through the gates in R21.

## No band-aids (rewrite markers)

When a case shows structural overhead/wrong design, mark it. Markers expire: each must be cleared by a before/after measurement in the same milestone, or escalated to the owner.

Marker format:

```text
BANDAID WONT BE OK. REWRITE THIS BIT.
reason: <measured evidence>
scope: <component/stage>
replacement: <what the rewrite must provide>
evidence: <JTAG case IDs + report paths; required, marker is invalid without it>
```

Known rewrite candidates (evidence required before/after):
- Tiny-Moe decode path: 7x overhead-dominated vs bytes/BW ceiling (dispatch/call/barrier overhead) — rewrite dispatch/exec path, not micro-tweaks.
- IQ AVX2 kernels: prior attempt regressed (0.77x) — rewrite SIMD design, not buffer/hsum patch.
- Vulkan quant path: F32-only/probe today — rewrite/add quantized kernel path, not glue.
- Harness: currently scripts, not master line tester — build the harness as specified.

## Rule
No component is "done" without: baseline harness + candidate harness + correctness + before/after numbers.


## Research queue (per component)

For each component, keep a research section. Do not mix research notes into implementation; the section stays until the item is tested/landed or rejected with evidence.

Template:

```text
Component: <name>
Question: <what we need to improve/fix/add>
Sources:
  - arxiv/paper: <title/link/notes>
  - reference impl: <llama.cpp/veltra/vLLM/SGLang/other>
  - online note: <RDNA2/Vulkan/backend caveat>
Findings:
  - <method/approach> -> <expected benefit> -> <risk>
Candidates to add:
  - [ ] <impl/feature> (adapter: <name>) - test case: <id>
Decision:
  - keep/reject/defer + before/after evidence
```

Rules:
- Every “found item” becomes a candidate with a case ID.
- No candidate is “done” until harness correctness + perf numbers exist.
- External refs (llama.cpp, veltra, vLLM, SGLang, basalt, magnitude, strata, etc.) are compared through the same contract.

## Engine completeness map (all items are harness concerns)

All engine-building items must map to a stage/case: hardware/runtime/SDK discovery, model ingest/load, tokenizer/prompt, numerics/kernels, execution (embed/KV/attn/FFN/MoE/logits/decode), speculative decode, runtime/scheduling/memory, backends/transfers/fallbacks, server/API, correctness/observability, perf/regression, build/packaging.
No engine item exists outside the harness; if it exists, it has a case.

## Coverage expansion (4% -> 99% target)

### Case taxonomy (must cover all)
- **Micro:** one op, one shape, fixed seed.
- **Slice:** layer-slice / pipeline-slice (A->B, B->C, C->D).
- **Model:** real GGUF prefill/decode.
- **System:** server/streaming/batching/concurrency.
- **Reference:** external runtime comparison (llama.cpp/veltra/vLLM/SGLang/other) as adapter.

### Matrix dimensions
- Quant: all GGUF quants (Q*, K-quants, IQ*, TQ*, PQ*, F16/F32/BF16).
- Shape: small/medium/large; decode (N=1, or N=B batched sequences) + prefill (N>1). Semantics per R5.
- Threads: 1/2/4/6/12/N; pinned/unpinned.
- Cache state: cold/warm.
- Layout: contiguous/strided/packed; alignment variants.
- Backend impl: any registered adapter.
- Model: tiny/small/medium/large; dense/MoE; supported archs.

### Boundary contracts
- Every stage declares input/output tensor format, dtype/quant, layout, alignment, ownership.
- Harness validates contract before run.
- Optional checksum/hash at each JTAG boundary.
- Layout conversion allowed only as explicit measured stage.

### Regression store
- Baseline JSON per case (correctness + perf + env).
- Compare against baseline; flag regression > threshold.
- Store machine/profile metadata (CPU/GPU, driver, threads, build flags).

### Failure taxonomy
- BUILD_FAIL, LOAD_FAIL, VERIFY_FAIL (verdict FAIL), PERF_REGRESSION, TIMEOUT, OOM, UNSUPPORTED, NONDETERMINISTIC, UNVERIFIED_REFERENCE, ENVIRONMENT_MISMATCH, STALE_BASELINE, ATTRIBUTION_ERROR (diagnostic).

### Report artifacts
- report.json (machine-readable)
- report.md (summary table)
- raw JTAG logs
- before/after diff


## Case schema (example)

```json
{
  "id": "C.gemv.q4_k.m256n1k4096.warm.t4",
  "stage": "C",
  "component": "gemv",
  "quant": "q4_k",
  "shape": {"m":256, "n":1, "k":4096},
  "threads": 4,
  "seed": 12345,
  "cache_mode": "warm",
  "layout": "contiguous",
  "reference": "scalar",
  "tolerance": {"mode":"abs", "max":1e-3},
  "runs": {"warmup":2, "measure":10}
}
```

## JTAG record (example)

```json
{"name":"J-GEMV","stage":"C","component":"gemv","impl":"avx2","case":"C.gemv.q4_k.m256n1k4096.warm.t4","bytes_in":2097152,"bytes_out":1024,"calls":1,"ns":84231,"checksum":"0x...","aux":{"quant":"q4_k","m":256,"k":4096,"threads":4}}
```

## Adapter ABI (canonical)

This is the only adapter signature set. Other sections refer here.

```text
describe() -> {name, version, kind: cpu|gpu|accelerator|external, stage, component, impl, supports[], limits, schema_version}
supports(stage, component, quant, layout) -> {ok: bool, reason?: string}
prepare(case) -> ctx                 # setup cost recorded as J-PREPARE
run(ctx, inputs) -> outputs          # named buffers in and out; no hidden layout conversion
measure(ctx) -> [jtag_records]
cleanup(ctx) -> {freed_bytes}
```

Rules:
- Verification is harness-owned. The harness runs the reference adapter on the same inputs and calls `compare(outputs, reference, tolerance) -> {verdict, max_diff, cosine, token_match}`. No adapter grades itself.
- `supports()` is checked before `prepare()`. A false return records UNSUPPORTED with reason, and the selection is logged in env.json.
- External adapters implement the same ABI over the subprocess protocol below.
- Kinds: cpu, gpu, accelerator, external.

## Execution modes
- `--mode quick` (smoke, small matrix)
- `--mode full` (all quants/shapes/threads)
- `--mode nightly` (full + models + external refs)
- `--mode ci` (deterministic subset, regression gate)

## Exit codes

| Code | Meaning |
|---|---|
| 0 | PASS, IMPROVEMENT_CONFIRMED, INCONCLUSIVE_NOISE (warning) |
| 1 | FAIL (verify) |
| 2 | PERF_REGRESSION |
| 3 | BUILD_FAIL |
| 4 | LOAD_FAIL |
| 5 | UNSUPPORTED |
| 6 | TIMEOUT |
| 7 | NONDETERMINISTIC |
| 8 | OOM |
| 9 | UNVERIFIED_REFERENCE |
| 10 | ENVIRONMENT_MISMATCH |
| 11 | UNVERIFIED_COVERAGE (only with `--require-coverage`) |
| 12 | STALE_BASELINE |

Precedence when several conditions hold (highest first): FAIL > NONDETERMINISTIC > STALE_BASELINE > ENVIRONMENT_MISMATCH > PERF_REGRESSION > TIMEOUT > OOM > LOAD_FAIL > BUILD_FAIL > UNSUPPORTED > UNVERIFIED_REFERENCE > UNVERIFIED_COVERAGE > warnings (INCONCLUSIVE_NOISE) > PASS.

## Minimum matrix for 99% coverage

| Area | Minimum required |
|---|---|
| Quants | every supported quant x dequant + quantize(if any) + gemv + gemm/prefill |
| Shapes | N=1 decode + N=16/64 prefill; small/medium/large M, K |
| Threads | 1,4,6,12 (or machine max) |
| Cache | cold + warm |
| Components | every in-scope component in the Component Inventory has at least 1 micro case (or `descoped`) |
| Slices | token embed->logits slice; load->first token; layer slice |
| Models | every supported local model smoke; selected models full perf |
| Backends | every registered impl x supported cases |
| External refs | at least one reference adapter path (llama.cpp) for logits/perf sanity |
| Regression | baseline stored; CI gate compares |

## Coverage metric and scope tiers

Coverage is defined per dimension in R23; the aggregate below is the minimum across mandatory dimensions. Legacy formula: (in-scope cells with verify + perf recorded) / (in-scope cells). Cells = components x required matrix dims (quant, shape, threads, cache), taken from the Component Inventory.

| Tier | Scope | Gate |
|---|---|---|
| P0 | gemv per quant, attn decode, threadpool, kv store/fetch, sampler, decode loop | 100% before any 99% claim |
| P1 | MoE/FFN, Vulkan quant path, tokenizer, GGUF open/plan | 95% |
| P2 | server, ARD, bpe_train, eval_corpus, gguf_writer, dual_band | 80%, or explicitly descoped |

Out-of-scope items are marked `descoped: <reason>` in the inventory, not left as open boxes. Descoped cells leave the denominator and are listed in every report.

## Checklist (definition of 99%)
- [ ] All stages A-E have cases (and all stages have a dependency-graph node, R10).
- [ ] All in-scope components in the Component Inventory have cases (or `descoped`).
- [ ] All quants have correctness + perf cases.
- [ ] All registered impls run the same cases.
- [ ] Swap/composition mode works.
- [ ] Boundary checksums enabled.
- [ ] Baseline/regression store works.
- [ ] JSON+MD reports emitted.
- [ ] External reference adapter works.
- [ ] End-to-end model matrix runs.


## Case ID convention (normative)

```text
<stage>.<component>.<quant_or_model>.<shape>.<cache>.<tN>
```

Shape tokens:
- gemv/gemm: `m{M}n{N}k{K}` (example `m256n1k4096`)
- model runs: `p{prompt}g{gen}` (example `p130g31`)
- anything else: `default`

`quant_or_model` is the quant token for micro cases and the model slug from the models manifest for model cases. Case IDs are stable, unique, and used for baselines and reports.

Example: `C.gemv.q4_k.m256n1k4096.warm.t4`

## File formats (normative)

Every JSON file carries `schema_version` (current: `0.2`). Readers reject unknown major versions.

### case.json
Required: `schema_version, id, stage, component, threads, seed, cache_mode, layout, reference, tolerance, runs`. No `impl` here: implementation choice lives in the run request (R7). Plus `quant` or `model_sha256` as applicable, and `shape` for micro cases. Optional: `reduction, affinity, env, notes, source`.

### jtag.jsonl
First line is a header: `{"schema_version":"0.2","type":"header"}`. Each following line is one record:

```json
{"name":"J-GEMV","stage":"C","component":"gemv","impl":"avx2","case":"C.gemv.q4_k.m256n1k4096.warm.t4","bytes_in":2097152,"bytes_out":1024,"calls":1,"ns":84231,"checksum":"sha256:...","aux":{}}
```

Required: `name, stage, component, impl, case, bytes_in, bytes_out, calls, ns`. `checksum` required when boundary checksums are on.

### report.json
Required: `schema_version, case_id, impl, verify{pass,max_diff,tolerance,reference}, perf{median_ns,min_ns,p95_ns,mean_ns,stddev_ns,cv_pct,runs,warmup,throughput,bytes,calls,threads,cache_mode}, verdict, machine_id, jtag_file, next_actions[], timestamp`. Optional: `baseline, failure`.

### baseline.json
Same as report.json plus `baseline_name, machine_id, build_commit, impl_version`.

## Artifact layout

```text
harness_runs/<timestamp>_<case_id>/
  case.json
  jtag.jsonl
  report.json
  report.md
  stdout.log
  stderr.log
```

## Boundary checksums / goldens
- Checksums (sha256 of canonical output bytes, see Numerics) at stage boundaries are gated. They are emitted only when `MOKSHA_TRACE=1` or the harness runs in verify/ci mode. Off on the hot path by default.
- Goldens stored only when explicitly saved: `goldens/<case_id>/<impl>.bin` + metadata.
- Layout changes require a measured conversion stage. No silent reinterpretation.

## Adapter packaging / versioning / sandbox (external)
- Adapters registered by manifest: `name, version, kind, command/entry, supports, env, limits, network, schema_version`.
- Version recorded in report.
- Sandbox defaults:
  - read-only access to the case input dir
  - write access to its own output dir only
  - no network unless manifest sets `network: true` (recorded in report)
  - env allowlist (manifest `env` only)
  - `limits.max_rss_mb` and `limits.timeout_s` enforced where the OS allows (Windows job object, Linux rlimit/cgroup)
  - if enforcement is unavailable, report `sandbox: none`
- Capture stdout/stderr. Nonzero exit maps to BUILD_FAIL or LOAD_FAIL (stage named in result.json). Timeout maps to TIMEOUT. Output mismatch across identical runs maps to NONDETERMINISTIC.
- No harness-core special cases.

## Environment capture (required in report)
- OS/arch, OS build/kernel version
- CPU model, cores/SMT, NUMA, caches, ISA flags
- Power/thermal: power plan (Windows) or governor (Linux), turbo state, AC/battery, thermal state at start if readable
- Host load: CPU% sampled before run. Run is flagged `noisy_host` above a limit.
- GPU/VRAM/driver/runtime (Vulkan/HIP/etc.), GPU clocks if readable
- threads/affinity, build flags, compiler version, git commit, FP flags, timestamp
- `machine_id` derived from stable fields only (exclude load and timestamp)

## Regression gate

Statistics are normative in R8. Summary:
- Compare on median (or tok/s) with paired A/B samples when available.
- Gate only when the paired bootstrap CI of the delta excludes 0 AND the effect exceeds `--threshold-pct` (default 5).
- Slower beyond that: PERF_REGRESSION (exit 2). Faster beyond that: IMPROVEMENT_CONFIRMED. Otherwise INCONCLUSIVE_NOISE (exit 0, warning).
- Noise floor (baseline vs baseline, repeated) is recorded per comparable group and widens the band when it is larger than the threshold.
- Comparable group = case_id + machine_id + case_hash. Build identity (commit, impl version) is separate and is what changes between compared runs.
- Environment mismatch: compare refused unless `--allow-env-mismatch`, which yields ENVIRONMENT_MISMATCH and no gating.
- FAIL (verify) takes precedence over every perf verdict.

## Flow contract (normative, end-to-end)

### 0) Requirement-driven discovery (required, first)
- Start from case/impl **requirements** (needs CPU ISA? GPU API? SDK? runtime? model file? threads?).
- Query hardware/environment/SDK/runtime based on those requirements: OS/arch, CPU model/cores/NUMA/caches, RAM, GPU(s)/VRAM/driver, installed SDKs/runtimes (Vulkan/CUDA/HIP/OpenCL/oneAPI/OpenVINO/etc.), toolchains, libs, build flags, git commit.
- Query capabilities/features ("what this hardware can do"): ISA/features, memory bandwidth, compute APIs, tensor/matrix features, device limits.
- Emit capability report: required vs available vs missing; supported/unsupported impls and why.
- Record as `env.json`; every report references it (`machine_id` derived from profile).
- Adapter selection uses this profile but must record why selected/skipped.
- JTAG: `J-HW` with requirements, inventory, capabilities, missing deps, and probe time.

### 1) Case resolution
- `harness show/run` loads `case.json` (or built-in case generator).
- Generator produces deterministic inputs from `seed + shape + quant + layout + cache_mode`.
- Inputs are materialized as named buffers with metadata: `{name, dtype/quant, shape, stride, alignment, bytes}`.

### 2) Prepare
- Harness instantiates baseline/candidate adapter by `impl`.
- `prepare(case)` returns handle + declared supported formats.
- Prepare cost measured separately (JTAG `J-PREPARE`).

### 3) Layout negotiation
- If impl requires different layout/quant packing, harness inserts explicit conversion stage (`J-CONVERT`) with bytes+ns recorded.
- No silent conversion inside adapter.

### 4) Run
- Harness runs warmup (`runs.warmup`) then measured runs (`runs.measure`).
- Each run emits JTAG records.
- Cache mode: one of `warm`, `cold_cpu_cache`, `cold_page_cache`, `cold_vram`, `cold_storage`, `cold_best_effort`. Definitions and verification in R8.

### 5) Verify
- Compare candidate outputs to reference using case tolerance.
- Checksums recorded at stage boundaries when boundary checksums are on (see Boundary checksums).
- Verify failure => exit 1, no perf claim.

### 6) Report/baseline
- Write `case.json`, `jtag.jsonl`, `report.json`, `report.md`, logs.
- Baseline key includes machine_id + build_commit + impl version + case_id.

## External adapter protocol (normative)
- Adapter manifest: `adapters/<name>/adapter.json` (`name,version,kind,command,supports`).
- Harness invokes command with `--case case.json --input <dir> --output <dir>`.
- Adapter writes `outputs/*` + `jtag.jsonl` + `result.json` (status, checksums, stats).
- Harness owns correctness comparison when reference output exists.
- Timeout/exit code mapped to failure taxonomy.

## Ownership/lifetime
- Harness owns input/output buffers and frees after run.
- Adapter may allocate internal buffers; must report bytes and free in `cleanup`.
- Shared buffers are read-only unless case declares in-place.

## Known limits (must be reported, not hidden)
- If no reference exists: mark `UNVERIFIED_REFERENCE` (not PASS).
- If backend unsupported for case: `UNSUPPORTED`.
- If non-deterministic output: `NONDETERMINISTIC` with diff.
- If model/arch unsupported: report explicit reason.


## Agent/human ergonomics (make improvement easy)

- **compare --diff**: side-by-side baseline/candidate deltas (time/bytes/calls/max_diff) and what changed.
- **Regression bisect**: locate first bad impl/commit/knob by binary search over cases.
- **Capability matrix**: from J-HW show required vs available vs missing; runnable impls/cases now.
- **Bottleneck hints**: rule-based classification (dispatch-bound, BW-bound, latency-bound, transfer-bound, cache-miss-bound) from JTAG.
- **Knob catalog**: per component tunable knobs (threads, tile, batch, layout, cache, precision) with safe ranges/defaults.
- **Replay bundle**: case+inputs+env+command+report packaged for exact reproduction.
- **Golden corpus**: fixed prompts/models/slices for correctness/perf tracking.
- **Config snapshot/diff**: full resolved config/switches/env in every report; diff between runs.
- **Actionable next-step field**: machine-readable `next_actions[]`.
- **Failure triage**: group by taxonomy with first failing JTAG/checksum location.
- **Notes/annotations**: attach human/agent note to run/case.
- **Artifact links**: JTAG jsonl, logs, binaries, commit, research-queue item.
- **Budget/threshold profiles**: per-target budgets (ms/token, GB/s, max RAM) for pass/fail.
- **Watch mode**: rerun selected cases on change; alert on regression.
- **Compatibility matrix**: model/quant/backend support from actual runs.
- **Stable CLI/JSON**: versioned schema (`schema_version`) for agent tooling.
- **Dry-run/validate (P0, runs first in every mode)**: validate case/adapter manifests and the full matrix without executing.
- **Index/search**: query runs by case, impl, model, quant, machine, verdict.


---

# Component Inventory (absolute pieces)

Goal: treat every component as an absolute piece with a measured harness. No guessing.
For each piece: **what it does**, **inputs/outputs**, **harness/test**, **metrics** (time, bytes, throughput, calls/streams), **pass/fail**.

Metrics are mandatory per piece:
- time (ns/us/ms), calls, bytes read/written, throughput (GB/s or tok/s), streams/tiles/dispatches, correctness (max abs diff / gate / checksum).

Status legend: `[ ]` not measured. `[~]` partial: static checks, counters, probes, or correctness only, with no recorded harness numbers. `[x]` measured: harness numbers recorded in report.json or a linked run.

---

## Harness migration (current tools -> one harness)
- `tools/moksha_kernel_harness.cpp` -> `harness run --stage C --component gemv`
- `tools/moksha_component_harness.cpp` -> `harness run --stage C` (rmsnorm/rope/quant/swiglu cases)
- `tools/moksha_perf_harness.cpp` -> `harness run --stage E` (model cases)
- Keep old binaries as thin wrappers until parity tests pass for their case sets, then delete them.
- CLI binary: `harness`, also installed as `moksha-harness`.

## Workflow (agnostic)
For each component: **baseline impl** (harness + correctness) -> **candidate impl(s)** (same contract, any backend) -> record before/after -> keep the Pareto-best correct candidate that also passes the end-to-end gate -> next component.

## 0. Harness/trace infrastructure (must exist before optimization)

- [x] `tools/moksha_kernel_harness.cpp` — scalar-vs-opt GEMV per quant type; selfcheck; DRAM BW (`--bw`). Metrics: GB/s, max_abs_diff.
- [x] `tools/moksha_component_harness.cpp` — rmsnorm/rope/quantize_q8_0/quantize_q8_K/swiglu microbench; Vulkan probe. Metrics: us, GB/s, bytes.
- [x] `tools/moksha_perf_harness.cpp` — model open/plan/prefill/decode stage timing; `--vulkan-uma`. Metrics: ms, tok/s.
- [x] Engine SHERLOCK trace (`MOKSHA_TRACE=1`) — attn/router/shared/moe/logits/norm/gemv bytes+calls + TP counters.
- [ ] Extend component harness to compare **scalar vs opt** for every component (not just gemv).
- [ ] Add per-component harness for: attn decode, KV store/read, MoE exec, dense FFN, sampler, tokenizer, GGUF open/plan.
- [ ] Add per-op counters in engine: bytes/calls per GEMV kind (attn_qkv/attn_out/ffn_gate/ffn_up/ffn_down/logits/router), per-layer.
- [ ] Add threadpool dispatch/wait/futex latency histogram (not just totals).

---

## 1. PAL / platform (`src/pal/*`)
### 1.1 `pal.h` (interface)
- [ ] Contract audit: clock, alloc, mmap/file IO, futex, NUMA/affinity, huge pages. Doxygen: each API pre/post/units.
### 1.2 `pal_windows.cpp`
- [ ] Harness: monotonic_ns resolution/overhead; aligned alloc; mmap/read throughput; futex/wake latency.
- [~] Evidence: used by all benches; direct-IO path inspected (TODO P0). Missing: dedicated microbench.
### 1.3 `pal_linux.cpp` / `pal_android.cpp`
- [ ] Portability compile check (Linux CI/cross). Not measured on this Windows session.

## 2. Core (`src/core/*`)
### 2.1 `types.h` — GGML types, block structs, fp16/bf16
- [~] Correctness: block sizes static_asserted; fp16/bf16 conversions used by kernels.
- [ ] Harness: fp16/bf16 conversion throughput; ggml_row_bytes/quantize type coverage table.
### 2.2 `topology.cpp/h` — CPU feature detection
- [ ] Harness: detect latency; report AVX2/FMA/F16C/VNNI/NEON; verify selected kernel table.
### 2.3 `threadpool.cpp/h` — worker pool / dispatch
- [~] Counters: dispatches/futex waits printed in SHERLOCK.
- [ ] Harness: dispatch latency (empty task), barrier cost, scaling 1/2/4/6/12 threads, queue contention; bytes/call overhead.
- [ ] Metric: dispatches/token, waits/token, us/dispatch.
### 2.4 `arena.cpp/h` — StaticArena
- [ ] Harness: alloc/reset/freeze cost; peak bytes; fragmentation (should be none); alignment.
### 2.5 `telemetry.cpp/h`
- [ ] Harness: log overhead when enabled/disabled.
### 2.6 `route_digest.cpp/h`
- [ ] Harness: digest update cost per routed layer/token.

## 3. Config (`src/config/*`)
### 3.1 `binder.cpp/h`
- [ ] Harness: bind/parse time; no hot-path cost after open.

## 4. GGUF / model load (`src/gguf/*`)
### 4.1 `gguf_reader.cpp/h`
- [ ] Harness: open/parse metadata time; tensor table lookup; mmap vs read path; bytes read.
### 4.2 `arch_registry.cpp/h`
- [~] Supported-arch matrix tested manually (`--plan` sweep). Unsupported listed in TODO.
- [ ] Harness: arch detection time; tensor contract validation report per model.
### 4.3 `gguf_writer.cpp/h`
- [ ] Harness: write correctness/throughput (if used).
### 4.4 `bitplane_pack.cpp/h`
- [ ] Harness: pack/unpack throughput; bytes ratio.
### 4.5 `tokenizer_retarget.cpp/h`
- [ ] Harness: retarget correctness/time.

## 5. Tokenizer / sampler (`src/tokenizer/*`)
### 5.1 `tokenizer.cpp/h` (BPE)
- [ ] Harness: encode/decode throughput (tokens/s, bytes/s); long prompt; special tokens.
### 5.2 `sampler.cpp/h`
- [ ] Harness: greedy/top-k/top-p/temperature latency per token; RNG determinism.
### 5.3 `bpe_train.cpp/h`
- [ ] Harness: train throughput/correctness (if in scope).
### 5.4 `eval_corpus.cpp/h`
- [ ] Harness: eval throughput.

## 6. Kernels (`src/kernels/*`) — CPU hot path
### 6.1 `dispatch.cpp/h` — kernel table selection
- [ ] Harness: dispatch selection once; function-pointer call overhead.
### 6.2 `ref_scalar.cpp` — scalar reference
- [x] GEMV selfcheck vs opt for all covered types (harness).
- [x] IQ dequant/gemv/quantize roundtrip for 7 new IQ types.
- [ ] Per-type dequant throughput; per-type quantize throughput.
### 6.3 `quant_act.cpp` — quantize/activation
- [x] Component harness: quantize_q8_0, quantize_q8_K, swiglu.
- [ ] Add scalar-vs-opt comparison; add all activation kinds; add Q4_K activation quant path if used.
### 6.4 `ggml_iq_tables.h` + `iq_quantize.cpp/h`
- [x] Correctness roundtrips for IQ2_XXS/XS/S/3_XXS/3_S/1_S/1_M.
- [ ] Quantize throughput per IQ type; init cost (grid build) once.
### 6.5 `x86_avx2_vnni/gemv_vnni.cpp`
- [~] GEMV throughput via kernel harness (many types). Weak: Q4_1 4.23, Q5_1 4.34, Q2_K 4.50, Q3_K 4.59, Q1_0 1.76, PTQ1_0 1.35.
- [ ] Per-type AVX2 vs scalar vs AVX-VNNI comparison; tile size sensitivity.
### 6.6 `x86_avx2_vnni/gemv_lut_pshufb.cpp`
- [~] Covered by harness (IQ4_NL/X S, TQ/PQ/PTQ paths). PTQ1_0 neutral hsum merge measured.
- [ ] LUT kernel per-type throughput; unpack cost breakdown.
### 6.7 `x86_avx2_vnni/attn_avx2.cpp`
- [ ] Harness: attention decode kernel throughput (tokens/s, GB/s), head sizes, GQA.
### 6.8 `x86_avx2_vnni/swiglu_fused.cpp`
- [ ] Harness: fused swiglu throughput vs separate.
### 6.9 `arm_neon/*`
- [ ] Cross-platform build + correctness (not on this Windows x86 machine).

## 7. Vulkan (`src/kernels/vulkan/*`) — GPU path
### 7.1 `vk_loader.cpp/h`
- [~] Probe works (RX 6700 XT detected). Pipeline not ready / F32 UMA only.
- [ ] Harness: init/shutdown time; capability report.
### 7.2 `vk_uma_ctx.cpp` / `vk_spirv_gemm.h`
- [ ] Quantized Vulkan GEMV/GEMM kernels (ALL quants) — not implemented. Start Q8_0, then Q4_K, then others.
- [ ] Harness: correctness vs CPU scalar; GB/s; dispatch latency; VRAM/shared-memory usage.
### 7.3 `vk_expert_affinity.cpp/h`
- [ ] Harness: expert pin/migration cost; correctness.

## 8. KV cache (`src/kv/*`)
### 8.1 `kv_cache.cpp/h`
- [ ] Harness: alloc/init, append token, readback correctness, bytes/token/layer.
### 8.2 `kv_fetch.cpp/h`
- [ ] Harness: fetch latency/throughput, block size, cache-hit behavior.
### 8.3 `turbo_roto_kv.cpp/h`
- [ ] Harness: roto/turbo transform throughput and correctness.
### 8.4 `dual_band.cpp/h`
- [ ] Harness: dual-band split/merge throughput.

## 9. MoE / dense FFN (`src/moe/*`)
### 9.1 `moe_exec.cpp/h`
- [x] SHERLOCK shows up_gemm/down_gemm/quant/x_quant/acquire/release/reduce breakdown.
- [ ] Harness: per-expert gemm throughput, batch size sensitivity, dispatch count.
### 9.2 `expert_index.cpp/h`
- [ ] Harness: lookup/route cost.
### 9.3 `expert_policy.cpp/h`
- [ ] Harness: policy decision cost.
### 9.4 `logical_cache.cpp/h` / `physical_store.cpp/h`
- [ ] Harness: hit/miss rate, eviction cost, bytes moved.
### 9.5 `dense_pingpong_store.cpp/h`
- [ ] Harness: ping-pong throughput, overlap, stall time.
### 9.6 `predictor.cpp/h`
- [ ] Harness: prediction accuracy/cost.
### 9.7 `embed_stream.h`
- [ ] Harness: embed load/stream throughput.

## 10. VM / engine (`src/vm/*`)
### 10.1 `engine.cpp/h` — open/prefill/decode
- [x] Stage timings via perf harness (plan/open/prefill/decode).
- [x] SHERLOCK component breakdown.
- [ ] Function-by-function: token embed, rmsnorm, qkv proj, rope, kv store, attn, out proj, ffn/moe, final norm, logits, sample.
- [ ] Metric per function: calls, bytes, us, % of step.
### 10.2 `binding_spec.cpp/h` / `bytecode.cpp/h`
- [ ] Harness: compile/bind cost (open-time).
### 10.3 `tensor_accounting.cpp/h`
- [ ] Harness: accounting correctness (bytes).
### 10.4 `drafter_capture.cpp/h` / `layer_trace.cpp/h`
- [ ] Harness: overhead when enabled/disabled.

## 11. ARD (`src/ard/*`)
### 11.1 `ard_directory.cpp/h` / `ard_sketch.cpp/h`
- [ ] Harness: sketch/update/query cost; memory.

## 12. Server (`src/server/*`)
### 12.1 `http.cpp` / `http_win32.cpp` / `http.h`
- [~] Win32 server builds and /health responds.
- [ ] Harness: req/s, latency, streaming overhead.
### 12.2 `openai_server.cpp/h`
- [ ] Harness: request parse/dispatch/stream throughput.
### 12.3 `chat_template.cpp/h` / `json.cpp/h`
- [ ] Harness: parse/render cost.

## 13. End-to-end model matrix (real decode proof)
- [x] `E:\Tiny-Moe.Q4_K_M.gguf` 4T/6T/12T measured (overhead-dominated, 146-155 tok/s).
- [x] `E:\Llama-3.2-1B-Instruct-Q8_0.gguf` 4T BW-bound 28.3 tok/s decode.
- [x] `E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf` 13.0 tok/s 4T.
- [x] `E:\s1-mini-IQ3_S.gguf` 13.0 tok/s 4T (IQ3_S end-to-end).
- [x] `E:\Qwen2-1.5B-Instruct.IQ1_M.gguf` 5.5 tok/s 4T (IQ1_M end-to-end).
- [x] `E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf` 2.9 tok/s 6T (MoE).
- [ ] All supported models benchmarked (prefill+decode, same prompt/settings) and recorded.
- [ ] Unsupported-arch models: phi3/mistral3/bitnet/dory2/laguna/inkling2_loop/muse-glimmer/qwen4exp/k2-horizon/deepseek4-dspark/dflash family (see TODO).

## 14. Optimization loop (per piece)
For every component above:
1. baseline (harness)
2. profile (SHERLOCK/traps)
3. optimize one change
4. verify correctness (gateA/selfcheck/unit test)
5. re-measure before/after
6. keep only wins that clear the noise band (see Regression gate) and the end-to-end promotion gate (R20)
7. record evidence in docs/TODO.md + this file

**No component is “done” without a harness number.**


---

# Rev 0.3 additions

## R0. Keyword policy and precedence
- MUST, SHOULD, MAY follow RFC 2119 in R-sections. Rev 0.2 bullets are MUST unless marked (info) or Example.
- Sections are named R0 to R32 to avoid clashing with Rev 0.2 numbering. Cross-references like R8 mean the Rev 0.3 section.
- Rev 0.3 wins over earlier text. Direct edits above cover the main conflicts.
- Numbers labelled illustrative or hypothetical are not measurements.

## R1. Subsystems

| Subsystem | Responsibility | Where |
|---|---|---|
| LINE TESTER | isolate and test each component | Component Inventory, Case model |
| ORACLE | independent correctness | Sections 3, 4 |
| SHERLOCK | bottlenecks, critical path, memory accounting | Sections 11 to 15 |
| LAB | experimental candidates, replay | Sections 16, 21 |
| GATEKEEPER | promotion to production dispatch | Sections 20, 21, 27 |

## R2. Execution modes

`--exec verify|benchmark|diagnose` is orthogonal to `--mode quick|full|nightly|ci`. `--exec` selects instrumentation. `--mode` selects matrix size and time budget.

| exec | Allowed instrumentation | Produces |
|---|---|---|
| verify | full tensor checks, checksums, verify_diff | correctness verdicts |
| benchmark | start/stop timing only | performance verdicts |
| diagnose | full JTAG, counters, event graph | diagnoses, traces |

Rules:
- MUST: the same fixture replays in all three exec modes with the same case_id and input_hash.
- MUST: benchmark mode does no tensor hashing, no per-op logging, no debug allocations, and no per-op host synchronisation. It waits for device completion at the timing boundary only.
- MUST: performance claims come only from benchmark mode. Verify and diagnose numbers are not performance evidence.
- MUST: an instrumentation-overhead test exists. It measures trace-on vs trace-off cost per JTAG point and records the result. Target: under 2 percent for an enabled J-GEMV probe.
- MUST: trace buffers are bounded. Default policy is drop-oldest, with `dropped_count` in the jtag footer. No synchronous log writes inside kernels.

## R3. Oracle levels and verdict authority

| Level | Reference | Purpose |
|---|---|---|
| O0 | independent math: float64 dequant then matmul, written separately from O1 | mathematical truth |
| O1 | scalar implementation | kernel transform check |
| O2 | external runtime (llama.cpp and similar) | model execution semantics |
| O3 | golden outputs | historical regression |

Rules:
- MUST: a PASS on a quant kernel requires agreement with O0. If O0 is unavailable, the verdict is UNVERIFIED_REFERENCE.
- MUST: a candidate never produces its own verdict. The harness compares outputs.
- MUST: O2 equivalence is defined per run. Greedy: identical token sequence over N tokens, or per-step logit difference within tolerance with top-k agreement at declared k. Stochastic: distributional test (R19).
- MUST: O2 failures are reported separately from kernel failures.

## R4. Tolerance model (canonical)

Canonical JSON modes:
- `{"mode":"exact"}`: bit-identical after canonical NaN and -0.0 normalisation. Normalisation is flagged in the report.
- `{"mode":"abs","max":e}`: |a-b| <= e.
- `{"mode":"rel","max":e,"floor":f}`: |a-b| <= e * max(|ref|, f).
- `{"mode":"ulp","max":n}`: ULP distance on the ordered-integer mapping of the dtype. F16, BF16 and F32 each use their own bit width. NaN is never within ULP.
- `{"mode":"quant_step","k":k}`: |a-b| <= k * block_scale, where block_scale is the quant step of the containing block.
- `{"mode":"cosine","min":c}`: if ||ref|| = 0, PASS iff ||cand|| = 0.
- `{"mode":"token_equal"}`.
- `{"mode":"logit","max_abs":e,"topk":k}`: for stochastic samplers.

CLI shorthand (`exact | abs:e | ulp:n | cosine:c | token_equal`) parses to the JSON form. The JSON form is canonical.

Special values:
- MUST: NaN in candidate output is FAIL unless the case declares `nan_propagation: allowed` and NaN positions match the reference.
- MUST: Inf must match in sign and position.
- Denormals: flush-to-zero is allowed only if the case declares `ftz: true`. The FP flags are then recorded and the tolerance must account for flushing.

Per-quant tolerance table (`tolerance_table.json`):
- Derived from calibration: O0 vs O1 at f32, and O0 vs O0 at f64.
- The derivation method and value are recorded in the case.
- Changing any entry requires `baseline approve` (R27) and a spec-change record.

Report metrics (MUST, all of them): max_abs, mean_abs, rmse, p99_abs, max_rel, worst element index, log-binned error histogram, and per-block worst error for quant paths.

verify_diff artifact (MUST on any FAIL): failing indices, reference and candidate values, histogram, worst-K list, replay command.

Idempotence (SHOULD for quantizers): quantise, dequantise, quantise, dequantise. Drift is reported. A well-behaved quantiser stays within one quant step.

## R5. Input generation and shape semantics

Matrix semantics (MUST, applies everywhere): y = W * X, where W is M x K and X is K x N.
- M = output rows (weights), K = reduction dimension, N = activation columns.
- Decode: N = 1 per sequence. Batched decode: N = B sequences.
- Prefill: N = prompt-chunk tokens.
- Any reference to "M=1" for decode is retired.

PRNG:
- splitmix64 expands seeds. xoshiro256** generates streams.
- Stream seed = splitmix64(master_seed XOR fnv1a64(case_id) XOR fnv1a64(tensor_name)). Streams are domain separated per case and per tensor.

Byte layout (MUST):
- Little-endian, row-major. Block structs follow types.h. Padding bytes are zeroed.
- Same seed produces byte-identical inputs on all platforms. Generator golden tests MUST exist.

Required distributions per kernel family: uniform, normal, all-zero, all-max (saturation), alternating +max and -max, denormal, sparse (one non-zero in N), NaN and Inf injection (negative tests), and an integer-accumulator worst case that drives the accumulator to its maximum representable magnitude.

Required odd shapes in the full matrix: M=0, N=1, K<32, prime K, K=4097, tail lanes (K mod vector width is nonzero), stride not equal to width, base pointer offset 1 to 63 bytes, alignments at 32, 64 and 4096 bytes.

## R6. Floating-point mode, hashes and checksums

- Each case declares `fp: {contract: on|off, ftz, daz, rounding}`. It is recorded in env.json together with compiler flags.
- `case_hash` = sha256 of the canonical resolved case. `input_hash` = sha256 of generated input bytes. Baselines store both.
- Mismatch on either hash: STALE_BASELINE (exit 12). Tolerance changes change case_hash.
- Canonical checksum serialiser is provided by the harness: little-endian, row-major, declared dtype. NaN is canonicalised to one quiet-NaN pattern. -0.0 is canonicalised to +0.0 for checksums only. Verification still uses R4 rules.
- Checksums are fingerprints. They are never the correctness verdict.
- MUST: every exact-mode case runs at least two identical executions. Any bit difference is NONDETERMINISTIC with a diff.

## R7. Workload case vs run request

- Workload case (case.json): stage, component, quant or model, shape, seed, tolerance, reference, runs, fp, reduction, source. No impl.
- Run request: impl, threads, affinity, device, cache_mode, exec, build identity. Produces run.json, referencing case_id and case_hash.
- Execution ID = case_id + impl + build_commit + run index set.
- Comparable group = case_id + machine_id + case_hash.
- Duplicate case IDs are a hard error at load time.
- MUST: every impl runs every applicable case. A case with no applicable impl is UNSUPPORTED, not skipped.
- `source` values: `generator`, `file`, `model_slice`.
- `requires: [case_ids]` shares a prepared session. Prepare cost is amortised and reported as J-PREPARE.

## R8. Measurement protocol (benchmark mode)

Sampling:
- Each timed sample lasts at least 50 ms by default. Tiny kernels use auto-batched repetitions that preserve documented cache and dependency conditions.
- Warmup: at least one full run() after prepare(). prepare() may compile. Warmup is excluded from statistics and reported (J-WARMUP).
- Minimum runs 10, extended up to max_runs (default 30) while CV exceeds 10 percent.

Statistics reported per run: median, MAD, min, p95, mean, stddev, CV, bootstrap 95 percent CI of the median, outliers (beyond 3 x MAD).

Comparison:
- `compare` interleaves A, B, A, B and reports paired differences. This is the default.
- Decision uses paired bootstrap CI of the delta, or Mann-Whitney U when pairing is unavailable.
- Noise floor: baseline vs baseline, repeated, recorded per comparable group.
- IMPROVEMENT_CONFIRMED: CI excludes 0 and effect exceeds threshold (default 5 percent).
- PERF_REGRESSION: CI excludes 0 and slowdown exceeds threshold.
- Otherwise INCONCLUSIVE_NOISE.

Environment sampling before, during and after each run: temperature, clock frequencies, GPU power limit, OS power policy, background utilisation, throttle flags. Sustained mode (`--sustained <duration>`) records start and end frequency and temperature, and flags throttling.

Cache coldness (each level is separate):
- `cold_cpu_cache`: flush the working range with clflush or a large separate touch. Verified by a sentinel timing.
- `cold_page_cache`: `posix_fadvise(POSIX_FADV_DONTNEED)` on Linux, equivalent eviction on Windows. Verified by read timing.
- `cold_vram`: explicit buffer eviction or fresh allocation. Verified by upload timing.
- `cold_storage`: page cache plus device-level eviction where measurable.
- Eviction is outside the timed region and must be verified. Unverified eviction is recorded as `cold_best_effort`.

GPU timing:
- kernel_ns from device timestamp queries. Submit and sync from host.
- Upload and download are reported separately, never folded into kernel time.
- Stream/queue count is recorded.

Threads and affinity:
- `--threads N` means N workers. Oversubscription is allowed and flagged `oversubscribed: true`.
- Affinity format: comma list with ranges, e.g. `0-3,6,8`.
- Unavailable cores are an error unless `--affinity-soft` is set.

Mode budgets (defaults, configurable):
- quick: 5 min wall, 5 runs
- full: 2 h wall
- nightly: 12 h wall, includes models and external refs
- ci: 20 min wall, deterministic subset, regression gate active
- Exceeding a budget is TIMEOUT.

## R9. Environment and machine identity

machine_id identity fields: CPU model, core topology class, GPU model, driver version, OS major build, ISA flags, memory type and channel count. Total RAM size is not an identity field. Driver changes are.

Run-environment fields (recorded, not identity): frequency, temperature, thread count, affinity, power plan or governor, background load, NUMA node of allocations.

Models: `models/manifest.json` with local path, sha256, arch, quant, size and source. Baseline keys use the sha256, never the path.

## R10. Dependency-aware execution

Each component declares: dependencies, input and output contracts, stateful or stateless, resource requirements, synchronisation requirements, side effects, replacement compatibility, failure propagation, and parallel eligibility.

- MUST: each execution emits `execution_graph.json`.
- The harness tests subgraphs, including fused operations that span stage boundaries.
- Stages A to E remain classification labels, not the execution model.

## R11. Hardware calibration and performance ceilings

Calibration suite (measured per machine, stored in calibration.json, referenced from env.json):

| Resource | Measurements |
|---|---|
| CPU L1, L2, L3 | bandwidth, latency |
| System RAM | single and multi-thread bandwidth |
| GPU VRAM | sequential and random bandwidth |
| CPU SIMD | FP32, FP16 conversion, INT8, INT4 throughput |
| GPU SIMD | FP32, FP16, INT8, INT4 throughput |
| Matrix units | native or software-emulated throughput |
| PCIe | H2D, D2H, bidirectional |
| Storage | sequential, random, mapped and streaming reads |
| Threadpool | dispatch, wake-up, barrier latency |
| GPU runtime | launch, queue, sync latency |

Formulas:
- AI = FLOPs / physical bytes moved (state which).
- Memory ceiling: T_min_mem = bytes_required / effective_bw.
- Compute ceiling: T_min_compute = FLOPs / effective_flops(dtype).
- Attainable (roofline): min(peak_flops, AI x effective_bw).
- Efficiency = achieved / ceiling. Headroom = ceiling / achieved.

Rules:
- MUST: every measured component reports ceiling, bound class (memory or compute), efficiency and headroom.
- Ceilings come from calibration on the machine, never from device names.
- Components below their efficiency target are flagged LOW_EFFICIENCY. Default target is 40 percent, configurable per component contract.
- A 5 percent gain on a component at 10 percent efficiency is not done.

Illustrative only: a model reading 1 GiB of weights per token at 375 GB/s effective bandwidth has a memory-bound ceiling of about 349 tok/s. Hypothetical candidates are not measurements.

Byte accounting (MUST, per component). For GEMV:
- bytes_in = M*K*bytes_per_weight (weights) + K*N*act_bytes (activations)
- bytes_out = M*N*out_bytes
Every byte figure is labelled `source: measured | logical | estimated`. Logical tensor bytes, physical packed bytes and estimated traffic are never summed or compared as if equal.

## R12. Memory hierarchy accounting

Tiers: CPU caches, system RAM (pinned and pageable), GPU VRAM, and each storage device. The hardware profile describes the physical paths between them.

Residency record per allocation: id, tier history, alloc and free event IDs, bytes required, allocated, resident and scratch, migrations, evictions, page faults where readable, duplicate-copy flag.

Metrics: required, allocated and resident bytes; peak; scratch; logical versus physical packed bytes; pinned host bytes; evictions; migrations; duplicate weight copies; fragmentation; allocation lifetime; transfer frequency; page faults; unnecessary copies.

Amplification:
- A_mem = actual resident bytes / minimum required bytes
- A_traffic = actual (measured or estimated) traffic / minimum required traffic

Each amplification value carries its source label.

## R13. Critical path and attribution

Event fields, added to every trace record: event_id, parent_event_id, dependency_ids, queue_id, stream_id, thread_id, device_id, clock_domain, enqueue_ts, exec_start, exec_end, completion_ts, run_index.

Computed by the harness: critical path, exclusive and inclusive time, overlap, queue wait, idle gaps, scheduling gaps, sync delay, unattributed time.

Rules:
- MUST: the sum of operation times is not elapsed time.
- MUST: check sum(exclusive) + gaps approximately equals elapsed, within 2 percent. A violation is ATTRIBUTION_ERROR, a diagnostic, not a correctness failure.
- Host and device clock domains are converted with a documented method, and drift is measured.

## R14. Bottleneck classification (SHERLOCK)

Classes: MEMORY_BW_BOUND, MEMORY_LATENCY_BOUND, COMPUTE_BOUND, DISPATCH_BOUND, SYNC_BOUND, TRANSFER_BOUND, IO_BOUND, CACHE_THRASHING, PACKING_BOUND, ALLOCATION_BOUND, LAYOUT_BOUND, THREAD_IMBALANCE, REGISTER_PRESSURE, OCCUPANCY_LIMITED, FALLBACK_BOUND, SERIALISATION_BOUND.

Diagnosis record:

```json
{
  "classification": "DISPATCH_BOUND",
  "confidence": "high",
  "observations": {"dispatches_per_token": 486, "dispatch_overhead_us": 5.2, "useful_compute_ms": 1.8, "decode_ms": 5.6, "overlapped": false},
  "next_experiment": "batch_adjacent_dispatches",
  "verification_case": "D.decode.dispatch_fusion"
}
```

Rules:
- MUST: high confidence needs at least two independent evidence signals.
- MUST: launch overhead alone is not a bottleneck if it overlaps other work. The critical path must show it on the path.
- MUST: each diagnosis names a next experiment and a verification case.
- Diagnoses are advisory. They are never verdicts.

## R15. First-divergence detection

Procedure when a token or output is wrong:
1. Compare at every checkpoint in layer order: RMSNorm, Q, K, V, RoPE, KV store, attention, O projection, FFN, logits.
2. Use the same tolerance model at each checkpoint.
3. The first FAIL is the divergence. Downstream operations are marked DOWNSTREAM_INVALID, not FAIL.
4. Capture the failing op's inputs. Generate a standalone reproducer.
5. Report the first divergent coordinate as (tensor, index).
6. Save the failing case and emit a replay command.

Checksums are fingerprints only, as in R6.

## R16. Replay capsules and capture

```text
replay_capsule/
  manifest.json
  environment.json
  case.json
  execution_graph.json
  tensor_descriptors.json
  inputs/
  initial_state/      # KV state, RNG state
  reference_outputs/  # O0 or O1
  candidate_outputs/
  trace.jsonl
  resolved_config.json
  reproduce.cmd
  reproduce.sh
```

Capsules capture: exact input buffers, shapes and strides, quant metadata, model sha256, initial KV state, RNG state, adapter version, resolved config, kernel parameters.

Commands:
- `moksha-harness capture --model <path> --token 43 --layer 17 --component attention`
- `moksha-harness replay --capsule <dir> --impl avx2 --reference oracle`

MUST: a replay reproduces the original verdict under the same tolerance, and bit-for-bit under exact mode.

## R17. Prefill and decode laboratories

Separate policies. Prefill and decode are not variations of one case.

| Characteristic | Prefill | Decode |
|---|---|---|
| Typical op | GEMM | GEMV or small GEMM |
| Weight reuse | high | often limited |
| Primary objective | prompt throughput, TTFT | inter-token latency |
| Scheduling | chunk or batch | token |

Prefill matrix (N tokens): 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192. Also: chunked prefill, existing KV context, multiple simultaneous prompts.

Decode matrix: batch B in 1, 2, 4, 8, 16, 32. Context length in 128, 512, 2048, 4096, 8192, 16384, 32768, plus model-supported maxima where applicable.

MUST: metrics include prefill tok/s and TTFT, and decode tok/s and ITL p50 and p95.
MUST: a kernel tuned for N=64 is not selected for N=1 unless its own decode case passes.

## R18. Model and expert streaming lab

Components: stream.reader, stream.scheduler, stream.prefetch, stream.eviction, stream.residency, stream.transfer, stream.decompress, stream.expert_predictor, stream.overlap, stream.recovery.

Workload matrix:
- entire model resident in VRAM (best case)
- model exceeds VRAM by 10, 50, 200 percent
- expert cache fully warm, and empty (cold-start penalty)
- stable vs highly variable routing
- slow storage (worst-case stalls)
- concurrent storage and compute (measured overlap)

Storage devices are calibrated separately, identified by device ID, and reported separately from inference performance.

Metrics: expert cache hit ratio, misses per token, bytes loaded per expert, wasted prefetch bytes, prefetch precision and recall, transfer overlap, compute starvation, time waiting for weights, eviction and reload frequency, cold-to-warm transition time, useful bytes per storage request.

MUST: every streaming run reports time spent waiting for weights. A fast expert kernel that waits on weights is not a kernel win.

## R19. Speculative decoding gates

Enablement table (speculation is enabled only by the rule that matches):

| Acceptance | Sampling semantics | End-to-end speedup | Decision |
|---|---|---|---|
| >= 98% | correct | statistically confirmed | enable |
| >= 98% | correct | none | disable |
| < 98% | correct | positive | disable |
| any | incorrect | any | reject |

Measurements: draft cost, target verification cost, accepted and rejected draft tokens, acceptance rate (accepted / drafted), rollback cost, KV rollback correctness, tokens generated per verification step, draft-model memory cost, end-to-end speedup.

Tests:
- MUST: rejection at every draft position is tested.
- MUST: rollback restores KV state, RNG state and token positions exactly.
- Greedy: token-exact comparison against the target.
- Stochastic: the output distribution equals the target distribution. Tested with a chi-square test over a fixed-distribution fixture, with significance level declared in the case.

The 98 percent acceptance floor is an enabling precondition, not proof of speedup. Speedup is measured end-to-end.

## R20. Policy-driven selection (GATEKEEPER)

- MUST NOT: an implementation is "optimised" because it beats its predecessor. It must pass the ceiling, budget, correctness and end-to-end gates.
- Selection is a Pareto frontier over: end-to-end latency, throughput, memory, conversion cost, accuracy error, dispatch count, and energy where measurable.
- Eligibility key = capability signature (from discovery probes, not device names) + workload shape bucket.
- The dispatch table is generated from measured results and includes conversion cost.
- Candidate families (generic; ranking comes from measurement only): x86 AVX2/FMA/F16C, AVX-VNNI where present, ARM NEON and dot-product where present, GPU dot-product paths (HIP or Vulkan), native GPU matrix units where present, legacy GPU vector paths.

Worked example (from the review; hypothetical): candidate B wins a 65 us kernel but adds 60 us conversion. Total 125 us vs 90 us for candidate C. C is selected.

## R21. Promotion pipeline and candidate lab

Commands: `harness experiment create | build | verify | benchmark | compare | promote | reject`.

Gates in order:
1. Independent correctness (O0, O1).
2. Microbenchmark, reported against its ceiling.
3. Composition with neighbouring components.
4. Model-level end-to-end.
5. Resource and stability (memory, long run).
6. Production registry entry.

Promotion policy (from component manifest): require_correctness true, require_confirmed_speedup true, allow_silent_conversion false.

Rejected candidates are kept with results and reasons. The registry is queried before new work starts, so failed approaches are not repeated.

## R22. Fault injection and mutation testing

Injected failures and expected behaviour:

| Injected failure | Expected |
|---|---|
| insufficient VRAM | controlled fallback or explicit OOM |
| GPU device loss | safe termination or recovery |
| interrupted file read | controlled retry or failure |
| corrupt GGUF metadata | reject before allocation |
| invalid tensor offset | reject safely |
| truncated quant block | reject safely |
| slow storage | no corruption; starvation reported |
| failed expert load | invalid expert data never used |
| thread cancellation | no deadlock |
| adapter timeout | terminate and clean up |
| incorrect SIMD feature detection | unsupported instruction never executed |
| incorrect KV position | first divergence detected |
| corrupted cached expert | invalidated and reloaded |
| failed layout conversion | affected execution stops |

Mutation testing of the harness itself. Mandatory mutants: wrong accumulator, incorrect stride, swapped dimensions, off-by-one tail, dropped bias, wrong dtype cast, skipped cleanup. The harness MUST fail every mutant. Kill rate is reported. A surviving mutant is a harness defect.

## R23. Coverage

Dimensions (each reported separately):

| Dimension | Measures |
|---|---|
| Component | registered components tested |
| Quantisation | quant operations tested |
| Architecture | model execution paths tested |
| Backend | registered implementation coverage |
| Shape | required dimension classes tested |
| Contract | input and output conditions validated |
| Branch | executable decision paths tested |
| Fault | defined failure scenarios tested |
| Integration | required component combinations tested |
| Workload | relevant real workloads tested |

Formula per dimension: passed required applicable cases / total required applicable cases x 100.

Accounting (MUST): PASS, FAIL, UNSUPPORTED, UNIMPLEMENTED, SKIPPED and UNVERIFIED are counted separately. A missing implementation stays in the denominator.

Test design: mandatory boundary cases, pairwise combinations, risk-based selection, model-derived cases, randomised property tests, exhaustive only where feasible.

Critical correctness contracts require 100 percent of their mandatory cases, regardless of the aggregate target.

Command: `harness coverage [--missing] [--json]`.

## R24. Engine subsystem inventory (planned items)

Each row is a planned inventory item (`[ ] planned`). A row without a case is a gap.

| Subsystem | Required tests |
|---|---|
| Radix or prefix cache | sharing, lookup, eviction, isolation |
| Continuous batching | throughput, fairness, starvation |
| Paged KV allocation | fragmentation, page reuse, block mapping |
| Chunked prefill | scheduling and boundary correctness |
| Attention variants (MHA, GQA, MQA, sliding window, MLA) | per-variant correctness and throughput |
| Recurrent or hybrid models | state update, reset, checkpoint, replay |
| Graph fusion | equivalence and measured latency benefit |
| GPU command graph reuse | recording overhead, safe reuse |
| Dynamic shape dispatch | correct candidate selection across dimensions |
| Quantisation conversion | accuracy, storage and execution trade-offs |
| Hybrid CPU/GPU scheduler | partitioning and migration overhead |
| Adapter/LoRA handling | correctness, loading, switching |
| Concurrency | thread safety and state isolation |
| Long-running stability | leaks, growing latency, corruption |
| Checkpoint and restart | restoring inference state where supported |
| Cancellation | resource cleanup and scheduling |
| Build and packaging | ABI compatibility, missing dependencies |
| ARD and activation skipping | false negatives, accuracy loss, speedup |

ARD requirement: independent audit sampling. Periodically evaluate skipped activations with the full reference path and check against an error budget. Approximate methods need output-quality gates in addition to microbenchmarks.

## R25. Adapter lifecycle, errors and conformance

- MUST: prepare and cleanup are paired, including on failure, timeout and cancellation. cleanup reports freed bytes, checked against allocated bytes.
- Thread safety declared per adapter: `serialized` (default) or `thread_safe`.
- No global state carries between cases. An adapter MUST NOT keep harness-owned buffers after cleanup.
- Per-phase timeouts: prepare_timeout_s and run_timeout_s. Partial results are discarded. Timeout is TIMEOUT.
- Error contract (result.json): `{status, error_code, detail}`, where error_code is one of UNSUPPORTED, BUILD_FAIL, LOAD_FAIL, CRASH, OOM, TIMEOUT. CRASH is not UNSUPPORTED.
- Conformance: `harness adapter conformance <name>` runs trivial cases. An adapter must pass before registration.
- Manifest validation at registration: schema, name collision, harness version compatibility, declared supports() cross-checked against actual behaviour.
- Execution-based feature validation: a CPU or GPU feature is enabled only after a probe kernel runs successfully in a guarded child process. Crash, SIGILL or exception leaves the feature off, and the reason is logged.
- Mixed backend: per-layer swaps, e.g. `--swap layer[0-11]=cpu.avx2,layer[12-]=gpu.dev0`. The split is recorded.
- Device selection: `--device <id>`. device_id is recorded on every dispatch.

## R26. Sandbox policy (external adapters)

A subprocess is not a sandbox by itself. Policy:
- Environment allowlist only.
- Working directory is the case work dir.
- Inputs read-only. Writes only to the adapter output dir.
- Network off unless the manifest declares it.
- CPU, memory and time limits. Process tree killed on timeout.
- stdout and stderr captured.
- Enforcement level recorded as `full`, `partial` or `none`. Runs with `partial` or `none` cannot produce PASS for release gates.

## R27. Baseline governance, flakiness and retention

- `baseline approve --in <run> --by <who> --reason <why>`. Reason is mandatory and stored in the baseline record.
- Tolerance or case_hash change needs approval and a spec-change record.
- Flaky cases: repeated NONDETERMINISTIC or INCONCLUSIVE_NOISE results are quarantined with runs_seen and a diff distribution. Quarantine blocks gating, not reporting. Cases are not deleted.
- Bisect: `harness bisect --case <id> --good <ref> --bad <ref> --axis commit|impl|knob`.
- Knob catalog schema: name, type, range, default, scope, effect. Every run records its knob values.
- Budget profiles are normative and gate CI.
- Retention defaults (configurable): last 20 runs per case, all baselines kept, failing runs kept 30 days, per-machine disk budget.
- External runtime license and version recorded in every report that uses it.
- Schema versioning: readers reject unknown major versions and accept unknown minor fields.
- Rewrite markers need an `evidence` field (marker format in Rev 0.2, Rewrite markers). Markers without evidence are invalid.

## R28. Telemetry contract

Normative fields (units and types):
- context_tokens (int), kv_bytes (bytes), layer_passes_per_token (int)
- prefill_tokens (int), prefill_ms (ms), prefill_tok_s (float)
- decode_tokens (int), decode_ms (ms), decode_tok_s (float)
- ttft_ms (ms), itl_p50_ms (ms), itl_p95_ms (ms)
- mem_used_bytes, mem_cap_bytes (bytes)
- cache_hits, cache_misses (int), cold_io_bytes (bytes)
- spec_verify_steps, spec_accepted_tokens, spec_drafted_tokens (int); accept_rate = accepted / drafted
- route_digest (string): sha256 over canonical little-endian uint32 of (layer, token_pos, sorted expert ids)
- policy_counters (object)

Sampler rules:
- Ties broken by lowest index.
- Same seed, same logits, same RNG algorithm: identical tokens.
- Different RNG algorithm: the case uses a logit gate, not token equality, and the algorithm is recorded.

## R29. Decode budget calculator

Each component receives a share of the total token latency budget. Shares must sum to at most the total. A component over budget is automatically prioritised for investigation.

Illustrative only (100 tok/s target, 10.00 ms/token):

| Budget line | ms/token |
|---|---|
| weight access and matrix ops | 6.000 |
| attention and KV | 1.500 |
| FFN elementwise | 0.800 |
| dispatch and sync | 0.700 |
| quantisation and conversion | 0.500 |
| sampling and other | 0.500 |

Actual budgets are calibrated per model, backend, memory regime and critical path.

## R30. Agent interface

Every query command supports `--json` with `schema_version`.

```text
moksha-harness inspect --component compute.gemv
moksha-harness coverage --missing
moksha-harness diagnose --case C.gemv.q4_k.m256n1k4096.warm.t4
moksha-harness ceiling --component compute.gemv
moksha-harness compare --last-two
moksha-harness next --priority P0
moksha-harness validate            # dry-run of manifests and matrix
```

Component manifest (`component.schema.json`, example):

```json
{
  "schema_version": "1.0",
  "component": "compute.gemv",
  "contract_version": 1,
  "stage": "C",
  "required_inputs": ["weights", "activation"],
  "required_outputs": ["result"],
  "stateful": false,
  "side_effects": [],
  "fallback_allowed": false,
  "reference_required": true,
  "mandatory_gates": ["abi_validation", "numerical_correctness", "memory_safety", "microbenchmark", "composition", "end_to_end"],
  "promotion_policy": {"require_correctness": true, "require_confirmed_speedup": true, "allow_silent_conversion": false}
}
```

## R31. Spec layout (proposal, not applied)

A modular layout is proposed for a later revision: docs/harness/ with MASTER_SPEC.md, ARCHITECTURE.md, COMPONENT_CONTRACTS.md, ADAPTER_ABI.md, validation/, performance/, runtime/, diagnostics/, optimisation/ and schemas/. This revision keeps a single file. Splitting is a follow-up step.

## R32. Principles

- A change is optimised only when it clears its ceiling, its budget, correctness and the end-to-end pipeline together.
- The harness owns verdicts. Candidates and diagnoses never do.
- Diagnoses are advisory and must cite evidence.
- Harness claims are only as good as its mutation kill rate.
