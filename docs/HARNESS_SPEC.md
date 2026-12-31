# Moksha Master Harness Spec (Line Tester)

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
moksha-harness --stage C --component gemv --quant q4_k --impl scalar --case 256x4096 --threads 4
```

Rules:
- Same input -> compare output to reference/baseline.
- Same input -> measure perf.
- Any backend can be plugged in as `impl=<name>`; no pipeline rewrite.
- Candidate runs with existing upstream/downstream pieces: `A(existing) -> B(existing) -> C(new) -> D(existing)`.
- Per component: baseline impl -> candidate impl(s) -> keep fastest correct -> next component.

## Piece contract (required)

Every piece implements:
- `describe()` — name, stage, component, impl, supported quants/layouts, limits.
- `prepare(case)` — allocate/bind/compile; report setup cost separately.
- `run(case, input, output)` — execute.
- `verify(output, reference, tolerance)` — correctness.
- `measure(probes)` — emit JTAG records.

Perf numbers are invalid unless verify passes.

## Observability (ideology)

- **Very light tracing**: tracing is gated/off by default; enabled only when requested (e.g. `MOKSHA_TRACE=1`). No hot-path overhead when off.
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
- wall time ns/us/ms (median/min/p95, warmup excluded)
- throughput (GB/s, elems/s, tok/s)
- bytes read/written
- calls/dispatches/tiles/streams
- threads / affinity
- prefill tok/s, decode tok/s, ms/token (model runs)

Resources:
- arena/RSS bytes
- transfer bytes (host<->device)
- device/queue/dispatch counts (GPU/accelerator)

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
| J-VK | GPU/accelerator | init, device, pipeline, dispatch, bytes, us, correctness vs CPU |

Probe record schema: `{name, stage, component, impl, case, bytes_in, bytes_out, calls, ns, checksum, aux}`.

## Case model (deterministic)

Each case declares:
- `id`, `stage`, `component`, `quant/model`
- generator: seed, shape, distribution, alignment
- reference impl
- tolerance: `exact | abs:<e> | ulp:<n> | cosine:<min> | token_equal`
- accepted layouts/conversions (conversions are measured stages)
- warmup runs, measured runs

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
- Pass: deterministic for fixed seed; encode/decode roundtrip exact.

### 6. Kernels (CPU) — per quant
Components: `ref_scalar.cpp`, `quant_act.cpp`, `iq_quantize.cpp`, `gemv_vnni.cpp`, `gemv_lut_pshufb.cpp`, `attn_avx2.cpp`, `swiglu_fused.cpp`, `dispatch.cpp`
- JTAG: J-QUANT, J-GEMV, J-ATTN, J-ACT, J-NORM, J-ROPE.
- Test all quants: Q4_0,Q4_1,Q5_0,Q5_1,Q8_0,Q2_K,Q3_K,Q4_K,Q5_K,Q6_K,Q8_K,IQ2_XXS,IQ2_XS,IQ2_S,IQ3_XXS,IQ3_S,IQ1_S,IQ1_M,IQ4_NL,IQ4_XS,TQ1_0,TQ2_0,IQ2_M,IQ3_M (when ref available), F16/F32/BF16 paths used.
- Per quant tests: dequant correctness, quantize roundtrip, gemv correctness scalar vs candidate, gemv throughput GB/s, prefill dot/gemm path.
- Per component tests: rmsnorm, rope, attn decode, swiglu/act fused.
- Pass: max_diff within tolerance, no regression.

### 7. Vulkan/GPU/accelerator — per same component
Components: `vk_loader.cpp`, `vk_uma_ctx.cpp`, `vk_spirv_gemm.h`, `vk_expert_affinity.cpp` (and future backends)
- JTAG: J-VK plus same J-QUANT/J-GEMV/J-ATTN as CPU.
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
7. **Re-measure**: end-to-end before/after; keep fastest correct.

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
- Shape: small/medium/large; decode (M=1) + prefill (M>1).
- Threads: 1/2/4/6/12/N; pinned/unpinned.
- Cache state: cold/warm.
- Layout: contiguous/strided/packed; alignment variants.
- Backend impl: any registered adapter.
- Model: tiny/small/medium/large; dense/MoE; supported archs.

### Adapter ABI (agnostic)
Each adapter declares:
`	ext
name, version, kind(cpu|gpu|accelerator|external)
supports(stage, component, quant, layout)
prepare(case) -> handle
run(handle, inputs, outputs)
get_stats(handle) -> JTAG records
cleanup(handle)
`
No backend-specific logic in harness core.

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
- BUILD_FAIL, LOAD_FAIL, VERIFY_FAIL, PERF_REGRESSION, TIMEOUT, OOM, UNSUPPORTED, NONDETERMINISTIC.

### Report artifacts
- report.json (machine-readable)
- report.md (summary table)
- raw JTAG logs
- before/after diff


## Case schema (example)

```json
{
  "id": "C.gemv.q4_k.256x4096.t4",
  "stage": "C",
  "component": "gemv",
  "quant": "q4_k",
  "impl": "scalar",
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
{"name":"J-GEMV","stage":"C","component":"gemv","impl":"avx2","case":"C.gemv.q4_k.256x4096.t4","bytes_in":2097152,"bytes_out":1024,"calls":1,"ns":84231,"checksum":"0x...","aux":{"quant":"q4_k","m":256,"k":4096,"threads":4}}
```

## Adapter ABI (concrete)

```text
describe() -> {name,version,kind,supports[]}
prepare(case) -> ctx
run(ctx, inputs) -> outputs
measure(ctx) -> [jtag_records]
verify(outputs, reference, tolerance) -> {pass,max_diff}
cleanup(ctx)
```
Supports kinds: cpu, gpu, accelerator, external. External adapters wrap binaries/runtimes (llama.cpp, veltra, vLLM, SGLang, etc.) via stdin/stdout/file contract.

## Execution modes
- `--mode quick` (smoke, small matrix)
- `--mode full` (all quants/shapes/threads)
- `--mode nightly` (full + models + external refs)
- `--mode ci` (deterministic subset, regression gate)

## Exit codes
- 0 PASS
- 1 VERIFY_FAIL
- 2 PERF_REGRESSION
- 3 BUILD/LOAD_FAIL
- 4 UNSUPPORTED
- 5 NONDETERMINISTIC/TIMEOUT

## Minimum matrix for 99% coverage

| Area | Minimum required |
|---|---|
| Quants | every supported quant x dequant + quantize(if any) + gemv + gemm/prefill |
| Shapes | M=1 decode + M=16/64 prefill; small/medium/large K,N |
| Threads | 1,4,6,12 (or machine max) |
| Cache | cold + warm |
| Components | every component in COMPONENT_AUDIT.md has at least 1 micro case |
| Slices | token embed->logits slice; load->first token; layer slice |
| Models | every supported local model smoke; selected models full perf |
| Backends | every registered impl x supported cases |
| External refs | at least one reference adapter path (llama.cpp) for logits/perf sanity |
| Regression | baseline stored; CI gate compares |

## Checklist (definition of 99%)
- [ ] All stages A-E have cases.
- [ ] All components listed in COMPONENT_AUDIT.md have cases.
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
example: C.gemv.q4_k.m256n1k4096.warm.t4
```
Case IDs are stable, unique, and used for baselines/reports.

## File formats (normative)

### case.json
Required fields: `id, stage, component, impl, quant?, model?, shape?, threads, seed, cache_mode, layout, reference, tolerance, runs`. Optional: `affinity, env, notes, source`.

### jtag.jsonl (one record per line)
```json
{"name":"J-GEMV","stage":"C","component":"gemv","impl":"avx2","case":"...","bytes_in":0,"bytes_out":0,"calls":1,"ns":0,"checksum":"sha256:...","aux":{}}
```
Required: `name, stage, component, impl, case, bytes_in, bytes_out, calls, ns`. `checksum` required at stage boundaries.

### report.json
Required: `case_id, impl, baseline?, env, verify{pass,max_diff,tolerance}, perf{median_ns,min_ns,p95_ns,runs,warmup,throughput,bytes,calls,threads,cache_mode}, jtag_file, timestamp`.

### baseline.json
Same as report.json plus `baseline_name, machine_id`.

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
- Stage boundaries emit checksum (sha256 of canonical output bytes).
- Golden outputs stored only when explicitly saved: `goldens/<case_id>/<impl>.bin` + metadata.
- Layout changes require a measured conversion stage; no silent reinterpretation.

## Adapter packaging / versioning / sandbox (external)
- Adapters are registered by manifest: `name, version, kind, command/entry, supports, env`.
- Version recorded in report.
- External adapters run as subprocess with declared inputs/outputs only; no harness-core special cases.
- Timeout and capture stdout/stderr; nonzero/timeout => BUILD_OR_LOAD_FAIL or NONDETERMINISTIC_OR_TIMEOUT.

## Environment capture (required in report)
- OS/arch, CPU/GPU, driver/runtime version, threads/affinity, build flags, git commit, timestamp.

## Regression gate
- `baseline check` compares median_ns (or tok/s) and max_diff.
- PERF_REGRESSION when slowdown > `--threshold-pct` and verify PASS.
- VERIFY_FAIL takes precedence.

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
- Cache mode: `cold` => flush/reload buffers per run; `warm` => reuse.

### 5) Verify
- Compare candidate outputs to reference using case tolerance.
- Checksums recorded at stage boundaries.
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
- **Dry-run/validate**: validate case/adapter manifests without executing.
- **Index/search**: query runs by case, impl, model, quant, machine, verdict.
