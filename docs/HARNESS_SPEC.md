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

## No band-aids (rewrite markers)

When a case shows structural overhead/wrong design, mark it:

```text
BANDAID WONT BE OK. REWRITE THIS BIT.
reason: <measured evidence>
scope: <component/stage>
replacement: <what the rewrite must provide>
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


---

# Component Inventory (absolute pieces)

Goal: treat every component as an absolute piece with a measured harness. No guessing.
For each piece: **what it does**, **inputs/outputs**, **harness/test**, **metrics** (time, bytes, throughput, calls/streams), **pass/fail**.

Metrics are mandatory per piece:
- time (ns/us/ms), calls, bytes read/written, throughput (GB/s or tok/s), streams/tiles/dispatches, correctness (max abs diff / gate / checksum).

Status legend: `[ ]` not measured, `[~]` partial, `[x]` measured with evidence.

---

## Workflow (agnostic)
For each component: **baseline impl** (harness + correctness) -> **candidate impl(s)** (same contract, any backend) -> record before/after -> keep fastest correct -> next component.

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
- [x] Correctness: block sizes static_asserted; fp16/bf16 conversions used by kernels.
- [ ] Harness: fp16/bf16 conversion throughput; ggml_row_bytes/quantize type coverage table.
### 2.2 `topology.cpp/h` — CPU feature detection
- [ ] Harness: detect latency; report AVX2/FMA/F16C/VNNI/NEON; verify selected kernel table.
### 2.3 `threadpool.cpp/h` — worker pool / dispatch
- [x] Counters: dispatches/futex waits printed in SHERLOCK.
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
- [x] Probe works (RX 6700 XT detected). Pipeline not ready / F32 UMA only.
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
6. keep only >1.0x measured wins
7. record evidence in docs/TODO.md + this file

**No component is “done” without a harness number.**
