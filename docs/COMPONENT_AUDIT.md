# Moksha Component Audit (piece-by-piece, Doxygen-style)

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
- [x] Add threadpool dispatch/wait/futex latency histogram (not just totals). (14.35: 12-bucket dispatch-latency histogram + max/total via threadpool_latency_histogram(); printed as SHERLOCK `tp_latency:` and as `hist_ns` in test_component_perf)

---

## 1. PAL / platform (`src/pal/*`)
### 1.1 `pal.h` (interface)
- [ ] Contract audit: clock, alloc, mmap/file IO, futex, NUMA/affinity, huge pages. Doxygen: each API pre/post/units.
### 1.2 `pal_windows.cpp`
- [x] Harness: monotonic_ns resolution/overhead; aligned alloc; mmap/read throughput; futex/wake latency. (14.36: test_component_perf [pal]: monotonic_ns ~25 ns/call (QPF cached), mmap read 77-80 GB/s, pread 1 MiB chunks 24-25 GB/s, futex ping-pong ~250 ns round-trip. Aligned alloc not separately timed.)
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
- [x] Harness: dispatch latency (empty task), barrier cost, scaling 1/2/4/6/12 threads, queue contention; bytes/call overhead. (test_component_perf `[tp N T]` section: empty 1-tile dispatch, barrier(thr tiles), fixed-work scaling 1/2/4/6/12 T; queue contention and bytes/call still open)
- [x] Metric: dispatches/token, waits/token, us/dispatch. (SHERLOCK decode prints tp_dispatches, tp_futex_waits, tp_latency mean/p50/p99/max; per-token deltas derivable; harness resets stats per run)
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
- [~] Baseline F32 SPIR-V GEMM: verified vs O0 float64 oracle on all 4 S7 cases (rel <= 2.02e-06) + benched (honest numbers after unit/timestamp-barrier fixes): decode 0.742 ms = 22.6 GFLOP/s (0.17% of 13.21 TF), prefill 15.2 ms = 17.7 GFLOP/s (0.13%). Host dispatch ~0.24 ms fixed. Bottleneck: one-output-per-invocation scalar shader, 40 CUs idle.
- [~] S7 shader harness (`tools/moksha_shader_harness.cpp`): landed (audit 14.4) — O0 verdict, ReBAR zero-copy, device kernel_ns vs host submit_sync_ns split, empty-submit control, interleaved A/B, J-DEVICE probes.
- [ ] Tiled GEMM candidate: generator `tools/gen_vk_gemm_tiled.py` written (1 inv = 4 W-rows x 1 token, /4 X traffic, 4 independent FMA chains); NOT yet assembled/spirv-val'd/A-B'd.
- [ ] Quantized Vulkan GEMV/GEMM kernels (ALL quants) — not implemented. Start Q8_0, then Q4_K, then others.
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
- [~] Harness: req/s, latency, streaming overhead. (14.36: GET /health 200 req in 47-52 ms = ~4.0k req/s, 236-261 us/req; POST /v1/completions max_tokens=1 median 0.57-0.61 ms = ~1.65-1.77k req/s; streaming overhead not measured)
### 12.2 `openai_server.cpp/h`
- [~] Harness: request parse/dispatch/stream throughput. (14.36: completions request throughput measured in test_component_perf; SSE streaming throughput not measured)
### 12.3 `chat_template.cpp/h` / `json.cpp/h`
- [x] Harness: parse/render cost. (14.36: JSON parse 231 B chat request ~1303 ns/req (177 MB/s); ChatML render 162 B ~58 ns/req; JSON response write 258 B ~59 ns/req)

## 13. End-to-end model matrix (real decode proof)
- [x] `E:\Tiny-Moe.Q4_K_M.gguf` 4T/6T/12T measured (overhead-dominated, 146-155 tok/s).
- [x] `E:\Llama-3.2-1B-Instruct-Q8_0.gguf` 4T BW-bound 28.3 tok/s decode.
- [x] `E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf` 13.0 tok/s 4T.
- [x] `E:\s1-mini-IQ3_S.gguf` 13.0 tok/s 4T (IQ3_S end-to-end).
- [x] `E:\Qwen2-1.5B-Instruct.IQ1_M.gguf` 5.5 tok/s 4T (IQ1_M end-to-end).
- [x] `E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf` 2.9 tok/s 6T (MoE).
- [ ] All supported models benchmarked (prefill+decode, same prompt/settings) and recorded.
- [ ] Unsupported-arch models: dory2/laguna/inkling2_loop/muse-glimmer/qwen4exp/k2-horizon/deepseek4-dspark/dflash family (see TODO).
- [x] phi3 architecture supported (Phi-3-mini-4k/128k, Phi-4-mini): fused attn_qkv + fused ffn_up [gate|up] + LongRoPE factors/attn_factor; see 14.37, Gate P3.
- [x] bitnet architecture supported (BitNet b1.58-2B-4T TQ2_0 loads and generates; see 14.22, Gate BN).
- [x] mistral3 architecture supported (Ministral-3-3B): YaRN RoPE + attention temperature scaling + tekken tokenizer; see 14.39, Gate M3.

## 15. External engine references (loom / hrx-system)
Reference: `C:\Users\rr\Desktop\sources\hrx-system` (ROCm/HRX "Loom": compiler + runtime + `loom-serve`), verified working on this box:
- `sources\loom-serve-0.3.0\loom-serve.exe` — serves source-defined models over HTTP (`/v1/chat/completions`); fixture-text model verified end-to-end (weights.safetensors generated via fixture `parameters.py --key bias --value 2`, response `bbaabbab`).
- `sources\amdf-info-0.3.0\amdf-info.exe` — libamdf device probe: detects RX 6700 XT `gfx1031` RDNA2 40 CU via OS driver, **no ROCm SDK needed** (relevant for future GPU path per component).
- `sources\hrx_loom-0.3.0-py3-none-win_amd64.whl` — Python compiler tools (`loom-compile`, `loom-check`, `loom-run`, ...).
- x86 packed-dot contract layer (`loom/src/loom/target/arch/x86/packed_dot_contract.*`): models `vector.dot4i<u8s8>` etc. per feature family (AVX512_VNNI / AVX_VNNI / AVX_VNNI_INT8) with exact lane signedness — design reference for Moksha's per-feature GEMV dispatch (`gemv_vnni.cpp` avx2 vs vnni split).
- Device URIs: `--device=task` (CPU task system), amdgpu/rdna URIs via libamdf for RX 6700 XT.
- [ ] Compare loom-serve serving ABI (paged history, retained sessions, speculative `draft_depth`) against Moksha server design.
- [ ] When porting a component to Vulkan/GPU: benchmark loom native amdgpu path vs Moksha Vulkan path on gfx1031.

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

### 14.1 IQ GEMV rewrite campaign (complete, 2026-12-31)

All 9 IQ quant GEMV paths rewritten from scratch as true AVX2 q8_K dots
(technique verified against `sources/llama.cpp/ggml/src/ggml-cpu/arch/x86/quants.c`;
grid/sign tables verified byte-identical to `ggml-common.h`). Every kernel:
standalone 64-seed integer-exact check -> selfcheck (opt-scalar = 0 or float-ULP,
f32-ref, extreme-activation, determinism, batch4 parity) -> gateA -> 44/44 ctest
-> committed with before/after numbers (rows=256, k=4096, iters=200, 1T ceiling ~32-34 GB/s):

| type | scalar GB/s | AVX2 GB/s | speedup | commit |
|---|---|---|---|---|
| IQ2_XXS | 0.50 | 3.91-4.10 | ~8.0x | ca6bb9b |
| IQ2_XS | 0.59 | 4.10-4.14 | ~6.9x | 8a40003 |
| IQ2_S | 0.63 | 5.19 | 8.25x | 39b1ee8 |
| IQ3_XXS | 0.73 | 4.84 | 6.66x | 9779783 |
| IQ3_S | 0.75 | 4.08-4.18 | ~5.5x | d97fc0e |
| IQ1_S | 0.49 | 2.22 | 4.58x | cc91be9 |
| IQ1_M | 0.43 | 2.03 | 4.73x | cc91be9 |

Bugs found in old code and fixed during the campaign (mandate: rewrite, not patch):
- IQ3_S: broken hand-rolled hsum (no-op shuffle selector -> `2*(t0+t2)`).
- IQ3_XXS: scalar q8_K factor 0.125 where GGML + own dequant use 0.25 (2x error).
- IQ1_S/IQ1_M scalar q8_K: `iq1s_grid` indexed as byte offset (8x stride error)
  while the dequant path used correct element indexing.

Correctness anchors all green at each landing: `test_iq_kernels` (in ctest),
`test_gateA_kernels`, `moksha-kernel-harness --selfcheck` ALL PASS.

### 14.2 Independent O0 oracle (HARNESS_SPEC R4 / rule 4, 2026-12-31)

The selfcheck previously anchored IQ dots only to the scalar path (O1) — an
error shared by both impls would be invisible (`UNVERIFIED_REFERENCE`). Added
`o0_oracle_dot` in `tools/moksha_kernel_harness.cpp`: a float64/long-double
dequant+dot written directly from the block layouts, sharing no code with
either GEMV path, consuming the same q8_K activations the kernels consume.
The selfcheck now reports `max|opt-O0|` and `max|scalar-O0|` per type.

Final verdict (rows=256, k=4096): all 9 IQ types match the independent O0
oracle to float-ULP level (max 1.5e-05). IQ4_NL/IQ4_XS: exactly 0.

Oracle bugs found and fixed while building it (recorded so they are not
repeated): IQ2_XXS aux32 read at stride 4 instead of 8 bytes; IQ3_XXS missing
`qs` advance across sub-blocks and 0.25 instead of the GGML dequant factor
0.5 (the dot kernel's 0.25 factor is the dequant factor 0.5 halved by q8_K
activation quantization — these must not be conflated).

### 14.3 Vulkan kernels verified + benchmarked on the dGPU (2026-12-31)

Context: `moksha-vk-probe` established the UMA gate rejects the RX 6700 XT
(dGPU, needs iGPU + VK_EXT_external_memory_host), so no Moksha Vulkan kernel
had ever executed on it. New tool `tools/moksha_vk_gemm_check.cpp` (zero SDK,
same C-ABI discipline as the probe) builds a plain compute device, and runs
the real `kMokshaSpirvUmaGemm` SPIR-V module with:

- Queue selection: COMPUTE-only family (flags=0xe on this card = family 1,
  the async-compute engines), NOT family 0 (0xf, graphics) per user direction
  "use compute units not the 3D graphics units".
- SAM/ReBAR zero-copy (user direction; SAM == Resizable BAR): a
  DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT type (t14, flags 0xc7, heap h1 =
  12,272 MiB) exists on this machine, so the host maps the full 12 GB VRAM
  and W/X are written directly into it; Y is read straight back. No staging
  buffers, no copies. `auto` mode picks ReBAR when present; `staging` forces
  the classic copy path for A/B comparison.
- Verification vs the gateA-verified KernelTable F32 GEMV (heap-resident
  copies — never read the uncached BAR from the CPU: that mistake once made
  the "CPU anchor" take 209 ms for 17 MFLOP because it was timing PCIe BAR
  reads, not the CPU).

Evidence (RX 6700 XT, RDNA2, api 1.4.315):
- Verify 256x8x4096: rel 1.78e-06 PASS. 2048x512x4096 (ReBAR): rel 2.85e-06 PASS.
- GPU 256x8x4096: ~0.8 ms (fixed submit+readback overhead dominates; 32
  workgroups). 2048x512x4096: 651 ms = 13.2 GFLOP/s = 0.10% of the 13.21
  TFLOP/s FP32 peak (2560 SP x 2 x 2.581 GHz). CPU anchor 1T: ~38 GFLOP/s
  (~9% of the 5600X's 883 GFLOP/s all-core AVX2 peak — sane for GEMV).
- Verdict: the memory path is NOT the bottleneck; the naive
  one-output-per-workgroup shader is (40 CUs idle, latency-bound). Next GPU
  step is a tiled GEMM shader (4x4/8x8 output tiles per workgroup, X reused
  across rows, W reused across tokens), FP16 optional (26.43 TFLOP/s peak).

Vulkan ABI traps recorded (all hit live):
- `vkEnumeratePhysicalDevices`/`vkCreateDevice`/`vkGetPhysicalDevice*` are
  INSTANCE-dispatch: vkGetInstanceProcAddr(nullptr, ...) returns NULL for
  them; must query after vkCreateInstance through the instance handle.
- `vkGetPhysicalDeviceProperties` writes the FULL ~728 B struct (5x u32 +
  256 B name + 16 B uuid + ~416 B limits + 20 B sparse). A 276 B "head"
  struct smashes the stack — symptom appeared at vkDestroyInstance, long
  after the offending call. Pad the tail (opaque_tail[744]).
- `VkWriteDescriptorSet` ends with pImageInfo/pBufferInfo/pTexelBufferView
  (3 pointers), not a single pointer.
- Device-level lookups need the "vk" prefix: stringized field names give
  "GetDeviceQueue", the loader wants "vkGetDeviceQueue".
- sType constants (verified vs SDK 1.4.363.1): SUBMIT_INFO=4,
  MEMORY_ALLOCATE=5, BUFFER_CREATE=12, SHADER_MODULE=16, PIPELINE_SHADER=18,
  COMPUTE_PIPELINE=29, PIPELINE_LAYOUT=30, DESC_SET_LAYOUT=32, DESC_POOL=33,
  DESC_SET_ALLOC=34, WRITE_DESC_SET=35, COMMAND_POOL=39, CMD_BUF_ALLOC=40,
  CMD_BUF_BEGIN=42, MEMORY_BARRIER=46; descriptor type 7 = STORAGE_BUFFER.

### 14.4 S7 shader harness (`tools/moksha_shader_harness.cpp`) — landed 2027-01-01

Spec-conformant per HARNESS_SPEC §7: probe/init, ReBAR zero-copy buffers +
upload, correctness vs the O0 float64 oracle (rule 4 — the verdict owner), O1
local F32 GEMV reference (verified vs O0 each run), device `kernel_ns` via
timestamp query pool split from host `submit_sync_ns` (R8), empty-submit
dispatch-overhead control, interleaved CPU/GPU bench rounds (rule 6), J-DEVICE
probe records, named ceilings (13.21 TF FP32 / 26.43 TF FP16 / 384 GB/s).
Self-contained: no moksha_lib, MSVC-buildable (`cl /O2 /std:c++20 /EHsc /MD
/I<moksha-root> tools\moksha_shader_harness.cpp`).

Verification (all 4 cases, tol 1e-3, O0-owned):
- decode_256x8x4096: rel 1.83e-06 PASS; prefill_512x64x4096: rel 2.02e-06 PASS.
- device kernel_ns for decode GEMV: 0.005 ms (496 ticks x 10 ns/ts).

Traps this harness burned down (all measured, not inferred):
- **NULL-handle capture** (the amdvlk64 0xC0000005 "unfixable" crash):
  `VkDescriptorSetAllocateInfo dsai{..., dp, ...}` declared BEFORE
  `vkCreateDescriptorPool` baked a NULL pool into the create-info; the driver
  faulted in vkAllocateDescriptorSets. Same trap on
  `VkCommandBufferAllocateInfo`/command pool. Crash location "wandered"
  (pool -> DSL -> teardown) because each crashed run left the driver in a
  different state — that wandering was the misdirection. Rule: declare
  create-infos that reference a handle AFTER the handle exists.
- **GetQueryPoolResults stride**: with 64_BIT|WITH_AVAILABILITY each query is
  16 bytes and query i is written at i*stride. Passing stride = whole-buffer
  size sent query 1's data OUTSIDE the buffer -> read back as t1=0, a1=0
  (~2^63-tick deltas, "1.8e14 ms"). Stride = bytes-per-query (16), not the
  allocation size. WAIT_BIT is 0x2 (not 0x40); stage bits verified vs header:
  BOTTOM_OF_PIPE=0x2000, HOST=0x4000, COMPUTE=0x800.
- **props struct ABI**: real sizeof=824, limits@296 (4-byte align pad after
  the UUID — VkDeviceSize members inside limits force 8-alignment),
  timestampPeriod@720. Measured with a probe compiled against the real SDK
  header, not inferred; two prior offset guesses (332, 664) and one heuristic
  float-scan (15.9961) were wrong. The harness prints period=10.0000 ns/tick
  (a round 10.0 — plausible AMDVLK constant; sanity-checked by the 496-tick
  0.005 ms decode reading).
- Compiler ruled out as a factor: MinGW and MSVC builds crash/fault
  identically (user hypothesis "vulkan may require msvc compiling" — tested,
  disproven, kept as documentation).
- SPIR-V module under test spirv-val CLEAN (357 words, extracted via
  MOKSHA_SPV_OP macro expansion).

### 14.5 Prefill phase instrumentation + the two prefill fixes (2027-01-01)

Instrumentation first, fixes second (skill rule: never optimize by guesswork).

Instrumentation:
- SHERLOCK-PF phase timers (MOKSHA_TRACE=1) added to
  `run_prefill_chunk_batched` (engine.cpp): pf_qkv/pf_attn/pf_wo/pf_ffn/
  pf_moe/pf_prep, printed at end of `prefill()`. Before this, prefill had
  ZERO observability — decode had phase timers, prefill did not.
- Measured split (Llama-1B Q8_0, 512-tok prefill, 12T): ffn_gemm 67.6%,
  attn/loop 21.0%, qkv 6.4%, wo 4.4%, prep 0.6%. The GEMM probe alone said
  "GEMM is slow"; the phase split said which GEMM and what else.

Fix 1 - Q8_0 batch-GEMM rewrite + B-blocking (commits 574e2de, 2c7ca43):
- 2-row microkernel -> 4-row x 4-token (activation line serves 4 rows, 16
  concurrent maddubs chains). 2048x4096 12T: B=32 228->342 GF (regression
  fixed), B=8 314->348, B=1 158->205.
- B-blocking: B>8 dispatched as 8-token sub-batches (measured sweet spot;
  B>=16 regressed ~20% at the true FFN shape 8192x2048). 8192x2048 B=32:
  268->318 GF.
- E2E: prefill 77 -> 114 tok/s on this model, ffn phase 3.37->2.77 s.

Fix 2 - batched prefill attention + exact-ring bug (commit d3dd4e5):
- attn/loop was B pool dispatches per layer (kv_.attention_decode per token
  inside the batched chunk). New `KvCache::attention_decode_batch`: one
  dispatch over the (B x n_heads) tile space; per-(token,head) math
  unchanged. attn/loop 1021->854 ms.
- BUG the A/B exposed: kExactLocalRing=32 was overwritten within one
  32-token store burst (store t clobbers the cell of t-32), so tokens
  earlier in the chunk read clobbered exact-local cells. Only the chunk's
  LAST token was unaffected - the single-position layer trace looked clean
  at layer 0 and diverged first at layer 1 attn_heads (measured: l2
  1.7303 vs 1.7275, identical q/k/v). Ring 32->64 (16 window + 32
  in-flight chunk + 8 spec snapshots).
- Verification: layer traces bit-identical batched-vs-interleaved;
  24-token generation hash-identical to the pre-change binary; 44/44
  ctest; gateA PASS; 24-token self-consistency across chunk shapes.

Verification gate for ANY prefill-path change (add to HARNESS_SPEC habits):
stash A/B on identical prompt+seed, MOKSHA_TRACE_LAYER hash compare, AND
full-generation text hash compare - a single-position trace is necessary
but NOT sufficient (it watches one token; in-chunk order bugs hit the
others).

### 14.6 IQ2_M/IQ3_M mandate: file-level verdict + the real gap (IQ3_S batch) closed (2027-01-01)

User mandate: "IQ2_M / IQ3_M - MODEL NEEDS YOU TO ADD SUPPORT".

Verdict from parsing the actual GGUFs on disk (s1-mini-IQ3_M.gguf,
Ministral-3-3B-IQ3_M.gguf): IQ2_M and IQ3_M are NOT block formats. They are
`general.file_type` mixtures (27/29 in gguf constants.py); no block_iq2_m /
block_iq3_m exists in ggml-common.h (web-verified; local llama.cpp checkout
predates them). Both files contain ONLY IQ3_S (138/127 tensors), Q5_K
(attn_v/attn_output/ffn_down), Q6_K (output) - all already implemented.
So "add IQ3_M support" really means "make the IQ3_S tensors fast", which was
the weakest prefill component: with no IQ3_S branch in gemm_batch_rows,
every IQ3_S tensor fell through to B per-token GEMV calls.

Fix: IQ3_S branch in avx2_gemm_batch_rows (commit 73e2dce). The GEMV kernel
spends its time on ROW data (9-bit index assembly + 512-entry iq3s_grid
gather + sign expansion); the batch path decodes it once per
(row, superblock) per 64-token chunk and reuses it across all tokens'
q8_K activations. Accumulation contract identical to the GEMV kernel
(maddubs->madd int32, per-sub-block scale, double block accumulation).

Evidence (kernel probe 1024x3072 12T, GFLOP/s):
- B=1 78 (gemv route, unchanged) | B=8 208 | B=16 238 | B=32 283
- before (per-token fallthrough): B=8 ~90, B=16 ~118, B=32 ~46 (measured
  via the phase split, ffn_gemm 1261.7 ms of 256-tok prefill)
- E2E s1-mini-IQ3_M: 256-tok prefill 97 -> 224 tok/s (+130%); 1725-tok
  CLI prefill 22.5 -> 100 tok/s; decode 51.8 tok/s unchanged (already at
  its wall).
- After the fix the s1-mini phase split moves to: ffn 41.7%, attn 30.1%,
  qkv 16.9%, wo 9.5% - the next prefill targets are now attn and qkv
  (both dominated by per-token work), then a Q5_K batch kernel (ffn_down
  is Q5_K here and uses the Q4_K-structure batch kernel? no - Q5_K has NO
  batch branch, it also falls through; that is the next kernel to write).

### 14.7 Q5_K + Q6_K batch GEMMs (2027-01-01)

Both were per-token GEMV fallthroughs in avx2_gemm_batch_rows; both now
decode (row, superblock) weight data once and reuse it across the batch.

Q5_K batch (d3a142a):
- High-bit plane folded into nibbles -> 8 unsigned 5-bit vectors once;
  per-token fp32 acc via fmadd(d*xb.d, cvtepi32(sumi)), scalar summs,
  final hsum(acc)+summs - bit-for-bit the AVX2 Q5_K GEMV order.
- Kernel probe: 1024x3072 B=32 358 GF | 3072x1024 B=32 433 GF.
- E2E: s1-mini-IQ3_M +2.4% (its Q5_K ffn_down was already served fast by
  the 4-row GEMV tile path at k=1024 - honest A/B with MOKSHA_NO_Q5K_BATCH:
  216.4 vs 221.5 tok/s). Kept: Q5_K-heavy models, and the decode-once
  structure is the one the other K-quants share.

Q6_K batch (5589859) - TWO attempts, the first one failed and is recorded:
- v1 (scalar d0..d3 lane extraction per token, GEMV-style): REGRESSED -
  6144x2048 B=32 134 GF vs 163 at B=1. The GEMV's scalar extraction does
  not amortize; do not ship scalar lane extraction in a batch kernel.
- v2 (final): scales and the -32*bsums correction ride on int32 lanes via
  mullo_epi32/add_epi32 - exact in the integer domain regardless of
  grouping, so bit-identical to the GEMV scalar path, with zero per-token
  stores. 6144x2048 12T: B=1 163 (gemv route) -> B=8 228, B=16 235,
  B=32 230 (+41% over fallthrough). 1024x3072: B=32 180.
- E2E MiniCPM5-2B Q4_K_M (43 Q6_K tensors, ffn phase was 71.9% of
  prefill): 256-tok prefill 67.3 -> 70.5 tok/s, ffn 2605 -> 2430 ms;
  CLI 2158-tok prefill 37.0 -> 41.6 tok/s (+12%).
- Verification: selfcheck ALL PASS (incl. Q5_K/Q6_K opt-O0 2.4e-05/1.5e-05),
  gateA PASS, test_iq ALL PASS, 44/44 ctest.

Batch-branch coverage in avx2_gemm_batch_rows now: Q4_K, Q5_K, Q6_K,
Q8_0, IQ3_S, F16/BF16. Remaining fallthrough: Q2_K, Q3_K, IQ2_*, IQ1_*,
TQ*, and F32 (still per-token; F32 measured 101-174 GF vs ~560 ref).

### 14.8 Q5_K/Q6_K batch correctness bugs + B=8 parity probe (2027-01-01)

A verification GAP closed: the selfcheck's batch4 gate calls gemv_rows, not
gemm_batch_rows - so the batch branches from 14.6/14.7 had NO B>1 parity
check. Added a harness probe: B=8 gemm_batch_rows, every token row compared
against that token's own B=1 gemv_rows. It caught REAL bugs in committed
code (2c7685d):

1. Q5_K + Q6_K batch v1: accumulators declared outside the 4-token-group
   loop -> tokens 0..3 double-summed, tokens 4+ never written. THIS produced
   MiniCPM5-2B garbage output (zarzarzar...) - a broken model output that
   the earlier E2E "wins" (+4.7%/+12%) were measured on. Retracted.
2. Q5_K: min-correction sign flipped (+dmin vs GEMV's negative dmin).
3. Q6_K: -32*sg*bsums correction broadcast over 4 lanes (4x over-
   subtraction) + wrong (AVX-VNNI) weight layout.
4. IQ3_S batch: d*xb.d not rounded through float -> broke bit-exactness.

v3 structure: superblock-outer (decode once for the whole 64-token chunk)
+ per-token accumulator arrays. Kernel 6144x2048 12T: Q5_K B=8 506 /
B=32 483 GF (was 360); 2048x6144: Q5_K 455, Q6_K 281 (old pre-existing
Q6_K branch: 184). Discovery: Q6_K ALREADY HAD a decode-once batch branch
(574e2de era) - the "no batch branch" premise was wrong; honest E2E
MiniCPM A/B: 66.4 -> 67.7 tok/s (+1.9%), text coherent again.

LESSON (rule 10): every batch kernel needs a B>1 batch-vs-gemv parity gate
IN THE HARNESS, not just B=1. The B=1 check routes to gemv and cannot see
the batch branch at all.

### 14.9 ffn sub-phase timers + Q6_K decode-hoist (2027-01-01)

Extended SHERLOCK-PF with ffn sub-phases: { gate_up | mid_q | down }
(engine.cpp EnginePhaseTimer: pf_ffn_gu_ns / pf_ffn_midq_ns / pf_ffn_dn_ns,
printed inside the ffn_gemm line).

Evidence (MiniCPM5-2B Q4_K_M, 256-tok prefill, MOKSHA_TRACE=1):
- ffn 2620 ms = gate_up 1365 | mid_q 24.4 | down 1255. The hypothesized
  ~1 s of non-GEMM ffn cost (norms/quantize/glue) is REFUTED: mid_q is
  0.7% of prefill. ffn is ~100% GEMM.
- Engine-vs-probe rates: gate_up (2x Q5_K 6144x2048) ~434 GF/s aggregate
  vs probe 485 (67 MB weights, beyond L3 - probe is honest); down
  (Q6_K 2048x6144) 223 vs probe 281. The engine runs the same kernels at
  85-90% of probe rate (weights cold from RAM each layer) - there is NO
  hidden non-GEMM ffn cost and NO missing batch branch.
- Real gap fixed: v3 Q6_K batch branch decoded w1..w4 INSIDE the
  per-token loop. Hoisted above the token loop (commit b365b2d):
  kernel B=32 281 -> 299 GF; E2E down sub-phase 1255 -> 1132/1135 ms,
  prefill 60.3 -> 63.7/68.8 tok/s across two runs.
- All gates: B=8 batch-vs-gemv [OK], selfcheck ALL PASS, gateA PASS,
  test_iq ALL PASS, 44/44 ctest; MiniCPM CLI text coherent.

Where MiniCPM prefill seconds now go (68.8 tok/s run): ffn 70.9%
(GEMM-bound, kernels at 85-90% of their measured ceiling), attn 11%,
qkv 9%, wo 7%, prep 1.5%. The next ffn win would have to come from the
kernels themselves (Q5_K gate_up 485 GF is 87% of the Q4_K rate on the
same shape - the 5th unpack bit plane is the measured cost), or from
overlapping weight streaming with compute.

### 14.10 attn sub-phases + alpha exp-skip (2027-01-01)

SHERLOCK-PF attn/loop split into { kv_store | attn_batch }, plus a
logits_gemv line for the last-chunk logits GEMV that ran OUTSIDE all
phase timers (that was the phases-sum vs wall gap).

s1-mini 256-tok prefill: attn/loop 311 ms = kv_store 76.0 + attn_batch
235.2; logits_gemv 22.5 ms. Arithmetic: 4.4M attends / 235 ms =
~53 ns/attend -> the inner loop is the cost, and it called std::exp
TWICE per attend (softmax running-max rescale).

Fix (6665936): alpha = exp(m_prev - m_new) == 1.0f exactly when the
score does not raise the running max (m_prev == m_new; exp(0) = 1.0 in
IEEE) - the common case inside a prefill chunk. Skipping the libm call
there is bit-identical. Applied to BOTH attention paths (single-token
attend_pos in execute_layer_attention and the batched
attention_decode_batch).

Measured: s1-mini CLI prefill 100.2 -> 108.1 tok/s (+8%), 24-tok
generation hash-identical to the frozen pre-change binary
(moksha_ref_exp.exe). MiniCPM5-2B 42.8 -> 43.7 tok/s, hash-identical.
44/44 ctest, gateA PASS, test_iq ALL PASS.

Remaining attn_batch headroom: ~53 ns/attend is still 2-3x a pure
fp16-dot+exp+fmadd; the next suspects are dot_rotated_q_key's mode
dispatch per attend and the exact-island/ring slot arithmetic.

### 14.11 F32 batch GEMM (2027-01-01)

Discovery: avx2_gemm_batch_rows had NO F32 branch - F32 fell through to
per-token gemv_rows (the measured 101-174 GF).

Kernel rewrite (27ac639): 2-row x 4-token microkernel, 16 NAMED
accumulator registers (even/odd pair per row-token = the F32 GEMV's
acc0/acc1 split, so the add order is bit-identical; B=8 batch-vs-gemv
[OK]). Variant A/B on the probe (1024x3072 12T):
- 4r x 1t (array accs): 147 GF - W re-read B times, L3-bound
- 2r x 2t: 152 GF
- 2r x 4t (array accs): 176 GF - runtime-indexed acc arrays SPILL;
  named registers are the difference
- 1r x 8t (named): 173 GF - 8 x-loads per weight load starve ports
- 2r x 4t (named): 200-216 GF  <- shipped

Lesson: named accumulators vs arrays is worth ~40 GF here; the
compiler cannot keep runtime-indexed register arrays in registers.

Ceiling analysis: at B=32 the aggregate weight traffic is B/4 x W =
~400 GB/s from L3 - the kernel is now L3-bandwidth-bound, not
latency-bound. Further gains need weight-stream overlap or smaller
re-read factors with wider register budgets (AVX-512 class).

### 14.12 attention alpha==1 rescale-skip (2027-01-01)

Second bit-exact win on the attn_batch hot path (1e3d1cd). The
vd-wide acc_rot/acc_exact rescale loop (`acc[i] *= alpha`) runs on
every attend after the first, but alpha == 1.0f exactly when the score
does not raise the running max (m_prev == m_new) - and x*1.0f == x in
IEEE, so skipping the whole loop then is bit-identical. Same condition
as the 6665936 exp-skip; together they remove exp + rescale from the
majority of attends.

Evidence: attn_batch sub-phase 235.2 -> 189.2 ms (-20%, s1-mini
256-tok prefill). s1-mini CLI prefill 108.4 -> 119.4 tok/s (+10%),
24-tok gen hash-identical vs frozen pre-change binary
(moksha_ref_resc.exe). MiniCPM5-2B 43.7 -> 46.4 tok/s (+6%),
hash-identical. Both attention paths. 44/44 ctest, gateA, test_iq,
selfcheck ALL PASS.

attn_batch residual now ~189 ms / 4.4M attends = ~43 ns/attend.
Remaining per-attend cost: the per-attend k_mode_ dispatch inside
dot_rotated_q_key + madd_rotated_value, and the ring-slot pointer
arithmetic (pos_slot_of/exact_k_ptr_seq per attend). Hoisting the
mode dispatch to a per-head function pointer (set once per head-task,
not per attend) is the next candidate.

### 14.13 attn ablation instrument + F16C K/V encode (2027-01-01)

Two changes (d160902), instrument first:

1. MOKSHA_ATTN_ABLATE=1 (env-gated, default off, instrument only) in
both attend_pos loops: constant score + constant madd weight removes
the softmax math cost with identical loop structure. Measured (s1-mini
256-tok prefill): attn_batch 193.1 -> 121.6 ms. So exp+rescale = 37%
of attn_batch (already minimal after the 6665936 exp-skip); dot +
madd + slot math = 121.6 ms. The attention win therefore moved to
kv_store.

2. kv_store was 76.3 ms / 5632 store_kv calls = 13.5 us per
token-layer. Root cause: encode_rotated_kv's FP16 path is a SCALAR
fp32_to_fp16 loop (~2.4M conversions per prefill over K/V stores).
Fix: encode_fp16_f16c - _mm256_cvtps_ph, 8 lanes/op,
round-to-nearest-even = the scalar rounding (bit-identical).

Measured: kv_store 76.3 -> 61.6 ms (-19%); attn/loop 269 -> 258 ms.
s1-mini CLI prefill 119.2 -> 120.4 tok/s, hash-identical vs frozen
binary (moksha_ref_enc.exe). MiniCPM 46.4 -> 46.5 hash-identical.
44/44 ctest, gateA, test_iq, selfcheck ALL PASS.

Also in d160902: dot_rotated_q_key / madd_rotated_value now cache
detect_cpu_features() in function-local statics (up to 4 cross-TU
calls per attend removed). Measured NOISE-LEVEL on attn_batch
(189.2 -> 187.5-197.1 across runs): kept because it is semantically
identical and strictly less work, recorded honestly as no win.

attn_batch residual ~196 ms / 4.4M attends = ~44 ns/attend, of which
~16 ns is exp (measured by ablation). Next candidates: the exact-ring
eslot branch mispredict (is_exact flips per position between sink /
local-ring / compressed), and key_slot_ptr addressing.

### 14.14 attn_batch suspects closed + Q3_K batch GEMM (2027-01-01)

attn ablation level 2 added (MOKSHA_ATTN_ABLATE=2, forced
is_exact=false in both attend_pos loops, same env-gate instrument
pattern). Measured (s1-mini 256-tok prefill, attn_batch sub-phase):
- ABLATE=0 (real):      188.1 ms
- ABLATE=1 (no softmax): 121.3 ms  -> exp+rescale share ~67 ms
- ABLATE=2 (no exact):   123.2 ms  -> exact-island share ~65 ms

The two shares are the same size, so the is_exact branch-flip
misprediction suspect is REFUTED: forcing every attend onto the
compressed path costs the same as removing all softmax math. The
exact-island cost is bandwidth (FP16 = 2 B/dim vs compressed
~0.5 B/dim) - the measured price of the exact-islands accuracy
design. attn_batch is now fully accounted; no cheap win left there.

Q3_K batch GEMM (d45a159): was a per-token fallthrough to the LUT
GEMV. Decode-once branch: per (row, superblock) decode the 8
three-bit weight planes + 16 six-bit scale broadcasts ONCE, per token
only maddubs/madd/mullo. The B=8 batch-vs-gemv parity gate (Q3_K
added to gcases) caught one association bug BEFORE commit: batch had
d*(float)(...)*xb.d, GEMV computes d_full = dw*xb.d first. Fixed ->
[OK] bit-identical.

Measured (1024x3072 12T): fallthrough 154.7 GF (MOKSHA_NO_Q3K_BATCH=1)
-> 366.2 GF at B=32 (2.4x). B=8 246, B=16 277. 44/44 ctest, gateA,
test_iq, selfcheck ALL PASS.

Remaining GEMV fallthroughs: Q2_K, IQ2_*, IQ1_*, TQ*, F16/BF16 done
earlier, Q1_0/PQ/Q2_0/PTQ (degenerate 1-bit types, low value).

### 14.15 Q2_K batch GEMM (2027-01-01)

Decode-once branch (076f498), same structure as Q3_K/Q4_K: per
(row, superblock) decode the 8 two-bit weight planes, the per-pair
scale broadcasts and the mn values ONCE, per token only
maddubs/madd/mullo + the scalar min-correction. d and dmin formed as
fp32 products first - the association rule the Q3_K parity-gate catch
codified - and the B=8 batch-vs-gemv parity gate passed on the FIRST
probe run (no rework needed this time).

Measured (1024x3072 12T): fallthrough 175.2 GF (MOKSHA_NO_Q2K_BATCH=1)
-> 302.4 GF at B=32 (1.7x). B=8 256, B=16 277. 44/44 ctest, gateA,
test_iq, selfcheck ALL PASS.

Batch GEMM coverage now: Q8_0, Q4_K, Q5_K, Q6_K, Q3_K, Q2_K, IQ3_S,
F32 (+F16/BF16 earlier). Remaining fallthroughs: IQ2_*, IQ1_*, TQ*
(exotic low-bit, lower model coverage), Q1_0/PQ/Q2_0/PTQ (degenerate
1-bit types).

### 14.16 qwen tokenizer failure root-caused + ternary scale guard (2027-01-01)

Investigation (58bd074), by dumping the GGUF KV + tensor sections
directly with a python parser (docs: the tools were added under
Temp/opencode/):

1. D:\qwen-tq2-fixed.gguf: 530 KVs, all bitnet/qwen metadata, ZERO
   tokenizer arrays. Tokenizer::init refusal was CORRECT - the file is
   stripped. The tokenizer for this checkpoint lives in
   E:\qwen-tq1-tok.gguf (tokens x151936 + merges x151387).

2. E:\qwen-tq1-tok.gguf loads but generated garbage text. Measured
   root cause: ~5.8% of TQ1_0 block scales (14998/257688 sampled,
   IDENTICAL count in all three qwen-tq1* files) are NaN - converter
   artifact, weights poisoned end to end. The tq2 file's TQ2_0 scales
   are finite but carry outliers like 2700.0 (typical 0.01): its
   per-tensor scale KV says absmean but the block d fields disagree.

3. bitnet-b1.58-2B-4T-TQ2_0.gguf refuses with 'architecture bitnet is
   not implemented' - correct (no tensor contract), separate backlog
   item if that arch is ever wanted.

Fix shipped: engine-init scan of every TQ1_0/TQ2_0 tensor's block-scale
fp16 headers (sampled to <=64K reads per tensor; mmap fast path, pread
fallback). Non-finite scale -> loud refusal with a precise diagnostic
instead of silent garbage. s1-mini IQ3_M generation HASH-IDENTICAL vs
frozen binary: the guard does not touch valid models. 44/44 ctest,
gateA, selfcheck ALL PASS.

Backlog status: qwen-tq2 tokenizer item CLOSED (refusal correct, files
corrupt upstream - the fix is a better converter, not an engine
change). Llama-1B speculation rejections (5/122) still open.

### 14.17 speculation accounting fixed + resident meter (2027-01-01)

The "5 accepted/122 verify" backlog metric was an accounting
artifact (9f91072): spec_verify_steps incremented before the
n_draft==0 early-return, counting plain decode steps that never
drafted. Implemented R28's spec_drafted_tokens + a no-draft-step
counter; CLI + telemetry now print the honest accept rate.

Measured (Llama-3.2-1B Q8_0, resident, only drafter = n-gram suffix;
no MTP head, RAM-spine requires streaming):
- 1724-tok prompt: 72.8% accept, decode 31.7 tok/s vs 20.5 --no-spec
  (1.55x) - speculation is working as designed here
- short prompt "fox": 15.0% accept, 25.9 vs 25.6 (marginal; 76/195
  steps draft nothing - no n-gram match)
- "hello" (2-tok prompt): 46.2% accept, 27.9 vs 28.7 (small loss)

Root cause of the marginal cases: the acceptance meter only ran when
streaming. Extended it to resident models with the MEASURED
break-even: B=2 verify ~1.10x B=1 (weights hot in cache), so
breakeven accept-per-draft ~0.10 (26 in 8.8 fixed point) vs the
streaming 1.0 (256). Warmup probe + EWMA identical; on the long
prompt the meter never trips (72.8% >> 10%) and output is
hash-identical.

Remaining spec headroom (measured): the 76 no-draft steps on short
prompts are the n-gram drafter finding no match - a fallback drafter
(top-token copy) would draft into a ~0-5% accept wall and LOSE;
measured B=2 cost says do not add it. The lever on short prompts is
prompt context, not the drafter.

44/44 ctest, gateA, selfcheck ALL PASS.

### 14.18 component-perf harness + sampler top-k 23x (2027-01-01)

Per AGENTS.md ("every component is an absolute piece with a
harness/test measuring time, bytes, throughput"), added
tests/test_component_perf.cpp (ctest: test_component_perf) covering
loader / tokenizer / KV / sampler. First-run baseline numbers
(5600X, 12T build, synthetic 4L/256d dense GGUF, 1.92 MB):

- loader  : median moksha_open 1.24 ms | 1550 MB/s parse+map
- tokenizer: encode 52.7 MB/s (52442 ktok/s), detok 177.2 MB/s
- kv FP16 : store 197 ns/tok | attn 54 ns/attend | 9.5 GB/s
- kv ROTO4: store 1067 ns/tok (5.4x FP16 - FWHT encode) | attn 53 ns
- kv TURBO3: store 1023 ns/tok | attn 63 ns | foot 0.69 MB (3.1x less)
- sampler : full stack 13.6 us/sample @259 vocab

FINDING: sampler at Qwen-class vocab (151936, top_k=40) cost 4030
us/sample - the k<=128 partial_sort_desc path is an O(k*n) selection
sort, ~6M compare-branches, plus a 1.2 MB candidate fill, per
sampled token. Any temperature>0 request (OpenAI server, --temp)
paid 4 ms of CPU per token; greedy was unaffected (early-out).

FIX (8c22911): topk_heap_select - bounded min-heap, root = weakest
of current top-k, ~n scan compares instead of k*n; root-first
extraction leaves arr[0..k) val-desc/id-asc, byte-identical
ordering (cand_worse encodes the canonical lowest-id tie break).
Measured: 4030 -> 173 us/sample (23.3x); small-vocab 13.6 -> 3.1.

Evidence: --temp 0.8 --top-k 40 generation HASH-IDENTICAL vs frozen
binary; greedy HASH-IDENTICAL. Gate 0 sampler exactness, Gate B
determinism, 45/45 ctest, gateA, selfcheck ALL PASS.

KV note for next person: ROTO4/TURBO3 store is 5.4x slower than
FP16 store (1023-1067 ns/tok vs 197) - the FWHT encode dominates;
attn read side is parity (53-63 ns). If KV store ever shows up in
a prefill profile, the lever is vectorizing the FWHT encode, not
the store loop.

### 14.19 tiled SPIR-V: spirv-val failure root-caused and FIXED; A/B measured (2027-01-01)

Backlog item closed (spirv-val + A/B). The generator's clean-room
assembler had FIVE bugs that made the module invalid - none of them
visible without a validator, all caught by spirv-val one at a time:

1. Literal strings were pad-to-multiple without NUL termination.
   "GLSL.std.450" is exactly 12 B, so zero padding was appended and
   the import read as 'GLSL.std.4506'.
2. OpMemoryModel emitted as opcode 3 (OpSource) instead of 14.
3. PushConstant pointer storage class emitted as 8 (= Generic;
   requires GenericPointer capability) instead of 9.
4. GLSL.std.450 UMax/UMin emitted as 40/39 - off by one (set starts
   at 1 = Round). Verified correct numbers 41/38 by assembling a
   symbolic probe with spirv-as and reading the raw words back.
5. OpPhi back-edge block was L_body; the predecessor of L_head is
   L_cont. Plus OpExtInstImport must sit in the import section
   (before OpMemoryModel), not among types.

Result: 701-word module, spirv-val --target-env vulkan1.1 CLEAN.
Header regenerated; both Vulkan harnesses got an impl switch:
moksha-vk-gemm-check M N K iters mode tiled|baseline, and
moksha-shader-harness verify|bench case tiled|baseline.

A/B on RX 6700 XT (2048x512x4096, 20 iters, ReBAR, interleaved
runs, compute family 1):
- tiled   : 689 / 719 ms  (12.5 / 11.9 GFLOP/s) - verify rel 2.85e-06 PASS
- baseline: 624 / 694 ms  (13.8 / 12.4 GFLOP/s)
- verdict: tiled (1 inv = 4 W-rows x 1 token) is NOT faster - within
  noise, possibly slightly slower. The X-traffic/4 hypothesis does
  not pay on this shape because the shader is scalar-load bound, not
  bandwidth bound (consistent with audit 14.4: 40 CUs idle,
  latency-bound). Candidate NOT adopted; header kept for the record.
  The next candidate, if ever wanted, needs vectorized loads
  (float4) + an LDS-shared X tile - that is a rewrite, not a tweak.

Note: moksha-vk-gemm-check exits 1 on the speedup<1 path - cosmetic
(exit code conflates "verify failed" with "GPU slower than CPU");
left as-is, the PASS/FAIL line is authoritative.

ADDENDUM (same day): the S7 harness verify-all caught a REAL edge bug
the divisible-by-4 A/B shapes masked: the shader used mb = M/4 (floor),
so odd_263x17x4099 FAILed with rel 6.66e-01 - rows 260..262 never
written. Fixed to mb = ceil(M/4) = (M+3)/4 (host dispatch math in both
harnesses already used ceil). Re-validated spirv-val clean (706 words)
and verify-all PASS (odd case rel 1.81e-06). The A/B verdict (not
faster, not adopted) stands - this fix only makes the record correct
for whoever picks the candidate up.

### 14.20 R3 prefill upload integrated + Qwen3.5 correctness fixes (2027-01-01)

Merged the R3 `C:\Users\rr\Desktop\prefillfix` upload into the tree: new
`src/kv/prefill_rows4.h` (rows4 + packed4 dot), bounded key-tiled
`grouped` path, `test_prefill_tile`, `test_pf_math`, `pf_fixture`,
`pf_compare`, `pf_matrix`, `Check-Prefill.ps1`, `Check-Models.ps1`,
`scripts/replay_prefill.sh`, `CROSS_MODEL.md`, `RESULTS.md`, `PREFILL.md`,
and the gemv_vnni Q4_K / IQ3_S x4 / PTQ1_0+Q4_0+Q4_0-wide+F16/BF16 kernel
changes, engine GDN/shared/routed batching and phase-timer isolation.

Integration found and fixed FIVE real bugs (all pre-existing at the previous
commit except the R3 context):

1. `src/vm/bytecode.cpp` `split_rows()` cleared `hadamard_fwd` on row-range
   views. qwen35 files with a Hadamard-folded fused `attn_qkv.weight` then
   fed an UNROTATED input to rotated weights (Gate E test 1 failed). Now
   inherits the parent metadata.
2. `src/vm/bytecode.cpp` fused `attn_qkv.weight` on a GDN layer sliced
   `ssm_in` to only `nq` rows (Q) instead of `base = q+k+v`. The GDN forward
   reads q at 0, k at g_qdim, v at g_qdim+g_kdim from `ssm_in`, so K/V were
   stale scratch. Measured: `ssm_in N=2048` -> `N=6144`; ternary Qwen3.5
   models generated garbage text before, coherent text after.
3. `src/vm/engine.cpp` batched prefill de-interleaved Qwen3.5's
   [`q`|gate] Q projection into the single shared `q_buf_` while
   `attention_decode_batch` reads `pf_q_`; also wrote at raw stride
   `2*n_heads*kd` instead of compact `n_heads*kd`. Every full-attention
   layer of every model with `wq_has_interleaved_gate` attended with raw
   interleaved rows, no q-norm, no RoPE. Fixed in place (compacted into
   `pf_q_ + b*q_dim`, ascending head/token order). Gate E test 2 caught it.
4. `src/gguf/arch_registry.cpp`: `zero_centered_rmsnorm` defaulted TRUE for
   `qwen35`/`qwen35moe`. llama.cpp's Qwen3Next/Qwen3.5 converter already
   adds +1 to every norm weight at conversion time
   (`conversion/qwen.py: Qwen3NextModel.modify_tensors`, "data_torch =
   data_torch + 1"), so GGUF files store ordinary RMSNorm weights (measured:
   Qwen3.5-9B attn_norm mean 1.033, output_norm 2.14;
   Ternary-Bonsai-2-2B mean 1.094, 3.55; Ternary-Bonsai-27B 0.97, 1.94).
   Applying (1+w) again double-shifted the gain. Default now OFF; the
   per-file override `moksa.zero_centered_rmsnorm=1` remains.
   Gate AL3 and Gate AM7 updated to pin the measured default.
5. `src/gguf/arch_registry.cpp`: NextN `n_main_layers` was derived by
   subtracting `nextn_predict_layers` from `block_count` BEFORE probing
   `blk.<n_layers>.nextn.eh_proj.weight`. For files that declare
   `nextn_predict_layers` and store the head one block past block_count,
   NextN silently disabled itself (`nextn.enabled=0`, Gate E NextN passed
   only via n-gram drafts). Now probes the tensor first.

Verification (Windows, 5600X, 12T, all switches ON by default):

- `ctest`: 46/46 passed (incl. new `test_prefill_tile`).
- `moksha-kernel-harness --selfcheck`: ALL PASS; `test_gateA_kernels`: ALL
  PASS; `test_iq_kernels`: ALL PASS.
- `test_pf_math`: "FP64 exact: 6 formats x 7 widths, padded stride and mixed
  zero panels".
- `pf_compare verify fixture 4 1724`: "IQ3_S FP64 exact verification passed";
  "All final logits identical to untiled prefill, rows=1724 vocab=320".
- `test_prefill_tile 12` with rows4 / packed4 / grouped / off: all
  "PASS bitwise batch vs single row".
- `pf_matrix` 11 synthetic configs (dense, llama, iq3, ptq, q40, f16, moe,
  gdn, split, gdnptq, gdnmoe) with all switches on vs off: ALL BIT-IDENTICAL.
- Real-model SHA-256 generation identity (default ON vs all switches off vs
  frozen pre-change binary) on s1-mini IQ3_M, Ternary-Bonsai-2-2B PTQ1_0,
  Llama-3.2-1B Q8_0, MiniCPM5-2B Q4_K_M, Tiny-Moe Q4_K_M: HASH-IDENTICAL
  for every model.

Measured switch effects (paired, same prompt/seed, hash identical):

- Attention rows4 (1724-token prompt, s1-mini): attn_batch 9984 -> 6056 ms,
  prefill 16285 -> 11326 ms (105.9 -> 152.2 tok/s; single runs, noisy host).
- packed4 dot4: +6.7% paired median prefill reduction (5 pairs, s1-mini;
  attn_batch 6421 -> 5721 ms).
- IQ3_S x4: +6.5% paired median prefill reduction (8 pairs, s1-mini).
- WIDE (PTQ1_0): +33.2% paired median prefill reduction (3 pairs,
  Ternary-Bonsai-2-2B: 57548 -> 39134 ms).
- GDN batching: +24.5% paired median prefill reduction (3 pairs, Qwen3.5-9B:
  6402 -> 4803 ms).
- SHARED+ROUTED batching: +14.6% paired median prefill reduction (3 pairs,
  Tiny-Moe).
- Combined default-on vs rows4-only: +11.3% paired median prefill reduction
  (5 pairs, s1-mini: 11744 -> 10443 ms, attn_batch 6283 -> 5636 ms).

Qwen3.5 correctness: before these fixes Qwen3.5-9B and Ternary-Bonsai-2-2B
emitted garbage text; after, Qwen3.5-9B greedy output is exactly llama.cpp's
("The capital of France is Paris. The capital of Germany is Berlin. The
capital of Italy is Rome. The capital of Spain is Madrid. The capital of
Portugal is Lisbon. The capital of Greece is Athens. The capital of Turkey
is Ankara.") and Ternary-Bonsai-2-27B says "The capital of France is Paris."
Ternary-Bonsai-2-2B residual divergence was later root-caused and fixed
in 14.21 (GDN beta used the rotated input basis).

### 14.21 Ternary-Bonsai vs llama.cpp root-caused + fixed: GDN beta input basis (2027-01-01)

Follow-up to 14.20. Ternary-Bonsai-2-2B still diverged from
llama.cpp logits after the R3 merge (row-0 top1 differed, top-100
residual median ~0.9 logits vs ~0.1 for Qwen3.5-9B).

Isolation method: synthetic qwen35 models from the Gate E writer,
patched so llama.cpp could load them (rope.dimension_sections, merges,
token_type, 2-D ssm_conv1d) and compared one tensor class at a time
with llama.cpp's C API (`llama_dump` linked against llama.dll).
Results (cos vs llama.cpp logits):
- plain F32 / PTQ1_0 (no Hadamard): 0.99997 / 0.99988  (engine OK)
- Hadamard folded on FFN or ssm_out or attn_output or whole layer 1:
  0.99997 (OK)
- Hadamard folded on GDN attn_qkv or attn_gate: cos 0.07 / -0.17
  (BROKEN)
- Hadamard folded on both attn_qkv + attn_gate: cos 0.71 (BROKEN)

Per-tensor trace (MOKSHA_TRACE_LAYER vs llama.cpp cb_eval) on the
both-folded model showed:
- attn_norm_out, conv_output (q/k/v after conv+SiLU), z-gate and
  alpha (= exp(gate)) all matched llama.cpp BIT-EXACTLY.
- gdn_core_out (after gdn_step_and_query) diverged.

Root cause in src/vm/engine.cpp GDN branch: beta's input pointer was
    const float* x_bt = (ssm_beta.hadamard_fwd == (ssm_alpha.ptr ?
                             ssm_alpha.hadamard_fwd : any_had))
        ? (ssm_alpha.ptr && ssm_alpha.hadamard_fwd != any_had ? had_buf_ : x_gdn)
        : prepare_act_for_weights(...);
When alpha and beta are both unfolded (Ternary-Bonsai: weight_names has
attn_qkv/attn_gate/ssm_out/ffn_*/attn_qkv_gate/attn_q/k/v/output, NOT
ssm_alpha/ssm_beta) while ssm_in is folded (any_had=true), the condition
chose `had_buf_`, which at that moment contains x_gdn (the Hadamard-
rotated input), not alpha's unrotated h_norm_. So beta was computed
from the rotated input with unrotated ssm_beta weights -> wrong beta ->
wrong GDN state.
Also the attn_gate GEMV always reused x_gdn without checking
attn_gate.hadamard_fwd (only mattered for mixed folds).

Fix:
- beta now reuses `x_al` (the pointer actually used for alpha) when
  alpha exists and the two fold flags agree; otherwise it re-prepares
  h_norm_ with its own flag.
- a local `input_for(tb)` lambda reuses x_gdn when tb.hadamard_fwd ==
  any_had, else prepares h_norm_ with that tensor's flag; used for
  attn_gate and for q/k/v in the split-GDN branch.
- full-attention path: q/k/v share x_qkv when all three fold flags
  agree; with mixed flags each band is prepared with its own flag
  (converters normally fold together, this is a robustness fix).
  The batched prefill path falls back to the per-token path when the
  flags differ.
- Added trace hooks gdn_q/gdn_k/gdn_v/gdn_z/gdn_core_out/gdn_alpha
  (no-op unless MOKSHA_TRACE_LAYER is set).

Verified on Windows:
- Synthetic had_f32 cos 0.7114 -> 0.99996810; had_ptq 0.7445 ->
  0.99984601 (top1 match), equal to the non-Hadamard pairs. Per-tensor
  folds (attn_qkv only, attn_gate only, ssm_out, ffn, attn_q/k/v/output,
  whole layer 1) all match llama.cpp at cos 0.99997 after the fix.
- Ternary-Bonsai-2-2B 512-token window vs llama.cpp: top1 match
  127/255 -> 226/255 (Qwen3.5-9B: 236/255), top1-in-top5 190/255 ->
  255/255, top-100 residual median 4.18 -> 0.56 (9B: 0.45).
- Ternary-Bonsai-2-2B greedy 24 tokens now identical to llama.cpp:
  "The capital of France is Paris. The capital of Germany is Berlin.
  The capital of Italy is Rome. The capital of Spain is Madrid. The
  capital of Belgium is Brussels. The capital of Luxembourg is
  Luxembourg City. The capital of Austria is Vienna."
- Qwen3.5-9B greedy still identical to llama.cpp.
- ctest 46/46, gateA PASS, selfcheck ALL PASS, test_iq PASS,
  test_pf_math PASS, test_prefill_tile PASS bitwise.

### 14.22 BitNet b1.58 architecture support (2027-01-01)

`E:\bitnet-b1.58-2B-4T-TQ2_0.gguf` used to be refused with
"architecture 'bitnet' is not implemented by this engine". Added support:

- `src/gguf/arch_registry.h/.cpp`: `ArchFamily::BITNET = 21`;
  `str_eq(arch, "bitnet")` -> family BITNET, `rope_neox = true` (llama.cpp's
  `llama_model_rope_type` lists `LLM_ARCH_BITNET` in the NEOX group). Parse
  <arch>.hidden_activation string: "relu2" -> ActKind::RELU2_GATED (a model
  with an ffn_gate; else up-only RELU2), "silu" -> SWIGLU, "gelu" -> GELU.
- `src/gguf/arch_registry.h`: new `ActKind::RELU2_GATED = 4`, implemented in
  the scalar and AVX2 `act_fused` kernels: relu(gate)^2 * up. This is the
  BitNet b1.58 FFN: the official config.json says "hidden_act": "relu2"
  (microsoft/BitNet-b1.58-2B-4T). Note llama.cpp's bitnet.cpp hardcodes
  LLM_FFN_SILU (known upstream issue "runs FFN with SiLU instead of relu2 -
  wrong logits on every backend"), so Moksha honours the GGUF metadata and
  does NOT match llama.cpp's bitnet logits; with a forced-SwiGLU probe it
  matched llama.cpp at cos 0.99996 after the RoPE fix, which confirms every
  other part of the stack.
- `src/vm/bytecode.h/.cpp`, `src/vm/binding_spec.h/.cpp`: new LayerBindings
  pointers `attn_sub_norm_f32` (width n_heads*eff_v_head_dim) and
  `ffn_sub_norm_f32` (width n_ff); tensors `blk.N.attn_sub_norm.weight`,
  `blk.N.ffn_sub_norm.weight`; TensorRole::ATTN_SUB_NORM / FFN_SUB_NORM;
  declared REQUIRED for BITNET and OPTIONAL elsewhere.
- `src/vm/engine.cpp`: apply attn_sub_norm to attn_out_ before wo in the
  single-token path and in the batched prefill path; apply ffn_sub_norm to the
  FFN activation before w_down in execute_dense_ffn, run_prefill_chunk_batched,
  forward_verify_batch_internal and batch_decode_step.
- `tools/moksha_describe.cpp`: family_name BITNET.

Verification on Windows (5600X, 12T):
- moksha_open on bitnet: 30 layers, 2560 d_model, 20 heads / 5 kv, head_dim
  128, 128256 vocab, 94.36 MiB KV @ 4096 ctx.
- Output: "The capital of France is Paris. Paris is a city that is known for
  its rich history, culture, and architecture..." (greedy, seed 42).
- Batched prefill vs single-token prefill parity on the real model: 6 tokens
  cos=1.0000000 max_err=0.000e+00; 79 tokens cos=1.0000000 max_err=0; 114
  tokens (multi-chunk, exercises the packed4 attention tile at base_pos>=64)
  cos=1.0000000 max_err=0.000e+00.
- Layer-0 trace vs llama.cpp (token 760): attn_norm l2 0.88002916 both;
  attn_out (after attn_sub_norm + wo) l2 22.88961287 vs 22.88961301;
  ffn_norm l2 64.78083826 vs 64.78084366.
- New test `tests/test_gate_bitnet.cpp` (Gate BN, 29 checks): RELU2_GATED exact
  formula + backend agreement + distinct from RELU2/SWIGLU; hparams family/rope/
  activation; tensor contract requires sub-norms for bitnet and refuses a file
  without them; batched vs single-token prefill bit-identical (40-token prompt);
  sub-norm gains change logits (not ignored).
- Full suite: ctest 47/47 passed, gateA PASS, selfcheck ALL PASS, test_iq PASS;
  s1-mini hash unchanged (D0DC4721...).

### 14.23 llama.cpp CPU reference (512/1724) + TQ2_0/TQ1_0 batch GEMM (2027-01-01)

llama.cpp CPU-only reference on s1-mini-IQ3_M (llama-bench build 06a0bf671,
-ngl 0, 12 threads, r=5):
- pp512  = 684.51 +/- 20.39 tok/s
- pp1724 = 493.46 +/- 20.56 tok/s

Moksha default (all R3 switches on) on the SAME prefix lengths (512 and 1724
tokens via mk_prefix, 5 reps, --threads 12 --no-spec, single runs):
- 512  tok: median 1895 ms = 270.2 tok/s (all: 247.7, 260.3, 270.2, 270.3,
  271.0)
- 1724 tok: median 10160.4 ms = 169.7 tok/s (all: 168.0, 169.4, 169.7,
  170.7, 171.1)

So Moksha is 0.39x llama.cpp at 512 and 0.34x at 1724 on s1-mini; the gap
is still the batched GEMM architecture (llama.cpp ubatch 512 vs Moksha
kPrefillChunk 32).

TQ2_0 batch GEMM branch in avx2_gemm_batch_rows (src/kernels/x86_avx2_vnni/
gemv_vnni.cpp): was a per-token fallthrough to the LUT GEMV. Decode-once:
per (row, superblock) extract the 8 two-bit planes once, then per token
maddubs/madd across all planes into ONE vector and a single horizontal sum
(exact integer sum => bit-identical to the GEMV), then subtract the bsum
pairs. A/B gate MOKSHA_NO_TQ2K_BATCH=1 disables.
- Kernel probe (rows=256 k=4096): B=1 53.6 GF, B=8 108.3 GF, B=16 107.3 GF,
  B=32 107.4 GF; B=8 batch-vs-gemv [OK] bit-identical.
- BitNet-b1.58-2B-4T (1725-tok prefill): ffn_gemm 24835 -> 12700 ms,
  qkv_gemm 4674 -> 2466 ms, prefill 40.3 -> 64.1 tok/s. Paired 3 reps:
  median prefill ms 42773.7 -> 27742.5, paired reduction 35.4%
  (37.1, 34.5, 35.4), generation hash IDENTICAL
  (ED387409...396A9).

TQ1_0 batch GEMM branch in the same function: decode the 256 base-3 trits
once per (row, superblock) with the GEMV's exact unpack; per token one
hsum and sum(x) from bsums. MOKSHA_NO_TQ1K_BATCH=1 disables.
- Kernel probe: B=1 16.4 GF, B=8 73.8 GF, B=16 88.1 GF, B=32 96.3 GF; B=8
  batch-vs-gemv [OK] bit-identical.

Kernel harness batch-parity probe extended to TQ2_0, TQ1_0, PTQ1_0, Q4_0,
F16, BF16. Pre-existing WARNs (not from these changes, recorded for the next
pass): Q8_0 batch vs gemv max diff 3.05e-05, BF16 wide max diff 9.16e-05
(FP rounding order differences; all other types are bit-identical).

Verification: ctest 47/47, gateA PASS, selfcheck ALL PASS, test_iq PASS,
Gate BN 29/29.

### 14.24 Remaining IQ batch GEMM branches (IQ3_XXS/IQ2_XXS/IQ2_XS/IQ2_S/IQ1_S/IQ1_M) (2027-01-01)

All six remaining IQ formats that had AVX2 GEMV kernels but no batch branch
(per-token fallthrough) got decode-once batch branches in
`avx2_gemm_batch_rows` (src/kernels/x86_avx2_vnni/gemv_vnni.cpp), each
mirroring its GEMV kernel's exact integer reductions, scale order and
double accumulation:
- IQ3_XXS (MOKSHA_NO_IQ3XXS_BATCH=1 disables)
- IQ2_XXS (MOKSHA_NO_IQ2XXS_BATCH=1)
- IQ2_XS  (MOKSHA_NO_IQ2XS_BATCH=1)
- IQ2_S   (MOKSHA_NO_IQ2S_BATCH=1)
- IQ1_S   (MOKSHA_NO_IQ1S_BATCH=1)
- IQ1_M   (MOKSHA_NO_IQ1M_BATCH=1)

Kernel harness (rows=256 k=4096, B=1 -> B=32 GFLOP/s, all B=8 batch-vs-gemv
bit-identical [OK]):
- IQ2_XXS 30.4 -> 73.5
- IQ2_XS  27.8 -> 85.9
- IQ2_S   32.5 -> 72.5
- IQ3_XXS 25.3 -> 70.8
- IQ1_S   22.8 -> 67.3
- IQ1_M   18.7 -> 43.8

Real models (1724/1725-token prompt, single-run prefill tok/s before -> after,
and 3-pair paired median with hash check):
- s1-mini-IQ3_XS (IQ3_XXS+IQ3_S): 116.1 -> 170.8 tok/s; paired median -26.0%
  (25.8, 26.0, 27.4), HASH-IDENTICAL (3B591F9C...)
- s1-mini-IQ3_XXS (IQ2_S+IQ3_XXS+IQ3_S): 98.6 -> 167.4 tok/s; paired median
  -35.9% (35.8, 36.9, 35.9), HASH-IDENTICAL (0B1E6847...)
- Qwen2-1.5B-Instruct IQ1_M (IQ1_M+IQ2_XXS+Q4_K+Q2_K): 34.6 -> 77.7 tok/s;
  paired median -50.7% (50.7, 50.9, 50.7), HASH-IDENTICAL (84EDC109...)

Correctness: s1-mini-IQ3_XXS greedy text matches llama.cpp exactly; Qwen2-1.5B
IQ1_M top-1 token matches llama.cpp (cos 0.9987, low-bit rounding differences).

Verification: ctest 47/47, gateA PASS, selfcheck ALL PASS, test_iq PASS,
Gate BN 29/29, s1-mini hash unchanged (D0DC4721...).

### 14.25 Batch-vs-GEMV parity closed for Q8_0 and BF16 (2027-01-01)

Extending the harness batch-parity probe to 20 quant types surfaced two
pre-existing non-bit-identical batch kernels:
- Q8_0 batch (4x4 microkernel): used mul-then-add per block
  `y0 = (dw*dx)*dot; y += y0` while the 4-row GEMV accumulates with a fused
  multiply-add `tot4 = fmadd(dw4*dx, dot4, tot4)`. Difference: 3.05e-05.
  Fix: convert the 4x4 dot matrix, transpose to token-major, and accumulate
  with `_mm_fmadd_ps(scale, dot, y)` in ascending block order (same fused
  operation as the GEMV). Tail token rows now also use the same fused path.
- BF16 batch wide path: used one 8-wide accumulator over 16-float steps while
  the BF16 GEMV uses TWO accumulators (acc0/acc1 over 16-float steps, added
  before the horizontal sum). Difference: 9.16e-05. Fix: mirror the two-
  accumulator order in the batch wide path for BF16.

Results:
- moksha-kernel-harness: 20/20 types now report
  "[OK] B=8 batch rows bit-identical to per-token gemv" (0 WARNs; previously
  Q8_0 and BF16 warned).
- Engine-level batched-vs-single prefill parity:
  Llama-3.2-1B Q8_0 27 tokens cos=1.0000000 max_err=0;
  BitNet-2B TQ2_0 114 tokens cos=1.0000000 max_err=0.
- Llama-3.2-1B Q8_0 greedy 24 tokens matches llama.cpp exactly ("The capital of
  France is Paris. The Eiffel Tower is located in Paris. ...").
- ctest 47/47, gateA PASS, selfcheck ALL PASS, test_iq PASS.

### 14.26 Component-perf harness extended: MoE + server (2027-01-01)

tests/test_component_perf.cpp now also measures the two remaining AGENTS.md
components:
- MoE exec: synthetic 2-layer qwen3moe 8-expert/top-2 synthetic model:
  prefill 32 tok in ~1.2-1.5 ms (~21-27k tok/s), decode 16 tok in ~1.2-1.4 ms
  (~11-13k tok/s), physical slot hits 92 / misses 0.
- Server: in-process OpenAI server on Windows (OpenAIServer + http_win32.cpp):
  GET /health 200 req in 47-62 ms (~3.2-4.2k req/s, ~240-310 us/req);
  POST /v1/completions (max_tokens=1) median ~0.77-0.79 ms (~1.3k req/s).
Also verified moksha-serve.exe on Windows answers /health 200 and
/v1/completions 200 with Tiny-Moe.Q4_K_M.
ctest 47/47 passed.

### 14.27 Remaining batch GEMM branches (IQ4_NL/IQ4_XS/Q4_1/Q5_0/Q5_1/Q1_0/PQ1_0/Q2_0/PQ2_0) (2027-01-01)

Added decode-once batch branches in `avx2_gemm_batch_rows` for every remaining
type that had a GEMV kernel but fell through to per-token GEMV:
- IQ4_NL, IQ4_XS (MOKSHA_NO_IQ4NL_BATCH / MOKSHA_NO_IQ4XS_BATCH)
- Q4_1 (MOKSHA_NO_Q41_BATCH)
- Q5_0/Q5_1 (MOKSHA_NO_Q5XBATCH)
- Q1_0/PQ1_0 (MOKSHA_NO_Q1XBATCH)
- Q2_0/PQ2_0 (MOKSHA_NO_Q2X0BATCH)

Each mirrors its LUT GEMV exactly (same block order, fp32 scale product order,
integer reductions, float accumulation); Q5_0/Q5_1 use an explicit `_mm_add_ss`
so the final add is not FMA-contracted differently from the GEMV's `_mm_add_ps`.
Activation-side sums (sum(x) and q8_0 scale) are hoisted out of the row loop as
the GEMV does. Kernel harness parity list now covers 29 types; ALL 29 report
"[OK] B=8 batch rows bit-identical to per-token gemv" (0 WARN).

Kernel probe (rows=256 k=4096, 12T, B=32 GFLOP/s):
- IQ4_NL  29.9 (B=1 19.7)
- IQ4_XS  50.2 (B=1 34.0)
- Q4_1    32.1 (B=1 22.3)
- Q5_0    26.5 (B=1 20.2)
- Q5_1    28.7 (B=1 16.2)
- Q1_0    34.6 (B=1 33.3)
- PQ1_0   34.9 (B=1 31.8)
- Q2_0    38.2 (B=1 17.5)
- PQ2_0   37.7 (B=1 17.8)

Real-model check: E:\tinyllama-15M-stories-Q3_K_M.gguf (IQ4_NL 24, Q5_0 10,
Q5_1 2, Q4_K 6) greedy 24 tokens matches llama.cpp exactly ("Once upon a time,
there was a little girl named Lily. She loved to play outside in the sunshine.
One day,").

### 14.28 Prefill chunk 32 -> 64 (kPrefillChunk) (2027-01-01)

`src/vm/engine.h`: kPrefillChunk 32 -> 64, kPrefillScratchRows 32 -> 64.
`src/kv/kv_cache.h`: kExactLocalRing 64 -> 128 (>= 16 window + 64 in-flight
chunk + 8 spec snapshots); `src/kv/kv_cache.cpp`: attention tile fast path
accepts B <= 64. `src/vm/engine.cpp` stacks/arena already scale with
kPrefillChunk. `tests/test_prefill_tile.cpp` now also runs batch=64.

Interleaved A/B (chunk32 binary vs chunk64 binary, s1-mini IQ3_M, 8 pairs,
12T, seed 42, --no-spec):
- 512-token prompt: paired median prefill reduction 6.85% (per-pair 6.1, 4.3,
  6.0, 6.8, 6.9, 7.8, 2.5, 7.0), hash IDENTICAL (8462A0F3...)
- 1724-token prompt: paired median prefill reduction 6.24% (per-pair 12.4, 8.2,
  6.2, 4.4, 1.1, 5.2, 10.8, 1.9), hash IDENTICAL (EEF6950D...)
- 5-rep absolute numbers with chunk=64 on s1-mini: 512 tok median 1720.72 ms =
  297.5 tok/s; 1724 tok median 9280.94 ms = 185.8 tok/s (was 270.2 / 169.7).
- chunk=128 was tried and was SLOWER (512 tok median 1965.9 ms = 260.4 tok/s),
  so 64 is kept.
- KV footprint s1-mini 4096 ctx: 140.69 -> 147.69 MiB (exact ring 64 -> 128).
- bitnet/ternary prefill roughly neutral (bitnet paired 0.22% median, hash
  identical).
- F16C + abs() hoist in prefill_rows4.h was tried and measured NOISE-level
  (old/new alternating 6 pairs: 96.4-97.6 ms both); reverted to keep the diff
  minimal.

Verification: ctest 47/47, gateA PASS, selfcheck ALL PASS, test_iq PASS,
Gate BN 29/29, test_prefill_tile PASS (batch 32 and 64), pf_compare verify
PASS, s1-mini 24-tok hash unchanged (D0DC4721...).

### 14.29 packed4 attention: softmax/fast-exp is 65% - fast bit-exact expf (2027-01-01)

Ablation: packed4 attention was 105 ms on test_prefill_tile (mode=1 d=128 12T). Replacing the per-row `Row::update` with a constant p (no exp/rescale) dropped it to 37.0 ms (65%), skipping madd gave 85.5 ms (19%), skipping dot gave 89.2 ms (15%). `Row::update` was calling `std::exp(float)`, which on this MinGW/UCRT toolchain resolves to MinGW's `expf` wrapper around the x87 `__expl_internal` double exp: measured 41-44 ns/call vs ~3.5 ns for a fast AVX2 polynomial. At 1724 tokens a decode step makes 1724*16*28 = 772k exp calls -> ~32 ms/token.

Fix: new `src/core/fast_exp.h`:
- `fast_expf(float)`: Cody-Waite range reduction, degree-11 Taylor polynomial in double on [-ln2/2,ln2/2], 2^n exponent scaling; falls back to `std::exp(x)` when |x| > 80 or when the double result is within 1024 double ulps of a float rounding midpoint. Bit-identical to `std::exp(float)` by construction.
- `fast_expf4(const float*, float*)`: AVX2 4-lane version (double math), same fallback per lane.
- Integrated into `prefill_rows4.h` (`Row::update` and a new `update4` used by the packed4 loop), all `std::exp` sites in `kv_cache.cpp` (attention_decode, attention_decode_batch generic + grouped, GDN conv/step), `engine.cpp` (z-gate, GDN alpha/beta, router gate, sampler), `sampler.cpp`, `ref_scalar.cpp`, `ard_directory.cpp`, `logical_cache.cpp`.

Verification:
- `tools/verify_fast_exp.cpp` (exhaustive over all 2^32 float bit patterns, 12 threads, 25.5 s): "checked 4294967296 float bit patterns on 12 threads: scalar mismatches=0 vec4 mismatches=0".
- `tests/test_fast_exp.cpp` (Gate BF, ctest, 4 checks, 8 exponents x all 2^23 mantissas +/- plus 1M random) passes.
- `test_prefill_tile` mode=1 d=128: 94-96 ms -> 35.4 ms (2.7x), "PASS bitwise batch vs single row".
- s1-mini (5 reps, 12T, seed 42): 512-token prefill 1579.9 ms = 324.1 tok/s (was 297.5); 1724-token prefill 6774.4 ms = 254.5 tok/s (was 185.8). Decode 512-prompt 32 tokens: 46.3 tok/s (was ~30).
- Interleaved A/B vs the pre-fast-exp binary (moksha_chunk32.exe, which is commit 5ee312e with chunk 32):
  - 512-token prompt: prefill paired median reduction 19.36%, decode reduction 5.27%
  - 1724-token prompt: prefill paired median reduction 35.25%, decode reduction 15.16%
  - both HASH-IDENTICAL (generation hashes, e.g. 98908C6E... at 1724 context)
- All real models checked byte-identical vs the pre-fast-exp binary on a fixed prompt:
  Llama-3.2-1B Q8_0, MiniCPM5-2B Q4_K_M, Tiny-Moe Q4_K_M, Ternary-Bonsai-2-2B PTQ1_0, BitNet-2B TQ2_0.
- s1-mini 24-tok prompt512 hash unchanged: D0DC47211546ED842E464C137C004E2E0DCA25749BEA52071717C34CED5DDC26
- ctest 48/48, gateA PASS, selfcheck ALL PASS, test_iq PASS, Gate BN 29/29, Gate BF 4/4.

llama.cpp CPU reference remaining (measured in 14.23): pp512 684.51 tok/s, pp1724 493.46 tok/s. Moksha is now 324.1 / 254.5 tok/s = 0.47x / 0.52x (was 0.43x / 0.38x at the start of this turn).

### 14.30 Estrin exp polynomial + wave-balanced GEMM/GEMV tiles (2027-01-01)

1. Estrin polynomial in src/core/fast_exp.h (both scalar fast_exp_poly and AVX2
   fast_expf4): same degree-11 Taylor polynomial, evaluated with Estrin's
   scheme instead of Horner to shorten the dependency chain. update4
   microbenchmark: 23.0 -> 18.2 ns per call. Re-verified exhaustively over all
   2^32 float bit patterns: "scalar mismatches=0 vec4 mismatches=0".

2. Wave-balanced tile selection (pick_gemm_tile in src/vm/engine.cpp): the
   fixed rule `(rows >= 256) ? 64 : 16` left a 1024-row projection at 16 tiles
   on a 12-thread pool = 2 waves with 8/12 threads idle in wave 2, and a
   3072-row projection at 48 tiles = 4 waves. pick_gemm_tile evaluates tile
   sizes {64, 32, 16} and picks the one minimising waves*tile across the
   matrices dispatched together. Used by parallel_gemm, parallel_gemm_qkv,
   parallel_gemm_gate_up, parallel_gemv, parallel_gemv_qkv and
   parallel_fused_gate_up. s1-mini on 12 threads now picks 32 for wo/down/QKV
   (32 tiles, 3 waves, 96 row-equivalents vs 128 before) and 64 for gate_up
   (48 tiles = 4 full waves).

3. Kernel harness: PREFILL GEMM probe now also runs B=64 (the engine's
   kPrefillChunk) and checks batch-vs-gemv parity at B=64 as well as B=8.
   All 29 quant types report "[OK] B=8" and "[OK] B=64" (58/58, 0 WARN).
   B=64 GFLOP/s at rows=2048 k=2048 12T: Q4_K 511.8, IQ3_S 506.6,
   Q5_K 463.3, Q8_0 365.5, Q6_K 290.9, F32 233.3.

Negative / neutral experiments (reverted, recorded so nobody repeats them):
- Tiled V-accumulation with register-resident row accumulators
  (madd4_tile_roto): standalone madd microbench 33.9 -> 31.2 ns/key, but in
  the inlined tile4 loop test_prefill_tile mode=1 d=128 went 36.6 -> 40.5 ms
  median (regression from register pressure/spills). Reverted.
- Scalar 4x fast_expf in update4 vs fast_expf4: standalone 14.8 vs 22.9 ns,
  but in context 43.2 vs 36.6 ms median. Kept fast_expf4.
- kPrefillChunk = 128 (ring 256): 5-pair interleaved A/B vs chunk=64 gave
  -2.76% at 512 tokens and +0.75% at 1724 tokens (inconsistent, not a win).
  Kept chunk=64.

Measured with the current tree (s1-mini IQ3_M, 12 threads, seed 42):
- test_prefill_tile mode=1 d=128: ~35.4 ms (was 36.6 before Estrin; 94-96 ms
  before fast exp; 150-162 ms before packed4).
- 5-rep medians: 512-token prefill 349.4 tok/s (1465.45 ms), 1724-token
  prefill 258.3 tok/s (6674.89 ms).
- Interleaved A/B vs the pre-tile-selection build (moksha_chunk64_estrin.exe):
  512 tok prefill paired median -10.77% (11.7, 8.4, 10.2, 11.3, 10.8);
  1724 tok prefill paired median -7.35% (6.5, 12.1, 4.2, 10.0, 7.4); hashes
  IDENTICAL. Decode (32 tokens after 512 prefill): 603.67 -> 539.36 ms,
  paired median -3.39% (noisy: -2.0, 1.4, 16.8, 4.8, 3.4).
- s1-mini hash unchanged: D0DC47211546ED842E464C137C004E2E0DCA25749BEA52071717C34CED5DDC26
  BitNet-2B, Ternary-Bonsai-2-2B, Llama-3.2-1B Q8_0 outputs unchanged.
- ctest 48/48, gateA PASS, selfcheck ALL PASS, test_iq PASS, Gate BN 29/29,
  Gate BF 4/4, test_pf_math PASS, pf_compare verify PASS.

### 14.31 Vectorized Lloyd-4 quantization in KV encode (ROTO4/SEAL4/TURBO4) (2027-01-01)

Microbenchmark of store_kv components (1 layer, 8 kv heads, d=128):
- turbo_rotate: 68 ns/call
- encode ROTO4: 369 ns/call  <- bottleneck
- encode FP16: 8.7 ns/call
- store_kv total: 7797 ns/token-layer

`encode_rotated_kv` quantized each 32-value block with 16 iterations of
scalar `quant_lloyd4` (4 dependent comparisons + indexed threshold loads),
32 times per block. Added `quant_lloyd4_block32_avx2` in
src/kv/turbo_roto_kv.cpp:
- Compute the index as the count of thresholds <= z (the same value the
  scalar binary search finds) for 4 x 8 floats in parallel with AVX2 compares.
- Pack the 32 indices into 16 nibble bytes with
  `_mm_packus_epi32` + `_mm_packus_epi16` + `_mm_slli_epi16(hi,4)` + `_mm_or_si128`.
- Used in the ROTO4/SEAL4 and TURBO4 encode paths when the CPU has AVX2.
  The scalar loop remains as the fallback and for other modes.

Measured:
- encode ROTO4: 369 -> 181 ns/call (2.0x); store_kv: 7797 -> 5122 ns/token-
  layer (-34%); engine kv_store phase at 1724 tokens: 429.8 -> 274.5 ms (-36%).
- New test tests/test_kv_encode_parity.cpp (ctest): AVX2 encode_rotated_kv vs
  scalar reference over 4000 random vectors + all 15 threshold values at every
  7th position (both signs) + zeros/-0.0/denormals/huge/alternating: 0
  mismatches for ROTO4 and TURBO4; ROTO4 decode cosine 0.9963.
- s1-mini 24-tok prompt512 hash unchanged (D0DC4721...); Ternary-Bonsai-2B,
  BitNet-2B and Llama-3.2-1B Q8_0 outputs unchanged.
- s1-mini 5-rep medians: 512 tok 1462.57 ms = 350.1 tok/s; 1724 tok
  6144.56 ms = 280.6 tok/s.
- ctest 49/49, gateA PASS, selfcheck ALL PASS, test_iq PASS.

### 14.32 8-row packed attention tile (2027-01-01)

The packed4 tile shares each compressed K/V decode across 4 query rows. A
standalone benchmark with 8 rows sharing the decode showed a clear per-attend
win (bit-exact dot/madd checks vs two 4-row calls):
- 4 rows: 19.4 / 17.3 ns per attend
- 8 rows: 16.4 / 12.9 ns per attend

Implementation:
- src/kv/prefill_rows4.h: QueryScales widened to dq[8][8]; new
  dot8_packed (two 4-lane horizontal reductions per block, same int8 dot and
  scale order), update8 (two fast_expf4 batches), madd8_roto (decoded centroid
  shared across 8 rows, same FMA order per element).
- src/kv/kv_cache.cpp: row_tile = (packed && B % 8 == 0) ? 8 : 4.
  Task count (B/row_tile)*n_heads; prefix loop uses the 8-row kernels when
  row_tile == 8; per-row exact/tail loop generalized to rpt rows.

Measured (s1-mini IQ3_M, 12T, seed 42):
- test_prefill_tile mode=1 d=64: 21.7 -> 19.8 ms; d=128: 35.8 -> 31.8 ms
  (-11%), PASS bitwise batch vs single row (batch 32 and 64).
- Interleaved A/B vs pre-8-row binary (5 pairs each, HASH-IDENTICAL):
  512-token prompt: prefill 1499.81 -> 1474.08 ms, paired median -1.56%
    (per-pair 2.0, 1.6, 0.6, 1.3, 1.7); decode 292.75 -> 280.08 ms (-3.05%)
  1724-token prompt: prefill 6512.37 -> 6186.86 ms, paired median -4.97%
    (per-pair 4.6, 5.3, 3.9, 5.0, 10.7); decode 434.19 -> 410.65 ms (-5.27%)
- 5-rep medians with the new build: 512 tok 1472.78 ms = 347.6 tok/s;
  1724 tok 6126.63 ms = 281.4 tok/s.
- Batched-vs-single prefill parity on real models (169/170 tokens): s1-mini,
  Ternary-Bonsai-2-2B, BitNet-2B all cos=1.0000000 max_err=0.000e+00.
- s1-mini hash unchanged: D0DC47211546ED842E464C137C004E2E0DCA25749BEA52071717C34CED5DDC26
- ctest 49/49, gateA PASS, selfcheck ALL PASS, test_iq PASS, Gate BN 29/29,
  Gate BF 4/4, KV encode parity PASS, test_pf_math PASS, pf_compare verify PASS.

### 14.33 Key-tiled V accumulation in the 8-row packed attention loop (2027-01-01)

Microbench of the 8-row packed attention key (d=128): dot8_packed 31.6 ns,
update8 24.2 ns, madd8_roto 66.5 ns per key. `madd8_roto` dominated because it
loads and stores the 8 row accumulators for every key/group. Tiling the V
accumulation over 4 consecutive keys (8 row accumulators stay in YMM registers
across the tile) was 45.4 ns/key standalone vs 62.6 ns/key (1.38x faster),
bit-exact vs four `madd8_roto` calls.

Integration (src/kv/prefill_rows4.h `madd8_tile_roto<T>`, src/kv/kv_cache.cpp
packed 8-row prefix):
- Process keys in groups of 4. If none of the 4 scores raises any row's running
  max, all 4 `update8` calls run (no rescale) and then one
  `madd8_tile_roto<4>` accumulates the 4 V blocks with register-resident
  accumulators (`w[4][8]` weights hoisted per block).
- If any of the 4 raises a row max, fall back to the original one-key-at-a-time
  `update8` + `madd8_roto` path so the alpha rescale happens in the right order.
- Per-float FMA order is ascending t in both paths -> bit-identical.

Measured (Windows, 5600X, 12T):
- test_prefill_tile mode=1 d=128 (8-row packed): 31.6-32.4 ms -> 30.2-30.7 ms
  (-4.4% mean), `PASS bitwise batch vs single row`.
- Interleaved A/B vs the pre-tiling 8-row binary (5 pairs each, HASH-IDENTICAL):
  - 1724-token prompt: prefill 5931.69 -> 5727.64 ms, paired median -3.97%
    (per-pair 4.6, 4.2, 1.1, 2.5, 4.0); decode noise-level (+0.31%).
  - 512-token prompt: prefill paired median -0.70% (8 pairs; per-pair 0.3, 9.3,
    0.2, -0.2, -0.1, 1.7, 0.7, 2.2), mostly noise since attention is a smaller
    share; decode noise-level.
- 5-rep medians: 512 tok 1442.86 ms = 354.9 tok/s; 1724 tok 5974.57 ms =
  288.6 tok/s (machine noise: paired A/B is the promoted evidence).
- Real-model batched-vs-single prefill parity (169/170 tokens): s1-mini,
  Ternary-Bonsai-2-2B, BitNet-2B all cos=1.0000000 max_err=0.000e+00.
- Outputs byte-identical vs pre-tiling binary on Llama-3.2-1B-Q8_0,
  MiniCPM5-2B-Q4_K_M, Tiny-Moe-Q4_K_M, Ternary-Bonsai-2-2B-PTQ1_0,
  BitNet-b1.58-2B-TQ2_0, Qwen3.5-9B-Q4_K_M.
- s1-mini prompt512 24-token hash unchanged: D0DC47211546ED842E464C137C004E2E0DCA25749BEA52071717C34CED5DDC26
- ctest 49/49, gateA PASS, selfcheck ALL PASS, test_iq PASS, Gate BN 29/29,
  Gate BF 4/4, KV encode parity PASS, test_pf_math PASS, pf_compare verify PASS.

Negative experiments recorded (not kept):
- 16-row tile: 13.48 ns/attend vs 12.65 for 8 rows (Row[16] = 37 KB > L1) —
  no gain.
- Inlining the tile function into the big tile4 lambda (no noinline):
  36.1 ms vs 31.9 ms (spills); the explicit 4-key block version above avoids
  the inner loop and wins.

### 14.34 RoPE cos/sin table cache + qkv_prep timer (2027-01-01)

Added SHERLOCK-PF `qkv_prep` sub-timer for the serial per-token Q/K bias +
norm + RoPE loop in run_prefill_chunk_batched. Measured at 1724 tokens:
qkv_prep = 242.1 ms (4.0% of 6052 ms prefill). A microbenchmark of
rope_inplace_scaled (1724 tokens x 28 layers, q + k) took 177 ms, almost all in
recomputing cos/sin tables for every call.

Fix (src/kernels/x86_avx2_vnni/attn_avx2.cpp, avx2_rope_inplace_scaled):
- thread_local 64-entry direct-mapped cos/sin cache keyed by
  (pos, rdim, freq_base, freq_scale), indexed by pos & 63. Values are computed
  with exactly the same expressions (`angle = (pos * freq_scale) * inv_freq[i]`,
  `std::cos(angle)`, `std::sin(angle)`), so the cached tables are bit-identical.
  A chunk of 64 tokens reuses the same positions across all 28 layers, and decode
  reuses one position across all layers.

Measured:
- rope microbench (chunked 64-token pattern): 177 ms -> 14-16 ms.
- engine qkv_prep at 1724 tokens: 242.1 ms -> 50.5 ms.
- Interleaved A/B vs pre-cache binary (5 pairs each, HASH-IDENTICAL):
  512-token prompt prefill paired median -2.42% (per-pair 1.8, 3.5, 2.4, 2.9, 2.2)
  1724-token prompt prefill paired median -2.53% (1.9, 3.0, 2.5, 2.6, 0.7)
- All six tracked models byte-identical vs pre-cache binary (Llama-3.2-1B Q8_0,
  MiniCPM5-2B Q4_K_M, Tiny-Moe Q4_K_M, Ternary-Bonsai-2-2B PTQ1_0, BitNet-2B
  TQ2_0, Qwen3.5-9B Q4_K_M).
- s1-mini 24-token prompt512 hash unchanged: D0DC47211546ED842E464C137C004E2E0DCA25749BEA52071717C34CED5DDC26
- New test tests/test_rope_cache.cpp (Gate RR): cached kernel vs uncached
  reference over 64-token chunk pattern x 3 chunks x 8 layers for 5 configs
  (full/partial rope, neox/non-neox, varying freq_base/freq_scale): 0
  mismatches.
- ctest 50/50, gateA PASS, selfcheck ALL PASS, test_iq PASS, Gate BN 29/29,
  Gate BF 4/4, KV encode parity PASS, Gate RR PASS, test_pf_math PASS,
  pf_compare verify PASS.

### 14.35 ThreadPool dispatch-latency histogram + harness section (2027-01-01)

Added to src/core/threadpool.h/.cpp:
- `kThreadPoolLatencyBuckets = 12` with upper bounds
  `kThreadPoolLatencyBoundsNs = {1us, 2us, 4us, 8us, 16us, 32us, 64us,
  128us, 256us, 512us, 1ms, >1ms}`.
- `parallel_for_tiles` now records its wall latency (from entry to completion,
  including the single-thread/single-tile fast path) into the histogram, plus
  max and total latency.
- New API `threadpool_latency_histogram(uint64_t out_buckets[12],
  uint64_t* out_max_ns, uint64_t* out_total_ns)` and
  `threadpool_reset_stats()`.
- SHERLOCK decode output adds:
  `tp_latency: mean=110.71us p50<=64.00us p99<=1000.00us max=22971.80us hist_ns=[...]`
  (percentiles computed from the bucket upper bounds; last bucket reports max).

Harness (tests/test_component_perf.cpp, section 7) measures per thread count
1/2/4/6/12:
- empty dispatch (1 no-op tile, calling thread only)
- barrier cost (one dispatch of `thr` no-op tiles, full wake+sync)
- compute-bound scaling over a fixed 48-tile workload

Measured (Windows, 5600X, 12T):
```
[tp  1 T] empty(1 tile) 0.06 us | barrier(1 tiles) 0.06 us | work 48 tiles 4.143 ms (1.00x) | hist_ns = 4000 0 0 0 0 0 0 0 0 0 0 0
[tp  2 T] empty(1 tile) 0.06 us | barrier(2 tiles) 0.15 us | work 48 tiles 2.198 ms (1.88x) | hist_ns = 3998 0 1 1 0 0 0 0 0 0 0 0
[tp  4 T] empty(1 tile) 0.06 us | barrier(4 tiles) 0.31 us | work 48 tiles 1.222 ms (3.39x) | hist_ns = 3997 0 0 0 2 1 0 0 0 0 0 0
[tp  6 T] empty(1 tile) 0.06 us | barrier(6 tiles) 0.41 us | work 48 tiles 0.780 ms (5.31x) | hist_ns = 3999 0 0 0 1 0 0 0 0 0 0 0
[tp 12 T] empty(1 tile) 0.06 us | barrier(12 tiles) 0.71 us | work 48 tiles 0.349 ms (11.87x) | hist_ns = 3998 0 0 0 0 1 0 0 1 0 0 0
```
- 1 no-op tile takes the calling-thread fast path (~60 ns/dispatch).
- Full barrier cost grows from 0.15 us (2T) to 0.71 us (12T).
- Fixed-work scaling: 1.88x / 3.39x / 5.31x / 11.87x at 2/4/6/12
  threads (the FMA chain is latency-bound, so 12 threads on 6 physical cores
  reach 11.87x).
- s1-mini decode SHERLOCK sample: tp_dispatches=2961, tp_futex_waits=4249,
  tp_latency mean=110.71us p50<=64us p99<=1ms max=22.97ms.

Verification: ctest 50/50, gateA PASS, selfcheck ALL PASS, test_iq PASS,
s1-mini hash unchanged (D0DC4721...).

### 14.36 PAL microbenchmarks + server parse/render cost harness (2027-01-01)

Extended tests/test_component_perf.cpp with sections 8 (PAL) and 9 (server):

PAL ([pal] lines, Windows 5600X):
- monotonic_ns overhead: ~25.5 ns/call (QueryPerformanceFrequency cached
  in a function-local static in src/pal/pal_windows.cpp; same operation order
  so the returned values are unchanged).
- mmap read of a 16 MiB temp file: 76.7-80.2 GB/s (best of 5).
- pread in 1 MiB chunks: 23.8-25.4 GB/s.
- futex ping-pong (WaitOnAddress/WakeByAddressSingle): ~246-258 ns per wake
  round-trip.

Server parse/render:
- JSON parse of a 231-byte OpenAI chat request: 1303-1331 ns/req (~177 MB/s).
- chat_template render (ChatML, system+user, 162 B): 58-59 ns/req.
- JSON response writer (258 B completion response): 56-59 ns/req.

Server throughput measured by the existing section 6:
- GET /health: 200 req in 47-52 ms = 3.8-4.2k req/s, 236-261 us/req.
- POST /v1/completions (max_tokens=1): median 0.57-0.61 ms, ~1.65-1.77k req/s.

Verification: test_component_perf exit 0, ctest 50/50, gateA PASS,
selfcheck ALL PASS, test_iq PASS, s1-mini hash unchanged (D0DC4721...).

### 14.37 Phi-3 / Phi-4-mini architecture support (2027-01-01)

`E:\phi-3-mini-128k-instruct-iq2_xxs-imat.gguf` and `E:\ggml-model-IQ1_S.gguf`
were refused with "Unsupported model architecture (architecture phi3...)".
Phi-3 is a dense Llama-like stack with a fused `blk.N.attn_qkv.weight` ([q|k|v],
already unstacked by the generic non-GDN fused-QKV path) and a fused
`blk.N.ffn_up.weight` = [gate | up] stacked on rows (2*n_ff rows, no
`blk.N.ffn_gate.weight`).

Implementation:
- `src/gguf/arch_registry.h/.cpp`:
  - `ArchFamily::PHI3 = 22`.
  - `str_eq(arch, "phi3")` -> family PHI3, `rope_neox = true` (llama.cpp's
    `llama_model_rope_type` lists `LLM_ARCH_PHI3` in the NEOX group),
    `ffn_up_fused_gate_up = true`.
  - `phi3.attention.sliding_window` is ignored (llama.cpp disables Phi SWA,
    PR #13676; leaving it set would also disable the packed tile fast path).
  - Reads `phi3.rope.scaling.attn_factor` (mscale) into
    `ModelHParams::rope_attn_factor` and `phi3.rope.scaling.original_context_length`
    into `ModelHParams::rope_orig_ctx`.
- `src/vm/binding_spec.cpp`: for `hp.ffn_up_fused_gate_up`, `ffn_gate.weight` is
  not required and `ffn_up.weight` is declared with `2 * n_ff` rows.
- `src/vm/bytecode.h/.cpp`:
  - `ModelBindings::rope_factors_short/long` bound from the model-level F32
    tensors `rope_factors_short.weight` / `rope_factors_long.weight` (LongRoPE,
    Phi-3-128k).
  - Dense FFN binding splits fused `ffn_up` into `w_gate` (first `n_ff` rows)
    and `w_up` (next `n_ff` rows) via `split_rows`, matching llama.cpp's
    `ggml_swiglu` split (first half = silu gate, second half = up).
- `src/kernels/dispatch.h`, `src/kernels/ref_scalar.cpp`,
  `src/kernels/x86_avx2_vnni/attn_avx2.cpp`:
  - `rope_inplace_scaled` takes optional `freq_factors` and `attn_factor`.
    Plain path (both null/1.0) is unchanged bit-for-bit.
  - AVX2 path: `angle = ((pos * inv_freq[i]) / freq_factors[i]) * freq_scale`,
    cos/sin scaled by `attn_factor`; trig cache key includes factors pointer and
    attn_factor.
  - Scalar fallback mirrors it and keeps the original expression when factors
    are absent.
- `src/vm/engine.h/.cpp`: `active_rope_factors()` selects short factors when
  `max_seq_len <= rope_orig_ctx`, long otherwise (llama.cpp get_rope_factors);
  all attention RoPE call sites pass the selected factors and `rope_attn_factor`.
- `tools/moksha_describe.cpp`: family_name PHI3.
- Tests: `tests/synthetic_gguf.h` gained `fused_ffn_up` and `phi3_rope_scaling`
  fixture options; new `tests/test_gate_phi3.cpp` (Gate P3, 22 checks):
  hparams classification, tensor contract (fused passes / n_ff-row ffn_up
  refused), batched-vs-single-token prefill bit-identical on synthetic phi3,
  LongRoPE kernel vs scalar reference, plain rope path bit-identical.

Measured (Windows 5600X, 12T):
- `E:\phi-3-mini-128k-instruct-iq2_xxs-imat.gguf` (32 layers, 3072 d,
  32/32 heads, head_dim 96, rope_dim 96): loads and runs.
  Logits vs llama.cpp on 5 tokens: cos=0.99999313, max_abs_diff=0.63, top1
  match (278).
  Greedy 48 tokens identical to llama.cpp for the whole continuation.
- `E:\ggml-model-IQ1_S.gguf` (1.58 bpw, IQ1_S/IQ2_XXS/Q2_K): loads and runs;
  top1 logit matches llama.cpp (cos=0.98486 - very low-bit model, numerical
  drift amplifies).
- s1-mini 24-tok prompt512 hash unchanged (D0DC4721...); Ternary-Bonsai-2B,
  BitNet-2B outputs unchanged.
- ctest 51/51, gateA PASS, selfcheck ALL PASS, test_iq PASS, Gate BN 29/29,
  Gate BF 4/4, Gate P3 22/22, Gate RR PASS, KV encode parity PASS,
  test_pf_math PASS, pf_compare verify PASS.

### 14.38 Parallel per-token prefill prep loops + KV store (2027-01-01)

SHERLOCK-PF phase breakdown at 1724 tokens showed the serial per-token loops around the batched GEMMs were now significant:
- `kv_store` 274.7 ms (store_kv over B=64 tokens on main thread)
- `mid_q` 53.5 ms
- `attn_batch` prep (`prep(norm)`) 137.4 ms
- `qkv_prep` (bias+norm+RoPE) 50.5 ms
- `mid_q` etc.

Implementation in `src/vm/engine.cpp`:
- New helper `parallel_for_tokens(ThreadPool&, uint32_t B, Fn)` dispatches a per-token function over `pool_.parallel_for_tiles(B, ...)`.
- `run_prefill_chunk_batched` now runs on the pool (when `B >= 8`, `pool_.num_threads() > 1`, and layer tracing is off):
  - QKV activation prep (norm + optional Hadamard + q8_K/q8_0 quantize) — serial when Hadamard is enabled (shared `had_buf_`).
  - Per-token Q/K prep (q/k/v bias, Q/K RMSNorm, RoPE) — serial when `wq_has_interleaved_gate` (the in-place compaction overlaps earlier raw slots).
  - `store_kv` for all B tokens — serial when `layer_caps_[l] < B` (ring slot collision); otherwise ring slots, exact-island slots and sketch slots are disjoint per position.
  - WO prep (optional Hadamard + q8_K/q8_0 quantize) — serial when Hadamard is enabled.
  - FFN gate/up prep (norm + optional Hadamard + quantize) — serial when Hadamard is enabled.
  - FFN down prep (`mid_q`: optional BitNet sub-norm + optional Hadamard + quantize + zero masks) — serial when Hadamard is enabled; `stats_.ard_panels_*` accumulation moved after the parallel loop.

Measured (s1-mini IQ3_M, 12T, seed 42):
- SHERLOCK-PF 1724-token prefill: wall 5996.3 ms -> 5131.4 ms.
  kv_store 274.7 -> 39.7 ms; mid_q 53.5 -> 19.9 ms; prep(norm) 137.4 -> 73.2 ms;
  qkv_prep 50.5 -> 25.4 ms.
- Interleaved A/B vs HEAD 7d7c2df binary (5 pairs each, HASH-IDENTICAL):
  - 512-token prompt: prefill paired median -3.82% (3.8, 3.4, 3.5, 5.3, 4.7);
    decode noise-level (-1.35%).
  - 1724-token prompt: prefill paired median -4.22% (4.2, 4.7, 4.3, 4.2, 4.0);
    decode noise-level (+0.5%).
- 5-rep medians: 512 tok 1229.29 ms = 416.5 tok/s; 1724 tok 5200.66 ms = 331.5 tok/s
  (was 365.2 / 291.1 at HEAD).
- Determinism across thread counts (s1-mini 24-token prompt512):
  threads=1 61.5 tok/s, 2 125.1, 4 237.7, 6 310.6, 8 307.0, 12 331.3; all
  hashes identical D0DC4721...
- All six tracked models byte-identical vs HEAD binary (Llama-3.2-1B Q8_0,
  MiniCPM5-2B Q4_K_M, Tiny-Moe Q4_K_M, Ternary-Bonsai-2-2B PTQ1_0, BitNet-2B
  TQ2_0, Qwen3.5-9B Q4_K_M).
- Batched-vs-single prefill parity on real models (169/170 tokens):
  s1-mini, Ternary-Bonsai-2-2B, BitNet-2B all cos=1.0000000 max_err=0.000e+00.
- ctest 51/51, gateA PASS, selfcheck ALL PASS, test_iq PASS, Gate BN 29/29,
  Gate P3 22/22, Gate BF 4/4, KV encode parity PASS, Gate RR PASS,
  test_prefill_tile PASS, test_pf_math PASS, pf_compare verify PASS.

#### 14.38 addendum - experiments tried and rejected (not kept)

- dot8_packed unrolling over the 4 blocks (fixed NB template): 24.89 vs 25.23 ns/key
  - noise, not kept.
- 16-row packed tile (16 queries per K/V decode): 13.48 ns/attend vs 12.65 ns for
  8 rows (Row[16] = ~37 KB exceeds 32 KB L1) - rejected.
- Single-token decode fast path (inline dot1/madd1_roto4 + precomputed q_dq in
  KvCache::attention_decode and the generic batch head_fn): microbench was faster
  (13.01 -> 10.87 ns/attend) but the engine read_out phase got slower
  (82.9 -> 88.4 ms per 20 decode steps at 512 ctx); the inlined lambdas increased
  register pressure/spills. Reverted.
- IQ3_S x4 replacing the separate sign[8] array with xor/sub directly on sgn[8]:
  no measurable change on the GEMM probe (mixed +/-3%), reverted.
- Q4_K batch dropping the sc_v[8] YMM array (broadcast scale from sc[] inside the
  loop): probe results mixed/noisy (e.g. 1024x1024 tile32 436/431/452 ->
  486/484/443 GF/s; 1024x2048 tile32 442/539/512 -> 403/504/477), no clear win,
  reverted.

### 14.39 Mistral-3 / Ministral-3 architecture support (2027-01-02)

`E:\Ministral-3-3B-Instruct-2512-Abliterated-Tuned-IQ3_M.gguf` was refused with
"Unsupported model architecture (architecture mistral3...)". Mistral-3 is a
dense GQA transformer (26 layers, d_model 3072, 32 heads / 8 kv heads,
head_dim 128, n_ff 9216, tied embeddings) with three non-Llama features:
YaRN RoPE scaling, attention temperature scaling and the Tekken tokenizer.

- `ArchFamily::MISTRAL3 = 23` (`src/gguf/arch_registry.h`),
  `str_eq(arch, "mistral3")` in `src/gguf/arch_registry.cpp`.
- RoPE type: **NORMAL (pair-interleaved)**, not NEOX. llama.cpp's
  `llama_model_rope_type()` lists `LLM_ARCH_MISTRAL3` in the
  `LLAMA_ROPE_TYPE_NORM` group. An NEOX first attempt gave a 512-token
  window residual of 3.95 vs llama.cpp; NORMAL gives 0.156.
- New `ModelHParams` fields: `rope_yarn`, `yarn_beta_fast` (32),
  `yarn_beta_slow` (1), `yarn_log_mul` (0), `attn_temp_scale` (0), plus
  the existing `rope_orig_ctx` / `rope_attn_factor` / `rope_freq_scale`.
  Parsed from `<arch>.rope.scaling.type = "yarn"`,
  `rope.scaling.yarn_beta_fast/slow`, `rope.scaling.yarn_log_multiplier`,
  `attention.temperature_scale` (plus existing `rope.scaling.factor` ->
  `rope_freq_scale = 1/factor`, `rope.scaling.original_context_length`,
  `rope.freq_base`).
- Net cos/sin mscale replicates llama.cpp's cancellation in
  `llama-context.cpp` (`get_yarn_attn_factor()` times
  `1/(1 + 0.1*log(factor))`, cancelled by ggml's
  `mscale *= 1 + 0.1*log(1/freq_scale)` when `ext_factor != 0`), then
  multiplied by `rope.scaling.attn_factor`. For factor=16,
  `yarn_log_multiplier=1` the net factor is exactly 1.0.
- YaRN in the RoPE kernels (`rope_inplace_scaled` in
  `src/kernels/ref_scalar.cpp`, `avx2_rope_inplace_scaled` in
  `src/kernels/x86_avx2_vnni/attn_avx2.cpp`, declarations in
  `src/kernels/dispatch.h`): optional `yarn`, `n_ctx_orig`,
  `yarn_beta_fast`, `yarn_beta_slow`; correction dims from
  `ggml_rope_yarn_corr_dims(..., truncate=true)` via the shared
  `src/core/rope_scaling.h` (`yarn_corr_dims`), `ramp = 1 - clamp((i -
  corr0)/max(0.001, corr1 - corr0), 0, 1)`, `theta = theta_interp*(1-ramp)
  + theta_extrap*ramp`. The 64-entry cos/sin cache key now includes the YaRN
  parameters.
- Attention temperature scaling: `src/core/rope_scaling.h`
  `attn_temp_scale_at(pos, temperature_scale, floor_scale)` =
  `log(floor(pos/floor_scale) + 1) * temperature_scale + 1` (llama.cpp
  `llm_graph_input_attn_temp::set_input`, non-power form, `f_attn_temp_offset =
  0`, `n_attn_temp_floor_scale = n_ctx_orig_yarn`). Applied to Q after RoPE in
  the single-token path (`src/vm/engine.cpp` ~2201) and the batched prefill
  loop (~3458). `MokshaEngine::apply_rope` / `attn_temp_scale_at` in
  `src/vm/engine.h`.
- Tokenizer: `pre = tekken` now uses digit_group = 1
  (`src/tokenizer/tokenizer.cpp`), matching llama.cpp's `LLAMA_VOCAB_PRE_TYPE_TEKKEN`
  (`\p{N}` single-digit split).
- `tools/moksha_describe.cpp`: family name MISTRAL3.
- Tests: `tests/synthetic_gguf.h` gained `mistral3_yarn`, `mistral3_orig_ctx`,
  `attn_temp_scale`; new `tests/test_gate_mistral3.cpp` (Gate M3, 36 checks):
  hparams (family, NORMAL rope, YaRN metadata, net mscale 1.0, geometry),
  tensor contract, engine batched-vs-single-token prefill bit-identical with
  the temperature scale active, `attn_temp_scale_at` boundary values,
  engine applies the scale only at/above the floor, YaRN kernel vs scalar
  reference for NORMAL + NEOX with AVX2 and scalar kernels, plain path
  bit-identical to `kt.rope_inplace`, `yarn_corr_dims`.

Real-model evidence (Ministral-3-3B IQ3_M):
- vs llama.cpp CPU short prompt ("The capital of France is"): top-1 match,
  logits cosine 0.9999278, max abs diff 0.26647 (s1-mini same probe: cosine
  0.99726).
- vs llama.cpp CPU 512-token window (255 rows, FP16 KV to isolate KV
  quantisation): top-1 241/255, top-1-in-top-5 255/255, top-100 residual
  median 0.1561, max 3.8093 (s1-mini same probe: top-1 229/255, top-5
  255/255, residual median 0.4821, max 1.0204).
- Greedy 24 tokens at `--temp 0`: llama.cpp
  `llama-completion.exe -c 4096 -t 12 --temp 0` emits
  ` Paris. The capital of France is the city of Paris. The capital of France is the city of Paris. Paris is`;
  Moksha (default ROTO4 KV) emits the identical 24 tokens
  (`The capital of France is` + the same continuation).
- Throughput (12T, default, ROTO4): prefill 6 tokens 310 ms, decode 15
  tokens 1086 ms (model is tiny; short run, NOT a benchmark).
- Full suite: ctest 52/52 passed (including Gate M3 36/36); s1-mini
  24-token prompt512 hash unchanged
  `D0DC47211546ED842E464C137C004E2E0DCA25749BEA52071717C34CED5DDC26`.

### 14.40 Prefill kernel rewrite: 2-row Q4_K/IQ3_S/Q6_K batch GEMM, 8-key attention tile, update8 (2027-01-02)

Target: the prefill gap vs llama.cpp. Baseline on s1-mini-IQ3_M (12T,
1724 tokens): wall 5843-6862 ms; phases qkv_gemm ~980-1092 ms,
attn/loop ~1867-2279 ms (attn_batch ~1793-2279), wo_gemm ~482-552 ms,
ffn_gemm ~2229-2434 ms (gate_up ~1480-1635, down ~749-844),
prep(norm) ~182-233 ms. 512 tokens: wall ~1400-1538 ms.

Changes (all bit-exact vs the B=1 GEMV and single-token prefill contracts):

1. **`src/kv/prefill_rows4.h` - `update8`**: was two `update4` calls
   (two scalar score-scale loops). Now one AVX multiply for the score scale,
   one shared max/exp loop, then per-row update with the same arithmetic and
   rescale condition. Microbenchmark (`bench_update.cpp`, 2000 randomized
   trials incl. rescales, 0 mismatches): 13.5 -> 7.4 ns/key (1.8x).
2. **`src/kv/kv_cache.cpp` - packed 8-row attention**: the ROTO4 value
   accumulator now processes 8 keys per tile (`madd8_tile_roto<8>`) instead
   of 4 when no key in the tile raises any row's running max; the existing
   4-key tile and one-key fallbacks remain for the tail and for raised-max
   tiles. Same per-element FMA order (ascending key index), bit-identical.
   Pairs vs base f2b483f on s1-mini 1724 tok (5 pairs): attn_batch
   2279.2 -> 2012.7 ms paired median (-303.1 ms, -13.30%).
3. **`src/kernels/x86_avx2_vnni/gemv_vnni.cpp` - Q4_K batch kernel**:
   two weight rows x four tokens per pass; each activation block is loaded
   once and used by both rows (8 accumulators). Per-row integer sums and
   per-superblock fp32 update order unchanged.
4. **`src/kernels/x86_avx2_vnni/gemv_vnni.cpp` - IQ3_S batch kernel**:
   two weight rows x four tokens per pass; the four activation loads and
   `psignb`/`maddubs`/`madd` chain per row are unchanged in order, integer
   reduction regrouped only (exact); double accumulation per superblock
   ascending.
5. **`src/kernels/x86_avx2_vnni/gemv_vnni.cpp` - Q6_K batch kernel**: two
   weight rows x four tokens. Replaces the per-token `mullo_epi32` +
   `set_epi32` scale/bias construction with a pre-built int16 scale vector
   `[s_lo x8 | s_hi x8]` used as the `madd_epi16` multiplier and one
   `madd_epi16(-32*scales, bsums)` correction per token. Same integer dot
   and same `totals[t] += (dw * xb.d) * (float)isum` ascending-sb float
   order.

Kernel probe evidence (`probe_gemm2`, B=64, 12 threads, bit-exactness check
`bits=1` against `gemv_rows` on every shape):
- Q4_K paired A/B (5 pairs, inner 5): rows=1024 k=3072 tile32 470.17 ->
  515.43 GF/s (+9.63%); rows=1536 k=8960 tile32 420.84 -> 472.81 (+12.35%);
  rows=8960 k=1536 tile64 510.15 -> 541.38 (+6.12%).
- IQ3_S paired A/B (7 pairs, inner 5): rows=6144 k=1024 tile64 420.20 ->
  438.67 GF/s (+4.40%); rows=2048 k=1024 tile64 401.73 -> 415.15 (+3.34%);
  rows=1024 k=3072 tile32 431.29 -> 438.91 (+1.77%).
- Q6_K single-shot 12T: rows=3072 k=1024 409.12 -> 432.31 GF/s; rows=1024
  k=3072 395.34 -> 456.83 GF/s; rows=1536 k=8960 407.72 -> 420.68 GF/s.
  (The engine-level Q6_K win below is larger because the old branch's
  per-token zero-mask check inside the token loop cost much more than the
  probe's nullptr-mask path.)

Engine-level paired A/B (interleaved A/B, PHASE timers, `ab_phases.py`):
- s1-mini IQ3_M, 1724-token prompt, base f2b483f vs final, 5 pairs:
  wall 6862.0 -> 6460.1 ms, paired median **-426.7 ms (-6.22%)**;
  attn_batch -303.1 ms (-13.30%); qkv -12.5 ms (-1.14%); wo -5.3 ms
  (-0.96%); gate_up -36.0 ms (-2.20%); down -27.0 ms (-3.20%); prep -7.6 ms
  (-3.26%). The wall delta is explained by the sum of phase deltas
  (~-392 ms) plus noise.
- s1-mini IQ3_M, 512-token prompt, 5 pairs: wall -6.16% median (noisy host;
  A had two outliers), attn_batch -20.31%.
- smolcode-coder-cpp-1.5b-q4_k_m (Q4_K_M, ffn_down + v are Q6_K), 512-token
  prompt, 3 pairs: wall 5059.8 -> 3477.7 ms, paired median **-1458.7 ms
  (-28.83%)**; down (Q6_K) 2028.5 -> 996.9 ms (-49.66%); gate_up (Q4_K)
  2222.9 -> 1782.2 ms (-16.29%); qkv 269.1 -> 227.3 ms (-15.31%);
  attn_batch 180.9 -> 141.9 ms (-19.24%).

Correctness / gates after the final build:
- ctest 52/52 passed (incl. Gate M3 36/36, Gate P3 22/22, Gate BN 29/29);
  test_prefill_tile PASS; test_pf_math PASS; test_gateA_kernels PASS;
  test_iq_kernels PASS; kernel selfcheck ALL PASS; kernel harness B=8 and
  B=64 parity: 58 `[OK]` lines, 0 WARN/FAIL.
- s1-mini 24-token prompt512 hash unchanged:
  `D0DC47211546ED842E464C137C004E2E0DCA25749BEA52071717C34CED5DDC26`.
- Byte-identical 16-token greedy output vs base binary on 8 models:
  s1-mini-IQ3_M, smolcode Q4_K_M, Ternary-Bonsai PTQ1_0, BitNet TQ2_0,
  Llama-3.2-1B Q8_0, Tiny-Moe Q4_K_M, Phi-3-mini IQ2_XXS, Ministral-3
  IQ3_M.

Rejected experiments (not kept):
- Q4_K 8-token blocking (1 row x 8 tokens): slower at 12T
  (Q4_K 1024x3072 tile32 -10.7%, 1024x2048 tile32 -15.6%) - register
  pressure/spills. Reverted.
- IQ3_S manual unroll + hoisted `scale_v[8]`: 6144x1024 -1.31% (noise,
  compiler was already unrolling both loops). Reverted.
- 16-key attention tile (`madd8_tile_roto<16>`): attn_batch +0.8%, wall
  +1.8% vs 8-key tile. Reverted to 8-key tile + 4-key + 1-key tail.
- KV cache prefetching in the 8-key tile loop: attn_batch median -1.9% but
  extreme run-to-run variance on this host, not reproduceable. Reverted.
- Reverse tile dispatch order (largest token tiles first): attn_batch -0.6%
  (noise). Reverted.
- Q2_K batch replacing `madd(ones) + mullo_epi32` with a single
  `madd_epi16(scale16)` (exact integer math): paired A/B +0.6% and -5.5%
  across two shapes (noise; this host's 12T numbers swing by +/-20% between
  runs). Reverted.
- IQ2_XXS four-token blocking: probe 2048x2048 / 3072x1024 within noise
  (+/-5%). Reverted.
