# CPU prefill investigation, R3

The source is based on the uploaded GPTMoksha tree plus R2. The primary Windows entry point is Check-Models.ps1. PREFILL.md and results/prefill contain the earlier R2 experiment and are retained for provenance.

## Windows comparison

Use a fresh extraction directory. From a VS 2022 developer PowerShell with CMake, run the following. The default model is E:\s1-mini-IQ3_M.gguf and the prompt is the existing opencode prompt file in TEMP.

```powershell
.\Check-Models.ps1
```

To compare several installed models against a separate original binary, run this from the original project directory after extracting R3 into a child directory named R3. The example selects only known filenames that exist.

```powershell
$models = @(
    'E:\s1-mini-IQ3_M.gguf'
    'E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf'
    'D:\Llama-3.2-1B-Instruct-Q8_0.gguf'
) | Where-Object { Test-Path -LiteralPath $_ }
.\R3\Check-Models.ps1 -Models $models -FrozenExe .\build-win\bin\moksha.exe -Threads 12
```

The script builds Release in build-prefill. It runs independent kernel checks and attention parity, then checks raw generation SHA-256 with 24 output tokens, --no-spec and seed 42. Output redirected through Out-File can have a different hash. The reference is untiled. The measured baseline uses rows4 when supported. With -FrozenExe, both use that executable. Without it, the comparison isolates the optional switches within the new executable, so it cannot measure always-on fixes. Each model gets one warmup pair followed by ten measured pairs by default. Use -Pairs 30 for noisy machines. Each CSV includes actual token counts. Compare llama.cpp with the same token count, threads, CPU-only placement and KV policy. No llama.cpp comparison was run here.

The script reports a timing signal only when the median paired reduction exceeds 5% and its 95% bootstrap interval excludes zero. Review summary.csv and each model's results.csv and candidate-0.log. The latter lists available projection shapes, weight types and nominal bytes. Those counts are logical tensor sizes. Use SHERLOCK-PF for measured time. Sparse or hybrid models may never print a rows4 line. Model filenames are insufficient for choosing kernels.

For isolated runs use -Features WIDE, -Features GDN or -Features SHARED,ROUTED. After a successful model-specific comparison, enable only the desired features in the session launching the new binary. Each new process reads its flags at startup or first use.

```powershell
$env:MOKSHA_PF_WIDE = '1'
$env:MOKSHA_PF_GDN = '1'
$env:MOKSHA_PF_SHARED = '1'
$env:MOKSHA_PF_ROUTED = '1'
$env:MOKSHA_IQ3_X4 = '1'
```

These opt-ins are included in Check-Models.ps1 by default. Remove the variables to revert. No settings are persisted by the script. It was inspected but could not be executed on this Linux host. The script continues to the next model on failure and reports errors at the end.

## Findings and fixes

1. In run_prefill_chunk_batched, the standard attention path repeated the entire RMSNorm, optional Hadamard, activation packing and trace loop. Only one copy was timed. Removed the duplicate. The execution width stays 32 because the exact ring, masks and arena dimensions already depend on it.
2. GDN and MLA bypassed the batched attention branch entirely. The old phase sum excluded their attention work. With GDN enabled, contiguous Q/K/V and gate views are projected with GEMMs, the depthwise convolution and delta recurrence advance in original token order, and output projection is batched. It accepts fused and split layouts with declared SSM geometry. Ineligible shapes, Hadamard, detailed tracing, MLA and parallel Mamba use the sequential path. The latter preserves the Mamba branch previously bypassed by the standard prefill path. Non-gated GELU now follows the decode activation selection.
3. The old MoE timer began only after routing and shared experts. The shared expert performed dense projections afresh for each token. SHARED uses the existing chunk scratch for eligible gate/up and down products. It retains per-token sigmoid weighting before routed expert accumulation. ROUTED gathers selected rows into borrowed scratch for homogeneous quantised gate/up pairs with at least four matches, retaining the original ascending expert reduction and leases. Low occupancy and incompatible layouts keep the prior path.
4. PTQ1_0 had fast GEMV but no batch kernel. Repeated calls unpacked the same weights and built per-call activation vectors. WIDE decodes trits once per weight block and panel and processes four activations together. Q4_0 centres pair sums before one reduction. F16 and BF16 share weight conversion across four independent accumulators. Q4_K now uses SIMD integer minimum corrections and Q8_0 transposes before contiguous stores. These last two changes and duplicate preparation removal are always active. IQ3 is the prior R2 experimental kernel.
5. The worker phase totals used process-global counters. Prefill now isolates timers on the calling thread, restores decode counters and reports percentages against wall time. hybrid_ms covers the entire GDN/MLA/parallel branch. shared_ms is contained in routes_incl_shared_ms. routed_groups counts grouped expert blocks. Other time includes embedding, residuals, optional NextN work, a final singleton and uninstrumented overhead. Nested timings must not be summed into the top level.

## Evidence and limits

See RESULTS.md and results/cross. No user GGUF model, Windows host or matched llama.cpp binary was present. Results are limited to synthetic GGUFs and cannot establish actual deployment throughput, long-context quality, streaming performance, GPU performance or speed on untested model families. The new batching switches stay opt-in. Full-model status is UNVERIFIED_REFERENCE because the regression oracle is the earlier engine. No calibrated hardware ceiling was available. Additional real-model checks are particularly important on CPUs whose GEMV and GEMM paths use different accumulation orders.
