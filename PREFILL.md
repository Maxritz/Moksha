# CPU prefill regression repair

Extract to a clean folder. The default for eligible dense attention is the four-row kernel that produced 149.4 tok/s in the earlier user trace. That figure is historical. The new binary has not been benchmarked on the user's machine.

## Windows

From a Visual Studio 2022 Developer PowerShell with CMake available, run

```powershell
.\Check-Prefill.ps1
```

This builds Release under build-prefill and compares rows4 with rows4 plus IQ3_S x4. Both use the same attention. Defaults match the supplied Windows command, including E:\s1-mini-IQ3_M.gguf, $env:TEMP\opencode\prompt512.txt, 12 threads, 24 tokens, --no-spec and seed 42. Change paths with -Model and -PromptFile. Supply -FrozenExe with the original executable path for a pre-change reference. Otherwise it compares against the rebuilt untiled path. It runs the IQ3_S oracle, two attention tests, one reference, a warmup pair and 10 measured pairs. It writes CSV, raw output and stderr to a new run directory, checks actual dispatch and SHA-256 equality, and reports a paired bootstrap interval. The hash covers raw bytes and can differ from PowerShell Out-File UTF8 hashes. This script was inspected but could not be run on Linux.

If IQ3_S x4 is absent, the model label by itself does not prove IQ3_S matmuls were reached. For the ROTO4-only comparison use `./Check-Prefill.ps1 -Candidate Attention`. Use `-Candidate Both` to test both switches. Use `-Pairs 30` for noisy hosts.

To use the faster GEMM candidate after local verification, set `$env:MOKSHA_IQ3_X4='1'` and launch the newly built moksha.exe in build-prefill\bin\Release or build-prefill\bin. Remove the variable to return to baseline. No switches are persisted by the script.

| Selector | Effect |
|---|---|
| Default | rows4 shares the common prefix of four consecutive queries. Unsupported cases keep per-query attention. |
| MOKSHA_PF_TILE4=0 or MOKSHA_NO_PF_TILE=1 | Untiled baseline |
| MOKSHA_PF_GROUPED=1 | Experimental shared KV-head path, at most 32 simultaneous queries per worker. Takes precedence over packed4. |
| MOKSHA_PF_DOT4=1 | Experimental packed4 ROTO4 integer reductions with cached Q8 scales. FP16 retains rows4. |
| MOKSHA_IQ3_X4=1 | Experimental IQ3_S AVX2 GEMM across four tokens, with original tail code. Affects eligible batch calls, including outside prefill. |
| MOKSHA_TRACE=1 | First-use labels for each selected fast path |

The upload logged tile4 for its grouped implementation. Its worker constructed ten dynamic vectors per task. Those allocations are removed. The replacement bounds grouped scratch to about 80 KiB per worker at maximum shape. This is a concrete allocation fix. The exact cause of the prior timing regression was not isolated. The 32-row engine chunk, causal mask, local FP16 ring and decoding algorithm are unchanged.

## Reproduction and evidence

Linux virtual Intel Xeon Platinum 8573C, GCC 14, -O3, two workers, warm synthetic dense Qwen3 fixture with two IQ3_S layers, 512 hidden dimensions, 1536 FFN, 8 query and 4 KV heads, head dimension 64. The generator is included. No GGUF weights are distributed.

```sh
make -j6 EXTRA_CXXFLAGS=-Wno-error build/bin/pf_fixture build/bin/pf_compare build/bin/test_prefill_tile build/bin/moksha
build/bin/pf_fixture fixture.gguf
build/bin/pf_compare verify fixture.gguf 4 1724
build/bin/pf_compare benchmark fixture.gguf 2 1024 > measured.csv
node tests/pf_stats.mjs measured.csv
```

The benchmark times moksha_prefill including final logits. Loading, KV reset, decode and validation are outside timing. Two untimed passes precede 30 interleaved cycles. IDs refer to engine.csv. Paired percentages use the median of individual cycle reductions against ID 1. They differ from ratios of independent medians.

| ID | Kernel | Median ms | Paired reduction | 95% bootstrap interval |
|---|---|---:|---:|---:|
| 0 | Bounded grouped | 311.3 | -1.3% | -4.8 to 3.4% |
| 1 | rows4 | 319.0 | reference | |
| 2 | rows4 plus IQ3_S x4 | 280.9 | 11.1% | 6.2 to 13.8% |
| 3 | packed4 | 301.1 | 3.3% | 0.4 to 8.3% |
| 4 | packed4 plus IQ3_S x4 | 282.8 | 9.0% | 3.2 to 14.5% |

The best observed paired reduction was ID 2. ID 3 missed 5%. Variability exceeded 10% and the 30-cycle limit was reached. No calibrated ceiling or independent full-model FP64 oracle was available. Engine status is UNVERIFIED_REFERENCE. The IQ3_S oracle separately checks exact results for random packed codes and dyadic scales at M=3,4,7,28,32,64,65,128,256. It exercises kernel widths directly, without increasing engine chunk size. All 320 final logits matched the untiled implementation at 1024 and 1724 rows. Gates U, X and Z and the bitwise attention test passed. Synthetic CLI stdout also matched a frozen binary built from the upload, but its 24 bytes were repetitive. No inference about model quality or projected Ryzen throughput follows from this fixture.

See results/prefill for raw samples, bootstrap summaries, gate results and CLI hashes. Windows s1-mini and llama.cpp comparisons remain unmeasured.
