# LARC benchmark and validation results

Measured on the local Intel Arc test system on December 10, 2026. The **recommended baseline is the presenter-window and global-barrier-deduplication build** (tested runtime source `5389ba5`, carried into the published branch via cherry-picks). The experimental scatter results below are research findings, not enabled features of the published baseline.

## Test conditions

- Intel Arc B570, driver 32.0.101.9175, 10,146 MB reported dedicated VRAM. The current baseline ended at 8,253 MB in use of a 9,089 MB GPU budget.
- Series S target; 2560 x 1440 output, 0.5 render scale (1280 x 720), 60 FPS cap, motion blur off.
- FSR interface with OptiScaler configured for XeSS and XeFG (three interpolated frames, 4x when active). LARP native frame generation disabled. Actual displayed/generated FPS not measured.
- Warm isolated cache and save copy, same graphics configuration. Separate sessions have different scenes and draw counts; no controlled same-scene A/B or official LarpCity comparison.
- See [baseline profile](docs/arc-baseline/README.md) for source build, settings and dependency requirements.

## Current recommended baseline

| Metric | Result (42 samples) |
|---|---:|
| Average native FPS | **12.83** |
| Average frame time | **79.77 ms** |
| Sampled FPS range | 10.0-25.5 |
| Sampled frame-time range | 39.2-100.1 ms |
| Average CPU preparation | 6.75 ms |
| Average reported GPU wait/time | 67.79 ms |
| Average reported GPU busy | 98.90% |
| Average draws/frame | 3,605.19 |
| Dropped draws and pending pipelines in selected reports | 0 |
| Translated global barrier entries considered | 4,571,169 |
| Identical adjacent global entries removed | 1,404,690 (30.73%) |

The barrier change removes identical adjacent global entries within a translated group when `LARP_GLOBAL_BARRIER_DEDUP=1`. It does not imply a 30.73% reduction in barrier API calls, GPU time or all barriers. The presenter-window fix adopts the actual title window and restricts mouse capture to the active presenter. Normal gameplay visuals and input were confirmed, and the title shut down normally. The fallback-window migration case was not exercised in the recorded run.

| Warm-cache initialization | Current baseline |
|---|---:|
| Pipelines initialized | 94,239 |
| Loaded with existing blob | 6,911 |
| Skipped with existing blob | 87,328 |
| Created without blob | 0 |
| Shader cache hits | 19,381 |
| Shader cache misses | 0 |

## Comparison of measured gameplay sessions

These are descriptive session averages, not controlled speedup measurements. The recommended baseline is selected for its observed performance and visual/input validation.

| Configuration | Selected reports | Native FPS | Frame ms | CPU prep ms | GPU wait/time ms | Draws/frame |
|---|---:|---:|---:|---:|---:|---:|
| Previous heap-span baseline | 34 | 10.71 | 95.69 | 7.93 | 82.15 | 4,600 |
| **Current barrier baseline** | **42** | **12.83** | **79.77** | **6.75** | **67.79** | **3,605** |
| Experimental single-slot scatter | 37 | 11.77 | 86.80 | 5.94 | 75.91 | 3,959 |
| Experimental four-slot grouped scatter | 38 | 11.83 | 85.70 | 5.17 | 76.17 | 3,875 |

The old 10.71 FPS measurement is retained for context only; the current session does not establish a causal 19.8% FPS gain. The experimental scatter paths showed lower reported CPU preparation but lower observed FPS. Both scatter sessions completed normally and the tester reported normal visuals. Neither is the recommended baseline.

## Experimental upload consolidation (not in baseline source)

A GPU scatter shader takes a packed payload and destination table. The planner preserves last-writer-wins ordering and untouched destination gaps, and falls back to ordinary copies for unsuitable batches. The single-slot prototype uses 16 MiB scratch, with bounded chronological chunks. The grouped version uses up to four 16 MiB slots and groups uploads/dispatches to reduce queue round trips.

| Counter | Single slot | Four slots |
|---|---:|---:|
| Raw heap upload entries | 17,461,938 | 17,742,639 |
| Raw entries handled by scatter | 14,678,110 (84.06%) | 16,857,863 (95.01%) |
| Scatter dispatches | 5,911 | 6,580 |
| Queue handoff groups | 5,911 | 3,108 |
| Bulk copy commands for packed chunks | 15,466 | 17,552 |
| Useful scatter payload | 42.21 GB | 51.23 GB |
| Extra packed bytes relative to useful payload | 0.96% | 0.91% |
| Scatter initialization/allocation failures | 0 | 0 |

Counters are cumulative at the last periodic report, not necessarily the exact shutdown totals. Raw entries are counted before the conventional copy planner and cannot be compared directly to emitted copy commands. Four-slot grouping used 52.8% fewer groups than dispatches in its own session.

### GPU timestamp profiling

Separate profiled runs with `LARP_CARD_TIMES=1` (not ordinary gameplay benchmarks):

| Metric | Barrier baseline | Grouped scatter |
|---|---:|---:|
| Selected timing reports | 27 | 26 |
| Represented frames | 1,730 | 1,458 |
| Mean emitted heap copy commands/frame | 5,507.4 | 465.8 |
| Mean heap transfer volume/frame | 26.84 MB | 27.96 MB |
| Mean copy lists/frame | 5.69 | 6.08 |
| Frame-weighted observed copy-wait time | 5.897 ms | 5.409 ms |
| Frame-weighted observed scatter-layer time (including barriers) | n/a | 4.163 ms |

The sampled emitted heap copy-command count is approximately 91.5% lower, but the scatter layer adds graphics-queue work. The measured copy wait decreased by only about 0.49 ms in these different sessions. This suggests that graphics-queue execution and synchronization costs are offsetting consolidation benefits; it is not a controlled attribution of the FPS difference. Timing reports retain the top 40 categories, categories can overlap, timestamp readbacks add overhead, and copy/heap intervals are filtered independently rather than matched frame by frame. The sample filters for the copy summaries differ (baseline: at least 1,000 heap copies; scatter: at least 10 MB combined copy volume). Scatter-layer time is not isolated shader instruction time.

### Standalone hardware microbenchmarks

Dedicated copy queue with synthetic disjoint aligned records, Intel Arc B570:

| Records | Ordinary copy median | Packed scatter median |
|---|---:|---:|
| 5,507 | 14.2644 ms | 4.2035 ms |
| 1,152 | 2.9270 ms | 1.0120 ms |
| 128 | 0.5139 ms | 0.2696 ms |

The original prototype passed 92 full-buffer readback comparisons across direct and dedicated-copy-queue tests. Additional tests passed six placed-buffer alias comparisons and 30 chained alias comparisons (80 scatter dispatches, 50 ordinary writes). The four-slot synthetic comparison used eight chunks of 1,152 records, 44.95 MB useful data, and reduced median queue-chain time from 8.4496 ms to 7.4217 ms (12.2%, ten measured rounds per mode). All 66 readback comparisons passed. Synthetic timings exclude CPU preparation and concurrent game rendering; alias readbacks are not proof of correctness for every typed view or workload.

## Descriptor tracking microbenchmark

Earlier retained CPU-side release test `draw::picks_tests::bench_published_spans_vs_rebuild`, 80,000 slots, 6,400 copies, 100 passes:

| Operation | Measured time per pass |
|---|---:|
| Rebuild spans | 178.23 us |
| Reuse published spans | 0.00 us (rounded below reporting precision) |
| Take/put 1,000 slots | 331.21 us |
| Update 1,000 unchanged slots | 8.52 us |

The unchanged-slot update took approximately 38.9x less time in this synthetic workload, not a gameplay FPS gain. The reported 0.00 us is not literal zero cost.

## Validation and limitations

- Tested runtime compiled in release mode with Rust 1.98.1 and MSVC/DXC. Six targeted barrier tests and four preceding presenter-window tests passed; earlier descriptor/heap-span changes remain included.
- The current baseline includes the window fix and opt-in global barrier deduplication. Heap overlap trimming, scatter execution, rejected float-phi PR #3883 and global native FP16 experiments are not included in the published baseline. The barycentric audit made no production change.
- Five targeted planner/overlap regression tests passed for the scatter execution and grouped builds. Experimental source and executables remain local; the results are documented here without enabling them in the distributed baseline.
- Periodic `larp_gpu::host` gameplay reports retain samples with at least 1,000 draws/frame and no dropped or pending host pipelines. Reported means are arithmetic means of samples, not individual-frame percentiles. FPS excludes generated frames; ranges are sample minima/maxima, not 1% lows.
- No controlled same-scene A/B, pixel-by-pixel visual comparison, full frame-time capture, measured generated FPS or fresh installation on another PC has been validated. The runtime's replacement shader binaries differ from a fresh build; the source-only fork does not promise byte-identical reproduction. The portable launcher is syntax-checked only.
- Raw logs, original game files/assets, saves, caches, executable and third-party DLLs are not published.
