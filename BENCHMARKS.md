# LARC benchmark and validation results

These are measured results from the local Intel Arc test system on December 10, 2026, not a claim of an overall improvement over official LarpCity. Source baseline: [b77456b](https://github.com/thedroidkilla/larc/commit/b77456b9f087915217b298851e52e0c279634bed).

## Test conditions

- GPU: Intel Arc B570, driver 32.0.101.9175, 10,146 MB reported dedicated memory; 9,377 MB process GPU budget during the hardware regression test.
- Series S console target; 2560 x 1440 output, 0.5 render scale (1280 x 720), 60 FPS cap, motion blur off.
- FSR interface with OptiScaler configured for XeSS and XeFG (3 interpolated frames, 4x when active). LARP's own frame generation disabled. Actual generated/displayed FPS was not measured.
- Isolated warm cache and original save copy. Gameplay scenes and workloads were not identical between runs.
- See [the baseline profile](docs/arc-baseline/README.md) for all settings and dependency details.

## Native gameplay performance

| Metric | Current baseline (34 samples) | Prior command-retention build (54 samples) |
|---|---:|---:|
| Average native FPS | 10.71 | 11.36 |
| Sampled FPS range | 8.3-18.3 | 8.7-27.4 |
| Average frame time | 95.69 ms | 91.55 ms |
| Sampled frame-time range | 54.7-120.2 ms | 36.5-114.4 ms |
| Average CPU preparation time | 7.93 ms | 6.70 ms |
| Average GPU time | 82.15 ms | 79.36 ms |
| Average reported GPU busy | 99.35% | 99.50% |
| Average draws per frame | 4,600.24 | 4,064.67 |
| Dropped draws per frame in included samples | 0 | 0 |

Current build: b77456b, including descriptor lifetime fixes, retention diagnostics and PRs #4178/#4726. Prior build: 6525ff9 (command-retention diagnostics). Both are local LARC builds; neither is an unmodified official LarpCity control.

Method: parse periodic `larp_gpu::host` reports and retain samples with at least 1,000 draws/frame, zero dropped draws and zero pending host pipelines. Means are arithmetic means of the reported samples, not individual-frame percentiles; the ranges are minima/maxima of those reports, not 1% lows. FPS excludes generated frames. These selected samples do not describe every frame or startup stutter.

The current run had about 13.2% more draws per frame on average. GPU busy was near saturation in both runs. The comparison is observational and does **not** establish a gameplay FPS improvement or regression caused by the changes.

## Warm-cache initialization

| Metric | Current baseline |
|---|---:|
| Pipelines initialized | 94,231 |
| Loaded with existing blob | 6,906 |
| Skipped with existing blob | 87,325 |
| Created without blob | 0 |
| Shader cache hits | 19,379 |
| Shader cache misses | 0 |

The title was released to input after warmup and the game exited normally. The user reported unchanged visuals. These results apply to the recovered local cache, not a fresh installation; no game-derived caches are distributed.

## Descriptor tracking microbenchmark

Release-mode test `draw::picks_tests::bench_published_spans_vs_rebuild`, 80,000 slots, 6,400 copies, 100 passes:

| Operation | Measured time per pass |
|---|---:|
| Rebuild spans | 178.23 us |
| Reuse published spans | 0.00 us (rounded below reporting precision) |
| Take/put 1,000 slots | 331.21 us |
| Update 1,000 unchanged slots | 8.52 us |

The unchanged-slot update took approximately 38.9x less time in this synthetic workload (331.21 / 8.52). The reported 0.00 us is not literal zero cost. These timings are CPU-side microbenchmark results, not gameplay speedups.

## Regression validation and limitations

- Release build succeeded using Rust 1.98.1 and the Windows MSVC/DXC toolchain.
- Nine targeted regression tests passed, including descriptor retirement on the physical Intel Arc B570; the separately invoked microbenchmark also passed.
- No visual regression was reported by the tester in this run; no pixel-by-pixel image comparison was conducted.
- Rejected float-phi PR #3883 and global native FP16 experiments are not part of this baseline. The barycentric audit made no production changes.
- No controlled same-scene comparison against official LarpCity, full frame-time capture, 1% lows or measured generated FPS is available.
- A clean download/build on another PC has not been validated. The tested runtime's replacement shader binaries differ from a fresh build; the source-only fork does not promise byte-identical runtime reproduction. The portable launcher has passed syntax validation only.

Measurements are transcribed from the local gameplay diagnostic and test logs; the raw logs, original game material, caches and personal saves are not published.
