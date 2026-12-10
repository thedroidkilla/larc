# LARC - Intel Arc baseline profile

Tested source baseline: `5389ba5245ab229230ae8915ca1ca0a54efd13b8` (Arc v1.3.1-rc.3 plus local fixes). The published branch carries the same runtime source changes via cherry-picks. This profile is derived from the December 10, 2026 barrier-deduplication run. Experimental heap overlap trimming and scatter execution are not included in this baseline.

## Reproduce the profile

Use a separately prepared Windows runtime containing a build of this source, the built shader-replace directory, and legally obtained compatible runtime dependencies. The original game, saves, pipeline/shader cache, third-party DLLs and executable are **not** distributed here.

```powershell
.\run-baseline.ps1 -RuntimeDir 'C:\LARC\runtime' -GameExe 'C:\Games\YourGame\game.exe' -ConfigureOnly
.\run-baseline.ps1 -RuntimeDir 'C:\LARC\runtime' -GameExe 'C:\Games\YourGame\game.exe'
```

The launcher uses Series S and the baseline `-- -skipToIIS` argument. It defaults the data and cache directories to `data` and `cache` inside the supplied runtime; override with `-DataDir` and `-CacheDir`. Use an isolated copy of your own profile, never your only save. Existing different INIs are not overwritten unless you explicitly pass `-ReplaceConfig`; replaced INIs are backed up first. `-ConfigureOnly` writes the configuration without launching. The data directory must contain your own game data/save if required.

* `runtime-environment.txt`: all 23 recorded LARP launch variables; paths are portable placeholders resolved by the launcher.
* `OptiScaler.ini`: full baseline configuration; four inherited DLL paths and the log filename are rewritten to the selected runtime. No other OptiScaler values changed.
* `settings.ini`: original game-settings template (motion blur off; other values default unless overridden by environment).
* `controls.ini`, `fakenvapi.ini`: runtime configuration snapshots.
* `runtime-dependencies.txt`: observed local dependency file versions and hashes, for identification only.

## Effective configuration

The profile enables `LARP_GLOBAL_BARRIER_DEDUP=1`: remove only identical adjacent translated global barrier entries within a single group. The source defaults to disabled when the variable is absent. The validated presenter-window ownership fix is also included.

1440p output, 50% internal scale (1280x720), 60 FPS cap, FSR interface with OptiScaler's XeSS backend, sharpening 0.5, motion blur off. OptiScaler requests XeFG with three interpolated frames (4x when active); LARP's own frame generation is disabled to avoid double generation. Displayed/generated FPS is not the native FPS measured in LARP logs.

The recorded baseline was built with Rust 1.98.1, MSVC x64, Windows SDK 10.0.26100.0 DXC, `cargo +1.98.1 build --release --locked --offline -p larp`. See the repository's build instructions for prerequisites. Dependency DLL versions are observations, not redistribution rights or a guarantee that alternative versions work.

## Validation

Six targeted barrier regression tests passed, and the preceding presenter-window change passed four targeted tests. Earlier descriptor lifetime and heap-span fixes remain included. The warm-cache run initialized 94,239 pipelines with zero shader-cache misses. The tester confirmed normal visuals and input, and the game shut down normally. The fallback-to-title-window migration was not exercised in the observed run.

### Current measured performance (Intel Arc B570)

| Metric | Result |
|---|---:|
| Clean gameplay samples | 42 |
| Average native FPS | 12.83 |
| Sampled native FPS range | 10.0-25.5 |
| Average frame time | 79.77 ms |
| Sampled frame-time range | 39.2-100.1 ms |
| Average CPU preparation | 6.75 ms |
| Average reported GPU wait/time | 67.79 ms |
| Average reported GPU busy | 98.90% |
| Average draws/frame | 3,605.19 |
| Pipelines initialized | 94,239 |
| Shader cache misses (warm startup) | 0 |
| Dropped draws in included samples | 0 |
| Redundant adjacent global entries removed | 1,404,690 / 4,571,169 (30.73%) |

Driver 32.0.101.9175; Series S, 1440p output, 50% internal render scale, XeSS configured through OptiScaler. Samples include at least 1,000 draws/frame and zero dropped draws or pending host pipelines. Native FPS excludes generated frames. These are arithmetic means of periodic reports, not individual-frame statistics or 1% lows. The prior baseline was 10.71 FPS / 95.69 ms at a different average draw count; no controlled causal FPS gain has been established.

See [BENCHMARKS.md](../../BENCHMARKS.md) for the complete results, scatter research and limitations.

Portability changes to the INI paths and launcher are not a new gameplay benchmark. A fresh cache may take substantial time to populate. Do not infer performance equivalence from a configuration-only check.

Launcher validation: PowerShell syntax checked. The development PC's execution policy prevented running the script; no policy settings were changed. The launcher has not been gameplay-tested. If your policy disallows scripts, apply the provided configuration manually according to your local policy.
