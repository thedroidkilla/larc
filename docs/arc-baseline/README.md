# LARC - Intel Arc baseline profile

Source baseline: `b77456b9f087915217b298851e52e0c279634bed` (Arc v1.3.1-rc.3 plus local fixes). The configuration here is derived from the December 10, 2026 heap-spans runtime and its launch snapshots, not the rejected float-phi or global native FP16 experiments.

## Reproduce the profile

Use a separately prepared Windows runtime containing a build of this source, the built shader-replace directory, and legally obtained compatible runtime dependencies. The original game, saves, pipeline/shader cache, third-party DLLs and executable are **not** distributed here.

```powershell
.\run-baseline.ps1 -RuntimeDir 'C:\LARC\runtime' -GameExe 'C:\Games\YourGame\game.exe' -ConfigureOnly
.\run-baseline.ps1 -RuntimeDir 'C:\LARC\runtime' -GameExe 'C:\Games\YourGame\game.exe'
```

The launcher uses Series S and the baseline `-- -skipToIIS` argument. It defaults the data and cache directories to `data` and `cache` inside the supplied runtime; override with `-DataDir` and `-CacheDir`. Use an isolated copy of your own profile, never your only save. Existing different INIs are not overwritten unless you explicitly pass `-ReplaceConfig`; replaced INIs are backed up first. `-ConfigureOnly` writes the configuration without launching. The data directory must contain your own game data/save if required.

* `runtime-environment.txt`: all 22 recorded LARP launch variables; paths are portable placeholders resolved by the launcher.
* `OptiScaler.ini`: full baseline configuration; four inherited DLL paths and the log filename are rewritten to the selected runtime. No other OptiScaler values changed.
* `settings.ini`: original game-settings template (motion blur off; other values default unless overridden by environment).
* `controls.ini`, `fakenvapi.ini`: runtime configuration snapshots.
* `runtime-dependencies.txt`: observed local dependency file versions and hashes, for identification only.

## Effective configuration

1440p output, 50% internal scale (1280x720), 60 FPS cap, FSR interface with OptiScaler's XeSS backend, sharpening 0.5, motion blur off. OptiScaler requests XeFG with three interpolated frames (4x when active); LARP's own frame generation is disabled to avoid double generation. Displayed/generated FPS is not the native FPS measured in LARP logs.

The recorded baseline was built with Rust 1.98.1, MSVC x64, Windows SDK 10.0.26100.0 DXC, `cargo +1.98.1 build --release --locked --offline -p larp`. See the repository's build instructions for prerequisites. Dependency DLL versions are observations, not redistribution rights or a guarantee that alternative versions work.

## Validation

Nine targeted regression tests passed, including Intel Arc B570 descriptor retirement. In the isolated warm-cache run, 94,231 pipelines initialized, no shader-cache misses, no dropped draws during sampled gameplay, and normal shutdown. User reported unchanged visuals. Native gameplay averaged 10.71 FPS over 34 clean samples; no gameplay speedup over the earlier command-retention build was established. PR #3883 and global native FP16 were excluded. Barycentric audit did not change production source.

### Measured performance (Intel Arc B570)

| Metric | Result |
|---|---:|
| Clean gameplay samples | 34 |
| Average native FPS | 10.71 |
| Sampled native FPS range | 8.3-18.3 |
| Average frame time | 95.69 ms |
| Sampled frame-time range | 54.7-120.2 ms |
| Average CPU preparation | 7.93 ms |
| Average GPU time | 82.15 ms |
| Average reported GPU busy | 99.35% |
| Average draws/frame | 4,600.24 |
| Pipelines initialized | 94,231 |
| Shader cache misses (warm startup) | 0 |
| Dropped draws in included gameplay samples | 0 |

Driver 32.0.101.9175; Series S, 1440p output, 50% internal render scale, XeSS configured through OptiScaler. Samples include at least 1,000 draws/frame and zero dropped draws or pending host pipelines. These are native, periodic gameplay measurements, not generated FPS or 1% lows.

In the separate synthetic descriptor tracking benchmark, 1,000 unchanged-slot updates took 8.52 us/pass versus 331.21 us/pass for take/put (approximately 38.9x less time). This is not a gameplay FPS improvement.

See [BENCHMARKS.md](../../BENCHMARKS.md) for the full methodology, prior local-build comparison, hardware validation and limitations.

Portability changes to the INI paths and launcher are not a new gameplay benchmark. A fresh cache may take substantial time to populate. Do not infer performance equivalence from a configuration-only check.

Launcher validation: PowerShell syntax checked. The development PC's execution policy prevented running the script; no policy settings were changed. The launcher has not been gameplay-tested. If your policy disallows scripts, apply the provided configuration manually according to your local policy.
