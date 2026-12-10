param(
    [Parameter(Mandatory=$true)][string]$RuntimeDir,
    [string]$GameExe,
    [string]$DataDir,
    [string]$CacheDir,
    [switch]$ConfigureOnly,
    [switch]$ReplaceConfig
)
$ErrorActionPreference = 'Stop'
$runtime = (Resolve-Path -LiteralPath $RuntimeDir).Path
if (-not $DataDir) { $DataDir = Join-Path $runtime 'data' }
if (-not $CacheDir) { $CacheDir = Join-Path $runtime 'cache' }
$DataDir = [IO.Path]::GetFullPath($DataDir)
$CacheDir = [IO.Path]::GetFullPath($CacheDir)
$exe = Join-Path $runtime 'larp.exe'
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Missing $exe" }
if (-not $ConfigureOnly) {
    if (-not $GameExe) { throw '-GameExe is required to launch' }
    $GameExe = (Resolve-Path -LiteralPath $GameExe).Path
    if (-not (Test-Path -LiteralPath $GameExe -PathType Leaf)) { throw 'GameExe must be a file' }
}
foreach ($name in @('dxgi.dll','fakenvapi.dll','libxess.dll','libxess_fg.dll','libxell.dll','amd_fidelityfx_loader_dx12.dll')) {
    if (-not (Test-Path -LiteralPath (Join-Path $runtime $name) -PathType Leaf)) { throw "Missing runtime dependency: $name" }
}
if (-not (Test-Path -LiteralPath (Join-Path $runtime 'shader-replace') -PathType Container)) { throw 'Missing shader-replace directory' }
function Expand-Profile([string]$text) {
    $text.Replace('@RUNTIME@',$runtime).Replace('@DATA@',$DataDir).Replace('@CACHE@',$CacheDir)
}
$files = @(
    @{Source='OptiScaler.ini'; Destination=(Join-Path $runtime 'OptiScaler.ini')},
    @{Source='fakenvapi.ini'; Destination=(Join-Path $runtime 'fakenvapi.ini')},
    @{Source='controls.ini'; Destination=(Join-Path $runtime 'controls.ini')},
    @{Source='settings.ini'; Destination=(Join-Path $DataDir '7952987A\settings.ini')}
)
foreach ($file in $files) {
    $file.Content = Expand-Profile ([IO.File]::ReadAllText((Join-Path $PSScriptRoot $file.Source)))
    if ((Test-Path -LiteralPath $file.Destination) -and ([IO.File]::ReadAllText($file.Destination) -cne $file.Content) -and -not $ReplaceConfig) {
        throw "Different configuration exists: $($file.Destination). Use a fresh runtime/profile or -ReplaceConfig."
    }
}
$variables = @{}
foreach ($line in (Get-Content -LiteralPath (Join-Path $PSScriptRoot 'runtime-environment.txt'))) {
    if ($line -match '^(LARP_[A-Z0-9_]+)=(.*)$') { $variables[$Matches[1]] = Expand-Profile $Matches[2] }
}
if ($variables.Count -ne 22) { throw 'Unexpected environment variable count' }
New-Item -ItemType Directory -Path $DataDir,$CacheDir -Force | Out-Null
foreach ($file in $files) {
    New-Item -ItemType Directory -Path (Split-Path -Parent $file.Destination) -Force | Out-Null
    if (Test-Path -LiteralPath $file.Destination) {
        if ([IO.File]::ReadAllText($file.Destination) -ceq $file.Content) { continue }
        Copy-Item -LiteralPath $file.Destination -Destination ($file.Destination+'.bak.'+[guid]::NewGuid().ToString('N'))
    }
    [IO.File]::WriteAllText($file.Destination,$file.Content,[Text.UTF8Encoding]::new($false))
}
$variables.GetEnumerator() | Sort-Object Name | ForEach-Object { Write-Output "$($_.Name)=$($_.Value)" }
if ($ConfigureOnly) { return }
$previous = @{}
try {
    # Remove inherited LARP settings so the recorded profile is reproducible.
    Get-ChildItem Env: | Where-Object Name -like 'LARP_*' | ForEach-Object {
        $previous[$_.Name] = $_.Value
        [Environment]::SetEnvironmentVariable($_.Name,$null,'Process')
    }
    foreach ($name in $variables.Keys) { [Environment]::SetEnvironmentVariable($name,$variables[$name],'Process') }
    Push-Location -LiteralPath $runtime
    try { & $exe run $GameExe --execute --console series-s -- -skipToIIS; if ($LASTEXITCODE -ne 0) { throw "LARP exited with code $LASTEXITCODE" } }
    finally { Pop-Location }
} finally {
    foreach ($name in $variables.Keys) { [Environment]::SetEnvironmentVariable($name,$null,'Process') }
    foreach ($name in $previous.Keys) { [Environment]::SetEnvironmentVariable($name,$previous[$name],'Process') }
}
