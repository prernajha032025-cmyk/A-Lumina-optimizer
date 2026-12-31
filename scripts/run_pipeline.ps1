# Run A-Lumina from the repository root on Windows.
param(
    [switch]$Install,
    [switch]$Smoke,
    [switch]$CpuFull,
    [switch]$GpuFull,
    [string]$Seeds
)

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$argsList = @("$Root\scripts\run_pipeline.py")
if ($Install) { $argsList += "--install" }
if ($Smoke) { $argsList += "--smoke" }
if ($CpuFull) { $argsList += "--cpu-full" }
if ($GpuFull) { $argsList += "--gpu-full" }
if ($Seeds) { $argsList += @("--seeds", $Seeds) }

python @argsList
exit $LASTEXITCODE
