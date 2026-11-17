# Compatibility entry point. Shared setup owns dependency/device policy.
[CmdletBinding(PositionalBinding=$false)]
param(
    [string]$Prefix,
    [string]$CondaPython,
    [switch]$CheckOnly,
    [switch]$BuildNative,
    [ValidateSet('auto','cpu','cuda')][string]$Device = 'auto',
    [switch]$SkipNative,
    [switch]$DryRun,
    [switch]$Headless
)
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') { throw 'Use setup.py or the shell wrapper on Linux/macOS.' }
if ($BuildNative -and $SkipNative) { throw 'Choose BuildNative or SkipNative, not both.' }
$Bootstrap = if ($CondaPython) { $CondaPython } else { 'python' }
$SetupArguments = @('-B', (Join-Path $PSScriptRoot 'setup.py'), '--device', $Device)
if ($Prefix) { $SetupArguments += @('--prefix', $Prefix) }
if ($CheckOnly) { $SetupArguments += '--check-only' }
if ($SkipNative) { $SetupArguments += '--skip-native' }
if ($DryRun) { $SetupArguments += '--dry-run' }
if ($Headless) { $SetupArguments += '--headless' }
# Native accelerators build by default; BuildNative preserves old calls.
& $Bootstrap @SetupArguments
exit $LASTEXITCODE
