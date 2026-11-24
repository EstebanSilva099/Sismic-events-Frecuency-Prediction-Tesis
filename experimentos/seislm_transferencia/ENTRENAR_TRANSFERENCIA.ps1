param(
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,80}$')]
    [string]$Run = 'transferencia_v1',
    [switch]$Reanudar,
    [switch]$Integracion
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$projectPath = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$workspacePath = Split-Path $projectPath -Parent
$pythonPath = Join-Path $workspacePath 'Data/.venv/Scripts/python.exe'
$entryPath = Join-Path $PSScriptRoot 'entrenar.py'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'No se encuentra el Python del proyecto.' }
$executionArguments = @($entryPath, '--run', $Run)
if ($Reanudar) { $executionArguments += '--reanudar' }
if ($Integracion) { $executionArguments += '--integracion' }
& $pythonPath @executionArguments
exit $LASTEXITCODE
