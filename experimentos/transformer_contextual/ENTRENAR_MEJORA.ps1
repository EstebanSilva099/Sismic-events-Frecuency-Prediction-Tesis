param(
    [string]$Run = 'contexto_v1',
    [ValidateSet('cpu','cuda','auto')][string]$Device = 'cpu',
    [string]$Config = '',
    [switch]$Reanudar,
    [switch]$Integracion
)
$ErrorActionPreference = 'Stop'
$tesisRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$pythonMejora = Join-Path $tesisRoot 'Data/.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonMejora)) { throw 'No se encontro Data/.venv/Scripts/python.exe' }
$argumentosMejora = @((Join-Path $PSScriptRoot 'entrenar.py'), '--run', $Run, '--device', $Device)
if ($Config) { $argumentosMejora += @('--config', (Join-Path $PSScriptRoot $Config)) }
if ($Reanudar) { $argumentosMejora += '--reanudar' }
if ($Integracion) { $argumentosMejora += '--smoke' }
& $pythonMejora @argumentosMejora
if ($LASTEXITCODE -ne 0) { throw "Entrenamiento termino con codigo $LASTEXITCODE" }
