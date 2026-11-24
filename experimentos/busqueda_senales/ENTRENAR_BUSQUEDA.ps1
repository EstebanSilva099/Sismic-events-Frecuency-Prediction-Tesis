param(
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')][string]$Run='senales_temporales_v1',
    [ValidateSet('cuda','cpu')][string]$Device='cuda',
    [switch]$Reanudar,
    [switch]$Integracion
)
$ErrorActionPreference='Stop'
$tesisBusqueda=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$pythonBusqueda=Join-Path $tesisBusqueda 'Data/.venv/Scripts/python.exe'
$argumentosBusqueda=@((Join-Path $PSScriptRoot 'entrenar.py'),'--run',$Run,'--device',$Device)
if ($Reanudar) { $argumentosBusqueda+='--reanudar' }
if ($Integracion) { $argumentosBusqueda+='--smoke' }
& $pythonBusqueda @argumentosBusqueda
if ($LASTEXITCODE -ne 0) { throw "Busqueda interrumpida con codigo $LASTEXITCODE" }
