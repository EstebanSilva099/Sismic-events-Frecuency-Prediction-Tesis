param(
    [ValidateSet('rapido','completo','integracion','preparar','resumen','congelar','test','pruebas')]
    [string]$Modo = 'rapido',
    [string]$Run = '',
    [ValidateSet('auto','cpu','cuda')][string]$Device = 'auto',
    [switch]$Reanudar
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $projectRoot
$candidates = @(
    (Join-Path $projectRoot '.venv/Scripts/python.exe'),
    (Join-Path $workspaceRoot 'Data/.venv/Scripts/python.exe')
)
$pythonExe = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $pythonExe) { $pythonExe = (Get-Command python -ErrorAction Stop).Source }
if ($Run -and $Run -notmatch '^[a-zA-Z0-9_-]+$') { throw 'Run debe contener solo letras, numeros, guiones o guiones bajos.' }
if ($Modo -eq 'preparar') {
    & $pythonExe (Join-Path $PSScriptRoot 'preparar_datos.py')
} elseif ($Modo -eq 'pruebas') {
    & $pythonExe -m unittest discover -s (Join-Path $PSScriptRoot 'tests') -v
} elseif ($Modo -in @('resumen','congelar','test')) {
    if (-not $Run) { throw 'Indica -Run con el nombre de la ejecucion.' }
    $runFolder = Join-Path $projectRoot "transformer/resultados/ampliados/$Run"
    $entry = @{ resumen='resumir.py'; congelar='congelar.py'; test='evaluar_test.py' }[$Modo]
    $arguments = @((Join-Path $PSScriptRoot $entry), '--run', $runFolder)
    if ($Modo -eq 'test') { $arguments += @('--device',$Device) }
    & $pythonExe @arguments
} else {
    $preset = if ($Modo -eq 'completo') { 'entrenamiento_completo.json' } else { 'entrenamiento_rapido.json' }
    $arguments = @((Join-Path $PSScriptRoot 'entrenar.py'), '--config',
                  (Join-Path $PSScriptRoot "configuracion/$preset"), '--device', $Device)
    if ($Run) { $arguments += @('--run',$Run) }
    if ($Reanudar) { $arguments += '--reanudar' }
    if ($Modo -eq 'integracion') { $arguments += '--smoke' }
    & $pythonExe @arguments
    if ($LASTEXITCODE -eq 0 -and $Run) {
        $runFolder = Join-Path $projectRoot "transformer/resultados/ampliados/$Run"
        & $pythonExe (Join-Path $PSScriptRoot 'analisis/revisar_distribucion.py') --run $runFolder
    }
}
if ($LASTEXITCODE -ne 0) { throw "El proceso termino con codigo $LASTEXITCODE. Revisa el error anterior." }
