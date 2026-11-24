param([ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')][string]$ResidualRun = 'residual_v3')
$ErrorActionPreference = 'Stop'
$estudioRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$estudioPython = Join-Path $estudioRoot 'Data/.venv/Scripts/python.exe'
$configResidual = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'fusion_residual/configuracion.json') | ConvertFrom-Json
$ContextRun = Split-Path -Leaf $configResidual.context_run
$estadoContexto = Join-Path $PSScriptRoot "../$($configResidual.context_run)/estado.json"
while ($true) {
    $contextoActual = Get-Content -Raw -LiteralPath $estadoContexto | ConvertFrom-Json
    if ($contextoActual.status -eq 'completado') { break }
    if ($contextoActual.status -ne 'en_ejecucion') { throw "Ronda contextual: $($contextoActual.status). Revisar antes de continuar." }
    Write-Output 'Esperando la ronda contextual; test reservado.'
    Start-Sleep -Seconds 30
}
& $estudioPython (Join-Path $PSScriptRoot 'transformer_contextual/analisis/interpretar.py') --run $ContextRun
if ($LASTEXITCODE -ne 0) { throw 'No se pudo verificar e interpretar la primera ronda.' }
function Invoke-RondaResidual([string]$Nombre, [bool]$Tecnica) {
    $estadoRondaPath = Join-Path $PSScriptRoot "../transformer/resultados/residuales/$Nombre/estado.json"
    $argumentosRonda = @((Join-Path $PSScriptRoot 'fusion_residual/entrenar.py'), '--run', $Nombre)
    if (Test-Path -LiteralPath $estadoRondaPath) {
        $estadoRonda = Get-Content -Raw -LiteralPath $estadoRondaPath | ConvertFrom-Json
        if ($estadoRonda.status -eq 'completado') {
            Write-Output "Ronda ya completa, conservada: $Nombre"
            return
        }
        $argumentosRonda += '--reanudar'
    }
    if ($Tecnica) { $argumentosRonda += '--smoke' }
    & $estudioPython @argumentosRonda
    if ($LASTEXITCODE -ne 0) { throw "Fallo $Nombre; revisar estado y checkpoints antes de continuar." }
}
Invoke-RondaResidual "integracion_$ResidualRun" $true
Invoke-RondaResidual $ResidualRun $false
Write-Output 'Ambas rondas completas. Revisar resultados residuales; test no examinado.'
