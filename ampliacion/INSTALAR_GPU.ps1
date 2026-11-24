$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $projectRoot
$candidates = @((Join-Path $projectRoot '.venv/Scripts/python.exe'), (Join-Path $workspaceRoot 'Data/.venv/Scripts/python.exe'))
$pythonExe = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $pythonExe) { $pythonExe = (Get-Command python -ErrorAction Stop).Source }
$gpuFolder = Join-Path $PSScriptRoot '.gpu'
if (-not (Test-Path -LiteralPath (Join-Path $gpuFolder 'instalacion_verificada.json'))) {
    & $pythonExe -m pip install --target $gpuFolder --upgrade --no-deps 'torch==2.11.0' --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { throw 'Fallo la instalacion local de PyTorch CUDA.' }
}
& $pythonExe (Join-Path $PSScriptRoot 'verificar_gpu.py')
if ($LASTEXITCODE -ne 0) { throw 'La GPU no paso la verificacion; el entrenamiento sigue disponible con -Device cpu.' }
