"""Prepara una entrega de codigo, configuracion y dependencias para GitHub."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CODE_ROOTS = {'src', 'tests', 'scripts', 'configuracion', 'ampliacion',
              'modelos_base', 'transformer', 'experimentos'}
SKIP_DIRS = {'datos', 'resultados', 'docs', 'promts', 'manuscrito', 'presentacion',
             'artefactos', 'evidencia_externa', 'tmp', '.git', '.gpu', '.deps',
             '.official', '__pycache__', '.pytest_cache', 'node_modules',
             '.cache_encoder', '.cache_encoders', 'build', 'dist', 'venv'}
OMIT_FILES = {'scripts/verificar_resultados_publicados.py',
              'modelos_base/scripts/revisar_papers.py',
              'modelos_base/requirements-literatura.txt',
              'configuracion/tesis.json', 'configuracion/estado_tesis.json',
              'experimentos/transformer_contextual/perfil_dispositivo.json'}
ROOT_FILES = {'requirements.txt', 'requirements-entrenamiento.txt',
              '.gitattributes', 'LICENSE', 'LICENSE.txt', 'NOTICE'}
SECRET_PATTERNS = [
    re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    re.compile(r'\bgh[pousr]_[A-Za-z0-9]{30,}\b'),
    re.compile(r'\bgithub_pat_[A-Za-z0-9_]{40,}\b'),
    re.compile(r'\bhf_[A-Za-z0-9]{30,}\b'),
    re.compile(r'\bAKIA[0-9A-Z]{16}\b'),
]

GITIGNORE = '''# Datos, modelos y salidas generadas
**/datos/
**/resultados/
**/artefactos/
**/evidencia_externa/
**/.cache*/
**/.matplotlib*/
*.npy
*.npz
*.mseed
*.miniseed
*.safetensors
*.ckpt
*.pt
*.pth
*.joblib
*.pkl
*.pickle
*.whl

# Informes, manuscritos, presentaciones y exportaciones
**/docs/
**/promts/
**/manuscrito/
**/presentacion/
*.pdf
*.docx
*.pptx
*.xlsx
*.png
*.jpg
*.jpeg
*.svg
*.html
*.tex
*.bib
*.csv
*.zip
*.log

# Entornos, caches y configuracion local
.venv/
.venv-*/
venv/
.gpu/
.deps/
.official/
__pycache__/
*.py[cod]
.pytest_cache/
*.egg-info/
build/
dist/
tmp/
.env
.env.*
!.env.example
*.pem
*.key
*.part
.vscode/
.idea/
.DS_Store
Thumbs.db
'''

README = '''# Pronostico de conteos sismicos

Codigo de preparacion de senales SCEDC, modelos base, Transformer compacto,
aprendizaje autosupervisado y experimentos de transferencia SeisLM.
Esta carpeta contiene implementacion, pruebas, configuraciones y dependencias.

## Instalacion

Ejecutar desde esta carpeta con Python 3.12:

```powershell
py -3.12 -m venv .venv
& './.venv/Scripts/python.exe' -m pip install -r requirements-entrenamiento.txt
& './.venv/Scripts/python.exe' scripts/comprobar_proyecto.py
```

En Linux/macOS usar `python3.12 -m venv .venv` y `.venv/bin/python`.
Las pruebas sinteticas no descargan datos ni ejecutan el test sismologico.

## Datos y entrenamiento

```powershell
& './.venv/Scripts/python.exe' ampliacion/preparar_datos.py
& './.venv/Scripts/python.exe' ampliacion/entrenar.py --config ampliacion/configuracion/entrenamiento_completo.json --run nueva_corrida
```

La preparacion de datos requiere internet y espacio para varios GB. Para una
prueba tecnica del entrenamiento usar `entrenamiento_rapido.json`; no equivale
al presupuesto completo. Para reanudar una corrida compatible agregar `--reanudar`.
Los datos y salidas se generan localmente y quedan excluidos mediante `.gitignore`.
Los originales SCEDC y los checkpoints historicos no se distribuyen.

## Estructura

- `src/sismos/`, `scripts/` y `tests/`: adquisicion, procesamiento y comprobaciones.
- `configuracion/pilotos/`: configuraciones del piloto.
- `modelos_base/`: referencias y pruebas.
- `transformer/`: encoder compacto, preentrenamiento y prediccion.
- `ampliacion/`: datos de 90 dias, particiones y entrenamiento completo.
- `experimentos/`: contexto temporal, fusion, transferencia y evaluaciones.

Los archivos `PROTOCOLO*.md` definen experimentos y algunos se verifican por hash
durante la ejecucion. Son entradas del procedimiento, no informes de resultados.
Los modulos `informes*.py` forman parte del pipeline y generan salidas despues
de ejecutar; no se incluyen esas salidas. Los comandos Python de esta guia son
la entrada portable; algunos lanzadores PowerShell historicos conservan rutas
del equipo original.

## Transferencia opcional

`experimentos/seislm_transferencia/preparar_artefactos.py` descarga el bundle y
wheel publicos con revision y hashes registrados. SeisLM requiere un entorno
compatible propio; en Python 3.12 el wheel utilizado requiere NumPy menor que 2.
Los archivos descargados, las dependencias externas y los pesos se mantienen locales.
Los scripts de evaluacion historica requieren reconstruir sus corridas previas y
recuperar los checkpoints coincidentes; el codigo solo no contiene esos binarios.

## Preparar otra copia para GitHub

```powershell
python scripts/preparar_github.py --comprobar
python scripts/preparar_github.py --destino ../otra_entrega/tesis-sismos-piloto
```

La exportacion selecciona codigo y configuraciones sin informes, documentos,
presentaciones, resultados, datos, pesos ni entornos. El destino debe estar vacio.
No modifica el repositorio remoto ni agrega archivos generados al paquete.

Datos: SCEDC (2013), https://doi.org/10.7909/C3WD3xH1.
SeisLM: Liu et al. (2024), https://arxiv.org/abs/2410.15765.
Las dependencias y modelos externos conservan sus respectivas licencias.
'''


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def selected_files():
    files = []
    for name in ROOT_FILES:
        if (ROOT/name).is_file():
            files.append(name)
    for category in sorted(CODE_ROOTS):
        start = ROOT/category
        if not start.is_dir():
            continue
        for base, dirs, names in os.walk(start):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith('.venv')]
            for name in names:
                path = Path(base)/name
                relative = path.relative_to(ROOT)
                if relative.as_posix() in OMIT_FILES:
                    continue
                is_code = path.suffix in {'.py', '.ps1'}
                is_requirements = name.startswith('requirements') and path.suffix == '.txt'
                is_config = path.suffix == '.json' and (
                    'configuracion' in relative.parts or
                    name in {'configuracion.json', 'configuracion_gpu.json', 'datos_test_202501.json'})
                is_protocol = name.startswith('PROTOCOLO') and path.suffix == '.md'
                if is_code or is_requirements or is_config or is_protocol:
                    files.append(relative.as_posix())
    return sorted(set(files))


def inspect(files):
    records = []
    for name in files:
        path = ROOT/name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError('Ruta no publicable: '+name)
        size = path.stat().st_size
        if size > 2_000_000:
            raise ValueError('Archivo de codigo/configuracion mayor de 2 MB: '+name)
        text = path.read_text(encoding='utf-8-sig')
        if any(pattern.search(text) for pattern in SECRET_PATTERNS):
            raise ValueError('Revisar posible credencial en '+name)
        records.append({'path':name, 'bytes':size, 'sha256':sha(path)})
    if not records:
        raise ValueError('No hay codigo para exportar.')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comprobar', action='store_true')
    parser.add_argument('--destino', type=Path,
                        default=ROOT.parent/'Entrega_GitHub_20261120/tesis-sismos-piloto')
    args = parser.parse_args()
    records = inspect(selected_files())
    generated = {'README.md':README, '.gitignore':GITIGNORE}
    total = sum(item['bytes'] for item in records) + sum(len(v.encode('utf-8')) for v in generated.values())
    report = {'passed':True, 'profile':'codigo', 'files':len(records)+len(generated),
              'total_bytes':total, 'source_file_bytes_preserved':True,
              'generated_reports_included':False, 'raw_data_or_weights_included':False}
    if args.comprobar:
        print(json.dumps(report, indent=2))
        return
    destination = args.destino.resolve()
    if (destination == ROOT.resolve() or destination.is_relative_to(ROOT.resolve())
            or ROOT.resolve().is_relative_to(destination) or destination.is_symlink()):
        raise ValueError('El destino debe ser una carpeta independiente del proyecto.')
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('El destino ya contiene archivos; no se sobrescribe ni borra.')
    archive = destination.parent/(destination.name+'_github.zip')
    if archive.exists():
        raise ValueError('El ZIP ya existe; no se sobrescribe.')
    destination.mkdir(parents=True, exist_ok=True)
    for item in records:
        target = destination/item['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/item['path'], target)
        if sha(target) != item['sha256']:
            raise ValueError('Copia distinta: '+item['path'])
    for name, text in generated.items():
        (destination/name).write_text(text, encoding='utf-8', newline='\n')
    members = [item['path'] for item in records] + list(generated)
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in sorted(members):
            bundle.write(destination/name, destination.name+'/'+name)
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError('Error de integridad ZIP.')
        for name in members:
            if hashlib.sha256(bundle.read(destination.name+'/'+name)).hexdigest() != sha(destination/name):
                raise ValueError('Bytes distintos dentro del ZIP: '+name)
    report.update(destination=str(destination), archive=str(archive), archive_bytes=archive.stat().st_size)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
