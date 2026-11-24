# Pronostico de conteos sismicos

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
