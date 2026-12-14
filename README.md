# Pronóstico de conteos sísmicos desde señales continuas

Repositorio reproducible del manuscrito *Self-Supervised Learning and Transformer Architectures for Seismic Event-Count Forecasting from Raw Waveform Windows*. La comparación experimental es entre el **Transformer compacto con preentrenamiento autosupervisado** y el **LSTM comparable**. Ambos reciben la misma ventana de 60 segundos de CI.GSC y estiman conteos regionales a 1, 6 y 24 horas.

## Comprobar el paper sin descargar señales

Desde la raíz del repositorio, con Python 3.12:

~~~powershell
py -3.12 -m venv .venv
$pythonTesis = './.venv/Scripts/python.exe'
& $pythonTesis -m pip install -r requirements-entrenamiento.txt
& $pythonTesis paper/verificar.py
& $pythonTesis paper/figuras.py
~~~

En Linux/macOS, usar `python3.12 -m venv .venv` y `.venv/bin/python`. El verificador recalcula las tablas desde las predicciones y los conteos archivados y comprueba los pesos por SHA-256. Con `paper/verificar.py --manuscrito RUTA_A_MAIN_TEX` también se coteja la versión exacta del LaTeX local. El comando de figuras genera las cinco figuras vectoriales en `resultados/paper/`, además de las tablas CSV. Las curvas muestran la predicción media de las tres semillas por origen y conservan los huecos. Las métricas se calculan sobre cada semilla antes de promediarlas.

## Del manuscrito al código

| Parte del manuscrito | Implementación |
|---|---|
| Base pública, integridad de muestras, catálogo, metadatos y etiquetas futuras `[t,t+h)` | `ampliacion/preparar_datos.py`, `ampliacion/src/{adquisicion,construccion}.py`, `src/sismos/procesamiento.py`, `paper/auditar_bases.py` |
| Folds D1–D3, purga de 24 h y mallas de 5 min para entrenamiento y 10 min para evaluación | `ampliacion/configuracion/datos_2019q1.json`, `ampliacion/src/protocolo.py` |
| Remuestreo polifásico de 40 a 100 Hz y estandarización por canal y ventana | `transformer/src/datos.py`, `ampliacion/src/almacen.py` |
| Tokenización convolucional, convolución posicional, atención, máscara, cuantizador y pérdida contrastiva | `transformer/src/modelo.py` |
| Cabezal Softplus, pérdida Poisson, AdamW, parada temprana y selección por MAE de validación | `transformer/src/modelo.py`, `ampliacion/src/{ajuste,experimento}.py`, `ampliacion/configuracion/entrenamiento_completo.json` |
| LSTM comparable de 16 unidades y parches de un segundo de 300 valores | `modelos_base/src/recurrentes.py`, `ampliacion/src/ajuste.py` |
| Test enero 2025 con 4.166 orígenes comunes, congelación e inferencia sin ajuste | `ampliacion/configuracion/datos_test_202501.json`, `paper/inferir_2025.py`, `evidencia/registro_test.json` |
| MAE por fold, MAE/RMSE/sesgo/desviancia de Poisson/R² y bootstrap circular pareado de 2 y 3 días | `ampliacion/src/evaluacion.py`, `paper/verificar.py` |
| Workflow, cronología, entrenamiento, pronósticos y comparación de errores | `paper/figuras.py` |
| Parámetros activos y costo de inferencia con 10 calentamientos y 50 repeticiones | `paper/benchmark.py`, `evidencia/historias_y_benchmark.json` |

## Rehacer los datos, el entrenamiento y la inferencia

Para reconstruir la base 2019 y entrenar con las tres semillas y tres folds:

~~~powershell
& $pythonTesis ampliacion/preparar_datos.py
& $pythonTesis ampliacion/entrenar.py --config ampliacion/configuracion/entrenamiento_completo.json --run reproduccion_paper
& $pythonTesis ampliacion/analisis/revisar_distribucion.py --run transformer/resultados/ampliados/reproduccion_paper
& $pythonTesis ampliacion/analisis/verificar_entrega.py --run transformer/resultados/ampliados/reproduccion_paper
& $pythonTesis ampliacion/congelar.py --run transformer/resultados/ampliados/reproduccion_paper
~~~

`revisar_distribucion.py` genera `graficas/distribucion_train_validacion.png` con las etiquetas de entrenamiento y validación. `verificar_entrega.py` comprueba esa gráfica junto con los demás artefactos de la corrida.

Para reconstruir la base 2025 y repetir el test con los **pesos históricos incluidos**:

~~~powershell
& $pythonTesis ampliacion/preparar_datos.py --config ampliacion/configuracion/datos_test_202501.json
& $pythonTesis paper/auditar_bases.py
& $pythonTesis paper/inferir_2025.py
~~~

Si ya existe una base procesada compatible, indicar `--dataset RUTA_A_LA_BASE`. La opción `--muestra` verifica 32 orígenes como prueba técnica. Para evaluar una reproducción desde cero, indicar `--run transformer/resultados/ampliados/reproduccion_paper --salida resultados/test_reentrenado`. El mes de 2025 ya fue examinado. Cualquier selección nueva de modelos requiere otro período reservado.

La descarga de MiniSEED, StationXML y QuakeML requiere conexión a SCEDC y varios GB de espacio. La disponibilidad de la fuente y las revisiones del catálogo pueden cambiar entre descargas. El modo con pesos históricos coteja IDs, horas y etiquetas archivadas antes de medir la paridad de inferencia. El entrenamiento de referencia se ejecutó con PyTorch 2.11.0 + CUDA 12.8 en una RTX 3050 Laptop. La instalación de comprobación usa PyTorch 2.14.1. Los pesos reentrenados y tiempos pueden variar según el entorno. Ejecutar `paper/benchmark.py --device auto` para medir en tu equipo. Con `--dataset RUTA_A_LA_BASE_2019` también se verifica la ventana original del benchmark.

## Evidencia y pruebas

`evidencia/` contiene los 18 checkpoints de D3 con sus hashes, las predicciones alineadas de los tres folds y el test, el ejemplo de señal del workflow, las series de entrenamiento y de latencias y el registro previo al test. Los NPZ son arrays numéricos y cadenas. `referencia_paper.json` fija las cifras y el SHA-256 del manuscrito. `fuentes_sha256.json` conserva las identidades de los archivos de origen. Las descargas, las nuevas corridas y las figuras regeneradas quedan fuera de Git.

~~~powershell
& $pythonTesis -m unittest discover -s tests
& $pythonTesis -m unittest discover -s ampliacion/tests
& $pythonTesis -m unittest discover -s transformer/tests
~~~

Fuentes científicas: [SCEDC](https://doi.org/10.7909/C3WD3xH1) para señales, estación y catálogo, y [Liu et al., SeisLM (2024)](https://arxiv.org/abs/2410.15765) para la formulación contrastiva que inspira el modelo compacto.
