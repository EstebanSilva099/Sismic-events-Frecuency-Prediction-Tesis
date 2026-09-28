# Evidencias del piloto CI.GSC

Estos archivos proceden de la ejecución documentada del piloto del 4 de marzo de 2019. Se conservan como referencia para revisar los resultados sin descargar las señales ni generar la matriz completa.

| Archivo | Qué permite revisar |
|---|---|
| [resumen.json](resumen.json) | Cantidades de ventanas y eventos; rangos de los conteos |
| [validacion.json](validacion.json) | Comprobaciones del conjunto, muestras comparadas y SHA-256 de la matriz |
| [auditoria_senales.json](auditoria_senales.json) | Canales, frecuencias, continuidad, duplicados y metadatos instrumentales |
| [auditoria_catalogo.json](auditoria_catalogo.json) | Eventos recibidos, descartados y conservados |
| [configuracion_utilizada.json](configuracion_utilizada.json) | Parámetros efectivos de la ejecución |
| [entorno.json](entorno.json) | Versiones de Python y bibliotecas |
| [verificacion_repositorio.json](verificacion_repositorio.json) | Comprobación de esta copia: 17 pruebas aprobadas y reproducción exacta de los cinco archivos procesados |
| [procedencia/fuentes.json](procedencia/fuentes.json) | Selección histórica de señales, metadatos e intervalos consultados |
| [procedencia/descargas.json](procedencia/descargas.json) | URL públicas, fechas de descarga, tamaños y hashes |

Los documentos de procedencia conservan su contenido original. Sus rutas se refieren a los archivos adquiridos bajo `datos/originales/`, que se generan al reproducir el piloto. La configuración histórica de adquisición precede a la separación de los datos procesados y no incluye `dataset_dir`; para ejecutar el código se utiliza la [configuración vigente](../../configuracion/pilotos/ci_gsc_20190304.json).

La comprobación de la copia se ejecutó con Python 3.12.6 y las dependencias ya instaladas, usando copias de los originales locales en una carpeta temporal. No se repitió la descarga de internet ni se probó una instalación nueva. La matriz, las ventanas, ambos catálogos CSV y los descartes coincidieron por SHA-256 con los archivos del proyecto de trabajo.

Una nueva ejecución escribe en `resultados/piloto_20190304/`. El catálogo publicado puede revisarse con el tiempo; por ello, los hashes documentan los archivos usados originalmente y no garantizan que una futura descarga sea idéntica.

## Registro continuo

![Registro de los tres canales](graficas/registro_diario.png)

## Ejemplos de ventanas

La figura se regeneró en inglés desde las mismas muestras del piloto, conservando las nueve trazas, sus tiempos y sus escalas.

![Ventanas reales sin filtros ni normalización](graficas/ventanas_reales.png)

## Objetivos futuros

![Conteos acumulativos en 1, 6 y 24 horas](graficas/conteos_futuros.png)

La metodología y los límites de interpretación están en [docs/metodologia.md](../../docs/metodologia.md).
