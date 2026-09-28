# Método y decisiones defendibles en la tesis

## Qué representa una observación

Una observación es una ventana temporal de señales continuas de una estación. Contiene las tres componentes en el orden BHE, BHN, BHZ y tres variables objetivo: el número de terremotos registrados dentro del área y umbral de magnitud establecidos, en diferentes futuros. Las etiquetas describen eventos del catálogo, no necesariamente señales que puedan verse con claridad en esta estación.

En esta implementación, **frecuencia de eventos significa conteo**, sin dividir por horas. La frecuencia de muestreo, 40 Hz, describe cómo se registró la señal y no la ocurrencia de terremotos.

Las señales continuas contienen periodos con y sin sismos. Los recortes por evento ya están condicionados por un terremoto conocido y no proporcionan por sí mismos una población continua sin sesgo de selección. El catálogo contiene entidades de eventos; las fases son observaciones de llegada, posiblemente muchas por evento. Contar trazas o fases como terremotos inflaría las etiquetas.

## Configuración y ámbito geográfico

Se utiliza una caja de latitud [32, 37] y longitud [−121, −114], con bordes inclusivos, y magnitud preferida ≥ 1.0. Esta caja contiene la estación y un área amplia del sur de California; es sencilla de auditar y compatible con la procedencia del archivo. No pretende definir toda la región SCSN ni una zona tectónica homogénea. Parte de la caja puede tener distinta capacidad de detección.

M ≥ 1.0 es un umbral operativo provisional para probar etiquetas con variación. **No es una magnitud de completitud estimada.** También pueden existir distintos tipos de magnitud preferida; `magnitude_type` se conserva y no se homogeneizan escalas. Antes del estudio definitivo habrá que evaluar completitud por región y periodo y decidir si se restringen los tipos de magnitud.

## Muestras e intervalos

Cada entrada es `[s, t)`, con `t = s + 60 s`; el desplazamiento también es de 60 s. A 40 Hz, cada componente debe tener exactamente 60 × 40 = 2.400 muestras. En vez de usar un recorte con final inclusivo que podría producir 2.401, el código usa índices enteros y comprueba pertenencia al intervalo.

Los bordes se fijan en minutos UTC. El reloj de muestreo tiene fase común de 19,5 ms respecto de esos bordes: se conservan sus tiempos originales. Para la primera ventana, las muestras se extienden de 00:00:00.019500 a 00:00:59.994500. La primera etiqueta empieza a las 00:01:00, aunque no exista una muestra exactamente en ese instante.

Se acepta una ventana sólo si todas las componentes solicitadas tienen la misma frecuencia, coinciden en la fase de muestreo y están completas. Se rechazan huecos, solapamientos, componentes faltantes, valores no finitos, máscaras y cantidades no enteras de muestras. La tolerancia para comparar relojes es 0,0001 muestra: a 40 Hz son 2,5 microsegundos, exclusivamente para comparación numérica, sin interpolación. La pertenencia final de las muestras se valida por sus tiempos.

Los duplicados exactos de trazas se detectan por ID, inicio, frecuencia, longitud y contenido y se excluyen una sola vez, dejando constancia. Otros solapamientos provocan descarte. Los archivos contiguos se pueden concatenar lógicamente para una ventana que cruce medianoche; la prueba sintética comprueba el caso con ambos archivos y el caso con el segundo ausente. Una ventana que sobrepase el periodo configurado se registra como descartada. En el piloto, al usar minutos exactos dentro de un día, no hizo falta descargar un segundo día de señales.

## Transformaciones y fuga de información

El procesamiento inicial consiste en validar, organizar, segmentar y etiquetar; no exige modificar las amplitudes. Se conservan `int32` y cuentas digitales. No se eliminó tendencia ni media, no se filtró, normalizó, remuestreó o deconvolucionó la respuesta. Esto permite comprobar igualdad exacta contra el original.

StationXML contiene una respuesta para la época, pero disponer de ella no significa haber convertido las muestras a velocidad física. Esa operación requeriría definir banda útil, prefiltrado, estabilización y tratamiento de bordes, además de verificar orientación y unidades. El azimut 180° de BHN se documenta, sin invertir ni rotar la componente.

Cualquier transformación futura de una entrada debe depender únicamente de muestras anteriores a su cierre. No se permite filtrar el registro diario completo de forma bidireccional y luego recortar ventanas, porque la salida cerca del cierre podría depender de muestras posteriores. Si se filtra dentro de cada ventana hay que tratar y documentar los transitorios. Para diezmar se requiere un filtro antialias previo; el contexto del filtro debe permanecer dentro de lo permitido. La normalización aprendida se ajustará sólo con entrenamiento.

La envolvente mín./máx. por segundo de la gráfica diaria sólo reduce el número de puntos dibujados. No cambia los datos de entrada. Las gráficas de ventanas muestran todas sus muestras.

## Catálogo y conteos

Se usa la hora UTC del origen preferido y la magnitud preferida. Si no se declara preferencia, se usa el primer origen/magnitud disponible; los XML originales permiten auditar esa decisión. Registros sin datos necesarios se separan en la auditoría. Se cuenta cada `event_id` una sola vez; versiones contradictorias del mismo identificador detienen el procesamiento.

Primero se filtra por `event_type = earthquake`, después por magnitud, región y periodo consultado. Los 104 registros del piloto son únicos y utilizables: se excluyeron 12 de otros tipos, 52 por magnitud inferior y 5 fuera de región. Quedaron 35 terremotos. Estos motivos son mutuamente excluyentes según ese orden; un evento excluido por tipo no vuelve a contarse como excluido por magnitud.

Para un cierre `t`, se calculan:

```text
n_1h  = cantidad de IDs únicos con t <= origen < t + 1 hora
n_6h  = cantidad de IDs únicos con t <= origen < t + 6 horas
n_24h = cantidad de IDs únicos con t <= origen < t + 24 horas
```

Los horizontes son acumulativos, por lo que las etiquetas completas cumplen `n_1h <= n_6h <= n_24h`. El cálculo usa búsqueda binaria sobre horas ordenadas. La validación vuelve a calcular todos los conteos mediante predicados temporales directos. Las pruebas colocan eventos exactamente en cada borde, incluido un instante inmediatamente anterior.

## Cobertura frente a completitud sísmica

La entrada más tardía termina el 2019-03-05 a las 00:00 UTC. Para su etiqueta de 24 h se necesita catálogo hasta el 2019-03-06 a las 00:00 UTC, fin excluido. Las dos consultas diarias cubren ese intervalo. La respuesta completa a una consulta acotada respalda cobertura de recuperación; el último evento, por sí solo, no dice dónde termina esa cobertura.

`valid_1h`, `valid_6h` y `valid_24h` indican que la unión de intervalos consultados y finalizados cubre el horizonte completo. Si falta cobertura, el conteo se guarda vacío (`NA` al leer con pandas `Int64`), no como cero. Un cero válido significa que la consulta cubre el intervalo y no hay terremotos que cumplan los filtros.

Esto no certifica completitud de detección. Además, este catálogo retrospectivo puede incorporar revisiones posteriores; no se ha reconstruido lo que se sabía en tiempo real en 2019. El piloto evita usar muestras futuras en las entradas, pero no evalúa retrasos de publicación o revisión del catálogo. Un futuro estudio operacional necesitará modelar esos retrasos y cobertura reciente.

## Diccionario de la tabla

| Columnas | Significado |
|---|---|
| `window_id` | Identificador estable de la candidata temporal; puede saltar si hay descartes |
| `network`, `station`, `location`, `channels` | Identificadores SEED; canales como lista JSON ordenada |
| `start_utc`, `end_exclusive_utc` | Bordes UTC de la entrada, fin excluido |
| `first_sample_utc`, `last_sample_utc`, `sample_offset_seconds` | Tiempos reales de las muestras y fase respecto del borde |
| `sampling_rate_hz` | Muestras por segundo leídas del archivo |
| `n_samples_per_component`, `n_components` | Dimensiones de cada entrada |
| `samples_path`, `sample_index` | Ruta desde la ra?z del repositorio e índice de la primera dimensión de NumPy |
| `quality_status` | `completa_alineada`; no certifica ausencia de ruido/saturación |
| `units` | `digital counts` |
| `region`, `minimum_magnitude`, `event_type` | Definición explícita de la población etiquetada |
| `n_1h`, `n_6h`, `n_24h` | Conteos acumulativos, enteros anulables |
| `valid_*`, `label_status_*` | Cobertura completa o incompleta para cada etiqueta |
| `original_waveform_files`, `stationxml_file`, `catalog_files` | Procedencia; listas como JSON dentro del CSV |

`muestras.npy[i, c, k]` identifica ventana, canal y muestra. Los hashes originales, URL, fecha de recuperación, ETag, tamaños y estados HTTP se guardan por separado para no duplicar todos los metadatos en cada fila. `configuracion_utilizada.json` congela los parámetros de cada ejecución.

## Separación cronológica posterior

Cuando exista un periodo suficiente, se elegirán dos fronteras cronológicas para crear bloques de entrenamiento, validación y prueba. Para un bloque `[A, B)`, se conservará una ventana sólo si:

```text
inicio >= A
fin + horizonte_máximo <= B
```

Con horizonte máximo de 24 h, las entradas cuyo cierre esté en las últimas 24 h de un bloque anterior se eliminan de ese bloque. Una igualdad en B es admisible porque el extremo derecho de la etiqueta es exclusivo. Esta regla evita que entradas o intervalos de etiquetado crucen fronteras, incluso con ventanas solapadas. Si un futuro filtro usa contexto adicional, ese contexto también deberá quedar dentro del bloque.

No se debe dividir aleatoriamente: las etiquetas de ventanas vecinas comparten eventos futuros y producirían una evaluación demasiado optimista. Tampoco se suman todas las etiquetas para estimar el total de sismos únicos. El piloto actual sólo demuestra el procedimiento y no tiene duración suficiente para tres particiones útiles.
