# Transferencia de SeisLM para conteos futuros

Registrado el 18 de noviembre de 2026 antes del primer ajuste de esta ronda. Se conserva la evaluacion final anterior, incluso sus resultados negativos. No se modifica ni borra test_utilizado.json.

## Pregunta y entradas

Evaluar si un encoder oficial SeisLM Base preentrenado aporta informacion para conteos futuros frente al mismo encoder aleatorio congelado. El encoder compacto anterior es una referencia distinta; no se atribuiran al SSL diferencias que tambien pueden proceder de capacidad o arquitectura.

Los unicos predictores son ventanas de senales de CI.GSC. El catalogo suministra etiquetas y persistencia externa, nunca conteos historicos como entrada de la red. Se conservan region, magnitud minima, horizontes 1/6/24 h, muestreo de origenes por reloj y purga comun de 24 h. Las muestras almacenadas siguen siendo ENZ a 40 Hz. En memoria se remuestrean a 100 Hz, se ordenan ZNE y se normaliza cada componente dentro de la ventana con desviacion poblacional, conforme al contrato del modelo oficial.

## Cambio respecto a rondas previas

Antes se extrajeron embeddings de 64 valores de un prototipo pequeno y, en una ronda, medias y desviaciones horarias de esos embeddings. Ahora se usa SeisLM Base oficial de seis bloques y dimension 240, revision inmutable a9e9f79af940a3ea28a49ef9fa495ae89b48d576. La historia conserva el orden de embeddings de minutos completos en una malla de cinco minutos; no se reduce primero a estadisticas horarias.

El encoder permanece congelado en esta ronda. No se anuncia ajuste parcial de sus bloques sin haberlo ejecutado. La dependencia, pesos y preprocesamiento se registran con versiones y hashes en un entorno local aislado, sin cambiar los entornos ni checkpoints previos. Los pesos se leen en safetensors, sin deserializar un checkpoint legacy.

La inspeccion tecnica del bundle, antes de entrenar o extraer el conjunto de desarrollo, mostro dos convoluciones de stride 2, no la reduccion 100x del prototipo. Para respetar el uso de ventanas de 30 s del preentrenamiento y el limite de memoria de la GPU local, cada minuto se divide en dos mitades de 30 s. Se remuestrea y normaliza cada mitad independientemente, se promedian sus tokens de salida y se concatenan ambos embeddings de 240 valores en orden temporal: 480 valores por minuto. No se descarta ninguna muestra observada. Se usan lotes de dos mitades en la extraccion. Es una decision tecnica registrada antes de resultados, no una seleccion guiada por MAE.

El benchmark sintetico posterior, aun antes de extraer datos de desarrollo, comparo lotes de 2, 8 y 32 mitades. Se fijo el lote de 8 para la extraccion completa: aproximadamente 269 MB de memoria CUDA y 0,034 s por minuto en esa medicion, frente a 834 MB y 0,036 s con 32. La reproduccion de cada lote aprobo rtol/atol 1e-5. Este tamano sustituye el lote inicial de comprobacion; no cambia arquitectura ni presupuesto de ajuste.

Tambien antes de entrenar, la revision del preprocesamiento identifico que remuestrear conteos con offset DC y extension por ceros puede crear bordes artificiales. En esta ronda se resta la media de cada mitad observada antes del FIR, y se vuelve a normalizar despues a media cero y desviacion poblacional uno. Se verifica invariancia ante sumar una constante y que cambiar la segunda mitad no afecta la primera. Ambos brazos nuevos reciben exactamente esta transformacion. Las referencias antiguas conservan su preprocesamiento anterior; una diferencia frente a ellas no aisla solo pesos o arquitectura.

Tres candidatos: embedding del minuto actual con MLP; Transformer temporal de los ultimos 60 minutos; Transformer temporal de las ultimas seis horas. La historia se construye solo con ventanas cuyo final no supera el origen. Se incluye cobertura y mascara explicita para ventanas faltantes. Se restringen todos los entrenamientos al mismo inicio tras seis horas de archivo, incluso para el candidato sin historia, para no cambiar train entre candidatos. Las medias y escalas se ajustan solo con train.

La cabeza produce incrementos positivos inicializados en medias de entrenamiento y correcciones logaritmicas acotadas. Las tres medias se acumulan para conservar monotonia. La perdida sigue siendo Poisson equilibrada por horizonte, con penalizacion de las correcciones. MAE es el criterio de seleccion predefinido, con RMSE, sesgo y desviancia complementarios. No se cambia a una mediana para forzar una victoria en MAE; se incluye una referencia de mediana constante para mostrar ese contraste.

## Presupuesto finito y controles

La exploracion aplica tres candidatos a encoder pretrained y random, tres folds de desarrollo y la primera semilla (20261119): 18 ajustes de conteos. Cada brazo elige un candidato mediante el menor criterio medio de los tres folds. La union de ganadores pasa con ambos brazos a las otras dos semillas (20261120/21), con un maximo de 24 ajustes adicionales; presupuesto total maximo 42. Los empates dentro de 1e-5 mantienen el orden declarado. No se extiende la busqueda automaticamente hasta ganar.

El encoder preentrenado es el mismo para las tres semillas; no se trata como tres preentrenamientos independientes. Cada control aleatorio se inicializa con su semilla y tiene arquitectura identica. Para conteos, cada par candidato/semilla comienza con la misma cabeza y presupuesto. El escenario de integracion reduce muestras/epocas y se etiqueta como prueba tecnica; no entra en seleccion.

Las referencias originales LSTM, Transformer, persistencia y media mantienen sus pesos y pronosticos guardados y se comparan en los mismos origenes de validacion. Sus entrenamientos originales contienen las primeras seis horas que esta ronda excluye para asegurar historia: esta diferencia debe declararse. Se agregan media y mediana del train exacto nuevo. No se afirma comparabilidad de entradas con modelos de catalogo y no se incorpora su historia a las redes de esta ronda.

## Separacion y alcance

Se usa exclusivamente desarrollo anterior al 16 de marzo de 2019, con el mismo protocolo Jan--Mar ya conocido. El test anterior del 16 de marzo al 1 de abril no se vuelve a evaluar ni se usa para seleccionar este modelo. Los codigos antiguos que exigen test cerrado no se alteran para retirar esa proteccion; esta ronda tiene un registro nuevo y declara expresamente que el estudio previo termino.

El preentrenamiento oficial combina ocho colecciones, incluida STEAD. No se ha comprobado la ausencia de solapamiento con todas las ventanas de 2019 de nuestro desarrollo. Por ello, esta ronda es exploratoria de transferencia, no una evaluacion estrictamente prospectiva del preentrenamiento. Se reserva como nuevo test calendario [2025-01-01, 2025-02-01) UTC, posterior al paper original de 2024; aun no se descarga ni examina. Antes de usarlo hay que verificar procedencia exacta de los pesos y compatibilidad de estacion/canales/cobertura y fijar el protocolo de adaptacion. La reserva no equivale a disponer ya de datos verificados.

Una mejora pequena solo se considerara evidencia favorable si se mantiene frente a las referencias constantes y neuronales en nuevas fechas y con controles coincidentes. Las multiples semillas comparten momentos sismicos; no aumentan el numero de periodos independientes.

Fuentes primarias:
- https://github.com/liutianlin0121/seisLM/blob/main/docs/installation.md
- https://github.com/liutianlin0121/seisLM/blob/main/docs/huggingface.md
- https://arxiv.org/abs/2410.15765
