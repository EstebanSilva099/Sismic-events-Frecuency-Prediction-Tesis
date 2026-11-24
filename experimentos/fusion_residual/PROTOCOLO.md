# Segunda ronda: correccion residual regularizada

Hipotesis registrada antes de entrenar esta ronda, el 14 de noviembre de 2026. Sigue siendo desarrollo exploratorio con validacion ya conocida; el test permanece reservado.

La primera ronda contextual mostro un problema en febrero_inicial, semilla 20261109: la perdida de entrenamiento de fusion_ssl paso de -0.5957 a -0.7053 mientras el criterio de validacion empeoro de 0.6960 a 0.8367. Esto motiva regularizar la fusion y conservar el pronostico de catalogo. No se elimina esa ronda ni se seleccionan sus mejores semillas.

El Transformer de catalogo de la primera ronda se congela, con el mismo fold y semilla. Se obtienen sus pronosticos de entrenamiento y validacion. Una red pequena aprende correcciones multiplicativas de sus incrementos positivos: delta = log(2) * sigmoid(g) * tanh(MLP(x)); g comienza en -1 y la ultima capa MLP comienza en cero. La salida inicial reproduce exactamente el catalogo; todas las salidas conservan 1 h <= 6 h <= 24 h. La correccion maxima es un factor dos en cada incremento. Esto no garantiza mejorar en fechas nuevas.

La red residual recibe tres valores log1p del pronostico base, 24 x 7 resumenes normalizados de amplitud/cobertura y un embedding de 64 dimensiones. Los controles anulan las entradas que no les corresponden. Los valores normalizados se limitan a +/-5 para reducir sensibilidad a entradas extremas. Medias y escalas se ajustan solo en entrenamiento.

Cuatro controles, mismos parametros y presupuesto:

1. residual_catalog: solo pronostico base, sin informacion de las senales. Controla la recalibracion.
2. residual_amplitude: pronostico base y contexto de amplitud; embedding anulado.
3. residual_random: mismos datos de fusion, encoder aleatorio congelado.
4. residual_ssl: mismos datos de fusion, encoder SSL congelado.

MLP de 32 unidades y dropout 0.2. AdamW 0.0001, weight decay 0.01, lotes 128, clipping 1, hasta 25 epocas y paciencia cinco. Se usa Poisson equilibrado por las medias de entrenamiento y una penalizacion 0.1 * mean(delta^2). El criterio de seleccion conserva la media del MAE relativo a medias de entrenamiento. Se permite retener la epoca cero: si se conserva, significa que no se selecciono ninguna correccion aprendida, y no se afirmara una contribucion de las senales.

Se mantienen los tres folds, tres semillas, horizontes, purga, origenes de validacion y encoders de la ronda anterior. No se realiza busqueda de hiperparametros ni se elige una semilla. Las representaciones se reutilizan con sus hashes, sin volver a entrenar ni incluir validacion en el preentrenamiento. Se comparan MAE, RMSE, sesgo, desviancia, fechas, actividad y objetivos no solapados.

Una ganancia respecto al Transformer original puede provenir del catalogo o de la recalibracion. Para atribuir mejora incremental a SSL deben revisarse residual_random, residual_amplitude y residual_catalog, ademas de la base congelada. Una mejora seleccionada en validacion conocida necesita una evaluacion final independiente.

La motivacion general de combinar covariables historicas y suprimir informacion innecesaria mediante compuertas se relaciona con [Lim et al., Temporal Fusion Transformers](https://arxiv.org/abs/1912.09363). Esta implementacion es una adaptacion residual propia; no reproduce TFT ni SeisLM oficial.

La integracion tecnica detecto diferencias de acumulacion CPU/CUDA de aproximadamente 7e-5 eventos al recargar la base. Se registran por horizonte y se verifican con rtol=2e-4, atol=2e-4. En validacion se restauran los pronosticos guardados de la primera ronda, de modo que la epoca cero usa exactamente esa referencia. Esta comprobacion numerica no modifica parametros ni selecciona modelos.

La segunda comprobacion tecnica detecto que el consumidor CPU usa PyTorch 2.14.1 y el productor GPU uso 2.11.0. Los archivos .npy se consumen como datos congelados: se verifica su identidad con el entorno ORIGINAL del productor, los indices, el encoder, el codigo y el hash del contenido. No se exige que el consumidor regenere la identidad con otra version ni se recalculan representaciones. Se prueba expresamente que archivos modificados e indices distintos sean rechazados. Los dos fallos tecnicos se conservan identificados; no son rondas de ajuste de hiperparametros.
