# Busqueda acotada coherente con el objetivo de la tesis

Registrado el 15 de noviembre de 2026 antes de ejecutar esta ronda. Se conserva el test del 16 de marzo al 1 de abril de 2019 sin examinar. La validacion ya fue utilizada en rondas anteriores; estos resultados seguiran siendo exploratorios.

## Requisitos y alcance

El manuscrito main.tex plantea entradas de senales tricomponente y conteos futuros. Por ello, el metodo principal de esta ronda NO recibe conteos pasados del catalogo: ese archivo solo proporciona etiquetas y la persistencia de referencia. Las mejoras multimodales anteriores se conservan como una comparacion de distinto conjunto de entradas y no determinan el ganador de esta busqueda.

La hipotesis es que un encoder SSL de un minuto necesita contexto temporal apropiado para pronosticar horas posteriores. Las rondas anteriores agregaban historia de amplitud, pero el embedding aprendido correspondia solo al minuto actual. Ahora se agregan las representaciones de ventanas observadas durante las 6 o 24 h anteriores.

## Entrada y arquitectura

- Se usa una ventana de 60 s cada cinco minutos, seleccionada por reloj, para extraer embeddings de 64 dimensiones. Es una submuestra temporal de las senales almacenadas, no un registro codificado minuto a minuto. Cada encoder se congela y procede exclusivamente del preentrenamiento de su fold y semilla.
- Cada token horario incluye media y desviacion de los embeddings (128 valores), seis medias log1p de std/peak de las senales y dos indicadores de cobertura. Total: 136 valores por hora. Las amplitudes usan todas las ventanas validas de un minuto; los embeddings usan doce ventanas esperadas por hora.
- Solo se incluyen ventanas cuyo fin nominal es anterior o igual al origen del pronostico. Los huecos se registran; no se fabrican senales. El minuto actual tambien aporta su embedding de 64 valores.
- Medias/escalas se ajustan solo en entrenamiento, las entradas estandarizadas se limitan a +/-5, y los indicadores de cobertura se conservan. Se usan 6 o 24 tokens, posiciones aprendidas, dos bloques Transformer y cuatro cabezas.
- La cabeza toma media/ultimo token contextual y embedding actual. Produce tres incrementos positivos con suma acumulada para horizontes 1, 6 y 24 h. Parte de las medias de entrenamiento y aprende correcciones logaritmicas acotadas a +/-2. Se penaliza su magnitud con peso 0.01. Se permite elegir epoca cero, que conserva la media de entrenamiento.

## Controles de SSL

1. random: encoder de waveform aleatorio congelado; Transformer temporal supervisado desde inicializacion aleatoria.
2. wave_ssl: encoder de waveform SSL congelado; mismo Transformer temporal supervisado desde la misma inicializacion.
3. temporal_ssl: mismo encoder waveform SSL y preentrenamiento del Transformer temporal mediante reconstruccion de tokens horarios enmascarados, solo con entradas de entrenamiento y sin etiquetas futuras. Posteriormente se ajustan el Transformer temporal y su cabeza con conteos.

El preentrenamiento temporal dura cinco epocas, mascara nominal 0.3 en spans de dos horas y MSE en caracteristicas de tokens observados. No utiliza validacion ni etiqueta alguna. Se inicia de nuevo el optimizador en la fase supervisada. El encoder de waveform no se modifica en ninguna fase de esta ronda.

La reconstruccion temporal sigue la idea de aprender representaciones multivariantes mediante objetivos no supervisados de [Zerveas et al.](https://arxiv.org/abs/2010.02803), y la agregacion de representaciones por subsecuencia se relaciona con [TS2Vec](https://arxiv.org/abs/2106.10466). No se reproduce ninguna de esas arquitecturas. La etapa de waveform mantiene el prototipo inspirado en [SeisLM](https://arxiv.org/abs/2410.15765); no se cargan pesos externos oficiales, preservando el preentrenamiento limitado a las fechas de entrenamiento del estudio.

## Presupuesto y seleccion fijados

Cinco configuraciones: base de 24 h/dimension 32, tasa 0.0003, contexto de 6 h, dimension 64/dropout 0.3 y perdida binomial negativa. El resto se detalla en configuracion.json. AdamW, maximo veinte epocas supervisadas y paciencia cinco, lotes 128 y clipping 1.

Poisson se equilibra por las medias de entrenamiento de cada horizonte. La alternativa binomial negativa fija la dispersion por momentos de entrenamiento y conserva una media positiva como pronostico; no se cambia el objetivo a mediana para mejorar MAE. Todas las configuraciones se seleccionan con el mismo criterio: media sobre los tres horizontes de MAE de validacion dividido por la media de entrenamiento.

La exploracion usa los tres folds y la primera semilla fijada. Se elige la configuracion de menor criterio medio para cada uno de los tres controles. La union de esas configuraciones, como maximo tres, pasa a las otras dos semillas con todos los controles. Esto compara controles ajustados con el mismo presupuesto, sin elegir la mejor semilla. Son comprobaciones de estabilidad aleatoria sobre las mismas fechas, no validacion temporal independiente.

Para la configuracion elegida para temporal_ssl se agrega un MLP con pooling de las mismas entradas, con encoder random y SSL, en los tres folds y las tres semillas. El presupuesto maximo es 117 ajustes de conteos, mas los preentrenamientos temporales, y puede ser menor si coinciden configuraciones. No se extiende la busqueda automaticamente hasta obtener una victoria.

Se reportan todos los intentos, MAE, RMSE, sesgo, desviancia Poisson, dias, actividad y objetivos no solapados. Se comparan LSTM, persistencia, media y mediana en los mismos origenes. Las diferencias SSL se examinan con controles coincidentes y bloques de tres dias. No se interpretan los folds ni las semillas como realizaciones sismicas independientes. Ninguna mejora de validacion implica por si sola superioridad en el test reservado ni generalizacion regional.
