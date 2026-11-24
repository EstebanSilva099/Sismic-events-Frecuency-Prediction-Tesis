# Mejora contextual: protocolo fijado antes de ejecutar

Fecha: 14 de noviembre de 2026. Esta investigacion usa validacion ya conocida: sus resultados son exploratorios, no una confirmacion independiente. El test del 16 de marzo al 1 de abril de 2019 permanece reservado.

## Pregunta

El Transformer anterior recibe un minuto de senal, elimina la escala de amplitud al normalizar y produce pronosticos de poca variacion. Se investigara si un contexto causal de 24 horas aporta informacion para conteos futuros y si las representaciones SSL agregan valor frente a controles simples. No se presupone una mejora ni se modificaran etiquetas, fechas o referencias para obtenerla.

## Cambios y razones

1. **Contexto de senales:** 24 tokens horarios, cada uno con las medias de `log1p(std)` y `log1p(peak_abs)` de BHE/BHN/BHZ y la fraccion de minutos disponibles. Se reutilizan los resumenes auditados de las senales originales. Los huecos tienen cobertura cero y amplitudes neutralizadas despues de estandarizar; no se fabrican muestras.
2. **Representacion actual:** media de los 60 vectores de 64 dimensiones del encoder SSL anterior. Se reutiliza el preentrenamiento de diez epocas del mismo fold y semilla, sin cargar el modelo ajustado con conteos y sin pesos oficiales de SeisLM. Se congela el encoder para estudiar la utilidad de sus representaciones y limitar coste y sobreajuste. No se vuelve a preentrenar con validacion.
3. **Contexto de catalogo, solo en las variantes declaradas:** conteos horarios en las 24 horas anteriores. Todos los eventos usados tienen origen estrictamente anterior a t. Es una extension de la fuente de entrada y no una comparacion pura de arquitecturas. Se mantiene la suposicion retrospectiva de disponibilidad; no hay tiempos de reporte para establecer operacion en tiempo real.
4. **Transformer temporal:** dimension 32, dos bloques, cuatro cabezas, feedforward 64, dropout 0.1, posiciones aprendidas y agregacion de media/ultimo token. La fusion concatena el resumen temporal con el embedding de 64 dimensiones y usa una capa de 64 unidades.
5. **Salida conjunta:** tres incrementos positivos cuya suma acumulada produce las medias a 1, 6 y 24 h. Evita pronosticar menos eventos a 24 h que a 6 h para el mismo origen. Se inicializa en las medias de entrenamiento; las correcciones multiplicativas se limitan a exp([-5,5]) para estabilidad.
6. **Objetivo:** Poisson dividido por la media de entrenamiento de cada horizonte para equilibrar sus escalas. Se selecciona la epoca de menor media de MAE relativo a esas mismas medias. La salida sigue siendo una media esperada; no se cambia el objetivo a mediana para ganar MAE.

## Comparaciones predefinidas

| Variante | Catalogo pasado | Contexto de amplitud | Encoder de 60 s |
|---|---|---|---|
| catalog_mlp | Si | No | No |
| catalog_transformer | Si | No | No |
| waveform_ssl | No | Si | SSL congelado |
| fusion_random | Si | Si | Aleatorio congelado |
| fusion_ssl | Si | Si | SSL congelado |

`fusion_ssl` frente a `fusion_random` estudia la utilidad del preentrenamiento en un extractor congelado. El segundo no equivale a entrenar de extremo a extremo sin SSL. Los modelos originales SSL, sin SSL, LSTM y las reglas simples se importan conservando sus predicciones y etiquetas exactas.

Los modelos reciben el mismo presupuesto: hasta 40 epocas, paciencia siete, lotes 128, AdamW 0.0005, weight decay 0.01 y clipping 1. Se conservan los tres folds y las tres semillas originales; no se selecciona la mejor semilla. El entrenamiento comienza despues de disponer de un dia de historia de senales; la validacion usa exactamente los origenes anteriores. Purga de objetivos de 24 h y cadencias de 5/10 min sin consultar etiquetas.

Se agrega la mediana constante de los conteos de entrenamiento como referencia especifica para MAE. No ajusta ningun parametro con validacion. Se reporta junto con la media, sin cambiar que el Transformer estima la media esperada mediante Poisson. Esta referencia se fija despues de la prueba tecnica y antes del estudio completo; las metricas de la prueba tecnica no se usan para seleccionar modelos.

## Decision y limites

- Comparacion principal: MAE por horizonte; acompanado de RMSE, sesgo y desviancia Poisson, analisis por dia/actividad y objetivos no solapados.
- Reportar todos los modelos y semillas. Los folds comparten historia. La desviacion entre nueve corridas no es un intervalo de confianza.
- Intervalos pareados descriptivos con bloques de tres dias, sin afirmar independencia fisica.
- Para atribuir valor a SSL: comparar fusion_ssl con fusion_random. Para atribuir valor a senales: comparar con catalog_transformer y catalog_mlp. Superar solo la persistencia no establece esas contribuciones.
- No modificar automaticamente hiperparametros hasta lograr una victoria. Una nueva ronda requerira una hipotesis documentada y seguira siendo desarrollo sobre validacion conocida.
- Si la mejora no aparece, un resultado defendible es establecer bajo que datos y condiciones las representaciones no aportan ventaja. No se presentara como mejora demostrada.
- La evaluacion final se prepara despues de escoger la configuracion; este lanzador no abre el test ni ofrece esa opcion.

## Fuentes metodologicas

- Liu et al., [SeisLM](https://arxiv.org/abs/2410.15765): preentrenamiento contrastivo y transferencia de representaciones. No demuestra esta tarea de conteos.
- Lim et al., [Temporal Fusion Transformers](https://arxiv.org/abs/1912.09363): contexto historico y combinacion de entradas para pronostico multihorizonte. Esta adaptacion no reproduce TFT.
- [PyTorch 2.11: PoissonNLLLoss](https://docs.pytorch.org/docs/2.11/generated/torch.nn.PoissonNLLLoss.html): objetivo Poisson. El equilibrado por horizonte y la salida acumulada son decisiones de este experimento.

No se han cambiado el manuscrito, la base original ni la corrida comparacion_completa para presentar resultados no verificados.
