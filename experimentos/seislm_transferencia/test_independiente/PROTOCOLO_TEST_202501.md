# Evaluacion independiente fijada antes de descargar etiquetas de enero de 2025

Fecha de registro: 19 de noviembre de 2026. Esta evaluacion responde a la autorizacion explicita del investigador para ejecutar el nuevo test y auditar la procedencia del preentrenamiento. No cambia la ronda transferencia_v1 ni el test anterior de marzo de 2019.

## Periodo y adquisicion

Se conserva la reserva calendario [2025-01-01, 2025-02-01) UTC de CI.GSC, BHE/BHN/BHZ, 40 Hz, cuentas digitales, ventanas/stride de 60 s. Se descarga tambien el 31 de diciembre de 2024 para historia causal de senales. El catalogo cubre la historia necesaria para persistencia y los horizontes completos; region, magnitud >=1.0 y tipo earthquake no cambian. No se eligen dias por actividad o resultados. Falta de datos, canales o integridad temporal se documenta con los mismos criterios anteriores, sin sustituir el periodo.

Los origenes se fijan por reloj cada 10 min, con inicio de ventana dentro de enero y final del objetivo de 24 h a mas tardar el 1 de febrero. Esta purga comun de 24 h mantiene los mismos origenes a 1, 6 y 24 h. Se excluyen ventanas planas; huecos de historia se enmascaran, no se rellenan con futuro. La cobertura minima del conjunto evaluable es 90% del calendario esperado; una cobertura menor impide presentar la ejecucion como test mensual completo y se informa como evaluacion parcial. No se cambia el umbral despues de conocer los resultados.

## Modelos congelados y comparabilidad

Se usan exclusivamente checkpoints del ultimo fold de desarrollo, marzo_inicial, entrenado con enero/febrero de 2019 y seleccionado con validacion de la primera mitad de marzo de 2019. No se usan los modelos del test anterior ni se vuelve a elegir fold, semilla, epoca, arquitectura o preprocesamiento. No se ajusta nada con senales o conteos de 2025.

Modelo principal: historia_1h__pretrained de transferencia_v1, semillas 20261119/20/21. Control: historia_1h__random con las mismas semillas. La arquitectura oficial, encoders congelados, normalizacion, escaladores guardados y cabezas son los ya seleccionados; no se recalculan estadisticas de entrenamiento en el test. Se evalua cada semilla, sin escoger la mejor. El promedio de errores entre semillas es el estimando; un ensemble de predicciones no sustituye ese promedio.

Referencias neuronales: lstm_reference, lstm_matched, ssl_transformer compacto y supervised_transformer de comparacion_completa, mismo fold, sus tres semillas originales 20261109/10/11 asignadas por posicion. Las redes antiguas conservan su entrenamiento y preprocesamiento originales; incluyen seis horas iniciales adicionales de entrenamiento respecto al nuevo adaptador. Se conserva esa diferencia al interpretar. Se agregan media y mediana de las etiquetas exactas del nuevo train del ultimo fold y persistencia del catalogo retrospectivo. Catalogo nunca entra como predictor de las redes.

## Criterio y analisis

Se informa MAE por horizonte como en desarrollo, mas RMSE, sesgo, desviancia Poisson, errores por dia y actividad. Criterio global fijado: promedio del MAE por horizonte dividido por la media correspondiente del train de 2019, promediado sobre las semillas. Se compara principalmente contra LSTM comparable y control aleatorio coincidente, y se muestran todas las referencias constantes, sin declarar victoria general si alguna sigue mejor. No se elige un horizonte favorable despues del test.

Se conservan predicciones, observaciones, identificadores, hashes y origenes comunes. La auditoria independiente recalcula etiquetas desde el catalogo y metricas desde predicciones. La estabilidad temporal se describe mediante bootstrap circular de bloques de 2 dias (5.000 replicas, semilla 20261119), con sensibilidad a 3 dias; se promedian errores de semillas por origen, sin tratarlas como nuevos eventos independientes. Los intervalos por horizonte son descriptivos; no se usan multiples comparaciones para afirmar significancia selectiva. El mes representa una estacion y un cambio temporal de aproximadamente seis anos, no todas las condiciones sismicas.

## Procedencia externa y alcance de la exclusion

Se verifica el SHA-256 del bundle safetensors ya usado, la revision fijada, el checksum del checkpoint original declarado por el exportador y evidencia primaria fechada de las ocho colecciones de preentrenamiento. Se buscan versiones originales del repositorio, enlaces historicos de pesos y metadatos de colecciones. La fecha del paper por si sola no certifica el contenido de un archivo de pesos exportado posteriormente.

Para excluir el solapamiento de enero de 2025 se requiere una cadena documental que vincule esos pesos con el preentrenamiento original anterior a enero de 2025 o limites temporales verificables de todas las colecciones utilizadas. Si no se puede cerrar esa cadena, se informa la incertidumbre y no se declara exclusion exhaustiva. La ausencia de solapamiento con el nuevo test no resuelve retroactivamente el posible solapamiento de trazas de desarrollo de 2019. No se afirmara que se revisaron todos los identificadores si no se dispone de su manifiesto.

La evaluacion se ejecuta una sola vez con estos checkpoints; si se interrumpe por una incidencia tecnica, solo puede reanudarse bajo los mismos hashes. El marcador de uso del nuevo test se escribe antes de generar predicciones. Despues de abrirlo, estos resultados no sirven para seguir seleccionando modelos y llamarlo test intacto.
