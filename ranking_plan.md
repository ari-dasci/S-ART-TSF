# Plan de ranking de modelos Transformer para forecasting

## Objetivo

Crear una **guía de uso basada en resultados empíricos** para facilitar la selección de modelos según el tipo de tarea y los requisitos de precisión/velocidad.

No es un benchmark definitivo, sino un ranking reproducible que demuestre las capacidades de la biblioteca en dos contextos estándar:

- un ranking de largo plazo sobre los datasets de `data/long_term_forecast/`
- un ranking de corto plazo sobre `data/short_term_forecast/m4/`

La recomendación es compartir infraestructura de evaluación, pero mantener ambos rankings separados porque los datasets, horizontes y métricas no son equivalentes.

## Principios de diseño

1. La fuente de verdad del inventario de modelos debe ser el contenido real de `src/models/`, no solo `src/models/registry.py`.
2. Los pares modelo-dataset incompatibles no deben forzarse con adapters artificiales que violen los supuestos del paper o de la implementación.
3. Todas las métricas deben calcularse en escala original, después de deshacer el escalado aplicado al entrenamiento.
4. Todos los experimentos deben ser trazables, reanudables y reproducibles.
5. El ranking agregado debe derivarse siempre de resultados crudos persistidos, nunca de pasos manuales.
6. El benchmark debe medir no solo precisión, sino también coste computacional bajo un protocolo temporal homogéneo.

## Alcance de los dos rankings

### Ranking de largo plazo

Datasets objetivo en `data/long_term_forecast/`:

- `electricity`
- `exchange_rate`
- `illness`
- `traffic`
- `weather`
- `ETT-small`, desglosado en cuatro variantes: `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`

Este benchmark debe tratar cada dataset como una tarea independiente y producir tanto resultados por dataset como una agregación global.

### Ranking de corto plazo

Dataset objetivo en `data/short_term_forecast/m4/`:

- frecuencias `Yearly`, `Quarterly`, `Monthly`, `Weekly`, `Daily`, `Hourly`

Archivos clave de M4:

- `M4-info.csv`: metadata canónica para `M4id`, frecuencia, horizonte y periodicidad estacional
- `submission-Naive2.csv`: baseline oficial para comparación y cálculo de OWA
- `*-train.csv` y `*-test.csv`: fuente principal de entrenamiento y evaluación
- `training.npz` y `test.npz`: caché opcional, no formato canónico del benchmark

## Fase 0. Auditoría de cobertura y elegibilidad

Antes de ejecutar ningún benchmark, crear una matriz de compatibilidad modelo-dataset.

### Qué revisar

1. Inventariar todos los subdirectorios de `src/models/`.
2. Comparar ese inventario con `src/models/registry.py` y `src/models/__init__.py`.
3. Clasificar cada modelo según su tipo de entrada:
   - series regulares multivariantes
   - series regulares univariantes
   - series con covariables exógenas
   - series irregulares
   - series espacio-temporales o con estructura espacial explícita

### Resultado esperado

Un archivo de capacidades, por ejemplo `ranking/model_capability_matrix.yaml`, con columnas similares a:

- `model_name`
- `supports_regular_mts`
- `supports_univariate`
- `requires_time_marks`
- `requires_exogenous`
- `requires_irregular_times`
- `requires_spatial_structure`
- `supports_1d_mode`
- `eligible_long_term`
- `eligible_m4`
- `notes`

### Criterio de rigor

Si un modelo requiere una estructura que el dataset no proporciona de forma natural, el par modelo-dataset se marca como `N/A`. Debe aparecer en una tabla de cobertura, pero no entrar en el ranking principal.

## Fase 1. Protocolo de benchmark de largo plazo

Definir un protocolo homogéneo para todos los datasets de `data/long_term_forecast/`.

### Reglas comunes

1. Leer los CSV respetando el orden temporal.
2. Identificar explícitamente la columna temporal y las columnas objetivo/variables.
3. Ajustar el escalador solo sobre train.
4. Construir `time features` de forma uniforme para los modelos que usen `x_mark` y `y_mark`.
5. Crear ventanas temporales sin fuga de información entre train, validación y test.
6. Deshacer el escalado antes de calcular métricas.

### Configuración de referencia recomendada

- `seq_len = 96`
- `label_len = 48` para modelos seq2seq
- horizontes estándar:
  - `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`, `electricity`, `exchange_rate`, `traffic`, `weather`: `96`, `192`, `336`, `720`
  - `illness`: `24`, `36`, `48`, `60`

Si un modelo no soporta exactamente esta configuración por restricciones propias, la excepción debe documentarse junto al resultado.

### Métricas objetivo

- `MAE`
- `RMSE`
- `MAPE`
- `sMAPE`

### Métricas de eficiencia computacional

Además de las métricas de error, registrar para cada par modelo-dataset-horizonte:

- tiempo total de entrenamiento
- tiempo medio por epoch
- tiempo medio por batch de entrenamiento
- latencia de inferencia por batch
- latencia de inferencia por muestra o serie
- throughput de inferencia
- memoria pico de GPU

Opcionalmente se pueden guardar métricas auxiliares, pero el ranking principal debe partir de un conjunto fijo y común.

### Agregación propuesta

1. Leaderboard por dataset y horizonte.
2. Leaderboard agregado entre datasets usando una de estas dos estrategias:
   - rango promedio por dataset-horizonte
   - score normalizado por dataset-horizonte

La recomendación es evitar una simple media directa de errores entre datasets con escalas muy distintas.

## Fase 2. Protocolo específico de corto plazo para M4

M4 necesita un flujo propio porque combina frecuencias distintas, horizontes variables por serie y métricas oficiales específicas.

### Reglas específicas de M4

1. Tomar `M4-info.csv` como fuente de verdad para `Horizon`, `Frequency` y `SP`.
2. Evaluar por frecuencia y también de forma global.
3. Usar `submission-Naive2.csv` como baseline oficial.
4. No mezclar M4 con el ranking de largo plazo.

### Métricas oficiales de M4

- `sMAPE`
- `MASE`
- `OWA`

### Métricas de eficiencia para M4

También registrar, bajo el mismo protocolo temporal que en largo plazo:

- tiempo total de entrenamiento
- tiempo medio por epoch
- latencia de inferencia por serie
- throughput de inferencia por frecuencia
- memoria pico de GPU

Con fórmula recomendada:

`OWA = 0.5 * (MASE_model / MASE_Naive2) + 0.5 * (sMAPE_model / sMAPE_Naive2)`

### Interpretación de archivos de M4

- `submission-Naive2.csv` es la referencia oficial de baseline.
- `training.npz` y `test.npz` deben tratarse solo como optimización de carga si resultan útiles, no como formato fuente del protocolo.

### Agregación de M4

1. Ranking por frecuencia.
2. Ranking global.
3. Tabla complementaria por categoría de `M4-info.csv` si se quiere análisis adicional.

## Fase 3. Infraestructura común de evaluación

Construir una capa de evaluación compartida para ambos benchmark.

### Componentes a reutilizar del repositorio

- `src/interfaces/base_model.py`
- `src/data/datasets.py`
- `src/data/scalers.py`
- `src/data/time_features.py`
- `src/data/metrics.py`
- `tests/test_predict_api.py`
- `tests/test_public_api.py`

### Componentes nuevos recomendados

- `src/evaluation/benchmark_runner.py`
- `src/evaluation/long_term_evaluator.py`
- `src/evaluation/m4_evaluator.py`
- `src/data/m4_loader.py`

### Responsabilidades del runner

1. Resolver el modelo desde la factoría pública cuando sea posible.
2. Caer a import directo del submódulo si el modelo existe en `src/models/` pero aún no está bien registrado.
3. Adaptar el batch según el tipo de modelo:
   - seq2seq
   - encoder-only
   - irregular
   - spatial
   - exogenous-aware
4. Ejecutar entrenamiento, validación, evaluación e inferencia.
5. Persistir resultados y metadatos en un formato estable.

## Fase 4. Tratamiento de modelos especializados

No todos los modelos deben entrar automáticamente en todos los datasets.

### Reglas recomendadas por familia

- `Earthformer`: incluirlo cuando el modo 1D sea coherente con la implementación usada.
- `ContiFormer`: incluirlo solo si se generan timestamps reales a partir de la columna temporal sin inventar dinámica adicional.
- `tPatchGNN`: incluirlo solo si se define una representación irregular consistente.
- `TFT` y `TimeXer`: incluirlos únicamente cuando haya covariables disponibles o se documente una estrategia exógena legítima.
- `AirFormer` y `Spacetimeformer`: no forzar datasets sin estructura espacial explícita salvo que el modelo tenga un modo 1D razonable y verificado.

### Salida esperada

Dos tablas separadas:

1. ranking principal con pares comparables
2. tabla de cobertura con pares `N/A` y motivo

## Fase 5. Orquestación experimental

Para evitar ejecuciones caóticas, usar manifests declarativos y presets.

### Manifests recomendados

- `ranking/model_capability_matrix.yaml`
- `ranking/long_term_datasets.yaml`
- `ranking/m4_frequencies.yaml`
- `ranking/training_presets.yaml`

### Presets recomendados

- `smoke`: validación rápida del pipeline con 1 seed
- `standard`: ranking principal para la guía de uso con 3 seeds (42, 123, 2026)

### Presupuesto homogéneo sugerido

1. mismas 3 seeds para todos los modelos (42, 123, 2026)
2. mismo máximo de epochs por preset
3. mismo criterio de early stopping
4. batch size ajustado por memoria, pero documentado
5. mixed precision opcional y checkpointing cuando el modelo lo soporte
6. resultado final = media ± desviación estándar sobre las 3 seeds

### Protocolo de seeds

Para el ranking como guía de uso:

1. **No usar `k-fold` ni rolling-origin ni blocked temporal CV**: estos añaden complejidad sin beneficio claro para una guía de selección de modelos.
2. **Split temporal fijo**: un único split por dataset, respetando el orden cronológico.
3. **3 seeds fijas**: 42, 123 y 2026 para todos los modelos y datasets.
4. **Reporte**: media ± desviación estándar de las 3 ejecuciones.
5. **Justificación**: este protocolo es simple, reproducible y suficiente para mostrar las capacidades relativas de la biblioteca. El objetivo es una guía de uso, no validación exhaustiva.

### Protocolo de medida temporal

Para que los tiempos sean comparables, medir siempre bajo las mismas condiciones:

1. mismo hardware, misma versión de PyTorch y mismo preset
2. calentamiento previo antes de cronometrar inferencia y entrenamiento
3. sincronización explícita de GPU antes y después de cada bloque temporizado
4. excluir del cronometraje tareas de preparación no comparables, como preprocesado offline o cachés previas
5. reportar por separado tiempo de entrenamiento, latencia de inferencia y memoria pico
6. guardar también el tamaño efectivo del batch y el número de muestras procesadas para poder derivar throughput

## Fase 6. Persistencia y reporting

Guardar resultados crudos y resultados agregados por separado.

### Artefactos recomendados

- `ranking/results_raw.parquet`
- `ranking/leaderboard_long_term.csv`
- `ranking/leaderboard_short_term.csv`
- `ranking/leaderboard_efficiency.csv`
- `ranking/summary_long_term.md`
- `ranking/summary_short_term.md`
- `ranking/summary_efficiency.md`

### Seguimiento de experimentos

Usar Weights and Biases puede ser útil, pero como capa opcional de seguimiento, no como única fuente de verdad.

1. Recomendación: mantener siempre los artefactos locales del benchmark como registro canónico y usar W&B como dashboard complementario.
2. W&B sí tiene sentido si el número de ejecuciones va a ser alto y quieres comparar seeds, tiempos, métricas y configuraciones sin trabajo manual adicional.
3. Si se usa, debe poder activarse y desactivarse por configuración, y conviene soportar modo offline para no acoplar la reproducibilidad del benchmark a un servicio externo.
4. Campos mínimos a registrar también en W&B:
   - configuración efectiva
   - seed
   - dataset y horizonte
   - métricas de error
   - métricas de tiempo
   - memoria pico
   - hash de commit
   - ruta o identificador de artefactos
5. El benchmark debe seguir siendo completamente repetible aunque W&B no esté disponible.

### Metadatos mínimos por ejecución

- `model_name`
- `dataset_name`
- `horizon`
- `seed`
- `split_protocol`
- `split_id`
- `effective_config`
- `train_time`
- `train_time_per_epoch`
- `train_time_per_batch`
- `eval_time`
- `inference_time`
- `inference_time_per_batch`
- `inference_time_per_sample`
- `inference_throughput`
- `gpu_memory_peak`
- `metrics`
- `commit_hash`
- `status`

## Fase 7. Verificación incremental

No lanzar el benchmark completo sin pruebas intermedias.

### Smoke tests obligatorios

#### Largo plazo

Ejecutar al menos:

- un modelo seq2seq
- un modelo encoder-only
- un modelo especializado con adapter válido

sobre un dataset pequeño, comprobando:

- shapes
- ausencia de leakage
- inverse scaling correcto
- cálculo correcto de métricas
- cronometraje coherente de entrenamiento e inferencia

#### Corto plazo

Ejecutar al menos una frecuencia de M4 y comprobar:

- parsing correcto de `M4-info.csv`
- predicción del horizonte correcto
- cálculo correcto de `sMAPE`
- cálculo correcto de `MASE`
- cálculo correcto de `OWA` frente a `Naive2`
- cronometraje coherente de entrenamiento e inferencia por frecuencia

## Visualizaciones recomendadas para la guía de uso

Para facilitar la selección de modelos, incluir figuras simples y prácticas:

### Gráficas esenciales

1. **Frontera de Pareto precisión-latencia**: error (MAE o MAPE) vs. latencia de inferencia. Muestra qué modelos ofrecen mejor relación precisión-velocidad.
2. **Leaderboards por dataset y horizonte**: tablas simples ordenadas por MAE o MAPE, con desviación estándar de las 3 seeds.
3. **Heatmap de rankings**: filas = modelos, columnas = dataset-horizonte, color = rank. Visualiza rápidamente qué modelos generalizan mejor.
4. **Consumo de memoria y tiempo de entrenamiento**: tablas auxiliares para usuarios con restricciones de hardware.

### Notas editoriales

- El objetivo es responder: "¿Cuál es el mejor modelo para mi tarea?" y "¿Cuál es el más rápido?"
- No incluir tests estadísticos complejos que oscurezcan el mensaje principal.
- Mantener el tono pragmático: la guía es indicativa, no definitiva.

## Riesgos principales

1. Desalineación entre `src/models/` y `src/models/registry.py`, lo que puede dejar modelos fuera del benchmark si no se corrige al inicio.
2. Mezclar métricas de distinto tipo en una sola tabla agregada, produciendo rankings engañosos.
3. Aplicar métricas sobre datos escalados.
4. Introducir fuga temporal al crear ventanas después del split en vez de antes.
5. Forzar modelos especializados sobre datasets incompatibles y sesgar el ranking.
6. Comparar tiempos sin controlar calentamiento, sincronización de GPU o tamaño efectivo de batch.
7. Tratar ventanas o batches como observaciones independientes en tests estadísticos, inflando artificialmente la evidencia.
8. Tratar W&B o cualquier tracker externo como única fuente de resultados y perder trazabilidad local.

## Hoja de ruta sugerida

1. Auditoría de modelos y matriz de elegibilidad.
2. Implementación del evaluador de largo plazo.
3. Implementación del loader y evaluador de M4.
4. Presets y runner general.
5. Smoke benchmarks.
6. Validación de métricas de tiempo y eficiencia.
7. Ejecución del benchmark `standard`.
8. Generación de leaderboards, gráficas y resúmenes.

## Criterio de cierre

El plan se considera correctamente ejecutado cuando existan:

1. un inventario fiable de modelos elegibles
2. un protocolo reproducible para largo plazo (split fijo, 3 seeds)
3. un protocolo reproducible para corto plazo con M4 (split fijo, 3 seeds)
4. resultados crudos trazables con media ± std de las 3 seeds
5. dos leaderboards principales de error y un resumen de eficiencia (latencia, memoria)
6. gráficas de Pareto precisión-latencia y heatmap de rankings
7. documentación suficiente para repetir la guía de uso sin decisiones manuales ocultas
8. la guía lista para ser referenciada en README como herramienta de selección de modelos
