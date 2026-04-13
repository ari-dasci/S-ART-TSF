# S-TransformerTS

Biblioteca de modelos Transformer para forecasting de series temporales.

## Modelos implementados

| Modelo | Tests | Estado |
|--------|-------|--------|
| Informer | 25/25 | ✅ OK |
| Autoformer | 29/29 | ✅ OK |
| FEDformer | 38/38 | ✅ OK |
| Pyraformer | 48/48 | ✅ OK |
| PatchTST | 45/45 | ✅ OK |
| AirFormer | 70/70 | ✅ OK |
| CARD | 52/52 | ✅ OK |
| ContiFormer | 63/63 | ✅ OK |
| Crossformer | 63/63 | ✅ OK |
| FreTS | 47/47 | ✅ OK |
| Earthformer | 100/100 | ✅ OK |
| ETSformer | 70/70 | ✅ OK |
| iTransformer | 60/60 | ✅ OK |
| MultiPatchFormer | 61/61 | ✅ OK |
| Non-stationary Transformer | 53/53 | ✅ OK |
| Pathformer | 48/48 | ✅ OK |
| Reformer | 58/58 | ✅ OK |
| Scaleformer | 67/67 | ✅ OK |
| Spacetimeformer | 89/89 | ✅ OK |
| t-PatchGNN | 68/68 | ✅ OK |
| TFT (Temporal Fusion Transformer) | 58/58 | ✅ OK |
| TimeXer | 61/61 | ✅ OK |
| Vanilla Transformer | 47/47 | ✅ OK |
| Triformer | 45/45 | ✅ OK |

**Total: 1365 tests pasados.**

## Formato de entrada/salida por modelo

Todos los modelos siguen la interfaz `BaseTransformerModel` y se entrenan/evalúan con `train_step(batch, optimizer, loss_fn)` y `eval_step(batch, loss_fn)`.

### Modelos Encoder-Decoder (Seq2Seq)

Estos modelos reciben entrada del encoder y del decoder (con `label_len` como solapamiento):

| Modelo | forward() | Batch (train/eval) |
|--------|-----------|-------------------|
| **Informer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **Autoformer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **FEDformer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **Pyraformer** | `forward(x_enc, x_mark, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **Non-stationary Transformer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **Scaleformer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **Spacetimeformer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **TFT** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec, static=...)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **Vanilla Transformer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |

> **Nota:** Para estos modelos, `y_full` es la concatenación de `[label_len últimos pasos de x, zeros(pred_len)]` que se usa como entrada del decoder. `x_mark` e `y_mark` son timestamps/features temporales.

### Modelos Encoder-Only

Estos modelos solo necesitan la secuencia de entrada y producen directamente la predicción:

| Modelo | forward() | Batch (train/eval) |
|--------|-----------|-------------------|
| **PatchTST** | `forward(x_enc)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **AirFormer** | `forward(x_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, N]}` |
| **CARD** | `forward(x_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, N]}` |
| **ContiFormer** | `forward(x_enc, t)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **Crossformer** | `forward(x_enc)` | `{'x': [B, T, D], 'y': [B, pred_len, D]}` |
| **FreTS** | `forward(x_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, N]}` |
| **Earthformer** | `forward(x)` | `{'x': ..., 'y': ...}` (ver notas) |
| **ETSformer** | `forward(x_enc)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **iTransformer** | `forward(x_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, N]}` |
| **MultiPatchFormer** | `forward(x_enc)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **Pathformer** | `forward(x_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, N]}` |
| **Reformer** | `forward(x_enc)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **TimeXer** | `forward(x_enc, x_mark_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, C], 'x_mark': [B, T, d_mark]}` |
| **Triformer** | `forward(x_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, N]}` |

### Modelos para Series Temporales Irregulares

Modelos que manejan observaciones no uniformes con timestamps y máscaras:

| Modelo | forward() | Batch (train/eval) |
|--------|-----------|-------------------|
| **t-PatchGNN** | `forward(x, x_time, x_mask, pred_time)` | `{'x': [B, M, L, N], 'x_time': [B, M, L, N], 'x_mask': [B, M, L, N], 'pred_time': [B, pred_len], 'y': [B, pred_len, N]}` |

## Peculiaridades y notas especiales por modelo

### Informer
- Soporta dos tipos de atención: **ProbSparse** (`attn_type="prob"`) y **Full** (`attn_type="full"`).
- Requiere `label_len` para la entrada del decoder (parte de la secuencia de entrada que se solapa con la predicción).
- Soporta distilación (`distil=True`) para reducir dimensiones progresivamente en el encoder.
- Los time marks (`x_mark`, `y_mark`) se usan para embedding temporal (`timeF`, `fixed`, `learned`).

### Autoformer
- Implementa **Auto-Correlation** en lugar de attention estándar (descomposición de series en tendencia + estacionalidad).
- Usa **Series Decomposition** con media móvil (`moving_avg`) en cada capa.
- No usa positional encoding estándar; utiliza `DataEmbedding_wo_pos`.
- Requiere `label_len` para el decoder.

### FEDformer
- Soporta dos variantes: **Fourier** (`version="Fourier"`) y **Wavelets** (`version="Wavelets"`).
- Usa atención en el dominio de frecuencia (FEB/FEA para Fourier, WEB/WEA para Wavelets).
- Incluye descomposición de series similar a Autoformer.
- El parámetro `modes` controla cuántos modos de frecuencia se retienen (Fourier) y `L` controla la resolución Wavelet.
- Requiere `label_len` para el decoder.

### Pyraformer
- Implementa **Pyramidal Attention** con estructura jerárquica multi-escala.
- Parámetros clave: `window_size` (tamaño de ventana de atención piramidal) e `inner_size` (conexiones internas del grafo piramidal).
- Requiere que `seq_len` sea compatible con la estructura piramidal (divisible por productos de `window_size`).
- Requiere `label_len` para el decoder.

### PatchTST
- Divide la serie temporal en **patches** (parche de longitud `patch_len` con stride configurable).
- Soporta **RevIN** (Reversible Instance Normalization, `revin=True`) para normalización adaptativa.
- Soporta **descomposición de series** (`decomposition=True`) con kernel configurable.
- Es **channel-independent**: procesa cada variable de forma independiente y las agrupa al final.
- No requiere time marks ni decoder input.

### AirFormer
- Diseñado para datos **espacio-temporales** (e.g., calidad del aire).
- Usa **Causal Temporal MSA** + **Spatial MSA** en dual-path.
- La entrada es `[B, T, N]` donde N son sensores/nodos espaciales.
- No requiere time marks.

### CARD
- Usa **patch embedding** con doble camino de atención (channel-wise y token-wise).
- Aplica **Instance Normalization** opcionalmente (`use_statistic=True`).
- Parámetros clave: `patch_len`, `stride`, `dp_rank` (rango del dual-path), `merge_size`, `alpha`.
- La entrada es `[B, T, N]`.

### ContiFormer
- Integra **Neural ODE** con atención continua en el tiempo.
- Requiere un tensor de **timestamps** `t` de shape `[B, T]` como segundo argumento de `forward()`.
- Soporta distintos solvers ODE: `rk4`, `euler`, `midpoint` (configurado via `method_ode`).
- Más costoso computacionalmente que otros modelos por la integración ODE.
- Necesita la dependencia `torchdiffeq` o el solver ODE integrado.

### Crossformer
- Usa **DSW (Dimension-Segment-Wise) embedding** que segmenta cada variable en ventanas.
- Implementa **Two-Stage Attention**: primero cross-dimension, luego cross-time.
- Arquitectura jerárquica encoder-decoder con downsampling.
- La entrada es `[B, T, D]` donde D son las dimensiones/variables.
- El `seg_len` (segment length) debe dividir adecuadamente la secuencia.

### FreTS
- Opera enteramente en el **dominio de frecuencia** usando FFT.
- Usa MLPs en lugar de attention (Frequency MLP Channel + Frequency MLP Temporal).
- Más ligero computacionalmente que los modelos basados en attention.
- La entrada es `[B, T, N]` y la salida `[B, pred_len, N]`.
- No requiere positional encoding ni time marks.

### Earthformer
- Soporta **dos modos de operación**:
  - **1D** (`data_mode="1d"`): series temporales estándar `[B, T, C]` → `[B, pred_len, C]` con **Window Attention**.
  - **3D** (`data_mode="3d"`): datos espacio-temporales `[B, T, H, W, C]` → `[B, pred_len, H, W, C]` con **Cuboid Attention**.
  - **Auto** (`data_mode="auto"`): elige automáticamente según `input_height` e `input_width` (si ambos son 1 → 1D, si no → 3D).
- En modo 3D: parámetros clave `cuboid_size`, `cross_cuboid_size`, `downsample_scale_3d`, `input_height`, `input_width`.
- En modo 1D: parámetros clave `window_size`, `downsample_scale_1d`.
- Usa `InitialEncoder` (conv) → `Encoder` → `Decoder` → `FinalDecoder` (conv) con proyección temporal final.

### ETSformer
- Implementa **Exponential Smoothing Attention (ESA)** para capturar tendencia y **Frequency Attention (FA)** para estacionalidad.
- Descompone la serie en componentes **level**, **growth** y **season** siguiendo el framework clásico ETS.
- **No requiere decoder input ni time marks**: solo necesita `x` (encoder input).
- **Restricción**: `e_layers` debe ser igual a `d_layers`.
- Parámetro `K` controla cuántas frecuencias dominantes retiene el FourierLayer (por defecto 3).
- Incluye **data augmentation** durante entrenamiento (jitter/scale/shift controlado por `std`).
- La activación por defecto del feedforward es `sigmoid` (en lugar del habitual `relu`/`gelu`).
- Dependencias: `einops`, `scipy` (para `next_fast_len` en FFT).

### iTransformer
- **Invierte el Transformer**: trata cada **variada (canal)** como un token en lugar de cada paso temporal.
- La self-attention captura **correlaciones multivariadas** (cross-variate) mientras que la FFN aprende representaciones no lineales por variada.
- Usa **Instance Normalization** interna (`use_norm=True`): resta media y divide por std antes del encoder, revierte después de la proyección.
- **No requiere decoder input, time marks ni positional encoding**: es un modelo encoder-only puro.
- Embedding invertido: `Linear(seq_len, d_model)` mapea la ventana de lookback completa de cada variada a un token.
- Proyección final: `Linear(d_model, pred_len)` genera la predicción directamente por variada.
- Ligero y eficiente: la complejidad de atención es `O(N²)` donde N = número de variadas (típicamente pequeño).

### Non-stationary Transformer
- Aborda el problema de **sobre-estacionarización**: normalizar la entrada mejora la convergencia pero pierde información no estacionaria.
- Aprende factores de **de-estacionarización** con dos MLPs (Projectors):
  - **τ (tau)**: escalar positivo que reescala las attention scores (`exp(MLP(x_raw, std))`).
  - **δ (delta)**: vector de desplazamiento aditivo a las scores (`MLP(x_raw, mean)`).
- **De-stationary Attention**: `scores = Q·K^T * τ + δ` antes del softmax, restaurando la información no estacionaria.
- Implementado con `F.scaled_dot_product_attention` (SDPA/FlashAttention): absorbe τ en Q,K vía √τ y pasa δ·scale como `attn_mask`.
- Arquitectura encoder-decoder estándar con el mecanismo DSAttention inyectado en todas las capas.
- Requiere `label_len`, `x_mark`, `y_mark` (time features) al igual que Informer/Autoformer/FEDformer.
- Parámetros del Projector: `p_hidden_dims=(256, 256)`, `p_hidden_layers=2`.
- Clamping de τ (`clamp(-5, 5)` antes de `exp()`) para estabilidad numérica con valores extremos.

### MultiPatchFormer
- Usa **4 embeddings de parche a distintas escalas** (`patch_sizes=(8, 16, 24, 32)`) para capturar patrones a múltiples resoluciones temporales.
- **Temporal encoder** (channel-independent): cada canal se procesa de forma aislada con self-attention causal sobre los patch tokens.
- **Channel encoder** (channel-wise): una capa de atención donde K y V provienen de una transformación Conv1d de x, capturando interacciones cross-channel.
- **Decoder semi-autoregresivo** (`n_sar_steps=8`): 8 proyecciones lineales secuenciales donde cada paso condiciona su salida en todas las predicciones anteriores.
- **Instance Normalization** interna (siempre activa): resta media y divide por std; revierte tras la predicción.
- **No requiere decoder input ni time marks**: modelo encoder-only.
- Restricción: `pred_len` debe ser >= `n_sar_steps` (por defecto 8). `d_model` debe ser divisible por el número de escalas (4).
- `seq_len` debe ser >= `max(patch_sizes)` (por defecto 32).

### Pathformer
- Implementa **Adaptive Multi-Scale (AMS)** layers basadas en **Mixture-of-Experts** (MoE) con routing sparse.
- Cada capa AMS contiene múltiples expertos, cada uno un **TransformerLayer con un patch_size distinto**, capturando patrones a distintas escalas temporales.
- **Multi-Scale Router**: descompone la entrada (Fourier top-k + multi-kernel MA) y usa **noisy top-K gating** para seleccionar los K mejores expertos por muestra.
- **Dual attention por experto**:
  - **Intra-Patch Attention**: dentro de cada parche, con **WeightGenerator** que produce pesos K/V específicos por canal (node-specific).
  - **Inter-Patch Attention**: entre parches, multi-head estándar con positional encoding.
- **RevIN** (`revin=True`): normalización de instancia reversible.
- **Balance Loss**: pérdida auxiliar MoE (`balance_loss_coef=1e-2`) para uso uniforme de expertos. Se suma automáticamente en `train_step`.
- `d_model=16` por defecto (muy pequeño comparado con otros modelos). `d_ff=64`.
- **Restricción**: todos los `patch_size` en `patch_size_list` deben dividir `seq_len` exactamente. `d_model` debe ser par (n_heads=2 en intra-attention).
- `patch_size_list` es una tupla de tuplas: cada sub-tupla define los patch sizes de los expertos en esa capa.
- `k=2` selecciona los 2 mejores expertos por muestra (sparse MoE).
- **No requiere decoder input ni time marks**: modelo encoder-only.

### Reformer
- Implementa **LSH (Locality-Sensitive Hashing) Attention** que reduce la complejidad de O(L²) a O(L·log L).
- **Shared Q/K**: queries y keys comparten la misma proyección. Las queries se normalizan (L2) para evitar trivial self-match.
- **Random Rotation Hashing**: vectores de query se proyectan en hiperplanos aleatorios; `argmax([r, -r])` asigna bucket ID. Múltiples rondas de hashing (`n_hashes=4`) para robustez.
- **Sorted Chunked Attention**: tras hacer hash, los tokens se ordenan por bucket y se atienden en chunks de tamaño fijo (`chunk_len=32`). `n_chunks_before/after` extiende el contexto de keys/values con chunks adyacentes.
- **Multi-hash merging**: las salidas de cada ronda de hash se combinan ponderando por confianza (logsumexp weighting).
- **Reversible Layers** (`use_reversible=True`): dos streams `(x1, x2)` se actualizan como: `y1 = x1 + Attn(LN(x2))`, `y2 = x2 + FF(LN(y1))`. Reduce almacenamiento de activaciones de O(N) a O(1).
- **Chunked Feed-Forward** (`ff_chunk_size > 0`): procesa la FFN en chunks para reducir pico de VRAM.
- Soporta `attention_type='full'` como alternativa O(L²) usando `F.scaled_dot_product_attention`.
- **Gradient Checkpointing** opcional (`use_gradient_checkpointing=True`).
- **No requiere decoder input ni time marks**: modelo encoder-only.

### Scaleformer
- Framework **multi-escala iterativo** que refina la predicción desde la resolución más gruesa a la más fina con **pesos compartidos** del encoder-decoder.
- **Multi-scale loop**: la entrada se procesa a múltiples escalas (ej. `scales=[8, 4, 2, 1]`). En cada escala, la salida del decoder de la escala anterior se interpola y usa como inicialización.
- **Cross-scale normalization**: resta la media (y opcionalmente divide por std `use_stdev_norm=True`) de la concatenación encoder+forecast antes del embedding; revierte tras el decoder.
- **Scale-aware embeddings**:
  - **Positional**: tabla sinusoidal stride-ada por la escala actual para coherencia posicional multi-resolución.
  - **Temporal**: feature adicional `1/scale - 0.5` concatenada a los time features para identificar la escala.
  - **Decoder indicator**: canal extra (0 = label, 0.5/1.0 = forecast) que distingue tokens conocidos vs. predichos.
- **Downsampling**: `avg_pool1d` con kernel/stride = scale. **Upsampling**: `F.interpolate(mode='linear')` con factor dinámico entre escalas consecutivas.
- **Restricción multi-escala**: `enc_in == dec_in == c_out` cuando `len(scales) > 1` (el output de un scale alimenta la entrada del siguiente).
- `seq_len`, `pred_len` y `label_len` deben ser divisibles por la escala más gruesa.
- `return_all_scales=True` en `forward()` devuelve las predicciones a cada escala (útil para multi-scale loss).
- Requiere `label_len`, `x_mark`, `y_mark` (time features) al igual que Informer/Autoformer.

### Spacetimeformer
- [Paper](https://arxiv.org/abs/2109.12218) — *Long-Range Transformers for Dynamic Spatiotemporal Forecasting* (Grigsby et al., 2021).
- Reformula el forecasting multivariado como una **secuencia espacio-temporal** donde cada token = valor de **una sola variable** en un timestep dado.
- La secuencia se aplana de `(B, L, N)` a `(B, L×N, 1)`, permitiendo atención de complejidad `O((L×N)²)` que aprende dependencias espaciales y temporales conjuntamente.
- **Embedding cuádruple**: Time2Vec (covariables temporales) + positional embedding + space embedding (identifica variable/canal) + given embedding (marca valores conocidos vs. desconocidos).
- **Doble atención por capa**: cada encoder/decoder layer tiene **local attention** (per-variable, independiente) y **global attention** (sobre todos los tokens). Configurable individualmente: `global_self_attn`, `local_self_attn`, `global_cross_attn`, `local_cross_attn` — cada uno puede ser `"full"` o `"none"`.
- **Time windowing**: `attn_time_windows > 1` particiona la secuencia en ventanas temporales para reducir el coste cuadrático. `use_shifted_time_windows=True` aplica offsets alternados (estilo SWIN) en capas impares.
- **Modo temporal**: `embed_method="temporal"` desactiva el aplanamiento espacio-temporal y recupera un Transformer encoder-decoder estándar. Requiere `local_*_attn="none"`.
- **Proyecciones de salida**: `forecaster` (predicción), `reconstructor` (reconstrucción del contexto, auxiliar), `classifier` (clasificación de la variable espacial, auxiliar con gradiente desacoplado).
- Soporta **ablaciones**: `use_val=False`, `use_time=False`, `use_space=False`, `use_given=False` para desactivar componentes del embedding.
- `d_qk` y `d_v` controlan las dimensiones de proyección Q/K y V por cabeza (separadas de `d_model`).
- **Downsampling convolucional** opcional: `initial_downsample_convs` (en embedding) e `intermediate_downsample_convs` (entre encoder layers).
- Requiere `label_len`, `x_mark`, `y_mark` (time features). Arquitectura encoder-decoder.

### t-PatchGNN
- [Paper](https://openreview.net/pdf?id=UZlMXUGI6e) — *Irregular Multivariate Time Series Forecasting: A Transformable Patching Graph Neural Networks Approach* (Zhang et al., ICML 2024).
- Diseñado para **series temporales irregulares**: observaciones con timestamps no uniformes y variables parcialmente observadas.
- **Transformable patching**: divide cada serie univariada irregular en parches con **horizonte temporal unificado** pero distinto número de observaciones por parche.
- **TTCN (Time-adaptive Temporal Convolution Network)**: red con filtros generados a partir de la entrada que agrega observaciones irregulares de cada parche a un vector de dimensión fija, respetando la máscara de observaciones.
- **Learnable Time Encoding**: `scale(t) || sin(periodic(t))` — encoding temporal aprendible para timestamps no uniformes.
- **Transformer temporal**: self-attention entre parches de cada variable (modela dependencias inter-parche).
- **Time-adaptive Graph Structure Learning (GSL)**: aprende una **estructura de grafo variable en el tiempo** `(B, M, N, N)` mediante vectores de nodo estáticos + gating dinámico basado en los hidden states.
- **GCN multi-hop**: difusión de grafos con la matriz de adyacencia adaptativa para modelar dependencias inter-variable espaciales.
- **Arquitectura iterativa**: capas de Transformer + GCN se apilan con **conexiones residuales** (a partir de la 2ª capa).
- **Agregación temporal**: `outlayer="Linear"` (flatten + projection) o `outlayer="CNN"` (Conv1d sobre parches).
- **Decoder MLP**: la representación del encoder se repite para cada timestep de predicción, se concatena con el encoding temporal del timestep objetivo, y un MLP de 3 capas produce la predicción por variable.
- **Entrada**: `x (B, M, L, N)` valores en parches, `x_time (B, M, L, N)` timestamps [0,1], `x_mask (B, M, L, N)` máscara binaria, `pred_time (B, pred_len)` timestamps de predicción.
- **No requiere decoder input al estilo Seq2Seq**: modelo encoder-only con decoder MLP.
- Soporta `c_out != enc_in` mediante una proyección lineal adicional.
- Soporta **gradient checkpointing** para las capas Transformer (`use_gradient_checkpointing=True`).

### TFT (Temporal Fusion Transformer)
- [Paper](https://arxiv.org/abs/1912.09363) — *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting* (Lim et al., 2021).
- Combina forecasting de alta precisión con **interpretabilidad**: permite inspeccionar qué variables y qué pasos temporales son más relevantes.
- **Gated Residual Network (GRN)**: bloque base que aplica `LayerNorm(skip + GLU(ELU(W₁x + W₂c)))` con proyección skip opcional.
- **Gated Linear Unit (GLU)**: gating aprendido `σ(Wx) ⊙ (Wx)` que suprime componentes irrelevantes.
- **Variable Selection Network (VSN)**: selecciona las variables más relevantes en cada timestep mediante softmax-weighted GRN por variable, con inyección opcional de contexto estático.
- **Static Covariate Encoder**: produce 4 vectores de contexto a partir de variables estáticas (o parámetros aprendidos si `n_static=0`):
  - `cs_vsn` → inyectado en las VSN temporales.
  - `cs_enrich` → inyectado en el enrichment estático post-LSTM.
  - `cs_h`, `cs_c` → inicialización de hidden/cell state del LSTM.
- **LSTM Encoder-Decoder**: procesa la secuencia histórica (observada + conocida) y la futura (solo conocida), propagando estados ocultos.
- **Interpretable Multi-Head Attention**: variante donde todas las cabezas comparten la misma proyección V y las salidas se **promedian** (no concatenan), facilitando la interpretabilidad. Usa `F.scaled_dot_product_attention(is_causal=True)`.
- **Post-attention**: GRN + GateAddNorm con skip connections a las features temporales previas.
- **Formato entrada**: encoder-decoder con `x_mark`/`y_mark` (time features). Acepta `static` opcional `(B, n_static)` para covariables estáticas.
- Soporta **gradient checkpointing** (`use_gradient_checkpointing=True`).

### TimeXer
- [Paper](https://arxiv.org/abs/2402.19072) — *TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables* (Wang et al., NeurIPS 2024).
- Diseñado para **forecasting con variables exógenas**: divide variables endógenas en **patches** y trata cada variable exógena como un **token a nivel de variada** (embedding invertido).
- **Global token** aprendible por variable endógena que actúa como puente entre la información endógena y exógena vía **cross-attention**.
- **Dos modos**: `features="M"` (multivariada: todas las variables son endógenas y exógenas simultáneamente) y `features="MS"` (la última variable es el target endógeno; el resto son exógenas).
- **Instance Normalization** (RevIN-style): resta media y divide por std; revierte tras la predicción.
- El encoder combina **self-attention** sobre patches endógenos (incluyendo global token) y **cross-attention** donde el global token consulta los tokens exógenos.
- **No requiere decoder input**: modelo encoder-only. Los time marks (`x_mark`) se concatenan como tokens exógenos adicionales.
- Usa `F.scaled_dot_product_attention`. Soporta **gradient checkpointing** (`use_gradient_checkpointing=True`).

### Triformer
- [Paper](https://arxiv.org/abs/2204.13767) — *Triformer: Triangular, Variable-Specific Attentions for Long Sequence Multivariate Time Series Forecasting* (Cirstea et al., IJCAI 2022).
- **Complejidad lineal O(L)** mediante estructura **piramidal triangular multi-resolución**: cada capa divide la secuencia en parches y resume cada parche a un único token via atención temporal.
- **Variable-specific weights** via `WeightGenerator` factorizado: genera matrices de proyección K/V distintas por variable (nodo) usando memoria aprendible de bajo rango `P · memory · Q`, evitando almacenar matrices de rango completo.
- **Patch attention** con **gating carry-over**: la información fluye entre parches secuenciales mediante redes de gating `tanh(MLP₁(out)) * sigmoid(MLP₂(out))`.
- **Skip connections** a cada nivel de resolución: cada capa contribuye directamente a la predicción final via proyecciones skip acumuladas.
- `patch_sizes=(2, 4, 3)` define la estructura multi-resolución. Con `seq_len=96`: 96→48→12→4 tokens.
- **Restricción**: `seq_len` debe ser divisible progresivamente por cada `patch_size` en cascada.
- `hidden_size` debe ser divisible por `num_attention_heads`.
- `factorized=True` activa los pesos variable-specific; `factorized=False` usa pesos compartidos.
- **No requiere decoder input ni time marks**: modelo encoder-only.
- Usa `F.scaled_dot_product_attention`. Soporta **gradient checkpointing** (`use_gradient_checkpointing=True`).

### Vanilla Transformer
- [Paper](https://arxiv.org/abs/1706.03762) — *Attention Is All You Need* (Vaswani et al., NeurIPS 2017).
- Arquitectura **encoder-decoder** original adaptada para forecasting de series temporales.
- **Full O(L²) self-attention** en el encoder (sin máscara causal) y **causal self-attention + cross-attention** en el decoder.
- Feed-forward basado en **Conv1d** (kernel_size=1) con activación configurable (`relu`/`gelu`).
- **DataEmbedding**: TokenEmbedding (Conv1d) + PositionalEmbedding (sinusoidal) + TemporalEmbedding (time features).
- Soporta `embed_type`: `"timeF"` (linear sobre features continuas), `"fixed"` (sinusoidal fija), `"learned"` (aprendida).
- `num_hidden_layers` controla las capas del encoder, `num_decoder_layers` las del decoder.
- Requiere `label_len`, `x_mark`, `y_mark` (time features). Formato encoder-decoder estándar.
- Usa `F.scaled_dot_product_attention` con `is_causal=True` en el decoder self-attention.
- Soporta **gradient checkpointing** (`use_gradient_checkpointing=True`).

## Instalación

```bash
# Clonar repositorio
git clone https://github.com/ari-dasci/S-TransformerTS.git
cd S-TransformerTS

# Crear entorno conda
conda create -n S-TransformerTS python=3.11
conda activate S-TransformerTS

# Instalar dependencias
pip install -r requirements.txt
```

## Tests

```bash
# Ejecutar todos los tests
python -m pytest tests/ -v

# Ejecutar tests de un modelo específico
python -m pytest tests/test_informer.py -v
```

## Ejemplo rápido

```python
from src.models.informer import Informer, InformerConfig

config = InformerConfig(
    seq_len=96,
    label_len=48,
    pred_len=24,
    enc_in=7,
    dec_in=7,
    c_out=7,
)
model = Informer(config)
print(model)
```

Ver la carpeta `examples/` para notebooks con ejemplos detallados de cada modelo.
