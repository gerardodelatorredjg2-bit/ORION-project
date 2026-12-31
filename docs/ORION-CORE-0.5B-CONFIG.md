# ORION-Core 0.5B — configuración candidata v1

Estado: **configuración candidata; tokenizer, secuencias ORSQ y decoder PyTorch de referencia integrados hasta ORION 0.0.1.42**. No hay pesos entrenados ni se declara compatibilidad física con 2 GiB. El perfil seleccionado para el primer objetivo es el grafo `ORION_DECODER_V1`, ya implementado por el runtime Rust.

## Identidad del modelo

- Familia: `ORION-Core`
- Primer checkpoint objetivo: `ORION-Core-0.5B-Base`
- Variante conversacional futura: `ORION-Core-0.5B-Instruct`
- Arquitectura ORMF: `ORION_DECODER_V1`
- Conteo exacto: **489.747.456 parámetros**
- Tokenizer objetivo: byte-BPE propio OTK/OTV, vocabulario 32.768 incluyendo 13 tokens especiales.

Los números de versión del motor ORION no son los números de versión de los pesos. El sufijo 0.5B indica un objetivo aproximado; el manifiesto ORMF debe declarar el conteo real.

## Configuración

| Campo | Valor |
|---|---:|
| vocabulary_size | 32.768 |
| hidden_size | 1.024 |
| layer_count | 30 |
| query_heads | 16 |
| kv_heads | 4 |
| head_dim | 64 |
| intermediate_size | 4.096 |
| max_context | 2.048 |
| rms_epsilon | 1e-5 |
| rope_theta | 10.000 |
| rope_layout | interleaved |
| tied_embeddings | true |
| attention_bias | false |

Es un decoder-only pre-norm con GQA y SwiGLU. Cada capa tiene attention_norm y ffn_norm; después de la pila se aplica final_norm. La tabla de embeddings también es la LM head; no se cuenta ni almacena una segunda matriz de salida. No se usa bias.

## Conteo exacto

Matriz de embeddings:

`32.768 × 1.024 = 33.554.432`

Por capa, con `K = kv_heads × head_dim = 256`:

- Q y O: `2 × 1.024 × 1.024`
- K y V: `2 × 256 × 1.024`
- Gate, Up y Down: `3 × 4.096 × 1.024`
- Dos escalas RMSNorm: `2 × 1.024`

Resultado:

| Grupo | Parámetros |
|---|---:|
| Embeddings | 33.554.432 |
| 30 capas, matrices | 456.130.560 |
| Normas de 30 capas + final | 62.464 |
| **Total** | **489.747.456** |

El valor exacto se calcula por `training/orion_training/architecture.py` y se contrasta desde `orion_training.preflight`. No debe sustituirse por una cifra redondeada en el manifiesto.

## Presupuesto de inferencia estimado

Supone matrices BF16 o TERNARY5, normas F32, KV cache F32 a contexto 2.048, scratch de la fórmula del runtime y logits F32. Los valores no son RSS.

| Variante | Pesos | Pesos + KV + scratch + logits |
|---|---:|---:|
| F32 | 1.959 MB | 1.988,4 MiB |
| BF16 matrices + normas F32 | 979,6 MB | 1.054,4 MiB |
| TERNARY5 + escalas F32 + normas F32 | 99,7 MB | 215,3 MiB |

La estimación TERNARY5 incluye `ceil(numel/5)` por matriz, una escala F32 por fila y normas F32. Los valores BF16 incluyen matrices de dos bytes por parámetro y normas F32. Los tres totales añaden 120 MiB de KV cache, scratch y logits.

Quedan fuera del presupuesto el runtime, allocator, tokenizer cargado, buffer de entrada/salida, metadata ORX, page cache, SO y demás aplicaciones. En particular, una cifra inferior a 2 GiB en este cálculo no significa que el proceso completo se mantenga bajo 2 GiB.

## Tokenizer

El vocabulario del modelo tiene 32.768 IDs: 256 bytes base, 32.499 merges ByteLevel BPE y 13 tokens especiales ORION añadidos al final. El flujo offline y sus hashes están descritos en [ORION-TOKENIZER-TRAINING](ORION-TOKENIZER-TRAINING.md). El manifiesto del experimento usa el `tokenizer_id` y `tokenizer_bundle_sha256` del artefacto revisado.

## Decoder de referencia

El grafo PyTorch opcional está en `training/orion_training/reference_decoder.py`. Su implementación usa las mismas dimensiones, RoPE intercalado, GQA, RMSNorm, SwiGLU y embeddings atados definidos por este perfil. Los tests CPU utilizan una configuración pequeña; el modelo de 489.747.456 parámetros aún no se ha entrenado ni validado con pesos reales.

## Datos para entrenamiento

Los ejemplos auditados se convierten a ORSQ v1 con el preparador [ORION-SEQUENCE-DATASET](ORION-SEQUENCE-DATASET.md). Los lotes SFT supervisan únicamente contenido assistant y sus tokens de cierre; user/system permanecen como contexto sin pérdida. El conjunto test se mantiene sellado y no se abre durante preparación.

## Entrenamiento

No se debe entrenar la configuración completa todavía. Secuencia propuesta:

1. Revisar y aprobar manualmente fuentes y condiciones de uso; no convertir estados `pending` a `approved` para saltarse el gate.
2. Congelar un conjunto de evaluación independiente y preparar un pequeño lote aprobado.
3. Entrenar el tokenizer solo con el split train aprobado, con hash/revisión y límites de memoria.
4. Verificar primero el pipeline con un decoder piloto mucho menor, una semilla fija y pérdida de validación.
5. Entrenar un checkpoint ORION-Core-0.5B-Base con suficiente hardware y datos aprobados.
6. Exportar los tensores a ORX y comparar logits/greedy token por token con una referencia PyTorch.
7. Cuantizar a TERNARY5 solo después de medir la pérdida de calidad.
8. Ejecutar generación offline y medir RSS, TTFT y tokens/s en hardware real.

La destilación desde Qwen3-4B-Instruct-2507 se hará a nivel de datos y con revisión de procedencia; Qwen no será una dependencia de inferencia.

## Archivo de referencia

La configuración exacta vive en `training/experiments/orion-core-pilot.template.json`. Mantiene `status=draft`, el tokenizador en `pending` y el corpus bajo revisión. El preflight debe bloquearla hasta que exista una aprobación real, tokenizer válido y corpus auditado.
