# Qwen2 Decoder Profile v1 para ORION

Estado: contrato experimental añadido en ORION 0.0.1.31. Define la arquitectura y los IDs de sus tensores; no implica que el checkpoint Qwen esté importado ni que el runtime ya ejecute matrices BF16.

## 1. Identidad y compatibilidad

Identificador ORMF: `QWEN2_DECODER_V1` (16 bytes ASCII).

Este perfil usa ORMF v1.2 y un bloque MODEL_CONFIG propio, QDC1. No usa ODC1 ni el grafo `ORION_DECODER_V1`. Los lectores deben seleccionar el parser usando el `architecture_id` exacto y rechazar combinaciones cruzadas.

ORION Decoder v1 conserva su semántica histórica: RoPE intercalado, sin bias Q/K/V y su mapa de tensores original. Qwen2 usa RoPE split-half, bias Q/K/V y un mapa semántico separado.

## 2. Bloque QDC1

El bloque MODEL_CONFIG es RAW, cuantización 0, flags de directorio 0, checksum SHA-256 y exactamente 32 bytes. Todos los valores multibyte son little-endian.

| Offset | Bytes | Campo | Regla |
|---:|---:|---|---|
| 0 | 4 | magic | ASCII `QDC\0` |
| 4 | 2 | major | 1 |
| 6 | 2 | minor | 0 |
| 8 | 2 | header_size | 32 |
| 10 | 2 | flags | exactamente `0x0007` |
| 12 | 4 | query_heads | mayor que cero |
| 16 | 4 | kv_heads | mayor que cero y divisor de query_heads |
| 20 | 4 | intermediate_size | mayor que cero |
| 24 | 4 | rope_theta | F32 finito y mayor que cero |
| 28 | 4 | rms_epsilon | F32 finito y mayor que cero |

Flags QDC1:

| Bit | Valor | Significado |
|---:|---:|---|
| 0 | 1 | RoPE split-half |
| 1 | 2 | Bias en Q, K y V |
| 2 | 4 | Embedding y LM head atados |
| 3..15 | reservado | Deben ser cero |

Esta revisión solo acepta el conjunto exacto de flags `0x0007`. No admite inferir una variante de arquitectura por ausencia de campos. `hidden_size`, `vocabulary_size`, `layer_count` y `max_context` proceden del encabezado ORMF. `head_dim = hidden_size / query_heads`; la división debe ser exacta y `head_dim` debe ser par.

La función de parseo valida además que la arquitectura sea QWEN2, que ORMF sea v1.1 y que el bloque MODEL_CONFIG esté referenciado.

## 3. Mapa semántico ORMF

Los pesos de matriz del checkpoint se conservan en BF16 (dtype ORMF 5, RAW, dos bytes por elemento). Las normas y biases se normalizan a F32 durante la futura importación: un valor BF16 es representable exactamente en F32. No se aplica cuantización ni se fusionan/transponen matrices.

Tensores globales:

| ID | Nombre lógico | Tipo | Forma |
|---:|---|---|---|
| 1 | token_embedding / LM head atado | BF16 | [V, H] |
| 2 | final_norm | F32 | [H] |

Para cada capa `l`, `base = 16 + 16*l`:

| ID | Offset | Nombre lógico | Tipo | Forma |
|---:|---:|---|---|---|
| base+0 | 0 | input_layernorm | F32 | [H] |
| base+1 | 1 | q_proj.weight | BF16 | [H, H] |
| base+2 | 2 | k_proj.weight | BF16 | [KV, H] |
| base+3 | 3 | v_proj.weight | BF16 | [KV, H] |
| base+4 | 4 | o_proj.weight | BF16 | [H, H] |
| base+5 | 5 | post_attention_layernorm | F32 | [H] |
| base+6 | 6 | gate_proj.weight | BF16 | [I, H] |
| base+7 | 7 | up_proj.weight | BF16 | [I, H] |
| base+8 | 8 | down_proj.weight | BF16 | [H, I] |
| base+9 | 9 | q_proj.bias | F32 | [H] |
| base+10 | 10 | k_proj.bias | F32 | [KV] |
| base+11 | 11 | v_proj.bias | F32 | [KV] |
| base+12..15 | 12..15 | reservado | — | — |

`KV = kv_heads × head_dim`.

El número exacto de descriptores es `2 + 12 × layer_count`. Los IDs 12..15 de cada bloque de 16 están reservados y el validador los rechaza si aparecen. Cada descriptor exige quantization 0 y `NO_SCALE_TENSOR`.

Como los pesos de embedding están atados, solo se representa un tensor de embedding. No se define una segunda matriz LM head. El futuro conversor deberá verificar el comportamiento real del checkpoint y rechazar pesos duplicados no equivalentes si la fuente los contiene.

El perfil fija SiLU/SwiGLU, RMSNorm pre-atención/pre-MLP, GQA causal y RoPE split-half. La semántica de cada operación no se deduce de las formas.

## 4. Dtype BF16 en ORMF

Se añade en ORMF v1.2 el código de dtype `5 = BF16`:

| dtype | quantization | codec ORX | stored_length | unpacked_length |
|---|---:|---|---|---|
| BF16 | 0 | RAW | element_count × 2 bytes | element_count × 2 bytes |

El parser ORMF v1.2 puede validar tamaño y estructura de un tensor BF16 sin expandirlo. Los lectores v1.0 y v1.1 deben rechazar dtype 5. Esta capacidad de formato no equivale a cómputo BF16: los kernels, embedding lookup, buffers del loader y la ejecución end-to-end BF16 siguen pendientes.

## 5. Perfil fijo de Qwen2.5-0.5B-Instruct

La revisión de referencia planificada es `Qwen/Qwen2.5-0.5B-Instruct`, SHA `7ae557604adf67be50417f59c2c2f167def9a775`.

Valores de configuración conocidos:

| Campo | Valor |
|---|---:|
| hidden_size | 896 |
| intermediate_size | 4.864 |
| layer_count | 24 |
| query_heads | 14 |
| kv_heads | 2 |
| head_dim | 64 |
| vocabulary_size | 151.936 |
| max_context | 32.768 |
| rope_theta | 1.000.000 |
| rms_epsilon | 1e-6 |
| tie_word_embeddings | true |

La dimensión KV es 128. Los IDs de control del tokenizer se validan por separado en el artefacto tokenizer; no son campos de QDC1.

## 6. Estado de implementación

Implementado en 0.0.1.31:
- parser y serializador QDC1;
- identidad QWEN2_DECODER_V1 separada de ORION_DECODER_V1;
- flags explícitos para RoPE split-half, QKV bias y embeddings atados;
- mapa ORMF de 12 tensores por capa, formas y tipos;
- rechazo de IDs reservados, dimensiones incorrectas, dtypes equivocados, bloques no RAW y configuración desconectada del manifiesto;
- tipo BF16 en ORMF v1.2 para validar tensores RAW de 16 bits.

Pendiente antes de cargar pesos:
- inspección y fijación del header Safetensors real para confirmar nombres, formas, alias y tied weights;
- kernels BF16 de matvec/embedding y soporte en el loader con buffers del llamador;
- conversión streaming desde Safetensors BF16 a los bloques ORX del mapa anterior;
- importación explícita del chat template;
- comparación golden de logits contra la referencia Qwen2;
- medición de RSS, TTFT, tokens/s y memoria en hardware identificado.

No se afirma todavía que Qwen2 pueda cargarse o ejecutarse desde ORX. ORION_DECODER_V1 permanece sin cambios.
