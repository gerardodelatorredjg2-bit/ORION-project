# Plan de importación Qwen2.5-0.5B-Instruct a ORION

Estado: candidato técnico para el primer modelo externo ejecutable. No es una selección definitiva del modelo de ORION ni un checkpoint importado. La referencia está fijada a `Qwen/Qwen2.5-0.5B-Instruct`, revisión `7ae557604adf67be50417f59c2c2f167def9a775`.

## 1. Fuente y límites de la decisión

El repositorio público declara licencia Apache-2.0, arquitectura `Qwen2ForCausalLM`, 0.49B parámetros, BF16, 24 capas, soporte multilingüe de 29+ idiomas y soporte de contexto de 32.768 tokens con generación indicada hasta 8.192 tokens. Los metadatos del Hub marcan `language: en`, mientras la descripción del modelo enumera también español y otros idiomas: por eso la calidad efectiva en español debe medirse con pruebas propias y no inferirse de los tags.

El checkpoint se usa como referencia de conversión/inferencia del runtime ORION. Sus pesos seguirían siendo pesos Qwen licenciados bajo sus términos, no pesos entrenados por ORION. El objetivo a largo plazo de un modelo propio puede utilizar este checkpoint como base de evaluación o para destilación, pero requiere una receta de entrenamiento y publicación separada.

## 2. Configuración fijada

Valores leídos de `config.json` de la revisión indicada:

| Campo | Valor |
|---|---:|
| Arquitectura | `Qwen2ForCausalLM` |
| `hidden_size` | 896 |
| `intermediate_size` | 4.864 |
| `num_hidden_layers` | 24 |
| `num_attention_heads` | 14 |
| `num_key_value_heads` | 2 |
| `head_dim` | 64 |
| `vocab_size` | 151.936 |
| `max_position_embeddings` | 32.768 |
| `rope_theta` | 1.000.000 |
| `rms_norm_eps` | 1e-6 |
| `hidden_act` | SiLU |
| `tie_word_embeddings` | true |
| dtype publicado | BF16 |
| BOS | 151.643 |
| EOS | 151.645 |
| PAD | 151.643 |

El modelo usa GQA: 14 cabezas Q comparten 2 cabezas KV. La dimensión KV por capa es 128.

## 3. Diferencias con ORION Decoder v1

ORION Decoder v1 conserva sus pesos y semántica actuales:
- RoPE de pares intercalados;
- proyecciones Q/K/V sin bias;
- matrices F32 o TERNARY5;
- embedding y LM head compartidos;
- configuración ODC v1 con layout de RoPE implícito intercalado.

Qwen2 requiere:
- RoPE split-half: el vector se divide en dos mitades y cada par se forma entre la dimensión i y i + head_dim/2;
- bias en Q, K y V; la proyección O no lleva bias;
- pesos BF16 en el checkpoint;
- configuración exacta de theta, epsilon, cabezas y vocabulario;
- embedding y LM head atados.

La revisión 0.0.1.30 añade ya el soporte matemático de split-half y bias Q/K/V al bloque decoder. El loader ORX v1 sigue fijando RoPE intercalado y bias ausente; no debe reinterpretar silenciosamente un modelo v1 como Qwen.

## 3.1. Progreso del contrato ORION 0.0.1.31

El runtime ya define el ID independiente `QWEN2_DECODER_V1` y el bloque QDC1. Desde ORION 0.0.1.33, el decoder CPU también ejecuta matrices BF16 y lookup de embedding BF16 sin expandir la matriz completa; esta primitiva no implica que el loader Qwen2 esté conectado. Sus flags obligatorios seleccionan split-half, bias Q/K/V y embeddings atados. El mapa ORMF reserva doce tensores por capa: siete matrices BF16, dos normas F32 y tres biases F32. Los IDs de bias ocupan posiciones explícitas separadas de las escalas TERNARY5 que usa ORION V1.

ORMF v1.2 reconoce BF16 como dtype 5 y valida bloques RAW de dos bytes por elemento; v1.0/v1.1 siguen rechazando ese dtype. `orion-runtime::qwen2::validate_qwen2_tensor_map` comprueba dimensiones, tipos, IDs, conteo, tamaños y configuración vinculada al manifiesto. Desde 0.0.1.33, `MatrixWeights`, matvec y embedding lookup ya ejecutan BF16 en el decoder CPU sin expansión permanente. Lo que sigue pendiente es extender el loader Qwen2 para leer y enlazar esos buffers BF16 desde ORX; aún no hay un artefacto ORX Qwen.

## 4. Próximos requisitos para una conversión fiel

1. Inspeccionar el header Safetensors real de la revisión fijada y confirmar nombres, dimensiones, dtypes, posibles alias y la representación efectiva de los embeddings atados.
2. [x] Añadir matvec y embedding lookup BF16 en el decoder CPU, con validación de NaN/Inf y sin expansión global (ORION 0.0.1.33). Sigue pendiente ampliar los buffers caller-owned del loader Qwen2.
3. Implementar el mapeo de los nombres fuente a los IDs QDC1/ORMF definidos en [QWEN2-DECODER-1](../specifications/QWEN2-DECODER-1.md), con conversión exacta BF16→F32 para normas y biases.
4. Construir ORX por streaming sin cargar el checkpoint completo en RAM; importar el chat template por una capa independiente de OTK/OTV.
5. Comparar logits de prefijos cortos contra Transformers Qwen2 para validar RMSNorm, RoPE, biases, GQA y embedding/LM head atados.
6. Solo después generar un artefacto ORX completo y medir inferencia offline, memoria, TTFT y tokens/s.

Los puntos de arquitectura, configuración QDC1, mapa semántico y dtype BF16 en ORMF v1.2 se implementaron en 0.0.1.31; los kernels BF16 de matvec/embedding se añadieron en 0.0.1.33. Sigue pendiente el loader Qwen2, la conversión Safetensors y la integración end-to-end. No se deben fusionar o transponer QKV ni cuantizar pesos sin una especificación y tests de logits contra la referencia.

## 5. Presupuesto de memoria preliminar

El Hub informa 494.032.768 parámetros BF16, equivalentes a 988.065.536 bytes de valores BF16 si se almacenan dos bytes por parámetro (aprox. 942 MiB).

ORION guarda actualmente la KV cache en F32. Para 24 capas, 2 cabezas KV, dimensión 64, ambas matrices K/V y 8.192 tokens:

`24 × 8.192 × 2 × 64 × 2 × 4 = 201.326.592 bytes` (192 MiB).

Para 32.768 tokens serían 805.306.368 bytes (768 MiB). La suma BF16 + KV F32 sería aproximadamente 1.107 MiB a 8.192 tokens o 1.710 MiB a 32.768 tokens, antes de buffers de scratch, tokenizer, logits, asignador, runtime y sistema operativo. Esto es solo un presupuesto aritmético; no demuestra que el proceso completo quepa en 2 GiB.

Convertir todo el checkpoint a F32 ocuparía 1.976.131.072 bytes, antes de KV y del resto del proceso. Por eso se necesita una ruta BF16 nativa o una política mixta/quantized validada antes de reclamar compatibilidad con 2 GiB.

## 6. Criterios de aceptación de la importación

- Todas las dimensiones, IDs y dtypes del tensor map concuerdan con los headers Safetensors.
- Los bias Q/K/V tienen la longitud correcta y se aplican después de sus matvec.
- RoPE split-half se compara numéricamente con la referencia.
- Los embeddings y el LM head utilizan exactamente los mismos pesos atados.
- Los logits ORION de golden prompts coinciden con la referencia dentro de tolerancias publicadas.
- El archivo ORX pasa checksum, parser, límites, manifiesto y tests adversariales.
- La sesión funciona completamente offline.
- RSS pico, TTFT, tokens/s y contexto se miden en hardware identificado.
- Calidad en español y demás idiomas se evalúa independientemente del rendimiento del tokenizador.

## Referencias

- Modelo y licencia: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- Configuración fijada: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json
- Configuración del tokenizer y chat template: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer_config.json
- Implementación Qwen2 en Transformers: https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen2
