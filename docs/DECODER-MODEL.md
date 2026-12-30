# Pila decoder y sesión autoregresiva

Estado: la pila base se implementó en ORION 0.0.1.14 y su ruta de carga ORX en 0.0.1.15. En 0.0.1.33 admite matrices F32, BF16 y TERNARY5 packed con una escala F32 por fila. Los pesos BF16 se ejecutan desde almacenamiento de 16 bits sin expansión permanente a F32. No incluye un checkpoint entrenado ni el loader QWEN2_DECODER_V1 completo.

## Flujo de ejecución

`OrionDecoder` mantiene una referencia inmutable a los tensores del modelo. Al construirse, comprueba la configuración, las dimensiones row-major exactas y que todos los valores de pesos sean finitos.

`OrionDecoder::create_session` recibe los buffers mutables del llamador y crea una `KvCache` fija. La sesión implementa `AutoregressiveModel`:

1. `prefill(prompt, logits)` reinicia la caché y procesa los IDs del prompt en orden, conservando los logits del último token.
2. Para cada token, obtiene su embedding de la tabla compartida.
3. Recorre las capas en orden con `decoder_layer_forward`.
4. Aplica RMSNorm final y proyecta a vocabulario con la propia matriz de embeddings (tied LM head).
5. `advance(token_id, logits)` procesa el token generado en la siguiente posición de contexto.
6. `reset` conserva la capacidad de los buffers y reinicia la longitud de contexto.

El bucle `generate_into` existente puede usar esta sesión sin cambiar su interfaz ni conocer la arquitectura.

## Contrato de tensores

La pila implementa ORION Decoder Baseline v1. Las formas son:

| Tensor | Forma |
|---|---|
| token_embeddings | [V, H] |
| final_norm | [H] |
| attention_norm | [H] por capa |
| query_projection / attention_output | [H, H] por capa |
| key_projection / value_projection | [Nkv × D, H] por capa |
| ffn_norm | [H] por capa |
| gate_projection / up_projection | [I, H] por capa |
| down_projection | [H, I] por capa |

V es vocabulary_size, H es hidden_size, Nkv es kv_heads, D es head_dim e I es intermediate_size. Las normas y escalas son F32; cada matriz puede ser F32 row-major, BF16 row-major o TERNARY5 packed row-major con un factor F32 por fila. BF16×F32 se convierte peso a peso durante el matvec y acumula en F64. El embedding BF16 convierte únicamente la fila seleccionada. No se usan bias en esta referencia.

El constructor valida la configuración, los productos de dimensiones con checked arithmetic, cada longitud de tensor y todos los valores finitos. Para TERNARY5 también valida una vez los códigos base-3 y el padding neutro final. El hot path por token no vuelve a escanear todas las matrices; procesa los grupos packed directamente.

## Almacenamiento matricial

`MatrixWeights::F32` conserva una matriz row-major F32. `MatrixWeights::Ternary5` contiene el flujo continuo TERNARY5 y un slice de escalas F32, una por fila. El embedding es también la cabeza LM tied y puede usar cualquiera de los dos almacenamientos.

Para R filas y C columnas:
- F32: `4 × R × C` bytes.
- TERNARY5: `ceil(R × C / 5) + 4 × R` bytes para pesos y escalas.

El payload ternario es 5 valores por byte (1.6 bits por peso), más las escalas. El ahorro total depende del tamaño de las filas y de cuántas matrices se cuantizan. KV cache, activaciones, scratch, logits, normas y escalas siguen en F32. Esta fórmula es un cálculo de almacenamiento, no una medición de RSS.

## Buffers y RAM

El llamador reserva K y V con:

`kv_cache_required_elements(L, C, Nkv, D) = L × C × Nkv × D`

elementos F32 por cada buffer. El total de bytes de KV es:

`2 × L × C × Nkv × D × sizeof(f32)`

El scratch de sesión contiene:
- hidden y final_normalized: H elementos F32 cada uno;
- scratch de capa: 4H + 2(Nkv × D) + 2I elementos F32;
- scores de atención: C elementos F64.

Así, el scratch requerido por esta implementación suma:

`4 × (6H + 2NkvD + 2I) + 8C` bytes.

El cálculo no incluye pesos, tokenizer, buffers de logits/salida, allocator, runtime, sistema operativo ni memoria de otras aplicaciones. No es una medición RSS. Los slices scratch y KV se deben proporcionar con almacenamiento disjunto y tamaños exactos; el constructor rechaza capacidades incorrectas.

La implementación no asigna ni amplía memoria durante el forward. La sesión conserva el cache en buffers prestados. Si una operación falla después de comenzar a escribir el token actual, la sesión completa se reinicia para no dejar una posición KV ambigua; el llamador puede volver a ejecutar prefill.

## Pruebas y límites

Las pruebas cubren:
- validación de formas y pesos no finitos;
- scratch insuficiente rechazado antes del forward;
- prompt vacío, IDs inválidos y límite de contexto;
- recorrido de dos capas y avance incremental;
- reset de sesión;
- integración real de la interfaz con `generate_into`.

Los tests usan pesos sintéticos diminutos y deterministas. Demuestran que las operaciones están conectadas y que el contrato funciona, no que el modelo sepa conversar ni que el diseño tenga calidad suficiente.

## Trabajo pendiente

- Comparar cuantización TERNARY5 contra F32 con métricas de velocidad y memoria en hardware físico.
- Integración de un protocolo de chat con tokens de control verificados y reglas anti-spoofing.
- Aplicación de la política MemoryBudget de proceso completo y medición de RSS real.
- SIMD para TERNARY5 solo si benchmarks en hardware real muestran beneficio adicional.
- Checkpoint entrenado, corpus con procedencia y licencias, evaluación de calidad y métricas reales.

No debe usarse el fixture sintético ni el benchmark de capas como evidencia de una IA conversacional o de que ORION funcione en 2 GiB.
