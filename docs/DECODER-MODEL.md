# Pila decoder y sesión autoregresiva

Estado: implementado en ORION 0.0.1.14 como runtime de referencia con pesos F32 aportados por el llamador. No incluye un checkpoint entrenado ni un loader ORX.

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

V es vocabulary_size, H es hidden_size, Nkv es kv_heads, D es head_dim e I es intermediate_size. Los pesos son F32 row-major y sin bias, como fija la especificación de esta referencia.

El constructor valida la configuración, los productos de dimensiones con checked arithmetic, cada longitud de tensor y todos los valores finitos. La verificación completa se realiza una vez, no en cada token.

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

- Loader ORX por bloques, comprobación de checksum de cada bloque y validación del mapa ORMF frente al grafo.
- Aplicación del MemoryBudget global a pesos, KV, tokenizer, logits y scratch antes de reservar.
- Integración de los bloques OTK/OTV con encode/decode y tokens de control.
- Protocolo de chat confiable que inserte los IDs especiales sin permitir que texto ordinario fabrique cabeceras.
- Fixture ORX reproducible y pruebas golden.
- Checkpoint entrenado, corpus con procedencia y licencias, evaluación de calidad y métricas reales.

No debe usarse el fixture sintético ni el benchmark de capas como evidencia de una IA conversacional o de que ORION funcione en 2 GiB.
