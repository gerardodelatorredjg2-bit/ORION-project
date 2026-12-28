# Forward de una capa decoder — ORION 0.0.1.13

Estado: implementación de referencia por token. No es todavía un modelo completo.

## Alcance

`decoder_layer_forward` conecta las operaciones ya disponibles en el runtime para ejecutar un token en una capa pre-norm:

1. Copia el hidden de entrada al buffer residual.
2. Aplica RMSNorm pre-atención.
3. Proyecta Q, K y V con pesos F32 row-major.
4. Aplica RoPE a Q y K en la posición absoluta.
5. Escribe K/V en la capa indicada de la KV cache.
6. Ejecuta GQA sobre el prefijo de esa capa, incluido el token actual.
7. Proyecta O y suma el primer residual.
8. Aplica RMSNorm pre-MLP.
9. Proyecta Gate y Up, calcula SiLU(Gate) × Up y proyecta Down.
10. Suma el residual del MLP y actualiza el hidden del llamador.

Las proyecciones son sin bias, tal como fija ORION Decoder Baseline v1. Todos los pesos son F32; no se hace carga ni conversión desde ORX en esta función.

## Contratos de pesos

Cada tensor es row-major y tiene exactamente estas dimensiones:

| Tensor | Forma |
|---|---|
| attention_norm | [H] |
| query_projection | [H, H] |
| key_projection | [Nkv × D, H] |
| value_projection | [Nkv × D, H] |
| attention_output | [H, H] |
| ffn_norm | [H] |
| gate_projection | [I, H] |
| up_projection | [I, H] |
| down_projection | [H, I] |

H es hidden_size, Nkv es kv_heads, D es head_dim e I es intermediate_size. Debe cumplirse H = query_heads × D, query_heads múltiplo de kv_heads y D par.

La función valida dimensiones y parámetros antes de modificar hidden. Cada kernel valida los valores de entrada que consume. No vuelve a recorrer todas las matrices de pesos para prevalidarlas en cada token; el cargador de modelo deberá validar cada bloque una sola vez al abrirlo.

## Scratch y memoria

El llamador reserva un DecoderLayerScratch y lo reutiliza para cada token:

| Buffer | Elementos |
|---|---:|
| residual | H |
| normalized | H |
| query | H |
| key | Nkv × D |
| value | Nkv × D |
| attention | H |
| scores | al menos contexto activo, F64 |
| gate | I |
| up | I |

El tamaño mínimo del scratch, en bytes, es:

`4 × (4H + 2NkvD + 2I) + 8C`

donde C es la capacidad de scores reservada. No incluye hidden externo, pesos, KV cache, tokenizer, allocator ni runtime. El runtime no reserva ni amplía estos buffers.

## Estado y recuperación

Las capas se invocan en orden ascendente para la misma posición. Cada append_layer produce una vista K/V provisional para GQA, pero no aumenta context_len.

La última capa llama commit_token solo después de completar su proyección O, residual, MLP y segundo residual. Así, un fallo numérico en la última capa no publica un token incompleto. Si cualquier capa falla después de escribir K/V, el llamador debe ejecutar discard_pending_token antes de reintentar; las capas vuelven a escribir la misma posición.

El hidden de entrada se copia a scratch y solo se reemplaza cuando el forward completo de esa capa termina. Si un kernel devuelve error, el hidden que recibió la llamada permanece intacto.

## Límites actuales

Esta función ejecuta una capa y un token, no toda la red. Todavía faltan:

- Un wrapper que recorra de forma segura todas las capas durante prefill y advance de AutoregressiveModel.
- Embedding inicial, RMSNorm final y cabeza de vocabulario.
- Carga de todos los tensores desde ORX y validación de sus formas frente al mapa ORMF.
- Integración completa del tokenizador OTK/OTV y del protocolo conversacional.
- Un checkpoint ORION entrenado, pruebas golden de texto y evaluación de calidad.

El benchmark `cargo bench -p orion-runtime --bench decoder_layer` usa pesos sintéticos y mide únicamente esta primitiva. Sus cifras no son velocidad de un modelo entrenado ni tokens/s de conversación.
