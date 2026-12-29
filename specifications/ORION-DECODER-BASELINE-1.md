# ORION Decoder Baseline v1

Estado: **arquitectura candidata de referencia**, no arquitectura final seleccionada ni modelo entrenado.\n\nLa revisión V1 fija RoPE intercalado y proyecciones Q/K/V sin bias. Las primitivas `SplitHalf` y bias opcional introducidas en 0.0.1.30 amplían el runtime para futuras arquitecturas, pero no cambian el significado ni la configuración de los artefactos `ORION_DECODER_V1`.

Identificador ORMF: `ORION_DECODER_V1` (16 bytes ASCII, sin terminador NUL).\n\nEl perfil separado `QWEN2_DECODER_V1` y su bloque QDC1 se especifican en [QWEN2-DECODER-1](QWEN2-DECODER-1.md). No deben interpretarse como una revisión de ODC1 ni cambiar los pesos/configuraciones de ORION_DECODER_V1.

## Propósito

Definir un grafo pequeño, determinista y comprobable para tener una referencia ejecutable contra la que comparar arquitecturas recurrentes e híbridas. Se elige un decoder-only Transformer porque sus operaciones y formas son sencillas de auditar y porque permite reutilizar las primitivas actuales de RMSNorm, SiLU×Up, embedding y generación. Esta elección **no afirma** que sea la mejor arquitectura para 2 GiB ni descarta RWKV/Mamba.

## Configuración

El bloque ORMF v1 proporciona:

- `vocabulary_size = V`
- `hidden_size = H`
- `layer_count = L`
- `max_context = C`

La configuración de arquitectura define además:

- `query_heads = Nq`
- `kv_heads = Nkv`
- `intermediate_size = I`
- `rope_theta = 10000.0`
- `rms_epsilon = 1e-5`

Restricciones obligatorias:

- H > 0, L > 0, C > 0, V > 0, I > 0.
- H es divisible por Nq.
- Nq es divisible por Nkv.
- `head_dim = H / Nq` debe ser par para RoPE.
- Nkv > 0 y Nkv <= Nq.
- Las multiplicaciones de dimensiones y bytes deben comprobarse con operaciones checked antes de reservar memoria.

## Grafo por token

Cada bloque aplica, en este orden:

1. RMSNorm pre-atención.
2. Proyecciones Q, K y V sin bias.
3. RoPE a Q y K según la posición absoluta del token.
4. Atención causal con agrupación de cabezas GQA y máximo C tokens. Para una consulta en posición t se usa únicamente el prefijo K/V [0..=t]; scores = Q·Kᵀ / sqrt(head_dim), seguido de softmax estable.
5. Proyección de salida y suma residual.
6. RMSNorm pre-MLP.
7. Proyecciones Gate y Up; aplicar SiLU(Gate) × Up.
8. Proyección Down y suma residual.

Después de L bloques:

1. RMSNorm final.
2. Proyección de vocabulario usando la matriz de embeddings compartida (tied embeddings); no se almacena una segunda matriz LM head.

No hay dropout en inferencia. La máscara causal nunca permite leer posiciones futuras. La primera referencia almacena activaciones y acumulaciones en f32; las variantes cuantizadas serán especificaciones posteriores.

## Mapa de tensores ORMF

Todos los tensores son row-major. La forma se expresa como dimensiones ORMF en el mismo orden indicado. Los bloques de datos v1 de esta referencia usan F32 + RAW + cuantización 0.

| ID | Nombre | Forma | Elementos |
|---:|---|---|---:|
| 1 | token_embedding | [V, H] | V × H |
| 2 | final_norm | [H] | H |

Para cada capa `l` en `0..L`, sea `base = 16 + 16*l`. El número exacto de tensores requeridos en v1 es `2 + 9*L`:

| ID | Nombre | Forma |
|---:|---|---|
| base+0 | attn_norm | [H] |
| base+1 | q_proj | [H, H] |
| base+2 | k_proj | [Nkv × head_dim, H] |
| base+3 | v_proj | [Nkv × head_dim, H] |
| base+4 | o_proj | [H, H] |
| base+5 | ffn_norm | [H] |
| base+6 | gate_proj | [I, H] |
| base+7 | up_proj | [I, H] |
| base+8 | down_proj | [H, I] |

Los IDs restantes del bloque de 16 quedan reservados para extensiones y no se deben reutilizar en v1. El orden de los descriptores en el MANIFEST debe seguir el orden ascendente de tensor_id requerido por ORMF.


## Semántica exacta de RoPE y GQA

RoPE usa pares de dimensiones adyacentes. Para el par i, la frecuencia es `theta^(-2*i/head_dim)` y el ángulo para la posición absoluta t es `t * frequency`. Cada par (x,y) se transforma como (x*cos - y*sin, x*sin + y*cos). La misma posición y theta se aplican a Q y K antes de calcular atención. La implementación de referencia usa theta=10000 y head_dim par.

En GQA, query heads y KV heads usan layout contiguo por cabeza. Cada query head h toma la KV head `h / (Nq/Nkv)`. Cada token de consulta calcula un score por posición del prefijo causal activo, aplica escala `1/sqrt(head_dim)`, softmax estable y suma ponderada de V. La primitiva incremental no conoce posiciones futuras: la aplicación solo le entrega el prefijo válido. El scratch temporal contiene context_len scores f64 y se reutiliza para cada query head.

## Estado de atención y memoria

La KV cache tiene capacidad fija para C posiciones, L capas, Nkv cabezas KV y dimensión D por cabeza:

`kv_cache_bytes = 2 × L × C × Nkv × D × sizeof(f32)`

La memoria de pesos de esta referencia es `4 × parameter_count` bytes, antes del directorio, tokenizer, scratch y buffers del proceso. Este formato F32 es una referencia de corrección, no la opción de despliegue para dispositivos de 2 GiB. Los perfiles de memoria deben rechazar reservas que excedan el presupuesto, no reducir contexto silenciosamente.

El estado de posición se reinicia por sesión. Si el prompt supera C tokens, la ejecución devuelve error antes de modificar el estado. La política de sliding-window queda fuera de v1.


## Ejecución incremental de una capa

La referencia implementa decoder_layer_forward para un token y una capa. El orden es:

1. Copiar hidden al buffer residual proporcionado por el llamador.
2. RMSNorm pre-atención y proyecciones Q, K, V con matrices F32 row-major o TERNARY5 packed row-major y escalas F32 por fila.
3. Aplicar RoPE a Q y K en la posición absoluta del token.
4. Escribir K/V en la capa correspondiente de la KV cache y obtener su vista de prefijo.
5. Ejecutar GQA causal incremental sobre ese prefijo.
6. Proyectar O y sumar el residual.
7. Aplicar RMSNorm pre-MLP, proyectar Gate/Up, calcular SiLU(Gate)×Up, proyectar Down y sumar el segundo residual.
8. Si se trata de la última capa, confirmar la posición KV después de completar el paso 7.

El hidden visible para la siguiente capa se actualiza solo si todos los kernels de la capa actual terminan correctamente. Si se produce un error después de escribir K/V, el token queda pendiente y el llamador debe descartar esa escritura antes de reintentar. La última capa llama commit_token únicamente después del forward completo. Los buffers scratch son explícitos; no se asignan dentro de decoder_layer_forward.

### Contrato de la KV cache incremental

La implementación de referencia almacena dos buffers F32 prestados por el llamador, cada uno de tamaño exacto L × C × Nkv × D. Su layout físico es [layer, max_context, kv_heads, head_dim]. No reserva, amplía ni limpia los buffers.

Para cada nuevo token, las capas deben llamar append_layer en orden 0, 1, ..., L-1. La vista devuelta contiene el prefijo de la capa incluyendo la posición actual, de modo que GQA pueda procesarlo inmediatamente. append_layer no confirma el contexto global: después de que la última capa completa atención, MLP y residuales, el modelo debe llamar explícitamente `commit_token`. Si falla la ejecución en cualquier capa, `discard_pending_token` vuelve a habilitar la misma posición para reescritura completa; `reset` vuelve a la posición cero y conserva la capacidad. Las posiciones fuera del prefijo confirmado no son datos válidos.

La longitud del vector K y del vector V por append es exactamente Nkv × D. Se rechazan NaN e infinito antes de copiar. El llamador debe calcular kv_cache_required_bytes y comprobar el MemoryBudget total antes de asignar los buffers. La caché comprueba overflow aritmético y el tamaño exacto de los slices, pero no asigna memoria ni administra el presupuesto por sí sola.

## Representación de matrices TERNARY5

Para una matriz de R filas y C columnas, el flujo lógico es row-major y continuo entre filas. Cinco valores ternarios {-1, 0, +1} se codifican en un byte TERNARY5; el tamaño exacto del flujo es `ceil(R × C / 5)` bytes. No hay padding entre filas; solo se permite padding neutro al final del tensor.

Cada fila de salida tiene una escala F32. El descriptor TERNARY referencia el tensor de escalas mediante scale_tensor_id; este debe ser F32, rank 1, longitud R y quantization=0. El descriptor TERNARY usa quantization=1 y el bloque ORX usa codec TERNARY5. El quantization del directorio debe coincidir con el descriptor. Normas y sesgos (no se usan bias en este baseline) siguen en F32.

El loader valida todos los códigos y el padding al construir OrionDecoder. Durante inferencia, matvec y embedding lookup leen el flujo packed y multiplican por las escalas sin materializar matrices F32. El runtime no afirma que el camino escalar sea más rápido que F32: hacen falta benchmarks comparativos en hardware físico.

## Compatibilidad y validación

Un cargador conforme debe validar antes de ejecutar:

- `architecture_id` exacto.
- Cantidad, IDs y formas de todos los tensores requeridos.
- Ausencia de IDs duplicados y de tensores requeridos ausentes.
- Normas/escalas en F32 RAW con quantization=0; matrices en F32 RAW o TERNARY5 con codec y quantization coherentes, escalas F32 por fila cuando corresponda y longitud exacta de bytes.
- `parameter_count` y todos los productos de dimensiones sin overflow.
- Todos los pesos finitos antes de iniciar la generación.
- La suma de memoria de pesos, KV cache y scratch contra el presupuesto asignado.

Los tensores desconocidos con IDs reservados de extensión se rechazan en esta revisión. No hay fallback silencioso.

## Fuera de alcance

En ORION 0.0.1.14 el runtime implementa OrionDecoder y OrionDecoderSession. En 0.0.1.15 el loader ORX conecta el decoder con OTK/OTV y valida ORMF/ODC1. En 0.0.1.16 se admiten matrices F32 o TERNARY5 packed con un tensor F32 de escala por fila; el kernel consume bytes packed sin expansión permanente. El fixture sintético carga embedding y Q ternarios y genera EOS a través del decoder real. No existe un checkpoint entrenado; la prueba no demuestra calidad conversacional, velocidad ni RSS de un modelo real.

## Configuración ODC1 en ORX

Los modelos ORION_DECODER_V1 usan un bloque MODEL_CONFIG (ID ORX 0x0006) de exactamente 32 bytes, al que apunta ORMF v1.1 en bytes 68..72. Todos los campos multibyte son little-endian:

| Offset | Bytes | Campo | Regla |
|---:|---:|---|---|
| 0 | 4 | magic | `ODC\\0` |
| 4 | 2 | major | 1 |
| 6 | 2 | minor | 0 |
| 8 | 2 | header_size | 32 |
| 10 | 2 | flags | 0 |
| 12 | 4 | query_heads | mayor que cero |
| 16 | 4 | kv_heads | mayor que cero y divisor de query_heads |
| 20 | 4 | intermediate_size | mayor que cero |
| 24 | 4 | rope_theta | F32 finito, mayor que cero |
| 28 | 4 | rms_epsilon | F32 finito, mayor que cero |

El loader deriva `head_dim = hidden_size / query_heads`; exige división exacta y dimensión par. También exige que el bloque sea RAW, cuantización 0, flags 0 y checksum SHA-256.
