# Carga de ORION Decoder Baseline desde ORX

Estado: implementado en ORION 0.0.1.16 para F32 RAW y TERNARY5 packed. No existe aún un checkpoint entrenado.

## Flujo recomendado

1. Abrir el archivo con `OrxReader::open` o `OrxReader::open_with_limits`. El lector carga solo el encabezado y el directorio.
2. Proporcionar buffers pequeños para MANIFEST y ODC1 y llamar `inspect_decoder_load_requirements`.
3. Revisar las capacidades devueltas y compararlas con el presupuesto real del dispositivo antes de reservar los buffers grandes.
4. Reservar `weight_buffer_elements` F32, `packed_weight_buffer_bytes` bytes packed, un buffer de bloque de al menos `tensor_buffer_bytes`, buffers para OTK/OTV y dos buffers KV de `kv_buffer_elements_each` elementos cada uno.
5. Llamar `load_decoder_artifact`. El loader vuelve a validar metadatos, lee el tokenizer, verifica todos los bloques de pesos y llena dos storages del llamador: F32 para normas/escalas y bytes para matrices TERNARY5.
6. Crear el modelo con `OrionDecoder::new(artifact.config, artifact.weights.as_decoder_weights())`.
7. Crear una sesión con KV y scratch externos y ejecutar `generate_into`.

El archivo ORX no se materializa completo en RAM. El lector necesita un origen `Read + Seek`. El llamador mantiene los buffers prestados vivos mientras use el artefacto y el modelo.

## Checks y límites

El loader exige:

- ORMF v1.1 y `architecture_id = ORION_DECODER_V1`.
- Un único bloque MODEL_CONFIG referenciado por el manifiesto.
- ODC1 exacto de 32 bytes, con versión, tamaño, flags y parámetros numéricos válidos.
- Un único bloque TOKENIZER y TOKEN_VOCAB, ambos RAW y con SHA-256.
- EOS definido en OTK/OTV y un tamaño de vocabulario coincidente con ORMF.
- Exactamente `2 + 9 × layer_count` tensores con IDs canónicos.
- Formas compatibles con embedding, RMSNorm, Q/K/V/O y SwiGLU de cada capa.
- Normas y escalas: F32 little-endian, codec RAW, cuantización cero y sin escala.
- Matrices: F32 RAW sin escala, o TERNARY5 (dtype TERNARY, quantization=1, codec TERNARY5) con un tensor F32 de escala por fila.
- El campo quantization del directorio ORX debe coincidir con el descriptor ORMF.
- Checksum SHA-256 en MANIFEST, MODEL_CONFIG, TOKENIZER, TOKEN_VOCAB y todos los TENSOR_DATA usados.
- Todos los pesos finitos y parámetro_count idéntico a la suma de los descriptores.

No acepta todavía F16 ni I8 en el mapa ejecutable. Las matrices TERNARY5 se almacenan packed y no se expanden a F32. El loader no hace fallback ni transforma silenciosamente formatos desconocidos.

SHA-256 detecta corrupción y discrepancias del archivo; no autentica el origen. La verificación de firma/procedencia queda para una futura capa de distribución segura.

## Bloque ODC1

ID de bloque ORX: `0x0006`. El manifiesto ORMF v1.1 apunta a él mediante bytes 68..72.

| Offset | Bytes | Campo |
|---:|---:|---|
| 0 | 4 | Magic `ODC\\0` |
| 4 | 2 | Major = 1 |
| 6 | 2 | Minor = 0 |
| 8 | 2 | Header size = 32 |
| 10 | 2 | Flags = 0 |
| 12 | 4 | query_heads |
| 16 | 4 | kv_heads |
| 20 | 4 | intermediate_size |
| 24 | 4 | rope_theta, F32 little-endian |
| 28 | 4 | rms_epsilon, F32 little-endian |

`head_dim` se deriva de `hidden_size / query_heads`; el cociente debe ser exacto y par. `kv_heads` debe dividir `query_heads`.

## Memoria informada

`DecoderLoadRequirements` devuelve tamaños por separado:

- MANIFEST, ODC1, OTK y OTV.
- Mayor bloque individual de pesos que necesita el scratch de lectura.
- Elementos y bytes de almacenamiento F32 para normas y escalas.
- Bytes de almacenamiento TERNARY5 packed para matrices cuantizadas.
- Elementos por buffer K/V y bytes totales de KV.
- Elementos F32/F64 y bytes de scratch de una sesión.

La estimación no incluye el allocator, estructuras del runtime, directorio ORX, buffers de logits/salida, pila del hilo, sistema operativo ni otros procesos. Tampoco mide RSS. El consumidor debe sumar los componentes relevantes y dejar margen; no debe interpretar el perfil de 2 GiB como una garantía.

El loader reserva un pequeño `Vec` de descriptores para las capas. Las matrices de pesos, tokenizer, scratch y KV permanecen en buffers que controla el llamador.

## Fixture end-to-end

La prueba del workspace construye un ORX reproducible con 257 tokens, un decoder de una capa y 1 397 parámetros lógicos sintéticos (incluye normas y escalas). La fixture almacena 353 floats F32 y 210 bytes TERNARY5 packed. Inspecciona requisitos, carga OTK/OTV y los pesos mixtos, verifica que embedding y Q siguen packed, codifica/decodifica UTF-8, crea OrionDecoder y genera EOS mediante `generate_into`.

Otra prueba altera un byte de un bloque TENSOR_DATA y verifica que la carga falla por SHA-256.

Esto demuestra que los formatos y las piezas del runtime están conectados. No demuestra capacidad lingüística, calidad, rendimiento de un checkpoint ni ejecución dentro de 2 GiB. Para eso hacen falta pesos entrenados, evaluación y mediciones en hardware real.
