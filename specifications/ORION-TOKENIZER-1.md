# ORION Tokenizer v1 — OTK / OTV

Estado: especificación experimental introducida en ORION 0.0.1.8. El formato es propio de ORION y no es compatible directamente con archivos tokenizer.json ni SentencePiece protobuf.

## 1. Objetivos

La primera versión prioriza:
- cobertura completa de los 256 valores de byte;
- round-trip exacto de UTF-8, acentos, emojis, símbolos y texto técnico;
- reglas de fusión deterministas;
- lectura de vocabulario sin copiar el payload;
- codificación y decodificación con buffers proporcionados por el llamador;
- independencia de red y de servicios externos durante inferencia.

El algoritmo elegido como referencia es byte-level BPE. No se afirma que sea mejor que Unigram para español: esa comparación requiere un corpus permitido, modelos entrenados bajo presupuestos iguales y mediciones de tokens/byte, latencia y memoria.

## 2. Bloques ORX

Un modelo ORX puede incluir dos bloques separados:
- TOKENIZER (tipo ORX 0x0003): parámetros, fusiones y tokens especiales.
- TOKEN_VOCAB (tipo ORX 0x0004): strings de tokens en orden de ID.

Ambos bloques OTK/OTV se almacenan con codec RAW y quantization=0. Sus checksums se validan mediante el lector ORX cuando se leen dichos bloques.

El tokenizador no se guarda dentro del MANIFEST. ORMF contiene los índices de ambos bloques; el modelo loader resuelve esos índices, lee los dos bloques bajo límites y llama al parser ByteBpeTokenizer.

## 3. Convenciones

- Enteros multibyte little-endian.
- Los offsets de OTV son relativos al comienzo del payload de strings.
- Ningún campo reservado puede ser distinto de cero.
- UTF-8 se conserva como bytes; la normalización es identidad.
- IDs de token empiezan en cero.
- Los tokens byte base ocupan IDs 0..255 y cada token contiene exactamente el byte cuyo valor coincide con el ID.
- Los merges ocupan después IDs 256..(256+merge_count-1).
- Los tokens especiales ocupan el rango final, ordenados por kind.
- Los tokens especiales no se insertan automáticamente al codificar texto normal.

## 4. Bloque TOKENIZER — OTK v1

El encabezado ocupa 40 bytes.

| Offset | Bytes | Campo | Valor / regla |
|---:|---:|---|---|
| 0 | 4 | magic | ASCII \`OTK\\0\` |
| 4 | 2 | major | 1 |
| 6 | 2 | minor | 0 |
| 8 | 2 | header_size | 40 |
| 10 | 1 | algorithm | 1 = byte-level BPE |
| 11 | 1 | normalization | 0 = identidad |
| 12 | 4 | base_byte_count | 256 |
| 16 | 4 | vocab_count | 256 + merge_count + special_count |
| 20 | 4 | merge_count | 0..=65 280 |
| 24 | 4 | special_count | 0..=13 |
| 28 | 2 | merge_record_size | 16 |
| 30 | 2 | special_record_size | 8 |
| 32 | 4 | flags | 0 |
| 36 | 4 | reserved | 0 |

Después del encabezado aparecen primero todos los registros de merge y después todos los registros de tokens especiales. La longitud exacta es:

\`40 + merge_count * 16 + special_count * 8\`

### 4.1. Registro de merge — 16 bytes

| Offset | Bytes | Campo | Regla |
|---:|---:|---|---|
| 0 | 4 | left_id | ID del token izquierdo |
| 4 | 4 | right_id | ID del token derecho |
| 8 | 4 | result_id | 256 + rango de prioridad |
| 12 | 4 | reserved | 0 |

Los registros se ordenan estrictamente por el par \`(left_id, right_id)\`, no por prioridad. Los pares son únicos. \`result_id\` es una permutación exacta del rango 256..(256+merge_count-1), sin repeticiones. Los padres deben tener IDs menores que el resultado.

El rango de \`result_id\` determina la prioridad de BPE: el rango más bajo se aplica primero. El token resultante está definido por los bytes exactos de la concatenación de los tokens izquierdo y derecho.

### 4.2. Registro de token especial — 8 bytes

| Offset | Bytes | Campo | Regla |
|---:|---:|---|---|
| 0 | 2 | kind | Enumeración 1..13 |
| 2 | 2 | reserved | 0 |
| 4 | 4 | token_id | 256 + merge_count + índice del registro |

Los kinds canónicos son:

| Kind | Nombre | Texto |
|---:|---|---|
| 1 | BOS | \`<|bos|>\` |
| 2 | EOS | \`<|eos|>\` |
| 3 | PAD | \`<|pad|>\` |
| 4 | UNKNOWN | \`<|unk|>\` |
| 5 | USER | \`<|user|>\` |
| 6 | ASSISTANT | \`<|assistant|>\` |
| 7 | SYSTEM | \`<|system|>\` |
| 8 | TOOL | \`<|tool|>\` |
| 9 | IM_START | \`<|im_start|>\` |
| 10 | IM_SEP | \`<|im_sep|>\` |
| 11 | IM_END | \`<|im_end|>\` |
| 12 | TOOL_CALL | \`<|tool_call|>\` |
| 13 | TOOL_RESULT | \`<|tool_result|>\` |

Los registros deben estar estrictamente ordenados por kind y los bytes del vocabulario para su token_id deben coincidir exactamente con el texto canónico. UNKNOWN es opcional: la cobertura byte-level hace que no se necesite para texto UTF-8 arbitrario.

## 5. Bloque TOKEN_VOCAB — OTV v1

El encabezado ocupa 16 bytes.

| Offset | Bytes | Campo | Valor / regla |
|---:|---:|---|---|
| 0 | 4 | magic | ASCII \`OTV\\0\` |
| 4 | 2 | major | 1 |
| 6 | 2 | minor | 0 |
| 8 | 2 | header_size | 16 |
| 10 | 2 | record_size | 8 |
| 12 | 4 | token_count | Debe coincidir con OTK |

Sigue una tabla de \`token_count\` registros de 8 bytes, ordenados por ID:

| Offset | Bytes | Campo | Regla |
|---:|---:|---|---|
| 0 | 4 | offset | Offset dentro del payload de strings |
| 4 | 4 | length | Longitud positiva en bytes |

Tras la tabla se almacena el payload de strings concatenados. Los offsets deben ser contiguos, ascendentes, sin huecos ni solapamientos, empezando en cero. La suma de longitudes debe ser idéntica al tamaño del payload.

Los tokens base son un byte cada uno. Los tokens merge pueden contener bytes UTF-8 parciales si la fusión corta un carácter multibyte; esto es válido porque la unidad de codificación es el flujo de bytes, no cada fragmento como string Unicode independiente. El decode final reconstruye los bytes del texto original.

## 6. Tokenización

La entrada de texto se convierte en sus bytes UTF-8 sin normalización ni pretokenización. Cada byte comienza como un token independiente con ID igual a su valor.

El codificador aplica el merge disponible de menor rango sobre pares adyacentes, actualizando la secuencia hasta que no queden fusiones aplicables. La implementación puede utilizar una lista enlazada de posiciones y una cola de prioridad para evitar copiar secuencias en cada fusión.

La decodificación concatena los bytes de los token IDs. El consumidor debe validar UTF-8 si necesita convertir el resultado a string. Para entradas creadas desde \`&str\`, el round-trip debe recuperar exactamente el texto de entrada.

Los IDs especiales se agregan explícitamente desde el protocolo de conversación. El codificador de texto no debe interpretar automáticamente secuencias que parezcan \`<|...|>\` como tokens de control, evitando que texto del usuario inyecte roles o señales de control accidentalmente.

## 7. Límites y memoria

- vocabulario máximo: 65 536 entradas;
- byte base: 256 entradas;
- merges máximos: 65 280 menos los tokens especiales;
- tokens especiales máximos: 13;
- la longitud de salida de encode no puede superar los bytes de entrada;
- el parser de inferencia toma prestadas ambas tablas y no crea un mapa de strings;
- BpeScratch reserva nodos y cola de prioridad al crearse, antes del bucle de generación;
- encode_into rechaza texto que exceda el scratch en lugar de ampliarlo durante la inferencia;
- decode_into calcula primero el tamaño y valida todos los IDs para no modificar parcialmente el buffer en caso de error.

La implementación inicial utiliza nodos de 16 bytes y candidatos de merge de 16 bytes. Para el tamaño máximo de entrada \`n\`, reserva capacidad para \`n\` nodos y hasta \`2n\` candidatos, más el buffer de salida del llamador. Es una reserva de trabajo significativa; debe compararse con alternativas más compactas antes de optimizar para el perfil de 2 GiB. La memoria real depende de la capacidad efectiva del allocator.

El entrenador BPE es una herramienta offline. No se ejecuta en inferencia, no entrena pesos neuronales y necesita corpus con procedencia/licencias verificadas.

## 8. Entrenamiento y reproducibilidad

El entrenador de referencia:
- cuenta pares adyacentes por separado dentro de cada documento;
- selecciona el par de mayor frecuencia;
- desempata por el par de IDs lexicográficamente menor;
- fusiona apariciones no solapadas de izquierda a derecha;
- mantiene resultados deterministas para el mismo corpus y configuración;
- permite fijar vocabulario objetivo y frecuencia mínima.

Este entrenador sirve para fixtures, pruebas y experimentos pequeños. No constituye un pipeline de entrenamiento de calidad de producción: falta deduplicación de corpus, mezcla por idioma, normalización de distribución, comparación de tokenizadores y evaluación de sesgo/representación.

## 9. Validación obligatoria

El parser debe rechazar:
1. magic, major/minor, tamaños y algoritmos no soportados;
2. normalización distinta de identidad;
3. conteos incompatibles o desbordamientos;
4. tokens base ausentes o incorrectos;
5. offsets no contiguos, registros vacíos o payload de tamaño distinto;
6. pares de merge fuera de orden o repetidos;
7. resultados BPE fuera de rango, repetidos o con IDs padres inválidos;
8. bytes del token resultante distintos de la concatenación de padres;
9. tipos especiales duplicados, fuera de orden o IDs incorrectos;
10. spelling de token especial incorrecto.

## 10. Referencias y compatibilidad

La decisión de investigar BPE y Unigram se apoya en implementaciones públicas como SentencePiece y Tokenizers, pero OTK/OTV es un esquema experimental independiente:
- SentencePiece: https://github.com/google/sentencepiece
- Pipeline de Tokenizers: https://huggingface.co/docs/tokenizers/main/guides/pipeline
- Opciones y byte fallback de SentencePiece: https://github.com/google/sentencepiece/blob/master/doc/options.md

Los bloques OTK/OTV v1 solo admiten major=1, minor=0. OTK/OTV v2 se especifica por separado en [ORION-TOKENIZER-2.md](ORION-TOKENIZER-2.md) y añade un perfil externo ByteLevel BPE. No se debe asumir compatibilidad entre versiones ni con cualquier vocabulario externo.
