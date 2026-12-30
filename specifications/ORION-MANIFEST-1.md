# ORION MANIFEST v1

Estado: esquema binario experimental. ORMF v1.0 se introdujo en ORION 0.0.1.7; v1.1 añade una referencia opcional obligatoria para la configuración de arquitecturas que la requieren. No implica que exista un checkpoint entrenado.

## 1. Propósito y separación

ORX es el contenedor físico: encabezado, directorio, bloques, offsets, codecs y checksums. ORMF es el esquema interno del único bloque MANIFEST de un archivo de modelo. La arquitectura define qué significan los tensores y cómo se ejecutan.

El parser de contenedores de orx-format valida la estructura ORX. orion-runtime::manifest valida ORMF y comprueba que los descriptores correspondan a bloques TENSOR_DATA, TOKENIZER y TOKEN_VOCAB reales. El comando orion-inspect ofrece una inspección offline.

El esquema está diseñado para:
- enteros little-endian;
- campos de tamaño fijo y reservados obligatoriamente a cero;
- números de tensor y bloques indexados explícitamente;
- dimensiones verificadas con operaciones checked;
- parsing sin copiar ni expandir datos de pesos;
- rechazo temprano de combinaciones tipo, cuantización y codec incompatibles.

## 2. Encabezado ORMF v1

El manifiesto comienza con 80 bytes fijos. Todos los offsets son relativos al inicio del bloque MANIFEST.

| Offset | Bytes | Campo | Regla |
|---:|---:|---|---|
| 0 | 4 | magic | ASCII `ORMF` |
| 4 | 2 | schema_major | 1 |
| 6 | 2 | schema_minor | 0 (v1.0), 1 (v1.1) o 2 (v1.2) |
| 8 | 2 | header_size | 80 |
| 10 | 2 | tensor_descriptor_size | 48 |
| 12 | 4 | flags | 0 |
| 16 | 16 | architecture_id | ASCII mayúsculas, dígitos, guion bajo o guion; relleno cero |
| 32 | 4 | vocabulary_size | Mayor que cero |
| 36 | 4 | hidden_size | Mayor que cero |
| 40 | 4 | layer_count | Mayor que cero |
| 44 | 4 | max_context | Mayor que cero, expresado en tokens |
| 48 | 4 | tensor_count | 1..=16 384 |
| 52 | 4 | tokenizer_block_index | Índice al bloque TOKENIZER |
| 56 | 4 | vocabulary_block_index | Índice al bloque TOKEN_VOCAB |
| 60 | 8 | parameter_count | Suma de element_count de todos los tensores |
| 68 | 4 | model_config_block_index | En v1.1/v1.2: índice al bloque MODEL_CONFIG; en v1.0 forma parte de reserved |
| 72 | 8 | reserved | Todo cero en ambas revisiones |

La revisión 1.0 conserva bytes 68..80 a cero. Las revisiones 1.1 y 1.2 usan bytes 68..72 como índice al bloque MODEL_CONFIG y mantienen bytes 72..80 a cero. La revisión 1.2 incorpora el dtype BF16=5; el parser rechaza BF16 cuando el manifiesto declara minor=0 o minor=1. Las tres revisiones exigen encabezado de 80 bytes y descriptor de 48 bytes. Un lector debe rechazar cualquier minor que no implemente explícitamente.

## 3. Descriptor de tensor

Cada descriptor ocupa 48 bytes y los registros aparecen en orden estrictamente ascendente por tensor_id.

| Offset | Bytes | Campo | Regla |
|---:|---:|---|---|
| 0 | 4 | tensor_id | ID distinto de cero y único |
| 4 | 4 | block_index | Índice de una entrada TENSOR_DATA del directorio ORX |
| 8 | 1 | dtype | 1=F32, 2=F16, 3=I8, 4=TERNARY, 5=BF16 |
| 9 | 1 | quantization | 0=ninguna, 1=TERNARY5 |
| 10 | 1 | rank | 1..=4 |
| 11 | 1 | flags | 0 |
| 12 | 16 | dimensions | Cuatro dimensiones u32; las dimensiones no usadas son cero |
| 28 | 8 | element_count | Producto de las dimensiones utilizadas |
| 36 | 4 | scale_tensor_id | ID de un tensor F32 de escala, o 0xFFFFFFFF si no existe |
| 40 | 8 | reserved | Todo cero |

Los IDs ordenados permiten búsqueda binaria y eliminan la necesidad de construir un mapa dinámico durante el parsing. En esta revisión, cada tensor referencia un bloque de datos distinto. El mismo bloque no puede aparecer en dos descriptores.

## 4. Tipos, codecs y longitudes

Las combinaciones permitidas son estrictas:

| dtype | quantization | codec ORX | unpacked_length |
|---|---:|---|---|
| F32 | 0 | RAW | element_count × 4 bytes |
| F16 | 0 | RAW | element_count × 2 bytes |
| I8 | 0 | RAW | element_count bytes |
| BF16 | 0 | RAW | element_count × 2 bytes |
| TERNARY | 1 | TERNARY5 | element_count valores lógicos |

Para RAW, stored_length y unpacked_length deben coincidir. Para TERNARY5, stored_length es ceil(element_count / 5) y unpacked_length conserva el número de pesos ternarios lógicos. El parser ORX ya valida la relación general del codec; ORMF comprueba además que coincida con las dimensiones declaradas. BF16 (dtype 5) se introduce en ORMF v1.2: es bfloat16 little-endian, con dos bytes por elemento. Los manifiestos v1.0/v1.1 deben rechazar ese dtype. Su reconocimiento por el parser ORMF valida almacenamiento, pero no implica que cada arquitectura o kernel pueda ejecutarlo.

Los valores TERNARY son {-1, 0, +1}. Su almacenamiento usa la codificación TERNARY5 definida en ORX-0.0.1. Los datos de escala se representan como tensores F32 separados y se referencian mediante scale_tensor_id. No se presupone una granularidad de escala universal: la arquitectura debe documentar si cada escala corresponde a tensor, canal, fila o grupo. ORION_DECODER_V1 usa una escala F32 por fila de matriz y exige un tensor de escala con rank=1 y longitud igual al número de filas.

## 5. Bloques requeridos

El manifiesto apunta a dos bloques de metadatos:
- TOKENIZER: debe existir, usar RAW y quantization=0.
- TOKEN_VOCAB: debe existir, usar RAW y quantization=0.
- MODEL_CONFIG (solo ORMF v1.1): debe existir, usar RAW, quantization=0 y flags=0; contiene los parámetros específicos de arquitectura. Para ORION_DECODER_V1, su esquema es ODC1 (ver ORION-DECODER-BASELINE-1.md); para QWEN2_DECODER_V1, QDC1 (ver QWEN2-DECODER-1.md).

Cada descriptor de tensor debe referir un bloque TENSOR_DATA. Los índices siempre se refieren al orden de las entradas en el directorio ORX, no al offset físico del archivo.

Los bloques deben estar dentro de los límites y no solaparse; esa comprobación pertenece al parser ORX. ORMF añade la validación semántica de tipo y longitud.

## 6. Validación obligatoria

El parser ORMF debe:
1. validar magic, major/minor, tamaños fijos, flags y reserved;
2. validar architecture_id como ASCII permitido;
3. comprobar los campos globales obligatorios y el límite de descriptores;
4. comprobar exactamente la longitud total del manifiesto;
5. resolver los índices TOKENIZER y TOKEN_VOCAB y sus tipos; en v1.1 resolver también MODEL_CONFIG;
6. rechazar IDs de tensor cero, duplicados o fuera de orden;
7. rechazar rank inválido, dimensiones nulas o dimensiones sobrantes no nulas;
8. comprobar el producto de dimensiones sin overflow;
9. rechazar índices fuera del directorio, tipos de bloque equivocados y referencias duplicadas;
10. comprobar la combinación dtype/quantization/codec y las longitudes;
11. comprobar que cada tensor de escala exista y sea F32 sin cuantizar;
12. comprobar que parameter_count coincida con la suma de elementos declarados.

El parser devuelve una vista prestada sobre los descriptores. No carga pesos ni reserva buffers para una inferencia. El loader de ORION_DECODER_V1 entiende ORMF v1.1 y admite matrices F32 RAW o TERNARY5 con escalas F32 por fila; las normas y escalas siguen siendo F32 RAW. Desde 0.0.1.31 ORMF v1.2 reconoce además BF16 RAW para el mapa QWEN2_DECODER_V1; los manifiestos v1.0/v1.1 continúan rechazándolo. La carga y ejecución de esos pesos aún no están implementadas. Los consumidores genéricos pueden seguir usando la vista sin ejecutar un modelo.

## 6.1. Serialización de referencia

Desde ORION 0.0.1.20, `orion-runtime::manifest::serialize_manifest` construye un bloque ORMF v1.0/v1.1 a partir de `ManifestSpec`, descriptores y una vista del directorio ORX. El serializador calcula `parameter_count` a partir de `element_count`, codifica los enteros little-endian y escribe los campos reservados como cero.

El constructor reabre el resultado con `ModelManifest::parse` antes de devolverlo. Por tanto, aplica el mismo contrato de IDs ascendentes, formas, referencias, tipos, codecs, cuantización, escalas y conteo de parámetros que exige el runtime al cargar.

El constructor requiere que el llamador proporcione índices de bloques coherentes con el orden definitivo del directorio. No calcula offsets físicos ni checksums ORX y no conoce la semántica de los tensores de una arquitectura. La correspondencia entre datos de origen y descriptores debe demostrarla el importador mediante mapeos explícitos y pruebas.

## 7. Límites de la revisión

ORMF v1.0/v1.1 no define todavía:
- un grafo de operaciones ni el orden de ejecución;
- semántica de atención, recurrencia, estado o caché;
- IDs semánticos estables para todas las matrices de cada arquitectura;
- tokenizer BPE/Unigram ni el contenido binario detallado de sus reglas;
- entrenamiento, optimizador o procedencia del dataset;
- firmas criptográficas ni autenticidad del autor;
- compatibilidad estable entre arquitecturas o revisiones.

Estos puntos deben especificarse antes de publicar un modelo ejecutable. ORMF v1.x solo garantiza que los metadatos estructurales aquí definidos sean interpretables y consistentes.

## 8. Compatibilidad

- Un lector ORMF v1.0 acepta major=1 y minor=0; rechaza minor=1.
- Un lector ORMF v1.1 acepta major=1 y minor=0 o minor=1. Un lector ORMF v1.2 acepta minor=0, 1 y 2; debe rechazar BF16 si el manifiesto declara minor=0 o minor=1.
- Un major diferente o una revisión minor futura se rechazan hasta que el lector la implemente explícitamente.
- Los campos reservados deben permanecer a cero.
- No se deben reutilizar IDs de tipo, cuantización o dtype con significados distintos.

Esta especificación no declara estable el contenedor ORX ni el formato del modelo. Ambos siguen siendo experimentales.
