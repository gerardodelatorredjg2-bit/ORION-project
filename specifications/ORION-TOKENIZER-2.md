# ORION Tokenizer v2 — OTK / OTV

Estado: formato experimental añadido en ORION 0.0.1.27. OTK/OTV v2 añade un perfil ByteLevel BPE con NFC, tabla de bytes GPT-2/Qwen, AddedTokens e IDs preservados. OTK/OTV v1 sigue siendo válido y no cambia.

## 1. Objetivo y compatibilidad

OTK v2 permite importar offline un perfil delimitado de `tokenizer.json` de Hugging Face sin depender del runtime de Hugging Face durante la inferencia. El resultado sigue siendo un par de bloques ORX propios: TOKENIZER (OTK) y TOKEN_VOCAB (OTV).

La compatibilidad no es genérica con todos los tokenizers de Hugging Face. El importador rechaza explícitamente normalizadores, pretokenizadores, postprocesadores, decoders, reglas BPE y opciones que no puede representar sin cambiar IDs o límites de tokens.

OTK v1 conserva su normalización identidad y byte-BPE nativo. El loader elige v1 o v2 mediante el campo major del encabezado OTK.

## 2. Perfil de importación aceptado

`import_huggingface_tokenizer_json` acepta:
- `version = "1.0"`;
- normalizer NFC;
- `pre_tokenizer = Sequence` con exactamente dos elementos: `Split` en modo `Isolated`, usando la expresión GPT-2/Qwen exacta descrita abajo, y `ByteLevel` con `add_prefix_space=false`, `trim_offsets=false`, `use_regex=false`;
- post_processor ByteLevel y decoder ByteLevel con esos mismos flags;
- modelo BPE con `dropout=null`, `unk_token=null`, `continuing_subword_prefix=""`, `end_of_word_suffix=""`, `fuse_unk=false` y `byte_fallback=false`;
- merges en forma de strings "left right";
- AddedTokens sin `single_word`, `lstrip`, `rstrip` ni `normalized` activados;
- `truncation` y `padding` ausentes o null.

La expresión recibida se valida literalmente:

```regex
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

El perfil ByteLevel usa la tabla de conversión byte↔Unicode de GPT-2. Los strings visibles de `vocab` se convierten a sus bytes originales antes de serializar OTV. La base de 256 tokens puede tener IDs/permutación propios; el runtime construye el mapa byte→ID sin reordenar el vocabulario.

El runtime Rust no acepta look-around en su crate `regex`. Compila una expresión sin la anticipación negativa y reproduce el límite en el código: si una secuencia de espacios va seguida de una pieza de letra o puntuación, mantiene todos menos el último espacio como segmento y antepone el último a la pieza siguiente; si la siguiente pieza es numérica o un salto de línea, no lo antepone. Así se conserva la prioridad de las alternativas GPT-2/Qwen sin look-around. La prueba golden contrasta esta regla con Qwen2.5 para espacios iniciales, internos y finales.

## 3. Opciones aportadas por el modelo

El archivo `tokenizer.json` no siempre determina el tamaño de vocabulario reservado ni todos los IDs de control del modelo. El llamador suministra `HfTokenizerImportOptions`:
- `model_vocab_size`: tamaño exacto declarado por la configuración del modelo, que puede incluir huecos reservados no listados en el vocabulario BPE;
- `bos_token_id`, `eos_token_id`, `pad_token_id`: IDs tomados de la configuración del modelo, no inferidos únicamente por spelling.

El importer conserva exactamente los IDs originales. No compacta IDs, no renumera merges y no reutiliza huecos. Los IDs de vocabulario reservados se serializan como registros de longitud cero y `token_bytes(id)` devuelve None para ellos.

Los AddedTokens se conservan con su ID, bytes literales, flag `special` y kind canónico cuando el spelling se reconoce. Los AddedTokens marcados `normalized=true`, `single_word=true`, `lstrip=true` o `rstrip=true` se rechazan, ya que todavía no se implementa esa semántica.

El importador limita el JSON a 64 MiB y rechaza claves duplicadas en cualquier objeto JSON.

## 4. Bloque TOKENIZER — OTK v2

El encabezado ocupa 52 bytes. Todos los enteros son little-endian.

| Offset | Bytes | Campo | Valor / regla |
|---:|---:|---|---|
| 0 | 4 | magic | ASCII `OTK\0` |
| 4 | 2 | major | 2 |
| 6 | 2 | minor | 0 |
| 8 | 2 | header_size | 52 |
| 10 | 1 | algorithm | 1 = ByteLevel BPE |
| 11 | 1 | normalization | 1 = NFC |
| 12 | 1 | pretokenizer | 1 = GPT-2/Qwen Unicode Split + ByteLevel |
| 13 | 1 | byte_encoding | 1 = GPT-2 byte-to-Unicode |
| 14 | 2 | flags | 0 |
| 16 | 4 | vocab_count | 256..=1 000 000 |
| 20 | 4 | merge_count | No mayor que vocab_count - 256 |
| 24 | 4 | added_count | 0..=65 536 |
| 28 | 2 | merge_record_size | 16 |
| 30 | 2 | added_record_size | 16 |
| 32 | 4 | bos_token_id | ID o UINT32_MAX si no existe |
| 36 | 4 | eos_token_id | ID o UINT32_MAX si no existe |
| 40 | 4 | pad_token_id | ID o UINT32_MAX si no existe |
| 44 | 4 | flags | 0 |
| 48 | 4 | reserved | 0 |

La longitud exacta es:

`52 + merge_count * 16 + added_count * 16`

### 4.1. Registro de merge — 16 bytes

| Offset | Bytes | Campo | Regla |
|---:|---:|---|---|
| 0 | 4 | left_id | ID del token izquierdo |
| 4 | 4 | right_id | ID del token derecho |
| 8 | 4 | result_id | 256 + rango de prioridad |
| 12 | 4 | reserved | 0 |

El serializador ordena los registros por `(left_id,right_id)`, conservando el rango original en `result_id`. Los pares y resultados no pueden repetirse. Los tokens padre deben preceder al resultado y los bytes del resultado deben ser exactamente la concatenación de los padres.

### 4.2. Registro AddedToken — 16 bytes

| Offset | Bytes | Campo | Regla |
|---:|---:|---|---|
| 0 | 4 | token_id | ID original del AddedToken |
| 4 | 2 | kind | 0 si no tiene kind ORION; 1..13 si se reconoce |
| 6 | 2 | flags | bit 0 = special; otros bits reservados |
| 8 | 8 | reserved | Todos cero |

Los registros se ordenan por token_id y no pueden repetir IDs ni spellings. Cada ID debe estar en el vocabulario y ser mayor o igual a `256 + merge_count`. Un kind distinto de cero requiere el flag special. Se permiten tokens special sin kind ORION cuando su spelling no pertenece a la enumeración nativa.

## 5. Bloque TOKEN_VOCAB — OTV v2

El encabezado conserva 16 bytes:

| Offset | Bytes | Campo | Valor / regla |
|---:|---:|---|---|
| 0 | 4 | magic | ASCII `OTV\0` |
| 4 | 2 | major | 2 |
| 6 | 2 | minor | 0 |
| 8 | 2 | header_size | 16 |
| 10 | 2 | record_size | 8 |
| 12 | 4 | token_count | Debe coincidir con OTK |

La tabla contiene `token_count` registros de 8 bytes (`offset:u32,length:u32`) en orden de ID. El payload contiene los bytes concatenados de cada token. Los offsets deben ser contiguos y la suma de longitudes debe cubrir exactamente el payload. Una longitud cero representa un ID reservado; no un token vacío codificable.

Los 256 IDs base deben contener una permutación de todos los valores de byte, exactamente un byte por entrada. El runtime construye una tabla inversa para encontrar el ID del byte original.

## 6. Runtime y memoria

El enum común `Tokenizer` despacha OTK v1 y OTK v2. `TokenizerScratch` mantiene el scratch apropiado de cada formato. El caller crea el scratch antes de inferencia y reutiliza los buffers; `encode_into` no amplía sus buffers durante la codificación.

El runtime v2:
- normaliza texto ordinario a NFC;
- detecta AddedTokens literalmente antes de pretokenizar;
- aplica la expresión de segmentos Unicode y las reglas de merge por prioridad;
- conserva IDs y bytes originales al decodificar;
- rechaza IDs reservados o no existentes durante decode;
- no inserta BOS/EOS automáticamente.

El modelo loader ORX acepta ambos formatos y comprueba que `vocab_size` coincida con ORMF.

## 7. Límites explícitos

No se importan:
- tokenizers Unigram/SentencePiece;
- ByteLevel con flags distintos;
- ByteFallback, UnknownToken, dropout, prefix/suffix rewriting;
- normalizadores distintos de NFC;
- pretokenizadores diferentes, concatenados o con reglas especiales;
- AddedTokens con normalización, límites de palabra o strip de espacios;
- postprocesadores TemplateProcessing, RobertaProcessing o secuencias;
- truncation/padding configurados;
- chat templates de `tokenizer_config.json`.

El chat template es una capa de formato de conversación distinta de la tokenización y debe añadirse mediante un sistema explícito, no inferirse desde OTK.

## 8. Validación y estado de compatibilidad

Las pruebas unitarias cubren round-trip OTK/OTV v2, IDs añadidos/reservados, NFC, byte-level encoding, fronteras de pretokenización, whitespace final, JSON con claves duplicadas y loader ORX end-to-end. La CI es la barrera antes de integrar la revisión.

Este hito añade un importador y runtime de un perfil externo estricto. No afirma equivalencia exhaustiva con toda versión o variante del ecosistema Tokenizers: queda pendiente una suite golden de IDs frente al runtime de referencia en corpus multilingües, y la importación de chat templates.

No selecciona modelo, arquitectura de decoder ni checkpoint. No integra pesos entrenados.
