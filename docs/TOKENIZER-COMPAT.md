# Interoperabilidad de tokenizers externos

Estado: OTK/OTV v2 y el importador offline del perfil ByteLevel BPE estricto se añaden en ORION 0.0.1.27.

## API de importación

`orion-import` expone:

```rust
use orion_import::{import_huggingface_tokenizer_json, HfTokenizerImportOptions};

let (otk_block, otv_block) = import_huggingface_tokenizer_json(
    tokenizer_json_bytes,
    HfTokenizerImportOptions {
        model_vocab_size,
        bos_token_id,
        eos_token_id,
        pad_token_id,
    },
)?;
```

El resultado se puede colocar directamente en los bloques ORX TOKENIZER y TOKEN_VOCAB. La conversión es offline: el caller obtiene los bytes de `tokenizer.json`; no descarga nada, no ejecuta código remoto y no necesita Hugging Face durante inferencia.

El tamaño de vocabulario e IDs BOS/EOS/PAD se pasan desde la configuración del modelo porque el archivo tokenizer.json no siempre contiene información completa de IDs reservados o de control. Los IDs no se compactan ni se renumeran.

## Perfil admitido

El importador acepta exclusivamente:
- versión tokenizer.json 1.0;
- normalizador NFC;
- GPT-2/Qwen ByteLevel BPE con la expresión Unicode exacta del formato;
- ByteLevel sin añadir espacio inicial, sin trim offsets ni regex interno;
- BPE sin unknown token, dropout, byte fallback, prefix o suffix rewriting;
- AddedTokens literales sin single-word, lstrip, rstrip ni normalized;
- truncation/padding desactivados o ausentes.

La implementación preserva los IDs BPE originales, AddedTokens, tokens reservados de modelo y los IDs de control suministrados por el caller. Rechaza expresamente cualquier operación que no pueda representar sin alterar los IDs o la segmentación.

El JSON de entrada está limitado a 64 MiB y se rechazan claves duplicadas a cualquier nivel.

## Runtime unificado

`orion-tokenizer::Tokenizer` detecta OTK v1 u OTK v2. `TokenizerScratch` selecciona un scratch reutilizable del formato correspondiente. El loader ORX usa esta API común, por lo que puede cargar artefactos con cualquiera de los dos formatos sin crear una segunda ruta de inferencia.

La normalización NFC y ByteLevel pretokenization se ejecutan offline-local durante encode. El runtime no necesita Tokenizers, Python, Hugging Face ni red. Decode restaura los bytes del flujo original; la aplicación puede validar UTF-8 si necesita un String.

El regex original contiene una anticipación negativa que Rust regex no admite. El runtime usa una expresión compatible y reproduce su frontera al recorrer las piezas: si una secuencia de espacios precede a una pieza de letras o puntuación, conserva por separado los espacios anteriores y une el último a la pieza siguiente; no lo hace antes de números o saltos de línea. La prueba golden de Qwen contrasta IDs de secuencias iniciales, internas y finales de espacios con Hugging Face Tokenizers.

## CLI offline

El workspace incluye `orion-tokenizer-import`. Ejemplo:

```bash
cargo run -p orion-tools --bin orion-tokenizer-import -- \
  --input tokenizer.json \
  --vocab-size 151936 \
  --eos-id 151645 \
  --pad-id 151643 \
  --out-otk tokenizer.otk \
  --out-otv token_vocab.otv
```

Los valores son ilustrativos: `--vocab-size`, BOS/EOS/PAD deben copiarse de la configuración real del modelo. La herramienta no consulta el Hub y no inventa IDs. Rechaza archivos de entrada mayores de 64 MiB y no sobrescribe ninguna de las salidas. Los dos ficheros generados contienen los bloques listos para incorporarse como TOKENIZER y TOKEN_VOCAB en un empaquetado ORX; no constituyen por sí solos un modelo ORX completo.

`orion-inspect` puede inspeccionar ahora manifests que referencien OTK/OTV v1 o v2.

## Tests y límites pendientes

Hay pruebas de serialización/parsing OTK/OTV v2, BPE merges, NFC, byte-level mappings, AddedTokens, IDs reservados, whitespace y carga del ORX completo usando v2.

CI incluye una prueba golden contra la biblioteca Hugging Face Tokenizers 0.19.1 usando `Qwen/Qwen2.5-0.5B-Instruct` en la revisión `7ae557604adf67be50417f59c2c2f167def9a775`. La prueba importa el tokenizer real (vocabulario de 151.936 IDs), compara IDs y decode de ejemplos en español, inglés, chino/japonés/coreano, emojis, NFC, espacios y tokens AddedToken, e inspecciona BOS/EOS/PAD/IM_START/IM_END. Solo descarga `tokenizer.json`, no pesos del modelo. Esta prueba valida el perfil para esa revisión; no garantiza equivalencia con todos los tokenizers ni futuras revisiones. Tampoco se importa todavía `tokenizer_config.json` ni su chat template.

No se escoge modelo, arquitectura ni checkpoint con este hito.
