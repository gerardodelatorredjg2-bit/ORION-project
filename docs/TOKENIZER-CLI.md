# CLI de importación de tokenizer

Estado: implementado en ORION 0.0.1.28.

## Uso

```bash
cargo run -p orion-tools --bin orion-tokenizer-import -- \
  --input tokenizer.json \
  --vocab-size N \
  --out-otk tokenizer.otk \
  --out-otv token_vocab.otv \
  [--bos-id N] [--eos-id N] [--pad-id N]
```

El comando convierte el perfil offline admitido de `tokenizer.json` y escribe dos bloques binarios separados:

- `tokenizer.otk`: estructura BPE, merges, AddedTokens y opciones BOS/EOS/PAD;
- `token_vocab.otv`: tabla de bytes por ID, incluidos huecos reservados.

El tamaño del vocabulario y los IDs de modelo deben copiarse de la configuración real del checkpoint. No se infieren ni se compactan.

## Garantías

- Entrada JSON limitada a 64 MiB.
- La salida se parsea de nuevo con el runtime unificado antes de escribir.
- Los archivos existentes nunca se sobrescriben.
- Si falla la segunda escritura, se elimina la primera salida creada durante esa operación.
- La herramienta no descarga archivos, no ejecuta Python ni usa la red.

Los bloques OTK/OTV pueden usarse después como `BLOCK_TOKENIZER` y `BLOCK_TOKEN_VOCAB` al crear un contenedor con el empaquetador ORMF/ORX. No se genera un modelo ORX completo porque todavía hacen falta la arquitectura, configuración y tensores del modelo.

El conversor acepta exclusivamente el perfil descrito en [TOKENIZER-COMPAT.md](TOKENIZER-COMPAT.md); no hay compatibilidad universal con todas las variantes de tokenizers de Hugging Face.
