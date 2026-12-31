# Entrenamiento del tokenizer ORION

Estado: entrenador integrado en 0.0.1.39 y prueba de integración completada en CI con datos sintéticos. **No se ha generado todavía el tokenizer real del modelo** porque las fuentes del corpus piloto siguen pendientes de aprobación humana.

## Objetivo

Crear el tokenizer propio de `ORION-Core-0.5B-Base` con 32.768 IDs y exportarlo a OTK/OTV v2. El tamaño se distribuye en 256 tokens byte, 32.499 merges ByteLevel BPE y 13 tokens especiales ORION.

El trainer usa `tokenizers==0.19.1` solo durante la preparación offline. La inferencia del producto no necesita Hugging Face ni acceso a red: carga los bloques OTK/OTV propios.

## Entradas

- `train.jsonl`: salida del split train del auditor ORION.
- `corpus-manifest.json`: manifiesto con schema `orion-corpus-manifest-1`.
- `audit-report.json`: informe `orion-corpus-audit-1` con estado `ready`.
- `orion-tokenizer-import`: CLI Rust que convierte y valida el JSON en OTK/OTV v2.

## Comprobaciones obligatorias

Antes de entrenar, la herramienta verifica el `corpus_id`, el SHA-256 del manifiesto, el SHA-256 del train split, los conteos y la procedencia de cada registro. Todas las fuentes que aportaron registros deben estar marcadas `rights_review.status=approved` en el manifiesto y `rights_review_status=approved` en el informe de auditoría. Esta aprobación sigue siendo una declaración humana documentada; el programa no concede derechos ni realiza una revisión legal.

Solo se abre `train.jsonl`. Validation y test no se leen. Se rechazan datos fuera de train, líneas JSON inválidas, fuentes sin aprobación, contenido excesivo o con NUL, tokens de control ORION escritos literalmente y cualquier cambio del archivo mientras se procesa.

## Configuración

- Normalización: NFC.
- Pretokenización: regex ByteLevel GPT-2/Qwen aceptado por el importador OTK v2, seguido de ByteLevel sin prefijo de espacio.
- Base de tokens: 256 bytes en el alfabeto GPT-2.
- Algoritmo: BPE con frecuencia mínima configurable.
- Vocabulario objetivo: 32.768 IDs.
- Tokens especiales: 13 spellings ORION reservados al final del vocabulario después de aprender merges.
- Tamaño exacto: se rechaza un corpus que no produzca suficientes merges; nunca se inventan IDs para completar el vocabulario.

El JSON de la biblioteca se normaliza para que las opciones ByteLevel y los prefijos/sufijos BPE vacíos coincidan exactamente con el contrato OTK v2. Se vuelve a cargar con Tokenizers y luego se importa con el binario Rust. El test integral comprueba tanto los 13 IDs especiales como la aceptación del par binario por el importador.

## Instalación y ejecución

```bash
python -m pip install -r training/requirements-tokenizer.txt
cargo build -p orion-tools --bin orion-tokenizer-import

PYTHONPATH=training python -m orion_training.tokenizer_train \
  --train-jsonl ./corpus/audited/train.jsonl \
  --corpus-manifest ./corpus/manifest.json \
  --audit-report ./corpus/audited/audit-report.json \
  --output-dir ./artifacts/orion-core-tokenizer-32768 \
  --importer ./target/debug/orion-tokenizer-import \
  --vocab-size 32768 \
  --min-frequency 2
```

El directorio de salida debe ser nuevo; los archivos existentes no se sobrescriben.

## Salidas

| Archivo | Uso |
|---|---|
| `tokenizer.json` | Artefacto intermedio y portable de Tokenizers |
| `tokenizer.otk` | Bloque OTK v2 del runtime |
| `token_vocab.otv` | Bloque OTV v2 del runtime |
| `tokenizer-manifest.json` | Configuración, IDs, procedencia y hashes |

El manifiesto genera `tokenizer_bundle_sha256`: SHA-256 de un JSON canónico con los hashes individuales OTK y OTV. Ese valor se utiliza como `model.tokenizer.sha256` en el experimento ORION después de revisar y congelar el tokenizer.

## Límites

La prueba de CI usa fixtures sintéticos y un registro con aprobación ficticia exclusivamente para probar los controles. No se han descargado ni procesado fuentes reales. El trainer no descarga datos, no consulta modelos maestros, no genera ejemplos de entrenamiento y no entrena pesos de lenguaje.

Los hashes detectan cambios respecto a la auditoría; no son firmas digitales ni sustituyen la revisión de procedencia, privacidad, consentimiento o derechos de cada fuente.
