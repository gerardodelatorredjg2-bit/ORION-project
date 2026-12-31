# ORION Sequence Dataset — ORSQ v1

Estado: formato, preparador y lector streaming implementados en ORION 0.0.1.41. La CI ejercita el flujo con registros sintéticos. El corpus real y la revisión humana de fuentes siguen pendientes; esta herramienta no ejecuta entrenamiento.

## Propósito

Transformar los splits auditados de corpus en secuencias binarias aptas para un trainer causal de `ORION_DECODER_V1`. La herramienta recibe `train.jsonl` y `validation.jsonl` como rutas explícitas. No acepta una ruta test, no abre `test.jsonl` y no crea un archivo de test.

Antes de producir datos, verifica:
- `run-manifest` aprobado, campos completos y configuración ORION_DECODER_V1 válida.
- Corpus ID y hash del manifiesto del corpus contra el informe de auditoría.
- SHA-256 y conteos de train/validation contra los splits emitidos por el auditor.
- Derechos aprobados en el manifiesto y en el informe para todas las fuentes con registros.
- `tokenizer_id`, `tokenizer_bundle_sha256`, tamaño del vocabulario y hashes individuales OTK/OTV contra los artefactos.
- Secuencia máxima compatible con `architecture_config.max_context`.

## Plantilla de conversación

Los mensajes SFT se serializan conceptualmente así:

```text
<|bos|>
<|im_start|><|system|><|im_sep|>instrucción del sistema<|im_end|>
<|im_start|><|user|><|im_sep|>pregunta del usuario<|im_end|>
<|im_start|><|assistant|><|im_sep|>respuesta del asistente<|im_end|>
<|eos|>
```

Los mensajes se codifican por separado entre tokens de control. Esto evita que un merge BPE atraviese una frontera de rol.

## Máscara de pérdida SFT

| Posición | ¿Se conserva como contexto? | ¿Se supervisa? |
|---|---|---|
| BOS | Sí | No |
| im_start / role / im_sep | Sí | No |
| contenido system | Sí | No |
| contenido user | Sí | No |
| contenido assistant | Sí | Sí |
| im_end de system/user | Sí | No |
| im_end de assistant | Sí | Sí |
| EOS final | Sí | Sí |

En texto normal (`kind=text`), todos los tokens de contenido y EOS se supervisan. BOS no se supervisa.

El trainer causal debe aplicar el desplazamiento de siguiente token:

- entrada: `tokens[:-1]`
- etiqueta: `tokens[1:]`
- máscara: `loss_mask[1:]`

Así, una máscara bit `i` indica que `tokens[i]` es una etiqueta que participa en la pérdida; no indica que el token de entrada de la misma posición deba ser predicho por sí mismo.

## Contexto y ventanas

Los ejemplos se dividen para no superar `run.recipe.sequence_length`. Las ventanas consecutivas comparten un token de contexto: la nueva ventana empieza con el último token de la anterior. Ese primer token repetido lleva máscara cero, de modo que no se duplica su supervisión.

## Formato binario ORSQ v1

Todos los números enteros son little-endian.

### Encabezado de 64 bytes

| Campo | Tipo | Significado |
|---|---|---|
| magic | 4 bytes | ASCII `ORSQ` |
| version | u16 | 1 |
| flags | u16 | 0 |
| header_len | u32 | 64 |
| vocabulary_size | u32 | Tamaño del tokenizer vinculado |
| sequence_count | u64 | Número de registros ORSQ |
| total_tokens | u64 | Tokens escritos, incluidos solapamientos |
| body_sha256 | 32 bytes | SHA-256 de todos los registros posteriores al encabezado |

### Registros

Cada registro tiene:
1. `token_count: u32`
2. `mask_bytes_len: u32`
3. `token_ids[token_count]: u32`
4. `loss_mask[ceil(token_count/8)]`

Los bits se ordenan LSB-first: bit `i % 8` del byte `i // 8`. Un bit a 1 significa objetivo supervisado. Los bits de padding no usados del último byte permanecen a cero.

Los archivos `train.orsq` y `validation.orsq` se acompañan de `sequence-manifest.json`, que conserva hashes de entradas, identidad del tokenizer, conteos, secuencias, tokens objetivo y digest del bundle de datos. El directorio de salida debe ser nuevo y no se sobrescribe.

## Validación del archivo ORSQ

El módulo `orion_training.orsq` proporciona `OrsqReader.open`. Comprueba el encabezado y recorre el payload por registros sin materializar todo el archivo. Valida el número de tokens, IDs dentro del vocabulario, longitud exacta de la máscara, bits de padding en cero, que cada registro tenga al menos un objetivo después del primer token y el SHA-256 declarado en el encabezado. El preparador llama al lector sobre cada archivo que acaba de escribir y solo después publica el manifiesto.

El límite por defecto es 16.384 tokens por registro ORSQ; el máximo absoluto configurable es 1.048.576. El modelo ORION-Core actual solicita 2.048. Estos límites mantienen acotada la memoria de una lectura.

CLI de verificación:

```bash
PYTHONPATH=training python -m orion_training.orsq \
  --file ./artifacts/orion-core-sequences/train.orsq \
  --max-sequence-length 2048
```

La apertura valida todo el cuerpo. La iteración vuelve a calcular su digest, por lo que un cambio del archivo después de la apertura se detecta al terminar el recorrido.

## Uso

```bash
PYTHONPATH=training python -m orion_training.sequence_data \
  --train-jsonl ./corpus/audited/train.jsonl \
  --validation-jsonl ./corpus/audited/validation.jsonl \
  --corpus-manifest ./corpus/manifest.json \
  --audit-report ./corpus/audited/audit-report.json \
  --run-manifest ./experiments/run.approved.json \
  --tokenizer-dir ./artifacts/orion-core-tokenizer-32768 \
  --output-dir ./artifacts/orion-core-sequences
```

La biblioteca `tokenizers==0.19.1` debe estar instalada para leer el JSON de tokenizer durante la preparación. La inferencia ORION sigue dependiendo solo del formato OTK/OTV nativo.

## Límites

- No entrena pesos ni ejecuta el optimizer.
- No descarga datos.
- No interpreta licencias ni otorga aprobaciones.
- No crea ni lee test.
- No garantiza calidad, convergencia o compatibilidad con 2 GiB.
- Los checksums detectan cambios accidentales; no son firmas digitales.
