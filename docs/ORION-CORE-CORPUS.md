# Auditor inicial de corpus ORION-Core

Estado: herramienta experimental añadida en ORION 0.0.1.34. Es una puerta de calidad/procedencia, no un entrenador neuronal.

## Objetivo

No permitir que datos sin procedencia o sin revisión de derechos entren accidentalmente al primer piloto. El auditor trabaja offline y usa solo Python estándar; no descarga datasets ni consulta servicios.

## Inventario de candidatos

Los candidatos, revisiones inmutables, licencias declaradas, riesgos y papeles propuestos están en [`training/corpus/source-registry.json`](../training/corpus/source-registry.json). El manifiesto piloto compatible con el auditor es [`training/corpus/pilot-manifest.template.json`](../training/corpus/pilot-manifest.template.json).

La plantilla deja OASST1 y FineWeb-2 español en `rights_review.status = "pending"`. Por diseño no puede producir splits con esas fuentes. El auditor no decide derechos, no descarga datos y no interpreta una etiqueta de licencia como aprobación humana. El plan de fuentes y sus filtros está en [ORION-CORE-DATA-PLAN.md](ORION-CORE-DATA-PLAN.md).

## Adaptador OASST1

Para generar SFT desde un export OASST1 local, véase [OASST-ADAPTER.md](OASST-ADAPTER.md). La herramienta requiere una revisión humana aprobada en el source registry, la revisión inmutable fijada y exports independientes de train y validation. No descarga datos, no usa el archivo combinado como train, no modifica la decisión de derechos y no sustituye este auditor: cada JSONL producido debe volver a pasar por el manifiesto y la deduplicación de corpus.

## Archivos de entrada

### 1. Manifiesto de corpus

Un JSON con:
- \`schema_version = "orion-corpus-manifest-1"\`;
- \`corpus_id\`;
- lista de fuentes con ID, tipo, nombre, URI, revisión fijada, licencia y \`rights_review\`.

Tipos de fuente:
- \`public_dataset\`;
- \`teacher_synthetic\`;
- \`curated\`;
- \`public_domain\`;
- \`user_provided\`.

Cada fuente tiene \`rights_review.status\`:
- \`approved\`: requiere revisor, fecha, evidencia y notas;
- \`pending\`: todavía no puede aportar datos de entrenamiento;
- \`rejected\`: sus ejemplos se bloquean.

Una fuente \`teacher_synthetic\` requiere además ID/revisión/licencia/términos del modelo maestro, versión del prompt y configuración de generación. El maestro se identifica por revisión inmutable. No se asume que la licencia del modelo resuelva los derechos de las entradas o de los resultados.

La aprobación es una declaración humana registrada. La herramienta no realiza asesoría legal ni verifica por sí sola que la licencia permita el uso previsto.

### 2. Corpus JSONL

Cada línea es un objeto JSON independiente. Los campos comunes:

\`\`\`json
{
  "id": "es-dialog-000001",
  "source_id": "curated-es-v1",
  "language": "es",
  "split": "train",
  "kind": "text",
  "text": "ORION será un asistente local."
}
\`\`\`

Para supervisión conversacional:

\`\`\`json
{
  "id": "sft-000001",
  "source_id": "teacher-qwen3-4b-r1",
  "language": "es",
  "split": "train",
  "kind": "sft",
  "messages": [
    {"role": "user", "content": "Explica qué es una variable."},
    {"role": "assistant", "content": "Una variable es un nombre que referencia un valor."}
  ]
}
\`\`\`

Los registros admiten un objeto opcional \`metadata\`. Los mensajes admitidos en esta versión son \`system\`, \`user\` y \`assistant\`; el último debe ser \`assistant\`. Los ejemplos con herramientas se posponen hasta definir su formato de entrenamiento.

Los splits disponibles son \`train\`, \`validation\` y \`test\`. La evaluación debe permanecer aislada de la generación y ajuste del corpus.

## Ejecución

Desde la raíz del repositorio:

\`\`\`bash
PYTHONPATH=training python -m orion_corpus \\
  --manifest ./corpus/manifest.json \\
  --input ./corpus/raw.jsonl \\
  --output-dir ./corpus/audited
\`\`\`

El resultado es:
- \`train.jsonl\`;
- \`validation.jsonl\`;
- \`test.jsonl\`;
- \`audit-report.json\`.

Por seguridad, no se sobrescribe ninguna salida existente salvo que se indique \`--force\`. Para aceptar expresamente un subconjunto cuando haya filas inválidas se puede usar \`--allow-rejected\`; esta opción no elude nunca la revisión de derechos. Si aparece un registro de una fuente no aprobada, no se escriben archivos de splits en ningún caso.

## Controles

1. Rechaza claves JSON duplicadas, JSON inválido y UTF-8 inválido.
2. Exige que cada registro enlace a una fuente declarada.
3. Bloquea cualquier fuente que no tenga \`rights_review.status=approved\`.
4. Exige revisión, fecha y evidencia para declarar una fuente aprobada.
5. Conserva texto en NFC y normaliza saltos de línea, sin recortar espacios internos ni de los extremos.
6. Valida idioma, split, tipo de registro, roles y tamaños.
7. Deduplica por contenido normalizado mediante SQLite en disco; no mantiene el corpus entero en RAM.
8. Detecta duplicados entre splits y prioriza \`test > validation > train\`, evitando que el mismo texto pase del entrenamiento a evaluación.
9. Genera hashes SHA-256 del manifiesto, input y cada split, conteos por idioma/fuente/split, muestras separadas de rechazos y duplicados, y reporta splits vacíos. Un corpus completamente vacío queda bloqueado.
10. No cambia los datos fuente ni borra archivos originales.

La clave de deduplicación ignora la etiqueta de idioma y la fuente, de modo que el mismo contenido textual no reaparezca en otro split por haberse etiquetado de forma distinta. Los tipos \`text\` y \`sft\` se mantienen separados.

## Límites

- No descarga ni selecciona corpus.
- No declara automáticamente que una licencia sea apta: el revisor debe comprobarla.
- No genera respuestas sintéticas ni llama a Qwen.
- No tokeniza ni entrena pesos todavía.
- No sustituye un análisis de contaminación de benchmarks ni una revisión de privacidad/PII.
- La normalización NFC debe coincidir con la estrategia de tokenizer final; se registra desde el comienzo para detectar diferencias.

El siguiente hito será seleccionar un conjunto pequeño de fuentes concretas, revisar sus licencias, crear un lote piloto y comparar corpus solo frente a corpus + ejemplos destilados. No se fija todavía un número de tokens ni un presupuesto de entrenamiento.
