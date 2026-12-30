# Adaptador local OASST1 → SFT ORION-Core

Estado: código añadido en ORION 0.0.1.36. **La revisión real de derechos de OASST1 sigue pendiente**, por lo que el comando no procesará datos hasta que el registro contenga una aprobación humana documentada.

## Qué hace

`python -m orion_corpus.oasst` convierte un export local de mensajes planos OASST1 a registros SFT del esquema de `orion_corpus`. No descarga datasets, no usa red, no llama a Qwen y no ejecuta entrenamiento.

La herramienta exige:
- que `training/corpus/source-registry.json` contenga la fuente `oasst1-human-conversations`;
- que la identidad y revisión coincidan con `OpenAssistant/oasst1` en la SHA fijada `fdf72ae0827c1cda404aff25b6603abec9e3399b`;
- que `rights_review.status` sea `approved` y que haya revisor, fecha ISO, evidencia y notas;
- que el operador confirme expresamente la revisión con `--source-revision`.

Con el registro actual (`pending`), el adaptador falla antes de leer el archivo de mensajes.

## Formato de entrada y split

El input es un JSONL o JSONL.GZ con una fila por mensaje y los campos OASST1: `message_id`, `parent_id`, `message_tree_id`, `role`, `text`, `lang`, `rank`, `synthetic`, `deleted`, `review_result` y `tree_state`.

Hay que proporcionar **un archivo por split**:
- export del split Hub `train` con `--source-split train`;
- export del split Hub `validation` con `--source-split validation`.

El export plano combinado `2023-04-12_oasst_ready.messages.jsonl.gz` no contiene por sí solo la etiqueta train/validation del Viewer; no se debe etiquetar el archivo completo como train. Primero hay que exportar las filas de cada split por separado y conservar su procedencia. El adaptador no convierte Parquet ni descarga archivos.

## Filtros y reconstrucción

Se conservan todos los nodos estructuralmente válidos en SQLite temporal, incluidos los filtrados, para que la selección de una respuesta no cambie si se descarta otra. Solo se consideran elegibles nodos que cumplan:
- `tree_state == "ready_for_export"`;
- `deleted == false`;
- `review_result == true`;
- `synthetic == false`;
- idioma `es` o `en` según `--language`;
- texto no vacío y dentro del límite.

El árbol se reconstruye con `message_tree_id`, `parent_id` y `message_id`. La conversación debe empezar en `prompter`, alternar estrictamente `prompter/assistant`, permanecer en el mismo árbol y terminar en `assistant`.

### Selección de respuestas

El [README de OASST1 fijado a la revisión](https://huggingface.co/datasets/OpenAssistant/oasst1/blob/fdf72ae0827c1cda404aff25b6603abec9e3399b/README.md) explica que, cuando un prompt tiene varias respuestas, `rank` ordena las respuestas hermanas por preferencia del usuario y la más preferida es `rank=0`. Cuando hay una sola respuesta, el campo `rank` puede estar ausente. El adaptador aplica esta regla:
- si hay una única respuesta hermana y `rank` es nulo o 0, puede conservarla;
- si hay varias respuestas, todas deben tener rangos definidos y únicos, y solo se conserva la única respuesta con `rank=0`;
- si la respuesta `rank=0` se filtra por sintética, falta de revisión, borrado o idioma distinto, no se promueve `rank=1`;
- las respuestas alternativas no se convierten en ejemplos objetivo, pero permanecen en la tabla temporal hasta resolver el rango.

Si falta un ancestro, hay ciclo, árbol inconsistente o rango ambiguo, el adaptador descarta la ruta. Un ID duplicado, un campo estructural incoherente, JSON inválido, UTF-8 inválido o una línea vacía aborta la conversión completa para no ocultar posibles respuestas hermanas. No intenta reparar el árbol adivinando.

## Ejemplo de uso

Solo después de que una revisión humana haya cambiado el registro a `approved`, se puede ejecutar por separado cada split:

```bash
PYTHONPATH=training python -m orion_corpus.oasst \
  --registry training/corpus/source-registry.json \
  --input ./data/oasst-train-es.jsonl.gz \
  --output ./build/oasst-train-es.sft.jsonl \
  --source-revision fdf72ae0827c1cda404aff25b6603abec9e3399b \
  --source-split train \
  --language es
```

Para validación, usar un export distinto y cambiar `--source-split validation` y las rutas de input/output. Los outputs nunca se sobrescriben. El comando escribe JSON de reporte a stdout con hashes, conteos, filtros y conversaciones descartadas.

Después hay que pasar cada JSONL por el auditor principal:

```bash
PYTHONPATH=training python -m orion_corpus \
  --manifest ./corpus/pilot-manifest-reviewed.json \
  --input ./build/oasst-train-es.sft.jsonl \
  --output-dir ./corpus/audited
```

El adaptador no sustituye al auditor. Este segundo gate verifica de nuevo procedencia, derechos, formato SFT, normalización, duplicados y separación entre splits.

## Pruebas

La suite incluye:
- rechazo mientras la fuente real está en `pending`;
- rechazo de una revisión distinta de la SHA fijada;
- reconstrucción de una conversación con varios turnos y de una respuesta singleton sin `rank`;
- descarte de alternativas de menor rango;
- no sustitución de una respuesta preferida sintética por otra inferior;
- integración del JSONL resultante con el auditor principal;
- protección contra sobrescritura y rangos ambiguos.

Las aprobaciones del registro incluidas en pruebas usan exclusivamente fixtures `example.invalid`; no modifican el estado real del dataset.
