# Plan de datos ORION-Core — fuentes piloto y puertas de admisión

Estado: inventario de candidatos añadido en ORION 0.0.1.35. **No hay ninguna fuente aprobada, ningún corpus admitido y ningún entrenamiento ejecutado.**

## 1. Decisión para el primer piloto

El primer lote debe ser pequeño, trazable y en español; no intentaremos descargar ni mezclar terabytes de texto antes de probar el pipeline.

Candidatos que se investigan:

| Fuente | Papel propuesto | Revisión fijada | Declaración de licencia en el Hub | Estado |
|---|---|---|---|---|
| OpenAssistant/oasst1 | SFT multilingüe, priorizando español | `fdf72ae0827c1cda404aff25b6603abec9e3399b` | Apache-2.0 | `pending` |
| HuggingFaceFW/fineweb-2, `spa_Latn` | Preentrenamiento español | `af9c13333eb981300149d5ca60a8e9d659b276b9` | ODC-By 1.0 declarada para la base de datos | `pending` |
| wikimedia/wikipedia, `20231101.es` | Texto español de referencia | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | CC-BY-SA-3.0 / GFDL declaradas | `pending` |
| CohereLabs/xP3x | SFT/tareas multilingües posterior | `7df3179967e3cfea74d74180e196984f0ef2a3ab` | Apache-2.0 declarada para el agregado | `pending` |
| CohereLabs/Global-MMLU, `es` | Evaluación solamente | `0e619dbeb34206cd48705a1a0ea7fb21cae09993` | Apache-2.0 declarada | `pending` |

Los IDs, SHAs, papeles propuestos, riesgos y decisiones están en [`training/corpus/source-registry.json`](../training/corpus/source-registry.json). El manifiesto de partida para el auditor es [`training/corpus/pilot-manifest.template.json`](../training/corpus/pilot-manifest.template.json); ambas fuentes incluidas siguen bloqueadas en `pending`.

## 2. Orden recomendado

### A. Conversaciones humanas — OASST1

Es el candidato inicial más adecuado para preparar una prueba SFT porque contiene mensajes generados y anotados por una comunidad humana, declara 35 idiomas y lista español entre ellos. El Hub expone 84.437 mensajes de train y 4.401 de validation en su export tabular. No es un JSONL ORION listo para copiar: hay que reconstruir conversaciones con `message_tree_id`, `parent_id` y `message_id`.

Filtro propuesto antes de convertir:
- `tree_state == "ready_for_export"`;
- `deleted == false`;
- `review_result == true`;
- `synthetic == false`;
- conservar solo `prompter` y `assistant`, convirtiendo `prompter` a `user`;
- conservar `lang`, `message_id`, `message_tree_id`, fecha y metadatos de evaluación para trazabilidad;
- cuando hay varias respuestas hermanas, conservar la única `rank == 0` (la documentación oficial dice que es la más preferida); si solo hay una respuesta y no tiene `rank`, conservarla; nunca promover `rank == 1` si `rank == 0` fue filtrada;
- reconstruir una ruta conversacional determinista; no concatenar mensajes de distintas ramas como si fueran una sola respuesta.

El adaptador `training/orion_corpus/oasst.py` reconstruye las rutas de conversación a partir de los IDs de padre. La semántica de `rank` está descrita en el README oficial de OASST1: el rango 0 es la respuesta más preferida cuando hay alternativas, y puede omitirse si solo existe una respuesta. El adaptador conserva todos los nodos estructurales —incluidos los filtrados— para no elevar una alternativa inferior cuando la mejor respuesta quedó excluida.\n\nEl split nativo `validation` se mantiene separado. El adaptador recibe un archivo exportado por separado para cada split; el archivo plano combinado `2023-04-12_oasst_ready.messages.jsonl.gz` no lleva la etiqueta train/validation y no se debe marcar completo como train. Antes de uso, revisar PII, privacidad, términos de contribución y alcance real de la licencia Apache-2.0 del repositorio. La etiqueta de licencia no equivale a una auditoría de derechos de cada mensaje.

### B. Texto de preentrenamiento — FineWeb-2 español

El repositorio expone `spa_Latn` con `train` y `test`, y columnas como `text`, `url`, `date`, `language`, `language_score` y `language_script`. La primera prueba debería limitarse a una muestra pequeña del split `train`; mantener su split `test` reservado para perplexity del dominio web, nunca para ajustar el modelo.

**Bloqueo de derechos:** ODC-By licencia la base de datos, pero no concede automáticamente derechos sobre cada documento que la compone. Los textos proceden de páginas web de terceros. Antes de admitir cualquier muestra se requiere una política de URL/origen, filtrado de contenido, una revisión de los términos relevantes y evidencia que permita el uso previsto. No se admitirá un lote solo porque el dataset tenga el tag `odc-by`.

### C. Wikipedia en español

El config `20231101.es` declara un split `train` de aproximadamente 1,84 millones de artículos, con `id`, `url`, `title` y `text`. Es una fuente potencialmente útil y con buena trazabilidad hacia artículos, pero la tarjeta declara CC-BY-SA-3.0 y GFDL. Sus requisitos de atribución y ShareAlike necesitan evaluación expresa antes de entrenar o redistribuir pesos. No se incluirá en el primer piloto mientras esta cuestión esté pendiente; además, no aporta por sí sola un split de validación o test.

### D. Fuentes que se reservan

- **xP3x:** la ficha del conjunto declara 277 idiomas y Apache-2.0, pero el esquema mantiene `dataset` y `config` de origen porque es una colección de tareas y datasets upstream. El permiso del agregado no demuestra por sí solo el permiso para cada origen. No se usa hasta construir y revisar ese mapa.
- **Global-MMLU:** se reserva para evaluación. Para español el Hub publica `dev` y `test`; el test se congela, no se usa para entrenamiento, filtrado, selección de ejemplos sintéticos ni prompts enviados al maestro. El dev puede utilizarse para análisis de errores, sin trasladar sus ejemplos al corpus.

## 3. Separación de datos y controles anti-contaminación

1. Preentrenamiento, SFT, validación de entrenamiento y evaluación de capacidades deben tener manifiestos/IDs de fuente diferenciados.
2. Global-MMLU y cualquier benchmark retenido se mantienen fuera del entrenamiento y de la generación sintética.
3. Deduplicar por contenido normalizado a través de idioma, fuente y split. La prioridad del auditor `test > validation > train` solo previene duplicados dentro del conjunto auditado; no detecta por sí sola la contaminación con benchmarks externos.
4. Preservar URL, revisión, fecha, idioma, ID de origen y metadatos de filtro en la salida o sidecar reproducible.
5. No incluir datos personales, credenciales, contenido privado, malware, spam ni material de alto riesgo sin una política específica y revisión humana.
6. Generar SHA-256 de manifiesto, input, splits y artefactos; conservar la receta exacta de filtrado y la versión del adaptador.
7. Para datos del maestro, registrar el checkpoint y SHA, licencia/terms, versión del prompt, generación y criterios de aceptación. Un ejemplo sintético no se aprueba automáticamente por venir de Qwen.

## 4. Manifiestos y estado actual

El inventario completo es un catálogo de investigación, no una aprobación de uso. El manifiesto de piloto solo contiene dos fuentes candidatas para los primeros experimentos: OASST1 y FineWeb-2 español; ambas están en `rights_review.status = "pending"`.

El auditor permite leer el manifiesto, pero debe bloquear cualquier fila de esas fuentes mientras no exista una revisión humana aprobada con revisor, fecha ISO, evidencia y notas. No cambiar ese estado a `approved` por decisión automática ni para hacer pasar el test. La revisión tiene que reflejar una decisión humana comprobable y el ámbito exacto de datos admitidos.

No se ha descargado un corpus de entrenamiento ni se han generado respuestas sintéticas. No hay archivos `train.jsonl`, `validation.jsonl` o `test.jsonl` aprobados. El catálogo no autoriza descargas ni importación de documentos.

## 5. Siguiente ejecución cuando se revise una fuente

1. Revisar el origen y el uso previsto de OASST1 y documentar la decisión de derechos/privacidad; revisar FineWeb-2 documento por documento o mantenerlo fuera.
2. Crear un adaptador offline versionado que extraiga solo los campos aprobados y convierta las conversaciones a `kind = "sft"`.
3. Crear un lote pequeño con hashes, metadatos de filtro y split separado. El tamaño se decidirá tras estimar almacenamiento y coste; no hay un volumen de tokens aprobado todavía.
4. Correr `python -m orion_corpus` con el manifiesto revisado. Guardar el `audit-report.json`; si está bloqueado, no entrenar.
5. Revisar muestras manuales por idioma, calidad, duplicados, hechos incorrectos, PII, seguridad y formato.
6. Congelar evaluación separada y luego preparar el piloto de entrenamiento, midiendo pérdida de train/validation y reanudación antes de escalar.

## 6. Referencias de derechos

- [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1.0/): licencia de la base de datos; no sustituye los derechos sobre contenidos de terceros.
- [Creative Commons Attribution-ShareAlike 3.0](https://creativecommons.org/licenses/by-sa/3.0/): incluye atribución y ShareAlike.
- [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0): obligaciones de redistribución de la licencia declarada por los repositorios OASST1/xP3x.
- Tarjetas y revisiones fijadas de cada dataset: los enlaces e IDs exactos constan en el source registry. Volver a revisar las condiciones antes de cada nueva descarga o uso.
