# Plan de entrenamiento y nombres de modelos ORION

Estado: decisión de dirección aprobada para preparar el primer piloto. No hay entrenamiento ejecutado ni pesos ORION publicados todavía. El tamaño 0.5B es el objetivo inicial, sujeto a medir memoria, calidad y coste.

## 1. Decisión

**Modelo maestro principal:** `Qwen/Qwen3-4B-Instruct-2507`.

- Revisión fijada: `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Licencia declarada en el Hub: Apache-2.0.
- 4.0B parámetros, modelo instruido de propósito general.
- Motivo: proporciona una referencia bastante más capaz que el estudiante objetivo, con mejoras declaradas en seguimiento de instrucciones, razonamiento, matemáticas, ciencia, programación, herramientas y cobertura de idiomas, sin ir directamente al coste de un maestro de 8B.
- No se integrará en el runtime ORION ni será una dependencia durante el uso final. Se utilizará en la fase de preparación del corpus.

**Verificador secundario:** `Qwen/Qwen3-8B`.

- Revisión fijada: `b968826d9c46dd6066d109eabc6255188de91218`.
- Licencia declarada en el Hub: Apache-2.0.
- 8.2B parámetros.
- Uso limitado a revisar ejemplos difíciles, contradictorios o de mayor riesgo de error; no se invocará en todos los ejemplos porque aumenta el coste de preparación.

Ambos checkpoints se conservan identificados por revisión inmutable. Antes de publicar datos o pesos derivados, se documentarán sus licencias, la procedencia del resto del corpus y las condiciones de redistribución aplicables. La licencia del maestro no sustituye la revisión de derechos de los datos de entrenamiento.

## 2. Qué significa «entrenar con un maestro»

ORION no será un wrapper de Qwen ni copiará sus pesos.

La ruta elegida es **preentrenamiento propio más destilación a nivel de datos**:

1. Entrenar el estudiante con un corpus curado y con derechos de uso documentados. Español será una prioridad, acompañado de inglés y una mezcla multilingüe seleccionada.
2. Usar Qwen3-4B-Instruct-2507 para proponer respuestas, explicaciones, ejemplos de diálogo, razonamiento verificable, código, matemáticas, extracción estructurada y casos multilingües.
3. Aplicar filtros automáticos y pruebas deterministas; reservar Qwen3-8B para revisar una fracción de los ejemplos difíciles. No aceptar texto sintético solo porque lo haya producido un maestro.
4. Ajustar ORION con los pares de instrucción/respuesta seleccionados (SFT). Una fase de preferencias podrá añadirse si hay comparaciones fiables.
5. Evaluar con un conjunto propio separado, no utilizado para generar ni filtrar datos, y publicar resultados y limitaciones.

Se elige destilación textual, no transferencia de logits como primer paso. Así el estudiante puede utilizar su propio tokenizador y una arquitectura distinta, sin tener que compartir cada ID de token o cada capa del maestro. La destilación de logits podrá estudiarse más adelante si aporta una mejora medible.

La generación de datos se realizará en el entorno de entrenamiento, con acelerador apropiado o servicio explícitamente aprobado. El teléfono/dispositivo de 2 GiB es objetivo de inferencia, no se presupone que pueda entrenar el estudiante ni ejecutar el maestro.

## 3. Primer modelo y familia

Nombre de familia: **ORION-Core**.

Primer objetivo: **ORION-Core-0.5B** (aprox. 500 millones de parámetros; tamaño objetivo, todavía no un modelo existente).

Variantes previstas:
- `ORION-Core-0.5B-Base`: estudiante después del preentrenamiento.
- `ORION-Core-0.5B-Instruct`: versión conversacional después de SFT/destilación y evaluación.

El nombre `Core` identifica la línea generalista principal. El número de parámetros se fijará de acuerdo con la configuración entrenada y el conteo real; si el piloto demuestra que otro tamaño es mejor, se corregirá la etiqueta antes de publicar pesos. Los números de versión de los pesos/modelos serán independientes de la versión del motor ORION.

Este esquema permite agregar líneas sin cambiar la familia ni confundir el tipo de modelo con la arquitectura:
- `ORION-Mini`: línea de menor memoria.
- `ORION-Code`: línea especializada en programación.
- `ORION-ES`: línea optimizada para español.
- `ORION-Vision`: línea multimodal, solo cuando exista un encoder y una evaluación reales.

Estas son familias previstas, no modelos ya entrenados.

## 3.1. Configuración candidata del primer modelo: 0.0.1.38

La primera configuración cuantificada es `ORION-Core-0.5B-Base`, compatible con el perfil `ORION_DECODER_V1` que ya ejecuta el runtime Rust:

| Parámetro | Valor |
|---|---:|
| Capas | 30 |
| hidden_size | 1.024 |
| query_heads / kv_heads | 16 / 4 |
| head_dim | 64 |
| intermediate_size | 4.096 |
| Vocabulario | 32.768 tokens |
| Contexto inicial | 2.048 tokens |
| RMSNorm epsilon | 1e-5 |
| RoPE | intercalado, theta 10.000 |
| Embeddings | atados; sin LM head separado |
| Bias Q/K/V | no |

El conteo exacto es **489.747.456 parámetros**: 489.684.992 parámetros matriciales y 62.464 parámetros de normalización. El vocabulario incluye los 13 tokens especiales ORION previstos. La configuración de entrenamiento y el verificador están en `training/orion_training/architecture.py`; la plantilla no está aprobada y conserva tokenizer/rights pendientes.

### Presupuesto teórico de inferencia

Para contexto 2.048 y KV cache F32, el estimador obtiene:

| Variante de pesos | Peso del modelo | Total conocido con KV, scratch y logits |
|---|---:|---:|
| F32 | 1.959 MB | 1.989 MiB |
| BF16 en matrices + normas F32 | 980 MB | 1.054 MiB |
| TERNARY5 + escalas F32 + normas F32 | 99,7 MB | 215,3 MiB |

Las estimaciones cuantizadas incluyen el padding por tensor y una escala F32 por fila de matriz. El total conocido añade KV cache, scratch y logits. No incluye runtime, allocator, tokenizer cargado, temporales de entrada/salida, sistema operativo, otras aplicaciones ni overhead del formato. **No es una medición RSS ni demuestra compatibilidad con 2 GiB.**

Esta configuración es un objetivo inicial para un primer modelo generalista que coincida con el runtime propio. Antes de un entrenamiento completo se necesita un piloto pequeño, datos aprobados, un tokenizer entrenado y una exportación golden que verifique los pesos contra `ORION_DECODER_V1`. El número 0.5B no garantiza capacidad conversacional; la calidad deberá medirse.

## 3.2. Tokenizer del primer modelo: 0.0.1.39

El tokenizer previsto para `ORION-Core-0.5B-Base` es ByteLevel BPE con 32.768 IDs: 256 bytes base, 32.499 merges y 13 tokens especiales ORION. El trainer usa `tokenizers==0.19.1` solo durante el proceso offline de preparación; el runtime final carga los bloques OTK/OTV v2 y no depende de esa biblioteca.

El flujo lee en streaming exclusivamente `train.jsonl`. Verifica el hash del manifiesto y del split, el conteo de registros, el `corpus_id` y que cada fuente con registros tenga `rights_review.status=approved` en el manifiesto y en el informe de auditoría. Los splits validation y test no se abren. Cambios en el archivo, registros fuera de train y textos con tokens de control ORION literales bloquean la ejecución.

El perfil usa NFC, el regex ByteLevel aceptado por el importador y un alfabeto base de 256 bytes. Los merges se entrenan antes de agregar los 13 tokens especiales; se exige el vocabulario exacto, sin IDs inventados para completar la cuenta. El JSON intermedio se normaliza a las reglas OTK v2 y se vuelve a cargar con la biblioteca Tokenizers; después `orion-tokenizer-import` valida y convierte el resultado a `tokenizer.otk` y `token_vocab.otv`.

El manifiesto del artefacto registra el ID del tokenizer, SHA-256 de JSON/OTK/OTV, procedencia del corpus y un `tokenizer_bundle_sha256` canónico del par OTK/OTV. Ese digest se copia a `model.tokenizer.sha256` en el manifiesto del experimento cuando se apruebe y congele el artefacto.

La CI prueba exportación e importación con un conjunto pequeño de datos sintéticos. Esta comprobación no crea el tokenizer real de ORION-Core: las fuentes reales siguen pendientes de revisión humana y el modelo de lenguaje aún no se ha entrenado.

## 3.3. Preparación de secuencias: ORSQ v1

Después de congelar un tokenizer aprobado, `orion_training.sequence_data` valida el `run-manifest`, el hash del bundle OTK/OTV, el schema/corpus ID, el SHA-256 de train y validation y la revisión de derechos de todas las fuentes que aportaron registros. El run manifest debe declarar exactamente `training_splits: ["train"]`, `validation_split: "validation"` y `sealed_test_split: "test"`.

El preparador abre únicamente `train.jsonl` y `validation.jsonl`. No admite un argumento test, no abre `test.jsonl` y no crea un `test.orsq`. Para SFT, usa la plantilla:

`<|bos|><|im_start|><|role|><|im_sep|>content<|im_end|>...<|eos|>`

La máscara marca como objetivos solo el contenido assistant, el cierre del turno assistant y EOS. BOS, cabeceras, roles y contenido user/system se conservan como contexto pero no producen pérdida. Los registros de texto normal supervisan los tokens de texto y EOS. El entrenador causal debe usar `tokens[:-1]` como entrada, `tokens[1:]` como etiquetas y `loss_mask[1:]` como máscara.

Cada archivo ORSQ v1 contiene un encabezado con versión, vocabulario, conteos y digest SHA-256 del cuerpo, seguido de registros con longitud, IDs u32 y una máscara de pérdida compactada por bits. Los registros que excedan el contexto se dividen en ventanas con un token de solapamiento; el primer token repetido de cada nueva ventana queda enmascarado para no entrenarlo dos veces.

La CI verifica todo con fixtures sintéticos, incluidos los objetivos SFT, la integridad del ORSQ y que validation pueda prepararse cuando no existe un archivo test. Esto es el dataset local que el trainer futuro podrá consumir, no un entrenamiento ya ejecutado.

## 3.4. Lector y verificación de ORSQ: 0.0.1.41

`orion_training.orsq` valida los archivos binarios del dataset antes de pasarlos al trainer. Comprueba encabezado/versionado, vocabulario, secuencias, número de tokens, IDs dentro del rango, máscara bit-packed, bits de padding y SHA-256 del cuerpo. El lector opera por registro y no materializa todos los datos. El preparador ORSQ lo ejecuta sobre train y validation antes de emitir el manifiesto de salida.

El lector aplica un límite por defecto de 16.384 tokens por secuencia y un máximo absoluto de 1.048.576. La configuración inicial ORION-Core limita la ventana a 2.048 tokens. Las ventanas sin objetivos supervisados se omiten y cuentan como `context_only_windows_skipped`; las ventanas de respuesta preservan el contexto reciente. La CLI `orion_training.orsq` permite inspeccionar datasets locales; los checksums detectan corrupción accidental, no son firmas digitales.

## 4. Por qué no elegir Qwen3-0.6B como maestro

`Qwen/Qwen3-0.6B` se mantiene como baseline de comparación, no como maestro principal. Tiene 0.6B parámetros y su tarjeta declara soporte para más de 100 idiomas, pero el estudiante de ORION pretende comenzar en torno a 0.5B. Un maestro de tamaño casi igual ofrece menos margen para transferir capacidades que uno de 4B.

`Qwen/Qwen2.5-0.5B-Instruct` permanece como candidato de interoperabilidad para el trabajo Qwen2 ya documentado, no como decisión de identidad ni como maestro de ORION. El perfil Qwen2/QDC1 existente no debe reinterpretarse como compatibilidad Qwen3.

## 5. Referencia específica de español

Añadir `alvar-legaz/Alfa-1-0.5B-Instruct` a la batería comparativa:

- Revisión fijada: `549ab1f930dc6cda08aaecc5cbf45ecb451e4a8c`.
- Licencia declarada: Apache-2.0.
- Aproximadamente 520M parámetros, español/inglés, entrenado desde cero por sus autores.
- Su informe técnico describe un presupuesto de 80B tokens y publica mediciones en español. Es un baseline útil para comparar tokenización, mezcla de corpus y comportamiento conversacional de modelos pequeños; no debe copiarse su corpus o receta sin comprobar sus fuentes y licencias.

Los resultados de benchmarks propios o de un informe individual no son una verdad universal. ORION debe reproducir una evaluación equivalente con prompts, datos retenidos y condiciones publicadas.

## 6. Piloto antes del modelo completo

Antes de iniciar el objetivo de 0.5B:

- crear una muestra de corpus con procedencia, licencia, idioma y deduplicación;
- entrenar un piloto pequeño para verificar que el pipeline aprende y que la pérdida de validación desciende;
- probar el formato de checkpoint, reanudación, semilla y exportación;
- generar un lote pequeño de datos de Qwen y medir coste por ejemplo, tasa de rechazo y diversidad;
- comparar el mismo piloto con y sin datos sintéticos;
- congelar un conjunto de evaluación antes de ajustar hiperparámetros.

Solo después de medir el piloto se fijarán tokens de entrenamiento, pasos, duración, tamaño final, hardware y coste. No se afirma que un número pequeño de ejemplos convierta por sí solo un modelo pequeño en un generalista competente.

Un precedente útil es Alfa 1: un modelo de alrededor de 520M parámetros entrenado desde cero con un presupuesto publicado de 80B tokens. Sirve para mostrar que un modelo pequeño generalista requiere una cantidad importante de datos y cómputo; no convierte 80B en una obligación ni en una predicción para ORION.

## 6.1. Admisión de datos: 0.0.1.34

El repositorio incorpora el auditor `training/orion_corpus`. Toda fuente debe aparecer en un manifiesto versionado con ID, tipo, URI, revisión fijada, licencia y `rights_review` aprobado con revisor, fecha, evidencia y notas. Los ejemplos sintéticos deben registrar modelo maestro/revisión/licencia/términos, prompt versionado y configuración de generación. El auditor no interpreta que una licencia sea apta por sí sola: la revisión humana debe comprobar el uso previsto.

El auditor separa `train`, `validation` y `test`, normaliza NFC, valida los ejemplos text/SFT y deduplica por contenido mediante SQLite sobre disco, priorizando evaluación frente a entrenamiento. Genera hashes SHA-256 e informe. En modo estricto no escribe splits ante rechazos; una fuente no aprobada siempre bloquea. No descarga corpus ni genera datos de Qwen.

La implementación de la puerta no equivale a tener un corpus. El siguiente paso es seleccionar fuentes concretas y revisar sus condiciones una por una, reunir un lote pequeño con evidencia y congelar los datos de evaluación antes de destilar ejemplos. No se debe ejecutar todavía un entrenamiento largo ni afirmar calidad a partir de datos sintéticos sin validar.

## 6.2. Inventario de fuentes candidatas: 0.0.1.35

El catálogo con revisiones exactas se mantiene en `training/corpus/source-registry.json`; el razonamiento de uso y los riesgos por fuente están en [ORION-CORE-DATA-PLAN.md](ORION-CORE-DATA-PLAN.md).

- OASST1 es el candidato SFT prioritario, sujeto a revisión de contribuciones, privacidad/PII y reconstrucción determinista de mensajes humanos. Se propone excluir `synthetic=true`, `deleted=true`, `review_result=false` y conservar el split de validation fuera de train.
- FineWeb-2 `spa_Latn` es candidato de texto para preentrenamiento. ODC-By cubre la base de datos; no demuestra por sí sola derechos sobre cada página subyacente.
- Wikipedia español se difiere por sus declaraciones CC-BY-SA/GFDL y los requisitos de atribución/ShareAlike.
- xP3x se difiere hasta mapear las licencias de sus fuentes upstream.
- Global-MMLU español se reserva exclusivamente para evaluación; sus preguntas de test no se entrenan ni se envían como prompts al maestro.

`training/corpus/pilot-manifest.template.json` contiene solo OASST1 y FineWeb-2 y mantiene ambas fuentes en `pending`. El auditor debe bloquear cualquier split hasta que un revisor humano registre la decisión, la fecha, evidencia y notas. No se debe sustituir `pending` por `approved` para ejecutar una prueba técnica.

## 6.3. Adaptador local OASST1: 0.0.1.36

El repo incluye training/orion_corpus/oasst.py y su contrato en [OASST-ADAPTER.md](OASST-ADAPTER.md). Convierte un export local de mensajes OASST1 a conversaciones SFT, pero exige que el registro de fuentes contenga una revisión humana aprobada para la SHA fijada. Con el estado actual pending, el adaptador falla antes de leer los mensajes.

Hay que exportar los splits Hub train y validation por separado. La selección de respuestas usa rank 0 cuando hay varias alternativas; permite rank ausente para una respuesta singleton y nunca promociona una respuesta inferior si la preferida está filtrada. El adaptador no descarga datos y cada JSONL SFT producido debe pasar después por el auditor principal.

Este paso solo implementa y prueba la transformación. No se ha convertido OASST1 real, aprobado su uso ni ejecutado SFT.

## 7. Herramientas de entrenamiento y despliegue

- Entrenamiento/investigación: Python y PyTorch en el entorno de entrenamiento; Transformers/TRL pueden utilizarse para generación y SFT si las pruebas de compatibilidad lo confirman.
- Modelo maestro: ejecución de Qwen3 en el entorno de preparación de datos, no en el dispositivo destino.
- Inferencia: runtime Rust ORION, formato ORX, tokenizador OTK/OTV y ejecución CPU/offline.
- Conversión: exportación controlada desde el checkpoint de entrenamiento a ORX, con tensor map, hashes y pruebas golden.
- Cuantización: experimentar después del baseline BF16/F16. TERNARY5/INT8/INT4 serán variantes derivadas solo si mantienen calidad y rendimiento medidos.

## 8. Criterios de éxito del primer modelo

No se llamará beta a ORION-Core por crear un checkpoint. Debe:
- generar conversaciones estables y coherentes en español e inglés;
- superar un baseline pequeño de control en una batería retenida y reproducible;
- demostrar conocimiento general, seguimiento de instrucciones, matemáticas y código dentro de sus límites;
- mostrar una tasa de errores factuales y respuestas no sustentadas medida;
- cargarse desde ORX y conversar completamente offline;
- publicar tamaño, RSS pico, contexto, TTFT y tokens/s en hardware identificado;
- incluir hashes, receta, tokenizer, procedencia y licencias de los datos y modelos maestros.

## Referencias fijadas

- Qwen3-4B-Instruct-2507: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- Qwen3-8B: https://huggingface.co/Qwen/Qwen3-8B
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
- Qwen2.5-0.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- Alfa 1 training report: https://arxiv.org/abs/2612.14880
- Knowledge distillation survey (2026): https://futuretech.mit.edu/publication/knowledge-distillation-in-large-language-models-from-model-compression-to-capability-transfer


## 3.5. Reproducibilidad estricta del trainer: 0.0.1.50

El trainer activa temporalmente `torch.use_deterministic_algorithms(True)`, desactiva los caminos TF32 y fija los flags de cuDNN. En CUDA configura `CUBLAS_WORKSPACE_CONFIG=:4096:8` antes de las operaciones BLAS. Los valores globales previos de PyTorch/backend y la variable de entorno se restauran al terminar, incluso si la ejecución falla.

El informe de entrenamiento registra esos controles junto con las versiones de Python, PyTorch y Safetensors, la semilla y los hashes de todos los insumos. La CI ejecuta dos entrenamientos sobre el mismo ORSQ sintético y exige hashes de shards y pérdidas idénticos. Esta comprobación valida la ruta CPU de referencia; no demuestra identidad bit a bit entre GPUs, generaciones de hardware, drivers o versiones de bibliotecas. El modo determinista puede fallar expresamente cuando PyTorch detecta una operación sin implementación determinista, en vez de continuar silenciosamente con resultados no reproducibles.

La reanudación de una ejecución conservando estado AdamW, GradScaler, scheduler y posición exacta del sampler sigue siendo una tarea separada; los checkpoints Safetensors publicados en este hito continúan conteniendo pesos, no estado del optimizador.

 
## 3.6. Reanudación exacta y checkpoint de entrenamiento: 0.0.1.51

El trainer puede pausar en límites de actualización del optimizador y continuar desde un archivo de estado atómico. Conserva el modelo, estados AdamW, GradScaler, scheduler, RNG de Python/PyTorch/CUDA, RNG local del sampler, índice de época, contador de secuencias y buffer de mezcla por índices ORSQ. El fingerprint vincula la reanudación a hashes de los manifiestos y splits, modelo, arquitectura, receta, precisión, dispositivo y versión de PyTorch.

El buffer del sampler se guarda como índices de registro para evitar duplicar en disco grandes buffers de secuencias. Al cargarlo, los registros se reconstruyen desde ORSQ y se vuelve a verificar su checksum. Los tests sintéticos comparan una ejecución interrumpida/reanudada con una ejecución continua y exigen igualdad exacta de todos los tensores Safetensors y de las pérdidas. Los SHA-256 de archivos siguen utilizándose para integridad y procedencia, no para comparar serializaciones de checkpoints independientes. El scheduler actual es constante y se conserva explícitamente; una política variable de learning rate será un cambio posterior de receta y deberá probarse por separado.

En CPU, el modo determinista fija temporalmente un hilo intra-op durante el entrenamiento para estabilizar reducciones numéricas usadas por clipping de gradiente. El valor anterior se restaura; el coste en throughput se debe medir en cada plataforma.
