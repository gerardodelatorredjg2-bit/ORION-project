# Changelog

## ORION 0.0.1.53

- Añade un sidecar experimental de dos bits por peso ternario: cuatro pesos por byte, con código reservado `11` y padding neutral obligatorio.
- Valida el sidecar una vez y reutiliza tiles acotados de 256 pesos para producto punto AVX2/NEON, sin expandir matrices completas.
- Mantiene el sidecar fuera del formato ORX, del loader y de la ruta de inferencia predeterminada.
- Añade benchmark comparativo TERNARY5 scalar, TERNARY5 SIMD experimental, TERNARY2 SIMD e i8 en anchos de 256, 1.024 y 4.096.
- En el runner x86_64, T2 SIMD superó TERNARY5 scalar 1,147x/1,094x/1,094x; el coste de reempaquetado y validación se recuperó tras 16,7/24,7/24,6 matvecs por matriz.
- La estimación para ORION-Core-0.5B es 99,73 MB para TERNARY5 frente a 124,22 MB para T2, un coste adicional de 24,48 MB (pesos, escalas y normas; no RSS).
- Añade un benchmark de siete proyecciones lineales por capa para medir el comportamiento integrado; debe superar CI antes de considerar sus cifras.
- El sidecar permanece experimental hasta medir RSS, tiempo de carga, inferencia completa y hardware ARM NEON/x86 AVX2 físico.

## ORION 0.0.1.52

- Añade un prototipo experimental de producto punto TERNARY5 AVX2 y NEON con fallback escalar; no se activa en la ruta de inferencia predeterminada.
- Decodifica temporalmente bloques acotados de 256 valores ternarios para vectorizar sin expandir las matrices completas.
- Añade `ValidatedTernary5Matrix`: valida códigos, padding y escalas una vez; permite reutilizar los pesos comprimidos por token.
- Compara SIMD experimental, packed escalar e i8 para matrices de 256, 1.024 y 4.096 columnas.
- En el runner x86_64 CI, el prototipo AVX2 rindió 0,940x/0,966x/0,969x del packed escalar en esos tamaños (regresión aproximada del 3–6%), con error máximo 0. Por no mejorar velocidad, el runtime conserva el packed escalar como predeterminado.
- Clippy, tests y compilación cruzada AArch64 pasan; aún faltan medidas físicas ARM/x86 y un rediseño SIMD que supere la referencia escalar.

## ORION 0.0.1.51

- Añade checkpoint de estado completo del trainer con escritura atómica, restauración segura mediante `weights_only=True` y fingerprint de entradas.
- Guarda/restaura modelo, momentos AdamW, GradScaler, scheduler constante, RNG de Python/PyTorch/CUDA y posición del sampler.
- Convierte el sampler buffered-shuffle en un iterador restaurable que serializa índices ORSQ en lugar de copiar sus secuencias.
- Permite pausa explícita mediante `--max-steps` junto a `--resume-state`, y continuación usando una nueva carpeta de salida.
- Rechaza reanudaciones si cambian manifiestos, hashes ORSQ, arquitectura, receta, precisión, dispositivo o versión de PyTorch.
- Añade una prueba sintética de pausa/reanudación que compara todos los tensores del checkpoint final con una ejecución continua y comprueba el rechazo de datos alterados.
- Fija temporalmente un hilo intra-op en CPU durante el modo determinista para estabilizar las reducciones del clipping; restaura el número de hilos previo al salir.
- No procesa datos reales ni modifica la puerta de derechos; OASST1 y FineWeb-2 siguen pendientes de revisión humana.

## ORION 0.0.1.50

- Activa algoritmos deterministas estrictos de PyTorch durante el entrenamiento y configura cuBLAS/cuDNN para evitar rutas conocidas no deterministas.
- Desactiva TF32 y cuDNN benchmark durante el entrenamiento, y restaura al finalizar los flags globales y la variable de entorno modificados.
- Registra en `training-report.json` los controles de determinismo y su alcance, junto con la semilla y las versiones de las bibliotecas.
- Añade una prueba sintética que entrena dos veces con la misma semilla y compara hashes de shards Safetensors, pérdidas y pasos de optimización.
- Mantiene intactas las restricciones de procedencia: no descarga ni ingiere datasets reales y no cambia ningún estado de aprobación.
- La repetibilidad se exige dentro del mismo entorno de software/hardware; no se afirma igualdad bit a bit entre plataformas.
- La reanudación con estado AdamW/GradScaler, scheduler, RNG y posición del sampler sigue pendiente.

## ORION 0.0.1.49

- Añade un expediente de revisión preliminar de derechos y privacidad para OASST1, FineWeb-2 y la separación del benchmark Global-MMLU.
- Mantiene todas las fuentes en `pending`; no autoriza descargas, exportaciones ni entrenamiento con datos reales.
- Endurece el adaptador OASST1: exige una señal `labels.pii` válida y contada, excluye cualquier valor positivo y falla cerrado ante etiquetas ausentes, duplicadas o malformadas.
- Admite tanto el mapa JSON `labels.pii={value,count}` como la representación Parquet `name/value/count`.
- Añade pruebas para PII positivo, señal ausente/invalidada y no promoción de respuestas rank inferiores.
- Documenta que la señal PII es solo un filtro inicial y no certifica que los textos restantes estén libres de datos personales.

El estado del dataset sigue requiriendo una revisión humana de licencias, consentimiento, privacidad y condiciones de uso. No se han procesado datos reales ni entrenado pesos ORION-Core.

## ORION 0.0.1.48

- Añade logits golden de PyTorch para prefill con contextos de 1, 2 y 3 tokens usando exactamente los mismos pesos del checkpoint sintético.
- Comprueba en Rust esos tres tamaños mediante `prefill` repetido sobre la misma sesión, verificando que cada llamada reinicia y reconstruye correctamente el contexto.
- Comprueba que un quinto `advance` después de llenar los ocho slots devuelve `ContextFull` sin cambiar la longitud de la sesión ni el buffer de logits.
- Añade pruebas del decoder de referencia con tres semillas independientes y longitudes de contexto 1, 2, 8, 32 y 64.
- Mantiene el límite de paridad numérica y la separación total respecto a cualquier corpus real o split test.

La validación cubre un solo checkpoint sintético de 1.236 parámetros; las semillas adicionales prueban robustez del forward PyTorch, no paridad Rust de otros checkpoints.

## ORION 0.0.1.47

- Extiende la prueba dorada de ORION_DECODER_V1 desde un único `advance` a cuatro avances consecutivos.
- Reutiliza una única sesión Rust y su KV cache hasta llenar el contexto de ocho tokens, sin reiniciar el decoder.
- Compara doce logits, finitud, longitud de contexto y selección greedy en cada paso con los prefijos completos de PyTorch.
- Verifica que cada token enviado a `advance` coincide con el token greedy seleccionado en el paso anterior.
- Mantiene pesos sintéticos deterministas y el mismo empaquetado Safetensors→ORX; la prueba sigue siendo pequeña y reproducible.

La paridad cubre ahora prefill + cuatro avances sobre una misma KV cache para un decoder sintético de 1.236 parámetros. No demuestra todavía paridad con pesos ORION-Core reales, otros seeds/contextos ni calidad conversacional.

## ORION 0.0.1.46

- Amplía el golden fixture PyTorch con logits para la secuencia extendida después del primer token greedy.
- Verifica que el decoder de referencia PyTorch procesa el prompt completo de cinco tokens.
- Extiende la prueba end-to-end Rust para ejecutar `prefill` y luego `advance` sobre la misma sesión KV.
- Compara logits incrementales, longitud de contexto y selección del siguiente token greedy frente al golden PyTorch.
- Mantiene el mismo checkpoint Safetensors sintético, el empaquetado ORX y la carga real del runtime.

La validación demuestra prefill + un paso incremental para 1.236 parámetros sintéticos. No implica generación larga ni un checkpoint ORION-Core real.

## ORION 0.0.1.45

- Añade fixture PyTorch dorado con pesos deterministas no nulos para ORION_DECODER_V1.
- Comprueba que el forward de referencia PyTorch reproduce los logits guardados en el fixture.
- Extiende el test Rust del empaquetador para cargar el ORX mediante `load_decoder_artifact`, ejecutar el decoder con KV cache y comparar logits.
- Comprueba tolerancia absoluta máxima de 3e-5 en logits seleccionados y coincidencia del siguiente token greedy.
- Añade la prueba de golden logits al job PyTorch CPU de CI.

La paridad se ha demostrado para una configuración sintética pequeña de 1.236 parámetros. No acredita todavía el modelo 0.5B ni un checkpoint real.

## ORION 0.0.1.44

- Añade el comando Rust `orion-pack` para empaquetar checkpoints Safetensors F32 de ORION_DECODER_V1 como ORX.
- Define el mapa semántico de tensores y valida nombres, formas, IDs ORMF, dtype y conteo de parámetros.
- Contrasta hashes SHA-256 de shards e índice global con el training report.
- Verifica el hash exacto del bundle OTK/OTV asociado al entrenamiento.
- Rechaza valores F32 no finitos y transmite los pesos al escritor ORX por streaming de 64 KiB.
- Escribe ORMF, ODC1, tokenizer y tensores; valida el contenedor resultante con inspect_decoder_load_requirements.
- Añade un test end-to-end con tokenizer y pesos sintéticos y un smoke test del CLI.

Este hito acredita empaquetado y validación estructural, no generación real ni paridad de logits. No incluye pesos entrenados reales ni aprobación de corpus.

## ORION 0.0.1.43

- Añade `orion_training.train_decoder` para consumir ORSQ validado y entrenar ORION_DECODER_V1 con AdamW.
- Verifica run/preflight/sequence manifests, hashes de train y validation, tokenizer y arquitectura antes de crear el checkpoint.
- Lee train.orsq para optimización y validation.orsq para evaluación; no abre ni resuelve test.orsq.
- Implementa batches con padding a la derecha, labels y loss mask desplazados, acumulación de gradientes y clipping.
- Aplica una inicialización normal estable con escala de proyecciones residuales y grupos AdamW que excluyen las normas del weight decay.
- Exporta pesos F32 en shards Safetensors con índice, config y training report de procedencia.
- Añade tests CPU sintéticos de entrenamiento, pérdidas, hashes, exportación, límites de escritura y exclusión de test.
- Amplía CI con el job PyTorch de integración del entrenador y documenta el uso en docs/ORION-TRAINER.md.

El hito valida el bucle con datos sintéticos pequeños. No se ha aprobado ni procesado un corpus real, no se ha entrenado el modelo 0.5B y aún falta convertir el checkpoint a ORX y demostrar paridad de logits con Rust.

## ORION 0.0.1.42

- Añade una implementación de referencia PyTorch opcional para el forward ORION_DECODER_V1.
- Replica embeddings atados, proyecciones Q/K/V/O sin bias, RoPE intercalado, GQA, RMSNorm pre-norm y SwiGLU.
- Expone formas tensoriales y conteo de parámetros para contrastar la configuración de arquitectura.
- Añade tests CPU de forma, finitez, causalidad, padding y propagación de gradientes.
- Separa el job CPU de PyTorch de la CI principal y mantiene PyTorch fuera del runtime Rust y de las herramientas de auditoría.

Este hito valida el grafo de referencia a pequeña escala. Aún no implementa el entrenamiento ORSQ, no genera checkpoints Safetensors y no contiene pesos entrenados de ORION-Core.

## ORION 0.0.1.41

- Añade `orion_training.orsq`, lector incremental del formato binario ORSQ v1.
- Valida magic, versión, flags, tamaño del encabezado, vocabulario, número de secuencias y conteo total de tokens.
- Comprueba límites de secuencia, IDs de token, tamaño de la máscara, bits de padding y presencia de objetivos supervisados.
- Verifica SHA-256 del cuerpo durante el escaneo inicial y vuelve a calcularlo al iterar para detectar modificaciones posteriores.
- Mantiene lectura por registro y un límite por defecto de 16.384 tokens por secuencia, con máximo absoluto configurable de 1.048.576.
- Conecta el lector con el preparador: train/validation ORSQ se vuelven a validar antes de publicar el sequence manifest.
- Añade CLI `orion-orsq-inspect`, smoke test CI y pruebas de truncamiento, checksum, IDs fuera de vocabulario, máscaras y mutación del archivo.

Este paso endurece el dataset preparado; no ejecuta entrenamiento neuronal ni crea pesos del modelo.

## ORION 0.0.1.40

- Añade `orion_training.sequence_data` para convertir train y validation auditados a archivos binarios ORSQ v1.
- Exige run manifest aprobado, arquitectura `ORION_DECODER_V1`, tokenizer_id/hash/vocabulario coincidentes y configuración de splits sin fugas.
- Verifica SHA-256/conteos de ambos JSONL, hash del corpus manifest, audit report y aprobación registrada de todas las fuentes con registros.
- No acepta una ruta de test, no abre `test.jsonl` ni genera un artefacto de test.
- Construye secuencias con BOS, tokens de rol ORION, separadores, cierres de turno y EOS; el contenido SFT del asistente es el único texto conversacional supervisado.
- Mantiene enmascarados BOS, cabeceras, contenido user/system y el contexto solapado; texto de pretraining y tokens de respuesta assistant/EOS se marcan como objetivos.
- Trocea secuencias largas en ventanas con solapamiento de un token sin duplicar su pérdida.
- Define ORSQ v1 con header, IDs u32, loss mask bit-packed y SHA-256 del cuerpo; incluye secuencia manifest con hashes y conteos.
- Añade tests sintéticos para lectura ORSQ, máscara de pérdida, solapamiento, validation, digest del tokenizer y rechazo de cambios/overwrite.

La prueba utiliza solo fixtures sintéticos y un tokenizer de test. No se ha abierto ni procesado el test real, no hay corpus real aprobado y todavía no se entrenan pesos ORION-Core.

## ORION 0.0.1.39

- Añade `orion_training.tokenizer_train`, entrenador ByteLevel BPE en streaming para el split `train.jsonl` auditado.
- Comprueba el hash del manifiesto del corpus, SHA-256/conteo del train split y el `corpus_id`.
- Exige estado de auditoría `ready` y revisión `approved` para todas las fuentes que aportaron registros, tanto en el manifiesto como en la auditoría.
- Rechaza registros que no pertenezcan a `train`, textos con spellings literales de tokens especiales, datos inválidos y cambios del fichero durante la lectura.
- Fija NFC y el perfil ByteLevel ya admitido por el runtime OTK/OTV v2.
- Reserva 256 tokens base, aprende los merges y agrega los 13 tokens ORION al final; exige el tamaño exacto de vocabulario.
- Normaliza los flags ByteLevel y los campos BPE vacíos en el JSON para igualar el contrato estricto del importador Rust.
- Convierte `tokenizer.json` a `tokenizer.otk` y `token_vocab.otv` mediante `orion-tokenizer-import`.
- Genera manifiesto de artefactos con SHA-256 individuales y `tokenizer_bundle_sha256`.
- Añade tests sintéticos de integración para derechos, hashes, splits, IDs especiales y lectura OTK/OTV; CI fija `tokenizers==0.19.1` y ejecuta la importación Rust.

Las pruebas no usan corpus real. No se han descargado ni aprobado fuentes del piloto, ni se ha entrenado aún el tokenizer real de ORION-Core o los pesos del modelo.

## ORION 0.0.1.38

- Define una configuración candidata exacta para `ORION-Core-0.5B-Base` usando el grafo existente `ORION_DECODER_V1`.
- Fija 30 capas, hidden size 1024, 16 cabezas Q, 4 cabezas KV, dimensión intermedia 4096, vocabulario 32768 y contexto 2048.
- Calcula exactamente 489.747.456 parámetros con embeddings atados, RoPE intercalado, RMSNorm y proyecciones sin bias.
- Añade estimación de tamaños F32, BF16 y TERNARY5, escalas, KV cache, scratch y logits; identifica explícitamente lo que queda fuera del cálculo.
- Extiende el preflight para comprobar que tokenizer, contexto y parameter_target coincidan con la configuración real y reportar el presupuesto estimado.
- Actualiza la plantilla del experimento para dejar la arquitectura definida, manteniendo aprobación, tokenizer y datos en estado draft/pending.
- Añade pruebas de parámetros, GQA, layout RoPE, bias, tamaños de tensor y estimación de memoria.
- Documenta la propuesta en `docs/ORION-CORE-0.5B-CONFIG.md` y ejecuta la comprobación de configuración en CI.

La configuración es un objetivo técnico verificable, no un checkpoint entrenado ni una afirmación de que el modelo quepa en 2 GiB. Los presupuestos son estimaciones de tensores/buffers conocidos; RSS, calidad, velocidad y entrenamiento real siguen pendientes.

## ORION 0.0.1.37

- Implementa `training/orion_training/preflight.py` para comprobar la configuración aprobada de una ejecución ORION-Core antes de entrenar.
- Verifica los esquemas de manifiesto, los campos obligatorios, los valores numéricos finitos, el tokenizer y sus hashes.
- Comprueba que el SHA-256 del manifiesto de corpus siga coincidiendo con el registro de auditoría.
- Vuelve a calcular los hashes de `train.jsonl`, `validation.jsonl` y `test.jsonl`, valida cada línea JSONL y confirma los conteos.
- Restringe el conjunto de entrenamiento a `train`; deja `validation` solo para validación y `test` sellado para evaluación.
- Añade un informe `ready_to_start` que declara explícitamente `training_started=false`; la herramienta no inicia entrenamiento ni modifica pesos/datos.
- Publica informes exclusivamente, sin sobrescribir resultados previos, y añade una CLI con smoke test en CI.
- Añade la guía de uso y las pruebas para cambios de hash, derechos pendientes, configuración no aprobada, fugas de test y salidas existentes.

Este hito repara el control previo del pipeline. No implica que haya fuentes reales aprobadas, corpus procesado, entrenamiento iniciado ni pesos ORION-Core disponibles.

## ORION 0.0.1.36

- Añade training/orion_corpus/oasst.py, adaptador local OASST1 flat-messages JSONL/JSONL.GZ → SFT ORION.
- Exige identidad de dataset y SHA fija, revisión humana de derechos aprobada en el source registry y confirmación explícita de revisión; el estado real de OASST1 sigue pendiente y bloquea el procesamiento.
- Exige exportaciones separadas de los splits Hub train y validation; no descarga datos ni etiqueta el export combinado como train.
- Reconstruye rutas por message_tree_id, parent_id y message_id, y conserva metadatos de procedencia.
- Aplica filtros de ready_for_export, deleted=false, review_result=true, synthetic=false, idioma y texto.
- Conserva nodos filtrados en SQLite para resolver correctamente respuestas hermanas; selecciona el único rank=0 y admite rank ausente solo para respuestas singleton.
- Nunca promociona una respuesta rank inferior si la respuesta preferida fue filtrada; aborta ante JSON/UTF-8/estructura malformada.
- Escribe JSONL de salida sin sobrescribir, con publicación atómica y reporte SHA-256/filtros.
- Añade pruebas de derechos pendientes, revisión incorrecta, rutas multi-turn, singleton sin rank, alternativa preferida filtrada, JSON malformado, ambigüedad y auditoría SFT end-to-end.
- Añade smoke test de python -m orion_corpus.oasst --help a CI y documenta el flujo en docs/OASST-ADAPTER.md.

El adaptador no descarga datos ni cambia aprobaciones. No hay conversaciones OASST1 procesadas ni corpus real aprobado; la revisión de derechos sigue siendo un gate humano.

## ORION 0.0.1.35

- Añade un inventario versionado de candidatos de datos para ORION-Core con SHA inmutable, config, papel propuesto, licencia declarada, riesgos y decisión.
- Registra OASST1 y FineWeb-2 español como candidatos prioritarios, ambos con derechos en estado `pending`.
- Separa Wikipedia y xP3x como candidatos diferidos por obligaciones ShareAlike o procedencia upstream.
- Reserva Global-MMLU español como evaluación solamente, con instrucción explícita de mantener el test sellado y fuera de prompts del maestro.
- Añade un manifiesto piloto compatible con `orion_corpus`, bloqueado por defecto hasta que una revisión humana apruebe cada fuente.
- Añade tests que verifican SHAs, estado pendiente y que el auditor no publica splits cuando se usa una fuente de la plantilla.
- Documenta los filtros, la reconstrucción de conversaciones OASST1, riesgos de derechos y el proceso del primer lote.

Este hito selecciona candidatos para revisión, no aprueba su uso, no descarga datos ni genera splits. No hay corpus real ni entrenamiento ejecutado.



## ORION 0.0.1.34

- Añade un auditor offline de corpus JSONL para ORION-Core, implementado con biblioteca estándar de Python y almacenamiento deduplicador SQLite en disco.
- Exige un manifiesto de fuentes con revisión fijada, licencia y revisión explícita de derechos; las fuentes pendientes o rechazadas bloquean los registros usados.
- Añade procedencia específica para ejemplos sintéticos de maestros: ID/revisión/licencia/términos, versión de prompt y configuración de generación.
- Valida UTF-8, claves JSON duplicadas, idioma, split, tipos text/SFT, roles, tamaños y campos desconocidos.
- Normaliza NFC y saltos de línea; deduplica contenido a través de fuentes, splits y etiquetas de idioma con prioridad test > validation > train.
- Separa train/validation/test y genera hashes SHA-256, métricas de idioma/fuente/split y motivos de rechazo.
- En modo estricto no publica splits si hay registros rechazados; ninguna opción permite omitir el bloqueo de derechos.
- Añade pruebas de procedencia, bloqueo, deduplicación, fugas de evaluación, SFT, NFC, repetibilidad y protección contra sobrescritura.
- Ejecuta la suite de auditoría y el smoke test de CLI en CI.
- Documenta el flujo en `docs/ORION-CORE-CORPUS.md`.

Este hito aporta una puerta de admisión y auditoría, no selecciona datasets ni declara que haya un corpus real aprobado. No entrena pesos, no invoca Qwen y no descarga datos.



## ORION 0.0.1.33

- Añade `MatrixWeights::Bf16(&[u16])` para matrices BF16 row-major sin expansión permanente.
- Ejecuta matvec BF16×F32 con conversión exacta BF16→F32 en registros y acumulación F64.
- Añade embedding lookup BF16 que convierte solo la fila solicitada y valida antes de modificar la salida.
- Conecta BF16 al embedding inicial, al decoder y al LM head atado.
- Valida tamaños, formas y valores finitos; añade pruebas para matrices rectangulares, subnormales, NaN/Inf y salida transaccional.
- Conserva las rutas F32 y TERNARY5 existentes.
- Documenta las primitivas en `docs/DECODER-MODEL.md`.

Este hito añade cómputo BF16 a las primitivas del decoder CPU; no integra todavía el loader `QWEN2_DECODER_V1`, la conversión Safetensors ni un checkpoint ORX ejecutable.



## ORION 0.0.1.32

- Fija la estrategia inicial de entrenamiento del estudiante propio ORION-Core: preentrenamiento desde cero más destilación textual a nivel de datos.
- Selecciona Qwen3-4B-Instruct-2507 (Apache-2.0, revisión fijada) como maestro principal; Qwen3-8B como verificador selectivo, no como dependencia de inferencia.
- Mantiene Qwen3-0.6B y Alfa 1 como baselines de comparación, y Qwen2.5-0.5B como referencia de interoperabilidad, no como identidad de ORION.
- Define ORION-Core como primera familia generalista, con objetivo aproximado de 0.5B parámetros y variantes Base/Instruct sujetas a conteo real.
- Añade los gates del piloto, los requisitos de procedencia/licencias y la separación entre stack de entrenamiento y runtime Rust/ORX.
- Documenta el plan en `docs/ORION-CORE-TRAINING-PLAN.md`.

Este hito fija una estrategia, un maestro y un nombre; no inicia ni completa entrenamiento y no publica pesos ORION. El tamaño 0.5B es un objetivo y la capacidad de caber en 2 GiB debe demostrarse con mediciones.



## ORION 0.0.1.31

- Añade el ID de arquitectura independiente `QWEN2_DECODER_V1` y el bloque de configuración QDC1 versionado; no altera ODC1 ni ORION_DECODER_V1.
- QDC1 declara explícitamente RoPE split-half, bias Q/K/V y embeddings/LM head atados mediante flags obligatorios.
- Añade el mapa semántico ORMF Qwen2: embedding BF16, normas F32, siete matrices BF16 y tres biases Q/K/V F32 por capa, con IDs reservados comprobados.
- Valida formas, tipos, tamaños RAW, número exacto de tensores y correspondencia entre configuración y dimensiones del manifiesto.
- Añade dtype ORMF `BF16=5` en la revisión v1.2 para describir y validar almacenamiento RAW little-endian de dos bytes por elemento; v1.0/v1.1 siguen rechazándolo.
- Añade pruebas para QDC1 round-trip, mapa de 24 capas, QKV bias, IDs reservados, BF16 y configuraciones inconsistentes.
- Documenta el contrato en `specifications/QWEN2-DECODER-1.md`.

Este hito define la configuración y el mapa de tensores, pero no carga ni ejecuta todavía el checkpoint Qwen. BF16 está reconocido por ORMF; los kernels BF16, el loader Qwen, el importador Safetensors y la comparación golden de logits siguen pendientes.



## ORION 0.0.1.30

- Añade `RopeLayout::SplitHalf` para Qwen2/Llama y conserva `Interleaved` como layout por defecto de ORION Decoder v1.
- Añade `rope_apply_in_place_with_layout` con preflight numérico transaccional y mantiene `rope_apply_in_place` como wrapper compatible intercalado.
- Añade bias opcional en proyecciones Q/K/V; se aplica después de matvec y antes de RoPE.
- Valida longitud y finitud de los bias al crear el decoder y en la ruta pública de capa.
- Mantiene el loader ORX `ORION_DECODER_V1` explícitamente intercalado y sin bias; no reinterpreta artefactos v1.
- Añade tests para RoPE split-half y sesgos Q/K/V, además de errores de forma.
- Documenta la arquitectura, conversión pendiente y presupuesto de memoria de Qwen2.5-0.5B-Instruct en `docs/QWEN2-IMPORT-PLAN.md`.

Este hito habilita primitivas matemáticas del decoder, no la carga de Qwen ORX. Aún faltan configuración/manifest versionados, tensor map específico, BF16 nativo, chat template e inferencia comparada contra logits de referencia.

## ORION 0.0.1.29

- Añade una prueba de interoperabilidad golden con el tokenizer oficial de Qwen2.5-0.5B-Instruct, fijado a una revisión inmutable de Hugging Face.
- Genera IDs de referencia con Hugging Face Tokenizers 0.19.1 durante CI y los compara con el importador y runtime OTK/OTV v2 de ORION.
- Cubre español, inglés, chino, japonés, coreano, emojis, Unicode NFC, espacios, saltos de línea, AddedTokens y tokens de control.
- Comprueba también el round-trip de decode y los IDs BOS/EOS/PAD/IM_START/IM_END.
- El test usa exclusivamente tokenizer.json; no descarga ni ejecuta los pesos del modelo.

La comparación real queda automatizada en CI. La compatibilidad se limita a la revisión y perfil probados; no implica soporte de cualquier tokenizer.json ni integración del decoder o de pesos neuronales.



## ORION 0.0.1.28

- Añade el binario `orion-tokenizer-import` para convertir offline un `tokenizer.json` ByteLevel BPE admitido a dos archivos OTK/OTV v2.
- Exige `--vocab-size` y recibe opcionalmente los IDs BOS/EOS/PAD desde la configuración del modelo.
- Limita el JSON de entrada a 64 MiB y valida el par OTK/OTV generado con el runtime unificado antes de escribirlo.
- Escribe OTK y OTV sin sobrescribir archivos existentes; si falla la segunda salida, elimina la primera creada por la misma operación.
- Añade pruebas de argumentos, rutas duplicadas y escritura exclusiva de ambos bloques.
- Actualiza `orion-inspect` para reconocer OTK/OTV v1 y v2 y eleva el límite de inspección del bloque tokenizer a 64 MiB.

La herramienta produce los dos bloques de tokenizer; no genera un modelo ORX completo ni decide la arquitectura. El llamador aporta los IDs y el tamaño de vocabulario del modelo.



## ORION 0.0.1.27

- Añade OTK/OTV v2 para ByteLevel BPE con normalización NFC, byte alphabet GPT-2 y AddedTokens.
- Añade parser/runtime OTK v2 que conserva IDs originales, tokens especiales y huecos reservados del vocabulario.
- Añade API unificada `Tokenizer`/`TokenizerScratch` para OTK v1 y v2.
- Añade importador offline estricto de `tokenizer.json` a los bloques OTK/OTV, con mapa de bytes, merges, IDs añadidos y opciones BOS/EOS/PAD/vocab_size desde la configuración del modelo.
- Rechaza claves JSON duplicadas, perfiles de normalización/pipeline no admitidos, flags de AddedTokens no soportados y JSON mayor de 64 MiB.
- Conecta el loader ORX con ambos formatos y añade una prueba end-to-end del loader v2.
- Añade pruebas de NFC, merges, AddedTokens, IDs reservados, regex ByteLevel y fronteras de whitespace.
- Documenta el formato en `specifications/ORION-TOKENIZER-2.md` y el perfil estricto en `docs/TOKENIZER-COMPAT.md`.

La compatibilidad está limitada al perfil documentado. La equivalencia golden contra la implementación Hugging Face de referencia y la importación de chat templates continúan pendientes. No se selecciona modelo ni se integran pesos entrenados.



## ORION 0.0.1.26

- Añade lectura de checkpoints Safetensors fragmentados mediante el índice global `model.safetensors.index.json`.
- Valida `weight_map`, `metadata.total_size`, claves JSON únicas y correspondencia exacta entre índice y headers de cada shard.
- Restringe nombres de shard a nombres de archivo simples `.safetensors`, rechazando rutas, traversal y separadores.
- Aplica límites globales de número de shards, tensores, bytes del índice y payload agregado.
- Añade búsqueda global de tensores y mapeo semántico explícito entre múltiples shards.
- Permite copiar o convertir BF16/F16 a F32 desde el shard correcto con buffers acotados.
- Revalida la asociación y el mapa antes de abrir el archivo; evita reconstruir índices por tensor.
- Añade pruebas de múltiples shards, copias y conversiones, asignaciones erróneas, duplicados JSON, límites y mapas alterados.

La importación es todavía neutral: no se añaden nombres de capas de un modelo concreto, transformaciones QKV/RoPE, cuantización ni importación de tokenizers. No hay un checkpoint entrenado integrado en ORION.



## ORION 0.0.1.25

- Añade mapeo explícito entre nombres Safetensors, IDs semánticos ORMF, índices de bloque ORX y dtypes objetivo.
- Valida nombres existentes y únicos, IDs no nulos, índices de bloque únicos, rank 1..4, dimensiones u32 y conteo de elementos.
- Ordena los mapas validados por tensor_id, conforme al orden canónico ORMF.
- Añade copia sin cambios F32/F16/I8 y conversiones explícitas BF16→F32 y F16→F32.
- Realiza las conversiones con buffers fijos de 32 KiB de entrada y 64 KiB de salida.
- Revalida el plan antes de copiar para rechazar estructuras modificadas o inconsistentes.
- Añade pruebas de nombres/IDs/bloques duplicados, formas y tipos incompatibles, subnormales F16, ceros con signo, infinitos y conversión en varios chunks.
- Documenta las responsabilidades del llamador y las transformaciones todavía no soportadas.

No introduce un mapa de arquitectura concreto, no transpone ni fusiona pesos y no selecciona un modelo. Las reglas de nombres de capas y transformaciones específicas se añadirán solo cuando exista una especificación de arquitectura.



## ORION 0.0.1.24

- Añade `BlockData::Owned` para crear bloques de metadatos pequeños dentro del escritor por fuentes.
- Añade `ModelOrxSourceSpec` y `write_model_orx_from_sources` para construir ORMF y empaquetar el ORX completo desde slices o rangos `Read + Seek`.
- Inserta MANIFEST de tamaño calculado, genera el directorio con `plan_orx_source_directory`, serializa ORMF y escribe con verificación incremental SHA-256.
- Evita materializar los bloques tensoriales en memoria; el buffer de datos externo sigue fijo en 64 KiB.
- Añade prueba end-to-end que empaqueta tokenizer OTK/OTV y tensor alojado en un archivo, vuelve a leer ORX/ORMF/tokenizer y verifica checksums.

La integración ahora cubre el empaquetado ORMF→ORX por streaming. El importador Safetensors sigue siendo neutral: todavía falta convertir nombres, formas y dtypes a descriptores semánticos según una arquitectura concreta. No hay pesos entrenados ni se ha elegido un modelo.



## ORION 0.0.1.23

- Añade SHA-256 incremental con estado fijo de 64 bytes y sin asignaciones.
- Añade `BlockData::Reader` y `BlockSourceInput` para describir rangos de archivos sin cargarlos en memoria.
- Añade `plan_orx_source_directory` para validar rangos, codecs, offsets, alineación, TERNARY5 y checksums por streaming.
- Añade `write_orx_from_sources`, que copia rangos con buffer fijo de 64 KiB y vuelve a verificar SHA-256 durante la escritura.
- Detecta si el contenido del origen cambia entre la primera pasada y la escritura.
- Añade pruebas con rangos de archivo, TERNARY5 corrupto, origen mutable y payload mayor que 64 KiB.
- Mantiene la API previa de slices `BlockInput/write_orx` compatible.

Este hito hace streaming el escritor físico de bajo nivel. El empaquetador de alto nivel ORMF aún recibe slices y la conexión Safetensors→ORMF→ORX sigue pendiente. No selecciona arquitectura ni modelo.



## ORION 0.0.1.22

- Añade el crate independiente `orion-import` para inspección neutral de Safetensors.
- Lee solo el prefijo y el encabezado JSON; no carga el payload de pesos en RAM.
- Valida límites, nombres, dtypes, formas, overflow, offsets contiguos y cobertura exacta del payload.
- Añade `SafeTensorIndex` con offsets absolutos y metadatos originales.
- Añade copia por tensor con buffer fijo de 64 KiB y verificación de tamaño del archivo origen.
- Añade pruebas de lectura, copia, corrupción, límites, tipos empaquetados, escalares, tensores vacíos y overflow.
- Documenta que la importación no mapea arquitectura, no convierte dtypes y no selecciona modelos.

Este hito valida y transporta bytes. Todavía no importa tokenizer.json, no hace transformaciones de pesos, ni empaqueta archivos completos mayores que la RAM: el escritor ORX actual aún recibe slices.



## ORION 0.0.1.21

- Añade `plan_orx_directory`, que comparte el preflight de `write_orx` y devuelve offsets, codecs, alineaciones, longitudes y SHA-256.
- Refactoriza el escritor para que el planner y la escritura física usen el mismo cálculo de layout.
- Añade `ModelOrxSpec` y `write_model_orx` para insertar MANIFEST, serializar ORMF y escribir el archivo ORX completo.
- Evita concatenar los pesos en un segundo buffer global; las entradas de modelo se suministran como slices.
- Añade prueba end-to-end de empaquetado con tokenizer OTK/OTV generado, ORMF, pesos de fixture, checksums y lectura posterior.
- Documenta el empaquetador y los límites explícitos de conversión.

El empaquetador trabaja con bloques ya preparados. No importa checkpoints externos ni significa que exista un modelo entrenado.



## ORION 0.0.1.20

- Añade `ManifestSpec` y `serialize_manifest` para construir MANIFEST ORMF v1.0/v1.1.
- Calcula `parameter_count` desde los descriptores y rechaza overflow.
- Valida arquitectura, revisión, índice MODEL_CONFIG, índices de bloques y límites de memoria.
- Serializa campos reservados a cero y enteros little-endian.
- Revalida el manifiesto generado con el parser ORMF antes de devolverlo.
- Añade pruebas de round-trip v1.0/v1.1, rechazo de arquitectura inválida y descriptores incompatibles.
- Documenta el constructor y su relación con el escritor ORX.

Esta capa construye metadatos consistentes, pero no importa pesos, no verifica la semántica de un checkpoint externo y no selecciona una arquitectura o modelo.



## ORION 0.0.1.19

- Añade un escritor ORX incremental para destinos `Write + Seek`.
- Calcula directorio, offsets, alineaciones y SHA-256 antes de escribir.
- Emite los bloques directamente desde los slices de entrada; no crea una copia global del payload.
- Valida MANIFEST único, longitudes RAW, descriptor TERNARY5, códigos reservados y padding neutro.
- Añade pruebas de round-trip con el parser, alineación, checksums, entradas inválidas y destino no vacío.
- Documenta el contrato del escritor y separa explícitamente la escritura del contenedor de la conversión de modelos.

La implementación es infraestructura de empaquetado: aún no importa checkpoints externos, no genera ORMF automáticamente y no implica que exista un modelo entrenado.



## ORION 0.0.1.18

- Reestructura el matvec TERNARY5 para procesar primer grupo, grupos interiores y último grupo de cada fila por segmentos.
- Elimina la condición de pertenencia a fila por peso.
- Sustituye el `match` ternario dentro del bucle por acumulación `activation × weight`.
- Conserva decodificación mediante la LUT existente y validación previa de códigos/padding.
- Amplía la prueba de referencia a 12 filas y 17 columnas para cubrir offsets y cruces de grupo.
- CI #182: formato, Clippy, tests, AArch64 y diez smoke benchmarks pasaron.

Tres ejecuciones independientes en Intel Xeon 6975P-C, 4 vCPU: CI #182 F32 9.592 / TERNARY5 12.771 tokens/s; CI #183 F32 9.679 / TERNARY5 12.883 tokens/s; CI #184 F32 9.604 / TERNARY5 12.981 tokens/s. Ratios 1,331×, 1,331× y 1,352×. Payload de pesos/escalas 14,87× menor y error de logits igual al baseline: MAE 0,082155, máximo 0,349648. La mejora se repitió en dos VMs de la misma clase de CPU; hacen falta pruebas ARM físicas y RSS real.


## ORION 0.0.1.17

- Añade `decoder_matrix_compare`, benchmark end-to-end de prefill para dos instancias del decoder de dos capas con las mismas formas y pesos sintéticos de origen.
- Compara matrices F32 con matrices TERNARY5 y escalas F32 por fila; la cuantización ocurre fuera de la región medida.
- Mide tokens/s de prefill después de una pasada de calentamiento con KV/scratch preasignados.
- Informa bytes de matrices, normas y escalas, ratio de almacenamiento y desviación absoluta de logits frente a F32.
- Integra el benchmark en GitHub Actions.
- Corrige documentación de DecoderModelWeights y aclara que el codec ya usa una LUT constante para los 243 códigos válidos.

Resultados de CI run #175 (commit 3de1836, Intel Xeon 6975P-C, 4 vCPU/KVM): F32 9.588 tokens/s y 427.264 bytes; TERNARY5 1.799 tokens/s y 28.732 bytes; ratio de almacenamiento 14,87× y throughput 0,188×. Error de logits medio/máximo: 0,082155/0,349648. Un runner AMD EPYC 7763 separado dio 6.021 vs 1.790 tokens/s (ratio 0,297×). El resultado confirma el ahorro de bytes y la penalización de velocidad del kernel actual. No mide generación de un modelo entrenado, calidad conversacional, RSS total ni rendimiento en ARM físico. Los pesos son deterministas y sintéticos.


## ORION 0.0.1.16

- Añade MatrixWeights para proyecciones F32 y TERNARY5 empaquetadas con escala F32 por fila.
- Conecta Q/K/V/O, Gate/Up/Down, embedding lookup y LM head tied al camino directo TERNARY5.
- Mantiene matrices ternarias en bytes packed durante la carga y la inferencia; no las expande a F32.
- Separa el preflight de almacenamiento F32 (normas y escalas) y bytes packed.
- Valida todos los códigos TERNARY5 y el padding neutro al construir el modelo; evita reexaminar toda la matriz en cada token.
- Actualiza el loader ORX para validar descriptor, codec, cuantización, escala y campo quantization del directorio.
- Añade prueba ORX end-to-end mixta F32/TERNARY5 con 1 397 parámetros lógicos; genera EOS usando el decoder.
- Añade tests para padding, código reservado, escalas no finitas, checksum corrupto y metadatos de cuantización inconsistentes.
- Actualiza el benchmark decoder_layer al contrato MatrixWeights.

Validación CI: formato, Clippy, 95 tests, compilación cruzada AArch64 y nueve smoke benchmarks pasaron. Son pruebas de integración y microbenchmarks; todavía no existe benchmark comparativo de velocidad TERNARY5/F32 en hardware físico ni RSS de un modelo real. Los pesos del fixture son sintéticos, no un checkpoint entrenado.


## ORION 0.0.1.15

- Extiende ORMF a v1.1 con una referencia al bloque ODC1; mantiene lectura de ORMF v1.0.
- Añade el tipo de bloque ORX MODEL_CONFIG (0x0006) para los parámetros específicos del decoder.
- Añade ODC1 de 32 bytes: query_heads, kv_heads, intermediate_size, rope_theta y rms_epsilon.
- Añade preflight de carga con tamaños de buffers F32, KV cache y scratch calculados mediante operaciones checked.
- Añade loader ORX por bloques para ORION_DECODER_V1; valida IDs, formas, conteo, F32 RAW, escalas y SHA-256.
- Conecta los bloques OTK/OTV con orion-runtime y exige un token EOS válido.
- Decodifica los tensores F32 bloque a bloque en almacenamiento del llamador; no carga el archivo ORX completo.
- Añade fixture ORX diminuto de extremo a extremo: inspección, carga, round-trip UTF-8 y generación EOS con el decoder.
- Añade una prueba que corrompe el bloque de pesos y verifica que la carga falla por checksum.

La ruta actual es F32 RAW y sirve como baseline funcional, no como formato de pesos eficiente para 2 GiB. El fixture usa parámetros sintéticos, no es un modelo conversacional entrenado.


## ORION 0.0.1.14

- Añade OrionDecoder, wrapper que valida y mantiene embeddings, normas y pesos F32 de toda la pila.
- Conecta embedding lookup, todas las capas decoder, RMSNorm final y cabeza LM tied con la matriz de embeddings.
- Añade OrionDecoderSession como implementación de AutoregressiveModel con prefill y advance.
- Mantiene la KV cache por capas en buffers externos fijos; el scratch se valida antes de ejecutar.
- Valida dimensiones, formas exactas, pesos no finitos, IDs, prompt vacío, capacidad de contexto y logits.
- Si una operación falla tras iniciar un forward, reinicia la sesión para evitar conservar un estado KV ambiguo.
- Añade pruebas de una pila sintética de dos capas, avance incremental, reset e integración con generate_into.

La pila ya puede ejecutar una arquitectura completa de referencia con pesos suministrados por el llamador, pero todavía no carga modelos ORX, integra tokenizer/chat ni dispone de pesos entrenados. Las pruebas no representan calidad conversacional ni inferencia de un checkpoint real.


Los cambios del proyecto se documentan aquí. La versión del contenedor ORX, la versión del proyecto ORION y las versiones Cargo de cada crate son independientes.

## ORION 0.0.1.13

- Añade decoder_layer_forward para procesar un token en un bloque pre-norm.
- Conecta RMSNorm, proyecciones Q/K/V, RoPE, KV cache, atención GQA, proyección O y residual.
- Conecta RMSNorm pre-MLP, Gate/Up, SiLU×Up y proyección Down.
- Acepta pesos row-major y scratch F32/F64 proporcionados por el llamador; no reserva memoria.
- Conserva hidden sin cambios si el forward falla y deja el token KV pendiente para que el caller lo descarte.
- Cambia la KV cache a confirmación explícita: la última capa llama commit_token tras completar atención, MLP y residual.
- Añade pruebas de un bloque de referencia, dos capas encadenadas y fallo por overflow; benchmark sintético en CI.

El forward es una primitiva de ejecución por capa y token, no un modelo completo. No hay todavía embedding, cabeza LM, carga ORX de pesos ni checkpoint conversacional entrenado.

## ORION 0.0.1.12

- Añade KV cache F32 de capacidad fija sobre buffers K/V proporcionados por el llamador.
- Calcula elementos y bytes necesarios con checked arithmetic y valida capacidad exacta.
- Escribe cada token en orden ascendente de capas y publica solo el prefijo de la capa actualizado.
- Confirma context_len cuando todas las capas han escrito el token.
- Añade reset, descarte de tokens parciales, validación de NaN/Inf y rechazo de contexto lleno.
- Integra la vista de caché con GQA incremental en una prueba.
- Añade tests de memoria, orden, contexto y reutilización, y benchmark de escrituras preasignadas.

La caché no se asigna por sí misma ni está conectada todavía a un decoder completo.


## ORION 0.0.1.11

- Añade RoPE intercalado para tensores de cabezas concatenadas, con posición absoluta y frecuencias configurables.
- Añade atención incremental causal Grouped-Query Attention para una consulta y un prefijo KV activo.
- Comparte cada cabeza KV entre su grupo contiguo de query heads y aplica escala 1/sqrt(head_dim) y softmax estable.
- Usa scratch f64 del llamador y evita asignaciones durante ambas operaciones.
- Valida dimensiones, buffers, entradas no finitas y overflow de RoPE antes de modificar la salida.
- Añade tests de rotación, agrupación GQA, estabilidad numérica y errores, además de benchmark de primitivas.

La revisión no contiene aún KV cache propia, prefill por lotes, proyecciones conectadas a GQA, decoder completo ni pesos entrenados.

## ORION 0.0.1.10

- Kernel de proyección densa F32 row-major con acumulación F64 y bias opcional.
- Validación de dimensiones, entradas no finitas y resultados fuera del rango F32.
- Pruebas de referencia, formas inválidas, NaN, infinito y overflow.
- Benchmark de proyección densa y ejecución como smoke test en CI.
- Especificación ORION Decoder Baseline v1 con mapa de tensores, GQA, RoPE, RMSNorm, SwiGLU y cálculo de KV cache.
- Investigación documentada de RWKV-7 y Mamba-2 para mantener abierta la decisión de arquitectura.

La revisión no incluye todavía una red neuronal completa, carga de tensores ORX, pesos entrenados ni generación de lenguaje real. ORION Decoder Baseline v1 es un contrato experimental, no una arquitectura final.

## ORION 0.0.1.9

- Interfaz AutoregressiveModel con reset, prefill y avance incremental.
- Bucle generate_into con buffers del llamador, límites, EOS y stop reasons.
- Sampling Greedy, TopK y TopP con softmax estable y desempates deterministas.
- Generador pseudoaleatorio reproducible por semilla.
- Cancelación atómica comprobada entre pasos.
- Validación de IDs, capacidad de buffers, temperaturas, p y logits finitos.
- Scratch de candidatos reutilizable sin asignaciones por token.
- Tests con modelo simulado para EOS, límites, cancelación, reproducibilidad y errores.
- Benchmark de coste de muestreo para vocabulario de 32k.

El bucle está desacoplado de una arquitectura: aún no hay capas neuronales conectadas, pesos entrenados ni generación conversacional real.

## ORION 0.0.1.8

- Crate orion-tokenizer sin dependencias externas.
- Tokenizador byte-level BPE con fallback de todos los 256 bytes e identidad UTF-8.
- Parser de bloques OTK v1 y OTV v1 con validación estricta de IDs, offsets y fusiones.
- Encode/decode sobre buffers del llamador y scratch preasignado para evitar crecimiento en inferencia.
- Entrenador byte-BPE offline, determinista y con desempate por IDs.
- Serialización de bloques del tokenizador y vocabulario.
- Protección para que el texto del usuario no genere IDs de tokens de control automáticamente.
- orion-inspect valida ahora MANIFEST, TOKENIZER y TOKEN_VOCAB, incluidos sus checksums.
- Benchmark de codificación BPE y pruebas de round-trip español, símbolos y emojis.

La elección BPE aún es una referencia de ingeniería; falta compararla cuantitativamente con Unigram. No se incluye corpus de producción, modelo neuronal ni generación de texto.

## ORION 0.0.1.7

- Esquema binario ORMF v1 para metadatos de modelo, dimensiones y descriptores de tensor.
- Parser de manifiesto sin copias de pesos ni asignaciones dinámicas de registros.
- Validación de IDs canónicos, dimensiones, parámetros, tipos, cuantización, codecs y longitudes.
- Validación de referencias a bloques ORX TOKENIZER, TOKEN_VOCAB y TENSOR_DATA.
- Validación de referencias de escala a tensores F32 y detección de bloques duplicados.
- CLI offline orion-inspect para abrir ORX por Read + Seek, validar el bloque MANIFEST y mostrar sus metadatos.
- Pruebas de manifiestos válidos, campos reservados, versiones no soportadas y referencias corruptas.
- Especificación de compatibilidad ORMF v1.

El esquema continúa siendo experimental. No se incluye un modelo entrenado, grafo neuronal, tokenizer ejecutable ni generación de texto.

## ORION 0.0.1.6

- Arena scratch de capacidad fija sobre un buffer proporcionado por el llamador.
- Reservas alineadas, handles invalidados al reset y seguimiento de high-water mark.
- Perfiles explícitos de presupuesto de memoria para escenarios de 2 GiB y 4 GiB.
- Detección de CPU una vez por proceso y dispatch de suma residual AVX2 / NEON.
- Fallback escalar disponible en todas las arquitecturas.
- Intrinsics aislados en un módulo dedicado y documentados con sus precondiciones.
- RMSNorm y SiLU×Up validan overflow antes de modificar la salida.
- TERNARY5 matvec valida el flujo de códigos antes de escribir el resultado.
- Pruebas de equivalencia SIMD, colas, alineación y errores transaccionales.
- CI añade comprobación de compilación cruzada AArch64.

La revisión no declara aceleración medida hasta registrar benchmarks en hardware identificado. El kernel TERNARY5 matvec permanece escalar; todavía no hay tokenizer, modelo entrenado ni generación de tokens.

## ORION 0.0.1.1

- Lector de contenedores ORX con directorio validado y límites configurables.
- Detección de bloques solapados y verificación SHA-256.
- Codificador y decodificador TERNARY5 con buffers del llamador.
- Pruebas de todos los 243 códigos válidos, códigos reservados y padding.
- Microbenchmark CPU dedicado al codec.
- Integración del parser de contenedores en orion-runtime.
- Especificación ORX y roadmap actualizados.

La revisión no contiene todavía un modelo neuronal, un tokenizer ni generación de texto.

## ORION 0.0.1.2

- Añadido OrxReader basado en Read + Seek.
- Apertura de encabezado y directorio sin cargar el archivo completo.
- Lectura de un bloque en un buffer reutilizable del llamador.
- Verificación SHA-256 diferida al leer cada bloque.
- Límites predeterminados de bloque reducidos para dispositivos pequeños.
- Integración del lector por bloques en el runtime.
- Documentación de límites y métricas de lectura.

La revisión aún no contiene un esquema interno definitivo de MANIFEST, tokenizer ni un modelo neuronal ejecutable.

## ORION 0.0.1.3

- Tabla constante de decodificación TERNARY5 de 1 215 bytes.
- Kernel escalar TERNARY5 matriz-vector sin expansión completa de pesos.
- Buffers de activación, escala y salida proporcionados por el llamador.
- Pruebas de filas completas, filas parciales, dimensiones y resultado matemático.
- Benchmark comparativo entre la ruta empaquetada y una referencia i8.
- Documentación del diseño y límites del kernel.

No incluye todavía SIMD, paralelismo, grafo neuronal, tokenizer ni generación de tokens.

## ORION 0.0.1.4

- Separación explícita entre orx-format (contenedor y codecs) y orion-runtime (operaciones matemáticas).
- Kernel TERNARY5 matriz-vector trasladado a orion-runtime.
- API pública de decodificación de un grupo TERNARY5.
- Benchmark de orx-format limitado a encoder y decoder.
- Benchmark independiente del runtime frente a una referencia i8.
- Documentación y roadmap actualizados para reflejar la frontera entre formato y motor.
- CI ejecuta benchmarks de codec y runtime y registra hardware del runner.
- Publicada la primera línea base TERNARY5 con comparación frente a i8.

La revisión sigue sin incluir un grafo neuronal completo, tokenizer, pesos entrenados ni generación de tokens.

## ORION 0.0.1.5

- RMSNorm con normalización RMS y escala aprendida.
- Operación SiLU×Up fusionada in-place, estilo SwiGLU.
- Softmax estable in-place.
- Suma residual in-place con verificación previa de overflow.
- Embedding lookup row-major hacia buffer del llamador.
- Argmax con desempate determinista a favor del primer índice.
- Pruebas para valores de referencia, formas incorrectas, NaN, infinito y overflow.
- Microbenchmark aislado de operaciones vectoriales y ejecución en CI.

La revisión sigue sin incluir un grafo neuronal completo, tokenizer, pesos entrenados ni generación de tokens.
