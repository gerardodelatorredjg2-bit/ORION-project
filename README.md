# ORION

**ORION** es un proyecto para crear una IA conversacional local, generalista y ultraligera, junto con su propio motor de inferencia y su propio formato de modelos: **ORX**.

> Estado: **0.0.1.51 — reanudación segura y reproducible del entrenamiento**. El trainer activa algoritmos deterministas de PyTorch, registra sus controles y comprueba que dos ejecuciones CPU sintéticas con la misma semilla producen exactamente los mismos tensores de pesos y pérdidas. Ahora también puede pausar y reanudar restaurando AdamW, GradScaler, scheduler, RNG y posición del sampler ORSQ, con prueba de equivalencia frente a una ejecución continua. La revisión de derechos de 0.0.1.49 sigue vigente: OASST1 y FineWeb-2 continúan pendientes de decisión humana; no hay ingesta real, corpus aprobado ni pesos ORION-Core entrenados.

## Objetivo

Construir un asistente conversacional que:
- Funcione sin servicios remotos durante la inferencia.
- Sea útil en español y otros idiomas.
- Tenga conocimientos generales: historia, ciencia, matemáticas, cultura, programación y conversación cotidiana.
- Pueda ejecutarse en CPU y escalar a dispositivos con recursos muy limitados.
- Tenga consumo de memoria medido y controlable, con **2 GiB de RAM física como escenario mínimo de investigación**.
- Use un runtime y formatos desarrollados en este proyecto.

## Principios de ingeniería

1. **Medir antes de afirmar.** Toda mejora debe venir acompañada de benchmarks reproducibles.
2. **CPU primero.** La ruta universal no debe necesitar GPU.
3. **Memoria primero.** Evitar copias, asignaciones temporales y cachés que crezcan sin control.
4. **Sin dependencias remotas en inferencia.** El producto final no debe necesitar una API, servidor o conexión a Internet para conversar.
5. **Formato verificable.** ORX y ORMF validan límites, tamaños, tipos y referencias antes de ejecutar.
6. **Arquitectura investigada, no elegida por moda.** Se compararán alternativas mediante calidad y rendimiento medibles.
7. **Honestidad técnica.** Un archivo pequeño no garantiza un modelo inteligente; capacidad, datos, entrenamiento y hardware siguen importando.

## Componentes

- **ORION Runtime:** operaciones matemáticas, presupuestos de memoria, generación autoregresiva, forward de capas, decoder V1, matrices F32/BF16/TERNARY5 y validación del perfil Qwen2.
- **ORX:** contenedor binario con directorio, bloques, checksums y codecs.
- **ORMF:** esquema versionado del manifiesto interno del modelo, con constructor validado.
- **OTK/OTV:** bloques propios del tokenizador byte-BPE y su vocabulario.
- **orion-tokenizer:** codificación/decodificación OTK v1 y ByteLevel OTK v2, más entrenador BPE offline.
- **orion-inspect:** CLI offline para inspeccionar ORX/ORMF y validar tokenizer OTK v1/v2.
- **orion-tokenizer-import:** convierte `tokenizer.json` al par OTK/OTV v2 con opciones explícitas.
- **ORX writer:** escritor incremental desde slices o rangos de archivos, SHA-256 streaming y planner de directorio.
- **Model packer:** empaquetador ORX que inserta y valida automáticamente el manifiesto desde slices o rangos de archivo.
- **ORMF builder:** serialización validada de metadatos y descriptores.
- **ORION Architecture:** investigación de una arquitectura neuronal propia.
- **ORION-Core:** primera familia generalista propia; configuración candidata de 0.5B, auditor de corpus, trainer de ByteLevel BPE, preparador ORSQ con máscaras SFT y preflight. Consulta la [configuración ORION-Core-0.5B](docs/ORION-CORE-0.5B-CONFIG.md), la [guía del tokenizer](docs/ORION-TOKENIZER-TRAINING.md) y la [especificación de secuencias ORSQ](docs/ORION-SEQUENCE-DATASET.md). La revisión preliminar de licencias y privacidad está en [ORION-CORE-RIGHTS-REVIEW](docs/ORION-CORE-RIGHTS-REVIEW.md).
- **ORION Knowledge Packs:** paquetes de conocimiento opcionales y utilizables sin conexión.
- **orion-import:** índice Safetensors simple/multi-shard, mapeo explícito, conversión de dtypes y conversor offline estricto de `tokenizer.json`.

## Estructura actual

~~~text
.
├── crates/
│   ├── orx-format/          # contenedor, parser, lector, escritor streaming, digest y codecs ORX
│   ├── orion-runtime/
│   │   ├── src/kernels.rs   # kernels TERNARY5 y BF16
│   │   ├── src/ops.rs       # operaciones vectoriales
│   │   ├── src/memory.rs    # arena scratch de capacidad fija
│   │   ├── src/manifest.rs  # parser ORMF v1.0/v1.1/v1.2
│   │   ├── src/generation.rs # loop de generación, muestreo y EOS
│   │   ├── src/linear.rs     # matrices F32, BF16 o TERNARY5 con escalas por fila
│   │   ├── src/attention.rs  # RoPE y atención incremental GQA
│   │   ├── src/kv_cache.rs   # KV cache fija por capas
│   │   ├── src/decoder_layer.rs # forward incremental de un bloque decoder
│   │   ├── src/decoder_model.rs # pila completa y sesión AutoregressiveModel
│   │   ├── src/model_loader.rs # loader ORX/ODC1 para ORION_DECODER_V1
│   │   ├── src/qwen2.rs      # QDC1, QWEN2_DECODER_V1 y mapa ORMF
│   │   ├── src/model_pack.rs   # constructor ORMF + empaquetador ORX
│   │   └── src/simd.rs      # dispatch AVX2 / NEON
│   ├── orion-cli/
│   │   ├── src/main.rs          # orion-inspect
│   │   └── src/tokenizer_import.rs # orion-tokenizer-import
│   ├── orion-tokenizer/
│   │   ├── src/lib.rs      # OTK/OTV v1 y API unificada de tokenización
│   │   ├── src/hf.rs       # runtime ByteLevel BPE OTK/OTV v2
│   │   └── benches/        # benchmark encode
│   └── orion-import/       # Safetensors, mapas, dtype streaming y tokenizer.json
├── training/
│   ├── orion_corpus/        # auditor de corpus y adaptador OASST1→SFT con rights gate
│   ├── orion_training/      # preflight de modelo y entrenador de tokenizer
│   └── tests/               # pruebas del pipeline de corpus y tokenizer
├── docs/
├── specifications/
├── .github/workflows/
├── Cargo.toml
├── VERSION
├── ROADMAP.md
└── README.md
~~~

## Empezar

Requiere Rust estable y Cargo.

~~~bash
cargo test --workspace
cargo test -p orion-import
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo bench -p orx-format --bench ternary5
cargo bench -p orion-runtime --bench ternary5_matvec
cargo bench -p orion-runtime --bench core_ops
cargo bench -p orion-runtime --bench sampling
cargo bench -p orion-runtime --bench linear
cargo bench -p orion-runtime --bench attention
cargo bench -p orion-runtime --bench kv_cache
cargo bench -p orion-runtime --bench decoder_layer
cargo bench -p orion-runtime --bench decoder_matrix_compare
cargo bench -p orion-tokenizer --bench encode
cargo run -p orion-tools --bin orion-inspect -- ruta/al/modelo.orx
cargo run -p orion-tools --bin orion-tokenizer-import -- --help
cargo run -p orion-tools --bin orion-tokenizer-import -- --input tokenizer.json --vocab-size 151936 --eos-id 151645 --pad-id 151643 --out-otk tokenizer.otk --out-otv token_vocab.otv
rustup target add aarch64-unknown-linux-gnu
cargo check --workspace --target aarch64-unknown-linux-gnu
~~~

El auditor de corpus se prueba sin dependencias Python externas:

~~~bash
PYTHONPATH=training python -m unittest discover -s training/tests -v
PYTHONPATH=training python -m orion_corpus --help
~~~

## Alcance real de 0.0.1.41

Se añade `training/orion_training/orsq.py`, lector de secuencias ORSQ v1 con límites de tamaño. Al abrir un archivo valida el encabezado, versión, flags, conteo de secuencias, longitud máxima, IDs dentro del vocabulario, longitud de máscaras, bits de padding y SHA-256 del cuerpo. La lectura se realiza registro por registro; no carga el dataset completo en RAM. La iteración vuelve a calcular el digest para detectar cambios posteriores a la apertura.

El preparador ORSQ ahora verifica con este lector cada archivo `train.orsq` y `validation.orsq` antes de escribir `sequence-manifest.json`. Se añade una CLI `orion-orsq-inspect` para validar y resumir un artefacto, junto con pruebas de truncamiento, corrupción, IDs inválidos, máscaras, límites de secuencia y modificación del archivo. Esta mejora valida el formato; no entrena pesos ni cambia la política de test sellado.

## Alcance real de 0.0.1.40

Se añade `training/orion_training/sequence_data.py`, que convierte los splits auditados `train.jsonl` y `validation.jsonl` en archivos binarios ORSQ v1, siempre que el manifiesto de ejecución aprobado declare el tokenizer exacto y la arquitectura `ORION_DECODER_V1`. Comprueba hashes, conteos, aprobación humana de las fuentes usadas, identidad del corpus y digest del bundle OTK/OTV. **No recibe ruta para test ni abre `test.jsonl`**.

Para registros SFT construye la plantilla `BOS + mensajes con im_start/role/im_sep/content/im_end + EOS`. El loss mask deja en cero BOS, cabeceras, texto del usuario y del sistema; marca el contenido del asistente, el fin de su turno y EOS como objetivos. Los registros de texto normal se supervisan completos. Las muestras que superan el contexto se dividen en ventanas con un token de solapamiento, enmascarado en la ventana nueva para no duplicar objetivos. ORSQ almacena IDs u32 y máscaras compactadas por bits, con SHA-256 del cuerpo en su encabezado. El preparador limita cada mensaje a 131.072 caracteres y cada conversación a 262.144 tokens para acotar memoria.

CI crea un tokenizer de fixture, lo empaqueta/importa a OTK/OTV, construye ORSQ con secuencias sintéticas, inspecciona máscaras y comprueba que puede preparar validation aunque el archivo de test no exista. Esto valida el formato y el control de separación; **no significa que haya corpus real aprobado ni entrenamiento de pesos**. La especificación está en [ORION-SEQUENCE-DATASET](docs/ORION-SEQUENCE-DATASET.md).

## Alcance real de 0.0.1.39

Se añade `training/orion_training/tokenizer_train.py`, un entrenador ByteLevel BPE que consume en streaming exclusivamente `train.jsonl` generado por el auditor. Antes de entrenar verifica el SHA-256 del manifiesto del corpus, el hash/conteo de `train.jsonl`, la identidad del corpus y que todas las fuentes realmente utilizadas estén marcadas `approved` tanto en el manifiesto como en el informe de auditoría. No lee validation/test, no descarga fuentes y no otorga aprobación de derechos.

El perfil resultante usa NFC, el regex ByteLevel compatible con el importador OTK v2, 256 tokens base y agrega los 13 tokens especiales ORION al final. El tamaño de vocabulario debe alcanzarse exactamente; no se rellenan IDs sin entrenar. El JSON se normaliza de forma canónica y se convierte con `orion-tokenizer-import` a `tokenizer.otk` y `token_vocab.otv`. El manifiesto registra hashes individuales y `tokenizer_bundle_sha256` para vincular el par al experimento. CI ejecuta un test integral con datos sintéticos, comprueba el par OTK/OTV mediante el importador Rust y verifica hashes/IDs.

La dependencia de entrenamiento está fijada en `training/requirements-tokenizer.txt`. La guía completa está en [ORION-TOKENIZER-TRAINING](docs/ORION-TOKENIZER-TRAINING.md). Los fixtures sintéticos demuestran que el pipeline funciona, pero **no equivalen a un tokenizer entrenado con el corpus real ni a un modelo de lenguaje entrenado**. Las fuentes reales siguen pendientes de revisión humana.

## Alcance real de 0.0.1.36

Se añade training/orion_corpus/oasst.py, un adaptador offline que reconstruye conversaciones OASST1 a partir de message_id, parent_id y message_tree_id, y escribe registros SFT compatibles con el auditor existente. Exige la SHA inmutable de OASST1 y que el registro local tenga una aprobación humana documentada; con el estado real pending, falla antes de leer los mensajes. Acepta un archivo JSONL/JSONL.GZ de un único split exportado por separado (train o validation); no descarga Parquet ni etiqueta el archivo combinado como train.

Filtra mensajes sintéticos, borrados, no revisados, de idioma distinto y textos inválidos. Conserva todos los nodos estructurales en SQLite para seleccionar la respuesta más preferida: usa rank 0 cuando hay varias respuestas, permite rank ausente cuando solo existe una y nunca promueve una alternativa inferior si la preferida fue filtrada. Ante JSON/UTF-8/estructura malformada, aborta. La salida no sobrescribe archivos y contiene SHA y metadatos de los mensajes de origen. Hay pruebas de reconstrucción multi-turn, singleton, exclusión de alternativas, derechos pendientes, JSON malformado y auditoría posterior. La guía está en [OASST-ADAPTER](docs/OASST-ADAPTER.md). No se ha procesado corpus real ni ejecutado entrenamiento.

## Alcance real de 0.0.1.35


Se añade un inventario versionado en `training/corpus/source-registry.json` con revisiones exactas de OASST1, FineWeb-2, Wikipedia en español, xP3x y Global-MMLU. El plan asigna OASST1 a la preparación SFT, FineWeb-2 a una posible muestra de preentrenamiento tras revisar los derechos del contenido, Wikipedia y xP3x a fases posteriores condicionadas, y Global-MMLU exclusivamente a evaluación. Cada entrada conserva riesgos, filtros y papel propuesto.

El archivo `training/corpus/pilot-manifest.template.json` solo incluye OASST1 y FineWeb-2 español y deja ambas fuentes en `rights_review.status=pending`. Dos pruebas verifican que los SHAs y estados están fijados y que el auditor bloquea cualquier intento de producir splits desde esa plantilla. No se han descargado datos ni aprobado derechos automáticamente. El plan está en [ORION-CORE-DATA-PLAN](docs/ORION-CORE-DATA-PLAN.md), [OASST-ADAPTER](docs/OASST-ADAPTER.md).

## Alcance real de 0.0.1.34

Se añade `training/orion_corpus`, una herramienta offline en Python estándar para auditar un JSONL antes del primer piloto de ORION-Core. Exige que cada registro apunte a una fuente declarada con revisión fijada, licencia y revisión humana de derechos aprobada. Las fuentes sintéticas incluyen revisión del maestro, términos, versión de prompt y configuración. Valida JSON/UTF-8, tipos text/SFT, roles e idiomas; normaliza NFC; deduplica por contenido en SQLite sobre disco y prioriza test > validation > train para evitar fugas. Genera hashes y un informe con conteos y motivos de rechazo. El modo estricto no publica los splits si hay errores; una fuente no aprobada siempre bloquea la salida. No descarga datos, no llama al maestro, no elige datasets y no entrena pesos.

Ejecuta las pruebas con `PYTHONPATH=training python -m unittest discover -s training/tests -v`. La guía de esquema y uso está en [ORION-CORE-CORPUS](docs/ORION-CORE-CORPUS.md). El piloto real sigue pendiente hasta elegir fuentes, revisar sus licencias y auditar un lote que contenga datos auténticos.

## Alcance real de 0.0.1.33

`MatrixWeights` ya acepta matrices BF16 row-major respaldadas por `u16`; el matvec convierte cada peso a F32 al usarlo y acumula en F64, sin expandir la matriz completa. El embedding lookup BF16 convierte solo la fila pedida. La pila decoder usa también esa matriz compartida como LM head. Las entradas, formas y valores finitos se validan con pruebas de salida transaccional. Esto habilita las primitivas matemáticas para el perfil Qwen2, pero todavía no existe el loader `QWEN2_DECODER_V1` ni una conversión Safetensors→ORX completa, y no equivale a generar conversaciones con un checkpoint real.

## Decisión de entrenamiento de 0.0.1.32

La primera familia de modelos se llamará **ORION-Core**. El objetivo inicial es aproximadamente 0.5B parámetros, pendiente de medir el piloto y el presupuesto real de RAM. El modelo base se entrenará con corpus curado y derechos documentados; después recibirá ajuste de instrucciones mediante destilación textual de Qwen3-4B-Instruct-2507. Qwen3-8B se reserva para revisar una parte de los ejemplos difíciles. Ninguno de estos maestros será una dependencia del runtime final.

La primera línea tendrá variantes `ORION-Core-0.5B-Base` y `ORION-Core-0.5B-Instruct` si el conteo final confirma ese tamaño. Qwen3-0.6B y Alfa 1 se usarán como comparadores; Qwen2.5-0.5B sigue siendo una referencia técnica del trabajo Qwen2, no la identidad del modelo ORION.

El inventario de candidatos, filtros y revisión de derechos está en [ORION-CORE-DATA-PLAN](docs/ORION-CORE-DATA-PLAN.md). El auditor de datos se describe en [ORION-CORE-CORPUS](docs/ORION-CORE-CORPUS.md). El plan completo, las revisiones fijas, el piloto y los criterios de publicación están en [ORION-CORE-TRAINING-PLAN](docs/ORION-CORE-TRAINING-PLAN.md). Esta decisión no significa que se haya entrenado ya un modelo.

## Alcance real de 0.0.1.31

En 0.0.1.31, `orion-runtime::qwen2` define `QWEN2_DECODER_V1` y QDC1, una configuración versionada que declara split-half, bias Q/K/V y embeddings atados sin modificar ORION_DECODER_V1. El módulo valida el mapa de 12 tensores por capa: matrices BF16, normas y biases F32, IDs reservados, dimensiones, tamaños RAW y coherencia con ORMF. ORMF v1.2 reconoce además el dtype BF16 (código 5) y valida su almacenamiento RAW de dos bytes por elemento; v1.0/v1.1 siguen rechazándolo. Todavía no hay kernel BF16 ni ruta de carga Qwen; el contrato permite preparar el importador sin inventar formatos ni reinterpretar los artefactos V1.

En 0.0.1.30 se incorporaron las primitivas matemáticas del decoder para RoPE split-half y bias opcional Q/K/V, manteniendo ORION_DECODER_V1 intercalado y bias-free. En 0.0.1.29 se añadió una prueba golden de IDs y decode contra Hugging Face Tokenizers para el tokenizer real Qwen2.5 fijado. Esas pruebas no descargan ni ejecutan los pesos neuronales.

En 0.0.1.28, `orion-tokenizer-import` proporciona una CLI offline que toma un `tokenizer.json`, exige `--vocab-size` y acepta BOS/EOS/PAD explícitos; genera los bloques `tokenizer.otk` y `token_vocab.otv`, valida el par con el runtime y no sobrescribe salidas existentes. `orion-inspect` también se actualizó para reconocer OTK/OTV v1 y v2. La CLI prepara bloques de tokenizer, no un modelo ORX completo.

En 0.0.1.27, `orion-tokenizer` incorpora OTK/OTV v2 para un perfil estricto ByteLevel BPE: NFC, byte alphabet GPT-2, merges con IDs conservados y AddedTokens. `orion-import::import_huggingface_tokenizer_json` convierte offline el JSON a OTK/OTV; el caller aporta `model_vocab_size` y BOS/EOS/PAD desde la configuración. El loader ORX usa la API unificada y acepta v1/v2. Hay pruebas de serialización, importación en fixture y carga ORX completa. No afirmamos aún equivalencia golden exhaustiva con el runtime de referencia ni importamos chat templates; esta versión no elige ningún checkpoint.

En 0.0.1.26, `orion-import::inspect_safetensors_shard_set` valida un checkpoint distribuido: el índice global `weight_map` debe coincidir exactamente con los nombres y shards reales; se comprueban claves JSON repetidas, nombres de archivo seguros, tamaños agregados y `metadata.total_size`. `ShardSetIndex::validate_tensor_mappings` crea mapas explícitos en todo el conjunto y `copy_mapped_tensor_to` copia o convierte el tensor desde el archivo correcto, sin cargar el payload completo en RAM. La apertura de los archivos queda en una función del llamador, que debe confinarla al directorio confiable y controlar enlaces simbólicos.

En 0.0.1.25, `orion-import::mapping` añade `validate_tensor_mappings`: el llamador asigna explícitamente nombres fuente a IDs ORMF e índices ORX, y el validador comprueba duplicados, rank, dimensiones, conteo de elementos y compatibilidad de dtypes. `copy_mapped_tensor_to` conserva F32/F16/I8 o convierte BF16/F16 a F32 por chunks. No adivina nombres, no transpone ni fusiona matrices y no selecciona arquitectura.

En 0.0.1.24, `orion-runtime::model_pack::write_model_orx_from_sources` conecta el constructor ORMF con el writer por fuentes. Puede insertar el MANIFEST automáticamente y escribir el tokenizer, la configuración y los tensores desde slices o rangos `Read + Seek`; no exige copiar cada tensor entero a un `Vec`. El directorio y sus SHA-256 se calculan antes de serializar ORMF, y se verifican otra vez durante la escritura. La prueba integrada empaqueta un tokenizer real del trainer interno y un tensor de fixture en un archivo externo, y luego vuelve a cargar el ORX/ORMF/tokenizer.

En 0.0.1.23, `orx-format` añade `BlockData::Reader`, `plan_orx_source_directory` y `write_orx_from_sources`. Los payloads pueden residir en archivos y se leen por rangos con un buffer fijo de 64 KiB; SHA-256 se calcula en streaming y se vuelve a verificar durante la escritura para detectar cambios del origen. En esa revisión el empaquetador de alto nivel aún usaba slices; la conexión con ORMF y rangos externos se añadió en 0.0.1.24.

En 0.0.1.22, el crate independiente `orion-import` lee únicamente el prefijo y el encabezado Safetensors, valida dtypes/formas/offsets y conserva un índice de origen. `copy_tensor_to` extrae un tensor con un buffer fijo de 64 KiB. Así se puede inspeccionar un checkpoint grande sin cargar sus pesos en memoria. Todavía no hay conversión por arquitectura ni empaquetado streaming: `write_model_orx` sigue recibiendo slices de bytes ya preparados.

La base incluye el contenedor ORX, el parser de manifiestos ORMF, el tokenizador byte-BPE OTK/OTV, operaciones matemáticas, TERNARY5, buffers de memoria acotados y dispatch residual AVX2/NEON.

El runtime incluye ahora un bucle autoregresivo independiente de la arquitectura. Gestiona prefill, logits, muestreo Greedy/TopK/TopP, semillas reproducibles, límites de tokens, EOS y cancelación. La salida, los logits y el scratch pertenecen al llamador; el muestreador reutiliza buffers y no asigna memoria por token. El runtime también ofrece una KV cache fija por capas sobre buffers externos; cada implementación de modelo debe integrarla dentro de su estado de sesión y del presupuesto total de memoria.

En 0.0.1.21, `orion-runtime::model_pack::write_model_orx` conecta el constructor ORMF y el escritor ORX. Recibe los bloques en el orden final, crea el MANIFEST a partir de los descriptores, calcula el directorio con el mismo preflight que la escritura y emite el archivo completo. Los pesos siguen siendo slices prestados y no se concatenan en una segunda copia global.

En 0.0.1.20, `orion-runtime::manifest` incorpora `ManifestSpec` y `serialize_manifest` para crear ORMF v1.0/v1.1. Calcula el conteo de parámetros, codifica campos little-endian y vuelve a validar el resultado con el parser de producción. Así ya existen dos piezas separadas para empaquetado: el serializador semántico ORMF y el escritor físico ORX.

En 0.0.1.19, `orx-format` incorpora `write_orx`: calcula el directorio y los offsets por adelantado y escribe cada bloque directamente al destino, sin concatenar el archivo completo en un segundo buffer. Aplica alineación, SHA-256 a todos los bloques y valida códigos/padding TERNARY5. Es un escritor de contenedor, no un conversor de checkpoints ni un generador de ORMF; esas capas siguen pendientes.

La revisión 0.0.1.10 añadió una proyección densa F32 row-major de referencia. La 0.0.1.11 añadió RoPE intercalado y atención causal GQA incremental. La 0.0.1.12 introdujo una KV cache fija por capas con buffers del llamador, escrituras en orden, vistas de prefijo y cálculo checked de memoria. En 0.0.1.13, la caché requiere una confirmación explícita después de completar el forward de la última capa; así puede descartarse un token si falla el MLP.

La revisión 0.0.1.13 conecta las primitivas en decoder_layer_forward: RMSNorm, proyecciones Q/K/V, RoPE, KV cache, GQA, proyección O, residual, RMSNorm y MLP SwiGLU. En 0.0.1.14, OrionDecoder une embedding, todas las capas, RMSNorm final y una cabeza LM que comparte la tabla de embeddings. OrionDecoderSession implementa AutoregressiveModel, mantiene una KV cache fija sobre buffers externos y procesa prompt/avance token a token. Las formas y valores finitos de los pesos se validan al crear el modelo; los buffers de scratch se validan al crear la sesión.

En 0.0.1.16, MatrixWeights permite F32 o TERNARY5 packed por fila, cargado desde ORX sin expansión permanente a F32. En 0.0.1.17, el comparador mostró 14,87× menos bytes, pero el kernel original era 3,37×–5,32× más lento que F32 en runners virtualizados. En 0.0.1.18 se eliminó la comprobación de límites por cada peso y se separaron explícitamente los grupos de borde e interiores. En tres CI independientes (#182, #183 y #184, Intel Xeon 6975P-C, 4 vCPU), TERNARY5 alcanzó 12.771, 12.883 y 12.981 tokens/s frente a 9.592, 9.679 y 9.604 de F32 (ratios 1,331×, 1,331× y 1,352×), conservando 14,87× menos bytes y el mismo error de logits. La repetición confirma el resultado en esa clase de runner virtualizado; faltan ARM físico, RSS real y checkpoint entrenado.

La utilidad de conversión se describe en [TOKENIZER-CLI](docs/TOKENIZER-CLI.md).

El plan del primer modelo ORION-Core está en [ORION-CORE-TRAINING-PLAN](docs/ORION-CORE-TRAINING-PLAN.md). El perfil de decoder Qwen2 está en [QWEN2-DECODER-1](specifications/QWEN2-DECODER-1.md) y su resumen en [QWEN2-PROFILE](docs/QWEN2-PROFILE.md). El formato nativo OTK v1 y el externo OTK v2 se describen en [TOKENIZER-1](specifications/ORION-TOKENIZER-1.md) y [TOKENIZER-2](specifications/ORION-TOKENIZER-2.md); la conversión externa está en [TOKENIZER-COMPAT](docs/TOKENIZER-COMPAT.md).

Consulta el [escritor ORX](docs/ORX-WRITER.md), [mapeo de tensores](docs/TENSOR-MAPPING.md), [interoperabilidad de tokenizers](docs/TOKENIZER-COMPAT.md), [CLI de importación de tokenizer](docs/TOKENIZER-CLI.md), [especificación OTK v2](specifications/ORION-TOKENIZER-2.md), [importación multi-shard Safetensors](docs/SAFETENSORS-SHARDS.md), [importador Safetensors](docs/SAFETENSORS-IMPORT.md), [empaquetador ORX](docs/MODEL-ORX-PACK.md), [constructor ORMF](docs/ORMF-BUILDER.md), [escritor incremental ORX](docs/ORX-WRITER.md), la [gestión de memoria](docs/MEMORY.md), la [ruta SIMD](docs/SIMD.md), la [generación autoregresiva](docs/GENERATION.md), la [pila decoder](docs/DECODER-MODEL.md), la [investigación del modelo](docs/MODEL-RESEARCH.md), [decisiones de arquitectura](docs/ARCHITECTURE-DECISIONS.md) y [baseline decoder](specifications/ORION-DECODER-BASELINE-1.md), [forward de capa](docs/DECODER-LAYER.md), las [especificaciones ORX](specifications/ORX-0.0.1.md), [ORMF](specifications/ORION-MANIFEST-1.md) y [OTK/OTV](specifications/ORION-TOKENIZER-1.md), y el [loader ORX](docs/ORX-MODEL-LOADER.md) y el [roadmap](ROADMAP.md).

## Rendimiento

Los microbenchmarks actuales no representan velocidad de inferencia de un modelo completo. Cada mejora debe publicar el commit, hardware, configuración, RSS, latencia, tokens/s y resultados de calidad cuando exista un modelo ejecutable. Las reglas están en [PERFORMANCE.md](docs/PERFORMANCE.md) y [BENCHMARKS.md](docs/BENCHMARKS.md).

## Licencia

Todavía no se ha seleccionado una licencia. No asumas que el contenido puede reutilizarse o redistribuirse libremente hasta que se añada una licencia explícita.
