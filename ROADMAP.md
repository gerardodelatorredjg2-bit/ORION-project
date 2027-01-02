# Roadmap ORION

Las versiones de revisión siguen el esquema descrito en docs/VERSIONING.md.

## 0.0.1.53 — Investigación de sidecar ternario TERNARY2 (experimental)

- [x] Probar un sidecar temporal de dos bits por peso: cuatro pesos por byte, con un código reservado y padding neutral obligatorio.
- [x] Mantenerlo fuera de ORX y fuera del loader/inferencia predeterminada.
- [x] Validar los códigos una vez y reutilizar tiles temporales de 256 pesos para el producto punto SIMD.
- [x] Comparar TERNARY5 scalar, TERNARY5 SIMD, TERNARY2 SIMD e i8 en matrices de 512 × 256, 512 × 1.024 y 512 × 4.096.
- [x] Medir reempaquetado TERNARY5→T2, validación y punto de equilibrio por matriz.
- [x] Documentar resultados y limitaciones en [ORION-TERNARY2-EXPERIMENT](docs/ORION-TERNARY2-EXPERIMENT.md).
- [ ] Medir RSS y tiempo de carga del modelo completo con sidecar.
- [ ] Repetir throughput, energía y temperatura en hardware x86 AVX2 y ARM NEON físicos.
- [ ] Solo considerar integración opcional cuando el beneficio de sesiones largas compense memoria y coste de preparación.

En el runner x86_64 CI, T2 SIMD supera TERNARY5 escalar un 9–15%; el coste de preparación se amortiza aproximadamente tras 17–25 matvecs por matriz. Usa un 25% más memoria que TERNARY5 y continúa siendo más lento que i8 expandido. El resultado es preliminar, usa pesos sintéticos y no demuestra mejora en inferencia completa ni en hardware móvil.

## 0.0.1.52 — prototipo SIMD y medición comparativa TERNARY5

- [x] Implementar un prototipo de producto punto AVX2 para ocho pesos por iteración.
- [x] Implementar un prototipo de producto punto NEON para ocho pesos por iteración en AArch64.
- [x] Mantener el packed escalar como ruta predeterminada de inferencia; el prototipo SIMD queda explícito y experimental.
- [x] Decodificar tiles temporales acotados de 256 valores; no expandir la matriz completa.
- [x] Exponer una vista TERNARY5 validada reutilizable para separar validación de carga y matvec por token.
- [x] Añadir pruebas de equivalencia para filas largas, offsets de grupos y colas SIMD.
- [x] Comparar el prototipo AVX2 con el packed escalar y con i8 en 256, 1.024 y 4.096 columnas.
- [x] Documentar la decisión de no activar SIMD por defecto cuando no mejora el throughput.
- [ ] Rediseñar el unpack/vectorización para superar el packed escalar sin expandir las matrices completas.
- [ ] Medir throughput, energía, TTFT y tokens/s en hardware x86 AVX2 y ARM NEON físicos antes de activar cualquier ruta SIMD.

En el runner x86_64 de GitHub, el prototipo AVX2 alcanzó 0,940x, 0,966x y 0,969x del throughput packed escalar en filas de 256, 1.024 y 4.096 columnas, respectivamente (error máximo 0). Esto equivale a una regresión de aproximadamente 3–6%; por ello permanece experimental y el camino escalar es el predeterminado. La compilación cruzada AArch64 valida compatibilidad de NEON, pero no mide rendimiento físico ARM.

## 0.0.1.51 — Reanudación segura y reproducible del trainer

- [x] Guardar atómicamente modelo, estado AdamW, GradScaler y scheduler.
- [x] Restaurar RNG de Python, PyTorch CPU/CUDA y del sampler.
- [x] Guardar la posición del sampler por índices ORSQ para no duplicar el buffer en checkpoint.
- [x] Vincular el estado a hashes de manifiestos, splits, arquitectura, receta, dispositivo y versión de PyTorch.
- [x] Pausar en límites del optimizador y reanudar sin perder el orden de secuencias ni la acumulación.
- [x] Probar con fixtures sintéticos que pausa + reanudación produce los mismos tensores de pesos y pérdidas que una ejecución continua.
- [x] Fijar temporalmente un hilo intra-op en CPU para evitar variaciones de reducción en clipping y restaurarlo al finalizar.
- [ ] Medir el coste en disco/tiempo de checkpoints completos con el modelo 0.5B en hardware de entrenamiento real.
- [ ] Evaluar scheduler variable, guardado incremental y reanudación distribuida solo con benchmarks separados.

El estado de reanudación contiene pesos y estados de optimizador de uso interno, no un artefacto publicable. La prueba no usa datos reales ni aprueba ninguna fuente.

## 0.0.1.50 — Reproducibilidad estricta del entrenamiento

- [x] Activar algoritmos deterministas de PyTorch durante el entrenamiento.
- [x] Desactivar TF32/cuDNN benchmark y fijar la configuración determinista de cuBLAS.
- [x] Restaurar el estado global de PyTorch/backend y el entorno al finalizar.
- [x] Registrar los controles deterministas y el entorno de software en el informe.
- [x] Probar dos ejecuciones CPU sintéticas con la misma semilla y comparar hashes de todos los shards y pérdidas.
- [ ] Implementar reanudación transaccional con estado AdamW/GradScaler, scheduler, RNG y posición del sampler.
- [ ] Medir repetibilidad en GPU y documentar límites por modelo de GPU, driver y versiones.

La prueba de repetibilidad usa exclusivamente ORSQ sintético; no descarga ni ingiere datasets reales. La igualdad bit a bit se exige dentro del mismo entorno CPU de CI, no entre plataformas distintas.

## 0.0.1.49 — Revisión preliminar de derechos y filtro PII OASST1

- [x] Documentar las declaraciones públicas y límites de licencia de OASST1 y FineWeb-2.
- [x] Documentar la cláusula de Common Crawl relevante a contenido rastreado y usos de IA/ML.
- [x] Mantener OASST1 y FineWeb-2 con `rights_review.status=pending`; ninguna descarga o ingesta queda autorizada.
- [x] Exigir `labels.pii` válida y contada en los mensajes OASST1; excluir señales positivas y fallar cerrado ante señales ausentes/ambiguas.
- [x] Preservar la estructura de ramas para no promover rank=1 cuando una respuesta preferida se excluya por PII.
- [x] Añadir tests sintéticos de mensajes PII, etiquetas ausentes y formas JSON/Parquet del campo.
- [x] Mantener Global-MMLU exclusivamente para evaluación y con test sellado.
- [ ] Obtener una atestación humana de derechos/consentimiento y privacidad antes de admitir cualquier muestra OASST1 real.
- [ ] Resolver derechos de contenido individual y riesgos contractuales por URL antes de reconsiderar FineWeb-2.
- [ ] Solo tras aprobación humana, exportar un lote pequeño, revisarlo manualmente y volver a auditar hashes y splits.

El expediente es una revisión pública preliminar, no asesoramiento jurídico ni una decisión de aprobación. El filtro `labels.pii` es imperfecto y no garantiza que el contenido aceptado esté libre de datos personales. La CI usa fixtures sintéticos, no ejemplos reales.

## 0.0.1.48 — Paridad multicontexto y límites de KV cache

- [x] Añadir logits golden para prefills de 1, 2 y 3 tokens con el checkpoint sintético de referencia.
- [x] Comparar los tres prefills en PyTorch y Rust con doce logits y la misma tolerancia numérica.
- [x] Repetir `prefill` sobre una sesión existente y comprobar que el contexto anterior no contamina la nueva sesión.
- [x] Al alcanzar ocho tokens, rechazar un `advance` extra con `ContextFull` sin alterar contexto ni buffer de salida.
- [x] Probar el decoder PyTorch con tres semillas y contextos 1, 2, 8, 32 y 64.
- [x] Ejecutar las comprobaciones junto a empaquetado Safetensors→ORX y carga del runtime en CI.
- [ ] Ampliar los golden Rust a otros conjuntos de pesos, seeds y una segunda configuración arquitectónica.
- [ ] Repetir la paridad con un checkpoint ORION-Core real después de aprobar los datos y completar un entrenamiento autorizado.

Las semillas adicionales ejercitan estabilidad/causalidad del decoder PyTorch. La paridad Rust sigue usando un checkpoint sintético de 1.236 parámetros; esto no demuestra calidad conversacional ni el modelo 0.5B.

## 0.0.1.47 — Paridad multistep de KV cache

- [x] Extender el fixture dorado para cuatro tokens generados consecutivamente después del prompt.
- [x] Verificar cada prefijo completo con el forward PyTorch de referencia y logits golden.
- [x] Ejecutar cuatro `advance` consecutivos en la misma sesión Rust, sin reiniciar ni reconstruir la KV cache.
- [x] Comprobar en cada paso el token greedy anterior, doce logits, finitud y longitud de contexto.
- [x] Llegar al límite configurado de ocho tokens y ejecutar la integración dentro del job CPU de CI.
- [ ] Repetir la prueba con más seeds, configuraciones y longitudes de contexto.
- [ ] Validar un checkpoint ORION-Core real cuando existan datos aprobados y entrenamiento autorizado.

La prueba valida la persistencia de estado y el camino autoregresivo incremental en un fixture sintético de 1.236 parámetros. No certifica el checkpoint 0.5B ni su calidad.

## 0.0.1.46 — Paridad incremental de KV cache

- [x] Extender el fixture PyTorch con golden logits para el prompt seguido del token greedy esperado.
- [x] Verificar el forward completo de PyTorch con la secuencia extendida `[1, 2, 3, 4, 5]`.
- [x] Ejecutar Rust `prefill([1, 2, 3, 4])` y después `advance(5)` usando la misma sesión KV.
- [x] Comparar doce logits del paso incremental con tolerancia absoluta máxima de 3e-5.
- [x] Comprobar que PyTorch y Rust eligen el mismo siguiente token greedy.
- [x] Pasar CI completa de Rust y PyTorch CPU.
- [ ] Probar varios `advance` consecutivos, más longitudes/contextos y distintas semillas de pesos.
- [ ] Probar el camino con un checkpoint real ORION-Core tras su entrenamiento autorizado.

La prueba cubre prefill + un paso incremental, pero el modelo sigue siendo sintético y diminuto (1.236 parámetros); no prueba una generación larga ni la calidad del modelo 0.5B.

## 0.0.1.45 — Paridad numérica PyTorch ↔ Rust

- [x] Fijar un fixture sintético determinista con pesos no nulos para todos los tensores ORION_DECODER_V1.
- [x] Generar logits dorados con el forward PyTorch de referencia y verificarlos en CI CPU.
- [x] Empaquetar los mismos bytes Safetensors en ORX mediante `orion-pack`.
- [x] Cargar el ORX con `load_decoder_artifact` del runtime Rust.
- [x] Ejecutar el prompt con la sesión autoregresiva y KV cache del decoder Rust.
- [x] Comparar logits en posiciones seleccionadas con tolerancia absoluta máxima de 3e-5 y comprobar el mismo token greedy.
- [x] Ejecutar CI completa: Rust, Clippy, tests, AArch64, benchmarks y PyTorch CPU.
- [ ] Extender la paridad a varios `advance` consecutivos, longitudes y contextos mayores.
- [ ] Comparar todos los logits para una gama más amplia de configuraciones, precisiones y longitudes.
- [ ] Repetir la paridad con un checkpoint ORION-Core real después de entrenarlo con un corpus aprobado.

Este hito comprueba coherencia de la arquitectura y el formato en una configuración pequeña de 1.236 parámetros. No prueba la calidad del modelo 0.5B ni sustituye una evaluación con pesos y datos reales.

## 0.0.1.44 — Conversor de checkpoints Safetensors a ORX

- [x] Añadir CLI `orion-pack` para el checkpoint F32 del trainer ORION_DECODER_V1.
- [x] Definir mapa estricto nombre→tensor_id ORMF, con formas y conteo coincidentes con el loader Rust.
- [x] Verificar los hashes de los shards y el mapa global Safetensors del training report.
- [x] Verificar el hash exacto del bundle OTK/OTV asociado al entrenamiento.
- [x] Rechazar pesos F32 no finitos y transferir matrices con buffer streaming de 64 KiB.
- [x] Escribir ORMF + ODC1 + tokenizer + tensores ORX y validar el contenedor con el inspector del runtime.
- [x] Completar CI de Rust, Clippy y test end-to-end de `orion-pack`.
- [ ] Ejecutar generación real Rust desde un checkpoint aprobado.
- [ ] Comparar logits del mismo checkpoint entre PyTorch y Rust con tolerancia numérica documentada.
- [ ] Añadir ruta de conversión cuantizada TERNARY5 después de validar el camino F32.

Este hito solo empaqueta pesos; el validador estructural del loader no equivale a ejecutar generación ni a demostrar paridad numérica. Los fixtures de CI son sintéticos.

## 0.0.1.43 — Entrenador ORSQ y checkpoints Safetensors

- [x] Validar run manifest aprobado, informe preflight, hashes de procedencia y configuración exacta ORION_DECODER_V1.
- [x] Verificar train.orsq y validation.orsq por streaming y volver a comprobar su integridad durante la iteración.
- [x] Mantener el entrenamiento limitado a train y la evaluación limitada a validation; no abrir ni consultar test desde el entrenador.
- [x] Aplicar desplazamiento causal de labels/loss mask, padding a la derecha y acumulación ponderada por cantidad de tokens supervisados.
- [x] Implementar AdamW, clipping de gradiente, precision configurable y límite de pasos explícito para depuración.
- [x] Exportar parámetros F32 en shards Safetensors con índice, configuración e informe de procedencia.
- [x] Añadir pruebas sintéticas CPU que verifican pérdidas finitas, shards, conteo de parámetros, rechazo de manifiestos alterados y que test no se abre.
- [x] Completar CI integrada Rust + PyTorch para el entrenador ORSQ.
- [ ] Entrenar con un lote real solo después de aprobar manualmente los derechos y congelar los hashes de datos.
- [ ] Añadir reanudación segura, estado del optimizador y scheduler después de validar la primera ejecución real.
- [ ] Convertir Safetensors a ORX/ORMF con mapa semántico versionado y conversión por streaming.
- [ ] Comparar logits del checkpoint convertido contra PyTorch y el runtime Rust.

Este hito incorpora un bucle de entrenamiento ejecutable, no un modelo entrenado. Los tests usan exclusivamente ORSQ sintético; no existe todavía un corpus real aprobado ni un checkpoint ORION-Core real.


## 0.0.1.41 — Lector streaming ORSQ v1

- [x] Implementar un lector ORSQ seguro por registros.
- [x] Validar encabezado, flags, secuencias, tokens, máscaras y bits de padding.
- [x] Verificar SHA-256 del cuerpo en apertura y durante iteración.
- [x] Limitar tamaño de secuencia para mantener memoria acotada.
- [x] Conectar la relectura/validación ORSQ al preparador train/validation.
- [x] Omitir y contabilizar ventanas context-only sin objetivos supervisados.
- [x] Añadir CLI de inspección y pruebas de corrupción/truncamiento.

El lector permite que el trainer futuro consuma secuencias verificadas sin cargar el dataset completo; aún no ejecuta optimización de pesos.

## 0.0.1.40 — Preparación de secuencias ORSQ

- [x] Validar un run manifest aprobado y compatibilidad de arquitectura/tokenizer.
- [x] Verificar SHA-256 y conteos de train/validation contra el auditor y la identidad del corpus.
- [x] Exigir fuentes aprobadas y mantener test fuera de las entradas del preparador.
- [x] Convertir texto y conversaciones SFT con una plantilla ORION versionada en documentación.
- [x] Enmascarar pérdida de BOS, cabeceras, contenido user/system y ventanas solapadas.
- [x] Supervisar contenido assistant, cierre de turno y EOS; texto normal usa causal LM.
- [x] Escribir ORSQ v1 con IDs u32, máscaras bit-packed, digest de cuerpo y manifiesto de salida.
- [x] Añadir tests sintéticos de integridad, pérdida SFT y separación de splits.

La herramienta crea datos de entrenamiento/validación, no ejecuta el optimizer. El conjunto test permanece sellado y no se lee.

## 0.0.1.39 — Entrenador del tokenizer ORION

- [x] Entrenar ByteLevel BPE en streaming solo desde `train.jsonl` auditado.
- [x] Verificar SHA-256 de manifiesto y train split, conteos e identidad del corpus.
- [x] Exigir `rights_review.status=approved` para cada fuente que aportó registros.
- [x] Mantener validation/test fuera de la entrada del trainer.
- [x] Reservar 256 bytes base y añadir los 13 tokens especiales ORION al final.
- [x] Exigir el tamaño exacto de vocabulario, sin IDs rellenados.
- [x] Normalizar y convertir el tokenizer a OTK/OTV v2 con el importador Rust existente.
- [x] Emitir hashes de artefactos y digest canónico del par tokenizer.
- [x] Añadir integración sintética a CI con el importador Rust, tests Python/Rust, AArch64 y benchmarks smoke.

La integración está probada con fixtures sintéticos. El corpus real no está aprobado, el tokenizer real de ORION-Core no se ha generado y no existe aún un checkpoint de lenguaje entrenado.

## 0.0.1.38 — Configuración candidata ORION-Core 0.5B

- [x] Definir dimensiones de un decoder de 489.747.456 parámetros compatible con ORION_DECODER_V1.
- [x] Fijar GQA 16Q/4KV, head_dim 64, SwiGLU 4096, RoPE intercalado y embeddings atados.
- [x] Calcular pesos F32/BF16/TERNARY5, escalas, KV cache, scratch y logits.
- [x] Validar el conteo exacto y la compatibilidad de la configuración dentro del preflight.
- [x] Actualizar la plantilla del experimento sin aprobar todavía datos, tokenizer ni entrenamiento.

Esta configuración es el primer objetivo técnico de ORION-Core. No hay pesos ni un entrenamiento ejecutado. La posibilidad de funcionar en 2 GiB debe verificarse con RSS en hardware real.

## 0.0.1.37 — Preflight reproducible de entrenamiento

- [x] Implementar la puerta previa de entrenamiento ORION-Core.
- [x] Exigir aprobación explícita del manifiesto de ejecución y campos sin marcadores pendientes.
- [x] Comprobar SHA-256 del manifiesto de corpus y de cada split auditado.
- [x] Validar JSONL, conteos y pertenencia de registros a train/validation/test.
- [x] Restringir el entrenamiento a `train`, reservar `validation` y sellar `test`.
- [x] Generar un informe reproducible `ready_to_start` sin iniciar entrenamiento.
- [x] Evitar sobrescritura del informe y añadir CLI/smoke test en CI.

La puerta previa no certifica derechos por sí sola: exige la aprobación humana registrada por el auditor. Tampoco ejecuta entrenamiento ni demuestra que exista un corpus real aprobado.

## 0.0.1 — Fundamentos

- [x] Crear el workspace Rust.
- [x] Definir principios de arquitectura y rendimiento.
- [x] Publicar el borrador del contenedor ORX.
- [x] Añadir validación inicial del encabezado.
- [x] Añadir cálculo explícito del presupuesto de memoria.
- [x] Configurar CI de formato, Clippy y tests.

No incluye modelo neuronal, tokenizer ni generación de texto.

## 0.0.1.1 — Robustez del formato y codec inicial

- [x] Leer el directorio completo con límites configurables.
- [x] Detectar bloques fuera de rango y solapamientos.
- [x] Exigir exactamente un bloque MANIFEST.
- [x] Verificar checksums SHA-256 sin dependencias de terceros.
- [x] Añadir codificador y decodificador TERNARY5 sin asignaciones internas.
- [x] Probar exhaustivamente los 243 códigos ternarios válidos.
- [x] Rechazar códigos reservados y padding no neutro.
- [x] Añadir microbenchmark CPU para el codec.
- [x] Conectar la validación ORX al runtime.

## 0.0.1.2 — Lectura por bloques y memoria controlada

- [x] Implementar lector con Read + Seek que no carga todo el modelo.
- [x] Leer encabezado y directorio sin copiar pesos.
- [x] Leer bloques en un buffer reutilizable proporcionado por el llamador.
- [x] Verificar checksum al leer cada bloque.
- [x] Aplicar límites conservadores al tamaño de bloques.
- [ ] Añadir lectura parcial de rangos dentro de bloques grandes.
- [ ] Añadir origen secuencial no seekable.
- [ ] Medir RSS y asignaciones en dispositivos ARM de poca memoria.
- [ ] Añadir herramienta CLI para inspeccionar archivos ORX.

## 0.0.1.3 — Primer kernel matemático

- [x] Crear tabla compacta de decodificación TERNARY5.
- [x] Implementar kernel TERNARY5 matriz-vector sin expandir pesos.
- [x] Escribir el resultado en buffer del llamador sin asignaciones.
- [x] Alinear el layout de la matriz con empaquetado row-major continuo.
- [x] Añadir pruebas de dimensiones, padding, filas que cruzan grupos y resultados matemáticos.
- [x] Añadir benchmark contra una referencia i8.
- [x] Registrar primera línea base de CI con hardware identificado.
- [ ] Medir el benchmark escalar en ARM y x86 físicos.
- [ ] Integrar kernels SIMD TERNARY5 en producción solo cuando superen el packed escalar en hardware objetivo (el prototipo de 0.0.1.52 aún es más lento).

## 0.0.1.4 — Separación de formato y runtime

- [x] Mantener TERNARY5 encoder/decoder dentro de orx-format.
- [x] Mover el kernel escalar matriz-vector a orion-runtime.
- [x] Exponer grupos TERNARY5 decodificados mediante una API pequeña.
- [x] Separar benchmarks de codec y operaciones matemáticas.
- [x] Documentar la frontera entre formato y motor.
- [x] Ejecutar codec y runtime benchmarks en CI.

## 0.0.1.5 — Operaciones vectoriales básicas

- [x] Implementar RMSNorm con buffers del llamador.
- [x] Implementar SiLU por Up fusionado in-place.
- [x] Implementar softmax estable in-place.
- [x] Implementar suma residual in-place con comprobación de overflow.
- [x] Implementar embedding lookup row-major.
- [x] Implementar argmax determinista.
- [x] Añadir pruebas de valores, dimensiones, NaN, infinito y overflow.
- [x] Añadir microbenchmark de operaciones vectoriales.
- [x] Ejecutar tests, Clippy y microbenchmarks en CI.

## 0.0.1.6 — Gestión de memoria y primer SIMD

- [x] Añadir arena scratch de capacidad fija con almacenamiento del llamador.
- [x] Añadir reservas alineadas, handles invalidables y medición de high-water mark.
- [x] Añadir perfiles iniciales configurables para escenarios de 2 GiB y 4 GiB.
- [x] Añadir detección de CPU en runtime con fallback escalar.
- [x] Añadir suma residual AVX2 para x86/x86_64.
- [x] Añadir suma residual NEON para AArch64.
- [x] Mantener intrinsics en un módulo aislado y documentar sus garantías de seguridad.
- [x] Hacer transaccionales las operaciones RMSNorm y SiLU×Up ante overflow.
- [x] Validar todos los códigos TERNARY5 antes de modificar la salida del matvec.
- [x] Añadir pruebas de equivalencia SIMD, longitudes de cola y slices no alineados.
- [x] Añadir comprobación de compilación cruzada AArch64 a CI.
- [ ] Registrar velocidad SIMD en hosts AVX2 reales y NEON físico.
- [x] Añadir prototipo experimental SIMD AVX2/NEON para TERNARY5 matvec (0.0.1.52); no está activo por defecto porque aún pierde frente al packed escalar.
- [ ] Añadir kernels SIMD para RMSNorm y otras operaciones tras medirlos.
- [ ] Medir RSS y asignaciones con un modelo completo en dispositivos ARM.

La ruta TERNARY5 matrix-vector sigue siendo escalar. La comprobación cruzada de AArch64 valida compilación, no sustituye la ejecución de pruebas en hardware ARM real.

## 0.0.1.7 — Manifiesto ORX y herramientas de inspección

- [x] Definir ORMF v1 binario, versionado, little-endian y documentado.
- [x] Validar identificador de arquitectura, vocabulario, dimensiones y contadores.
- [x] Validar tipos de tensor, cuantización, longitudes y cantidad de parámetros.
- [x] Validar índices de bloque, tipos TENSOR_DATA, bloques tokenizer/vocab y referencias a escalas F32.
- [x] Rechazar bloques compartidos por varios tensores, IDs duplicados y dimensiones inconsistentes.
- [x] Añadir parsing prestado sin copiar los datos de pesos ni crear mapas dinámicos.
- [x] Añadir la herramienta CLI offline orion-inspect.
- [x] Hacer que orion-inspect abra ORX por Read + Seek y lea solo el bloque MANIFEST con límite de 1 MiB.
- [x] Añadir pruebas de esquema válido, versión futura, IDs duplicados, tamaños, formas, reservas, referencias y TERNARY5.
- [x] Definir reglas explícitas de compatibilidad de ORMF v1.
- [x] Añadir un escritor/constructor incremental de archivos ORX y pruebas de round-trip del contenedor.
- [ ] Verificar checksums de tokenizer, vocabulario y todos los bloques de pesos mediante carga incremental.
- [ ] Definir la semántica interna de los tensores para una arquitectura concreta.

ORMF v1 valida metadatos estructurales; no define un grafo neuronal ni demuestra que haya un modelo ejecutable.

## 0.0.1.8 — Tokenizador reproducible y multilingüe

- [x] Elegir byte-level BPE como primera referencia determinista con cobertura completa de bytes UTF-8.
- [x] Definir normalización de identidad para conservar bytes, acentos, emojis, símbolos y código.
- [x] Implementar encode/decode con buffers del llamador y BpeScratch reutilizable.
- [x] Definir OTK v1 y OTV v1, versiones, tabla de merges, vocabulario y tokens especiales.
- [x] Validar vocabulario base de 256 bytes, offsets contiguos y reconstrucción de cada merge.
- [x] Validar orden/prioridad de merges, IDs, campos reservados y spelling de tokens especiales.
- [x] Implementar entrenador byte-BPE offline con desempate determinista y límites entre documentos.
- [x] Implementar serialización de OTK/OTV y pruebas de recarga/round-trip.
- [x] Reservar los spellings de control para que el texto ordinario no pueda producir IDs BOS/EOS por accidente.
- [x] Integrar orion-inspect con validación de OTK/OTV y checksums de los tres bloques de metadatos.
- [x] Añadir benchmark aislado de encode y publicar tokens/byte junto al throughput.
- [ ] Comparar BPE byte-level con Unigram sobre corpus español/inglés con licencia clara.
- [ ] Medir memoria máxima real del scratch y optimizar sus bytes por token.
- [ ] Crear corpus de entrenamiento multilingüe con deduplicación, mezcla y procedencia verificable.
- [ ] Publicar un vocabulario de producción solo después de medir cobertura y eficiencia en tareas reales.

El entrenador incluido es una herramienta experimental offline para pruebas y corpus pequeños; no es un pipeline de producción ni un entrenador de pesos neuronales. OTK/OTV es un formato propio y no importa directamente tokenizer.json o SentencePiece protobuf.

## 0.0.1.9 — Bucle de generación autoregresiva

- [x] Definir una interfaz de modelo con reset, prefill y avance token a token.
- [x] Implementar generación acotada en buffers del llamador.
- [x] Añadir muestreo Greedy con desempate determinista.
- [x] Añadir TopK y TopP con softmax estable en f64.
- [x] Añadir semilla determinista y tests de reproducibilidad.
- [x] Añadir terminación EOS y límites de tokens generados.
- [x] Añadir cancelación atómica entre pasos de generación.
- [x] Validar IDs de prompt/EOS, tamaño de logits/salida/scratch y logits no finitos.
- [x] Reutilizar scratch de sampling sin asignaciones por token.
- [x] Añadir propagación de errores del modelo y tests de estado.
- [x] Añadir benchmark aislado Greedy/TopK/TopP con vocabulario de 32k.
- [ ] Implementar una arquitectura neuronal real y conectar ORMF/OTK/OTV con sus pesos.
- [ ] Añadir cache de contexto/KV o estado recurrente con memoria acotada.
- [ ] Integrar el bucle con un cargador ORX completo y un modelo de prueba con pesos deterministas.
- [ ] Publicar latencia por token, RSS, contexto y pruebas en CPU x86 y ARM físicos.

La interfaz y el muestreador están implementados, pero no existe todavía una clase de modelo neuronal concreta conectada a ellos. Los tests utilizan modelos simulados y no constituyen inferencia de lenguaje.

## 0.0.1.10 — Proyecciones densas y baseline de arquitectura

- [x] Implementar matvec denso F32 row-major sin asignaciones internas.
- [x] Añadir bias opcional y acumulación F64 para una referencia numérica estable.
- [x] Validar dimensiones, NaN, infinito y overflow de salida.
- [x] Añadir tests de formas, valores y errores.
- [x] Añadir benchmark aislado del kernel y ejecutarlo en CI.
- [x] Definir ORION Decoder Baseline v1: tensor IDs, formas, GQA, RoPE, RMSNorm, SwiGLU y memoria KV.
- [x] Revisar RWKV-7 y Mamba-2 como alternativas de estado acotado y documentar los compromisos.
- [ ] Implementar RoPE, GQA causal y KV cache fija.
- [ ] Implementar la ejecución completa de cada bloque decoder y la proyección de vocabulario.
- [ ] Cargar tensores F32 desde ORX con checksum y presupuesto de memoria.
- [ ] Crear fixture ORX determinista y conectarlo a AutoregressiveModel.
- [ ] Comparar el baseline Transformer con una implementación recurrente usando idénticos datos y hardware.

Esta revisión añade la operación de proyección y el contrato de arquitectura, pero **no** contiene aún un decoder ejecutable ni un checkpoint entrenado. No se considera completado el objetivo 0.0.2.

## 0.0.1.11 — Primitivas de posición y atención

- [x] Implementar RoPE intercalado con posición absoluta y base configurable.
- [x] Validar dimensiones pares, theta, valores finitos y overflow transaccional.
- [x] Implementar atención incremental GQA con agrupación explícita de query/KV heads.
- [x] Limitar la atención al prefijo causal proporcionado por el llamador.
- [x] Usar softmax estable y scratch f64 reutilizable.
- [x] Añadir pruebas de RoPE, GQA, estabilidad y errores de memoria/dimensiones.
- [x] Añadir benchmark smoke de RoPE/GQA a CI.
- [ ] Implementar KV cache fija por capas y escritura/lectura de K/V.
- [ ] Añadir prefill token a token con RoPE y GQA conectados.
- [ ] Integrar proyecciones Q/K/V/O y MLP en un bloque decoder.
- [ ] Validar un bloque completo contra una referencia numérica independiente.

Las primitivas de esta revisión calculan atención para un único token contra un prefijo KV que ya debe suministrar la aplicación. No almacenan KV ni implementan por sí mismas una capa Transformer completa.

## 0.0.1.12 — KV cache fija por capas

- [x] Calcular los elementos y bytes de K/V con checked arithmetic.
- [x] Crear la caché sobre slices del llamador, sin asignación ni crecimiento interno.
- [x] Almacenar por capa en layout [layer, max_context, kv_heads, head_dim].
- [x] Exigir escrituras ascendentes por capa y dejar el token pendiente hasta que el forward de la última capa termina y llama commit_token.
- [x] Exponer vistas de prefijo K/V compatibles con la primitiva GQA.
- [x] Validar dimensiones, capacidades, valores finitos y contexto lleno.
- [x] Añadir reset y descarte de escrituras parciales de un token.
- [x] Probar integración de KV cache con GQA y añadir benchmark de escrituras.
- [ ] Conectar la caché al estado de sesión de un modelo autoregresivo real.
- [ ] Añadir prefill y generación usando el mismo estado persistente.
- [ ] Aplicar MemoryBudget al plan total de pesos, KV cache, tokenizer y scratch.

La caché es una primitiva de almacenamiento; todavía no hay decoder completo ni modelo entrenado. context_len solo incluye tokens terminados en todas las capas. Una escritura parcial puede descartarse y reutilizar la posición sin limpiar el buffer.

## 0.0.1.13 — Forward incremental de una capa decoder

- [x] Definir contrato de pesos F32 row-major, configuración y scratch del bloque.
- [x] Encadenar RMSNorm, proyecciones Q/K/V, RoPE, KV cache y GQA causal.
- [x] Conectar proyección O, residual, RMSNorm pre-MLP y SwiGLU Gate/Up/Down.
- [x] Mantener el estado hidden del llamador sin modificar si falla el forward.
- [x] Confirmar KV solo después de que la última capa termina también su MLP y residual.
- [x] Permitir descartar un token parcial si cualquier capa falla.
- [x] Añadir pruebas de un bloque pequeño, dos capas encadenadas y error numérico.
- [x] Añadir benchmark sintético de una capa y ejecutarlo en CI.
- [ ] Envolver el recorrido de todas las capas en una implementación AutoregressiveModel.
- [ ] Implementar embedding inicial, RMSNorm final y cabeza de vocabulario.
- [ ] Leer los tensores requeridos desde ORX y validar formas/bytes del mapa ORMF.
- [ ] Conectar el tokenizer OTK/OTV, protocolo de chat y generación completa.
- [ ] Crear un fixture ORX determinista de extremo a extremo.

La función decoder_layer_forward ejecuta una capa y un token; no carga pesos ni constituye por sí sola un modelo completo. El objetivo 0.0.2 sigue pendiente hasta tener el recorrido completo, un checkpoint y generación offline reproducible.

## 0.0.1.14 — Pila decoder y sesión autoregresiva

- [x] Añadir OrionDecoder como wrapper de toda la pila ORION Decoder Baseline v1.
- [x] Validar dimensiones, formas row-major y finitud de embeddings, normas y pesos de todas las capas al crear el modelo.
- [x] Conectar embedding lookup, recorrido secuencial de todas las capas, RMSNorm final y cabeza LM con embeddings compartidos.
- [x] Añadir OrionDecoderSession como implementación de AutoregressiveModel con prefill y avance token a token.
- [x] Mantener KV cache de capacidad fija y scratch F32/F64 en buffers externos del llamador, sin crecimiento en inferencia.
- [x] Rechazar prompts vacíos, IDs inválidos, contexto excedido y scratch insuficiente.
- [x] Restablecer el estado de la sesión si falla un forward después de modificar la KV cache.
- [x] Probar una pila sintética de dos capas y su integración con generate_into.
- [ ] Añadir carga de tensores ORX por bloques con checksums y presupuesto global de memoria.
- [ ] Conectar OTK/OTV, tokens de control y protocolo de conversación.
- [ ] Crear fixture ORX determinista de extremo a extremo y pruebas golden.
- [ ] Entrenar y publicar un checkpoint ORION útil con datos y licencias verificables.

Esta revisión completa el recorrido de inferencia de la arquitectura de referencia cuando el llamador ya dispone de pesos F32 válidos. No carga pesos desde ORX, no incluye un tokenizer integrado ni un checkpoint entrenado; los tests sintéticos prueban integración funcional, no inteligencia ni calidad conversacional. El objetivo 0.0.2 sigue pendiente.

## 0.0.1.15 — Loader ORX y tokenizer conectados al decoder

- [x] Extender ORMF de v1.0 a v1.1 sin romper manifests anteriores; v1.1 apunta al bloque ODC1.
- [x] Definir el bloque ODC1 de 32 bytes con cabezas Q/KV, dimensión intermedia, RoPE y epsilon RMSNorm.
- [x] Añadir el tipo de bloque ORX MODEL_CONFIG (0x0006).
- [x] Inspeccionar manifiesto, ODC1 y mapa de tensores antes de aceptar buffers grandes.
- [x] Calcular capacidades exactas para pesos, buffer de bloque, KV cache y scratch con checked arithmetic.
- [x] Exigir SHA-256 en bloques MANIFEST, MODEL_CONFIG, TOKENIZER, TOKEN_VOCAB y TENSOR_DATA del perfil Decoder Baseline.
- [x] Validar IDs, formas, tipo F32 RAW, cuantización cero, ausencia de escalas y cantidad exacta de parámetros.
- [x] Cargar tensores bloque a bloque en storage F32 del llamador, sin materializar el ORX completo.
- [x] Abrir OTK/OTV con el tokenizer del runtime y exigir un EOS dentro del vocabulario.
- [x] Probar un ORX completo determinista, round-trip UTF-8, construcción del decoder y generación real hasta EOS.
- [x] Comprobar que un checksum de peso corrupto se rechaza durante la carga.
- [ ] Añadir carga de formatos cuantizados directamente al grafo sin expansión F32 permanente.
- [ ] Conectar un protocolo de chat con tokens de control verificados y reglas anti-spoofing.
- [ ] Entrenar y publicar un checkpoint con datos y licencias verificables.

La prueba end-to-end usa pesos sintéticos de 1 136 parámetros. Confirma que el contenedor, el tokenizer, los pesos y el runtime están conectados; no representa un checkpoint entrenado, una IA útil ni rendimiento en hardware real. El lector exige checksums, pero SHA-256 no autentica al autor del archivo.

## 0.0.1.16 — Inferencia directa de matrices TERNARY5

- [x] Introducir MatrixWeights para matrices F32 y TERNARY5 con escala F32 por fila.
- [x] Conectar proyecciones Q/K/V/O, Gate/Up/Down y embeddings/LM head tied a la abstracción de matriz.
- [x] Ejecutar matvec TERNARY5 directamente desde bytes packed, sin materializar una matriz F32.
- [x] Separar la validación completa de códigos/padding del hot path por token.
- [x] Cargar tensores TERNARY5 a un buffer packed caller-owned y conservar normas/escalas en storage F32.
- [x] Informar requisitos de memoria F32 y packed por separado.
- [x] Validar dtype, quantization, codec, longitudes, referencias a escalas y consistencia entre directorio ORX y ORMF.
- [x] Añadir fixture ORX de 1 397 parámetros lógicos con embedding y proyección Q ternarias; ejecutar la sesión y generar EOS.
- [x] Probar padding, códigos reservados, escalas no finitas, corrupción de checksum y discrepancia de cuantización.
- [x] Adaptar el benchmark de una capa al nuevo tipo MatrixWeights.
- [x] Pasar formato, Clippy, 95 tests, cross-check AArch64 y nueve smoke benchmarks de CI.
- [ ] Medir TERNARY5 frente a F32 en throughput, latencia y RSS sobre la misma CPU física.
- [ ] Optimizar el recorrido del kernel TERNARY5 y añadir SIMD solo cuando el benchmark demuestre beneficio. El codec ya incluye una tabla LUT constante de 243 códigos.
- [ ] Probar memoria y rendimiento en dispositivos ARM reales; la compilación cruzada no equivale a una prueba física.
- [ ] Añadir protocolo de chat y publicar un checkpoint entrenado con datos/licencias verificables.

Para una matriz de R filas y C columnas, la carga de pesos TERNARY5 usa `ceil(R × C / 5)` bytes más `4 × R` bytes de escalas F32; F32 usa `4 × R × C` bytes. La reducción asintótica del payload de matriz se aproxima a 20×, pero las escalas, normas, embeddings no cuantizados, KV cache y activaciones reducen el ahorro total. No se afirma una mejora de velocidad: la ruta actual es escalar y los smoke benchmarks no comparan un decoder entrenado ni miden RSS.

El fixture de integración es sintético. Demuestra que ORX, TERNARY5, escalas, tokenizer y decoder se conectan; no demuestra que ORION sea una IA conversacional útil ni que cumpla el presupuesto físico de 2 GiB.

## 0.0.1.17 — Comparación end-to-end F32 vs TERNARY5

- [x] Añadir un benchmark de prefill para un decoder sintético completo de dos capas.
- [x] Construir dos instancias con idénticas formas y pesos F32 de origen; cuantizar las matrices de la segunda por fila a TERNARY5.
- [x] Validar ambas representaciones una vez antes del tiempo medido, y medir prefill con sesiones/KV preasignadas.
- [x] Informar tokens/s de prefill, bytes de pesos + normas/escalas, ratio de almacenamiento y error de logits.
- [x] Integrar el benchmark en GitHub Actions junto con los otros smoke benchmarks.
- [x] Registrar los resultados de dos runners: Intel Xeon 6975P-C (9.588 vs 1.799 tokens/s, ratio 0,188×) y AMD EPYC 7763 (6.021 vs 1.790 tokens/s, ratio 0,297×).
- [ ] Añadir mediciones en CPU física y ARM real, además de repetir con varias formas y tamaños de contexto.
- [ ] Medir RSS del proceso completo, allocator, buffers del tokenizer y KV cache junto con los pesos.
- [ ] Usar los datos para decidir si merece la pena cambiar el layout del kernel o añadir SIMD; la tabla LUT de códigos ya existe en orx-format.
- [ ] Publicar los resultados y criterios de aceptación para seleccionar F32 o TERNARY5 por perfil de dispositivo.

El benchmark usa pesos deterministas sintéticos, un vocabulario de 512, hidden=64, dos capas, contexto máximo 32 y prompt de 24 tokens. Cuantiza cada fila de matriz con umbral de 0.55× la media absoluta y escala igual a la media absoluta de los pesos seleccionados. Mide solo prefill, no generación token a token, entrenamiento ni calidad. Los bytes reportados son payload de matrices, normas y escalas; no incluyen allocator ni el resto del proceso. En el runner Intel Xeon 6975P-C (4 vCPU, KVM), F32 ocupó 427.264 bytes y alcanzó 9.588 tokens/s; TERNARY5 ocupó 28.732 bytes y alcanzó 1.799 tokens/s. El error medio/máximo de logits fue 0,082155/0,349648. En un runner AMD EPYC 7763 (4 vCPU, KVM), el resultado fue 6.021 frente a 1.790 tokens/s. Las diferencias entre CPUs virtualizadas son esperables; en ambas el camino ternario fue más lento. Esto no es una medición de RSS ni de un modelo entrenado.

## 0.0.1.18 — Optimización del kernel TERNARY5 basada en la medición

- [x] Reducir branches por peso en `ternary5_matvec_f32_validated` mediante acumulación `activation × weight`.
- [x] Evitar comprobaciones de pertenencia a fila por cada elemento, procesando el primer, último y grupos interiores por separado.
- [x] Comparar el resultado con el benchmark de decoder completo y conservar igual el error de logits en la fixture.
- [x] Mantener tests de referencia para tamaños 1..12 filas y 1..17 columnas, padding y límites entre grupos.
- [x] Confirmar mejora en tres runners independientes (CI #182, #183 y #184, todos Xeon 6975P-C de 4 vCPU), con ratios 1,331×, 1,331× y 1,352×.
- [ ] Medir en CPU física y ARM real; el cross-compilation AArch64 no sustituye ejecución física.
- [ ] Valorar SIMD por arquitectura solo si mejora throughput sin elevar el RSS ni romper equivalencia.

La tabla de decodificación TERNARY5 de 243 códigos ya existe (1.215 bytes); este hito no la duplica. En tres CI independientes sobre Xeon 6975P-C (4 vCPU), los resultados fueron #182: F32 9.592 / TERNARY5 12.771 tokens/s; #183: F32 9.679 / TERNARY5 12.883 tokens/s; #184: F32 9.604 / TERNARY5 12.981 tokens/s. Los ratios TERNARY5/F32 fueron 1,331×, 1,331× y 1,352×. El almacenamiento siguió en 427.264 bytes frente a 28.732 (14,87× menos) y el error de logits siguió en MAE 0,082155 / max 0,349648. La mejora es reproducible en esa clase de runner virtualizado; falta validación en hardware físico y ARM real.

## 0.0.1.19 — Escritura incremental del contenedor ORX

- [x] Añadir `BlockInput` y `write_orx` para destinos seekable.
- [x] Calcular offsets, alineaciones y tamaño final con aritmética checked.
- [x] Escribir los bloques directamente al destino sin materializar una copia completa del modelo.
- [x] Generar SHA-256 para todos los bloques.
- [x] Validar manifest único, longitudes, codecs, TERNARY5 reservado y padding neutro.
- [x] Añadir tests de round-trip con `Container::parse`, alineación y errores.
- [x] Documentar API, límites y uso desde archivo truncado.
- [ ] Añadir construcción/serialización ORMF de alto nivel y fixture ORX completa generada por API.
- [ ] Añadir importador verificable de formatos de checkpoints y tokenizers externos, manteniendo la selección de modelo abierta.

Este hito permite escribir el contenedor, pero todavía no sabe convertir un checkpoint ni declarar la semántica de sus tensores. La escritura en streaming evita duplicar el payload completo en RAM; el llamador sigue siendo responsable de aportar los slices de entrada y los metadatos correctos.

## 0.0.1.20 — Constructor de manifiestos ORMF

- [x] Añadir `ManifestSpec` para definir metadatos globales e índices de bloques.
- [x] Serializar ORMF v1.0 y v1.1 en little-endian.
- [x] Calcular `parameter_count` desde los descriptores con overflow checked.
- [x] Revalidar cada manifiesto serializado mediante el parser real del runtime.
- [x] Probar round-trip v1.0/v1.1, MODEL_CONFIG, IDs, arquitectura y errores de almacenamiento.
- [x] Documentar el flujo de construcción ORMF + escritura ORX.
- [ ] Crear un constructor de alto nivel que produzca directorio, MANIFEST y archivo ORX en una sola operación y genere fixtures completas reproducibles.
- [ ] Añadir importadores auditables de pesos/tokenizers y una representación explícita de transformaciones.

El constructor asegura coherencia estructural entre los metadatos y el directorio aportado. No garantiza que un importador haya mapeado los tensores de origen correctamente; esa responsabilidad requiere validadores y pruebas específicas de cada formato y arquitectura.

## 0.0.1.21 — Empaquetado completo ORMF + ORX

- [x] Exponer `plan_orx_directory` usando el mismo preflight que el escritor.
- [x] Generar offsets, longitudes, alineaciones y checksums coherentes con el archivo final.
- [x] Añadir `ModelOrxSpec` y `write_model_orx` para insertar y serializar MANIFEST automáticamente.
- [x] Mantener los buffers de pesos prestados sin concatenar una segunda copia del payload.
- [x] Añadir prueba end-to-end con tokenizer OTK/OTV, manifiesto, tensor RAW y checksums.
- [x] Verificar lectura posterior de ORX, ORMF y tokenizer.
- [ ] Añadir importadores verificables de pesos y tokenizers externos; la selección del modelo permanece abierta.

La prueba end-to-end demuestra el pipeline de empaquetado con un fixture sintético. No es un checkpoint entrenado ni demuestra calidad conversacional. La escritura y el planner hacen dos pasadas por los slices para calcular y volver a validar checksums; no aumentan el almacenamiento del payload en RAM.

## 0.0.1.22 — Índice de origen Safetensors

- [x] Añadir el crate independiente `orion-import`, fuera del runtime de inferencia.
- [x] Leer prefijo y encabezado sin cargar el payload de pesos.
- [x] Validar tamaños, dtypes conocidos, formas, overflow, offsets, contigüidad y tamaño exacto del payload.
- [x] Aplicar límites configurables de archivo, encabezado, tensor count, rank y bytes de payload.
- [x] Exponer un índice con nombre, dtype, shape, offset absoluto y longitud.
- [x] Copiar un tensor por bloques de 64 KiB sin materializar el checkpoint completo.
- [x] Probar escalares, dtypes empaquetados, tensores vacíos, corrupción, límites y archivos cambiados de tamaño.
- [ ] Crear un escritor ORX basado en fuentes `Read + Seek` para pasar rangos de tensor al contenedor sin guardarlos primero en slices.
- [ ] Añadir mapeos de nombres/IDs por arquitectura y conversión explícita de dtype/layout, solo después de definir cada especificación.
- [ ] Importar tokenizers externos en un módulo independiente y probar equivalencia exacta de IDs.

El importador actual es neutral y no selecciona un modelo. Inspecciona el encabezado de Safetensors en memoria acotada y copia cada tensor de manera individual. El empaquetador ORX aún recibe slices, por lo que la ruta de checkpoint completo realmente mayor que la RAM depende del siguiente escritor streaming.

## 0.0.1.23 — Escritura ORX desde fuentes streaming

- [x] Añadir SHA-256 incremental con estado fijo y sin asignaciones.
- [x] Añadir descriptor de bloques que referencia slices prestados o rangos `Read + Seek`.
- [x] Calcular directorio, offsets, alineación y checksums sin cargar rangos completos.
- [x] Validar TERNARY5 por grupos y comprobar padding al final del tensor.
- [x] Escribir rangos con un buffer fijo de 64 KiB.
- [x] Recalcular SHA-256 durante la escritura y rechazar cambios del origen.
- [x] Probar payloads que cruzan el límite de buffer, corrupción, padding y checksum.
- [ ] Conectar el writer por fuentes con el constructor ORMF de alto nivel.
- [ ] Exponer un flujo directo de tensor Safetensors a bloque ORX sin materializar cada tensor completo en RAM.

El writer físico ya soporta fuentes seekable, pero el empaquetador de modelos sigue usando slices para formar ORMF. La revisión no afirma todavía una conversión completa de Safetensors a ORX; falta integrar los índices y rangos del importador con el constructor de modelos.

## 0.0.1.24 — Empaquetado de modelos ORMF/ORX por streaming

- [x] Añadir `BlockData::Owned` para bloques pequeños generados durante el empaquetado.
- [x] Añadir `ModelOrxSourceSpec` para suministrar slices y rangos seekable.
- [x] Añadir `write_model_orx_from_sources` para insertar MANIFEST automáticamente.
- [x] Generar el directorio con el planner streaming, serializar ORMF y escribir ORX con el mismo orden de bloques.
- [x] Mantener los pesos externos en sus archivos, leyendo con buffer fijo de 64 KiB.
- [x] Verificar SHA-256 en preflight y durante la escritura.
- [x] Añadir prueba end-to-end con tokenizer OTK/OTV y tensor file-backed, lectura posterior y checksums.
- [ ] Convertir índices Safetensors a descriptores ORMF mediante un mapa semántico versionado por arquitectura.
- [ ] Convertir/reempaquetar dtypes y layouts de forma explícita y por streaming, sin asumir equivalencia por dimensiones.
- [ ] Importar tokenizers externos y demostrar equivalencia exacta de IDs y tokens especiales.

Con esta revisión el empaquetador puede crear un ORX completo sin tener los bloques tensoriales completos en RAM. La procedencia y semántica de cada tensor sigue siendo responsabilidad de un importador específico: un nombre de tensor externo no se puede mapear automáticamente a ORMF sin una especificación de arquitectura explícita.

## 0.0.1.25 — Mapeo explícito y conversión acotada de tensores

- [x] Definir un esquema neutral para asociar nombres fuente con IDs semánticos ORMF e índices de bloque ORX.
- [x] Rechazar nombres fuente inexistentes/duplicados, tensor IDs nulos/duplicados e índices de bloque repetidos/fuera de rango.
- [x] Validar rank 1..4, dimensiones u32, producto y longitud de elementos.
- [x] Exigir transformaciones declaradas y dtype destino compatible.
- [x] Copiar F32/F16/I8 sin alterar bytes.
- [x] Normalizar BF16→F32 y F16→F32 con buffers fijos de 32 KiB/64 KiB.
- [x] Revalidar los mapas antes de copiar y probar subnormales, ceros con signo, infinitos y chunks.
- [ ] Añadir reglas de mapeo y transformaciones de layout por arquitectura, solo después de aprobar su especificación.
- [ ] Completar importación de tokenizers externos con equivalencia exacta de IDs.

Esta revisión aporta un formato de mapeo explícito, no un mapa de una arquitectura concreta. El llamador continúa siendo responsable de asignar IDs y posiciones finales de bloque. No se infiere semántica por dimensiones ni nombres parecidos.

## 0.0.1.26 — Importación de checkpoints Safetensors multi-shard

- [x] Parsear el índice global `model.safetensors.index.json` con límite de tamaño.
- [x] Rechazar claves JSON duplicadas en `metadata` y `weight_map`.
- [x] Validar nombres de shard simples, extensión Safetensors y rechazo de traversal/rutas.
- [x] Abrir e inspeccionar todos los shards declarados y validar cada encabezado/payload.
- [x] Exigir correspondencia exacta entre `weight_map` y los tensores físicos.
- [x] Rechazar tensores duplicados, ausentes, no indexados o asignados al shard incorrecto.
- [x] Comprobar `metadata.total_size` y aplicar límites agregados de bytes/shards/tensores.
- [x] Integrar mapas explícitos de IDs ORMF y tipos objetivo a través de todos los shards.
- [x] Copiar/convertir BF16/F16→F32 desde el shard correcto por streaming.
- [x] Revalidar el mapa antes de abrir el archivo y probar índices/tensores alterados.
- [ ] Añadir reglas de transformación específicas de arquitectura (biases, layouts, fusiones QKV y RoPE) tras definir una especificación.
- [ ] Importar tokenizer.json y demostrar equivalencia exacta de IDs y tokens especiales.

El índice sigue siendo neutral. No se interpreta semántica desde el nombre de un tensor ni se escoge un modelo. La función que abre cada shard la proporciona el llamador; debe restringir el acceso al directorio del checkpoint y evitar que enlaces simbólicos salgan de esa raíz.

## 0.0.1.27 — OTK/OTV v2 e importación de tokenizers externos

- [x] Definir OTK/OTV v2 separado de la versión nativa, sin alterar OTK v1.
- [x] Añadir ByteLevel BPE runtime con mapa inverso de 256 bytes, NFC y AddedTokens.
- [x] Conservar IDs de vocabulario, merges y AddedTokens; mantener huecos reservados del tamaño de vocabulario del modelo.
- [x] Añadir parser/serializador OTK/OTV v2 que valida el resultado con el parser de producción.
- [x] Añadir un importador estricto offline de tokenizer.json para el perfil documentado, con rechazo de claves repetidas y opciones de modelo explícitas.
- [x] Unificar la API de runtime y hacer que el loader ORX admita v1 y v2.
- [x] Añadir pruebas de merges, NFC, byte alphabet, AddedTokens, huecos reservados, espacios y carga de artefacto ORX v2.
- [x] Documentar el formato y el perfil de importación admitido.
- [ ] Comparar IDs de salida contra la implementación Hugging Face de referencia en un corpus golden multilingüe y publicar discrepancias.
- [ ] Importar/serializar chat templates de forma explícita, sin mezclarlos con tokenización.
- [ ] Ampliar normalizadores, pretokenizadores y flags de AddedTokens solo con especificaciones y pruebas equivalentes.

El hito añade interoperabilidad del perfil especificado; no declara compatibilidad universal con cualquier tokenizer.json. No selecciona un modelo ni contiene pesos entrenados. Los parámetros BOS/EOS/PAD y el tamaño final se suministran desde la configuración del modelo para evitar inferencias por spelling.

## 0.0.1.28 — CLI offline para importar tokenizers

- [x] Añadir el binario `orion-tokenizer-import` al workspace.
- [x] Aceptar rutas explícitas de entrada/salida, tamaño de vocabulario e IDs BOS/EOS/PAD.
- [x] Limitar tokenizer.json a 64 MiB y llamar al importador estricto OTK/OTV v2.
- [x] Volver a parsear el par generado con el runtime antes de escribirlo.
- [x] Escribir OTK/OTV sin reemplazar archivos existentes y limpiar la primera salida si falla la segunda.
- [x] Probar parseo de argumentos, IDs numéricos, rutas iguales y escritura de ambos bloques.
- [x] Actualizar `orion-inspect` para aceptar OTK v1 y OTK v2.
- [ ] Ejecutar comparación golden contra Hugging Face Tokenizers en un corpus multilingüe y registrar IDs esperados.
- [ ] Añadir importación de `tokenizer_config.json` y chat templates mediante una capa separada.

La CLI solo genera los dos bloques de tokenizer. Los IDs BOS/EOS/PAD y el tamaño de vocabulario deben proceder de la configuración del modelo y se proporcionan expresamente; no se descarga ningún archivo ni se escoge arquitectura.

## 0.0.1.29 — Validación golden del tokenizador multilingüe

- [x] Fijar una revisión inmutable del tokenizer Qwen2.5-0.5B-Instruct y su vocabulario de 151.936 IDs.
- [x] Añadir una prueba de integración que importe el tokenizer real mediante la API pública de ORION.
- [x] Generar IDs esperados con Hugging Face Tokenizers 0.19.1 en CI.
- [x] Comparar IDs y decode en español, inglés, chino, japonés, coreano, emojis, NFC, whitespace y AddedTokens.
- [x] Validar IDs de control BOS/EOS/PAD/IM_START/IM_END sin ejecutar ni descargar los pesos neuronales.
- [ ] Mantener equivalencia golden para futuras revisiones del importador y del runtime antes de ampliar el perfil externo.

Esta prueba valida el perfil para la revisión fijada, no todos los tokenizers. El decoder Qwen aún requiere soporte de biases Q/K/V y RoPE split-half; el modelo y sus pesos no se importan en este hito.

## 0.0.1.30 — Primitivas de decoder para Qwen2

- [x] Añadir `RopeLayout::SplitHalf` manteniendo el layout Interleaved por defecto.
- [x] Mantener `rope_apply_in_place` con su semántica histórica y añadir API explícita para el layout.
- [x] Añadir bias opcional para proyecciones Q/K/V después del matvec y antes de RoPE.
- [x] Validar formas y valores finitos de los bias al crear el modelo y en la ruta pública de capa.
- [x] Mantener ORION_DECODER_V1 sin cambios de semántica: intercalado y sin bias.
- [x] Añadir tests de RoPE split-half, QKV bias y rechazo de formas incorrectas.
- [x] Documentar el plan Qwen2.5-0.5B, el mapping que falta y el presupuesto de memoria.
- [ ] Definir ODC/ORMF versionado para seleccionar layout RoPE y sesgos sin reinterpretar V1.
- [ ] Añadir BF16 nativo en ORX y matvec para conservar los pesos del checkpoint a 16 bits.
- [ ] Inspeccionar y fijar el tensor map real de Safetensors Qwen, incluidos tensores de bias y embeddings atados.
- [ ] Implementar el importador Qwen por streaming y validar logits contra la referencia.

Las nuevas primitivas no convierten todavía el checkpoint Qwen en un artefacto ORX ejecutable. El loader actual sigue siendo exclusivo de `ORION_DECODER_V1`.

## 0.0.1.31 — Perfil versionado Qwen2 y dtype BF16 en ORMF

- [x] Definir el ID de arquitectura `QWEN2_DECODER_V1`, independiente de `ORION_DECODER_V1`.
- [x] Añadir QDC1 de 32 bytes con flags obligatorios para RoPE split-half, bias Q/K/V y embeddings atados.
- [x] Validar dimensiones Qwen2 y exigir coincidencia con vocabulario, hidden_size y contexto ORMF.
- [x] Definir un mapa explícito de 12 tensores por capa, con IDs Q/K/V bias diferenciados de las escalas TERNARY5 de V1.
- [x] Validar BF16 RAW, F32 RAW, formas, tamaños, checksum kind, IDs reservados y conteo exacto del mapa.
- [x] Añadir `TensorDType::Bf16` (código ORMF v1.2, dtype 5) y tamaño RAW de dos bytes; mantener el rechazo en v1.0/v1.1.
- [x] Probar QDC1 round-trip, mapa de 24 capas, bias, BF16 y rechazo de configuraciones/mapas alterados.
- [x] Documentar la arquitectura y su tensor map en `specifications/QWEN2-DECODER-1.md`.
- [ ] Inspeccionar el header Safetensors real de la revisión fijada y comprobar nombres, formas, alias y pesos atados.
- [ ] Implementar matvec/embedding BF16 y ampliar el loader con buffers caller-owned específicos.
- [ ] Implementar la conversión Safetensors Qwen a ORX por streaming.
- [ ] Importar el chat template por separado del tokenizer.
- [ ] Comparar logits de prefijos con Transformers Qwen2 antes de generar un artefacto ejecutable.

El hito añade contrato y validación de almacenamiento, no kernels ni carga Qwen. El lector ORMF entiende BF16, pero la ruta de inferencia existente continúa ejecutando matrices F32/TERNARY5. El loader `ORION_DECODER_V1` y ODC1 conservan su semántica histórica.

## 0.0.1.36 — Adaptador local OASST1 a conversaciones SFT

- [x] Añadir adaptador local para exports OASST1 JSONL/JSONL.GZ, sin red ni descargas.
- [x] Exigir source registry, revisión humana aprobada, identidad OASST1 y SHA fijada.
- [x] Exigir train/validation exports separados; no etiquetar el ready.messages combinado como train.
- [x] Reconstruir árboles con message_id, parent_id y message_tree_id.
- [x] Filtrar deleted, review_result, synthetic, tree_state, idioma y texto.
- [x] Preservar nodos hermanos filtrados para seleccionar rank correctamente.
- [x] Seleccionar rank=0 cuando hay varias respuestas; aceptar rank nulo solo para singleton.
- [x] Evitar promover respuestas inferiores si rank=0 fue filtrada.
- [x] Abortar ante JSON, UTF-8 o estructura malformada; no sobrescribir outputs.
- [x] Integrar con el auditor principal y probar salida SFT, hashes, splits y rights gate.
- [x] Añadir smoke CLI a CI y documentar el adaptador.
- [ ] Revisar legal/privacidad OASST1 y documentar una decisión humana con evidencia; hasta entonces, el adaptador permanece bloqueado.
- [ ] Exportar por separado un lote pequeño train/validation después de la aprobación y auditarlo.
- [ ] Revisar manualmente muestras y congelar una evaluación independiente antes de destilar ejemplos.

El código de conversión ya está probado con fixtures, pero no se han procesado datos reales. El estado de derechos de OASST1 permanece pending, y la plantilla piloto sigue bloqueada.

## 0.0.1.35 — Inventario de fuentes y plan de piloto ORION-Core

- [x] Fijar revisiones inmutables de candidatos y registrar papel de cada fuente.
- [x] Priorizar OASST1 como candidato SFT con filtros de tree_state, review_result, deleted y synthetic.
- [x] Registrar FineWeb-2 español como candidato de preentrenamiento, manteniendo el split test reservado.
- [x] Diferir Wikipedia por CC-BY-SA/GFDL y xP3x por falta de mapa de licencias de datasets upstream.
- [x] Reservar Global-MMLU español solo para evaluación y mantener su test sellado.
- [x] Añadir manifiesto piloto compatible con el auditor, con todas las fuentes en rights_review=pending.
- [x] Probar que el inventario usa SHAs fijados y que el auditor bloquea la publicación de splits para fuentes pendientes.
- [x] Documentar filtros, riesgos, separación de evaluación y próximos pasos.
- [ ] Revisar derechos/privacidad de OASST1 y documentar evidencia humana para su decisión.
- [ ] Revisar derechos a nivel de documento/origen antes de considerar FineWeb-2.
- [ ] Crear un adaptador offline versionado OASST1→SFT ORION con reconstrucción determinista de árboles.
- [ ] Extraer un lote pequeño, auditarlo, revisar muestras manualmente y congelar evaluación separada.

El inventario no concede permiso de uso ni inicia descargas. Ninguna fuente está aprobada y la plantilla piloto debe bloquear registros hasta recibir una revisión humana con evidencia. No hay corpus real ni entrenamiento ejecutado.

## 0.0.1.34 — Auditoría de procedencia y admisión de corpus ORION-Core

- [x] Definir manifiesto de corpus con schema versionado, fuentes, revisiones fijadas y licencias.
- [x] Exigir revisión de derechos con revisor, fecha, evidencia y notas antes de admitir cada fuente.
- [x] Exigir metadatos de maestro, revisión, licencia, términos, prompt y generación para datos sintéticos.
- [x] Validar JSONL UTF-8, claves duplicadas, IDs, idioma, split, tipos text/SFT, roles y tamaños.
- [x] Normalizar NFC y saltos de línea, preservando espacios del contenido.
- [x] Deduplicar en SQLite sobre disco y aplicar prioridad test > validation > train para reducir fugas entre particiones.
- [x] Generar splits separados, hashes SHA-256, conteos por idioma/fuente/split y reporte de rechazos.
- [x] Bloquear la publicación de splits si la fuente no está aprobada; mantener modo estricto por defecto.
- [x] Añadir pruebas de rights gate, claves duplicadas, Unicode, SFT, cross-split, reproducibilidad y protección de salidas.
- [x] Ejecutar tests Python y smoke CLI en CI.
- [ ] Seleccionar fuentes de texto reales, revisar individualmente sus licencias y añadir evidencia.
- [ ] Preparar y auditar un lote piloto real sin contaminación de validación/test.
- [ ] Congelar un conjunto de evaluación independiente antes de generar ejemplos sintéticos.

La herramienta implementa una puerta de admisión; no significa que ya haya un corpus aprobado. No descarga fuentes, no llama a Qwen, no incluye datos de prueba y no entrena pesos. La aprobación de derechos es una declaración documentada que exige revisión humana.

## 0.0.1.33 — Ejecución BF16 en decoder CPU

- [x] Añadir `MatrixWeights::Bf16(&[u16])` para matrices row-major almacenadas en 16 bits.
- [x] Implementar matvec BF16×F32 con conversión exacta por peso y acumulación F64, sin expandir la matriz completa.
- [x] Añadir embedding lookup BF16 que convierte solo la fila solicitada.
- [x] Conectar BF16 al embedding inicial y al LM head atado del decoder.
- [x] Validar tamaños, formas y valores finitos antes de modificar salidas.
- [x] Probar equivalencia BF16/F32, matrices rectangulares, subnormales, NaN/Inf y salida transaccional.
- [ ] Conectar el mapa `QWEN2_DECODER_V1` y QDC1 al loader ORX con buffers caller-owned BF16.
- [ ] Implementar conversión Safetensors Qwen→ORX por streaming.
- [ ] Importar chat template y comprobar logits de referencia Qwen2.
- [ ] Ejecutar generación offline y medir RSS, TTFT y tokens/s en hardware identificado.

Las primitivas BF16 permiten ejecutar matrices almacenadas en 16 bits desde el decoder CPU, pero el loader aún no crea una sesión Qwen2 a partir de ORX. Tampoco hay checkpoint entrenado ni generación conversacional real demostrada por este hito.

## 0.0.1.32 — Estrategia y nombre del primer modelo

- [x] Seleccionar Qwen3-4B-Instruct-2507 como maestro principal para generar datos de destilación textual.
- [x] Fijar la revisión del maestro y documentar la licencia declarada.
- [x] Reservar Qwen3-8B para verificación selectiva de ejemplos difíciles.
- [x] Definir Qwen3-0.6B y Alfa 1 como baselines; conservar Qwen2.5-0.5B como referencia de interoperabilidad.
- [x] Nombrar la primera familia propia ORION-Core, con objetivo aproximado de 0.5B y variantes Base/Instruct sujetas al conteo final.
- [x] Documentar la separación entre entrenamiento, generación de datos y runtime offline Rust/ORX.
- [x] Implementar auditor de admisión, procedencia y deduplicación; véase 0.0.1.34.
- [ ] Crear y auditar el primer lote de corpus con procedencia, licencias, idiomas y deduplicación.
- [ ] Entrenar un piloto pequeño y validar pérdida, reanudación, tokenizer, checkpoints y exportación.
- [ ] Comparar entrenamiento solo con corpus frente a corpus + datos del maestro.
- [ ] Fijar tamaño, arquitectura y presupuesto del modelo completo tras medir el piloto.
- [ ] Entrenar ORION-Core-Base y ajustar ORION-Core-Instruct; publicar únicamente después de evaluación retenida.

Esta revisión es una decisión de estrategia y nomenclatura. No se han ejecutado trabajos de entrenamiento ni existen pesos ORION-Core. Qwen se utiliza como maestro de datos durante la preparación; no es una dependencia del runtime final.

## 0.0.2 — Primera edición de modelo ejecutable

- [ ] Publicar al menos un modelo completo con pesos, manifiesto y tokenizer compatibles.
- [ ] Cargarlo mediante el lector ORX por bloques.
- [ ] Generar texto token a token completamente offline en CPU.
- [ ] Publicar pruebas golden de entrada/salida y evaluación de no regresión.
- [ ] Medir RSS, TTFT, tokens/s, contexto y uso de CPU en hardware identificado.
- [ ] Documentar limitaciones de calidad, idioma, seguridad y conocimiento.

## 0.0.3 — Calidad del modelo y entrenamiento reproducible

- [ ] Crear corpus con procedencia y derechos de uso documentados.
- [ ] Preparar pipeline reproducible de limpieza, deduplicación y mezcla de datos.
- [ ] Comparar entrenamiento desde cero, destilación y fine-tuning con criterios medibles.
- [ ] Evaluar español, inglés, conocimientos generales, razonamiento, matemáticas, código y seguimiento de instrucciones.
- [ ] Medir pérdida, contaminación de benchmarks, factualidad y tasa de respuestas no sustentadas.
- [ ] Publicar pesos, configuración, tokenizer, hashes y receta de evaluación cuando las licencias lo permitan.

## 0.0.4 — Optimización y compatibilidad

- [ ] Optimizar TERNARY5 matvec con comparación real frente a INT8/INT4.
- [ ] Medir NEON en ARM físico y AVX2 en x86 físico.
- [ ] Optimizar memoria de contexto, carga por bloques y reutilización de activaciones.
- [ ] Medir consumo energético, latencia sostenida y temperatura en dispositivos móviles.
- [ ] Añadir empaquetado, instalación, CLI de chat y documentación de usuario.
- [ ] Auditar formato, parser, dependencias, licencias y superficie de ataque.

## 0.1.0-beta.1 — Criterios de entrada a beta pública

No se publicará esta beta solo por alcanzar un número de versión. Deben cumplirse todos estos criterios:

- [ ] El modelo genera conversaciones útiles y estables; no es una demo de operaciones matemáticas.
- [ ] Evaluación pública y reproducible en español, inglés y tareas generales.
- [ ] Sin dependencias de API, cuenta o conexión para inferencia.
- [ ] Instalación limpia y carga de modelo documentadas en plataformas soportadas.
- [ ] Memoria máxima, TTFT y tokens/s publicados en dispositivos reales.
- [ ] El objetivo de 2 GiB se declara alcanzado solo si una medición de proceso completo lo demuestra.
- [ ] Procedencia y licencias del código, datos, tokenizer y pesos revisadas.
- [ ] Pruebas de regresión, compatibilidad ORX y seguridad aprobadas.

## 0.1.0 — Primera versión estable

Se considerará después de la beta cuando los problemas bloqueantes estén resueltos, los formatos y APIs estén estabilizados y se mantenga una política de versiones y compatibilidad.

