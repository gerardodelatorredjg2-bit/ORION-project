# ORION benchmark record

## ORION 0.0.1.18 — optimización por segmentos del kernel TERNARY5

Tres ejecuciones independientes en runners Intel Xeon 6975P-C, 4 vCPU, KVM:

| CI run | F32 prefill | TERNARY5 prefill | Ratio TERNARY5/F32 |
|---|---:|---:|---:|
| #182, commit `a80f3ac8702150c4d7afae9d0ef79593204d7b11` | 9.592 tokens/s | 12.771 tokens/s | 1,331× |
| #183, commit `ec11a68b2c66b286a1648f6a37ae3b360069aac6` | 9.679 tokens/s | 12.883 tokens/s | 1,331× |
| #184, commit `dce70bac450233e7b0e0ff1602c6bdad75c42018` | 9.604 tokens/s | 12.981 tokens/s | 1,352× |

En ambos runs, F32 ocupó 427.264 bytes y TERNARY5 + escalas + normas 28.732 bytes (14,87× menos). Error de logits TERNARY5 frente a F32: MAE 0,082155; máximo 0,349648. La repetición es consistente en tres VMs de la misma clase de CPU; no prueba aún otras microarquitecturas, ARM físico ni RSS total.

El cambio quitó el test de pertenencia a fila por cada peso y separó primer grupo, grupos interiores y último grupo. El prefill TERNARY5 superó F32 por 33,1% en ambas ejecuciones. Esta comparación usa pesos sintéticos y solo mide prefill; no equivale a calidad o velocidad de generación de un LLM entrenado.


## ORION 0.0.1.17 — comparación completa de prefill F32 y TERNARY5

El nuevo benchmark `cargo bench -p orion-runtime --bench decoder_matrix_compare` construye un decoder determinista de dos capas con vocabulario 512, hidden 64, cuatro cabezas Q, dos cabezas KV, MLP intermedio 128 y contexto máximo 32. La matriz F32 original se usa para construir una segunda versión cuantizada por fila: los pesos por debajo de 0.55× la media absoluta de la fila pasan a cero y los demás a ±1; la escala es la media absoluta de los pesos seleccionados.

Ambos modelos ejecutan el mismo prefill (24 tokens) con KV cache y scratch preasignados. Se informa tokens/s del prefill, bytes de matrices + normas/escalas y error medio/máximo de logits frente a F32. La cuantización y la validación del modelo se realizan antes de medir.

**Resultado medido en CI #175 (commit `3de183686e447bc4baa5444f5bf1f9bb8269e54a`):**

| Runner virtualizado | F32 prefill | TERNARY5 prefill | Ratio TERNARY5/F32 |
|---|---:|---:|---:|
| Intel Xeon 6975P-C, 4 vCPU, KVM | 9.588 tokens/s | 1.799 tokens/s | 0,188× |
| AMD EPYC 7763, 4 vCPU, KVM (run #174) | 6.021 tokens/s | 1.790 tokens/s | 0,297× |

En el run #175, F32 ocupó 427.264 bytes y TERNARY5 + escalas + normas 28.732 bytes (14,87× menos). Error de logits frente a F32: media absoluta 0,082155 y máximo absoluto 0,349648. El resultado es una medición puntual de prefill, no una comparación entre CPUs ni una media estadística. Ambos runners mostraron la misma conclusión: el kernel TERNARY5 actual reduce mucho el payload, pero es más lento.

**No confundir:** es un microbenchmark de runtime con pesos sintéticos, no un checkpoint entrenado, generación autoregresiva continua, evaluación de calidad ni RSS total. Las cifras representan runners virtualizados de GitHub Actions; no se extrapolan a ARM, Android o un equipo con 2 GiB.


## ORION 0.0.1.16 — integración de TERNARY5 en matrices decoder

- Commit validado: `15d6e1e5d9f40e16569e8f55bd8708beb8bfc1f6`.
- GitHub Actions run: 168.
- CI: formato, Clippy, 95 tests, cross-check AArch64 y nueve smoke benchmarks completados correctamente.
- El fixture ORX usa 1 397 parámetros lógicos: 353 valores F32 (normas/escalas y matrices no cuantizadas) y 210 bytes de pesos TERNARY5.
- El test end-to-end comprueba que embedding y proyección Q se conservan como `MatrixWeights::Ternary5` y que el decoder genera EOS sin expandir las matrices.

La fórmula de almacenamiento de una matriz TERNARY5 con R filas y C columnas es `ceil(R × C / 5) + 4 × R` bytes, frente a `4 × R × C` para F32. Para matrices grandes el payload se aproxima a 20× menos bytes, pero las escalas, normas, matrices que sigan F32, KV cache, activaciones y logits reducen la mejora total.

No se publica aquí un throughput comparativo TERNARY5/F32 de la nueva ruta ni una medición RSS: los smoke benchmarks de CI no son un estudio comparativo del decoder completo. El kernel de inferencia ternaria sigue siendo escalar. El codec ya contiene una LUT constante de 243 códigos (1 215 bytes). Las futuras optimizaciones deben centrarse en el recorrido del kernel, locality y SIMD, y solo adoptarse si los benchmarks comparativos muestran beneficio.


Los resultados de esta página son mediciones de referencia, no garantías de rendimiento. No deben compararse entre dispositivos distintos sin repetir la prueba con el mismo procedimiento.

## Resultado de CI — TERNARY5 scalar matvec baseline

- Fecha del runner: 2026-12-28 03:07 UTC.
- Repositorio: gerardodelatorredjg2-bit/ORION-project.
- Commit: 23456913bed2b49abbc08a0771d4881a10aad07b.
- GitHub Actions run: 83.
- Sistema: Linux x86_64, kernel 7.0.0-1021-aws.
- CPU virtualizada: Intel Xeon 6975P-C, 4 vCPU, KVM.
- Compilador: rustc 1.101.0, LLVM 23.1.8.
- Frecuencia efectiva: no reportada por el runner.

### TERNARY5 codec

Prueba con un millón de pesos i8, repetida 100 veces:

| Métrica | Resultado |
|---|---:|
| Bytes de entrada i8 | 1 000 000 |
| Bytes TERNARY5 | 200 000 |
| Reducción de almacenamiento | 5.0× |
| Codificación | 2.17 mil millones de pesos/s |
| Decodificación | 7.16 mil millones de pesos/s |

Estas cifras miden solo el codec, no una operación neuronal completa.

### TERNARY5 matrix-vector

Prueba con una matriz de 512 filas × 256 columnas, repetida 200 veces. Los pesos se empaquetan como un flujo row-major continuo, sin padding entre filas.

| Métrica | TERNARY5 packed | Referencia i8 |
|---|---:|---:|
| Bytes de matriz | 26 215 | 131 072 |
| Filas por segundo | 4.29 M | 8.65 M |
| Pesos por segundo | 1.10 B | 2.22 B |
| Tiempo medido | 23.85 ms | 11.83 ms |

Error absoluto máximo frente a la referencia: **0.00000000**.

### Interpretación

- TERNARY5 reduce el almacenamiento de pesos 5× frente a i8 en esta prueba.
- El kernel escalar ORION ejecuta aproximadamente la mitad de filas por segundo que la referencia i8 en este runner.
- El costo adicional de decodificar pesos ternarios todavía supera el ahorro de operaciones en este kernel escalar.
- No se ha probado todavía el kernel en ARM, teléfonos, equipos de 2 GiB ni hardware no virtualizado.
- No se ha medido RSS de un modelo completo porque todavía no existe un modelo neuronal ORION ejecutable.

Este resultado define una línea base honesta. La siguiente fase debe concentrarse en kernels SIMD y en la reducción del costo de decodificación sin expandir toda la matriz. También habrá que medir el costo de las escalas y metadatos cuando se defina el manifiesto ORX.

## Reproducir

~~~bash
cargo bench -p orx-format --bench ternary5
cargo bench -p orion-runtime --bench ternary5_matvec
~~~

CI registra la arquitectura, el sistema y la versión de Rust antes de ejecutar los microbenchmarks. Para publicar una nueva comparación, conserva el commit, el dispositivo, el sistema operativo, la configuración y el conjunto de prueba.

## Core operations — ORION 0.0.1.5

- CI run: 101 (GitHub Actions).
- Commit: 328913d3ddb55e3ef84714bc5d919adb58a4dba9.
- Compilador: rustc 1.101.0, LLVM 23.1.8.
- Host: Linux x86_64, 4 vCPU virtualizados, AMD-V / Microsoft Hypervisor.
- CPU reportada: AMD EPYC 9V45 96-Core Processor (2 cores virtualizados expuestos, 4 hilos).
- Vectores principales: 16 384 elementos; 500 iteraciones. Embedding lookup usa dimensión 256 y 500 consultas.

| Operación | Rendimiento medido |
|---|---:|
| RMSNorm | 1.15 mil millones de elementos/s |
| SiLU×Up | 423 millones de elementos/s |
| Softmax | 230 millones de elementos/s |
| Residual add | 1.09 mil millones de elementos/s |
| Embedding lookup | 6.20 mil millones de elementos/s |
| Argmax | 1.86 mil millones de elementos/s |

Estas cifras proceden de microbenchmarks con buffers ya reservados. En el caso de softmax y SiLU×Up se mide también el coste de las operaciones matemáticas no lineales. Embedding lookup informa elementos copiados, no tokens generados. No son comparaciones contra bibliotecas SIMD ni medidas de inferencia completa.

Los resultados pueden variar por carga del runner, frecuencia, caché y compilador. No representan rendimiento en ARM, Android ni equipos con 2 GiB de RAM. Son una primera referencia para futuras implementaciones SIMD.

## Repetición de TERNARY5 en CI — ORION 0.0.1.5

- CI run: 101.
- Commit validado: 328913d3ddb55e3ef84714bc5d919adb58a4dba9.
- Host: Linux x86_64, AMD EPYC 9V45, 4 hilos virtualizados bajo Microsoft Hypervisor.
- Matriz: 512 × 256, 200 iteraciones.

| Métrica | TERNARY5 packed | Referencia i8 |
|---|---:|---:|
| Filas por segundo | 6.09 M | 7.73 M |
| Pesos por segundo | 1.56 B | 1.98 B |
| Tiempo medido | 16.81 ms | 13.26 ms |

Relación de almacenamiento: 5.0× menos bytes en TERNARY5. Error absoluto máximo: 0.00000000.

La ruta empaquetada alcanzó aproximadamente el 79% de la velocidad de la referencia i8 en este host AMD. El resultado es distinto del runner Intel de la primera línea base; no deben compararse las velocidades absolutas de ambos equipos. Esta repetición confirma el tamaño y exactitud del almacenamiento, pero deja trabajo pendiente para reducir el coste escalar de decodificación.


## ORION 0.0.1.6 — Estado de medición SIMD

El benchmark core_ops imprime ahora el backend de CPU seleccionado para ResidualAdd: Scalar, Avx2 o Neon. El nuevo backend debe ser comparado con una ejecución escalar en el mismo host antes de atribuirle una aceleración.

En esta revisión aún no se publica una cifra de speedup AVX2/NEON ni un resultado de ejecución en ARM físico. La comprobación cruzada AArch64 de CI solo demuestra que el código compila para ese target. Los benchmarks TERNARY5 registrados arriba siguen siendo escalares.


## ORION 0.0.1.8 — Tokenizer encode

El benchmark `cargo bench -p orion-tokenizer --bench encode` entrena un vocabulario pequeño de prueba, serializa y vuelve a cargar OTK/OTV, prepara scratch antes de medir y ejecuta codificación de texto español y mixto. Informa tokens/byte, bytes/s, tokens/s, vocabulario y merges.

El tiempo de entrenamiento y parsing queda fuera de la región medida de encode. El resultado es un microbenchmark del codificador, no velocidad de generación de un modelo ni medida de calidad lingüística.

Para comparaciones de BPE y Unigram se requiere el mismo corpus permitido, tamaño de vocabulario, hardware, preprocesamiento, longitud de textos y configuración. Los resultados deben separarse por español, inglés, código, cifras, emojis y texto mixto.


### Baseline CI #114 — 28 de diciembre de 2026

- Host: GitHub Actions virtualizado, Linux x86_64, AMD EPYC 7763, 4 vCPU visibles, hypervisor Microsoft.
- Rust: 1.101.0, release profile de benchmark.
- Corpus de prueba del benchmark: 4 frases de entrenamiento en español; texto medido de 1120 bytes con español, signos, código, números y emoji.
- Vocabulario cargado: 296 tokens (256 bytes base, 38 merges, 2 especiales).
- Iteraciones: 2000.
- Salida: 848 tokens por repetición, 0.7571 tokens/byte.
- Throughput de codificación: 21,114,735 bytes/s; 15,986,871 tokens/s.
- Tiempo de la región medida: 106.087 ms.

Es una referencia de un runner virtualizado, no de un teléfono ni de ARM/NEON. El vocabulario es diminuto y entrenado sobre un corpus de ejemplo, así que 0.7571 tokens/byte no representa una medición de eficiencia para una colección multilingüe de producción. Las comparaciones futuras deben mantener fijo el corpus, tamaño de vocabulario, hardware y preprocesamiento. No se incluye el tiempo de entrenamiento, serialización o parsing en el throughput.


## ORION 0.0.1.9 — Sampling de generación

El benchmark `cargo bench -p orion-runtime --bench sampling` utiliza logits precalculados de tamaño 32 000, preasigna el scratch, y mide 64 selecciones Greedy, TopK (k=40) y TopP (p=0.9). El coste del modelo se excluye: prefill construye logits una sola vez y advance no ejecuta una red neuronal.

Se informa sampler_tokens/s, no model tokens/s. Este benchmark permite detectar regresiones en la selección de tokens, pero no estima rendimiento conversacional ni memoria de KV cache.
