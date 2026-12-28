# Rendimiento y memoria

## Objetivo

Construir un modelo generalista pequeño que pueda ejecutarse en dispositivos de recursos limitados. El escenario mínimo de investigación es un equipo con 2 GiB de RAM física.

Este objetivo es una meta de ingeniería, no una afirmación de que ORION 0.0.1.6 ya pueda ejecutar un modelo neuronal en ese hardware.

## Reglas

- No confundir tamaño del archivo con RSS.
- Medir el proceso completo, no solo la matriz de pesos.
- Informar el contexto utilizado y el número de tokens generados.
- Ejecutar pruebas en CPU y anotar modelo de CPU, frecuencia, número de hilos y sistema operativo.
- Separar resultados de arranque en frío y ejecución con el modelo ya cargado.
- Publicar tanto calidad como velocidad: un modelo rápido que responde mal no es una mejora.
- Comparar modelos en el mismo dispositivo, con el mismo conjunto de pruebas y configuración equivalente.
- Los microbenchmarks de codificación no se deben presentar como velocidad de inferencia.

## Métricas obligatorias

| Métrica | Qué representa |
|---|---|
| Archivo del modelo | Bytes en almacenamiento |
| RSS máximo | Memoria residente máxima del proceso |
| Memoria de pesos | Pesos cargados o mapeados |
| Memoria de estado | Estado recurrente o caché de contexto |
| Memoria temporal | Buffers, activaciones y scratch |
| TTFT | Tiempo hasta el primer token |
| Tokens/s | Velocidad de generación |
| Calidad | Resultados en un conjunto de evaluación publicado |
| Arranque | Tiempo desde apertura hasta primera respuesta |
| Lectura ORX | Tiempo, RSS y asignaciones al validar el contenedor |
| Codec | Pesos/s y bytes/s para encode/decode |
| Runtime matvec | Filas/s, pesos/s, latencia y error frente a referencia i8 |

## Presupuesto

El runtime deberá recibir un presupuesto explícito de memoria. Nunca debe asumir que toda la RAM física está libre.

El lector ORX basado en Read + Seek mantiene en memoria solo el encabezado y el directorio durante la apertura. Lee un bloque completo a un buffer reutilizable del llamador y verifica su checksum al leerlo. La aplicación debe elegir límites de bloque que se ajusten a la RAM disponible; no debe reservar todo el modelo de una vez.

Los límites de pesos, contexto, estado y buffers se calcularán por separado. Cuando no sea posible ejecutar dentro del presupuesto, el motor deberá fallar con un error claro o reducir el contexto de forma explícita; no debe degradarse silenciosamente ni agotar toda la memoria del sistema.

## Cuantización ternaria

Para los valores {-1, 0, +1}, ORX utiliza un empaquetado experimental de cinco valores ternarios por byte:

- Cada valor se transforma a un dígito {0, 1, 2}.
- Los cinco dígitos se empaquetan como un entero en base 3.
- Hay 3^5 = 243 códigos válidos, que caben en un byte.
- El coste es 8/5 = 1,6 bits por peso, antes de escalas, índices y metadatos.

El límite teórico de entropía de una fuente ternaria equiprobable es log2(3), aproximadamente 1,585 bits por símbolo. El empaquetado fijo de ORX no alcanza exactamente ese límite; prioriza decodificación sencilla y coste predecible.

El codec de referencia ya está implementado. Escribe en buffers del llamador y no realiza asignaciones internas. La reducción de almacenamiento puede aumentar el coste de decodificación; por eso se medirán también instrucciones por peso, ancho de banda y tokens/s.

Ejecuta los microbenchmarks por separado:

~~~bash
cargo bench -p orx-format --bench ternary5
cargo bench -p orion-runtime --bench ternary5_matvec
~~~

El primer benchmark mide el codec TERNARY5 sobre buffers de prueba. El segundo mide el kernel escalar matriz-vector del runtime frente a una referencia i8. Ninguno mide un modelo neuronal completo ni tokens por segundo.

## Publicación de benchmarks

Cada resultado debe incluir:

1. commit del código;
2. hash del modelo o dataset;
3. dispositivo y sistema operativo;
4. configuración de hilos y contexto;
5. comando exacto;
6. conjunto de evaluación y su versión;
7. RSS máximo y tiempo;
8. resultados de calidad.

No se aceptan cifras sin método reproducible.

## Lectura por bloques

Para comparar el lector de archivos, medir:
- tiempo de apertura del encabezado y directorio;
- bytes de metadatos reservados;
- RSS máximo de apertura;
- tiempo para cargar y verificar un bloque;
- tamaño del buffer proporcionado por el llamador;
- throughput secuencial y aleatorio.

Un benchmark de lectura debe declarar tamaño del archivo, cantidad de bloques, distribución de tamaños y si la caché del sistema operativo estaba fría o caliente.


## Separación entre codec y kernel

El codec TERNARY5 vive en orx-format y se encarga de codificar, decodificar y exponer un grupo de cinco pesos. El kernel matriz-vector vive en orion-runtime y ejecuta la operación directamente sobre esos grupos. Esta separación permite cambiar el formato de almacenamiento sin acoplarlo a las operaciones matemáticas.

El benchmark de codec se ejecuta con cargo bench -p orx-format --bench ternary5. El benchmark del kernel se ejecuta con cargo bench -p orion-runtime --bench ternary5_matvec. Ambos deben reportarse por separado.


## Línea base medida

El primer registro reproducible de CI está en [BENCHMARKS.md](BENCHMARKS.md). En una VM x86_64 Intel Xeon 6975P-C con 4 vCPU, el almacenamiento TERNARY5 fue 5× menor que i8. El kernel escalar alcanzó aproximadamente la mitad de la velocidad de la referencia i8, con error máximo cero en la matriz de prueba.

Este resultado no representa un teléfono ni demuestra que el sistema completo vaya a caber en 2 GiB. Es una línea base para orientar kernels SIMD y medir futuras mejoras.


## Operaciones vectoriales básicas

ORION Runtime contiene operaciones de referencia para RMSNorm, SiLU×Up, softmax, suma residual, embedding lookup y argmax. La suma residual selecciona AVX2/NEON cuando están disponibles. Todas usan slices del llamador; las operaciones in-place no necesitan tensores temporales.

Ejecuta:

~~~bash
cargo bench -p orion-runtime --bench core_ops
~~~

El benchmark registra elementos procesados por segundo para operaciones aisladas. No mide un bloque Transformer completo, carga de pesos, tokenizer ni generación de tokens. No debe utilizarse como estimación directa de tokens/s.


## Memoria temporal y SIMD — ORION 0.0.1.6

La arena ScratchArena permite medir capacidad utilizada y high-water mark sin asignaciones durante cada reserva. Los perfiles 2 GiB y 4 GiB son puntos de partida configurables; no sustituyen una medición RSS del proceso en un dispositivo real.

El microbenchmark core_ops imprime el backend seleccionado para ResidualAdd. Una ejecución en un runner virtualizado no demuestra la velocidad en un teléfono ni la ventaja energética de NEON. Hasta registrar mediciones reproducibles en CPU física, la revisión no publica una cifra de speedup SIMD.

La ruta TERNARY5 matrix-vector permanece escalar, y el benchmark anterior sigue siendo la referencia de comparación. No se deben interpretar los resultados de operaciones vectoriales aisladas como tokens por segundo.


## Tokenizador byte-BPE — ORION 0.0.1.8

La inferencia usa `ByteBpeTokenizer::encode_into` con un `BpeScratch` preparado antes del bucle. El scratch actual reserva nodos y una cola de prioridad dimensionados según los bytes máximos de entrada; por ello su uso es lineal pero no pequeño. Para una entrada máxima de n bytes reserva capacidad para n nodos y 2n candidatos, además del buffer de IDs del llamador.

La reserva se hace al construir el scratch, no por cada llamada a encode. Si una entrada excede la capacidad, el codificador devuelve un error en lugar de ampliar memoria. El perfil real de RSS todavía debe medirse con prompts y contextos del modelo completo. La compactación de nodos/cola queda como experimento de rendimiento de 0.0.1.8.

El benchmark encode mide throughput aislado. No representa tokens generados por segundo ni demuestra que el tokenizador sea óptimo para español. La comparación con Unigram sigue pendiente.


## Generación — ORION 0.0.1.9

El bucle común reutiliza buffers del llamador y no crea candidatos por token. SamplerScratch contiene un Candidate por ID de vocabulario, aproximadamente 8 bytes por token, además del over-allocation del allocator. Para 32 000 tokens son unos 256 KiB de espacio de candidatos.

Greedy recorre logits en O(V) y no necesita scratch. TopK usa selección parcial O(V) y ordena solo k candidatos; TopP ordena todo el vocabulario O(V log V), por lo que puede ser mucho más costoso para un vocabulario de 32k. La temperatura, softmax y muestreo se calculan en f64 para estabilidad numérica.

El benchmark sampling mide el coste del sampler sobre logits precalculados. No mide forward pass, capas, KV cache, tokenización ni throughput de un LLM. El modelo concreto será responsable de limitar su memoria de contexto y de no ampliar su estado al generar.


## Proyección densa — ORION 0.0.1.10

El kernel `linear::dense_matvec_f32` es una referencia row-major para matrices [salidas, entradas]. Acumula en f64 y convierte a f32 para priorizar estabilidad y facilitar comparaciones numéricas. No reserva memoria ni expande estructuras internas. Se ofrece también una variante con bias.

Ejecuta `cargo bench -p orion-runtime --bench linear`. El benchmark informa pesos/s y GFLOP/s estimados para una proyección aislada. No representa una capa completa, una arquitectura conectada ni tokens/s de inferencia. El kernel de despliegue podrá usar acumulación f32 o SIMD solo después de demostrar equivalencia y mejora en hardware objetivo.


## RoPE y GQA — ORION 0.0.1.11

El benchmark `cargo bench -p orion-runtime --bench attention` mide dos primitivas aisladas: rotación RoPE en vectores de query heads y atención incremental GQA sobre un prefijo KV fijo. El benchmark reutiliza query, scores y output; no incluye proyecciones Q/K/V/O, escritura de KV cache, MLP, prefill por bloques, carga ORX ni generación autoregresiva de un modelo completo.

GQA reserva un scratch f64 del tamaño del contexto activo y lo reutiliza entre query heads. El coste temporal crece con query_heads × context × head_dim; el almacenamiento persistente de K/V debe reservarse por separado. Estas cifras no son tokens/s de un LLM ni una medición RSS de un dispositivo móvil.


## KV cache fija — ORION 0.0.1.12

La caché usa dos buffers F32 del llamador y exige capacidad exacta: cada uno contiene layers × max_context × kv_heads × head_dim elementos. El consumo combinado es 2 × layers × max_context × kv_heads × head_dim × 4 bytes. kv_cache_required_bytes calcula esta cantidad con operaciones checked antes de que el llamador asigne memoria.

El benchmark cargo bench -p orion-runtime --bench kv_cache mide únicamente escrituras de K/V en buffers ya asignados. No incluye proyecciones, atención, pesos, scratch, allocator del proceso ni inferencia del modelo. La capacidad de la caché no prueba por sí sola un RSS de proceso ni la viabilidad del objetivo de 2 GiB.


## Forward decoder por capa — ORION 0.0.1.13

El benchmark `cargo bench -p orion-runtime --bench decoder_layer` mide un forward incremental de una única capa con matrices sintéticas, una KV cache preasignada y scratch reutilizado. Incluye RMSNorm, proyecciones Q/K/V, RoPE, GQA, proyección O, residual y MLP SwiGLU. No mide lectura ORX, embedding, cabeza LM, tokenizer, el wrapper autoregresivo completo ni pesos entrenados. Sus cifras son del kernel de referencia, no tokens/s de un modelo conversacional.

El scratch explícito por capa ocupa, sin contar pesos ni KV cache:

`4*(4*H + 2*K + 2*I) + 8*C` bytes, donde H es hidden_size, K=kv_heads*head_dim, I=intermediate_size y C es el contexto activo en scores f64. A esto se suman el hidden externo y los buffers K/V por capa. Los pesos y scratch deben incluirse en el presupuesto total antes de construir un modelo real.
