# ORION

**ORION** es un proyecto para crear una IA conversacional local, generalista y ultraligera, junto con su propio motor de inferencia y su propio formato de modelos: **ORX**.

> Estado: **0.0.1.17 — comparación de decoder F32 frente a TERNARY5**. El benchmark de prefill completo midió 14,87× menos bytes para TERNARY5, pero también entre 3,37× y 5,32× menos throughput que F32 en dos runners virtualizados. El siguiente trabajo prioriza optimizar el kernel; no hay aún un checkpoint entrenado.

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

- **ORION Runtime:** operaciones matemáticas, presupuestos de memoria, generación autoregresiva, forward de capas y pila decoder de referencia.
- **ORX:** contenedor binario con directorio, bloques, checksums y codecs.
- **ORMF:** esquema versionado del manifiesto interno del modelo.
- **OTK/OTV:** bloques propios del tokenizador byte-BPE y su vocabulario.
- **orion-tokenizer:** codificación, decodificación y entrenador BPE offline.
- **orion-inspect:** CLI offline para inspeccionar un archivo ORX y validar su manifiesto.
- **ORION Architecture:** investigación de una arquitectura neuronal propia.
- **ORION Knowledge Packs:** paquetes de conocimiento opcionales y utilizables sin conexión.

## Estructura actual

~~~text
.
├── crates/
│   ├── orx-format/          # contenedor, parser, lector y codecs ORX
│   ├── orion-runtime/
│   │   ├── src/kernels.rs   # kernel TERNARY5 matrix-vector
│   │   ├── src/ops.rs       # operaciones vectoriales
│   │   ├── src/memory.rs    # arena scratch de capacidad fija
│   │   ├── src/manifest.rs  # parser ORMF v1.0/v1.1
│   │   ├── src/generation.rs # loop de generación, muestreo y EOS
│   │   ├── src/linear.rs     # matrices F32 o TERNARY5 con escalas por fila
│   │   ├── src/attention.rs  # RoPE y atención incremental GQA
│   │   ├── src/kv_cache.rs   # KV cache fija por capas
│   │   ├── src/decoder_layer.rs # forward incremental de un bloque decoder
│   │   ├── src/decoder_model.rs # pila completa y sesión AutoregressiveModel
│   │   ├── src/model_loader.rs # preflight, ORMF/ODC1, ORX + tokenizer por bloques
│   │   └── src/simd.rs      # dispatch AVX2 / NEON
│   ├── orion-cli/
│   │   └── src/main.rs     # orion-inspect
│   └── orion-tokenizer/
│       ├── src/lib.rs      # byte-BPE, OTK/OTV y trainer
│       └── benches/        # benchmark encode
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
rustup target add aarch64-unknown-linux-gnu
cargo check --workspace --target aarch64-unknown-linux-gnu
~~~

## Alcance real de 0.0.1.17

La base incluye el contenedor ORX, el parser de manifiestos ORMF, el tokenizador byte-BPE OTK/OTV, operaciones matemáticas, TERNARY5, buffers de memoria acotados y dispatch residual AVX2/NEON.

El runtime incluye ahora un bucle autoregresivo independiente de la arquitectura. Gestiona prefill, logits, muestreo Greedy/TopK/TopP, semillas reproducibles, límites de tokens, EOS y cancelación. La salida, los logits y el scratch pertenecen al llamador; el muestreador reutiliza buffers y no asigna memoria por token. El runtime también ofrece una KV cache fija por capas sobre buffers externos; cada implementación de modelo debe integrarla dentro de su estado de sesión y del presupuesto total de memoria.

La revisión 0.0.1.10 añadió una proyección densa F32 row-major de referencia. La 0.0.1.11 añadió RoPE intercalado y atención causal GQA incremental. La 0.0.1.12 introdujo una KV cache fija por capas con buffers del llamador, escrituras en orden, vistas de prefijo y cálculo checked de memoria. En 0.0.1.13, la caché requiere una confirmación explícita después de completar el forward de la última capa; así puede descartarse un token si falla el MLP.

La revisión 0.0.1.13 conecta las primitivas en decoder_layer_forward: RMSNorm, proyecciones Q/K/V, RoPE, KV cache, GQA, proyección O, residual, RMSNorm y MLP SwiGLU. En 0.0.1.14, OrionDecoder une embedding, todas las capas, RMSNorm final y una cabeza LM que comparte la tabla de embeddings. OrionDecoderSession implementa AutoregressiveModel, mantiene una KV cache fija sobre buffers externos y procesa prompt/avance token a token. Las formas y valores finitos de los pesos se validan al crear el modelo; los buffers de scratch se validan al crear la sesión.

En 0.0.1.15, ORMF v1.1 referencia ODC1 y el loader conecta el ORX con OTK/OTV y el decoder. En 0.0.1.16, MatrixWeights admite F32 o TERNARY5 con una escala F32 por fila; embeddings y proyecciones packed se conservan en bytes y se ejecutan directamente sin expansión permanente a F32. En 0.0.1.17, el benchmark de prefill del decoder sintético de dos capas midió 427.264 bytes F32 frente a 28.732 bytes TERNARY5 (14,87× menos), con throughput de 9.588 frente a 1.799 tokens/s en un runner Intel Xeon 6975P-C de 4 vCPU. Un segundo runner AMD EPYC 7763 midió 6.021 frente a 1.790 tokens/s. En ambos, TERNARY5 fue más lento; son pruebas sintéticas virtualizadas, no RSS ni calidad de un modelo entrenado. El codec ya contiene una LUT constante de 243 códigos; la siguiente fase optimizará el recorrido escalar del kernel antes de valorar SIMD.

Consulta la [gestión de memoria](docs/MEMORY.md), la [ruta SIMD](docs/SIMD.md), la [generación autoregresiva](docs/GENERATION.md), la [pila decoder](docs/DECODER-MODEL.md), la [investigación del modelo](docs/MODEL-RESEARCH.md), [decisiones de arquitectura](docs/ARCHITECTURE-DECISIONS.md) y [baseline decoder](specifications/ORION-DECODER-BASELINE-1.md), [forward de capa](docs/DECODER-LAYER.md), las [especificaciones ORX](specifications/ORX-0.0.1.md), [ORMF](specifications/ORION-MANIFEST-1.md) y [OTK/OTV](specifications/ORION-TOKENIZER-1.md), y el [loader ORX](docs/ORX-MODEL-LOADER.md) y el [roadmap](ROADMAP.md).

## Rendimiento

Los microbenchmarks actuales no representan velocidad de inferencia de un modelo completo. Cada mejora debe publicar el commit, hardware, configuración, RSS, latencia, tokens/s y resultados de calidad cuando exista un modelo ejecutable. Las reglas están en [PERFORMANCE.md](docs/PERFORMANCE.md) y [BENCHMARKS.md](docs/BENCHMARKS.md).

## Licencia

Todavía no se ha seleccionado una licencia. No asumas que el contenido puede reutilizarse o redistribuirse libremente hasta que se añada una licencia explícita.
