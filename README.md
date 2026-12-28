# ORION

**ORION** es un proyecto para crear una IA conversacional local, generalista y ultraligera, junto con su propio motor de inferencia y su propio formato de modelos: **ORX**.

> Estado: **0.0.1.8 — tokenizador byte-BPE y validación completa de metadatos**. Todavía no existe un modelo ORION entrenado ni un motor capaz de ejecutar una red neuronal completa.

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

- **ORION Runtime:** operaciones matemáticas, presupuestos de memoria y lectura de modelos.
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
│   │   ├── src/manifest.rs  # parser ORMF v1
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
cargo bench -p orion-tokenizer --bench encode
cargo run -p orion-tools --bin orion-inspect -- ruta/al/modelo.orx
rustup target add aarch64-unknown-linux-gnu
cargo check --workspace --target aarch64-unknown-linux-gnu
~~~

## Alcance real de 0.0.1.8

La base incluye el parser y lector por bloques ORX, verificación SHA-256, TERNARY5, kernel escalar matriz-vector, operaciones matemáticas generales, arena scratch, suma residual AVX2/NEON con fallback y presupuestos de memoria configurables para 2/4 GiB.

ORMF v1 valida metadatos y referencias al directorio. El crate **orion-tokenizer** implementa byte-level BPE con fallback para los 256 bytes, normalización de identidad, bloques OTK v1/OTV v1, codificación/decodificación con scratch reutilizable y un entrenador offline determinista para experimentos. **orion-inspect** abre ORX por lectura aleatoria, valida manifiesto y bloques OTK/OTV y comprueba sus checksums.

El tokenizador garantiza cobertura de bytes y round-trip; todavía no demuestra eficiencia competitiva ni ha sido comparado cuantitativamente con Unigram. El entrenador es experimental y no es un pipeline de corpus de producción.

**Todavía no existe un modelo ORION entrenado, grafo neuronal conectado ni generación de texto.** Tampoco se han publicado mediciones de inferencia completa o RSS en teléfonos de 2 GiB. ORX, ORMF y OTK/OTV continúan siendo formatos experimentales.

Consulta la [gestión de memoria](docs/MEMORY.md), la [ruta SIMD](docs/SIMD.md), la [investigación del modelo y tokenización](docs/MODEL-RESEARCH.md), la [arquitectura](docs/ARCHITECTURE.md), los [benchmarks](docs/BENCHMARKS.md), la [especificación ORX](specifications/ORX-0.0.1.md), la [especificación ORMF](specifications/ORION-MANIFEST-1.md), la [especificación OTK/OTV](specifications/ORION-TOKENIZER-1.md) y el [roadmap](ROADMAP.md).

## Rendimiento

Los microbenchmarks actuales no representan velocidad de inferencia de un modelo completo. Cada mejora debe publicar el commit, hardware, configuración, RSS, latencia, tokens/s y resultados de calidad cuando exista un modelo ejecutable. Las reglas están en [PERFORMANCE.md](docs/PERFORMANCE.md) y [BENCHMARKS.md](docs/BENCHMARKS.md).

## Licencia

Todavía no se ha seleccionado una licencia. No asumas que el contenido puede reutilizarse o redistribuirse libremente hasta que se añada una licencia explícita.
