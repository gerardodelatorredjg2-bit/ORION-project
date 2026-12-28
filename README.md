# ORION

**ORION** es un proyecto de investigación para crear una IA conversacional local, generalista y ultraligera, junto con su propio motor de inferencia y su propio formato de modelos: **ORX**.

> Estado: **0.0.1.6 — memoria temporal acotada y primer dispatch SIMD**. Todavía no existe un modelo ORION entrenado ni un motor capaz de ejecutar una red neuronal completa.

## Objetivo

Investigar y construir un asistente conversacional que:

- Funcione sin servicios remotos durante la inferencia.
- Sea útil en español y otros idiomas.
- Tenga conocimientos generales: historia, ciencia, matemáticas, cultura, programación y conversación cotidiana.
- Pueda ejecutarse en CPU y escalar a dispositivos con recursos muy limitados.
- Tenga un consumo de memoria medido y controlable, con **2 GiB de RAM física como escenario mínimo de investigación**.
- Use una arquitectura, un runtime y un formato de pesos desarrollados en este proyecto.

## Principios de ingeniería

1. **Medir antes de afirmar.** Toda mejora debe venir acompañada de benchmarks reproducibles.
2. **CPU primero.** La ruta universal no debe necesitar GPU.
3. **Memoria primero.** Evitar copias, asignaciones temporales y cachés que crezcan sin control.
4. **Sin dependencias remotas en inferencia.** El producto final no debe necesitar una API, servidor o conexión a Internet para conversar.
5. **Formato abierto y verificable.** ORX debe permitir lectura por bloques, validación de límites y extensiones compatibles.
6. **Arquitectura investigada, no elegida por moda.** Se evaluarán redes recurrentes, atención eficiente, pesos ternarios y otras ideas mediante pruebas.
7. **Honestidad técnica.** Un archivo pequeño no garantiza un modelo inteligente; capacidad, datos, entrenamiento y hardware siguen importando.

## Componentes

- **ORION Runtime:** motor de inferencia propio, escrito principalmente en Rust.
- **ORX:** formato binario de modelos diseñado para lectura por bloques y memoria limitada.
- **ORION Architecture:** investigación de una arquitectura neuronal propia.
- **ORION Knowledge Packs:** paquetes de conocimiento opcionales y utilizables sin conexión.
- **ORION Bench:** pruebas de memoria, velocidad, calidad y compatibilidad.

## Estructura actual

~~~text
.
├── crates/
│   ├── orion-runtime/
│   │   ├── src/kernels.rs  # kernel TERNARY5 matrix-vector
│   │   ├── src/ops.rs      # operaciones vectoriales generales
│   │   ├── src/memory.rs   # arena scratch de capacidad fija
│   │   └── src/simd.rs     # dispatch AVX2 / NEON con fallback
│   │   └── benches/        # benchmarks del runtime
│   └── orx-format/         # contenedor, parser y codecs ORX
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
rustup target add aarch64-unknown-linux-gnu
cargo check --workspace --target aarch64-unknown-linux-gnu
~~~

## Alcance real de 0.0.1.6

La base incluye parsing del directorio ORX, lectura por bloques, verificación SHA-256, codificación y decodificación TERNARY5, un kernel escalar matriz-vector y operaciones vectoriales generales: RMSNorm, SiLU×Up, softmax, residual add, embedding lookup y argmax. La suma residual selecciona AVX2 o NEON mediante detección de CPU en tiempo de ejecución, con fallback escalar. El runtime añade una arena temporal de capacidad fija y perfiles iniciales de memoria para 2 y 4 GiB. El crate orx-format se limita al contenedor y a los codecs de almacenamiento; orion-runtime contiene las operaciones matemáticas. **Todavía no incluye esquema interno definitivo de MANIFEST, entrenamiento, tokenizer, pesos neuronales ni generación de texto.** La ruta TERNARY5 matrix-vector continúa siendo escalar; aún no hay resultados en ARM físico ni mediciones RSS de un modelo completo.

Lee la [gestión de memoria](docs/MEMORY.md), la [ruta SIMD](docs/SIMD.md), la [arquitectura](docs/ARCHITECTURE.md), las [notas de investigación del modelo](docs/MODEL-RESEARCH.md), los [kernels ternarios](docs/KERNELS.md), las [operaciones vectoriales](docs/OPS.md), los [benchmarks registrados](docs/BENCHMARKS.md), los [objetivos de rendimiento](docs/PERFORMANCE.md), la [especificación ORX 0.0.1](specifications/ORX-0.0.1.md) y el [roadmap](ROADMAP.md).

## Rendimiento

Los benchmarks están separados: orx-format mide empaquetado y desempaquetado; orion-runtime mide el kernel matriz-vector y las operaciones vectoriales básicas. Ninguno representa velocidad de inferencia de un modelo completo. Las reglas para medir RSS, latencia, velocidad y calidad están en [PERFORMANCE.md](docs/PERFORMANCE.md), [BENCHMARKS.md](docs/BENCHMARKS.md) y [OPS.md](docs/OPS.md).

## Licencia

Todavía no se ha seleccionado una licencia. No asumas que el contenido puede reutilizarse o redistribuirse libremente hasta que se añada una licencia explícita.
