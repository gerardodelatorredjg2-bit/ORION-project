# ORION

**ORION** es un proyecto de investigación para crear una IA conversacional local, generalista y ultraligera, junto con su propio motor de inferencia y su propio formato de modelos: **ORX**.

> Estado: **0.0.1.4 — separación del kernel CPU y del formato ORX**. Todavía no existe un modelo ORION entrenado ni un motor capaz de ejecutar una red neuronal completa.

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
│   │   ├── src/kernels.rs  # kernels matemáticos CPU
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
~~~

## Alcance real de 0.0.1.4

La base incluye parsing del directorio ORX, lectura por bloques, verificación SHA-256, codificación y decodificación TERNARY5 y un kernel escalar de matriz-vector ubicado en el crate orion-runtime. El crate orx-format se limita al contenedor y a los codecs de almacenamiento. Hay pruebas y benchmarks independientes para codec y runtime. **Todavía no incluye esquema interno definitivo de MANIFEST, entrenamiento, tokenizer, pesos neuronales ni generación de texto.**

Lee la [arquitectura](docs/ARCHITECTURE.md), las [notas de investigación del modelo](docs/MODEL-RESEARCH.md), los [kernels CPU](docs/KERNELS.md), los [benchmarks registrados](docs/BENCHMARKS.md) y los [objetivos de rendimiento](docs/PERFORMANCE.md), la [especificación ORX 0.0.1](specifications/ORX-0.0.1.md) y el [roadmap](ROADMAP.md).

## Rendimiento

Los benchmarks están separados: el de orx-format mide empaquetado y desempaquetado; el de orion-runtime compara el kernel matriz-vector con una referencia i8. Ninguno representa velocidad de inferencia de un modelo completo. Las reglas para medir RSS, latencia, velocidad y calidad están en [PERFORMANCE.md](docs/PERFORMANCE.md) y el diseño del kernel está en [KERNELS.md](docs/KERNELS.md).

## Licencia

Todavía no se ha seleccionado una licencia. No asumas que el contenido puede reutilizarse o redistribuirse libremente hasta que se añada una licencia explícita.
