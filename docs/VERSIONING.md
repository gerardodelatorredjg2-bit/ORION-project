# Versionado ORION

ORION usa una versión de proyecto de cuatro componentes después del primer hito:

- 0.0.1: primer hito público de investigación;
- 0.0.1.1: primera revisión incremental de ese hito;
- 0.0.1.2: segunda revisión incremental;
- 0.0.2: siguiente hito menor del proyecto, cuando corresponda.

La cadena oficial del proyecto se guarda en el archivo VERSION. Los cambios incrementales de documentación, especificación o implementación podrán aumentar el cuarto componente.

## Cargo y SemVer

Cargo usa versiones compatibles con Semantic Versioning de tres componentes (major.minor.patch). Por eso los crates Rust mantienen una versión Cargo válida, inicialmente 0.0.1, mientras que la versión global ORION sigue el esquema de cuatro componentes. No se debe escribir 0.0.1.1 como versión de paquete Cargo.

## Formato ORX

El contenedor tiene su propio número de versión. La versión del formato no debe confundirse con la versión del motor ni con la versión del modelo.
