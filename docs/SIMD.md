# SIMD y selección de CPU

Estado: ORION 0.0.1.6.

## Diseño

La ruta escalar es la referencia portable y siempre debe estar disponible. ORION detecta capacidades una vez por proceso mediante OnceLock y selecciona la ruta compatible:

- AVX2 en x86/x86_64, cuando la CPU lo anuncia;
- NEON en AArch64, cuando la CPU lo anuncia;
- escalar en cualquier otro caso.

No se compila el binario completo con target-cpu=native ni se exige AVX2 al arrancar. Un ejecutable genérico debe poder funcionar en procesadores antiguos.

## Kernel implementado en esta revisión

La suma residual residual_add_in_place tiene una ruta vectorizada AVX2 y NEON. Procesa bloques de 8 o 4 valores f32 respectivamente y maneja los elementos restantes con la ruta escalar. Usa cargas no alineadas para no imponer una alineación especial al buffer del llamador.

Antes del dispatch, la operación comprueba dimensiones, entradas no finitas y overflow. Si existe un error, la salida permanece sin cambios.

Los intrinsics se encuentran aislados en simd.rs. Sus funciones específicas de arquitectura solo se invocan después de comprobar la capacidad correspondiente. El resto del runtime conserva sus módulos de referencia con prohibición de unsafe.

## Validación

Las pruebas comparan el resultado despachado con el cálculo escalar para longitudes desde cero hasta 41, incluidas colas incompletas y slices que no comienzan en una dirección alineada a 32 bytes.

CI realiza además cargo check para aarch64-unknown-linux-gnu. Esta comprobación detecta errores de compilación de la ruta NEON, pero no equivale a ejecutar tests o benchmarks en un teléfono ARM.

## Lo que aún no está optimizado

- TERNARY5 matrix-vector sigue siendo escalar.
- RMSNorm, SiLU×Up, softmax, embedding lookup y argmax siguen usando su ruta general.
- No hay todavía un benchmark publicado que demuestre la aceleración de AVX2 o NEON en hardware físico.
- No se presupone que SIMD gane para vectores pequeños; el coste de dispatch y las operaciones no vectorizables también cuentan.

## Regla para ampliar SIMD

Cada kernel nuevo debe tener una referencia escalar, pruebas de equivalencia, tests de cola y valores límite, detección de CPU segura y benchmarks en al menos una CPU x86 y una ARM antes de declarar una mejora de rendimiento.
