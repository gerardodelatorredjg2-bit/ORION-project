# ORION CPU kernels

Estado: primera implementación escalar de referencia para ORION 0.0.1.3.

## TERNARY5 matvec

La función orx-format::codec::ternary5_matvec_f32 calcula una multiplicación matriz-vector directamente desde pesos TERNARY5:

y[r] = scale[r] * sum(weight[r, c] * activation[c])

donde cada peso pertenece a {-1, 0, +1}.

### Layout de memoria

- Pesos almacenados por filas.
- Cada fila se rellena independientemente hasta un múltiplo de cinco valores.
- Bytes por fila: ceil(columns / 5).
- El vector de activaciones contiene columns valores f32.
- El vector de escalas contiene un f32 por fila.
- El vector de salida contiene rows valores f32.

La escala se recibe del llamador; todavía no existe un esquema de almacenamiento de escalas en el manifiesto ORX.

### Diseño de bajo consumo

- Tabla constante de decodificación de 243 códigos válidos.
- La tabla ocupa 243 * 5 = 1 215 bytes.
- Los códigos 243..255 se rechazan.
- El padding final de cada fila debe representar el peso neutro 0.
- No se crea una matriz temporal expandida a i8 o f32.
- No se realizan asignaciones durante la operación.
- Los buffers y las escalas pertenecen al llamador.

El kernel calcula una fila cada vez y escribe directamente en el buffer de salida. La implementación actual es escalar y sirve como referencia correcta para futuras optimizaciones.

## Límites actuales

No implementa todavía:

- kernels SIMD NEON, AVX2 u otros;
- paralelismo por filas;
- bias, normalización o funciones de activación;
- operaciones de entrenamiento o gradiente;
- cuantización por grupo con múltiples escalas por fila;
- un grafo neuronal o bucle de generación de tokens.

No se afirma que TERNARY5 matvec sea más rápido que la ruta i8 en todos los procesadores. La elección depende del tiempo de decodificación, ancho de banda, branch prediction y vectorización.

## Benchmark

Ejecuta:

~~~bash
cargo bench -p orx-format --bench ternary5
~~~

El benchmark mide:
- encoder TERNARY5;
- decoder TERNARY5;
- matvec desde pesos empaquetados;
- referencia escalar desde pesos i8;
- diferencia absoluta máxima entre resultados.

Los resultados dependen del procesador, compilador, perfil y sistema operativo. Publica el dispositivo y el commit junto con las cifras. Este benchmark no mide un modelo completo ni tokens por segundo.
