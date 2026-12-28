# ORION CPU kernels

Estado: TERNARY5 matvec escalar de referencia para ORION 0.0.1.6. La suma residual general tiene SIMD aparte. Las operaciones vectoriales generales están documentadas en OPS.md.

## Separación de responsabilidades

- `orx-format` define el contenedor ORX, sus validadores y los codecs de almacenamiento.
- `orion-runtime` ejecuta operaciones matemáticas sobre los datos ya validados.

El codec no debe convertirse en el motor de inferencia. Esta separación permite optimizar los kernels sin cambiar el contrato de almacenamiento.

## TERNARY5 matrix-vector

La función `orion_runtime::kernels::ternary5_matvec_f32` calcula una multiplicación matriz-vector directamente desde pesos TERNARY5:

```text
output[row] = scale[row] * sum(weight[row, column] * activation[column])
```

Cada peso pertenece a `{-1, 0, +1}`.

### Layout de memoria

- Pesos almacenados como un flujo row-major continuo.
- Los grupos de cinco valores pueden cruzar límites entre filas.
- Bytes por tensor: `ceil(rows * columns / 5)`.
- Solo se añade padding neutro al final del tensor completo.
- El vector de activaciones contiene `columns` valores f32.
- El vector de escalas contiene un f32 por fila.
- El vector de salida contiene `rows` valores f32.

La escala se recibe del llamador; todavía no existe un esquema de almacenamiento de escalas en el manifiesto ORX.

### Diseño de bajo consumo

- Tabla constante de decodificación de 243 códigos válidos, definida en `orx-format`.
- La tabla ocupa 243 × 5 = 1 215 bytes.
- Los códigos 243..255 se rechazan.
- El padding final del tensor completo debe representar el peso neutro 0.
- No se crea una matriz temporal expandida a i8 o f32.
- No se realizan asignaciones durante la operación.
- Los buffers y las escalas pertenecen al llamador.
- El runtime procesa una fila cada vez, pero consume los grupos TERNARY5 del flujo continuo; no inserta ni almacena padding entre filas.

La implementación actual es escalar y sirve como referencia correcta para futuras optimizaciones. Los códigos del flujo completo se validan antes de modificar la salida, evitando resultados parciales si aparece un código reservado en una fila posterior.

## Límites actuales

No implementa todavía:

- kernels SIMD NEON, AVX2 u otros;
- paralelismo por filas;
- bias, normalización o funciones de activación;
- operaciones de entrenamiento o gradiente;
- cuantización por grupo con múltiples escalas por fila;
- un grafo neuronal o bucle de generación de tokens.

No se afirma que TERNARY5 matvec sea más rápido que la ruta i8 en todos los procesadores. La elección depende del coste de decodificación, ancho de banda, branch prediction y vectorización.

## Benchmarks

Codec:
```bash
cargo bench -p orx-format --bench ternary5
```

Kernel:
```bash
cargo bench -p orion-runtime --bench ternary5_matvec
```

El benchmark de codec mide encoder y decoder. El benchmark de runtime compara matvec empaquetado con una referencia escalar i8 y comprueba la diferencia numérica. Ninguno mide un modelo completo ni tokens por segundo.
