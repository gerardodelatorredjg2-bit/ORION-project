# Experimento TERNARY2: sidecar de 2 bits para pesos ternarios

**Estado:** prototipo de investigación; no forma parte del formato ORX ni de la ruta de inferencia predeterminada.

## Hipótesis

TERNARY5 guarda cinco pesos ternarios en un byte y ofrece un almacenamiento muy compacto, pero la descodificación de base 3 puede limitar la vectorización. Este experimento convierte temporalmente la matriz a un sidecar de dos bits por peso:

| Código | Peso |
|---|---:|
| `00` | 0 |
| `01` | +1 |
| `10` | -1 |
| `11` | reservado; la validación lo rechaza |

Cuatro pesos caben en un byte. El sidecar ocupa un 25% más que TERNARY5, pero sigue siendo cuatro veces menor que una matriz i8. Se valida una vez y después se procesan tiles de hasta 256 pesos con el producto punto SIMD experimental.

## Benchmark reproducible de CI

Ejecución: [CI 53231213055](https://github.com/gerardodelatorredjg2-bit/ORION-project/actions/runs/53231213055).

- Runner: GitHub-hosted x86_64, backend detectado AVX2.
- Filas: 512.
- Anchos: 256, 1.024 y 4.096 columnas.
- Pesos: valores sintéticos deterministas en `{-1, 0, +1}`.
- Se comparan TERNARY5 packed escalar, TERNARY5 SIMD experimental, sidecar TERNARY2 SIMD e i8 expandido.
- El máximo error absoluto entre resultados fue 0 en los tres casos.
- El benchmark mide el camino caliente por separado del reempaquetado y validación; son microbenchmarks en un runner compartido y los tiempos son orientativos, no una distribución estadística.
- En este runner i8 expandido fue aproximadamente 1,9–2,3 veces más rápido que T2, pero ocupa cuatro veces más bytes.

### Resultados

| Columnas | T5 scalar (M pesos/s) | T2 SIMD (M pesos/s) | T2 / T5 | Reempaquetar T5→T2 | Validar T2 | Punto de equilibrio |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 828,2 | 950,3 | 1,147x | 0,222 ms | 0,118 ms | 16,7 matvecs |
| 1.024 | 862,4 | 943,6 | 1,094x | 0,812 ms | 0,479 ms | 24,7 matvecs |
| 4.096 | 870,6 | 952,7 | 1,094x | 3,207 ms | 1,907 ms | 24,6 matvecs |

El punto de equilibrio se calcula por matriz como:

`(coste de reempaquetado + validación T2) / ahorro por matvec frente a T5 escalar`.

Es el número aproximado de proyecciones que debe reutilizarse la matriz para recuperar el coste adicional de preparar el sidecar. No representa tiempo total de carga del modelo.

### Huella de almacenamiento

| Matriz | TERNARY5 | Sidecar T2 | i8 |
|---|---:|---:|---:|
| 512 × 256 | 26.215 B | 32.768 B | 131.072 B |
| 512 × 1.024 | 104.858 B | 131.072 B | 524.288 B |
| 512 × 4.096 | 419.431 B | 524.288 B | 2.097.152 B |

TERNARY5 es cinco veces menor que i8; T2 es cuatro veces menor que i8. T2 necesita un 25% más de bytes empaquetados que TERNARY5. Para la configuración candidata ORION-Core-0.5B (211 matrices, 489.684.992 parámetros matriciales), el cálculo por tensor queda así:

- Pesos TERNARY5: 97.937.077 B; sidecar T2: 122.421.248 B.
- Escalas por fila: 1.544.192 B en ambas representaciones.
- Parámetros RMSNorm F32: 249.856 B en ambas.
- Total estimado TERNARY5: 99.731.125 B (99,73 MB / 95,11 MiB).
- Total estimado con sidecar T2: 124.215.296 B (124,22 MB / 118,46 MiB).
- Diferencia: 24.484.171 B (24,48 MB / 23,35 MiB).

Es un cálculo del almacenamiento de pesos, escalas y normas para la configuración candidata; no es una medición RSS. Excluye ORX metadata, runtime, tokenizer, allocator, scratch, KV cache, activaciones y buffers temporales.

## Decisión actual

El sidecar T2 supera el camino TERNARY5 escalar un 9–15% en el camino caliente del runner, con un coste inicial de reempaquetado y validación que se recupera tras unas 17–25 proyecciones por matriz. i8 sigue siendo más rápido en el runner, aunque cuadruplica el almacenamiento del sidecar. La ganancia de T2 frente a TERNARY5 es suficientemente interesante para continuar la investigación, pero todavía **no** para activar el sidecar en producción sin medir RSS y hardware físico.

Se mantiene fuera del loader y del formato ORX. El runtime predeterminado no cambia. Antes de integrarlo se necesita:

1. medir el reempaquetado de un modelo completo y su impacto en tiempo de carga;
2. medir RSS real con todas las matrices lado a lado;
3. ejecutar el mismo benchmark en hardware ARM NEON físico y x86 AVX2 físico;
4. medir TTFT, tokens/s, energía y temperatura durante inferencia completa;
5. comparar sesiones cortas y largas, porque el punto de equilibrio depende de cuántas veces se reutiliza cada matriz.

La CI compila la ruta AArch64/NEON, pero esa compilación cruzada no demuestra rendimiento ARM. Tampoco se ha probado un checkpoint ORION-Core real: los ensayos usan pesos sintéticos, no corpus ni pesos entrenados. El experimento no modifica las licencias ni la procedencia de datos y no descarga ni ingiere datasets.
