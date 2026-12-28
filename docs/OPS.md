# Operaciones vectoriales del runtime ORION

Estado: operaciones de referencia y dispatch residual SIMD para ORION 0.0.1.6.

Estas operaciones forman una base generalista para probar arquitecturas neuronales pequeñas. No están ligadas a una arquitectura concreta ni constituyen todavía un grafo neuronal completo.

## Operaciones incluidas

| Operación | Función | Comportamiento |
|---|---|---|
| RMSNorm | rms_norm_f32 | Normaliza por raíz de media cuadrática y aplica escala aprendida |
| SiLU multiplicada | silu_mul_in_place | Fusiona SiLU(gate) por Up, estilo SwiGLU |
| Softmax | softmax_in_place | Resta el máximo antes de exponentes |
| Residual | residual_add_in_place | Suma residual en el destino |
| Embedding | embedding_lookup_f32 | Copia una fila de una tabla row-major |
| Argmax | argmax_f32 | Devuelve el primer índice máximo |

## Reglas de memoria

- Las operaciones reciben slices del llamador.
- No crean tensores temporales.
- Los resultados se escriben en un buffer existente o in-place.
- El módulo matemático de referencia prohíbe unsafe; los intrinsics viven aislados en simd.rs.
- Las dimensiones se comprueban antes de procesar.
- Las operaciones numéricas comprueban NaN, infinito y desbordamiento cuando corresponde.

La búsqueda de embeddings necesita copiar la fila elegida al buffer de salida, pero no crea una nueva asignación. Softmax opera in-place y usa el máximo para estabilizar el cálculo. La suma residual valida los resultados antes de modificar el destino y después selecciona AVX2, NEON o escalar. RMSNorm y SiLU×Up también validan el resultado completo antes de modificar la salida, por lo que un overflow no deja un vector parcialmente actualizado.

## Precisión

Todas las primitivas actuales usan f32. El objetivo es tener una referencia simple y portable. La suma residual ya tiene rutas AVX2 y NEON, verificadas contra la referencia escalar en tests. Aún faltan benchmarks en hardware físico ARM y x86 y kernels SIMD para las demás operaciones.

Todavía no hay kernels f16, bf16, int8 ni ternarios para estas operaciones. Tampoco hay paralelismo ni autodiferenciación.

## Pruebas

La suite cubre:
- valores de referencia para RMSNorm y SiLU×Up;
- softmax con logits grandes;
- residual add in-place y rechazo de overflow;
- embedding lookup y rechazo de IDs fuera de rango;
- argmax con empates;
- dimensiones incorrectas y valores no finitos.

## Microbenchmark

Ejecuta:

~~~bash
cargo bench -p orion-runtime --bench core_ops
~~~

El benchmark mide operaciones aisladas con buffers de tamaño controlado. No incluye un modelo completo, tokenizer, lectura de pesos ni generación de tokens. Los resultados no deben confundirse con tokens por segundo ni con rendimiento en un teléfono de 2 GiB.
