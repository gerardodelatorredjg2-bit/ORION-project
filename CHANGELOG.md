# Changelog

Los cambios del proyecto se documentan aquí. La versión del contenedor ORX, la versión del proyecto ORION y las versiones Cargo de cada crate son independientes.

## ORION 0.0.1.1

- Lector de contenedores ORX con directorio validado y límites configurables.
- Detección de bloques solapados y verificación SHA-256.
- Codificador y decodificador TERNARY5 con buffers del llamador.
- Pruebas de todos los 243 códigos válidos, códigos reservados y padding.
- Microbenchmark CPU dedicado al codec.
- Integración del parser de contenedores en orion-runtime.
- Especificación ORX y roadmap actualizados.

La revisión no contiene todavía un modelo neuronal, un tokenizer ni generación de texto.

## ORION 0.0.1.2

- Añadido OrxReader basado en Read + Seek.
- Apertura de encabezado y directorio sin cargar el archivo completo.
- Lectura de un bloque en un buffer reutilizable del llamador.
- Verificación SHA-256 diferida al leer cada bloque.
- Límites predeterminados de bloque reducidos para dispositivos pequeños.
- Integración del lector por bloques en el runtime.
- Documentación de límites y métricas de lectura.

La revisión aún no contiene un esquema interno definitivo de MANIFEST, tokenizer ni un modelo neuronal ejecutable.

## ORION 0.0.1.3

- Tabla constante de decodificación TERNARY5 de 1 215 bytes.
- Kernel escalar TERNARY5 matriz-vector sin expansión completa de pesos.
- Buffers de activación, escala y salida proporcionados por el llamador.
- Pruebas de filas completas, filas parciales, dimensiones y resultado matemático.
- Benchmark comparativo entre la ruta empaquetada y una referencia i8.
- Documentación del diseño y límites del kernel.

No incluye todavía SIMD, paralelismo, grafo neuronal, tokenizer ni generación de tokens.

## ORION 0.0.1.4

- Separación explícita entre orx-format (contenedor y codecs) y orion-runtime (operaciones matemáticas).
- Kernel TERNARY5 matriz-vector trasladado a orion-runtime.
- API pública de decodificación de un grupo TERNARY5.
- Benchmark de orx-format limitado a encoder y decoder.
- Benchmark independiente del runtime frente a una referencia i8.
- Documentación y roadmap actualizados para reflejar la frontera entre formato y motor.
- CI ejecuta benchmarks de codec y runtime y registra hardware del runner.
- Publicada la primera línea base TERNARY5 con comparación frente a i8.

La revisión sigue sin incluir un grafo neuronal completo, tokenizer, pesos entrenados ni generación de tokens.

## ORION 0.0.1.5

- RMSNorm con normalización RMS y escala aprendida.
- Operación SiLU×Up fusionada in-place, estilo SwiGLU.
- Softmax estable in-place.
- Suma residual in-place con verificación previa de overflow.
- Embedding lookup row-major hacia buffer del llamador.
- Argmax con desempate determinista a favor del primer índice.
- Pruebas para valores de referencia, formas incorrectas, NaN, infinito y overflow.
- Microbenchmark aislado de operaciones vectoriales y ejecución en CI.

La revisión sigue sin incluir un grafo neuronal completo, tokenizer, pesos entrenados ni generación de tokens.
