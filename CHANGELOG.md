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
