# Roadmap ORION

Las versiones de revisión siguen el esquema descrito en docs/VERSIONING.md.

## 0.0.1 — Fundamentos

- [x] Crear el workspace Rust.
- [x] Definir principios de arquitectura y rendimiento.
- [x] Publicar el borrador del contenedor ORX.
- [x] Añadir validación inicial del encabezado.
- [x] Añadir cálculo explícito del presupuesto de memoria.
- [x] Configurar CI de formato, Clippy y tests.

No incluye modelo neuronal, tokenizer ni generación de texto.

## 0.0.1.1 — Robustez del formato y codec inicial

- [x] Leer el directorio completo con límites configurables.
- [x] Detectar bloques fuera de rango y solapamientos.
- [x] Exigir exactamente un bloque MANIFEST.
- [x] Verificar checksums SHA-256 sin dependencias de terceros.
- [x] Añadir codificador y decodificador TERNARY5 sin asignaciones internas.
- [x] Probar exhaustivamente los 243 códigos ternarios válidos.
- [x] Rechazar códigos reservados y padding no neutro.
- [x] Añadir microbenchmark CPU para el codec.
- [x] Conectar la validación ORX al runtime.

## 0.0.1.2 — Lectura por bloques y memoria controlada

- [x] Implementar lector con Read + Seek que no carga todo el modelo.
- [x] Leer encabezado y directorio sin copiar pesos.
- [x] Leer bloques en un buffer reutilizable proporcionado por el llamador.
- [x] Verificar checksum al leer cada bloque.
- [x] Aplicar límites conservadores al tamaño de bloques.
- [ ] Añadir lectura parcial de rangos dentro de bloques grandes.
- [ ] Añadir origen secuencial no seekable.
- [ ] Medir RSS y asignaciones en dispositivos ARM de poca memoria.
- [ ] Añadir herramienta CLI para inspeccionar archivos ORX.

## 0.0.1.3 — Primer kernel matemático

- [x] Crear tabla compacta de decodificación TERNARY5.
- [x] Implementar kernel TERNARY5 matriz-vector sin expandir pesos.
- [x] Escribir el resultado en buffer del llamador sin asignaciones.
- [x] Alinear el layout de la matriz con empaquetado row-major continuo.
- [x] Añadir pruebas de dimensiones, padding, filas que cruzan grupos y resultados matemáticos.
- [x] Añadir benchmark contra una referencia i8.
- [x] Registrar primera línea base de CI con hardware identificado.
- [ ] Medir el benchmark escalar en ARM y x86 físicos.
- [ ] Implementar kernels SIMD NEON y x86 con equivalencia numérica.

## 0.0.1.4 — Separación de formato y runtime

- [x] Mantener TERNARY5 encoder/decoder dentro de orx-format.
- [x] Mover el kernel escalar matriz-vector a orion-runtime.
- [x] Exponer grupos TERNARY5 decodificados mediante una API pequeña.
- [x] Separar benchmarks de codec y operaciones matemáticas.
- [x] Documentar la frontera entre formato y motor.
- [x] Ejecutar codec y runtime benchmarks en CI.

## 0.0.1.5 — Operaciones vectoriales básicas

- [x] Implementar RMSNorm con buffers del llamador.
- [x] Implementar SiLU por Up fusionado in-place.
- [x] Implementar softmax estable in-place.
- [x] Implementar suma residual in-place con comprobación de overflow.
- [x] Implementar embedding lookup row-major.
- [x] Implementar argmax determinista.
- [x] Añadir pruebas de valores, dimensiones, NaN, infinito y overflow.
- [x] Añadir microbenchmark de operaciones vectoriales.
- [x] Ejecutar tests, Clippy y microbenchmarks en CI.

## 0.0.1.6 — Gestión de memoria y primer SIMD

- [x] Añadir arena scratch de capacidad fija con almacenamiento del llamador.
- [x] Añadir reservas alineadas, handles invalidables y medición de high-water mark.
- [x] Añadir perfiles iniciales configurables para escenarios de 2 GiB y 4 GiB.
- [x] Añadir detección de CPU en runtime con fallback escalar.
- [x] Añadir suma residual AVX2 para x86/x86_64.
- [x] Añadir suma residual NEON para AArch64.
- [x] Mantener intrinsics en un módulo aislado y documentar sus garantías de seguridad.
- [x] Hacer transaccionales las operaciones RMSNorm y SiLU×Up ante overflow.
- [x] Validar todos los códigos TERNARY5 antes de modificar la salida del matvec.
- [x] Añadir pruebas de equivalencia SIMD, longitudes de cola y slices no alineados.
- [x] Añadir comprobación de compilación cruzada AArch64 a CI.
- [ ] Registrar velocidad SIMD en hosts AVX2 reales y NEON físico.
- [ ] Añadir kernels SIMD para TERNARY5 matvec, RMSNorm y otras operaciones tras medirlos.
- [ ] Medir RSS y asignaciones con un modelo completo en dispositivos ARM.

La ruta TERNARY5 matrix-vector sigue siendo escalar. La comprobación cruzada de AArch64 valida compilación, no sustituye la ejecución de pruebas en hardware ARM real.

## 0.0.2 — Primer prototipo neuronal

- [ ] Definir y validar el esquema interno del MANIFEST.
- [ ] Elegir arquitectura experimental con benchmarks comparativos.
- [ ] Definir tokenizer multilingüe.
- [ ] Definir estado recurrente/contexto y memoria de conversación.
- [ ] Implementar capas y operaciones necesarias para el bucle de generación.
- [ ] Construir el primer modelo pequeño de prueba.
- [ ] Publicar métricas completas de memoria, velocidad y calidad.

## Después del prototipo

- Entrenamiento y destilación propios.
- Modelo generalista equilibrado en español y otros idiomas.
- Paquetes de conocimiento local, fechados y verificables.
- Optimizaciones para ARM, x86 y otras plataformas.
- Herramientas de conversión y entrenamiento documentadas.
