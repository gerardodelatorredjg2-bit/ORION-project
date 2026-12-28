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
- [x] Mantener CI de formato, lint y pruebas.
- [ ] Definir y validar el esquema interno del MANIFEST.
- [ ] Añadir fuzzing sostenido y vectores de archivos adversariales.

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

## 0.0.1.3 — Núcleo matemático escalar

- [x] Crear tabla compacta de decodificación TERNARY5.
- [x] Implementar kernel TERNARY5 matriz-vector sin expandir pesos.
- [x] Escribir el resultado en buffer del llamador sin asignaciones.
- [x] Añadir pruebas de dimensiones, padding y resultados matemáticos.
- [x] Añadir benchmark contra una referencia i8.
- [ ] Medir el benchmark escalar en ARM y x86 físicos.
- [ ] Implementar kernels SIMD NEON y x86 con equivalencia numérica.

## 0.0.2 — Primer prototipo neuronal

- [ ] Definir y validar el esquema interno del MANIFEST.
- [ ] Elegir arquitectura experimental con benchmarks comparativos.
- [ ] Definir tokenizer multilingüe.
- [ ] Construir el primer modelo pequeño de prueba.
- [ ] Añadir capas y operaciones necesarias para el bucle de generación.
- [ ] Publicar métricas completas de memoria, velocidad y calidad.

## Después del prototipo

- Entrenamiento y destilación propios.
- Modelo generalista equilibrado en español y otros idiomas.
- Paquetes de conocimiento local, fechados y verificables.
- Optimizaciones para ARM, x86 y otras plataformas.
- Herramientas de conversión y entrenamiento documentadas.
