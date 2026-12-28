# Roadmap ORION

Las versiones de revisión siguen el esquema descrito en docs/VERSIONING.md.

## 0.0.1 — Fundamentos

- [x] Crear el workspace Rust.
- [x] Definir principios de arquitectura y rendimiento.
- [x] Publicar el borrador del contenedor ORX.
- [x] Añadir validación inicial del encabezado y entradas ORX.
- [x] Añadir cálculo explícito del presupuesto de memoria.
- [ ] Ejecutar CI y corregir cualquier problema de compilación detectado.
- [ ] Añadir pruebas de archivos ORX completos.

No incluye modelo neuronal, tokenizer ni generación de texto.

## 0.0.1.1 — Robustez del formato

- [ ] Completar lector de directorio.
- [ ] Detectar solapamientos entre bloques.
- [ ] Definir el manifiesto binario.
- [ ] Añadir vectores de prueba ORX y pruebas negativas.
- [ ] Añadir pruebas fuzzing para entradas corruptas.
- [ ] Definir límites configurables para tamaños y número de bloques.

## 0.0.1.2 — Lectura incremental

- [ ] Implementar lector por bloques sin cargar el archivo completo.
- [ ] Añadir lectura desde archivos y streams.
- [ ] Medir RSS y asignaciones durante la apertura.
- [ ] Evaluar memory mapping como opción por plataforma, nunca como requisito universal.

## 0.0.1.3 — Núcleo matemático

- [ ] Crear microbenchmarks de operaciones vectoriales.
- [ ] Implementar kernels de referencia seguros.
- [ ] Añadir rutas SIMD opcionales con pruebas de equivalencia.
- [ ] Medir coste de decodificación TERNARY5.

## 0.0.2 — Primer prototipo neuronal

- [ ] Elegir arquitectura experimental con benchmarks comparativos.
- [ ] Definir tokenizer multilingüe.
- [ ] Construir el primer modelo pequeño de prueba.
- [ ] Añadir bucle de generación básico.
- [ ] Publicar métricas completas de memoria, velocidad y calidad.

## Después del prototipo

- Entrenamiento y destilación propios.
- Modelo generalista equilibrado en español y otros idiomas.
- Paquetes de conocimiento local, fechados y verificables.
- Optimizaciones de ARM, x86 y otras plataformas.
- Formatos y herramientas de conversión documentados.
