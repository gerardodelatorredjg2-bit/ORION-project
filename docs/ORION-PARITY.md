# Paridad numérica PyTorch ↔ Rust

Estado: la primera prueba end-to-end del forward ORION_DECODER_V1 pasa en CI con un modelo sintético pequeño.

## Fixture determinista

`fixtures/orion-decoder-v1-parity.json` define una configuración de 1.236 parámetros:

- vocabulario 270, dimensión oculta 4, una capa, dos cabezas Q y una cabeza KV, dimensión intermedia 8 y contexto 8;
- RoPE intercalado, GQA, SwiGLU, RMSNorm y embeddings de entrada/salida atados;
- matrices con una fórmula determinista basada en tensor ID e índice lineal; las tres normas son vectores de unos;
- prompt `[1, 2, 3, 4]`.

Los pesos no son cero: la prueba recorre las proyecciones Q/K/V/O, la rama SwiGLU, la normalización, RoPE, agrupación GQA y el head atado.

## Dos rutas comparadas

1. El test Python crea `ORION_DECODER_V1` con `build_reference_decoder`, carga los mismos valores deterministas en sus parámetros y compara logits con el fixture dorado.
2. El test Rust crea los mismos bytes Safetensors, ejecuta `orion-pack` internamente para generar ORX, carga ese contenedor con `load_decoder_artifact` y ejecuta `OrionDecoderSession::prefill` con KV cache.
3. Rust compara doce posiciones de logits del `prefill` con el golden PyTorch con tolerancia absoluta máxima de `3e-5`, comprueba que todos los logits sean finitos y exige que ambos lados seleccionen el token greedy ID 5.
4. La sesión Rust procesa el token seleccionado con `advance` sin reiniciar la KV cache; compara los logits del paso siguiente con el forward PyTorch de la secuencia extendida `[1,2,3,4,5]`, también con tolerancia `3e-5`.

La prueba Python usa tolerancia `atol=2e-6`, `rtol=2e-5` frente a ambos golden. La CI instala la versión CPU fijada de PyTorch y ejecuta ambos lados de la prueba.

## Qué demuestra y qué no

Demuestra que, en este fixture acotado, los pesos, nombres, formas, IDs ORMF, bloque ODC1, embeddings atados, el forward autoregresivo Rust y el forward PyTorch producen resultados numéricamente coherentes.

No demuestra entrenamiento real, utilidad conversacional, calidad multilingüe, velocidad, consumo de memoria del modelo 0.5B ni paridad en TERNARY5/BF16. Tampoco es aún una prueba de varios `advance` consecutivos, generación larga ni contextos mayores. Esos casos permanecen en el roadmap.
