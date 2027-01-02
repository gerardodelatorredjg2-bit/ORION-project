# Paridad numérica PyTorch ↔ Rust

Estado: ORION 0.0.1.47 amplía la prueba end-to-end a cuatro avances consecutivos sobre una misma KV cache Rust, hasta completar el contexto configurado de ocho tokens.

## Fixture determinista

`fixtures/orion-decoder-v1-parity.json` define un decoder de 1.236 parámetros:

- vocabulario 270, dimensión oculta 4, una capa, dos cabezas Q y una cabeza KV, dimensión intermedia 8 y contexto 8;
- RoPE intercalado, GQA, SwiGLU, RMSNorm y embeddings de entrada/salida atados;
- matrices con una fórmula determinista basada en tensor ID e índice lineal; las tres normas son vectores de unos;
- prompt inicial `[1, 2, 3, 4]`.

Los pesos no son cero: la prueba recorre las proyecciones Q/K/V/O, la rama SwiGLU, la normalización, RoPE, agrupación GQA y el head atado.

## Dos rutas comparadas

1. El test Python crea `ORION_DECODER_V1` con `build_reference_decoder`, carga los mismos valores deterministas en sus parámetros y compara los logits del prompt y de cada prefijo extendido contra el fixture golden.
2. El test Rust crea los mismos bytes Safetensors, ejecuta `orion-pack`, carga el ORX mediante `load_decoder_artifact` y ejecuta `OrionDecoderSession::prefill` con KV cache.
3. Rust calcula el primer token greedy del prompt. Después consume ese token mediante `advance` y repite el proceso durante cuatro pasos, sin reiniciar la sesión.
4. En cada paso se comprueba que el token de entrada coincide con el greedy del paso anterior, que la longitud de contexto es la esperada, que todos los logits son finitos y que doce logits coinciden con PyTorch con tolerancia absoluta máxima de `3e-5`.
5. El último avance llega a ocho tokens, el máximo de esta configuración. La CI ejecuta tanto la prueba PyTorch como el test de integración Rust que empaqueta y carga ORX.

La prueba Python usa `atol=2e-6`, `rtol=2e-5` frente a los golden. Los golden se generaron con PyTorch CPU 2.10.0 y los pesos deterministas descritos en el fixture.

## Qué demuestra y qué no

Demuestra coherencia numérica entre el forward PyTorch y el camino Rust para prefill más cuatro pasos incrementales, conservando una única KV cache y llegando al límite de contexto del fixture. También detecta si un token no corresponde al resultado greedy previo.

No demuestra entrenamiento real, utilidad conversacional, calidad multilingüe, velocidad, consumo de memoria del modelo 0.5B ni paridad en TERNARY5/BF16. El fixture sigue siendo sintético y diminuto; se necesitan otros seeds/contextos y un checkpoint ORION-Core real cuando exista un corpus aprobado y entrenamiento autorizado.
