# Paridad numérica PyTorch ↔ Rust

Estado: ORION 0.0.1.48 verifica un checkpoint sintético ORION_DECODER_V1 durante cuatro avances consecutivos y también en tres longitudes alternativas de prefill. La sesión Rust conserva una KV cache fija; la prueba comprueba además el límite de capacidad.

## Fixture determinista

`fixtures/orion-decoder-v1-parity.json` define un decoder de 1.236 parámetros:

- vocabulario 270, dimensión oculta 4, una capa, dos cabezas Q y una cabeza KV, dimensión intermedia 8 y contexto 8;
- RoPE intercalado, GQA, SwiGLU, RMSNorm y embeddings de entrada/salida atados;
- matrices con una fórmula determinista basada en tensor ID e índice lineal; las tres normas son vectores de unos;
- prompt principal `[1, 2, 3, 4]`.

Los pesos no son cero: la prueba recorre las proyecciones Q/K/V/O, la rama SwiGLU, la normalización, RoPE, agrupación GQA y el head atado.

## Prefill y generación incremental

1. Python y Rust comparan el prompt principal con doce posiciones de logits golden.
2. La prueba ejecuta cuatro `advance` consecutivos en la misma sesión Rust, sin reiniciar la KV cache. En cada paso comprueba el token greedy previo, longitud de contexto, finitud y logits PyTorch con tolerancia absoluta máxima `3e-5`.
3. Después de llenar los ocho slots, un quinto `advance` debe devolver `ContextFull`; el test confirma que la sesión sigue en longitud ocho y que el buffer de salida conserva sus valores centinela.
4. Se repiten tres prefills alternativos (`[1]`, `[1, 2]` y `[1, 2, 3]`) en la misma sesión. Cada llamada debe reiniciar el estado anterior y coincidir con los golden del forward PyTorch.
5. La integración Rust escribe Safetensors, empaqueta ORX, carga el artefacto mediante el loader de producción y ejecuta el decoder real del runtime. La prueba Python verifica el forward de referencia contra los mismos golden.

La prueba Python usa `atol=2e-6`, `rtol=2e-5`; Rust usa diferencia absoluta máxima `3e-5`. Los golden se generaron con PyTorch CPU 2.10.0 y los pesos deterministas descritos en el fixture.

## Variación de semillas y contextos

Una prueba adicional del decoder de referencia crea tres inicializaciones independientes con semillas 7, 101 y 20261231. Cada una ejecuta contextos de 1, 2, 8, 32 y 64 tokens y comprueba forma, finitud y que las inicializaciones produzcan salidas distintas.

Estas pruebas aumentan la cobertura del forward PyTorch, pero no se deben interpretar como paridad Rust de tres checkpoints. La paridad Rust golden sigue usando el checkpoint sintético determinista único de 1.236 parámetros.

## Qué demuestra y qué no

Demuestra coherencia numérica de prefill y generación incremental para un checkpoint pequeño; comprueba prefills de longitudes diferentes, reinicio de sesión, cuatro pasos sobre una misma KV cache y rechazo seguro al superar el contexto.

No demuestra entrenamiento real, utilidad conversacional, calidad multilingüe, velocidad, consumo de memoria del modelo 0.5B ni paridad en TERNARY5/BF16. Se necesita ampliar los golden Rust a otros pesos/configuraciones y repetir la integración con un checkpoint ORION-Core real cuando exista un corpus aprobado y entrenamiento autorizado.
