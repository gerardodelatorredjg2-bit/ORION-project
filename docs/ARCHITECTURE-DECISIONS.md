# Decisiones de arquitectura — ORION

Revisión: 28 de diciembre de 2026.

## Comparación que guía el trabajo

| Familia | Ventaja documentada | Coste o riesgo para ORION |
|---|---|---|
| Decoder-only Transformer | Grafo ampliamente conocido; entrenamiento paralelo y validación directa de atención causal. | La KV cache crece con capas, contexto, cabezas KV y dimensión. El rendimiento depende de kernels de proyección/atención y del ancho de banda de memoria. |
| RWKV-7 | El artículo Goose describe estado recurrente de tamaño constante y coste constante por token, además de entrenamiento paralelizable. | La recurrencia y el estado matricial requieren kernels y semántica propios; los resultados publicados en modelos de miles de millones de parámetros no prueban rendimiento en un teléfono de 2 GiB. |
| Mamba-2 / SSD | El trabajo State Space Duality presenta una formulación que combina SSM y atención, con paralelismo de secuencia y mejoras de velocidad comunicadas frente a Mamba-1 en sus pruebas. | El prefill tiene patrones de carga y paralelismo propios; un análisis de sistemas publicado en 2025 identifica cuellos de botella que impiden inferir rendimiento móvil desde una cifra teórica. |
| Pesos ternarios | Reducen el almacenamiento y el tráfico de pesos si el kernel opera directamente sobre la representación empaquetada. | La cuantización puede afectar la calidad; el codec no garantiza que el matvec sea más rápido ni que el modelo quepa por completo en RAM. |

## Decisión práctica

Implementar `ORION_DECODER_V1` como **baseline de corrección**, no como arquitectura definitiva. Permite cerrar el contrato de tensor, comprobar la carga ORX y obtener una primera ejecución reproducible. En paralelo, mantener RWKV-7 como candidato prioritario para el objetivo de estado constante y Mamba-2 como candidato de investigación si su kernel CPU resulta competitivo.

No se compararán estas familias con pesos o corpus distintos y luego se atribuirá la diferencia a la arquitectura. La decisión necesita al menos:

- igual presupuesto de parámetros y tokens de entrenamiento;
- corpus y tokenizer documentados, con español e inglés representativos;
- mismas evaluaciones de instrucciones, factualidad, matemáticas, programación y recuperación de contexto;
- RSS máximo, memoria de estado, TTFT, tokens/s sostenidos y energía en el mismo hardware;
- coste de implementación, estabilidad numérica y licencias.

## Referencias

- RWKV-7, *Goose with Expressive Dynamic State Evolution*, 18 de marzo de 2025: https://arxiv.org/abs/2503.14456
- Mamba-2, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*, 31 de mayo de 2024: https://arxiv.org/abs/2405.21060
- Análisis de sistema de Mamba-2, IEEE Computer Architecture Letters, publicado el 11 de septiembre de 2025: https://doi.org/10.1109/LCA.2025.3609283
- RWKV-7 1.5B, checkpoint público con formato Transformers publicado en 2026: https://huggingface.co/RWKV/RWKV7-1.5B-20260805

Estas fuentes justifican que las familias merecen medición, no que ORION deba copiar pesos ni implementar automáticamente una de ellas. No se importará un modelo ni código externo sin revisar compatibilidad técnica y licencia.
