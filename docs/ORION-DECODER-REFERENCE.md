# ORION_DECODER_V1 — referencia PyTorch de entrenamiento

Estado: implementación del forward y tests CPU en ORION 0.0.1.42. No es una ruta de inferencia; no inicia entrenamiento y todavía no guarda checkpoints.

## Contrato

La implementación de `training/orion_training/reference_decoder.py` construye el grafo que corresponde al perfil `ORION_DECODER_V1`:

- Decoder-only pre-norm.
- Token embeddings y LM head atados; una sola matriz.
- Q/K/V/O sin bias.
- RoPE intercalado en pares adyacentes.
- Grouped Query Attention con reparto de cada cabeza KV entre un grupo consecutivo de cabezas Q.
- RMSNorm antes de atención y antes del MLP, más RMSNorm final.
- SwiGLU: `silu(gate_projection(x)) * up_projection(x)`, seguido de down projection.
- Logits: proyección final usando la transpuesta lógica de la misma tabla de embeddings.

Las formas lógicas se calculan a partir de `DecoderArchitecture`; el método `orion_tensor_shapes()` informa nombres y dimensiones, y `trainable_parameter_count()` permite comprobar el total exacto.

## Atención y RoPE

RoPE usa la disposición intercalada de ORION V1: para cada par de canales consecutivos `(x[2i], x[2i+1])`, aplica la rotación de posición con frecuencia `theta^(-2i/head_dim)`. Las puntuaciones de atención se dividen por `sqrt(head_dim)`. GQA repite cada cabeza KV para el grupo de query heads correspondiente y aplica máscara causal. La máscara de padding elimina posiciones inválidas como claves.

No se usa una cabeza de atención con bias ni un layout split-half; esos cambios corresponderían a otra arquitectura.

## Dependencias

PyTorch es una dependencia opcional solo de entrenamiento. Instala `training/requirements-trainer.txt` en un entorno local. El pipeline de auditoría, tokenizer, preflight y ORSQ no importa PyTorch y el runtime de inferencia Rust no lo necesita.

La CI instala una versión CPU fijada desde `training/requirements-trainer-ci.txt` en un job separado para verificar el forward y los gradientes con dimensiones pequeñas.

## Tests

Los tests de `training/tests/test_reference_decoder.py` comprueban:
- Conteo de parámetros igual al contrato de `DecoderArchitecture`.
- Formas lógicas de matrices y normas.
- Ausencia de bias y de una LM head independiente.
- Forma de logits y valores finitos.
- Causalidad: cambiar tokens futuros no cambia logits pasados.
- Padding: claves de relleno no afectan logits de posiciones válidas.
- Gradiente presente para todos los parámetros entrenables.
- Rechazo de secuencias más largas que el contexto configurado.

## Límites

- No implementa optimizer, scheduler, gradient accumulation ni evaluación.
- No carga ni consume ORSQ todavía.
- No guarda ni exporta checkpoints Safetensors/ORX.
- No se ha entrenado ORION-Core-0.5B.
- Los tests prueban un decoder pequeño, no el coste de memoria/velocidad de un entrenamiento 0.5B.
- No se ha probado todavía equivalencia numérica de logits con un modelo entrenado real cargado en el runtime Rust.
