# Entrenamiento ORION_DECODER_V1 desde ORSQ

Estado: **ORION 0.0.1.51**. El trainer de referencia ejecuta entrenamiento ORSQ sintético de forma determinista y permite pausar/reanudar restaurando el estado completo de optimización. La CI valida el comportamiento con modelos y datos sintéticos pequeños. No se ha ejecutado entrenamiento sobre un corpus real aprobado ni se ha creado un checkpoint real de ORION-Core.

## Qué hace

`python -m orion_training.train_decoder` conecta los artefactos previamente validados con el decoder PyTorch de referencia:

- Inicializa matrices y embeddings con normal `std=0.02`, escala las proyecciones residuales por `1/sqrt(2 * layer_count)` y mantiene las normas en uno.
- Agrupa en AdamW los tensores de matriz con weight decay y excluye los parámetros 1D de normalización del decay.
- Verifica el run manifest aprobado y el informe preflight, sus esquemas y el SHA-256 del run manifest.
- Verifica el sequence manifest, el tokenizer, el corpus, la configuración exacta del decoder y la procedencia de los JSONL originales.
- Abre solamente `train.orsq` y `validation.orsq`. No construye una ruta para `test.orsq`, no lee los metadatos del split test y no consume ejemplos de test.
- Vuelve a validar ORSQ por streaming y verifica encabezados, límites, IDs, máscaras y SHA-256 durante la iteración.
- Agrupa secuencias con padding a la derecha; desplaza labels y loss mask una posición para el objetivo causal.
- Entrena con AdamW, scheduler constante explícito, acumulación de gradientes, clipping determinista de gradiente y evaluación de pérdida en validation.
- Activa algoritmos deterministas de PyTorch y desactiva TF32/cuDNN benchmark; en CPU fija temporalmente un hilo intra-op y restaura los valores globales al salir.
- Exporta los parámetros F32 a Safetensors, divididos por embedding, capa y norma final, con índice estándar y hashes por shard.
- Puede guardar y restaurar checkpoints completos de entrenamiento en un archivo externo mediante `--resume-state`, incluyendo modelo, AdamW, GradScaler, scheduler, RNG y posición del sampler.

El preflight administrativo es un paso distinto y anterior: su función existente verifica la integridad de los tres JSONL y marca test como evaluación sellada. El proceso de entrenamiento de este módulo no vuelve a abrir los JSONL y no accede al artefacto test.

Los artefactos deben regenerarse con el preparador ORSQ de esta revisión, porque el trainer exige que el sequence manifest conserve el nombre, SHA-256 y conteo de registros del JSONL auditado. Los manifiestos de secuencias más antiguos que no incluyan esa procedencia se rechazan de forma deliberada.

## Ejecución

Desde el directorio raíz del repositorio, con las dependencias opcionales instaladas:

```bash
python -m pip install -r training/requirements-trainer.txt

PYTHONPATH=training python -m orion_training.train_decoder \\
  --run-manifest /ruta/run.json \\
  --preflight-report /ruta/preflight-report.json \\
  --sequence-manifest /ruta/sequences/sequence-manifest.json \\
  --sequence-dir /ruta/sequences \\
  --output-dir /ruta/checkpoints/orion-core-run-001 \\
  --device auto
```

`--device` admite `auto`, `cpu` o `cuda`. Con CPU, usa `fp32` o `bf16` en la receta; `fp16` se reserva para CUDA. `--shuffle-buffer` limita el número de secuencias mantenidas para la mezcla aleatoria en streaming. `--max-steps N` permite limitar explícitamente una ejecución de prueba; ese override queda registrado en el informe y no debe confundirse con completar la receta aprobada.

## Artefactos resultantes

- `config.json`: ID de modelo, arquitectura ORION V1, configuración exacta, parámetros y dtype.
- `model-00001-of-....safetensors`: shards F32, un archivo por embedding, capa y norma final.
- `model.safetensors.index.json`: mapa de nombres de tensor a shard y tamaño agregado.
- `training-report.json`: pérdida train/validation, tokens supervisados, pasos, dispositivo, precisión, versiones y hashes de procedencia.

Los shards Safetensors finales contienen los pesos F32 del modelo, no el estado del optimizador. La reanudación usa un archivo externo independiente, con formato interno del trainer. El index Safetensors conserva los nombres PyTorch; todavía hace falta el conversor específico a ORMF/ORX y la comprobación de paridad de logits del checkpoint entrenado con el runtime Rust.

## Presupuesto de memoria de entrenamiento

El presupuesto de inferencia no debe confundirse con el de entrenamiento. Para el modelo objetivo de 489.747.456 parámetros, solo los parámetros F32 ocupan aproximadamente 1,82 GiB. AdamW completo añade dos estados F32 por parámetro y el backward necesita gradientes F32: el mínimo teórico conjunto ronda 7,30 GiB antes de activaciones, batches, allocator y runtime. Por tanto, este entrenador no promete que el entrenamiento 0.5B quepa en 2 GiB; la meta CPU/RAM limitada corresponde a la inferencia optimizada, no a este ciclo de entrenamiento de referencia.

## Garantías y límites

- El directorio de salida debe ser nuevo; el entrenador nunca sobrescribe un checkpoint.
- El directorio ORSQ no puede ser enlace simbólico, y la salida no puede quedar dentro del directorio ORSQ.
- Los únicos splits de entrada del entrenador son train y validation. Si el archivo de test existe, el entrenador no lo abre.
- La aprobación de derechos sigue siendo una decisión humana documentada. El software no aprueba fuentes ni convierte los fixtures de CI en autorización de datos.
- La CI usa un decoder pequeño y ORSQ sintético. Esto demuestra integración técnica y no mide el entrenamiento de 489.747.456 parámetros.
- El scheduler disponible es constante; no hay todavía scheduler variable ni optimizador distribuido.
- La reanudación se valida en CPU con fixtures sintéticos; aún falta medir el coste de checkpoints completos, su throughput y su robustez en hardware de entrenamiento real.
- La conversión ORX y la evaluación de calidad de un modelo real siguen pendientes.


## Reanudación exacta del entrenamiento

El trainer puede guardar un estado completo en un archivo externo al directorio ORSQ y al directorio final del checkpoint. Usa `--resume-state` con una ruta nueva para activar la escritura periódica; si el archivo ya existe, el trainer lo carga y continúa esa ejecución. La escritura usa un archivo temporal, `fsync` y reemplazo atómico, de modo que una interrupción durante la escritura no deja un estado medio escrito.

Ejemplo de ejecución inicial:

```bash
PYTHONPATH=training python -m orion_training.train_decoder \
  --run-manifest /ruta/run.json \
  --preflight-report /ruta/preflight-report.json \
  --sequence-manifest /ruta/sequences/sequence-manifest.json \
  --sequence-dir /ruta/sequences \
  --output-dir /ruta/checkpoints/orion-core-run-001 \
  --resume-state /ruta/checkpoints/orion-core-run-001.resume.pt \
  --checkpoint-every-steps 100
```

Para reanudar, vuelve a ejecutar el mismo comando, con un directorio de salida nuevo y la misma ruta `--resume-state`. El estado restaura pesos, AdamW (incluidos momentos), GradScaler, scheduler constante, RNG de Python/PyTorch/CUDA, RNG del sampler, época y posición exacta del buffer de mezcla. El archivo registra hashes de run/preflight/sequence manifests, train/validation ORSQ, arquitectura, receta, precisión, dispositivo y versión de PyTorch; se rechaza cuando alguno de esos datos ha cambiado.

El sampler guarda índices de ORSQ, no copias de cientos de secuencias. Al reanudar, reconstruye su buffer desde el ORSQ y verifica el digest completo antes de continuar. Los checkpoints se toman en límites de actualización del optimizador, por lo que no se pierden gradientes parciales ni grupos de acumulación. `--max-steps N` junto con `--resume-state` sirve para pausar deliberadamente después de N actualizaciones de esa invocación; el informe devuelve `status=paused`. Sin `--resume-state`, el comportamiento de depuración de `--max-steps` anterior se conserva.

El estado contiene tensores y tipos primitivos serializados por PyTorch y se carga con `weights_only=True`; aun así, guarda estos archivos como artefactos internos de entrenamiento y no los compartas como pesos de publicación. El scheduler de esta revisión es constante (no cambia el learning rate), pero su estado sí se conserva en el contrato de reanudación. El intervalo predeterminado es 100 pasos porque un estado completo puede ocupar varios GiB en el modelo 0.5B; el coste de escritura debe medirse en el hardware real.


En el modo determinista CPU, el trainer fija temporalmente `torch.set_num_threads(1)` para eliminar variaciones del orden de reducción durante el clipping global de gradientes. El número de hilos previo se restaura al terminar. Esta restricción puede reducir el throughput CPU; se prioriza la repetibilidad de la receta y debe medirse antes de una ejecución grande.
