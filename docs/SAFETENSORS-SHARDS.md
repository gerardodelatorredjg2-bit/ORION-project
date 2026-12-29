# Checkpoints Safetensors multi-shard

Estado: implementado en ORION 0.0.1.26.

## Formato del índice

El importador acepta el índice lateral JSON habitual de checkpoints fragmentados, con:

- `weight_map`: mapa exacto de `nombre_tensor -> nombre_archivo_shard`;
- `metadata.total_size`: tamaño total en bytes de los payloads tensoriales, cuando está presente.

El diseño coincide con el índice que documenta Hugging Face Transformers: [carga de modelos](https://huggingface.co/docs/transformers/main/models). Ese archivo de índice es una convención de Transformers/Hub; los datos reales siguen estando en archivos Safetensors independientes.

## API principal

`inspect_safetensors_shard_set(index_reader, limits, open_shard)`:

1. Lee el JSON del índice global con un buffer fijo de 64 KiB y un límite de tamaño.
2. Rechaza claves JSON repetidas, mapas vacíos, exceso de tensores y exceso de shards.
3. Comprueba que cada nombre de archivo sea un nombre simple terminado en `.safetensors`; rechaza rutas absolutas, subdirectorios, traversal, separadores, dos puntos y caracteres de control.
4. Abre cada shard a través de la función `open_shard` suministrada por el llamador y ejecuta el inspector Safetensors normal.
5. Comprueba que ningún tensor esté duplicado, sin indexar, ausente o asignado a otro shard.
6. Comprueba el total agregado de payload y, cuando existe, el `metadata.total_size`.

El resultado `ShardSetIndex` conserva índices ligeros por archivo y una tabla global ordenada por nombre. No contiene copias de los pesos.

## Mapeo y conversión a ORMF

`ShardSetIndex::validate_tensor_mappings` valida asignaciones explícitas de todos los shards:

- nombre fuente literal;
- ID de tensor ORMF;
- índice de bloque ORX;
- dtype objetivo;
- transformación declarada.

El resultado `ValidatedShardTensorMapping` conserva qué shard contiene el tensor. `copy_mapped_tensor_to` vuelve a comprobar que el mapa y el shard coincidan antes de abrir el archivo y después copia o convierte con los buffers acotados del módulo de mapeo.

Se mantienen las conversiones actuales de `mapping`: copia F32/F16/I8, BF16→F32 y F16→F32. No se infieren formas, transposiciones, QKV, biases, RoPE, cuantización ni reglas por nombre. Las transformaciones de arquitectura deben ser explícitas.

## Seguridad y límites

- Los nombres de shard se validan antes de pasarlos al callback de apertura.
- El callback debe abrir solo dentro de la carpeta confiable del checkpoint. El nombre simple por sí solo no impide que un enlace simbólico apunte fuera de esa carpeta.
- El archivo abierto debe tener el mismo tamaño que el indexado. Esta comprobación no demuestra procedencia ni detecta modificaciones concurrentes de igual tamaño.
- ORX calcula SHA-256 de los bytes que finalmente empaqueta y vuelve a comprobarlos durante la escritura.
- Por defecto, el conjunto está limitado a 4096 shards, el índice global a 100 MiB, y el total de payload a los límites de `ImportLimits`.

Este hito prepara la importación física de checkpoints multi-archivo. No incorpora aún un mapa de arquitectura Qwen/Llama ni un modelo entrenado en ORION.
