# Mapeo explícito de tensores externos

Estado: implementado en ORION 0.0.1.25 como capa neutral de importación.

## Propósito

Safetensors conserva nombres, dtypes, formas y rangos de bytes, pero no declara qué representa cada matriz dentro de la arquitectura de destino. ORION no debe inferir esa relación solo porque dos formas coincidan.

El módulo `orion_import::mapping` exige que la capa que conoce la arquitectura proporcione expresamente:
- nombre literal del tensor fuente;
- ID semántico de tensor ORMF;
- índice de bloque TENSOR_DATA en el directorio ORX final;
- dtype objetivo;
- transformación numérica solicitada.

El plan validado se ordena por `target_tensor_id`, conforme al orden canónico de ORMF.

## Dtypes y transformaciones actuales

| Transformación | Origen | Destino | Acción |
|---|---|---|---|
| `Copy` | F32 | F32 | Copia sin cambiar bits |
| `Copy` | F16 | F16 | Copia sin cambiar bits |
| `Copy` | I8 | I8 | Copia sin cambiar bits |
| `BFloat16ToF32` | BF16 | F32 | Amplía el patrón de bits BF16 a F32 |
| `F16ToF32` | F16 | F32 | Convierte binary16 a binary32 |

Una combinación no declarada se rechaza. No se convierte automáticamente U8 a I8, no se interpreta FP8 como F32 y no se trata TERNARY5 como un dtype de origen Safetensors.

BF16/F16 a F32 se realizan por streaming: hasta 32 KiB de entrada y 64 KiB de salida por iteración. La ruta Copy usa un buffer fijo de 64 KiB. No se materializa un tensor completo en RAM.

## Validaciones

`validate_tensor_mappings` comprueba:
1. cada nombre fuente existe y solo aparece una vez;
2. los IDs destino son distintos y no nulos;
3. los índices de bloque destino son distintos y permanecen dentro del límite de ORX;
4. el número de descriptores no excede el máximo de ORMF v1;
5. la forma tiene entre una y cuatro dimensiones y cada dimensión cabe en u32;
6. el producto de dimensiones coincide con el índice fuente;
7. dtype y transformación forman una combinación explícitamente admitida;
8. las longitudes de bytes son compatibles con dtype y elementos.

El plan conserva el orden de dimensiones de origen. No realiza transpose, reshape, split/merge de QKV, RoPE, escalado, cuantización, fusión de matrices ni asignación automática de nombres. Esas transformaciones requieren una especificación de arquitectura y pruebas propias.

## Escritura e integración

Cada `ValidatedTensorMapping` incluye el ID y bloque objetivo, dtype, rank, dimensiones, conteo de elementos y longitud de salida. El caller usa el offset del `SourceTensorInfo` junto con `BlockData::Reader` o llama a `copy_mapped_tensor_to` para generar un archivo de pesos normalizados por streaming.

El empaquetador ORMF/ORX de ORION acepta después los rangos resultantes. Los índices de bloque deben corresponder al orden final del directorio, incluido MANIFEST, tokenizer y configuración.

## Límites y seguridad

El índice original valida el tamaño, los offsets y los dtypes que entiende. La copia transformada comprueba el tamaño del archivo antes de leer, pero eso no demuestra procedencia ni detecta cambios concurrentes del contenido que mantengan el mismo tamaño. El empaquetador ORX calcula el SHA-256 de los bytes que finalmente escribe y vuelve a verificarlo durante la escritura.

Este módulo no escoge un modelo ni una arquitectura y no contiene reglas para nombres concretos de capas. Aún no hay checkpoint entrenado integrado en ORION.
