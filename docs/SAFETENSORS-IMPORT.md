# Importación acotada de Safetensors

Estado: implementado en ORION 0.0.1.22 como lector neutral de metadatos y copiador de tensores por bloques.

## API

El crate independiente `orion-import` expone:

- `inspect_safetensors(reader, limits)`: lee el prefijo y el encabezado JSON; no lee los pesos.
- `SafeTensorIndex`: conserva tamaño del archivo, metadatos y descriptores con offsets absolutos.
- `copy_tensor_to(reader, name, writer)`: copia exactamente un tensor usando un buffer fijo de 64 KiB.

El lector acepta `Read + Seek`, por lo que puede operar sobre archivos ordinarios, cursores de prueba y otros flujos seekable. No requiere mmap y no ejecuta pickle.

## Validación

Antes de devolver el índice:
1. Comprueba tamaño mínimo, límite del archivo y longitud del encabezado.
2. Parsea JSON con esquema explícito y limita el número de tensores y el rank.
3. Calcula elementos y bytes por dtype con operaciones checked.
4. Comprueba offsets contiguos, no solapados y dentro del payload.
5. Exige que la suma de rangos coincida exactamente con el payload del archivo.
6. Conserva nombre, dtype, forma, offset y longitud sin convertir datos.

La tabla de dtypes refleja las clases definidas por Safetensors 0.8. Un dtype futuro o desconocido se rechaza explícitamente, no se interpreta como F32.

## Memoria

El índice retiene solo el encabezado JSON (limitado por defecto a 100 MB) y los descriptores de tensor. El payload no se carga en RAM. La copia de un tensor se hace con un buffer fijo de 64 KiB y lee exactamente el rango inspeccionado.

El llamador debe mantener el archivo fuente sin modificaciones durante la copia. Se verifica que su tamaño siga siendo el mismo; esa comprobación no es un hash de procedencia ni protege frente a cambios concurrentes del contenido con el mismo tamaño.

## Límites

Este hito no asigna IDs semánticos ORION ni mapea nombres como `model.layers.*`. Tampoco convierte BF16/FP8 a F32/F16, cuantiza, transpone, fusiona QKV, cambia RoPE o selecciona arquitectura. El índice es una capa de transporte y validación de bytes.

El empaquetador ORX actual recibe slices de bytes ya preparados. Para exportar checkpoints mayores que la memoria disponible, el siguiente trabajo será conectar la lectura por rangos con un escritor ORX de bloques verdaderamente streaming. Este importador prepara ese flujo sin cargar el checkpoint completo.
