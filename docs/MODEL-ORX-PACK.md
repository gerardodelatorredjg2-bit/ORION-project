# Empaquetador completo de modelos ORX

Estado: implementado en ORION 0.0.1.21 y ampliado en 0.0.1.24 para rangos seekable.

## API

`orion_runtime::model_pack::write_model_orx` recibe:

- Un `ManifestSpec` ORMF con los índices que tendrá cada bloque en el directorio final.
- La posición final donde insertar MANIFEST.
- Los bloques restantes (tokenizer, vocabulario, configuración y tensores) en su orden relativo.
- Un destino vacío `Write + Seek`.

El empaquetador inserta un MANIFEST provisional del tamaño exacto, usa `plan_orx_directory` para ejecutar el mismo preflight del escritor y obtener offsets, longitudes, alineaciones y SHA-256 definitivos, serializa ORMF contra ese directorio y finalmente escribe el contenedor con `write_orx`.

## Empaquetado desde fuentes streaming (0.0.1.24)

Para bloques tensoriales que residen en archivos existe también:

- `ModelOrxSourceSpec`: contiene el `ManifestSpec`, el índice MANIFEST final y un vector de `BlockSourceInput`.
- `write_model_orx_from_sources`: inserta un MANIFEST provisional, calcula el directorio mediante `plan_orx_source_directory`, genera ORMF y escribe el resultado mediante `write_orx_from_sources`.

Los bloques pueden usar:
- `BlockData::Borrowed` para slices pequeños que ya están en memoria;
- `BlockData::Owned` para metadatos pequeños generados durante la operación;
- `BlockData::Reader` para rangos de archivos.

El MANIFEST se conserva en un buffer pequeño proporcional al número de descriptores. Los pesos pueden permanecer en el archivo fuente. El checksum se calcula antes de escribir y se vuelve a calcular durante la copia; un origen cambiado produce `WriteError::SourceChanged`.

## Memoria y validación

Los bloques de pesos se reciben como slices prestados. El empaquetador solo reserva:
- un buffer temporal para MANIFEST;
- un vector pequeño de descriptores de bloque;
- el directorio ORMF y los metadatos del escritor.

No concatena el archivo ni hace una copia adicional completa del payload de pesos. Las matrices grandes siguen perteneciendo al llamador o a sus buffers de importación.

El planner y el escritor comparten `prepare_container`, por lo que la vista del directorio usada por ORMF tiene el mismo orden, offsets, longitudes, codec, alineación y SHA-256 que la salida física. El escritor vuelve a hacer el preflight y a calcular checksums al emitir el archivo; esto conserva el contrato seguro, aunque implica una segunda pasada de lectura de los slices.

La prueba de integración genera un tokenizer OTK/OTV con el trainer interno, lo empaqueta junto con pesos de fixture y ORMF, parsea el archivo resultante, vuelve a leer el manifiesto y tokenizer, y comprueba checksums y referencias.

La API streaming resuelve el transporte físico de bytes y la generación de ORMF, pero no mapea nombres o formas de checkpoints externos a IDs de tensor ORION. Tampoco convierte automáticamente BF16/FP8/INT8 a tipos admitidos ni fusiona/transpone matrices.\n\n## Límites

El empaquetador no importa archivos Safetensors, PyTorch, GGUF ni tokenizers externos. Tampoco interpreta nombres de tensores de terceros ni verifica por sí solo que los datos de origen tengan la semántica declarada por el importador. Los bloques y sus descriptores deben estar preparados y mapeados explícitamente.

No existe aún un checkpoint entrenado en el proyecto: la prueba de integración usa datos deterministas sintéticos y solo valida el flujo de empaquetado.
