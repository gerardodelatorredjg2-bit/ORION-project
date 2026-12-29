# Constructor ORMF

Estado: implementado en ORION 0.0.1.20 para ORMF v1.0 y v1.1.

## API

`orion_runtime::manifest` expone:

- `ManifestSpec`: metadatos de arquitectura, índices de bloques y descriptores de tensor.
- `serialize_manifest(spec, directory)`: genera el bloque MANIFEST little-endian.

Ejemplo conceptual:

```rust
use orion_runtime::manifest::{serialize_manifest, ManifestSpec};

let manifest = serialize_manifest(
    ManifestSpec {
        schema_minor: 1,
        architecture_id: "ORION_DECODER_V1",
        vocabulary_size,
        hidden_size,
        layer_count,
        max_context,
        tokenizer_block_index,
        vocabulary_block_index,
        model_config_block_index: Some(config_block_index),
        tensors: &tensor_descriptors,
    },
    &directory_entries,
)?;
```

Los índices son posiciones en el directorio ORX definitivo. Por eso se construye el directorio lógico de bloques antes de serializar el manifiesto. El escritor ORX calcula después offsets físicos, alineaciones y checksums; no cambia el orden de los bloques.

## Garantías

1. Valida arquitectura ASCII permitida y límite de 16 bytes.
2. Valida revisión v1.0/v1.1 y la presencia/ausencia correcta del índice MODEL_CONFIG.
3. Calcula `parameter_count` a partir de los descriptores con overflow comprobado.
4. Comprueba tamaños y límites del manifiesto antes de reservar memoria.
5. Escribe campos reservados como cero y todos los enteros little-endian.
6. Ejecuta el parser ORMF sobre el resultado antes de devolverlo. Esto valida IDs, orden, formas, tipos, codecs, índices de bloques y referencias a escalas con el mismo contrato que usa el loader.

El serializador no calcula offsets de archivos, checksums, pesos ni contenido del tokenizer. Tampoco conoce qué significan los IDs de tensor de una arquitectura; eso lo debe definir su especificación concreta.

## Flujo de empaquetado

La secuencia prevista para el empaquetador de alto nivel es:

1. Validar metadatos de modelo y tensores de origen.
2. Preparar los bloques de datos en el formato ORX aceptado.
3. Crear los descriptores con índices según el orden definitivo de bloques.
4. Construir la tabla de directorio lógico que representa esos bloques.
5. Llamar a `serialize_manifest` para producir el bloque MANIFEST.
6. Insertar MANIFEST en el orden definitivo y escribir todos los bloques con `write_orx`.

Un importador debe confirmar que los descriptores se corresponden realmente con el contenido y las transformaciones aplicadas. El serializador no puede demostrar que los bytes de un peso representan el tensor correcto si el llamador declara metadatos falsos.
