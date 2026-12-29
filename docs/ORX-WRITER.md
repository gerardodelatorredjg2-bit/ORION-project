# Escritor ORX de referencia

Estado: implementado en ORION 0.0.1.19–0.0.1.23 para el contenedor ORX 0.0.1. La API original escribe slices. Desde 0.0.1.23 también puede leer rangos `Read + Seek` por streaming. El empaquetador ORMF de alto nivel todavía usa slices.

## API

El crate `orx-format` expone:

- `writer::BlockInput`: descriptor prestado de un bloque. Incluye tipo, codec, cuantización, alineación, longitud lógica y slice de bytes almacenados.
- `writer::write_orx`: escribe un contenedor en un destino `Write + Seek` vacío y devuelve el tamaño final.

Ejemplo:

```rust
use std::fs::OpenOptions;
use orx_format::writer::{write_orx, BlockInput};
use orx_format::{BLOCK_MANIFEST, CODEC_RAW};

let manifest = b"manifest preparado por la capa ORMF";
let blocks = [BlockInput {
    block_kind: BLOCK_MANIFEST,
    codec: CODEC_RAW,
    quantization: 0,
    alignment: 8,
    unpacked_length: manifest.len() as u64,
    data: manifest,
}];

let mut output = OpenOptions::new()
    .write(true)
    .create(true)
    .truncate(true)
    .open("model.orx")?;

write_orx(&blocks, &mut output)?;
```

## Escritura desde fuentes seekable (0.0.1.23)

Además de `BlockInput`, el módulo expone:

- `BlockData::Borrowed(&[u8])` para datos en memoria.
- `BlockData::Reader { source, offset, length }` para un rango de un archivo.
- `BlockSourceInput` con los metadatos del bloque y su fuente.
- `plan_orx_source_directory` para validar y generar el directorio definitivo.
- `write_orx_from_sources` para escribir el contenedor completo por streaming.

Ejemplo simplificado con un archivo seekable:

```rust
use std::fs::File;
use std::io::BufWriter;
use orx_format::writer::{
    write_orx_from_sources, BlockData, BlockSourceInput,
};
use orx_format::{BLOCK_MANIFEST, CODEC_RAW};

let mut manifest_file = File::open("manifest.bin")?;
let mut tensor_file = File::open("weights.bin")?;

let mut blocks = [
    BlockSourceInput {
        block_kind: BLOCK_MANIFEST,
        codec: CODEC_RAW,
        quantization: 0,
        alignment: 8,
        unpacked_length: 80,
        data: BlockData::Reader {
            source: &mut manifest_file,
            offset: 0,
            length: 80,
        },
    },
    BlockSourceInput {
        block_kind: orx_format::BLOCK_TENSOR_DATA,
        codec: CODEC_RAW,
        quantization: 0,
        alignment: 64,
        unpacked_length: 4096,
        data: BlockData::Reader {
            source: &mut tensor_file,
            offset: 0,
            length: 4096,
        },
    },
];

let output = File::create("model.orx.tmp")?;
let mut output = BufWriter::new(output);
write_orx_from_sources(&mut blocks, &mut output)?;
```

Para rangos de un mismo archivo conviene usar handles separados o lecturas secuenciales. No se deben ejecutar lecturas concurrentes sobre handles que compartan un mismo cursor. El destino se escribe primero a un archivo temporal; solo debe sustituir al resultado definitivo después del éxito.

## Garantías específicas del flujo por fuentes

1. El preflight lee cada rango con un buffer fijo de 64 KiB y calcula un SHA-256 incremental.
2. Calcula el mismo directorio, offsets y alineaciones que la escritura final.
3. Valida codecs RAW/TERNARY5, longitudes lógicas y padding final neutro.
4. Durante la escritura vuelve a leer el rango y calcula otra vez su SHA-256.
5. Si el contenido difiere entre ambas pasadas, devuelve `WriteError::SourceChanged`.
6. No reserva un buffer proporcional al tamaño del tensor o checkpoint; la memoria adicional se compone del buffer fijo y de los metadatos por bloque.

La detección de cambios no autentica la procedencia. La lectura requiere fuentes seekable y el llamador debe mantenerlas disponibles durante ambas pasadas.

## Contrato y garantías

1. Exige al menos un bloque y exactamente un MANIFEST.
2. MANIFEST debe ser RAW y no cuantizado.
3. Acepta RAW y TERNARY5 bajo las restricciones actuales del contenedor.
4. Verifica tamaños, alineaciones potencia de dos, overflow y límites de TERNARY5 antes de escribir.
5. Rechaza códigos TERNARY5 reservados y padding final no neutro.
6. Calcula SHA-256 para cada bloque y lo incluye en todas las entradas del directorio.
7. Calcula offsets y tamaño total antes de emitir el archivo.
8. Escribe los bytes de cada bloque directamente desde el slice de entrada; no concatena todos los pesos en un segundo `Vec`.
9. Mantiene solo metadatos O(número de bloques) en memoria, además de los buffers que proporciona la aplicación.

El destino debe estar vacío. Para archivos existentes debe usarse `truncate(true)`; esta regla evita que sobrevivan bytes antiguos después del nuevo final del contenedor.

## Lo que no hace

El escritor no crea el manifiesto ORMF, no asigna IDs ni formas a tensores, no transforma BF16/F16/I8, no importa `safetensors` o `tokenizer.json`, ni elige una arquitectura. Tampoco firma criptográficamente el archivo: SHA-256 detecta corrupción, pero no autentica procedencia.

La siguiente capa de importación debe validar y normalizar los metadatos del checkpoint antes de pasar los bloques al escritor. Nunca debe reinterpretar silenciosamente un tensor o asumir compatibilidad a partir de que las dimensiones coincidan.
