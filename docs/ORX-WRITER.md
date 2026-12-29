# Escritor ORX de referencia

Estado: implementado en ORION 0.0.1.19 para el contenedor ORX 0.0.1. No construye manifiestos ORMF ni convierte checkpoints; escribe bloques ya preparados y conserva el modelo de datos bajo control de las capas superiores.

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
