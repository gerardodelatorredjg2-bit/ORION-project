//! Escritor incremental de contenedores ORX 0.0.1.
//!
//! El escritor calcula offsets, alineaciones y SHA-256 antes de emitir el
//! archivo. Escribe los bloques directamente al destino: no concatena todos
//! los pesos en un segundo buffer en RAM. El destino debe estar vacío y ser
//! seekable; para archivos, ábrase con truncado.
//!
//! El contenido del MANIFEST y los bloques específicos de arquitectura se
//! construyen en capas superiores. Este módulo se ocupa exclusivamente del
//! contenedor y no interpreta los tensores ni los modelos.

#![forbid(unsafe_code)]

use core::fmt;
use std::io::{Read, Seek, SeekFrom, Write};

use crate::{
    codec, sha256, DirectoryEntry, Sha256, BLOCK_MANIFEST, BLOCK_TENSOR_DATA, CODEC_RAW,
    CODEC_TERNARY5, DIRECTORY_ENTRY_LEN, HEADER_LEN, MAGIC,
};

/// Bloque de entrada para construir un contenedor ORX.
///
/// `unpacked_length` es igual a `data.len()` en bloques RAW. Para TERNARY5
/// indica el número de valores ternarios lógicos, no el número de bytes
/// empaquetados.
#[derive(Debug, Clone, Copy)]
pub struct BlockInput<'a> {
    /// Tipo de bloque ORX.
    pub block_kind: u16,
    /// Codec de almacenamiento.
    pub codec: u8,
    /// ID de cuantización declarada por el bloque.
    pub quantization: u8,
    /// Alineación del offset del bloque (potencia de dos).
    pub alignment: u32,
    /// Longitud lógica después de decodificar.
    pub unpacked_length: u64,
    /// Bytes almacenados del bloque.
    pub data: &'a [u8],
}

/// Trait-object para flujos que permiten lectura y posicionamiento.
pub trait ReadSeek: Read + Seek {}
impl<T: Read + Seek> ReadSeek for T {}

/// Fuente del payload de un bloque, ya sea prestada en memoria o en un flujo.
pub enum BlockData<'a> {
    /// Slice ya disponible en memoria.
    Borrowed(&'a [u8]),
    /// Bytes cuya propiedad pertenece al bloque (apto para metadatos pequeños).
    Owned(Vec<u8>),
    /// Rango de bytes dentro de un archivo o flujo seekable.
    Reader {
        /// Flujo fuente. Se reposiciona antes de cada pasada.
        source: &'a mut dyn ReadSeek,
        /// Offset absoluto donde empieza el rango.
        offset: u64,
        /// Longitud exacta del rango almacenado.
        length: u64,
    },
}

/// Entrada de bloque apta para empaquetado por streaming.
///
/// Varios bloques pueden usar handles clonados al mismo archivo; cada pasada
/// reposiciona el handle antes de leer. No debe haber lecturas concurrentes
/// sobre handles que compartan un cursor durante la operación.
pub struct BlockSourceInput<'a> {
    /// Tipo de bloque ORX.
    pub block_kind: u16,
    /// Codec de almacenamiento.
    pub codec: u8,
    /// ID de cuantización.
    pub quantization: u8,
    /// Alineación del offset (potencia de dos).
    pub alignment: u32,
    /// Longitud lógica después de decodificar.
    pub unpacked_length: u64,
    /// Fuente del payload.
    pub data: BlockData<'a>,
}

impl BlockData<'_> {
    fn stored_length(&self) -> Result<u64, WriteError> {
        match self {
            Self::Borrowed(data) => u64::try_from(data.len()).map_err(|_| WriteError::SizeOverflow),
            Self::Owned(data) => u64::try_from(data.len()).map_err(|_| WriteError::SizeOverflow),
            Self::Reader { length, .. } => Ok(*length),
        }
    }

    fn visit_chunks<F>(&mut self, mut visitor: F) -> Result<(), WriteError>
    where
        F: FnMut(&[u8]) -> Result<(), WriteError>,
    {
        const BUFFER_BYTES: usize = 64 * 1024;
        match self {
            Self::Borrowed(data) => {
                for chunk in data.chunks(BUFFER_BYTES) {
                    visitor(chunk)?;
                }
            }
            Self::Owned(data) => {
                for chunk in data.chunks(BUFFER_BYTES) {
                    visitor(chunk)?;
                }
            }
            Self::Reader {
                source,
                offset,
                length,
            } => {
                source
                    .seek(SeekFrom::Start(*offset))
                    .map_err(|_| WriteError::IoError)?;
                let mut buffer = [0_u8; BUFFER_BYTES];
                let mut remaining = *length;
                while remaining > 0 {
                    let chunk_len = usize::try_from(
                        remaining.min(u64::try_from(BUFFER_BYTES).unwrap_or(u64::MAX)),
                    )
                    .map_err(|_| WriteError::SizeOverflow)?;
                    source
                        .read_exact(&mut buffer[..chunk_len])
                        .map_err(|_| WriteError::IoError)?;
                    visitor(&buffer[..chunk_len])?;
                    remaining -= u64::try_from(chunk_len).map_err(|_| WriteError::SizeOverflow)?;
                }
            }
        }
        Ok(())
    }
}

/// Errores del escritor ORX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteError {
    /// No se proporcionó ningún bloque.
    EmptyContainer,
    /// Debe existir exactamente un bloque MANIFEST.
    MissingManifest,
    /// Se proporcionó más de un bloque MANIFEST.
    DuplicateManifest,
    /// El MANIFEST debe usar RAW y cuantización cero.
    InvalidManifestEncoding,
    /// La cantidad de bloques no cabe en el directorio ORX.
    TooManyBlocks,
    /// El bloque está vacío o sus longitudes no concuerdan.
    InvalidBlockLength,
    /// Codec no admitido por ORX 0.0.1.
    UnsupportedCodec,
    /// TERNARY5 se aplicó a un tipo de bloque o cuantización no admitidos.
    InvalidTernary5Descriptor,
    /// TERNARY5 contiene un código reservado.
    InvalidTernary5Code,
    /// El último grupo TERNARY5 tiene padding no neutro.
    InvalidTernary5Padding,
    /// La alineación no es una potencia de dos válida.
    InvalidAlignment,
    /// El cálculo de offsets o longitudes desbordó.
    SizeOverflow,
    /// No se pudo reservar memoria para el directorio temporal.
    AllocationFailed,
    /// El destino debe estar vacío para evitar dejar datos obsoletos al final.
    OutputNotEmpty,
    /// El origen cambió entre la validación del checksum y su escritura.
    SourceChanged,
    /// Error al leer, escribir o posicionar un flujo.
    IoError,
}

impl fmt::Display for WriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for WriteError {}

#[derive(Debug, Clone, Copy)]
struct PreparedBlock {
    offset: u64,
    stored_length: u64,
    unpacked_length: u64,
    block_kind: u16,
    codec: u8,
    quantization: u8,
    alignment: u32,
    checksum: [u8; 32],
}

struct PreparedContainer {
    block_count: u32,
    blocks: Vec<PreparedBlock>,
    directory_offset: u64,
    file_size: u64,
}

/// Calcula offsets, alineaciones y checksums de bloques que pueden residir en archivos.
///
/// Los rangos de origen se leen por bloques de 64 KiB. La función deja los
/// payloads donde estaban y devuelve solo el directorio ORX calculado.
pub fn plan_orx_source_directory(
    blocks: &mut [BlockSourceInput<'_>],
) -> Result<Vec<DirectoryEntry>, WriteError> {
    let prepared = prepare_source_container(blocks)?;
    let mut directory = Vec::new();
    directory
        .try_reserve_exact(prepared.blocks.len())
        .map_err(|_| WriteError::AllocationFailed)?;
    for block in prepared.blocks {
        directory.push(DirectoryEntry {
            block_kind: block.block_kind,
            codec: block.codec,
            quantization: block.quantization,
            flags: 0,
            offset: block.offset,
            stored_length: block.stored_length,
            unpacked_length: block.unpacked_length,
            alignment: block.alignment,
            checksum_kind: 1,
            checksum: block.checksum,
        });
    }
    Ok(directory)
}

/// Escribe un contenedor ORX leyendo sus bloques desde slices o rangos de archivos.
///
/// Calcula el checksum en una primera pasada y vuelve a verificarlo mientras
/// escribe. Los rangos de origen se recorren con un buffer fijo de 64 KiB.
/// El destino debe estar vacío; para conservar la atomicidad del archivo final
/// conviene escribir a un temporal y renombrarlo tras el éxito.
pub fn write_orx_from_sources<W: Write + Seek>(
    blocks: &mut [BlockSourceInput<'_>],
    output: &mut W,
) -> Result<u64, WriteError> {
    let PreparedContainer {
        block_count,
        blocks: prepared,
        directory_offset,
        file_size,
    } = prepare_source_container(blocks)?;

    let existing_length = output
        .seek(SeekFrom::End(0))
        .map_err(|_| WriteError::IoError)?;
    if existing_length != 0 {
        return Err(WriteError::OutputNotEmpty);
    }
    output
        .seek(SeekFrom::Start(0))
        .map_err(|_| WriteError::IoError)?;

    let mut header = [0_u8; HEADER_LEN];
    header[0..4].copy_from_slice(&MAGIC);
    header[4..6].copy_from_slice(&0_u16.to_le_bytes());
    header[6..8].copy_from_slice(&0_u16.to_le_bytes());
    header[8..10].copy_from_slice(&1_u16.to_le_bytes());
    header[10..12].copy_from_slice(
        &u16::try_from(HEADER_LEN)
            .map_err(|_| WriteError::SizeOverflow)?
            .to_le_bytes(),
    );
    header[16..24].copy_from_slice(&directory_offset.to_le_bytes());
    header[24..28].copy_from_slice(&block_count.to_le_bytes());
    header[28..32].copy_from_slice(
        &u32::try_from(DIRECTORY_ENTRY_LEN)
            .map_err(|_| WriteError::SizeOverflow)?
            .to_le_bytes(),
    );
    header[32..40].copy_from_slice(&file_size.to_le_bytes());
    output.write_all(&header).map_err(|_| WriteError::IoError)?;

    let mut position = u64::try_from(HEADER_LEN).map_err(|_| WriteError::SizeOverflow)?;
    for (block, metadata) in blocks.iter_mut().zip(prepared.iter()) {
        write_zeros(
            output,
            metadata
                .offset
                .checked_sub(position)
                .ok_or(WriteError::SizeOverflow)?,
        )?;
        let mut hasher = Sha256::new();
        block.data.visit_chunks(|chunk| {
            hasher.update(chunk);
            output.write_all(chunk).map_err(|_| WriteError::IoError)
        })?;
        if hasher.finalize() != metadata.checksum {
            return Err(WriteError::SourceChanged);
        }
        position = metadata
            .offset
            .checked_add(metadata.stored_length)
            .ok_or(WriteError::SizeOverflow)?;
    }

    write_zeros(
        output,
        directory_offset
            .checked_sub(position)
            .ok_or(WriteError::SizeOverflow)?,
    )?;

    for metadata in &prepared {
        let mut entry = [0_u8; DIRECTORY_ENTRY_LEN];
        entry[0..2].copy_from_slice(&metadata.block_kind.to_le_bytes());
        entry[2] = metadata.codec;
        entry[3] = metadata.quantization;
        entry[8..16].copy_from_slice(&metadata.offset.to_le_bytes());
        entry[16..24].copy_from_slice(&metadata.stored_length.to_le_bytes());
        entry[24..32].copy_from_slice(&metadata.unpacked_length.to_le_bytes());
        entry[32..36].copy_from_slice(&metadata.alignment.to_le_bytes());
        entry[36..38].copy_from_slice(&1_u16.to_le_bytes());
        entry[40..72].copy_from_slice(&metadata.checksum);
        output.write_all(&entry).map_err(|_| WriteError::IoError)?;
    }

    Ok(file_size)
}

fn prepare_source_container(
    blocks: &mut [BlockSourceInput<'_>],
) -> Result<PreparedContainer, WriteError> {
    if blocks.is_empty() {
        return Err(WriteError::EmptyContainer);
    }
    let block_count = u32::try_from(blocks.len()).map_err(|_| WriteError::TooManyBlocks)?;
    let mut manifest_count = 0_u8;
    let mut prepared = Vec::new();
    prepared
        .try_reserve_exact(blocks.len())
        .map_err(|_| WriteError::AllocationFailed)?;
    let mut cursor = u64::try_from(HEADER_LEN).map_err(|_| WriteError::SizeOverflow)?;

    for block in blocks.iter_mut() {
        let stored_length = block.data.stored_length()?;
        if stored_length == 0 || block.unpacked_length == 0 {
            return Err(WriteError::InvalidBlockLength);
        }
        if block.alignment == 0 || !block.alignment.is_power_of_two() {
            return Err(WriteError::InvalidAlignment);
        }
        if block.block_kind == BLOCK_MANIFEST {
            manifest_count = manifest_count.saturating_add(1);
            if block.codec != CODEC_RAW || block.quantization != 0 {
                return Err(WriteError::InvalidManifestEncoding);
            }
        }

        let ternary_value_count = if block.codec == CODEC_TERNARY5 {
            if block.block_kind != BLOCK_TENSOR_DATA || block.quantization != 1 {
                return Err(WriteError::InvalidTernary5Descriptor);
            }
            let count =
                usize::try_from(block.unpacked_length).map_err(|_| WriteError::SizeOverflow)?;
            let expected = codec::ternary5_encoded_len(count).ok_or(WriteError::SizeOverflow)?;
            if u64::try_from(expected).map_err(|_| WriteError::SizeOverflow)? != stored_length {
                return Err(WriteError::InvalidBlockLength);
            }
            Some(count)
        } else if block.codec == CODEC_RAW {
            if stored_length != block.unpacked_length {
                return Err(WriteError::InvalidBlockLength);
            }
            None
        } else {
            return Err(WriteError::UnsupportedCodec);
        };

        let mut hasher = Sha256::new();
        let mut group_index = 0_usize;
        block.data.visit_chunks(|chunk| {
            hasher.update(chunk);
            if let Some(value_count) = ternary_value_count {
                for code in chunk.iter().copied() {
                    let values = codec::decode_ternary5_group(code)
                        .map_err(|_| WriteError::InvalidTernary5Code)?;
                    let group_start = group_index.checked_mul(5).ok_or(WriteError::SizeOverflow)?;
                    for (offset, value) in values.iter().copied().enumerate() {
                        let logical_index = group_start
                            .checked_add(offset)
                            .ok_or(WriteError::SizeOverflow)?;
                        if logical_index >= value_count && value != 0 {
                            return Err(WriteError::InvalidTernary5Padding);
                        }
                    }
                    group_index = group_index.checked_add(1).ok_or(WriteError::SizeOverflow)?;
                }
            }
            Ok(())
        })?;
        if let Some(value_count) = ternary_value_count {
            let expected =
                codec::ternary5_encoded_len(value_count).ok_or(WriteError::SizeOverflow)?;
            if group_index != expected {
                return Err(WriteError::InvalidBlockLength);
            }
        }

        cursor = align_up(cursor, block.alignment)?;
        let offset = cursor;
        cursor = cursor
            .checked_add(stored_length)
            .ok_or(WriteError::SizeOverflow)?;
        prepared.push(PreparedBlock {
            offset,
            stored_length,
            unpacked_length: block.unpacked_length,
            block_kind: block.block_kind,
            codec: block.codec,
            quantization: block.quantization,
            alignment: block.alignment,
            checksum: hasher.finalize(),
        });
    }

    match manifest_count {
        0 => return Err(WriteError::MissingManifest),
        1 => {}
        _ => return Err(WriteError::DuplicateManifest),
    }

    let directory_offset = align_up(cursor, 8)?;
    let directory_length = u64::from(block_count)
        .checked_mul(u64::try_from(DIRECTORY_ENTRY_LEN).map_err(|_| WriteError::SizeOverflow)?)
        .ok_or(WriteError::SizeOverflow)?;
    let file_size = directory_offset
        .checked_add(directory_length)
        .ok_or(WriteError::SizeOverflow)?;

    Ok(PreparedContainer {
        block_count,
        blocks: prepared,
        directory_offset,
        file_size,
    })
}

/// Calcula el directorio ORX que produciría `write_orx` sin escribir el payload.
///
/// Es útil para construir y validar un MANIFEST que referencia bloques por su
/// índice definitivo. Usa exactamente el mismo preflight de tamaños, codecs,
/// alineaciones, offsets y SHA-256 que el escritor físico.
pub fn plan_orx_directory(blocks: &[BlockInput<'_>]) -> Result<Vec<DirectoryEntry>, WriteError> {
    let prepared = prepare_container(blocks)?;
    let mut directory = Vec::new();
    directory
        .try_reserve_exact(prepared.blocks.len())
        .map_err(|_| WriteError::AllocationFailed)?;
    for block in prepared.blocks {
        directory.push(DirectoryEntry {
            block_kind: block.block_kind,
            codec: block.codec,
            quantization: block.quantization,
            flags: 0,
            offset: block.offset,
            stored_length: block.stored_length,
            unpacked_length: block.unpacked_length,
            alignment: block.alignment,
            checksum_kind: 1,
            checksum: block.checksum,
        });
    }
    Ok(directory)
}

/// Escribe un contenedor ORX válido en un destino vacío que implemente
/// `Write + Seek`.
///
/// Todos los bloques reciben SHA-256. Los datos se transmiten directamente
/// desde los slices de entrada y no se copian a un buffer global. El destino
/// debe estar vacío; un archivo debe abrirse con `truncate(true)`.
///
/// Devuelve el tamaño final del contenedor en bytes.
pub fn write_orx<W: Write + Seek>(
    blocks: &[BlockInput<'_>],
    output: &mut W,
) -> Result<u64, WriteError> {
    let PreparedContainer {
        block_count,
        blocks: prepared,
        directory_offset,
        file_size,
    } = prepare_container(blocks)?;

    // Rechazar destinos preexistentes evita que bytes antiguos sobrevivan tras
    // file_size en un archivo reutilizado.
    let existing_length = output
        .seek(SeekFrom::End(0))
        .map_err(|_| WriteError::IoError)?;
    if existing_length != 0 {
        return Err(WriteError::OutputNotEmpty);
    }
    output
        .seek(SeekFrom::Start(0))
        .map_err(|_| WriteError::IoError)?;

    let mut header = [0_u8; HEADER_LEN];
    header[0..4].copy_from_slice(&MAGIC);
    header[4..6].copy_from_slice(&0_u16.to_le_bytes());
    header[6..8].copy_from_slice(&0_u16.to_le_bytes());
    header[8..10].copy_from_slice(&1_u16.to_le_bytes());
    header[10..12].copy_from_slice(
        &u16::try_from(HEADER_LEN)
            .map_err(|_| WriteError::SizeOverflow)?
            .to_le_bytes(),
    );
    header[16..24].copy_from_slice(&directory_offset.to_le_bytes());
    header[24..28].copy_from_slice(&block_count.to_le_bytes());
    header[28..32].copy_from_slice(
        &u32::try_from(DIRECTORY_ENTRY_LEN)
            .map_err(|_| WriteError::SizeOverflow)?
            .to_le_bytes(),
    );
    header[32..40].copy_from_slice(&file_size.to_le_bytes());
    output.write_all(&header).map_err(|_| WriteError::IoError)?;

    let mut position = u64::try_from(HEADER_LEN).map_err(|_| WriteError::SizeOverflow)?;
    for (block, metadata) in blocks.iter().zip(prepared.iter()) {
        write_zeros(
            output,
            metadata
                .offset
                .checked_sub(position)
                .ok_or(WriteError::SizeOverflow)?,
        )?;
        output
            .write_all(block.data)
            .map_err(|_| WriteError::IoError)?;
        position = metadata
            .offset
            .checked_add(metadata.stored_length)
            .ok_or(WriteError::SizeOverflow)?;
    }

    write_zeros(
        output,
        directory_offset
            .checked_sub(position)
            .ok_or(WriteError::SizeOverflow)?,
    )?;

    for metadata in &prepared {
        let mut entry = [0_u8; DIRECTORY_ENTRY_LEN];
        entry[0..2].copy_from_slice(&metadata.block_kind.to_le_bytes());
        entry[2] = metadata.codec;
        entry[3] = metadata.quantization;
        entry[8..16].copy_from_slice(&metadata.offset.to_le_bytes());
        entry[16..24].copy_from_slice(&metadata.stored_length.to_le_bytes());
        entry[24..32].copy_from_slice(&metadata.unpacked_length.to_le_bytes());
        entry[32..36].copy_from_slice(&metadata.alignment.to_le_bytes());
        entry[36..38].copy_from_slice(&1_u16.to_le_bytes());
        entry[40..72].copy_from_slice(&metadata.checksum);
        output.write_all(&entry).map_err(|_| WriteError::IoError)?;
    }

    Ok(file_size)
}

fn prepare_container(blocks: &[BlockInput<'_>]) -> Result<PreparedContainer, WriteError> {
    if blocks.is_empty() {
        return Err(WriteError::EmptyContainer);
    }

    let block_count = u32::try_from(blocks.len()).map_err(|_| WriteError::TooManyBlocks)?;
    let mut manifest_count = 0_u8;
    let mut prepared = Vec::new();
    prepared
        .try_reserve_exact(blocks.len())
        .map_err(|_| WriteError::AllocationFailed)?;

    let mut cursor = u64::try_from(HEADER_LEN).map_err(|_| WriteError::SizeOverflow)?;

    for block in blocks {
        if block.data.is_empty() || block.unpacked_length == 0 {
            return Err(WriteError::InvalidBlockLength);
        }
        if block.alignment == 0 || !block.alignment.is_power_of_two() {
            return Err(WriteError::InvalidAlignment);
        }

        if block.block_kind == BLOCK_MANIFEST {
            manifest_count = manifest_count.saturating_add(1);
            if block.codec != CODEC_RAW || block.quantization != 0 {
                return Err(WriteError::InvalidManifestEncoding);
            }
        }

        let stored_length =
            u64::try_from(block.data.len()).map_err(|_| WriteError::SizeOverflow)?;
        match block.codec {
            CODEC_RAW => {
                if stored_length != block.unpacked_length {
                    return Err(WriteError::InvalidBlockLength);
                }
            }
            CODEC_TERNARY5 => {
                if block.block_kind != BLOCK_TENSOR_DATA || block.quantization != 1 {
                    return Err(WriteError::InvalidTernary5Descriptor);
                }
                let value_count =
                    usize::try_from(block.unpacked_length).map_err(|_| WriteError::SizeOverflow)?;
                let expected =
                    codec::ternary5_encoded_len(value_count).ok_or(WriteError::SizeOverflow)?;
                if expected != block.data.len() {
                    return Err(WriteError::InvalidBlockLength);
                }
                validate_ternary5(block.data, value_count)?;
            }
            _ => return Err(WriteError::UnsupportedCodec),
        }

        cursor = align_up(cursor, block.alignment)?;
        let offset = cursor;
        cursor = cursor
            .checked_add(stored_length)
            .ok_or(WriteError::SizeOverflow)?;

        prepared.push(PreparedBlock {
            offset,
            stored_length,
            unpacked_length: block.unpacked_length,
            block_kind: block.block_kind,
            codec: block.codec,
            quantization: block.quantization,
            alignment: block.alignment,
            checksum: sha256(block.data),
        });
    }

    match manifest_count {
        0 => return Err(WriteError::MissingManifest),
        1 => {}
        _ => return Err(WriteError::DuplicateManifest),
    }

    let directory_offset = align_up(cursor, 8)?;
    let directory_length = u64::from(block_count)
        .checked_mul(u64::try_from(DIRECTORY_ENTRY_LEN).map_err(|_| WriteError::SizeOverflow)?)
        .ok_or(WriteError::SizeOverflow)?;
    let file_size = directory_offset
        .checked_add(directory_length)
        .ok_or(WriteError::SizeOverflow)?;

    Ok(PreparedContainer {
        block_count,
        blocks: prepared,
        directory_offset,
        file_size,
    })
}

fn align_up(value: u64, alignment: u32) -> Result<u64, WriteError> {
    let mask = u64::from(alignment - 1);
    value
        .checked_add(mask)
        .map(|rounded| rounded & !mask)
        .ok_or(WriteError::SizeOverflow)
}

fn write_zeros<W: Write>(output: &mut W, mut length: u64) -> Result<(), WriteError> {
    const ZEROES: [u8; 4096] = [0; 4096];
    while length > 0 {
        let chunk = usize::try_from(length.min(ZEROES.len() as u64))
            .map_err(|_| WriteError::SizeOverflow)?;
        output
            .write_all(&ZEROES[..chunk])
            .map_err(|_| WriteError::IoError)?;
        length -= chunk as u64;
    }
    Ok(())
}

fn validate_ternary5(data: &[u8], value_count: usize) -> Result<(), WriteError> {
    for (group_index, code) in data.iter().copied().enumerate() {
        let values =
            codec::decode_ternary5_group(code).map_err(|_| WriteError::InvalidTernary5Code)?;
        let group_start = group_index.checked_mul(5).ok_or(WriteError::SizeOverflow)?;
        for (offset, value) in values.iter().copied().enumerate() {
            let logical_index = group_start
                .checked_add(offset)
                .ok_or(WriteError::SizeOverflow)?;
            if logical_index >= value_count && value != 0 {
                return Err(WriteError::InvalidTernary5Padding);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Container, BLOCK_TENSOR_DATA};
    use std::io::Cursor;

    #[test]
    fn writes_parseable_raw_and_ternary_container_with_alignment() {
        let values = [-1_i8, 0, 1, 0, 0, 1];
        let mut packed = [0_u8; 2];
        codec::encode_ternary5(&values, &mut packed).expect("encode");

        let blocks = [
            BlockInput {
                block_kind: BLOCK_MANIFEST,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 1,
                unpacked_length: 3,
                data: b"ORM",
            },
            BlockInput {
                block_kind: BLOCK_TENSOR_DATA,
                codec: CODEC_TERNARY5,
                quantization: 1,
                alignment: 16,
                unpacked_length: values.len() as u64,
                data: &packed,
            },
        ];
        let planned = plan_orx_directory(&blocks).expect("plan ORX directory");
        let mut output = Cursor::new(Vec::new());
        let file_size = write_orx(&blocks, &mut output).expect("write ORX");

        assert_eq!(file_size as usize, output.get_ref().len());
        let parsed = Container::parse(output.get_ref()).expect("parse emitted ORX");
        assert_eq!(parsed.entries, planned);
        assert_eq!(parsed.entries.len(), 2);
        assert_eq!(parsed.block(0), Some(&b"ORM"[..]));
        assert_eq!(parsed.block(1), Some(&packed[..]));
        assert_eq!(parsed.entries[1].offset % 16, 0);
        assert_eq!(parsed.entries[0].checksum_kind, 1);
        assert_eq!(parsed.entries[1].checksum_kind, 1);
    }

    #[test]
    fn rejects_missing_or_duplicate_manifest() {
        let no_manifest = [BlockInput {
            block_kind: BLOCK_TENSOR_DATA,
            codec: CODEC_RAW,
            quantization: 0,
            alignment: 1,
            unpacked_length: 1,
            data: b"x",
        }];
        let mut output = Cursor::new(Vec::new());
        assert_eq!(
            write_orx(&no_manifest, &mut output),
            Err(WriteError::MissingManifest)
        );

        let duplicate = [
            BlockInput {
                block_kind: BLOCK_MANIFEST,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 1,
                unpacked_length: 1,
                data: b"a",
            },
            BlockInput {
                block_kind: BLOCK_MANIFEST,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 1,
                unpacked_length: 1,
                data: b"b",
            },
        ];
        assert_eq!(
            write_orx(&duplicate, &mut output),
            Err(WriteError::DuplicateManifest)
        );
    }

    #[test]
    fn rejects_invalid_ternary_codes_and_padding() {
        let manifest = BlockInput {
            block_kind: BLOCK_MANIFEST,
            codec: CODEC_RAW,
            quantization: 0,
            alignment: 1,
            unpacked_length: 1,
            data: b"m",
        };
        let reserved = [243_u8];
        let invalid = [BlockInput {
            block_kind: BLOCK_TENSOR_DATA,
            codec: CODEC_TERNARY5,
            quantization: 1,
            alignment: 1,
            unpacked_length: 5,
            data: &reserved,
        }];
        let mut output = Cursor::new(Vec::new());
        assert_eq!(
            write_orx(&[manifest, invalid[0]], &mut output),
            Err(WriteError::InvalidTernary5Code)
        );

        let non_neutral_padding = [0_u8];
        let invalid_padding = BlockInput {
            block_kind: BLOCK_TENSOR_DATA,
            codec: CODEC_TERNARY5,
            quantization: 1,
            alignment: 1,
            unpacked_length: 1,
            data: &non_neutral_padding,
        };
        assert_eq!(
            write_orx(&[manifest, invalid_padding], &mut output),
            Err(WriteError::InvalidTernary5Padding)
        );
    }

    #[test]
    fn refuses_nonempty_output() {
        let block = BlockInput {
            block_kind: BLOCK_MANIFEST,
            codec: CODEC_RAW,
            quantization: 0,
            alignment: 1,
            unpacked_length: 1,
            data: b"x",
        };
        let mut output = Cursor::new(vec![0_u8; 1]);
        assert_eq!(
            write_orx(&[block], &mut output),
            Err(WriteError::OutputNotEmpty)
        );
    }

    #[test]
    fn streams_reader_ranges_and_matches_planned_directory() {
        let manifest = b"ORM";
        let mut source = Cursor::new(vec![0xEE, 10, 20, 30, 40, 0xFF]);
        let mut blocks = [
            BlockSourceInput {
                block_kind: BLOCK_MANIFEST,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 8,
                unpacked_length: manifest.len() as u64,
                data: BlockData::Borrowed(manifest),
            },
            BlockSourceInput {
                block_kind: BLOCK_TENSOR_DATA,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 16,
                unpacked_length: 4,
                data: BlockData::Reader {
                    source: &mut source,
                    offset: 1,
                    length: 4,
                },
            },
        ];

        let planned =
            plan_orx_source_directory(&mut blocks).expect("plan file-backed ORX directory");
        let mut output = Cursor::new(Vec::new());
        let file_size =
            write_orx_from_sources(&mut blocks, &mut output).expect("stream ORX blocks");
        assert_eq!(file_size as usize, output.get_ref().len());

        let parsed = Container::parse(output.get_ref()).expect("parse streamed ORX");
        assert_eq!(parsed.entries, planned);
        assert_eq!(parsed.block(0), Some(&manifest[..]));
        assert_eq!(parsed.block(1), Some(&[10, 20, 30, 40][..]));
        assert_eq!(parsed.entries[1].checksum_kind, 1);
        assert_eq!(parsed.entries[1].checksum, sha256(&[10, 20, 30, 40]));
    }

    #[test]
    fn streaming_ternary_reader_rejects_reserved_codes_and_non_neutral_padding() {
        let manifest = b"m";
        let mut reserved_source = Cursor::new(vec![243_u8]);
        let mut reserved_blocks = [
            BlockSourceInput {
                block_kind: BLOCK_MANIFEST,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 1,
                unpacked_length: 1,
                data: BlockData::Borrowed(manifest),
            },
            BlockSourceInput {
                block_kind: BLOCK_TENSOR_DATA,
                codec: CODEC_TERNARY5,
                quantization: 1,
                alignment: 1,
                unpacked_length: 5,
                data: BlockData::Reader {
                    source: &mut reserved_source,
                    offset: 0,
                    length: 1,
                },
            },
        ];
        assert_eq!(
            plan_orx_source_directory(&mut reserved_blocks),
            Err(WriteError::InvalidTernary5Code)
        );

        let mut nonzero_padding = [0_u8; 1];
        codec::encode_ternary5(&[0, 0, 0, 0, 1], &mut nonzero_padding)
            .expect("encode tail fixture");
        let mut padding_source = Cursor::new(nonzero_padding.to_vec());
        let mut padding_blocks = [
            BlockSourceInput {
                block_kind: BLOCK_MANIFEST,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 1,
                unpacked_length: 1,
                data: BlockData::Borrowed(manifest),
            },
            BlockSourceInput {
                block_kind: BLOCK_TENSOR_DATA,
                codec: CODEC_TERNARY5,
                quantization: 1,
                alignment: 1,
                unpacked_length: 1,
                data: BlockData::Reader {
                    source: &mut padding_source,
                    offset: 0,
                    length: 1,
                },
            },
        ];
        assert_eq!(
            plan_orx_source_directory(&mut padding_blocks),
            Err(WriteError::InvalidTernary5Padding)
        );
    }

    struct ChangingReader {
        pass: u8,
        position: u64,
    }

    impl Read for ChangingReader {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            if self.position != 0 || buffer.is_empty() {
                return Ok(0);
            }
            buffer[0] = if self.pass == 1 { 0x11 } else { 0x22 };
            self.position = 1;
            Ok(1)
        }
    }

    impl Seek for ChangingReader {
        fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
            match position {
                SeekFrom::Start(value) => {
                    self.position = value;
                    if value == 0 {
                        self.pass = self.pass.saturating_add(1);
                    }
                }
                SeekFrom::End(0) => self.position = 1,
                SeekFrom::Current(value) => {
                    self.position = self.position.saturating_add_signed(value);
                }
                SeekFrom::End(_) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "unsupported seek",
                    ));
                }
            }
            Ok(self.position)
        }
    }

    #[test]
    fn streaming_writer_detects_source_changes_between_hash_and_write() {
        let manifest = b"m";
        let mut source = ChangingReader {
            pass: 0,
            position: 0,
        };
        let mut blocks = [
            BlockSourceInput {
                block_kind: BLOCK_MANIFEST,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 1,
                unpacked_length: 1,
                data: BlockData::Borrowed(manifest),
            },
            BlockSourceInput {
                block_kind: BLOCK_TENSOR_DATA,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 1,
                unpacked_length: 1,
                data: BlockData::Reader {
                    source: &mut source,
                    offset: 0,
                    length: 1,
                },
            },
        ];
        let mut output = Cursor::new(Vec::new());
        assert_eq!(
            write_orx_from_sources(&mut blocks, &mut output),
            Err(WriteError::SourceChanged)
        );
    }

    #[test]
    fn streams_payload_larger_than_fixed_copy_buffer() {
        let manifest = b"m";
        let payload: Vec<u8> = (0_u32..70_123).map(|value| (value % 251) as u8).collect();
        let mut source_bytes = Vec::with_capacity(payload.len() + 2);
        source_bytes.push(0xEE);
        source_bytes.extend_from_slice(&payload);
        source_bytes.push(0xFF);
        let mut source = Cursor::new(source_bytes);
        let mut blocks = [
            BlockSourceInput {
                block_kind: BLOCK_MANIFEST,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 8,
                unpacked_length: 1,
                data: BlockData::Borrowed(manifest),
            },
            BlockSourceInput {
                block_kind: BLOCK_TENSOR_DATA,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 64,
                unpacked_length: payload.len() as u64,
                data: BlockData::Reader {
                    source: &mut source,
                    offset: 1,
                    length: payload.len() as u64,
                },
            },
        ];

        let planned = plan_orx_source_directory(&mut blocks).expect("plan large source");
        let mut output = Cursor::new(Vec::new());
        write_orx_from_sources(&mut blocks, &mut output).expect("stream large source");

        let parsed = Container::parse(output.get_ref()).expect("parse streamed output");
        assert_eq!(parsed.entries, planned);
        assert_eq!(parsed.block(1), Some(payload.as_slice()));
        assert_eq!(parsed.entries[1].checksum, sha256(&payload));
    }
}
