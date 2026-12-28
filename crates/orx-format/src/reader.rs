//! Lector ORX basado en Read + Seek.
//!
//! Abre un archivo leyendo solo el encabezado y el directorio. Cada bloque se
//! recupera después en un buffer proporcionado por el llamador; esto evita tener
//! que cargar el archivo completo en RAM.

#![forbid(unsafe_code)]

use std::io::{Read, Seek, SeekFrom};

use crate::{
    codec, sha256, DirectoryEntry, Header, ParseError, ParseLimits, BLOCK_MANIFEST,
    BLOCK_TENSOR_DATA, CODEC_RAW, CODEC_TERNARY5, DIRECTORY_ENTRY_LEN, HEADER_LEN,
};

/// Lector de un contenedor ORX que mantiene el origen abierto.
#[derive(Debug)]
pub struct OrxReader<R> {
    source: R,
    header: Header,
    entries: Vec<DirectoryEntry>,
}

/// Errores de lectura se convierten a errores ORX estables.
fn map_io_error(error: std::io::Error) -> ParseError {
    if error.kind() == std::io::ErrorKind::UnexpectedEof {
        ParseError::Truncated
    } else {
        ParseError::IoError
    }
}

impl<R: Read + Seek> OrxReader<R> {
    /// Abre un contenedor, lee su directorio y valida límites y solapamientos.
    ///
    /// Los checksums de los bloques se verifican de forma diferida cuando se
    /// lee cada bloque mediante read_block_into.
    pub fn open(mut source: R) -> Result<Self, ParseError> {
        Self::open_with_limits(source, ParseLimits::default())
    }

    /// Abre un contenedor aplicando límites definidos por la aplicación.
    pub fn open_with_limits(
        mut source: R,
        limits: ParseLimits,
    ) -> Result<Self, ParseError> {
        let actual_len = source.seek(SeekFrom::End(0)).map_err(map_io_error)?;
        if actual_len > limits.max_file_size {
            return Err(ParseError::LimitExceeded);
        }
        source.seek(SeekFrom::Start(0)).map_err(map_io_error)?;

        let mut header_bytes = [0_u8; HEADER_LEN];
        source.read_exact(&mut header_bytes).map_err(map_io_error)?;
        let header = Header::parse(&header_bytes)?;
        header.validate_container_len(actual_len)?;

        if header.directory_count > limits.max_directory_entries {
            return Err(ParseError::LimitExceeded);
        }
        if header.directory_count == 0 {
            return Err(ParseError::MissingManifest);
        }

        source
            .seek(SeekFrom::Start(header.directory_offset))
            .map_err(map_io_error)?;

        let count = usize::try_from(header.directory_count)
            .map_err(|_| ParseError::AddressSpaceExceeded)?;
        let entry_size = usize::try_from(header.directory_entry_size)
            .map_err(|_| ParseError::AddressSpaceExceeded)?;
        let extension_len = entry_size
            .checked_sub(DIRECTORY_ENTRY_LEN)
            .ok_or(ParseError::InvalidDirectoryEntrySize)?;

        let mut entries = Vec::new();
        entries
            .try_reserve_exact(count)
            .map_err(|_| ParseError::AllocationFailed)?;
        let mut ranges = Vec::new();
        ranges
            .try_reserve_exact(count)
            .map_err(|_| ParseError::AllocationFailed)?;

        let mut manifest_count = 0_u8;
        let mut total_unpacked = 0_u64;

        for _ in 0..count {
            let mut entry_bytes = [0_u8; DIRECTORY_ENTRY_LEN];
            source.read_exact(&mut entry_bytes).map_err(map_io_error)?;
            let entry = DirectoryEntry::parse(&entry_bytes, &header)?;

            if extension_len > 0 {
                let extension = i64::try_from(extension_len)
                    .map_err(|_| ParseError::AddressSpaceExceeded)?;
                source
                    .seek(SeekFrom::Current(extension))
                    .map_err(map_io_error)?;
            }

            if entry.stored_length == 0 || entry.unpacked_length == 0 {
                return Err(ParseError::InvalidBlockLength);
            }
            if entry.stored_length > limits.max_block_stored_length
                || entry.unpacked_length > limits.max_block_unpacked_length
            {
                return Err(ParseError::LimitExceeded);
            }

            match entry.codec {
                CODEC_RAW => {
                    if entry.stored_length != entry.unpacked_length {
                        return Err(ParseError::InvalidBlockLength);
                    }
                }
                CODEC_TERNARY5 => {
                    if entry.block_kind != BLOCK_TENSOR_DATA || entry.quantization != 1 {
                        return Err(ParseError::UnsupportedCodec);
                    }
                    let values = usize::try_from(entry.unpacked_length)
                        .map_err(|_| ParseError::AddressSpaceExceeded)?;
                    let expected = codec::ternary5_encoded_len(values)
                        .ok_or(ParseError::InvalidBlockLength)?;
                    if u64::try_from(expected).map_err(|_| ParseError::AddressSpaceExceeded)?
                        != entry.stored_length
                    {
                        return Err(ParseError::InvalidBlockLength);
                    }
                }
                _ => return Err(ParseError::UnsupportedCodec),
            }

            total_unpacked = total_unpacked
                .checked_add(entry.unpacked_length)
                .ok_or(ParseError::LimitExceeded)?;
            if total_unpacked > limits.max_total_unpacked_length {
                return Err(ParseError::LimitExceeded);
            }

            if entry.block_kind == BLOCK_MANIFEST {
                manifest_count = manifest_count.saturating_add(1);
            }

            let block_end = entry
                .offset
                .checked_add(entry.stored_length)
                .ok_or(ParseError::BlockOutOfBounds)?;
            ranges.push((entry.offset, block_end));
            entries.push(entry);
        }

        if manifest_count == 0 {
            return Err(ParseError::MissingManifest);
        }
        if manifest_count > 1 {
            return Err(ParseError::DuplicateManifest);
        }

        ranges.sort_unstable_by_key(|range| range.0);
        for pair in ranges.windows(2) {
            if pair[1].0 < pair[0].1 {
                return Err(ParseError::OverlappingBlocks);
            }
        }

        Ok(Self {
            source,
            header,
            entries,
        })
    }

    /// Encabezado validado del modelo.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Entradas del directorio en el orden original del archivo.
    pub fn entries(&self) -> &[DirectoryEntry] {
        &self.entries
    }

    /// Lee un bloque completo en un buffer reutilizable del llamador.
    ///
    /// El tamaño del buffer debe coincidir exactamente con stored_length.
    /// Si hay SHA-256, se verifica después de leer los bytes.
    pub fn read_block_into(
        &mut self,
        index: usize,
        output: &mut [u8],
    ) -> Result<(), ParseError> {
        let entry = self
            .entries
            .get(index)
            .copied()
            .ok_or(ParseError::BlockIndexOutOfBounds)?;
        let expected_len =
            usize::try_from(entry.stored_length).map_err(|_| ParseError::AddressSpaceExceeded)?;
        if output.len() != expected_len {
            return Err(ParseError::BufferLengthMismatch);
        }

        self.source
            .seek(SeekFrom::Start(entry.offset))
            .map_err(map_io_error)?;
        self.source.read_exact(output).map_err(map_io_error)?;

        if entry.checksum_kind == 1 && sha256(output) != entry.checksum {
            return Err(ParseError::ChecksumMismatch);
        }

        Ok(())
    }

    /// Devuelve el lector original para operaciones de archivo adicionales.
    pub fn into_inner(self) -> R {
        self.source
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{sha256, BLOCK_MANIFEST, CODEC_RAW, MAGIC};
    use std::io::Cursor;

    fn sample_file() -> Vec<u8> {
        let mut bytes = vec![0_u8; 144];
        bytes[0..4].copy_from_slice(&MAGIC);
        bytes[4..6].copy_from_slice(&0_u16.to_le_bytes());
        bytes[6..8].copy_from_slice(&0_u16.to_le_bytes());
        bytes[8..10].copy_from_slice(&1_u16.to_le_bytes());
        bytes[10..12].copy_from_slice(&(HEADER_LEN as u16).to_le_bytes());
        bytes[16..24].copy_from_slice(&72_u64.to_le_bytes());
        bytes[24..28].copy_from_slice(&1_u32.to_le_bytes());
        bytes[28..32].copy_from_slice(&(DIRECTORY_ENTRY_LEN as u32).to_le_bytes());
        bytes[32..40].copy_from_slice(&144_u64.to_le_bytes());
        bytes[64..67].copy_from_slice(b"abc");

        bytes[72..74].copy_from_slice(&BLOCK_MANIFEST.to_le_bytes());
        bytes[74] = CODEC_RAW;
        bytes[80..88].copy_from_slice(&64_u64.to_le_bytes());
        bytes[88..96].copy_from_slice(&3_u64.to_le_bytes());
        bytes[96..104].copy_from_slice(&3_u64.to_le_bytes());
        bytes[104..108].copy_from_slice(&1_u32.to_le_bytes());
        bytes[108..110].copy_from_slice(&1_u16.to_le_bytes());
        bytes[112..144].copy_from_slice(&sha256(b"abc"));
        bytes
    }

    #[test]
    fn opens_file_and_reads_one_block() {
        let reader = OrxReader::open(Cursor::new(sample_file())).expect("open ORX");
        let mut reader = reader;
        let mut block = [0_u8; 3];

        reader.read_block_into(0, &mut block).expect("read block");
        assert_eq!(&block, b"abc");
        assert_eq!(reader.entries().len(), 1);
    }

    #[test]
    fn verifies_checksum_when_block_is_read() {
        let mut bytes = sample_file();
        bytes[64] = b'x';
        let mut reader = OrxReader::open(Cursor::new(bytes)).expect("open metadata");
        let mut block = [0_u8; 3];

        assert_eq!(
            reader.read_block_into(0, &mut block),
            Err(ParseError::ChecksumMismatch)
        );
    }

    #[test]
    fn rejects_wrong_output_buffer_size() {
        let mut reader = OrxReader::open(Cursor::new(sample_file())).expect("open ORX");

        assert_eq!(
            reader.read_block_into(0, &mut [0_u8; 2]),
            Err(ParseError::BufferLengthMismatch)
        );
    }

    #[test]
    fn rejects_out_of_range_block_index() {
        let mut reader = OrxReader::open(Cursor::new(sample_file())).expect("open ORX");

        assert_eq!(
            reader.read_block_into(1, &mut []),
            Err(ParseError::BlockIndexOutOfBounds)
        );
    }

    #[test]
    fn applies_file_size_limit_before_reading_directory() {
        let limits = ParseLimits {
            max_file_size: 10,
            ..ParseLimits::default()
        };
        let result = OrxReader::open_with_limits(Cursor::new(sample_file()), limits);

        assert!(matches!(result, Err(ParseError::LimitExceeded)));
    }
}
