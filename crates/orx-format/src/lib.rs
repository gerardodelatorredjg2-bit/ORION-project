//! Primitivas iniciales, sin dependencias externas, para validar contenedores ORX.
//!
//! Este crate todavía no decodifica tensores ni ejecuta modelos. La implementación
//! sigue el borrador specifications/ORX-0.0.1.md.

#![forbid(unsafe_code)]

use core::fmt;

/// Magic de un contenedor ORX.
pub const MAGIC: [u8; 4] = *b"ORX\0";
/// Tamaño fijo mínimo del encabezado ORX 0.0.1.
pub const HEADER_LEN: usize = 64;
/// Tamaño mínimo de una entrada del directorio ORX 0.0.1.
pub const DIRECTORY_ENTRY_LEN: usize = 72;

/// Versión del formato del contenedor, no la versión del proyecto ORION.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatVersion {
    /// Versión mayor.
    pub major: u16,
    /// Versión menor.
    pub minor: u16,
    /// Revisión del formato.
    pub patch: u16,
}

/// Encabezado ORX validado estructuralmente.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    /// Versión del contenedor.
    pub version: FormatVersion,
    /// Tamaño declarado del encabezado.
    pub header_size: u16,
    /// Flags del contenedor.
    pub flags: u32,
    /// Offset de la tabla de bloques.
    pub directory_offset: u64,
    /// Número de entradas del directorio.
    pub directory_count: u32,
    /// Tamaño de cada entrada.
    pub directory_entry_size: u32,
    /// Tamaño total declarado del archivo.
    pub file_size: u64,
}

/// Entrada del directorio validada contra el encabezado.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectoryEntry {
    /// Tipo de bloque.
    pub block_kind: u16,
    /// Codec de almacenamiento.
    pub codec: u8,
    /// Identificador de cuantización.
    pub quantization: u8,
    /// Flags de bloque.
    pub flags: u32,
    /// Offset de los datos.
    pub offset: u64,
    /// Longitud almacenada.
    pub stored_length: u64,
    /// Longitud después de decodificar.
    pub unpacked_length: u64,
    /// Alineación requerida.
    pub alignment: u32,
    /// Algoritmo de checksum.
    pub checksum_kind: u16,
    /// Checksum almacenado.
    pub checksum: [u8; 32],
}

/// Errores estructurales del contenedor ORX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseError {
    /// No hay bytes suficientes para el campo requerido.
    Truncated,
    /// El magic no es ORX\0.
    InvalidMagic,
    /// El encabezado es menor que el mínimo.
    InvalidHeaderSize,
    /// Un campo reservado no es cero.
    NonZeroReserved,
    /// Los flags no están definidos en esta revisión.
    UnsupportedFlags,
    /// La tabla de directorio tiene una entrada demasiado pequeña.
    InvalidDirectoryEntrySize,
    /// El rango de la tabla no cabe en el archivo.
    DirectoryOutOfBounds,
    /// Un bloque no cabe en el archivo o se solapa con metadatos.
    BlockOutOfBounds,
    /// La alineación no es una potencia de dos o no se respeta.
    InvalidAlignment,
    /// Algoritmo de checksum no soportado por esta revisión.
    UnsupportedChecksum,
    /// La longitud real no coincide con la longitud declarada.
    FileLengthMismatch,
    /// La revisión mayor del formato no es compatible.
    UnsupportedMajorVersion,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ParseError {}

impl Header {
    /// Lee y valida los 64 bytes iniciales del encabezado.
    ///
    /// No reserva memoria y no lee datos fuera del slice recibido.
    pub fn parse(bytes: &[u8]) -> Result<Self, ParseError> {
        if bytes.len() < HEADER_LEN {
            return Err(ParseError::Truncated);
        }
        if bytes[0..4] != MAGIC {
            return Err(ParseError::InvalidMagic);
        }
        if bytes[40..64].iter().any(|byte| *byte != 0) {
            return Err(ParseError::NonZeroReserved);
        }

        let header = Self {
            version: FormatVersion {
                major: read_u16(bytes, 4),
                minor: read_u16(bytes, 6),
                patch: read_u16(bytes, 8),
            },
            header_size: read_u16(bytes, 10),
            flags: read_u32(bytes, 12),
            directory_offset: read_u64(bytes, 16),
            directory_count: read_u32(bytes, 24),
            directory_entry_size: read_u32(bytes, 28),
            file_size: read_u64(bytes, 32),
        };

        if header.version.major != 0 {
            return Err(ParseError::UnsupportedMajorVersion);
        }
        if header.flags != 0 {
            return Err(ParseError::UnsupportedFlags);
        }
        if usize::from(header.header_size) < HEADER_LEN
            || u64::from(header.header_size) > header.file_size
        {
            return Err(ParseError::InvalidHeaderSize);
        }

        if header.directory_count == 0 {
            if header.directory_offset != 0 || header.directory_entry_size != 0 {
                return Err(ParseError::DirectoryOutOfBounds);
            }
        } else {
            if header.directory_entry_size < DIRECTORY_ENTRY_LEN as u32 {
                return Err(ParseError::InvalidDirectoryEntrySize);
            }
            if header.directory_offset < u64::from(header.header_size)
                || header.directory_offset % 8 != 0
            {
                return Err(ParseError::DirectoryOutOfBounds);
            }

            let directory_bytes = u64::from(header.directory_count)
                .checked_mul(u64::from(header.directory_entry_size))
                .ok_or(ParseError::DirectoryOutOfBounds)?;
            let directory_end = header
                .directory_offset
                .checked_add(directory_bytes)
                .ok_or(ParseError::DirectoryOutOfBounds)?;
            if directory_end > header.file_size {
                return Err(ParseError::DirectoryOutOfBounds);
            }
        }

        Ok(header)
    }

    /// Comprueba que el tamaño real del contenedor coincide con el declarado.
    pub fn validate_container_len(&self, actual_len: u64) -> Result<(), ParseError> {
        if actual_len == self.file_size {
            Ok(())
        } else {
            Err(ParseError::FileLengthMismatch)
        }
    }

    fn directory_range(&self) -> Option<(u64, u64)> {
        if self.directory_count == 0 {
            return None;
        }
        let length = u64::from(self.directory_count)
            .checked_mul(u64::from(self.directory_entry_size))?;
        let end = self.directory_offset.checked_add(length)?;
        Some((self.directory_offset, end))
    }
}

impl DirectoryEntry {
    /// Lee una entrada de directorio y comprueba sus límites y alineación.
    pub fn parse(bytes: &[u8], header: &Header) -> Result<Self, ParseError> {
        if bytes.len() < DIRECTORY_ENTRY_LEN {
            return Err(ParseError::Truncated);
        }
        if read_u16(bytes, 38) != 0 {
            return Err(ParseError::NonZeroReserved);
        }

        let mut checksum = [0_u8; 32];
        checksum.copy_from_slice(&bytes[40..72]);

        let entry = Self {
            block_kind: read_u16(bytes, 0),
            codec: bytes[2],
            quantization: bytes[3],
            flags: read_u32(bytes, 4),
            offset: read_u64(bytes, 8),
            stored_length: read_u64(bytes, 16),
            unpacked_length: read_u64(bytes, 24),
            alignment: read_u32(bytes, 32),
            checksum_kind: read_u16(bytes, 36),
            checksum,
        };

        if entry.alignment == 0
            || !entry.alignment.is_power_of_two()
            || entry.offset % u64::from(entry.alignment) != 0
        {
            return Err(ParseError::InvalidAlignment);
        }
        if entry.checksum_kind > 1 {
            return Err(ParseError::UnsupportedChecksum);
        }
        if entry.checksum_kind == 0 && entry.checksum.iter().any(|byte| *byte != 0) {
            return Err(ParseError::NonZeroReserved);
        }

        let end = entry
            .offset
            .checked_add(entry.stored_length)
            .ok_or(ParseError::BlockOutOfBounds)?;
        if entry.offset < u64::from(header.header_size) || end > header.file_size {
            return Err(ParseError::BlockOutOfBounds);
        }

        if let Some((directory_start, directory_end)) = header.directory_range() {
            if entry.offset < directory_end && end > directory_start {
                return Err(ParseError::BlockOutOfBounds);
            }
        }

        Ok(entry)
    }
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_header_bytes() -> [u8; HEADER_LEN] {
        let mut bytes = [0_u8; HEADER_LEN];
        bytes[0..4].copy_from_slice(&MAGIC);
        bytes[4..6].copy_from_slice(&0_u16.to_le_bytes());
        bytes[6..8].copy_from_slice(&0_u16.to_le_bytes());
        bytes[8..10].copy_from_slice(&1_u16.to_le_bytes());
        bytes[10..12].copy_from_slice(&(HEADER_LEN as u16).to_le_bytes());
        bytes[16..24].copy_from_slice(&0_u64.to_le_bytes());
        bytes[24..28].copy_from_slice(&0_u32.to_le_bytes());
        bytes[28..32].copy_from_slice(&0_u32.to_le_bytes());
        bytes[32..40].copy_from_slice(&64_u64.to_le_bytes());
        bytes
    }

    #[test]
    fn parses_minimal_header() {
        let bytes = sample_header_bytes();
        let header = Header::parse(&bytes).expect("valid header");
        assert_eq!(header.version.patch, 1);
        assert_eq!(header.file_size, 64);
        assert_eq!(header.validate_container_len(64), Ok(()));
    }

    #[test]
    fn rejects_wrong_magic() {
        let mut bytes = sample_header_bytes();
        bytes[0] = b'X';
        assert_eq!(Header::parse(&bytes), Err(ParseError::InvalidMagic));
    }

    #[test]
    fn rejects_nonzero_reserved_bytes() {
        let mut bytes = sample_header_bytes();
        bytes[63] = 1;
        assert_eq!(Header::parse(&bytes), Err(ParseError::NonZeroReserved));
    }

    #[test]
    fn rejects_truncated_header() {
        assert_eq!(Header::parse(&[0_u8; 12]), Err(ParseError::Truncated));
    }

    #[test]
    fn rejects_declared_length_mismatch() {
        let bytes = sample_header_bytes();
        let header = Header::parse(&bytes).expect("valid header");
        assert_eq!(
            header.validate_container_len(65),
            Err(ParseError::FileLengthMismatch)
        );
    }

    #[test]
    fn rejects_unsupported_flags() {
        let mut bytes = sample_header_bytes();
        bytes[12] = 1;
        assert_eq!(Header::parse(&bytes), Err(ParseError::UnsupportedFlags));
    }
}
