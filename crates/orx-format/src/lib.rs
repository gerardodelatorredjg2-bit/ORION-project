//! Primitivas seguras para leer contenedores ORX.
//!
//! ORX 0.0.1.1 añade lectura validada del directorio, comprobación de bloques
//! y checksum SHA-256 sin dependencias de terceros. Los datos permanecen prestados
//! desde el archivo de entrada: el parser no copia matrices de pesos.

#![forbid(unsafe_code)]

use core::fmt;

pub mod codec;
pub mod reader;
pub mod writer;

/// Magic de un contenedor ORX.
pub const MAGIC: [u8; 4] = *b"ORX\0";
/// Tamaño fijo mínimo del encabezado ORX 0.0.1.
pub const HEADER_LEN: usize = 64;
/// Tamaño mínimo de una entrada del directorio ORX 0.0.1.
pub const DIRECTORY_ENTRY_LEN: usize = 72;
/// ID del bloque manifest.
pub const BLOCK_MANIFEST: u16 = 0x0001;
/// ID del bloque que contiene pesos o tensores.
pub const BLOCK_TENSOR_DATA: u16 = 0x0002;
/// ID del bloque con la estructura serializada del tokenizador.
pub const BLOCK_TOKENIZER: u16 = 0x0003;
/// ID del bloque con el vocabulario y sus piezas.
pub const BLOCK_TOKEN_VOCAB: u16 = 0x0004;
/// ID del bloque de parámetros específicos de una arquitectura (ODC1).
pub const BLOCK_MODEL_CONFIG: u16 = 0x0006;
/// ID del codec de bytes sin transformación.
pub const CODEC_RAW: u8 = 0;
/// ID del codec ORX TERNARY5.
pub const CODEC_TERNARY5: u8 = 1;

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
    /// Longitud después de decodificar. Para TERNARY5 es el número de valores i8.
    pub unpacked_length: u64,
    /// Alineación requerida.
    pub alignment: u32,
    /// Algoritmo de checksum.
    pub checksum_kind: u16,
    /// Checksum almacenado.
    pub checksum: [u8; 32],
}

/// Límites aplicados antes de crear colecciones o procesar bloques.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseLimits {
    /// Tamaño máximo permitido del archivo.
    pub max_file_size: u64,
    /// Número máximo de entradas de directorio.
    pub max_directory_entries: u32,
    /// Tamaño máximo almacenado de un bloque individual.
    pub max_block_stored_length: u64,
    /// Tamaño máximo expandido de un bloque individual.
    pub max_block_unpacked_length: u64,
    /// Suma máxima de longitudes expandidas.
    pub max_total_unpacked_length: u64,
}

impl Default for ParseLimits {
    fn default() -> Self {
        Self {
            max_file_size: 8 * 1024 * 1024 * 1024,
            max_directory_entries: 65_536,
            max_block_stored_length: 64 * 1024 * 1024,
            max_block_unpacked_length: 320 * 1024 * 1024,
            max_total_unpacked_length: 16 * 1024 * 1024 * 1024,
        }
    }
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
    /// La versión del formato no está soportada.
    UnsupportedFormatVersion,
    /// La tabla de directorio tiene una entrada demasiado pequeña.
    InvalidDirectoryEntrySize,
    /// El rango de la tabla no cabe en el archivo.
    DirectoryOutOfBounds,
    /// Un bloque no cabe en el archivo o se solapa con metadatos.
    BlockOutOfBounds,
    /// Dos bloques se solapan.
    OverlappingBlocks,
    /// La alineación no es una potencia de dos o no se respeta.
    InvalidAlignment,
    /// Algoritmo de checksum no soportado por esta revisión.
    UnsupportedChecksum,
    /// El checksum no coincide con los datos.
    ChecksumMismatch,
    /// La longitud real no coincide con la longitud declarada.
    FileLengthMismatch,
    /// La revisión mayor del formato no es compatible.
    UnsupportedMajorVersion,
    /// Se excedió un límite configurado.
    LimitExceeded,
    /// No se pudo reservar memoria para el directorio.
    AllocationFailed,
    /// El codec del bloque no está soportado.
    UnsupportedCodec,
    /// Las longitudes almacenada y expandida no concuerdan con el codec.
    InvalidBlockLength,
    /// Falta el bloque manifest obligatorio.
    MissingManifest,
    /// Hay más de un bloque manifest.
    DuplicateManifest,
    /// Un offset no cabe en el tamaño direccionable de esta plataforma.
    AddressSpaceExceeded,
    /// Error de lectura o posicionamiento del origen.
    IoError,
    /// El buffer del llamador no tiene el tamaño exacto del bloque.
    BufferLengthMismatch,
    /// El índice solicitado no existe en el directorio.
    BlockIndexOutOfBounds,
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
        if header.version.minor != 0 || header.version.patch > 1 {
            return Err(ParseError::UnsupportedFormatVersion);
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
        let length =
            u64::from(self.directory_count).checked_mul(u64::from(self.directory_entry_size))?;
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

        if entry.flags != 0 {
            return Err(ParseError::UnsupportedFlags);
        }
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

/// Contenedor ORX validado. Los bytes de los bloques se prestan del archivo original.
#[derive(Debug)]
pub struct Container<'a> {
    /// Encabezado validado.
    pub header: Header,
    /// Entradas del directorio en el orden original del archivo.
    pub entries: Vec<DirectoryEntry>,
    bytes: &'a [u8],
}

impl<'a> Container<'a> {
    /// Analiza un contenedor con los límites predeterminados.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ParseError> {
        Self::parse_with_limits(bytes, ParseLimits::default())
    }

    /// Analiza y valida el contenedor sin copiar los datos de los bloques.
    pub fn parse_with_limits(bytes: &'a [u8], limits: ParseLimits) -> Result<Self, ParseError> {
        let actual_len =
            u64::try_from(bytes.len()).map_err(|_| ParseError::AddressSpaceExceeded)?;
        if actual_len > limits.max_file_size {
            return Err(ParseError::LimitExceeded);
        }

        let header = Header::parse(bytes)?;
        header.validate_container_len(actual_len)?;

        if header.directory_count > limits.max_directory_entries {
            return Err(ParseError::LimitExceeded);
        }
        if header.directory_count == 0 {
            return Err(ParseError::MissingManifest);
        }

        let directory_offset = usize::try_from(header.directory_offset)
            .map_err(|_| ParseError::AddressSpaceExceeded)?;
        let entry_size = usize::try_from(header.directory_entry_size)
            .map_err(|_| ParseError::AddressSpaceExceeded)?;
        let count = usize::try_from(header.directory_count)
            .map_err(|_| ParseError::AddressSpaceExceeded)?;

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

        for index in 0..count {
            let relative = index
                .checked_mul(entry_size)
                .ok_or(ParseError::DirectoryOutOfBounds)?;
            let start = directory_offset
                .checked_add(relative)
                .ok_or(ParseError::DirectoryOutOfBounds)?;
            let end = start
                .checked_add(entry_size)
                .ok_or(ParseError::DirectoryOutOfBounds)?;
            let entry_bytes = bytes
                .get(start..end)
                .ok_or(ParseError::DirectoryOutOfBounds)?;
            let entry = DirectoryEntry::parse(entry_bytes, &header)?;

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
                    let value_count = usize::try_from(entry.unpacked_length)
                        .map_err(|_| ParseError::AddressSpaceExceeded)?;
                    let expected = codec::ternary5_encoded_len(value_count)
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

            if entry.checksum_kind == 1 {
                let block_start =
                    usize::try_from(entry.offset).map_err(|_| ParseError::AddressSpaceExceeded)?;
                let block_len = usize::try_from(entry.stored_length)
                    .map_err(|_| ParseError::AddressSpaceExceeded)?;
                let block_end = block_start
                    .checked_add(block_len)
                    .ok_or(ParseError::BlockOutOfBounds)?;
                let block = bytes
                    .get(block_start..block_end)
                    .ok_or(ParseError::BlockOutOfBounds)?;
                if sha256(block) != entry.checksum {
                    return Err(ParseError::ChecksumMismatch);
                }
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
            header,
            entries,
            bytes,
        })
    }

    /// Devuelve los bytes almacenados del bloque en el índice del directorio.
    ///
    /// El slice apunta al archivo original y no realiza ninguna asignación.
    pub fn block(&self, index: usize) -> Option<&'a [u8]> {
        let entry = self.entries.get(index)?;
        let start = usize::try_from(entry.offset).ok()?;
        let length = usize::try_from(entry.stored_length).ok()?;
        let end = start.checked_add(length)?;
        self.bytes.get(start..end)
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

/// Calcula SHA-256 sin asignar memoria y sin dependencias externas.
pub fn sha256(input: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut state = [
        0x6a09e667_u32,
        0xbb67ae85,
        0x3c6ef372,
        0xa54ff53a,
        0x510e527f,
        0x9b05688c,
        0x1f83d9ab,
        0x5be0cd19,
    ];

    for chunk in input.chunks_exact(64) {
        sha256_compress(&mut state, chunk, &K);
    }

    let remainder = input.chunks_exact(64).remainder();
    let mut tail = [0_u8; 128];
    tail[..remainder.len()].copy_from_slice(remainder);
    tail[remainder.len()] = 0x80;
    let padded_len = if remainder.len() < 56 { 64 } else { 128 };
    let bit_len = u64::try_from(input.len())
        .unwrap_or(u64::MAX)
        .wrapping_mul(8);
    tail[padded_len - 8..padded_len].copy_from_slice(&bit_len.to_be_bytes());

    sha256_compress(&mut state, &tail[..64], &K);
    if padded_len == 128 {
        sha256_compress(&mut state, &tail[64..128], &K);
    }

    let mut digest = [0_u8; 32];
    for (index, word) in state.iter().enumerate() {
        digest[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

fn sha256_compress(state: &mut [u32; 8], block: &[u8], k: &[u32; 64]) {
    let mut words = [0_u32; 64];
    for (index, word) in words.iter_mut().take(16).enumerate() {
        let offset = index * 4;
        *word = u32::from_be_bytes([
            block[offset],
            block[offset + 1],
            block[offset + 2],
            block[offset + 3],
        ]);
    }
    for index in 16..64 {
        let x = words[index - 15];
        let y = words[index - 2];
        let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
        let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
        words[index] = words[index - 16]
            .wrapping_add(s0)
            .wrapping_add(words[index - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for index in 0..64 {
        let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let choose = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(sum1)
            .wrapping_add(choose)
            .wrapping_add(k[index])
            .wrapping_add(words[index]);
        let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let majority = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = sum0.wrapping_add(majority);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_header_bytes(file_size: u64, directory_offset: u64, count: u32) -> [u8; HEADER_LEN] {
        let mut bytes = [0_u8; HEADER_LEN];
        bytes[0..4].copy_from_slice(&MAGIC);
        bytes[4..6].copy_from_slice(&0_u16.to_le_bytes());
        bytes[6..8].copy_from_slice(&0_u16.to_le_bytes());
        bytes[8..10].copy_from_slice(&1_u16.to_le_bytes());
        bytes[10..12].copy_from_slice(&(HEADER_LEN as u16).to_le_bytes());
        bytes[16..24].copy_from_slice(&directory_offset.to_le_bytes());
        bytes[24..28].copy_from_slice(&count.to_le_bytes());
        let entry_size = if count == 0 {
            0
        } else {
            DIRECTORY_ENTRY_LEN as u32
        };
        bytes[28..32].copy_from_slice(&entry_size.to_le_bytes());
        bytes[32..40].copy_from_slice(&file_size.to_le_bytes());
        bytes
    }

    struct EntrySpec {
        offset: u64,
        stored_length: u64,
        unpacked_length: u64,
        block_kind: u16,
        codec: u8,
        quantization: u8,
        alignment: u32,
        checksum: Option<[u8; 32]>,
    }

    fn write_entry(bytes: &mut [u8], spec: EntrySpec) {
        bytes[0..2].copy_from_slice(&spec.block_kind.to_le_bytes());
        bytes[2] = spec.codec;
        bytes[3] = spec.quantization;
        bytes[8..16].copy_from_slice(&spec.offset.to_le_bytes());
        bytes[16..24].copy_from_slice(&spec.stored_length.to_le_bytes());
        bytes[24..32].copy_from_slice(&spec.unpacked_length.to_le_bytes());
        bytes[32..36].copy_from_slice(&spec.alignment.to_le_bytes());
        if let Some(value) = spec.checksum {
            bytes[36..38].copy_from_slice(&1_u16.to_le_bytes());
            bytes[40..72].copy_from_slice(&value);
        }
    }

    fn minimal_orx() -> Vec<u8> {
        let mut bytes = vec![0_u8; 144];
        let header = sample_header_bytes(144, 72, 1);
        bytes[..HEADER_LEN].copy_from_slice(&header);
        bytes[64..67].copy_from_slice(b"abc");
        write_entry(
            &mut bytes[72..144],
            EntrySpec {
                offset: 64,
                stored_length: 3,
                unpacked_length: 3,
                block_kind: BLOCK_MANIFEST,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 1,
                checksum: Some(sha256(b"abc")),
            },
        );
        bytes
    }

    #[test]
    fn parses_minimal_header() {
        let bytes = sample_header_bytes(64, 0, 0);
        let header = Header::parse(&bytes).expect("valid header");
        assert_eq!(header.version.patch, 1);
        assert_eq!(header.file_size, 64);
        assert_eq!(header.validate_container_len(64), Ok(()));
    }

    #[test]
    fn rejects_wrong_magic() {
        let mut bytes = sample_header_bytes(64, 0, 0);
        bytes[0] = b'X';
        assert_eq!(Header::parse(&bytes), Err(ParseError::InvalidMagic));
    }

    #[test]
    fn rejects_nonzero_reserved_bytes() {
        let mut bytes = sample_header_bytes(64, 0, 0);
        bytes[63] = 1;
        assert_eq!(Header::parse(&bytes), Err(ParseError::NonZeroReserved));
    }

    #[test]
    fn rejects_truncated_header() {
        assert_eq!(Header::parse(&[0_u8; 12]), Err(ParseError::Truncated));
    }

    #[test]
    fn rejects_declared_length_mismatch() {
        let bytes = sample_header_bytes(64, 0, 0);
        let header = Header::parse(&bytes).expect("valid header");
        assert_eq!(
            header.validate_container_len(65),
            Err(ParseError::FileLengthMismatch)
        );
    }

    #[test]
    fn rejects_unsupported_flags() {
        let mut bytes = sample_header_bytes(64, 0, 0);
        bytes[12] = 1;
        assert_eq!(Header::parse(&bytes), Err(ParseError::UnsupportedFlags));
    }

    #[test]
    fn parses_complete_container_and_borrows_block() {
        let bytes = minimal_orx();
        let container = Container::parse(&bytes).expect("valid ORX container");
        assert_eq!(container.entries.len(), 1);
        assert_eq!(container.entries[0].block_kind, BLOCK_MANIFEST);
        assert_eq!(container.block(0), Some(&b"abc"[..]));
    }

    #[test]
    fn rejects_manifest_checksum_mismatch() {
        let mut bytes = minimal_orx();
        bytes[64] = b'x';
        assert_eq!(
            Container::parse(&bytes).err(),
            Some(ParseError::ChecksumMismatch)
        );
    }

    #[test]
    fn rejects_missing_manifest() {
        let mut bytes = minimal_orx();
        bytes[72..74].copy_from_slice(&BLOCK_TENSOR_DATA.to_le_bytes());
        assert_eq!(
            Container::parse(&bytes).err(),
            Some(ParseError::MissingManifest)
        );
    }

    #[test]
    fn rejects_directory_limit_before_allocating_entries() {
        let bytes = minimal_orx();
        let limits = ParseLimits {
            max_directory_entries: 0,
            ..ParseLimits::default()
        };
        assert_eq!(
            Container::parse_with_limits(&bytes, limits).err(),
            Some(ParseError::LimitExceeded)
        );
    }

    fn two_block_orx() -> Vec<u8> {
        let mut bytes = vec![0_u8; 216];
        let header = sample_header_bytes(216, 72, 2);
        bytes[..HEADER_LEN].copy_from_slice(&header);
        bytes[64] = b'M';
        let weights = [-1_i8, 0, 1, 0, 0];
        let mut encoded = [0_u8; 1];
        codec::encode_ternary5(&weights, &mut encoded).expect("encode weights");
        bytes[65] = encoded[0];

        write_entry(
            &mut bytes[72..144],
            EntrySpec {
                offset: 64,
                stored_length: 1,
                unpacked_length: 1,
                block_kind: BLOCK_MANIFEST,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 1,
                checksum: Some(sha256(b"M")),
            },
        );
        write_entry(
            &mut bytes[144..216],
            EntrySpec {
                offset: 65,
                stored_length: 1,
                unpacked_length: 5,
                block_kind: BLOCK_TENSOR_DATA,
                codec: CODEC_TERNARY5,
                quantization: 1,
                alignment: 1,
                checksum: None,
            },
        );
        bytes
    }

    #[test]
    fn parses_ternary_tensor_block_without_copying_it() {
        let bytes = two_block_orx();
        let container = Container::parse(&bytes).expect("valid ORX container");
        let packed = container.block(1).expect("tensor block");
        let mut decoded = [0_i8; 5];

        codec::decode_ternary5(packed, 5, &mut decoded).expect("decode weights");
        assert_eq!(decoded, [-1, 0, 1, 0, 0]);
    }

    #[test]
    fn rejects_overlapping_blocks() {
        let mut bytes = two_block_orx();
        // Move the tensor block onto the manifest block.
        bytes[144 + 8..144 + 16].copy_from_slice(&64_u64.to_le_bytes());
        assert_eq!(
            Container::parse(&bytes).err(),
            Some(ParseError::OverlappingBlocks)
        );
    }

    #[test]
    fn rejects_unknown_codec() {
        let mut bytes = two_block_orx();
        bytes[144 + 2] = 9;
        assert_eq!(
            Container::parse(&bytes).err(),
            Some(ParseError::UnsupportedCodec)
        );
    }

    #[test]
    fn sha256_matches_standard_abc_vector() {
        let digest = sha256(b"abc");
        let expected = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(digest, expected);
    }
}
