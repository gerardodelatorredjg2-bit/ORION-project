//! Inspector seguro y de memoria acotada para archivos Safetensors.
//!
//! Solo lee el encabezado JSON al construir el índice. Los datos de los
//! tensores permanecen en el archivo de origen y pueden copiarse a un destino
//! mediante un buffer fijo de 64 KiB. No ejecuta pickle ni materializa todos
//! los pesos en RAM.
//!
//! La importación es neutral respecto a la arquitectura: no asigna IDs ORION,
//! no interpreta nombres de capas y no convierte dtypes.

#![forbid(unsafe_code)]

pub mod hf_tokenizer;
pub mod mapping;
pub mod shards;

pub use hf_tokenizer::{
    import_huggingface_tokenizer_json, HfTokenizerImportError, HfTokenizerImportOptions,
};

pub use shards::{
    inspect_safetensors_shard_set, ShardFileInfo, ShardImportError, ShardIndexError, ShardSetIndex,
    ShardTensorInfo, ValidatedShardTensorMapping,
};

pub use mapping::{
    validate_tensor_mappings, MappingCopyError, MappingError, TargetDType, TensorMapping,
    TensorTransform, ValidatedTensorMapping,
};

use core::fmt;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::io::{self, Read, Seek, SeekFrom, Write};

const SAFETENSORS_PREFIX_LEN: u64 = 8;
const OFFICIAL_MAX_HEADER_BYTES: u64 = 100_000_000;
const COPY_BUFFER_BYTES: usize = 64 * 1024;

/// Límites aplicados antes de reservar memoria o aceptar metadatos externos.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImportLimits {
    /// Tamaño máximo total del archivo.
    pub max_file_bytes: u64,
    /// Tamaño máximo del encabezado JSON.
    pub max_header_bytes: u64,
    /// Número máximo de tensores.
    pub max_tensors: usize,
    /// Máximo de dimensiones por tensor.
    pub max_rank: usize,
    /// Suma máxima de bytes de payload descritos.
    pub max_total_tensor_bytes: u64,
}

impl Default for ImportLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: 8 * 1024 * 1024 * 1024,
            max_header_bytes: OFFICIAL_MAX_HEADER_BYTES,
            max_tensors: 65_536,
            max_rank: 64,
            max_total_tensor_bytes: 8 * 1024 * 1024 * 1024,
        }
    }
}

/// Errores al inspeccionar o copiar un archivo Safetensors.
#[derive(Debug)]
pub enum ImportError {
    /// Error del sistema de archivos o del flujo de entrada/salida.
    Io(io::Error),
    /// El archivo no contiene ni siquiera el prefijo de longitud.
    FileTooSmall,
    /// El tamaño total supera el límite de importación.
    FileTooLarge,
    /// El tamaño del encabezado supera el límite configurado o el límite del formato.
    HeaderTooLarge,
    /// El encabezado declarado no cabe en el archivo.
    TruncatedHeader,
    /// El encabezado no es JSON válido o no cumple el esquema Safetensors.
    InvalidHeader,
    /// El número de tensores supera el límite configurado.
    TooManyTensors,
    /// El rango de una forma supera el límite configurado.
    RankTooLarge,
    /// El dtype no es conocido por esta versión del importador.
    UnsupportedDType,
    /// El producto de dimensiones o el tamaño en bytes desborda.
    SizeOverflow,
    /// El nombre de un tensor está vacío.
    InvalidTensorName,
    /// Los offsets están fuera de orden, tienen huecos o se solapan.
    InvalidTensorOffsets,
    /// Los bytes del tensor no coinciden con su forma y dtype.
    TensorByteLengthMismatch,
    /// Los datos declarados no cubren exactamente el payload del archivo.
    PayloadLengthMismatch,
    /// El tamaño del payload supera el límite configurado.
    PayloadTooLarge,
    /// El nombre solicitado no está presente en el índice.
    TensorNotFound,
    /// El archivo abierto para copiar no coincide en tamaño con el inspeccionado.
    SourceFileChanged,
    /// El archivo no es adecuado para una importación porque está vacío.
    EmptyArchive,
    /// No se pudo reservar memoria para el encabezado o índice.
    AllocationFailed,
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "I/O error: {error}"),
            other => write!(f, "{other:?}"),
        }
    }
}

impl std::error::Error for ImportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for ImportError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

#[derive(Debug, Deserialize)]
struct Header {
    #[serde(rename = "__metadata__")]
    metadata: Option<BTreeMap<String, String>>,
    #[serde(flatten)]
    tensors: BTreeMap<String, HeaderTensor>,
}

#[derive(Debug, Deserialize)]
struct HeaderTensor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

/// Descriptor de origen. Los offsets absolutos apuntan directamente al archivo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceTensorInfo {
    /// Nombre de origen, conservado literalmente.
    pub name: String,
    /// Nombre dtype de Safetensors (por ejemplo F32, BF16 o F8_E4M3).
    pub dtype: String,
    /// Forma row-major.
    pub shape: Vec<u64>,
    /// Elementos lógicos calculados con overflow comprobado.
    pub element_count: u64,
    /// Offset absoluto en el archivo, incluyendo prefijo y encabezado.
    pub file_offset: u64,
    /// Número de bytes de payload.
    pub byte_length: u64,
}

/// Índice validado sobre un archivo Safetensors. No contiene los datos de pesos.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeTensorIndex {
    /// Tamaño del archivo inspeccionado.
    pub file_size: u64,
    /// Tamaño del encabezado JSON, sin contar el prefijo de 8 bytes.
    pub header_size: u64,
    /// Offset absoluto donde empieza el payload.
    pub payload_offset: u64,
    /// Metadatos opcionales de origen.
    pub metadata: BTreeMap<String, String>,
    /// Tensores en orden físico de payload.
    pub tensors: Vec<SourceTensorInfo>,
}

impl SafeTensorIndex {
    /// Busca un descriptor por su nombre original.
    pub fn tensor(&self, name: &str) -> Option<&SourceTensorInfo> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    /// Devuelve el número total de bytes de datos tensoriales.
    pub fn total_tensor_bytes(&self) -> u64 {
        self.file_size.saturating_sub(self.payload_offset)
    }

    /// Copia un tensor desde el archivo inspeccionado a un destino, con RAM fija.
    ///
    /// El llamador debe proporcionar el mismo archivo abierto que inspeccionó y
    /// no debe modificarlo durante la copia. La función comprueba el tamaño
    /// total antes de leer y copia exactamente el rango validado.
    pub fn copy_tensor_to<R: Read + Seek, W: Write>(
        &self,
        source: &mut R,
        tensor_name: &str,
        destination: &mut W,
    ) -> Result<u64, ImportError> {
        let tensor = self
            .tensor(tensor_name)
            .ok_or(ImportError::TensorNotFound)?;
        let actual_size = source.seek(SeekFrom::End(0))?;
        if actual_size != self.file_size {
            return Err(ImportError::SourceFileChanged);
        }
        source.seek(SeekFrom::Start(tensor.file_offset))?;

        let mut remaining = tensor.byte_length;
        let mut buffer = [0_u8; COPY_BUFFER_BYTES];
        while remaining > 0 {
            let chunk = usize::try_from(remaining.min(COPY_BUFFER_BYTES as u64))
                .map_err(|_| ImportError::SizeOverflow)?;
            source.read_exact(&mut buffer[..chunk])?;
            destination.write_all(&buffer[..chunk])?;
            remaining -= chunk as u64;
        }
        Ok(tensor.byte_length)
    }
}

/// Inspecciona un archivo Safetensors sin leer el payload a memoria.
///
/// Lee únicamente los 8 bytes iniciales y el encabezado JSON (por defecto,
/// hasta 100 MB). Valida todos los rangos, formas, dtypes y tamaños de payload.
/// La posición del flujo se deja al final del encabezado.
pub fn inspect_safetensors<R: Read + Seek>(
    source: &mut R,
    limits: ImportLimits,
) -> Result<SafeTensorIndex, ImportError> {
    source.seek(SeekFrom::Start(0))?;
    let file_size = source.seek(SeekFrom::End(0))?;
    if file_size < SAFETENSORS_PREFIX_LEN {
        return Err(ImportError::FileTooSmall);
    }
    if file_size > limits.max_file_bytes {
        return Err(ImportError::FileTooLarge);
    }

    source.seek(SeekFrom::Start(0))?;
    let mut prefix = [0_u8; 8];
    source.read_exact(&mut prefix)?;
    let header_size = u64::from_le_bytes(prefix);
    if header_size > OFFICIAL_MAX_HEADER_BYTES || header_size > limits.max_header_bytes {
        return Err(ImportError::HeaderTooLarge);
    }
    let payload_offset = SAFETENSORS_PREFIX_LEN
        .checked_add(header_size)
        .ok_or(ImportError::SizeOverflow)?;
    if payload_offset > file_size {
        return Err(ImportError::TruncatedHeader);
    }

    let header_len = usize::try_from(header_size).map_err(|_| ImportError::SizeOverflow)?;
    let mut header_bytes = Vec::new();
    header_bytes
        .try_reserve_exact(header_len)
        .map_err(|_| ImportError::AllocationFailed)?;
    header_bytes.resize(header_len, 0);
    source.read_exact(&mut header_bytes)?;

    let header: Header =
        serde_json::from_slice(&header_bytes).map_err(|_| ImportError::InvalidHeader)?;
    if header.tensors.is_empty() {
        return Err(ImportError::EmptyArchive);
    }
    if header.tensors.len() > limits.max_tensors {
        return Err(ImportError::TooManyTensors);
    }

    let payload_bytes = file_size
        .checked_sub(payload_offset)
        .ok_or(ImportError::TruncatedHeader)?;
    if payload_bytes > limits.max_total_tensor_bytes {
        return Err(ImportError::PayloadTooLarge);
    }

    let mut tensors = Vec::new();
    tensors
        .try_reserve_exact(header.tensors.len())
        .map_err(|_| ImportError::AllocationFailed)?;

    for (name, tensor) in header.tensors {
        if name.is_empty() {
            return Err(ImportError::InvalidTensorName);
        }
        if tensor.shape.len() > limits.max_rank {
            return Err(ImportError::RankTooLarge);
        }
        let bits_per_element = dtype_bits(&tensor.dtype).ok_or(ImportError::UnsupportedDType)?;
        let element_count = tensor.shape.iter().try_fold(1_u64, |product, dimension| {
            product
                .checked_mul(*dimension)
                .ok_or(ImportError::SizeOverflow)
        })?;
        let total_bits = element_count
            .checked_mul(bits_per_element)
            .ok_or(ImportError::SizeOverflow)?;
        if total_bits % 8 != 0 {
            return Err(ImportError::TensorByteLengthMismatch);
        }
        let expected_bytes = total_bits / 8;
        let (start, end) = (tensor.data_offsets[0], tensor.data_offsets[1]);
        if end < start || end > payload_bytes {
            return Err(ImportError::InvalidTensorOffsets);
        }
        if end - start != expected_bytes {
            return Err(ImportError::TensorByteLengthMismatch);
        }
        let file_offset = payload_offset
            .checked_add(start)
            .ok_or(ImportError::SizeOverflow)?;
        tensors.push(SourceTensorInfo {
            name,
            dtype: tensor.dtype,
            shape: tensor.shape,
            element_count,
            file_offset,
            byte_length: expected_bytes,
        });
    }

    tensors.sort_by(|left, right| {
        left.file_offset
            .cmp(&right.file_offset)
            .then_with(|| left.byte_length.cmp(&right.byte_length))
            .then_with(|| left.name.cmp(&right.name))
    });

    let mut payload_cursor = 0_u64;
    for tensor in &tensors {
        let relative_start = tensor
            .file_offset
            .checked_sub(payload_offset)
            .ok_or(ImportError::InvalidTensorOffsets)?;
        if relative_start != payload_cursor {
            return Err(ImportError::InvalidTensorOffsets);
        }
        payload_cursor = payload_cursor
            .checked_add(tensor.byte_length)
            .ok_or(ImportError::SizeOverflow)?;
    }
    if payload_cursor != payload_bytes {
        return Err(ImportError::PayloadLengthMismatch);
    }

    Ok(SafeTensorIndex {
        file_size,
        header_size,
        payload_offset,
        metadata: header.metadata.unwrap_or_default(),
        tensors,
    })
}

/// Bits por elemento de los dtypes definidos por Safetensors 0.8.
///
/// Se conserva el nombre de dtype original; no se convierte ningún valor.
fn dtype_bits(dtype: &str) -> Option<u64> {
    match dtype {
        "F4" => Some(4),
        "F6_E2M3" | "F6_E3M2" => Some(6),
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" | "F8_E4M3FNUZ"
        | "F8_E5M2FNUZ" => Some(8),
        "I16" | "U16" | "F16" | "BF16" => Some(16),
        "I32" | "U32" | "F32" => Some(32),
        "I64" | "U64" | "F64" | "C64" => Some(64),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn make_file(header: &str, payload: &[u8]) -> Vec<u8> {
        let padded_len = header.len().div_ceil(8) * 8;
        let mut padded_header = header.as_bytes().to_vec();
        padded_header.resize(padded_len, b' ');
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(padded_len as u64).to_le_bytes());
        bytes.extend_from_slice(&padded_header);
        bytes.extend_from_slice(payload);
        bytes
    }

    #[test]
    fn inspects_header_only_and_copies_selected_tensor() {
        let payload: Vec<u8> = (0_u8..20).collect();
        let header = r#"{
            "__metadata__": {"format": "ORION-test"},
            "embedding": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
            "bias": {"dtype": "F16", "shape": [2], "data_offsets": [16, 20]}
        }"#;
        let bytes = make_file(header, &payload);
        let mut source = Cursor::new(bytes.clone());
        let index = inspect_safetensors(&mut source, ImportLimits::default()).expect("valid file");

        assert_eq!(index.tensors.len(), 2);
        assert_eq!(index.tensors[0].name, "embedding");
        assert_eq!(index.tensors[0].file_offset, index.payload_offset);
        assert_eq!(index.tensors[0].byte_length, 16);
        assert_eq!(index.tensors[1].name, "bias");
        assert_eq!(
            index.metadata.get("format").map(String::as_str),
            Some("ORION-test")
        );
        assert_eq!(index.total_tensor_bytes(), 20);

        let mut copied = Vec::new();
        let copied_len = index
            .copy_tensor_to(&mut source, "bias", &mut copied)
            .expect("copy tensor");
        assert_eq!(copied_len, 4);
        assert_eq!(copied, payload[16..20]);
    }

    #[test]
    fn validates_multiple_safetensors_bit_widths_and_scalar_shapes() {
        let payload = [0_u8; 5];
        let header = r#"{
            "packed": {"dtype": "F4", "shape": [2], "data_offsets": [0, 1]},
            "scalar": {"dtype": "F32", "shape": [], "data_offsets": [1, 5]}
        }"#;
        let bytes = make_file(header, &payload);
        let mut source = Cursor::new(bytes);
        let index =
            inspect_safetensors(&mut source, ImportLimits::default()).expect("valid dtypes");
        assert_eq!(index.tensors[0].name, "packed");
        assert_eq!(index.tensors[0].element_count, 2);
        assert_eq!(index.tensors[1].name, "scalar");
        assert_eq!(index.tensors[1].element_count, 1);
    }

    #[test]
    fn rejects_corrupt_headers_offsets_shapes_and_dtype() {
        let cases = [
            (
                r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
                vec![0_u8; 4],
                ImportError::TensorByteLengthMismatch,
            ),
            (
                r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}"#,
                vec![0_u8; 5],
                ImportError::InvalidTensorOffsets,
            ),
            (
                r#"{"x":{"dtype":"BF8","shape":[1],"data_offsets":[0,1]}}"#,
                vec![0_u8; 1],
                ImportError::UnsupportedDType,
            ),
            (
                r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
                vec![0_u8; 5],
                ImportError::PayloadLengthMismatch,
            ),
        ];

        for (header, payload, expected) in cases {
            let mut source = Cursor::new(make_file(header, &payload));
            let result = inspect_safetensors(&mut source, ImportLimits::default());
            assert!(matches!(
                (result, expected),
                (
                    Err(ImportError::TensorByteLengthMismatch),
                    ImportError::TensorByteLengthMismatch
                ) | (
                    Err(ImportError::InvalidTensorOffsets),
                    ImportError::InvalidTensorOffsets
                ) | (
                    Err(ImportError::UnsupportedDType),
                    ImportError::UnsupportedDType
                ) | (
                    Err(ImportError::PayloadLengthMismatch),
                    ImportError::PayloadLengthMismatch
                )
            ));
        }

        let mut invalid_json = Cursor::new(make_file("{", &[]));
        assert!(matches!(
            inspect_safetensors(&mut invalid_json, ImportLimits::default()),
            Err(ImportError::InvalidHeader)
        ));
    }

    #[test]
    fn enforces_import_limits_before_allocating_payload() {
        let header = r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let bytes = make_file(header, &[0_u8; 4]);
        let mut source = Cursor::new(bytes);

        let limits = ImportLimits {
            max_file_bytes: 8,
            ..ImportLimits::default()
        };
        assert!(matches!(
            inspect_safetensors(&mut source, limits),
            Err(ImportError::FileTooLarge)
        ));

        let mut source = Cursor::new(make_file(header, &[0_u8; 4]));
        let limits = ImportLimits {
            max_tensors: 0,
            ..ImportLimits::default()
        };
        assert!(matches!(
            inspect_safetensors(&mut source, limits),
            Err(ImportError::TooManyTensors)
        ));
    }

    #[test]
    fn copy_refuses_a_different_sized_source_file() {
        let header = r#"{"x":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
        let bytes = make_file(header, &[1, 2, 3, 4]);
        let mut source = Cursor::new(bytes);
        let index = inspect_safetensors(&mut source, ImportLimits::default()).expect("valid file");
        let mut replacement = Cursor::new(vec![0_u8; 5]);
        assert!(matches!(
            index.copy_tensor_to(&mut replacement, "x", &mut Vec::new()),
            Err(ImportError::SourceFileChanged)
        ));
    }

    #[test]
    fn accepts_zero_sized_tensors_at_valid_boundaries() {
        let header = r#"{
            "empty": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
            "weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "tail_empty": {"dtype": "U8", "shape": [0], "data_offsets": [4, 4]}
        }"#;
        let bytes = make_file(header, &[1, 2, 3, 4]);
        let mut source = Cursor::new(bytes);
        let index = inspect_safetensors(&mut source, ImportLimits::default())
            .expect("valid empty tensor positions");
        assert_eq!(index.tensors.len(), 3);
        assert_eq!(index.tensors[0].name, "empty");
        assert_eq!(index.tensors[1].name, "weight");
        assert_eq!(index.tensors[2].name, "tail_empty");
        assert_eq!(index.tensors[0].byte_length, 0);
        assert_eq!(index.tensors[2].file_offset, index.file_size);
    }

    #[test]
    fn rejects_shape_overflow_and_header_limits() {
        let overflow =
            r#"{"x":{"dtype":"F64","shape":[18446744073709551615,2],"data_offsets":[0,0]}}"#;
        let mut source = Cursor::new(make_file(overflow, &[]));
        assert!(matches!(
            inspect_safetensors(&mut source, ImportLimits::default()),
            Err(ImportError::SizeOverflow)
        ));

        let header = r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let bytes = make_file(header, &[0]);
        let mut source = Cursor::new(bytes);
        let limits = ImportLimits {
            max_header_bytes: 1,
            ..ImportLimits::default()
        };
        assert!(matches!(
            inspect_safetensors(&mut source, limits),
            Err(ImportError::HeaderTooLarge)
        ));
    }
}
