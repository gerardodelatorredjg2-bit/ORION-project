//! Mapeo explícito de tensores externos a bloques destino.
//!
//! Este módulo no contiene nombres de capas ni presupone una arquitectura.
//! El llamador aporta cada nombre de origen, ID semántico, índice ORX, dtype
//! de destino y transformación. El plan validado se puede usar para generar
//! descriptores ORMF y alimentar el empaquetador streaming.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::{HashMap, HashSet};
use std::io::{self, Read, Seek, SeekFrom, Write};

use crate::{SafeTensorIndex, SourceTensorInfo};

const MAX_MAPPED_TENSORS: usize = 16_384;
const MAX_ORX_BLOCKS: u32 = 65_536;
const COPY_BUFFER_BYTES: usize = 64 * 1024;
const CONVERT_INPUT_BYTES: usize = 32 * 1024;

/// Dtypes que el esquema ORMF v1 puede almacenar sin cuantización.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetDType {
    /// IEEE-754 binary32 little-endian.
    F32,
    /// IEEE-754 binary16 little-endian.
    F16,
    /// Entero con signo de 8 bits.
    I8,
}

impl TargetDType {
    /// Bytes por elemento en el bloque ORX de salida.
    pub const fn element_bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::I8 => 1,
        }
    }
}

/// Transformación numérica solicitada explícitamente por el importador.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorTransform {
    /// Copia bytes sin cambios; el dtype de origen debe coincidir con destino.
    Copy,
    /// Convierte BF16 little-endian a F32 little-endian.
    BFloat16ToF32,
    /// Convierte F16 little-endian a F32 little-endian.
    F16ToF32,
}

/// Asociación declarativa entre un tensor de origen y su posición en ORX.
///
/// Los IDs y el índice son proporcionados por la capa que conoce la
/// arquitectura. No se infieren a partir del nombre ni de la forma.
#[derive(Debug, Clone, Copy)]
pub struct TensorMapping<'a> {
    /// Nombre literal en el archivo Safetensors.
    pub source_name: &'a str,
    /// ID semántico de tensor ORMF, distinto de cero.
    pub target_tensor_id: u32,
    /// Índice que ocupará el bloque TENSOR_DATA en el directorio ORX final.
    pub target_block_index: u32,
    /// Tipo lógico y almacenamiento esperado en el bloque de salida.
    pub target_dtype: TargetDType,
    /// Conversión explícita que se aplicará al payload.
    pub transform: TensorTransform,
}

/// Resultado validado listo para copiar/convertir y crear un descriptor ORMF.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedTensorMapping<'a> {
    /// Descriptor original del archivo fuente.
    pub source: &'a SourceTensorInfo,
    /// ID semántico que el llamador ha asignado.
    pub target_tensor_id: u32,
    /// Índice de bloque ORX que el llamador ha reservado.
    pub target_block_index: u32,
    /// Dtype resultante.
    pub target_dtype: TargetDType,
    /// Transformación validada.
    pub transform: TensorTransform,
    /// Rango derivado de la forma de origen (ORMF acepta 1..=4).
    pub rank: u8,
    /// Dimensiones convertidas a u32, en el orden de origen.
    pub dimensions: [u32; 4],
    /// Número de elementos lógicos.
    pub element_count: u64,
    /// Longitud exacta del payload transformado.
    pub output_byte_length: u64,
}

/// Errores al validar un mapa explícito de tensores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MappingError {
    /// El plan no contiene tensores.
    EmptyPlan,
    /// Hay más tensores que los admitidos por ORMF v1.
    TooManyMappings,
    /// El nombre de origen está vacío o no existe.
    SourceTensorNotFound,
    /// Un tensor de origen se asignó más de una vez.
    DuplicateSourceTensor,
    /// Dos descriptores reutilizan el mismo ID semántico.
    DuplicateTensorId,
    /// Un ID de tensor de destino es cero.
    InvalidTensorId,
    /// Dos tensores se asignaron al mismo bloque ORX.
    DuplicateBlockIndex,
    /// El índice del bloque queda fuera del límite ORMF/ORX.
    BlockIndexOutOfRange,
    /// La forma no se puede representar con los rangos de ORMF v1.
    UnsupportedRank,
    /// Una dimensión es cero, incompatible con un descriptor ORMF v1.
    InvalidDimension,
    /// Una dimensión no cabe en u32.
    DimensionOutOfRange,
    /// El producto de dimensiones no coincide con el origen.
    ElementCountMismatch,
    /// La transformación no acepta el dtype fuente indicado.
    SourceTransformMismatch,
    /// El dtype objetivo no coincide con el resultado de la transformación.
    TargetTypeMismatch,
    /// El cálculo de longitud desbordó.
    SizeOverflow,
    /// No se pudo reservar memoria para construir el mapa.
    AllocationFailed,
}

impl fmt::Display for MappingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for MappingError {}

/// Errores al copiar o convertir un tensor después de validar su mapa.
#[derive(Debug)]
pub enum MappingCopyError {
    /// Error de lectura, posicionamiento o escritura.
    Io(io::Error),
    /// El archivo abierto no tiene el mismo tamaño que el indexado.
    SourceFileChanged,
    /// El plan no pertenece al índice utilizado para copiar.
    MappingSourceMismatch,
    /// La longitud escrita calculada no concuerda con el plan.
    OutputLengthMismatch,
    /// Error aritmético al calcular una longitud o buffer.
    SizeOverflow,
    /// El mapa validado fue alterado o no concuerda con el tensor fuente.
    InvalidMapping,
}

impl fmt::Display for MappingCopyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "I/O error: {error}"),
            other => write!(f, "{other:?}"),
        }
    }
}

impl std::error::Error for MappingCopyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for MappingCopyError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Valida un mapa explícito y lo devuelve en orden ascendente por tensor_id.
///
/// No realiza inferencias por nombres, no transpone ni fusiona matrices. Las
/// dimensiones se conservan exactamente en el orden fuente. El caller debe
/// asignar los índices ORX finales de forma coherente con MANIFEST y el resto
/// de bloques.
pub fn validate_tensor_mappings<'i, 'm>(
    index: &'i SafeTensorIndex,
    mappings: &[TensorMapping<'m>],
) -> Result<Vec<ValidatedTensorMapping<'i>>, MappingError> {
    if mappings.is_empty() {
        return Err(MappingError::EmptyPlan);
    }
    if mappings.len() > MAX_MAPPED_TENSORS {
        return Err(MappingError::TooManyMappings);
    }

    let mut source_by_name = HashMap::new();
    source_by_name
        .try_reserve(index.tensors.len())
        .map_err(|_| MappingError::AllocationFailed)?;
    for source in &index.tensors {
        source_by_name.insert(source.name.as_str(), source);
    }

    let mut seen_sources = HashSet::new();
    let mut seen_ids = HashSet::new();
    let mut seen_blocks = HashSet::new();
    seen_sources
        .try_reserve(mappings.len())
        .map_err(|_| MappingError::AllocationFailed)?;
    seen_ids
        .try_reserve(mappings.len())
        .map_err(|_| MappingError::AllocationFailed)?;
    seen_blocks
        .try_reserve(mappings.len())
        .map_err(|_| MappingError::AllocationFailed)?;

    let mut output = Vec::new();
    output
        .try_reserve_exact(mappings.len())
        .map_err(|_| MappingError::AllocationFailed)?;

    for mapping in mappings {
        if mapping.source_name.is_empty() {
            return Err(MappingError::SourceTensorNotFound);
        }
        if mapping.target_tensor_id == 0 {
            return Err(MappingError::InvalidTensorId);
        }
        if mapping.target_block_index >= MAX_ORX_BLOCKS {
            return Err(MappingError::BlockIndexOutOfRange);
        }
        if !seen_sources.insert(mapping.source_name) {
            return Err(MappingError::DuplicateSourceTensor);
        }
        if !seen_ids.insert(mapping.target_tensor_id) {
            return Err(MappingError::DuplicateTensorId);
        }
        if !seen_blocks.insert(mapping.target_block_index) {
            return Err(MappingError::DuplicateBlockIndex);
        }

        let source = source_by_name
            .get(mapping.source_name)
            .copied()
            .ok_or(MappingError::SourceTensorNotFound)?;
        output.push(validate_one_tensor_mapping(source, mapping)?);
    }

    output.sort_by_key(|mapping| mapping.target_tensor_id);
    Ok(output)
}


/// Valida un solo tensor contra su descriptor fuente sin construir tablas auxiliares.
///
/// Es compartida por la validación de archivos individuales y la de conjuntos
/// sharded, donde ya existe un índice global de nombres.
pub(crate) fn validate_one_tensor_mapping<'i>(
    source: &'i SourceTensorInfo,
    mapping: &TensorMapping<'_>,
) -> Result<ValidatedTensorMapping<'i>, MappingError> {
    if mapping.source_name.is_empty() || source.name != mapping.source_name {
        return Err(MappingError::SourceTensorNotFound);
    }
    if mapping.target_tensor_id == 0 {
        return Err(MappingError::InvalidTensorId);
    }
    if mapping.target_block_index >= MAX_ORX_BLOCKS {
        return Err(MappingError::BlockIndexOutOfRange);
    }

    let rank = source.shape.len();
    if !(1..=4).contains(&rank) {
        return Err(MappingError::UnsupportedRank);
    }

    let mut dimensions = [0_u32; 4];
    let mut product = 1_u64;
    for (position, dimension) in source.shape.iter().copied().enumerate() {
        if dimension == 0 {
            return Err(MappingError::InvalidDimension);
        }
        dimensions[position] =
            u32::try_from(dimension).map_err(|_| MappingError::DimensionOutOfRange)?;
        product = product
            .checked_mul(dimension)
            .ok_or(MappingError::SizeOverflow)?;
    }
    if product != source.element_count {
        return Err(MappingError::ElementCountMismatch);
    }

    validate_transform(source, mapping.target_dtype, mapping.transform)?;
    let output_byte_length = product
        .checked_mul(mapping.target_dtype.element_bytes())
        .ok_or(MappingError::SizeOverflow)?;

    Ok(ValidatedTensorMapping {
        source,
        target_tensor_id: mapping.target_tensor_id,
        target_block_index: mapping.target_block_index,
        target_dtype: mapping.target_dtype,
        transform: mapping.transform,
        rank: u8::try_from(rank).map_err(|_| MappingError::UnsupportedRank)?,
        dimensions,
        element_count: product,
        output_byte_length,
    })
}

fn validate_transform(
    source: &SourceTensorInfo,
    target: TargetDType,
    transform: TensorTransform,
) -> Result<(), MappingError> {
    let valid = match transform {
        TensorTransform::Copy => matches!(
            (source.dtype.as_str(), target),
            ("F32", TargetDType::F32) | ("F16", TargetDType::F16) | ("I8", TargetDType::I8)
        ),
        TensorTransform::BFloat16ToF32 => source.dtype == "BF16" && target == TargetDType::F32,
        TensorTransform::F16ToF32 => source.dtype == "F16" && target == TargetDType::F32,
    };
    if !valid {
        return Err(match transform {
            TensorTransform::Copy => MappingError::TargetTypeMismatch,
            TensorTransform::BFloat16ToF32 | TensorTransform::F16ToF32 => {
                MappingError::SourceTransformMismatch
            }
        });
    }

    let source_bytes = match source.dtype.as_str() {
        "F32" => source.element_count.checked_mul(4),
        "F16" | "BF16" => source.element_count.checked_mul(2),
        "I8" => Some(source.element_count),
        _ => None,
    }
    .ok_or(MappingError::SizeOverflow)?;
    if source_bytes != source.byte_length {
        return Err(MappingError::ElementCountMismatch);
    }
    Ok(())
}

impl SafeTensorIndex {
    /// Copia o convierte un tensor según un mapa previamente validado.
    ///
    /// El payload se procesa en buffers fijos. BF16/F16 a F32 escriben hasta
    /// 128 KiB por iteración desde 32 KiB de entrada; Copy usa 64 KiB.
    /// El llamador debe mantener estable el archivo durante toda la operación.
    pub fn copy_mapped_tensor_to<R: Read + Seek, W: Write>(
        &self,
        source_file: &mut R,
        mapping: &ValidatedTensorMapping<'_>,
        destination: &mut W,
    ) -> Result<u64, MappingCopyError> {
        if self.tensor(&mapping.source.name) != Some(mapping.source) {
            return Err(MappingCopyError::MappingSourceMismatch);
        }
        validate_mapping_record(mapping)?;
        let actual_size = source_file.seek(SeekFrom::End(0))?;
        if actual_size != self.file_size {
            return Err(MappingCopyError::SourceFileChanged);
        }
        source_file.seek(SeekFrom::Start(mapping.source.file_offset))?;

        match mapping.transform {
            TensorTransform::Copy => {
                let mut remaining = mapping.source.byte_length;
                let mut buffer = [0_u8; COPY_BUFFER_BYTES];
                while remaining > 0 {
                    let count = usize::try_from(remaining.min(COPY_BUFFER_BYTES as u64))
                        .map_err(|_| MappingCopyError::SizeOverflow)?;
                    source_file.read_exact(&mut buffer[..count])?;
                    destination.write_all(&buffer[..count])?;
                    remaining -=
                        u64::try_from(count).map_err(|_| MappingCopyError::SizeOverflow)?;
                }
            }
            TensorTransform::BFloat16ToF32 | TensorTransform::F16ToF32 => {
                if mapping.source.byte_length % 2 != 0 {
                    return Err(MappingCopyError::OutputLengthMismatch);
                }
                let mut remaining = mapping.source.byte_length;
                let mut input = [0_u8; CONVERT_INPUT_BYTES];
                let mut output = [0_u8; CONVERT_INPUT_BYTES * 2];
                while remaining > 0 {
                    let count = usize::try_from(
                        remaining.min(u64::try_from(CONVERT_INPUT_BYTES).unwrap_or(u64::MAX)),
                    )
                    .map_err(|_| MappingCopyError::SizeOverflow)?;
                    source_file.read_exact(&mut input[..count])?;
                    let elements = count / 2;
                    for element in 0..elements {
                        let offset = element * 2;
                        let half = u16::from_le_bytes([input[offset], input[offset + 1]]);
                        let bits = match mapping.transform {
                            TensorTransform::BFloat16ToF32 => u32::from(half) << 16,
                            TensorTransform::F16ToF32 => f16_to_f32_bits(half),
                            TensorTransform::Copy => unreachable!(),
                        };
                        let start = element * 4;
                        output[start..start + 4].copy_from_slice(&bits.to_le_bytes());
                    }
                    let output_bytes = elements
                        .checked_mul(4)
                        .ok_or(MappingCopyError::SizeOverflow)?;
                    destination.write_all(&output[..output_bytes])?;
                    remaining -=
                        u64::try_from(count).map_err(|_| MappingCopyError::SizeOverflow)?;
                }
            }
        }

        Ok(mapping.output_byte_length)
    }
}

fn validate_mapping_record(mapping: &ValidatedTensorMapping<'_>) -> Result<(), MappingCopyError> {
    if mapping.target_tensor_id == 0
        || mapping.target_block_index >= MAX_ORX_BLOCKS
        || !(1..=4).contains(&mapping.rank)
        || mapping.source.shape.len() != usize::from(mapping.rank)
    {
        return Err(MappingCopyError::InvalidMapping);
    }

    let mut product = 1_u64;
    let mut dimensions = [0_u32; 4];
    for (position, dimension) in mapping.source.shape.iter().copied().enumerate() {
        dimensions[position] =
            u32::try_from(dimension).map_err(|_| MappingCopyError::InvalidMapping)?;
        product = product
            .checked_mul(dimension)
            .ok_or(MappingCopyError::SizeOverflow)?;
    }
    if product != mapping.element_count
        || dimensions != mapping.dimensions
        || validate_transform(mapping.source, mapping.target_dtype, mapping.transform).is_err()
    {
        return Err(MappingCopyError::InvalidMapping);
    }

    let expected_bytes = product
        .checked_mul(mapping.target_dtype.element_bytes())
        .ok_or(MappingCopyError::SizeOverflow)?;
    if mapping.output_byte_length != expected_bytes {
        return Err(MappingCopyError::InvalidMapping);
    }
    Ok(())
}

/// Convierte los bits de binary16 a la representación IEEE-754 binary32.
///
/// No usa operaciones de punto flotante para que la normalización sea
/// determinista y conserve ceros con signo, infinitos y payload de NaN.
fn f16_to_f32_bits(value: u16) -> u32 {
    let sign = u32::from(value & 0x8000) << 16;
    let exponent = (value >> 10) & 0x1f;
    let fraction = u32::from(value & 0x03ff);

    match exponent {
        0 if fraction == 0 => sign,
        0 => {
            let mut mantissa = fraction;
            let mut unbiased_exponent = -14_i32;
            while mantissa & 0x0400 == 0 {
                mantissa <<= 1;
                unbiased_exponent -= 1;
            }
            mantissa &= 0x03ff;
            let exponent32 = u32::try_from(unbiased_exponent + 127).unwrap_or(0);
            sign | (exponent32 << 23) | (mantissa << 13)
        }
        0x1f => sign | 0x7f80_0000 | (fraction << 13),
        _ => {
            let exponent32 = u32::from(exponent) + (127 - 15);
            sign | (exponent32 << 23) | (fraction << 13)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect_safetensors;
    use std::io::Cursor;

    fn index_for(dtype: &str, shape: &[u64], payload: &[u8]) -> SafeTensorIndex {
        let mut shape_text = String::new();
        shape_text.push('[');
        for (index, dimension) in shape.iter().enumerate() {
            if index > 0 {
                shape_text.push(',');
            }
            shape_text.push_str(&dimension.to_string());
        }
        shape_text.push(']');
        let header = format!(
            r#"{{"tensor":{{"dtype":"{dtype}","shape":{shape_text},"data_offsets":[0,{}]}}}}"#,
            payload.len()
        );
        let padded_len = header.len().div_ceil(8) * 8;
        let mut header_bytes = header.into_bytes();
        header_bytes.resize(padded_len, b' ');
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(padded_len as u64).to_le_bytes());
        bytes.extend_from_slice(&header_bytes);
        bytes.extend_from_slice(payload);
        inspect_safetensors(&mut Cursor::new(bytes), crate::ImportLimits::default())
            .expect("valid source fixture")
    }

    fn index_with_two_f32_tensors() -> SafeTensorIndex {
        let header = r#"{
            "tensor": {"dtype":"F32","shape":[1],"data_offsets":[0,4]},
            "other": {"dtype":"F32","shape":[1],"data_offsets":[4,8]}
        }"#;
        let padded_len = header.len().div_ceil(8) * 8;
        let mut header_bytes = header.as_bytes().to_vec();
        header_bytes.resize(padded_len, b' ');
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(padded_len as u64).to_le_bytes());
        bytes.extend_from_slice(&header_bytes);
        bytes.extend_from_slice(&[0_u8; 8]);
        inspect_safetensors(&mut Cursor::new(bytes), crate::ImportLimits::default())
            .expect("valid two-tensor source fixture")
    }

    #[test]
    fn validates_and_sorts_explicit_mappings_without_guessing_names() {
        let payload = [0_u8; 16];
        let mut index = index_for("F32", &[2, 2], &payload);
        let second = SourceTensorInfo {
            name: "bias".to_owned(),
            dtype: "F32".to_owned(),
            shape: vec![2],
            element_count: 2,
            file_offset: index.payload_offset + 16,
            byte_length: 8,
        };
        index.file_size += 8;
        index.tensors.push(second);

        let mapped = validate_tensor_mappings(
            &index,
            &[
                TensorMapping {
                    source_name: "bias",
                    target_tensor_id: 2,
                    target_block_index: 4,
                    target_dtype: TargetDType::F32,
                    transform: TensorTransform::Copy,
                },
                TensorMapping {
                    source_name: "tensor",
                    target_tensor_id: 1,
                    target_block_index: 3,
                    target_dtype: TargetDType::F32,
                    transform: TensorTransform::Copy,
                },
            ],
        )
        .expect("valid explicit mapping");

        assert_eq!(mapped.len(), 2);
        assert_eq!(mapped[0].target_tensor_id, 1);
        assert_eq!(mapped[0].dimensions, [2, 2, 0, 0]);
        assert_eq!(mapped[1].target_tensor_id, 2);
        assert_eq!(mapped[1].rank, 1);
        assert_eq!(mapped[1].dimensions, [2, 0, 0, 0]);
    }

    #[test]
    fn rejects_duplicate_names_ids_blocks_and_unknown_sources() {
        let index = index_with_two_f32_tensors();
        let make = |source_name, target_tensor_id, target_block_index| TensorMapping {
            source_name,
            target_tensor_id,
            target_block_index,
            target_dtype: TargetDType::F32,
            transform: TensorTransform::Copy,
        };

        assert_eq!(
            validate_tensor_mappings(&index, &[make("tensor", 1, 1), make("tensor", 2, 2)]),
            Err(MappingError::DuplicateSourceTensor)
        );
        assert_eq!(
            validate_tensor_mappings(&index, &[make("tensor", 1, 1), make("other", 1, 2)]),
            Err(MappingError::DuplicateTensorId)
        );
        assert_eq!(
            validate_tensor_mappings(&index, &[make("tensor", 1, 1), make("other", 2, 1)]),
            Err(MappingError::DuplicateBlockIndex)
        );
        assert_eq!(
            validate_tensor_mappings(&index, &[make("missing", 1, 1)]),
            Err(MappingError::SourceTensorNotFound)
        );
    }

    #[test]
    fn rejects_shape_rank_dimensions_and_dtype_mismatches() {
        let scalar = index_for("F32", &[], &[0; 4]);
        let mapping = TensorMapping {
            source_name: "tensor",
            target_tensor_id: 1,
            target_block_index: 1,
            target_dtype: TargetDType::F32,
            transform: TensorTransform::Copy,
        };
        assert_eq!(
            validate_tensor_mappings(&scalar, &[mapping]),
            Err(MappingError::UnsupportedRank)
        );

        let bf16 = index_for("BF16", &[1], &[0; 2]);
        assert_eq!(
            validate_tensor_mappings(&bf16, &[mapping]),
            Err(MappingError::TargetTypeMismatch)
        );

        let empty_dimension = index_for("F32", &[0], &[]);
        assert_eq!(
            validate_tensor_mappings(&empty_dimension, &[mapping]),
            Err(MappingError::InvalidDimension)
        );
    }

    #[test]
    fn refuses_a_modified_validated_mapping_before_writing() {
        let index = index_for("F32", &[1], &[0, 0, 0, 0]);
        let mut mapping = validate_tensor_mappings(
            &index,
            &[TensorMapping {
                source_name: "tensor",
                target_tensor_id: 1,
                target_block_index: 1,
                target_dtype: TargetDType::F32,
                transform: TensorTransform::Copy,
            }],
        )
        .expect("valid map")
        .remove(0);
        mapping.dimensions[0] = 99;

        let archive = make_test_archive("F32", &[1], &[0, 0, 0, 0]);
        let mut source = Cursor::new(archive);
        let mut destination = Vec::new();
        assert!(matches!(
            index.copy_mapped_tensor_to(&mut source, &mapping, &mut destination),
            Err(MappingCopyError::InvalidMapping)
        ));
        assert!(destination.is_empty());
    }

    #[test]
    fn converts_bf16_and_f16_to_f32_in_little_endian_streams() {
        // 1.0 and -2.0 in both BF16 and F16.
        let bf16_payload = [0x80, 0x3f, 0x00, 0xc0];
        let bf16_index = index_for("BF16", &[2], &bf16_payload);
        let bf16_mapping = validate_tensor_mappings(
            &bf16_index,
            &[TensorMapping {
                source_name: "tensor",
                target_tensor_id: 1,
                target_block_index: 1,
                target_dtype: TargetDType::F32,
                transform: TensorTransform::BFloat16ToF32,
            }],
        )
        .expect("BF16 conversion mapping");
        let mut bf16_source = Cursor::new(make_test_archive("BF16", &[2], &bf16_payload));
        let mut bf16_output = Vec::new();
        bf16_index
            .copy_mapped_tensor_to(&mut bf16_source, &bf16_mapping[0], &mut bf16_output)
            .expect("convert BF16");
        assert_eq!(
            bf16_output,
            [1.0_f32.to_le_bytes(), (-2.0_f32).to_le_bytes()].concat()
        );

        let f16_payload = [0x00, 0x3c, 0x00, 0xc0];
        let f16_index = index_for("F16", &[2], &f16_payload);
        let f16_mapping = validate_tensor_mappings(
            &f16_index,
            &[TensorMapping {
                source_name: "tensor",
                target_tensor_id: 1,
                target_block_index: 1,
                target_dtype: TargetDType::F32,
                transform: TensorTransform::F16ToF32,
            }],
        )
        .expect("F16 conversion mapping");
        let mut f16_source = Cursor::new(make_test_archive("F16", &[2], &f16_payload));
        let mut f16_output = Vec::new();
        f16_index
            .copy_mapped_tensor_to(&mut f16_source, &f16_mapping[0], &mut f16_output)
            .expect("convert F16");
        assert_eq!(
            f16_output,
            [1.0_f32.to_le_bytes(), (-2.0_f32).to_le_bytes()].concat()
        );
    }

    #[test]
    fn converts_half_subnormals_signed_zero_and_special_values() {
        assert_eq!(f16_to_f32_bits(0x0000), 0x0000_0000);
        assert_eq!(f16_to_f32_bits(0x8000), 0x8000_0000);
        assert_eq!(f16_to_f32_bits(0x0001), 0x3380_0000);
        assert_eq!(f16_to_f32_bits(0x7c00), 0x7f80_0000);
        assert_eq!(f16_to_f32_bits(0xfc00), 0xff80_0000);
        assert_eq!(f16_to_f32_bits(0x3c00), 0x3f80_0000);
    }

    fn make_test_archive(dtype: &str, shape: &[u64], payload: &[u8]) -> Vec<u8> {
        let mut shape_text = String::new();
        shape_text.push('[');
        for (position, dimension) in shape.iter().enumerate() {
            if position > 0 {
                shape_text.push(',');
            }
            shape_text.push_str(&dimension.to_string());
        }
        shape_text.push(']');
        let header = format!(
            r#"{{"tensor":{{"dtype":"{dtype}","shape":{shape_text},"data_offsets":[0,{}]}}}}"#,
            payload.len()
        );
        let padded_len = header.len().div_ceil(8) * 8;
        let mut header_bytes = header.into_bytes();
        header_bytes.resize(padded_len, b' ');
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(padded_len as u64).to_le_bytes());
        bytes.extend_from_slice(&header_bytes);
        bytes.extend_from_slice(payload);
        bytes
    }

    #[test]
    fn streams_converted_tensors_across_fixed_buffer_boundaries() {
        let element_count = 40_000_u64;
        let mut payload = vec![0_u8; usize::try_from(element_count * 2).expect("payload size")];
        for chunk in payload.chunks_exact_mut(2) {
            chunk.copy_from_slice(&[0x80, 0x3f]);
        }
        let index = index_for("BF16", &[element_count], &payload);
        let mappings = validate_tensor_mappings(
            &index,
            &[TensorMapping {
                source_name: "tensor",
                target_tensor_id: 1,
                target_block_index: 1,
                target_dtype: TargetDType::F32,
                transform: TensorTransform::BFloat16ToF32,
            }],
        )
        .expect("large BF16 mapping");
        let mut source = Cursor::new(make_test_archive("BF16", &[element_count], &payload));
        let mut output = Vec::new();
        let written = index
            .copy_mapped_tensor_to(&mut source, &mappings[0], &mut output)
            .expect("stream BF16 conversion");
        assert_eq!(written, element_count * 4);
        assert_eq!(output.len() as u64, element_count * 4);
        assert_eq!(&output[..4], &0x3f80_0000_u32.to_le_bytes());
    }
}
