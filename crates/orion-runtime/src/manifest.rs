//! Esquema binario ORION MANIFEST v1.
//!
//! El manifiesto se guarda dentro del bloque MANIFEST de ORX. El parser toma
//! prestados los bytes y valida referencias al directorio antes de permitir que
//! el runtime use dimensiones para reservar memoria.

#![forbid(unsafe_code)]

use core::fmt;

use orx_format::{
    Container, DirectoryEntry, BLOCK_MODEL_CONFIG, BLOCK_TENSOR_DATA, BLOCK_TOKENIZER,
    BLOCK_TOKEN_VOCAB, CODEC_RAW, CODEC_TERNARY5,
};

/// Magic del esquema interno del manifiesto de un modelo.
pub const MANIFEST_MAGIC: [u8; 4] = *b"ORMF";
/// Tamaño fijo del encabezado ORMF v1.
pub const MANIFEST_HEADER_LEN: usize = 80;
/// Tamaño fijo de cada descriptor de tensor ORMF v1.
pub const TENSOR_DESCRIPTOR_LEN: usize = 48;
/// Máximo de descriptores admitido por esta revisión del esquema.
pub const MAX_TENSORS: u32 = 16_384;
/// Valor centinela para indicar que un tensor no usa un tensor de escala.
pub const NO_SCALE_TENSOR: u32 = u32::MAX;

const BLOCK_MANIFEST: u16 = 0x0001;

/// Tipos elementales admitidos por las revisiones ORMF v1.x.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TensorDType {
    /// IEEE-754 de 32 bits, almacenamiento little-endian.
    F32 = 1,
    /// IEEE-754 de 16 bits, almacenamiento little-endian.
    F16 = 2,
    /// Entero con signo de 8 bits.
    I8 = 3,
    /// Peso ternario {-1, 0, +1} almacenado con TERNARY5.
    Ternary = 4,
    /// IEEE-754 bfloat16, almacenamiento little-endian de 16 bits.
    Bf16 = 5,
}

impl TensorDType {
    fn parse(value: u8) -> Result<Self, ManifestError> {
        match value {
            1 => Ok(Self::F32),
            2 => Ok(Self::F16),
            3 => Ok(Self::I8),
            4 => Ok(Self::Ternary),
            5 => Ok(Self::Bf16),
            _ => Err(ManifestError::UnsupportedTensorDType),
        }
    }

    fn raw_element_size(self) -> Option<u64> {
        match self {
            Self::F32 => Some(4),
            Self::F16 | Self::Bf16 => Some(2),
            Self::I8 => Some(1),
            Self::Ternary => None,
        }
    }
}

/// Descriptor de un tensor lógico y su bloque de datos ORX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorDescriptor {
    /// Identificador semántico, distinto de cero y ordenado ascendentemente.
    pub tensor_id: u32,
    /// Índice de entrada en el directorio ORX.
    pub block_index: u32,
    /// Tipo numérico lógico.
    pub dtype: TensorDType,
    /// Identificador de cuantización: 0 = ninguna, 1 = TERNARY5.
    pub quantization: u8,
    /// Número de dimensiones utilizadas.
    pub rank: u8,
    /// Dimensiones row-major; las posiciones posteriores a rank son cero.
    pub dimensions: [u32; 4],
    /// Número total de elementos lógicos.
    pub element_count: u64,
    /// ID del tensor de escalas F32, o NO_SCALE_TENSOR.
    pub scale_tensor_id: u32,
}

/// Datos de alto nivel necesarios para serializar un manifiesto ORMF v1.
///
/// Los descriptores deben estar ya asociados a bloques del directorio ORX.
/// El serializador calcula `parameter_count`, codifica todos los campos en
/// little-endian y valida el resultado con el mismo parser usado al cargar.
#[derive(Debug, Clone, Copy)]
pub struct ManifestSpec<'a> {
    /// Minor del esquema: 0 (v1.0), 1 (v1.1) o 2 (v1.2).
    pub schema_minor: u16,
    /// ID ASCII de arquitectura, de 1 a 16 bytes.
    pub architecture_id: &'a str,
    /// Tamaño del vocabulario en tokens.
    pub vocabulary_size: u32,
    /// Dimensión oculta.
    pub hidden_size: u32,
    /// Número de capas.
    pub layer_count: u32,
    /// Contexto máximo en tokens.
    pub max_context: u32,
    /// Índice del bloque TOKENIZER.
    pub tokenizer_block_index: u32,
    /// Índice del bloque TOKEN_VOCAB.
    pub vocabulary_block_index: u32,
    /// Índice MODEL_CONFIG para v1.1/v1.2; debe ser None para v1.0.
    pub model_config_block_index: Option<u32>,
    /// Descriptores en orden ascendente por tensor_id.
    pub tensors: &'a [TensorDescriptor],
}

/// Errores del esquema interno ORMF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestError {
    /// El bloque del manifiesto está truncado.
    Truncated,
    /// No existe un bloque MANIFEST.
    MissingManifest,
    /// Magic ORMF incorrecto.
    InvalidMagic,
    /// Revisión del esquema no soportada.
    UnsupportedVersion,
    /// Tamaño del encabezado o descriptor distinto del contrato v1.
    InvalidRecordSize,
    /// Hay flags no definidos.
    UnsupportedFlags,
    /// Un campo reservado no es cero.
    NonZeroReserved,
    /// Identificador de arquitectura inválido.
    InvalidArchitectureId,
    /// Dimensiones globales obligatorias inválidas.
    InvalidModelDimensions,
    /// Demasiados descriptores para la revisión actual.
    TooManyTensors,
    /// El tamaño total del bloque no coincide con los registros declarados.
    InvalidManifestLength,
    /// El orden de los identificadores de tensor no es estrictamente ascendente.
    TensorIdsNotCanonical,
    /// Tipo de datos no reconocido.
    UnsupportedTensorDType,
    /// Cuantización o combinación tipo/codec no soportada.
    UnsupportedQuantization,
    /// Rango o dimensiones del tensor inválidos.
    InvalidTensorShape,
    /// El producto de las dimensiones no coincide con element_count.
    ElementCountMismatch,
    /// Suma de parámetros desbordada o distinta de la declarada.
    ParameterCountMismatch,
    /// El tensor hace referencia a un índice fuera del directorio.
    BlockIndexOutOfRange,
    /// El índice apunta a un bloque que no es TENSOR_DATA.
    WrongTensorBlockKind,
    /// Dos tensores hacen referencia al mismo bloque de datos.
    DuplicateTensorBlock,
    /// Longitud lógica o almacenada incompatible con el tipo.
    TensorLengthMismatch,
    /// Un bloque del tokenizer no existe o tiene tipo incorrecto.
    InvalidTokenizerBlock,
    /// El bloque del vocabulario no existe o tiene tipo incorrecto.
    InvalidVocabularyBlock,
    /// El bloque de configuración de arquitectura no existe o tiene tipo incorrecto.
    InvalidModelConfigBlock,
    /// El tensor de escala referenciado no existe o no es F32.
    InvalidScaleTensor,
    /// El directorio excede el límite de índices compatible con ORMF v1.
    DirectoryTooLarge,
    /// No se pudo reservar memoria para el manifiesto serializado.
    AllocationFailed,
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ManifestError {}

/// Serializa un manifiesto ORMF v1.x y valida que todos sus índices, tensores,
/// longitudes y codecs concuerden con el directorio ORX proporcionado.
///
/// No calcula offsets ni hashes ORX: esos corresponden a `orx-format::writer`.
/// Los índices del spec son posiciones de bloque dentro del directorio final.
pub fn serialize_manifest(
    spec: ManifestSpec<'_>,
    directory: &[DirectoryEntry],
) -> Result<Vec<u8>, ManifestError> {
    if spec.schema_minor > 2 {
        return Err(ManifestError::UnsupportedVersion);
    }
    if directory.len() > 65_536 {
        return Err(ManifestError::DirectoryTooLarge);
    }
    if spec.vocabulary_size == 0
        || spec.hidden_size == 0
        || spec.layer_count == 0
        || spec.max_context == 0
        || spec.tensors.is_empty()
    {
        return Err(ManifestError::InvalidModelDimensions);
    }
    if spec.tensors.len() > MAX_TENSORS as usize {
        return Err(ManifestError::TooManyTensors);
    }
    if spec.architecture_id.is_empty()
        || spec.architecture_id.len() > 16
        || !spec.architecture_id.bytes().all(|byte| {
            byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_' || byte == b'-'
        })
    {
        return Err(ManifestError::InvalidArchitectureId);
    }
    match (spec.schema_minor, spec.model_config_block_index) {
        (0, None) | (1 | 2, Some(_)) => {}
        _ => return Err(ManifestError::InvalidModelConfigBlock),
    }

    let descriptor_bytes = spec
        .tensors
        .len()
        .checked_mul(TENSOR_DESCRIPTOR_LEN)
        .ok_or(ManifestError::InvalidManifestLength)?;
    let total_bytes = MANIFEST_HEADER_LEN
        .checked_add(descriptor_bytes)
        .ok_or(ManifestError::InvalidManifestLength)?;
    let tensor_count =
        u32::try_from(spec.tensors.len()).map_err(|_| ManifestError::TooManyTensors)?;
    let parameter_count = spec.tensors.iter().try_fold(0_u64, |sum, tensor| {
        sum.checked_add(tensor.element_count)
            .ok_or(ManifestError::ParameterCountMismatch)
    })?;

    let mut output = Vec::new();
    output
        .try_reserve_exact(total_bytes)
        .map_err(|_| ManifestError::AllocationFailed)?;
    output.resize(total_bytes, 0);

    output[0..4].copy_from_slice(&MANIFEST_MAGIC);
    output[4..6].copy_from_slice(&1_u16.to_le_bytes());
    output[6..8].copy_from_slice(&spec.schema_minor.to_le_bytes());
    output[8..10].copy_from_slice(
        &u16::try_from(MANIFEST_HEADER_LEN)
            .map_err(|_| ManifestError::InvalidRecordSize)?
            .to_le_bytes(),
    );
    output[10..12].copy_from_slice(
        &u16::try_from(TENSOR_DESCRIPTOR_LEN)
            .map_err(|_| ManifestError::InvalidRecordSize)?
            .to_le_bytes(),
    );
    output[16..16 + spec.architecture_id.len()].copy_from_slice(spec.architecture_id.as_bytes());
    output[32..36].copy_from_slice(&spec.vocabulary_size.to_le_bytes());
    output[36..40].copy_from_slice(&spec.hidden_size.to_le_bytes());
    output[40..44].copy_from_slice(&spec.layer_count.to_le_bytes());
    output[44..48].copy_from_slice(&spec.max_context.to_le_bytes());
    output[48..52].copy_from_slice(&tensor_count.to_le_bytes());
    output[52..56].copy_from_slice(&spec.tokenizer_block_index.to_le_bytes());
    output[56..60].copy_from_slice(&spec.vocabulary_block_index.to_le_bytes());
    output[60..68].copy_from_slice(&parameter_count.to_le_bytes());
    if let Some(config_index) = spec.model_config_block_index {
        output[68..72].copy_from_slice(&config_index.to_le_bytes());
    }

    for (index, tensor) in spec.tensors.iter().enumerate() {
        let start = MANIFEST_HEADER_LEN
            .checked_add(
                index
                    .checked_mul(TENSOR_DESCRIPTOR_LEN)
                    .ok_or(ManifestError::InvalidManifestLength)?,
            )
            .ok_or(ManifestError::InvalidManifestLength)?;
        let end = start
            .checked_add(TENSOR_DESCRIPTOR_LEN)
            .ok_or(ManifestError::InvalidManifestLength)?;
        let record = output
            .get_mut(start..end)
            .ok_or(ManifestError::InvalidManifestLength)?;
        record[0..4].copy_from_slice(&tensor.tensor_id.to_le_bytes());
        record[4..8].copy_from_slice(&tensor.block_index.to_le_bytes());
        record[8] = tensor.dtype as u8;
        record[9] = tensor.quantization;
        record[10] = tensor.rank;
        for (dimension_index, dimension) in tensor.dimensions.iter().enumerate() {
            let dimension_start = 12 + dimension_index * 4;
            record[dimension_start..dimension_start + 4].copy_from_slice(&dimension.to_le_bytes());
        }
        record[28..36].copy_from_slice(&tensor.element_count.to_le_bytes());
        record[36..40].copy_from_slice(&tensor.scale_tensor_id.to_le_bytes());
    }

    // El parser es la autoridad del contrato: no se devuelve un manifiesto
    // que el propio runtime no pueda volver a cargar.
    ModelManifest::parse(&output, directory)?;
    Ok(output)
}

/// Vista validada y sin copia del manifiesto ORMF v1.x.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelManifest<'a> {
    /// Minor del esquema ORMF (0 = v1.0, 1 = v1.1, 2 = v1.2).
    pub schema_minor: u16,
    /// Identificador ASCII de arquitectura, por ejemplo ORION_DECODER_V1.
    pub architecture_id: &'a str,
    /// Índice de MODEL_CONFIG (ODC1, QDC1 u otro perfil) para ORMF v1.1/v1.2; ausente en v1.0.
    pub model_config_block_index: Option<u32>,
    /// Tamaño del vocabulario en tokens.
    pub vocabulary_size: u32,
    /// Dimensión principal del modelo.
    pub hidden_size: u32,
    /// Número de capas.
    pub layer_count: u32,
    /// Contexto máximo declarado, en tokens.
    pub max_context: u32,
    /// Número de descriptores de tensor.
    pub tensor_count: u32,
    /// Índice del bloque TOKENIZER.
    pub tokenizer_block_index: u32,
    /// Índice del bloque TOKEN_VOCAB.
    pub vocabulary_block_index: u32,
    /// Suma declarada de elementos de todos los tensores.
    pub parameter_count: u64,
    tensor_records: &'a [u8],
}

impl<'a> ModelManifest<'a> {
    /// Obtiene y valida el manifiesto desde un contenedor ORX ya parseado.
    ///
    /// Container::parse valida previamente límites, solapamientos y checksums
    /// almacenados de los bloques.
    pub fn from_container(container: &Container<'a>) -> Result<Self, ManifestError> {
        if container.entries.len() > 65_536 {
            return Err(ManifestError::DirectoryTooLarge);
        }

        let mut manifest_index = None;
        for (index, entry) in container.entries.iter().enumerate() {
            if entry.block_kind == BLOCK_MANIFEST {
                if manifest_index.replace(index).is_some() {
                    return Err(ManifestError::InvalidManifestLength);
                }
                if entry.codec != CODEC_RAW || entry.quantization != 0 {
                    return Err(ManifestError::UnsupportedQuantization);
                }
            }
        }

        let index = manifest_index.ok_or(ManifestError::MissingManifest)?;
        let bytes = container
            .block(index)
            .ok_or(ManifestError::InvalidManifestLength)?;
        Self::parse(bytes, &container.entries)
    }

    /// Parsea el bloque MANIFEST y valida todas sus referencias del directorio.
    ///
    /// directory debe proceder de un Container o OrxReader cuyo directorio ORX
    /// ya haya pasado la validación estructural.
    pub fn parse(bytes: &'a [u8], directory: &[DirectoryEntry]) -> Result<Self, ManifestError> {
        if bytes.len() < MANIFEST_HEADER_LEN {
            return Err(ManifestError::Truncated);
        }
        if bytes[0..4] != MANIFEST_MAGIC {
            return Err(ManifestError::InvalidMagic);
        }
        let schema_major = read_u16(bytes, 4);
        let schema_minor = read_u16(bytes, 6);
        if schema_major != 1 || schema_minor > 2 {
            return Err(ManifestError::UnsupportedVersion);
        }
        if usize::from(read_u16(bytes, 8)) != MANIFEST_HEADER_LEN
            || usize::from(read_u16(bytes, 10)) != TENSOR_DESCRIPTOR_LEN
        {
            return Err(ManifestError::InvalidRecordSize);
        }
        if read_u32(bytes, 12) != 0 {
            return Err(ManifestError::UnsupportedFlags);
        }
        let model_config_block_index = match schema_minor {
            0 => {
                if bytes[68..80].iter().any(|value| *value != 0) {
                    return Err(ManifestError::NonZeroReserved);
                }
                None
            }
            1 | 2 => {
                if bytes[72..80].iter().any(|value| *value != 0) {
                    return Err(ManifestError::NonZeroReserved);
                }
                Some(read_u32(bytes, 68))
            }
            _ => return Err(ManifestError::UnsupportedVersion),
        };
        if directory.len() > 65_536 {
            return Err(ManifestError::DirectoryTooLarge);
        }

        let architecture_id = parse_architecture_id(&bytes[16..32])?;
        let vocabulary_size = read_u32(bytes, 32);
        let hidden_size = read_u32(bytes, 36);
        let layer_count = read_u32(bytes, 40);
        let max_context = read_u32(bytes, 44);
        let tensor_count = read_u32(bytes, 48);
        let tokenizer_block_index = read_u32(bytes, 52);
        let vocabulary_block_index = read_u32(bytes, 56);
        let parameter_count = read_u64(bytes, 60);

        if vocabulary_size == 0
            || hidden_size == 0
            || layer_count == 0
            || max_context == 0
            || tensor_count == 0
        {
            return Err(ManifestError::InvalidModelDimensions);
        }
        if tensor_count > MAX_TENSORS {
            return Err(ManifestError::TooManyTensors);
        }

        let record_bytes = usize::try_from(tensor_count)
            .ok()
            .and_then(|count| count.checked_mul(TENSOR_DESCRIPTOR_LEN))
            .ok_or(ManifestError::InvalidManifestLength)?;
        let expected_length = MANIFEST_HEADER_LEN
            .checked_add(record_bytes)
            .ok_or(ManifestError::InvalidManifestLength)?;
        if bytes.len() != expected_length {
            return Err(ManifestError::InvalidManifestLength);
        }

        validate_metadata_block(directory, tokenizer_block_index, BLOCK_TOKENIZER)
            .map_err(|_| ManifestError::InvalidTokenizerBlock)?;
        validate_metadata_block(directory, vocabulary_block_index, BLOCK_TOKEN_VOCAB)
            .map_err(|_| ManifestError::InvalidVocabularyBlock)?;
        if let Some(index) = model_config_block_index {
            validate_metadata_block(directory, index, BLOCK_MODEL_CONFIG)
                .map_err(|_| ManifestError::InvalidModelConfigBlock)?;
        }

        let tensor_records = &bytes[MANIFEST_HEADER_LEN..];
        let manifest = Self {
            schema_minor,
            architecture_id,
            model_config_block_index,
            vocabulary_size,
            hidden_size,
            layer_count,
            max_context,
            tensor_count,
            tokenizer_block_index,
            vocabulary_block_index,
            parameter_count,
            tensor_records,
        };

        // Bitset de 65 536 bits para detectar bloques duplicados sin asignaciones.
        let mut used_blocks = [0_u64; 1_024];
        let mut previous_tensor_id = 0_u32;
        let mut computed_parameter_count = 0_u64;

        for index in 0..manifest.tensor_count as usize {
            let tensor = manifest.tensor_at(index)?;

            // BF16 was added in ORMF v1.2; older minor versions must not
            // silently accept a dtype introduced by a later schema revision.
            if schema_minor < 2 && tensor.dtype == TensorDType::Bf16 {
                return Err(ManifestError::UnsupportedTensorDType);
            }

            if tensor.tensor_id == 0 || tensor.tensor_id <= previous_tensor_id {
                return Err(ManifestError::TensorIdsNotCanonical);
            }
            previous_tensor_id = tensor.tensor_id;

            validate_tensor_shape(&tensor)?;
            computed_parameter_count = computed_parameter_count
                .checked_add(tensor.element_count)
                .ok_or(ManifestError::ParameterCountMismatch)?;

            let block_index = usize::try_from(tensor.block_index)
                .map_err(|_| ManifestError::BlockIndexOutOfRange)?;
            let block = directory
                .get(block_index)
                .ok_or(ManifestError::BlockIndexOutOfRange)?;
            if block.block_kind != BLOCK_TENSOR_DATA {
                return Err(ManifestError::WrongTensorBlockKind);
            }
            if block.flags != 0 || block.quantization != tensor.quantization {
                return Err(ManifestError::UnsupportedQuantization);
            }

            let word = block_index / 64;
            let bit = block_index % 64;
            let mask = 1_u64 << bit;
            if used_blocks[word] & mask != 0 {
                return Err(ManifestError::DuplicateTensorBlock);
            }
            used_blocks[word] |= mask;

            validate_tensor_storage(&tensor, block)?;
        }

        if computed_parameter_count != parameter_count {
            return Err(ManifestError::ParameterCountMismatch);
        }

        for index in 0..manifest.tensor_count as usize {
            let tensor = manifest
                .tensor(index)
                .ok_or(ManifestError::InvalidManifestLength)?;
            if tensor.scale_tensor_id != NO_SCALE_TENSOR {
                let scale = manifest
                    .find_tensor(tensor.scale_tensor_id)
                    .ok_or(ManifestError::InvalidScaleTensor)?;
                if scale.dtype != TensorDType::F32 || scale.quantization != 0 {
                    return Err(ManifestError::InvalidScaleTensor);
                }
            }
        }

        Ok(manifest)
    }

    /// Obtiene un descriptor por su posición canónica.
    pub fn tensor(&self, index: usize) -> Option<TensorDescriptor> {
        self.tensor_at(index).ok()
    }

    fn tensor_at(&self, index: usize) -> Result<TensorDescriptor, ManifestError> {
        if index >= self.tensor_count as usize {
            return Err(ManifestError::InvalidManifestLength);
        }
        let start = index
            .checked_mul(TENSOR_DESCRIPTOR_LEN)
            .ok_or(ManifestError::InvalidManifestLength)?;
        let end = start
            .checked_add(TENSOR_DESCRIPTOR_LEN)
            .ok_or(ManifestError::InvalidManifestLength)?;
        let record = self
            .tensor_records
            .get(start..end)
            .ok_or(ManifestError::InvalidManifestLength)?;
        parse_tensor_descriptor(record)
    }

    /// Busca un tensor por ID mediante búsqueda binaria.
    pub fn find_tensor(&self, tensor_id: u32) -> Option<TensorDescriptor> {
        let mut low = 0_usize;
        let mut high = self.tensor_count as usize;

        while low < high {
            let middle = low + (high - low) / 2;
            let tensor = self.tensor_at(middle).ok()?;
            match tensor.tensor_id.cmp(&tensor_id) {
                core::cmp::Ordering::Less => low = middle + 1,
                core::cmp::Ordering::Greater => high = middle,
                core::cmp::Ordering::Equal => return Some(tensor),
            }
        }
        None
    }
}

fn parse_architecture_id(bytes: &[u8]) -> Result<&str, ManifestError> {
    if bytes.len() != 16 {
        return Err(ManifestError::InvalidArchitectureId);
    }

    let length = bytes.iter().position(|byte| *byte == 0).unwrap_or(16);
    if bytes[length..].iter().any(|byte| *byte != 0) {
        return Err(ManifestError::InvalidArchitectureId);
    }
    let name =
        core::str::from_utf8(&bytes[..length]).map_err(|_| ManifestError::InvalidArchitectureId)?;
    if name.is_empty()
        || !name.bytes().all(|byte| {
            byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_' || byte == b'-'
        })
    {
        return Err(ManifestError::InvalidArchitectureId);
    }
    Ok(name)
}

fn parse_tensor_descriptor(bytes: &[u8]) -> Result<TensorDescriptor, ManifestError> {
    if bytes.len() != TENSOR_DESCRIPTOR_LEN {
        return Err(ManifestError::InvalidManifestLength);
    }
    if read_u64(bytes, 40) != 0 {
        return Err(ManifestError::NonZeroReserved);
    }
    let dtype = TensorDType::parse(bytes[8])?;
    let rank = bytes[10];
    if bytes[11] != 0 {
        return Err(ManifestError::UnsupportedFlags);
    }

    Ok(TensorDescriptor {
        tensor_id: read_u32(bytes, 0),
        block_index: read_u32(bytes, 4),
        dtype,
        quantization: bytes[9],
        rank,
        dimensions: [
            read_u32(bytes, 12),
            read_u32(bytes, 16),
            read_u32(bytes, 20),
            read_u32(bytes, 24),
        ],
        element_count: read_u64(bytes, 28),
        scale_tensor_id: read_u32(bytes, 36),
    })
}

fn validate_tensor_shape(tensor: &TensorDescriptor) -> Result<(), ManifestError> {
    if !(1..=4).contains(&tensor.rank) {
        return Err(ManifestError::InvalidTensorShape);
    }

    let rank = usize::from(tensor.rank);
    let mut product = 1_u64;
    for (index, &dimension) in tensor.dimensions.iter().enumerate() {
        if index < rank {
            if dimension == 0 {
                return Err(ManifestError::InvalidTensorShape);
            }
            product = product
                .checked_mul(u64::from(dimension))
                .ok_or(ManifestError::InvalidTensorShape)?;
        } else if dimension != 0 {
            return Err(ManifestError::InvalidTensorShape);
        }
    }

    if product != tensor.element_count {
        return Err(ManifestError::ElementCountMismatch);
    }
    Ok(())
}

fn validate_tensor_storage(
    tensor: &TensorDescriptor,
    block: &DirectoryEntry,
) -> Result<(), ManifestError> {
    match (tensor.dtype, tensor.quantization, block.codec) {
        (TensorDType::Ternary, 1, CODEC_TERNARY5) => {
            let expected_stored = tensor
                .element_count
                .checked_add(4)
                .ok_or(ManifestError::TensorLengthMismatch)?
                / 5;
            if block.unpacked_length != tensor.element_count
                || block.stored_length != expected_stored
            {
                return Err(ManifestError::TensorLengthMismatch);
            }
        }
        (dtype, 0, CODEC_RAW) if dtype != TensorDType::Ternary => {
            let element_size = dtype
                .raw_element_size()
                .ok_or(ManifestError::UnsupportedTensorDType)?;
            let expected_bytes = tensor
                .element_count
                .checked_mul(element_size)
                .ok_or(ManifestError::TensorLengthMismatch)?;
            if block.unpacked_length != expected_bytes || block.stored_length != expected_bytes {
                return Err(ManifestError::TensorLengthMismatch);
            }
        }
        _ => return Err(ManifestError::UnsupportedQuantization),
    }
    Ok(())
}

fn validate_metadata_block(
    directory: &[DirectoryEntry],
    block_index: u32,
    expected_kind: u16,
) -> Result<(), ManifestError> {
    let index = usize::try_from(block_index).map_err(|_| ManifestError::BlockIndexOutOfRange)?;
    let block = directory
        .get(index)
        .ok_or(ManifestError::BlockIndexOutOfRange)?;
    if block.block_kind != expected_kind
        || block.codec != CODEC_RAW
        || block.quantization != 0
        || block.flags != 0
    {
        return Err(ManifestError::WrongTensorBlockKind);
    }
    Ok(())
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

    fn directory_entry(
        block_kind: u16,
        codec: u8,
        quantization: u8,
        stored_length: u64,
        unpacked_length: u64,
    ) -> DirectoryEntry {
        DirectoryEntry {
            block_kind,
            codec,
            quantization,
            flags: 0,
            offset: 64,
            stored_length,
            unpacked_length,
            alignment: 1,
            checksum_kind: 0,
            checksum: [0; 32],
        }
    }

    fn valid_fixture() -> (Vec<u8>, Vec<DirectoryEntry>) {
        let mut bytes = vec![0_u8; MANIFEST_HEADER_LEN + TENSOR_DESCRIPTOR_LEN];
        bytes[0..4].copy_from_slice(&MANIFEST_MAGIC);
        bytes[4..6].copy_from_slice(&1_u16.to_le_bytes());
        bytes[6..8].copy_from_slice(&0_u16.to_le_bytes());
        bytes[8..10].copy_from_slice(&(MANIFEST_HEADER_LEN as u16).to_le_bytes());
        bytes[10..12].copy_from_slice(&(TENSOR_DESCRIPTOR_LEN as u16).to_le_bytes());
        bytes[16..29].copy_from_slice(b"ORION_TEST_V1");
        bytes[32..36].copy_from_slice(&128_u32.to_le_bytes());
        bytes[36..40].copy_from_slice(&16_u32.to_le_bytes());
        bytes[40..44].copy_from_slice(&2_u32.to_le_bytes());
        bytes[44..48].copy_from_slice(&64_u32.to_le_bytes());
        bytes[48..52].copy_from_slice(&1_u32.to_le_bytes());
        bytes[52..56].copy_from_slice(&1_u32.to_le_bytes());
        bytes[56..60].copy_from_slice(&2_u32.to_le_bytes());
        bytes[60..68].copy_from_slice(&4_u64.to_le_bytes());

        let record = MANIFEST_HEADER_LEN;
        bytes[record..record + 4].copy_from_slice(&1_u32.to_le_bytes());
        bytes[record + 4..record + 8].copy_from_slice(&3_u32.to_le_bytes());
        bytes[record + 8] = TensorDType::F32 as u8;
        bytes[record + 9] = 0;
        bytes[record + 10] = 2;
        bytes[record + 12..record + 16].copy_from_slice(&2_u32.to_le_bytes());
        bytes[record + 16..record + 20].copy_from_slice(&2_u32.to_le_bytes());
        bytes[record + 28..record + 36].copy_from_slice(&4_u64.to_le_bytes());
        bytes[record + 36..record + 40].copy_from_slice(&NO_SCALE_TENSOR.to_le_bytes());

        let directory = vec![
            directory_entry(
                BLOCK_MANIFEST,
                CODEC_RAW,
                0,
                bytes.len() as u64,
                bytes.len() as u64,
            ),
            directory_entry(BLOCK_TOKENIZER, CODEC_RAW, 0, 8, 8),
            directory_entry(BLOCK_TOKEN_VOCAB, CODEC_RAW, 0, 32, 32),
            directory_entry(BLOCK_TENSOR_DATA, CODEC_RAW, 0, 16, 16),
        ];

        (bytes, directory)
    }

    #[test]
    fn parses_valid_manifest_and_finds_tensor_by_id() {
        let (bytes, directory) = valid_fixture();
        let manifest = ModelManifest::parse(&bytes, &directory).expect("valid manifest");

        assert_eq!(manifest.architecture_id, "ORION_TEST_V1");
        assert_eq!(manifest.vocabulary_size, 128);
        assert_eq!(manifest.hidden_size, 16);
        assert_eq!(manifest.layer_count, 2);
        assert_eq!(manifest.max_context, 64);
        assert_eq!(manifest.parameter_count, 4);
        assert_eq!(manifest.tensor_count, 1);
        assert_eq!(manifest.tensor(0).expect("tensor").dimensions, [2, 2, 0, 0]);
        assert_eq!(
            manifest.find_tensor(1).expect("tensor").dtype,
            TensorDType::F32
        );
        assert!(manifest.find_tensor(99).is_none());
        assert!(manifest.tensor(1).is_none());
    }

    #[test]
    fn rejects_invalid_magic_and_future_schema() {
        let (mut bytes, directory) = valid_fixture();
        bytes[0] = b'X';
        assert_eq!(
            ModelManifest::parse(&bytes, &directory),
            Err(ManifestError::InvalidMagic)
        );

        let (mut bytes, directory) = valid_fixture();
        bytes[4..6].copy_from_slice(&2_u16.to_le_bytes());
        assert_eq!(
            ModelManifest::parse(&bytes, &directory),
            Err(ManifestError::UnsupportedVersion)
        );
    }

    #[test]
    fn parses_ormf_v1_1_model_config_reference_and_rejects_wrong_block() {
        let (mut bytes, mut directory) = valid_fixture();
        bytes[6..8].copy_from_slice(&1_u16.to_le_bytes());
        bytes[68..72].copy_from_slice(&4_u32.to_le_bytes());
        directory.push(directory_entry(BLOCK_MODEL_CONFIG, CODEC_RAW, 0, 32, 32));

        let parsed = ModelManifest::parse(&bytes, &directory).expect("valid ORMF 1.1");
        assert_eq!(parsed.schema_minor, 1);
        assert_eq!(parsed.model_config_block_index, Some(4));

        let mut wrong = directory.clone();
        wrong[4].block_kind = BLOCK_TENSOR_DATA;
        assert_eq!(
            ModelManifest::parse(&bytes, &wrong),
            Err(ManifestError::InvalidModelConfigBlock)
        );

        let mut nonzero_reserved = bytes;
        nonzero_reserved[79] = 1;
        assert_eq!(
            ModelManifest::parse(&nonzero_reserved, &directory),
            Err(ManifestError::NonZeroReserved)
        );
    }

    #[test]
    fn rejects_noncanonical_tensor_ids_and_duplicate_block_references() {
        let (mut bytes, mut directory) = valid_fixture();
        let mut second = bytes[MANIFEST_HEADER_LEN..].to_vec();
        second[0..4].copy_from_slice(&2_u32.to_le_bytes());
        let record = MANIFEST_HEADER_LEN + TENSOR_DESCRIPTOR_LEN;
        bytes.extend_from_slice(&second);
        bytes[48..52].copy_from_slice(&2_u32.to_le_bytes());
        bytes[60..68].copy_from_slice(&8_u64.to_le_bytes());
        directory[0].stored_length = bytes.len() as u64;
        directory[0].unpacked_length = bytes.len() as u64;

        assert_eq!(
            ModelManifest::parse(&bytes, &directory),
            Err(ManifestError::DuplicateTensorBlock)
        );

        bytes[record..record + 4].copy_from_slice(&1_u32.to_le_bytes());
        assert_eq!(
            ModelManifest::parse(&bytes, &directory),
            Err(ManifestError::TensorIdsNotCanonical)
        );
    }

    #[test]
    fn rejects_shape_and_tensor_storage_mismatches() {
        let (mut bytes, directory) = valid_fixture();
        let record = MANIFEST_HEADER_LEN;
        bytes[record + 16..record + 20].copy_from_slice(&3_u32.to_le_bytes());
        assert_eq!(
            ModelManifest::parse(&bytes, &directory),
            Err(ManifestError::ElementCountMismatch)
        );

        let (bytes, mut directory) = valid_fixture();
        directory[3].unpacked_length = 12;
        assert_eq!(
            ModelManifest::parse(&bytes, &directory),
            Err(ManifestError::TensorLengthMismatch)
        );
    }

    #[test]
    fn rejects_missing_tokenizer_and_wrong_tensor_block_kind() {
        let (bytes, mut directory) = valid_fixture();
        directory[1].block_kind = BLOCK_TENSOR_DATA;
        assert_eq!(
            ModelManifest::parse(&bytes, &directory),
            Err(ManifestError::InvalidTokenizerBlock)
        );

        let (bytes, mut directory) = valid_fixture();
        directory[3].block_kind = BLOCK_TOKEN_VOCAB;
        assert_eq!(
            ModelManifest::parse(&bytes, &directory),
            Err(ManifestError::WrongTensorBlockKind)
        );
    }

    #[test]
    fn rejects_parameter_count_mismatch_and_nonzero_reserved_bytes() {
        let (mut bytes, directory) = valid_fixture();
        bytes[60..68].copy_from_slice(&99_u64.to_le_bytes());
        assert_eq!(
            ModelManifest::parse(&bytes, &directory),
            Err(ManifestError::ParameterCountMismatch)
        );

        let (mut bytes, directory) = valid_fixture();
        bytes[79] = 1;
        assert_eq!(
            ModelManifest::parse(&bytes, &directory),
            Err(ManifestError::NonZeroReserved)
        );
    }

    #[test]
    fn validates_scale_tensor_references_and_f32_type() {
        let (mut bytes, mut directory) = valid_fixture();
        bytes.resize(MANIFEST_HEADER_LEN + 2 * TENSOR_DESCRIPTOR_LEN, 0);
        bytes[48..52].copy_from_slice(&2_u32.to_le_bytes());
        bytes[60..68].copy_from_slice(&5_u64.to_le_bytes());
        bytes[MANIFEST_HEADER_LEN + 36..MANIFEST_HEADER_LEN + 40]
            .copy_from_slice(&2_u32.to_le_bytes());

        let second = MANIFEST_HEADER_LEN + TENSOR_DESCRIPTOR_LEN;
        bytes[second..second + 4].copy_from_slice(&2_u32.to_le_bytes());
        bytes[second + 4..second + 8].copy_from_slice(&4_u32.to_le_bytes());
        bytes[second + 8] = TensorDType::F32 as u8;
        bytes[second + 10] = 1;
        bytes[second + 12..second + 16].copy_from_slice(&1_u32.to_le_bytes());
        bytes[second + 28..second + 36].copy_from_slice(&1_u64.to_le_bytes());
        bytes[second + 36..second + 40].copy_from_slice(&NO_SCALE_TENSOR.to_le_bytes());

        directory[0].stored_length = bytes.len() as u64;
        directory[0].unpacked_length = bytes.len() as u64;
        directory.push(directory_entry(BLOCK_TENSOR_DATA, CODEC_RAW, 0, 4, 4));

        let parsed = ModelManifest::parse(&bytes, &directory).expect("valid scale reference");
        assert_eq!(
            parsed
                .find_tensor(1)
                .expect("weight tensor")
                .scale_tensor_id,
            2
        );

        let mut wrong_dtype = bytes.clone();
        wrong_dtype[second + 8] = TensorDType::I8 as u8;
        let mut wrong_dtype_directory = directory.clone();
        wrong_dtype_directory[4].unpacked_length = 1;
        wrong_dtype_directory[4].stored_length = 1;
        assert_eq!(
            ModelManifest::parse(&wrong_dtype, &wrong_dtype_directory),
            Err(ManifestError::InvalidScaleTensor)
        );

        let mut missing_scale = bytes;
        missing_scale[MANIFEST_HEADER_LEN + 36..MANIFEST_HEADER_LEN + 40]
            .copy_from_slice(&99_u32.to_le_bytes());
        assert_eq!(
            ModelManifest::parse(&missing_scale, &directory),
            Err(ManifestError::InvalidScaleTensor)
        );
    }

    #[test]
    fn rejects_reserved_tensor_fields_and_unknown_dtype() {
        let (mut bytes, directory) = valid_fixture();
        bytes[MANIFEST_HEADER_LEN + 40] = 1;
        assert_eq!(
            ModelManifest::parse(&bytes, &directory),
            Err(ManifestError::NonZeroReserved)
        );

        let (mut bytes, directory) = valid_fixture();
        bytes[MANIFEST_HEADER_LEN + 8] = 99;
        assert_eq!(
            ModelManifest::parse(&bytes, &directory),
            Err(ManifestError::UnsupportedTensorDType)
        );
    }

    #[test]
    fn accepts_bf16_raw_tensor_storage_only_in_ormf_v1_2() {
        let (mut bytes, mut directory) = valid_fixture();
        let record = MANIFEST_HEADER_LEN;
        bytes[6..8].copy_from_slice(&2_u16.to_le_bytes());
        bytes[68..72].copy_from_slice(&4_u32.to_le_bytes());
        bytes[record + 8] = TensorDType::Bf16 as u8;
        directory[3].stored_length = 8;
        directory[3].unpacked_length = 8;
        directory.push(directory_entry(BLOCK_MODEL_CONFIG, CODEC_RAW, 0, 32, 32));

        let parsed = ModelManifest::parse(&bytes, &directory).expect("BF16 raw tensor");
        assert_eq!(parsed.schema_minor, 2);
        assert_eq!(
            parsed.tensor(0).expect("tensor descriptor").dtype,
            TensorDType::Bf16
        );

        let mut wrong_length = directory.clone();
        wrong_length[3].stored_length = 16;
        wrong_length[3].unpacked_length = 16;
        assert_eq!(
            ModelManifest::parse(&bytes, &wrong_length),
            Err(ManifestError::TensorLengthMismatch)
        );

        let mut old_schema = bytes;
        old_schema[6..8].copy_from_slice(&1_u16.to_le_bytes());
        assert_eq!(
            ModelManifest::parse(&old_schema, &directory),
            Err(ManifestError::UnsupportedTensorDType)
        );
    }

    #[test]
    fn accepts_ternary_tensor_block_layout() {
        let (mut bytes, mut directory) = valid_fixture();
        let record = MANIFEST_HEADER_LEN;
        bytes[record + 8] = TensorDType::Ternary as u8;
        bytes[record + 9] = 1;
        bytes[record + 16..record + 20].copy_from_slice(&2_u32.to_le_bytes());
        bytes[record + 28..record + 36].copy_from_slice(&4_u64.to_le_bytes());
        directory[3].codec = CODEC_TERNARY5;
        directory[3].quantization = 1;
        directory[3].stored_length = 1;
        directory[3].unpacked_length = 4;

        let manifest = ModelManifest::parse(&bytes, &directory).expect("ternary descriptor");
        assert_eq!(
            manifest.tensor(0).expect("tensor").dtype,
            TensorDType::Ternary
        );
    }

    #[test]
    fn serializes_and_reloads_v1_0_manifest() {
        let (source, directory) = valid_fixture();
        let parsed_source = ModelManifest::parse(&source, &directory).expect("source manifest");
        let tensor = parsed_source.tensor(0).expect("tensor descriptor");
        let encoded = serialize_manifest(
            ManifestSpec {
                schema_minor: 0,
                architecture_id: "ORION_TEST_V1",
                vocabulary_size: 128,
                hidden_size: 16,
                layer_count: 2,
                max_context: 64,
                tokenizer_block_index: 1,
                vocabulary_block_index: 2,
                model_config_block_index: None,
                tensors: &[tensor],
            },
            &directory,
        )
        .expect("serialize manifest");

        assert_eq!(encoded, source);
        let reloaded = ModelManifest::parse(&encoded, &directory).expect("reload manifest");
        assert_eq!(reloaded.architecture_id, "ORION_TEST_V1");
        assert_eq!(reloaded.parameter_count, 4);
        assert_eq!(reloaded.tensor(0), Some(tensor));
    }

    #[test]
    fn serializes_and_reloads_v1_1_with_model_config() {
        let (source, mut directory) = valid_fixture();
        let parsed_source = ModelManifest::parse(&source, &directory).expect("source manifest");
        let tensor = parsed_source.tensor(0).expect("tensor descriptor");
        directory.push(directory_entry(BLOCK_MODEL_CONFIG, CODEC_RAW, 0, 32, 32));
        let encoded = serialize_manifest(
            ManifestSpec {
                schema_minor: 1,
                architecture_id: "ORION_TEST_V1",
                vocabulary_size: 128,
                hidden_size: 16,
                layer_count: 2,
                max_context: 64,
                tokenizer_block_index: 1,
                vocabulary_block_index: 2,
                model_config_block_index: Some(4),
                tensors: &[tensor],
            },
            &directory,
        )
        .expect("serialize manifest");

        let reloaded = ModelManifest::parse(&encoded, &directory).expect("reload manifest");
        assert_eq!(reloaded.schema_minor, 1);
        assert_eq!(reloaded.model_config_block_index, Some(4));
        assert_eq!(reloaded.parameter_count, 4);
    }

    #[test]
    fn serializer_rejects_invalid_architecture_schema_and_directory() {
        let (source, directory) = valid_fixture();
        let tensor = ModelManifest::parse(&source, &directory)
            .expect("source manifest")
            .tensor(0)
            .expect("tensor descriptor");
        let mut spec = ManifestSpec {
            schema_minor: 0,
            architecture_id: "ORION_TEST_V1",
            vocabulary_size: 128,
            hidden_size: 16,
            layer_count: 2,
            max_context: 64,
            tokenizer_block_index: 1,
            vocabulary_block_index: 2,
            model_config_block_index: None,
            tensors: &[tensor],
        };

        spec.architecture_id = "invalid lowercase";
        assert_eq!(
            serialize_manifest(spec, &directory),
            Err(ManifestError::InvalidArchitectureId)
        );

        spec.architecture_id = "ORION_TEST_V1";
        spec.schema_minor = 0;
        spec.model_config_block_index = Some(4);
        assert_eq!(
            serialize_manifest(spec, &directory),
            Err(ManifestError::InvalidModelConfigBlock)
        );

        spec.schema_minor = 0;
        spec.model_config_block_index = None;
        let mut bad_directory = directory.clone();
        bad_directory[3].stored_length = 4;
        assert_eq!(
            serialize_manifest(spec, &bad_directory),
            Err(ManifestError::TensorLengthMismatch)
        );
    }
}
