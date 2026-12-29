//! Carga por bloques de modelos ORION Decoder Baseline desde ORX.
//!
//! El loader conserva TERNARY5 empaquetado en storage del llamador y solo
//! expande a F32 normas y escalas. Las proyecciones se ejecutan directamente
//! sobre los bytes ternarios durante la inferencia.

#![forbid(unsafe_code)]

use core::fmt;
use std::io::{Read, Seek};

use orion_tokenizer::{SpecialTokenKind, Tokenizer, TokenizerError};
use orx_format::{
    reader::OrxReader, DirectoryEntry, ParseError, BLOCK_MANIFEST, BLOCK_MODEL_CONFIG,
    BLOCK_TENSOR_DATA, CODEC_RAW, CODEC_TERNARY5,
};

use crate::attention::RopeLayout;
use crate::decoder_layer::DecoderLayerWeights;
use crate::decoder_model::{DecoderModelConfig, DecoderModelWeights};
use crate::kv_cache::{kv_cache_required_bytes, kv_cache_required_elements, KvCacheError};
use crate::linear::MatrixWeights;
use crate::manifest::{
    ManifestError, ModelManifest, TensorDType, TensorDescriptor, NO_SCALE_TENSOR,
};

pub const ORION_DECODER_ARCHITECTURE_ID: &str = "ORION_DECODER_V1";
pub const DECODER_CONFIG_MAGIC: [u8; 4] = *b"ODC\0";
pub const DECODER_CONFIG_BLOCK_LEN: usize = 32;
const BLOCK_TOKENIZER: u16 = 0x0003;
const BLOCK_TOKEN_VOCAB: u16 = 0x0004;

/// Capacidades mínimas del loader y de una sesión de inferencia.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderLoadRequirements {
    pub manifest_buffer_bytes: usize,
    pub config_buffer_bytes: usize,
    pub tokenizer_buffer_bytes: usize,
    pub vocabulary_buffer_bytes: usize,
    /// Mayor bloque individual almacenado que debe leerse.
    pub tensor_buffer_bytes: usize,
    /// Cantidad de elementos F32 (normas y escalas; no incluye matrices TERNARY5).
    pub weight_buffer_elements: usize,
    pub weight_buffer_bytes: usize,
    /// Cantidad de bytes para todas las matrices TERNARY5 empaquetadas.
    pub packed_weight_buffer_bytes: usize,
    pub kv_buffer_elements_each: usize,
    pub kv_cache_bytes_total: usize,
    pub scratch_f32_elements: usize,
    pub scratch_f64_elements: usize,
    pub scratch_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelLoadError {
    MissingBlock,
    DuplicateBlock,
    InvalidBlock,
    BufferTooSmall,
    WeightBufferLengthMismatch,
    PackedWeightBufferLengthMismatch,
    UnsupportedArchitecture,
    UnsupportedManifestRevision,
    InvalidModelConfig,
    InvalidModelDimensions,
    TensorCountMismatch,
    MissingTensor,
    TensorShapeMismatch,
    UnsupportedTensorEncoding,
    ParameterCountMismatch,
    NonFiniteWeight,
    MissingEosToken,
    SizeOverflow,
    AllocationFailed,
    Orx(ParseError),
    Manifest(ManifestError),
    Tokenizer(TokenizerError),
    KvCache(KvCacheError),
}

impl fmt::Display for ModelLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ModelLoadError {}

impl From<ParseError> for ModelLoadError {
    fn from(error: ParseError) -> Self {
        Self::Orx(error)
    }
}
impl From<ManifestError> for ModelLoadError {
    fn from(error: ManifestError) -> Self {
        Self::Manifest(error)
    }
}
impl From<TokenizerError> for ModelLoadError {
    fn from(error: TokenizerError) -> Self {
        Self::Tokenizer(error)
    }
}
impl From<KvCacheError> for ModelLoadError {
    fn from(error: KvCacheError) -> Self {
        Self::KvCache(error)
    }
}

/// Vistas de pesos que permanecen en buffers caller-owned.
pub struct LoadedDecoderWeights<'a> {
    pub token_embeddings: MatrixWeights<'a>,
    pub final_norm: &'a [f32],
    pub layers: Vec<DecoderLayerWeights<'a>>,
}

impl LoadedDecoderWeights<'_> {
    pub fn as_decoder_weights(&self) -> DecoderModelWeights<'_> {
        DecoderModelWeights {
            token_embeddings: self.token_embeddings,
            final_norm: self.final_norm,
            layers: &self.layers,
        }
    }
}

pub struct LoadedDecoderArtifact<'weights, 'manifest, 'tokenizer> {
    pub config: DecoderModelConfig,
    pub manifest: ModelManifest<'manifest>,
    pub tokenizer: Tokenizer<'tokenizer>,
    pub weights: LoadedDecoderWeights<'weights>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: u32,
    pub requirements: DecoderLoadRequirements,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StorageKind {
    F32,
    Ternary5,
}

#[derive(Debug, Clone, Copy)]
struct TensorStorageRange {
    tensor_id: u32,
    kind: StorageKind,
    offset: usize,
    length: usize,
}

/// Inspecciona metadatos y calcula los buffers exactos sin cargar matrices.
/// Las longitudes F32 y packed se devuelven por separado para evitar expansión.
pub fn inspect_decoder_load_requirements<R: Read + Seek>(
    reader: &mut OrxReader<R>,
    manifest_buffer: &mut [u8],
    config_buffer: &mut [u8],
) -> Result<DecoderLoadRequirements, ModelLoadError> {
    let manifest_index = find_unique_block(reader.entries(), BLOCK_MANIFEST)?;
    let manifest_len =
        read_raw_checked_block(reader, manifest_index, BLOCK_MANIFEST, manifest_buffer)?;
    let manifest = ModelManifest::parse(&manifest_buffer[..manifest_len], reader.entries())?;
    let config_index = manifest
        .model_config_block_index
        .ok_or(ModelLoadError::UnsupportedManifestRevision)?;
    if find_unique_block(reader.entries(), BLOCK_MODEL_CONFIG)? != config_index as usize
        || find_unique_block(reader.entries(), BLOCK_TOKENIZER)?
            != manifest.tokenizer_block_index as usize
        || find_unique_block(reader.entries(), BLOCK_TOKEN_VOCAB)?
            != manifest.vocabulary_block_index as usize
    {
        return Err(ModelLoadError::InvalidBlock);
    }
    let config_len = read_raw_checked_block(
        reader,
        config_index as usize,
        BLOCK_MODEL_CONFIG,
        config_buffer,
    )?;
    let config = parse_decoder_config(&config_buffer[..config_len], &manifest)?;
    validate_decoder_tensor_map(&manifest, reader.entries(), config)?;

    let tokenizer_entry = checked_metadata_entry(
        reader.entries(),
        manifest.tokenizer_block_index as usize,
        BLOCK_TOKENIZER,
    )?;
    let vocabulary_entry = checked_metadata_entry(
        reader.entries(),
        manifest.vocabulary_block_index as usize,
        BLOCK_TOKEN_VOCAB,
    )?;

    let mut tensor_buffer_bytes = 0_usize;
    let mut weight_buffer_elements = 0_usize;
    let mut packed_weight_buffer_bytes = 0_usize;
    for index in 0..manifest.tensor_count as usize {
        let tensor = manifest
            .tensor(index)
            .ok_or(ModelLoadError::MissingTensor)?;
        let entry = reader
            .entries()
            .get(tensor.block_index as usize)
            .ok_or(ModelLoadError::InvalidBlock)?;
        validate_tensor_block(tensor, entry)?;
        let stored =
            usize::try_from(entry.stored_length).map_err(|_| ModelLoadError::SizeOverflow)?;
        tensor_buffer_bytes = tensor_buffer_bytes.max(stored);
        match tensor.dtype {
            TensorDType::F32 => {
                let count = usize::try_from(tensor.element_count)
                    .map_err(|_| ModelLoadError::SizeOverflow)?;
                weight_buffer_elements = weight_buffer_elements
                    .checked_add(count)
                    .ok_or(ModelLoadError::SizeOverflow)?;
            }
            TensorDType::Ternary => {
                packed_weight_buffer_bytes = packed_weight_buffer_bytes
                    .checked_add(stored)
                    .ok_or(ModelLoadError::SizeOverflow)?;
            }
            _ => return Err(ModelLoadError::UnsupportedTensorEncoding),
        }
    }

    let hidden = config.layer.hidden_size;
    let kv_width = config
        .layer
        .kv_heads
        .checked_mul(config.layer.head_dim)
        .ok_or(ModelLoadError::SizeOverflow)?;
    let layers = usize::try_from(manifest.layer_count).map_err(|_| ModelLoadError::SizeOverflow)?;
    let weight_buffer_bytes = weight_buffer_elements
        .checked_mul(core::mem::size_of::<f32>())
        .ok_or(ModelLoadError::SizeOverflow)?;
    let kv_buffer_elements_each = kv_cache_required_elements(
        layers,
        config.max_context,
        config.layer.kv_heads,
        config.layer.head_dim,
    )?;
    let kv_cache_bytes_total = kv_cache_required_bytes(
        layers,
        config.max_context,
        config.layer.kv_heads,
        config.layer.head_dim,
    )?;
    let scratch_f32_elements = hidden
        .checked_mul(6)
        .and_then(|value| value.checked_add(kv_width.checked_mul(2)?))
        .and_then(|value| value.checked_add(config.layer.intermediate_size.checked_mul(2)?))
        .ok_or(ModelLoadError::SizeOverflow)?;
    let scratch_f64_elements = config.max_context;
    let scratch_bytes = scratch_f32_elements
        .checked_mul(core::mem::size_of::<f32>())
        .and_then(|value| {
            scratch_f64_elements
                .checked_mul(core::mem::size_of::<f64>())
                .and_then(|scores| value.checked_add(scores))
        })
        .ok_or(ModelLoadError::SizeOverflow)?;

    Ok(DecoderLoadRequirements {
        manifest_buffer_bytes: manifest_len,
        config_buffer_bytes: config_len,
        tokenizer_buffer_bytes: usize::try_from(tokenizer_entry.stored_length)
            .map_err(|_| ModelLoadError::SizeOverflow)?,
        vocabulary_buffer_bytes: usize::try_from(vocabulary_entry.stored_length)
            .map_err(|_| ModelLoadError::SizeOverflow)?,
        tensor_buffer_bytes,
        weight_buffer_elements,
        weight_buffer_bytes,
        packed_weight_buffer_bytes,
        kv_buffer_elements_each,
        kv_cache_bytes_total,
        scratch_f32_elements,
        scratch_f64_elements,
        scratch_bytes,
    })
}

/// Carga F32 y TERNARY5 en almacenamientos separados. Las matrices ternarias no
/// se expanden: el decoder conserva sus bytes packed y una escala F32 por fila.
#[allow(clippy::too_many_arguments)]
pub fn load_decoder_artifact<'weights, 'manifest, 'tokenizer, R: Read + Seek>(
    reader: &mut OrxReader<R>,
    manifest_buffer: &'manifest mut [u8],
    config_buffer: &mut [u8],
    tokenizer_buffer: &'tokenizer mut [u8],
    vocabulary_buffer: &'tokenizer mut [u8],
    tensor_buffer: &mut [u8],
    weight_storage: &'weights mut [f32],
    packed_weight_storage: &'weights mut [u8],
) -> Result<LoadedDecoderArtifact<'weights, 'manifest, 'tokenizer>, ModelLoadError> {
    let requirements = inspect_decoder_load_requirements(reader, manifest_buffer, config_buffer)?;
    if weight_storage.len() != requirements.weight_buffer_elements {
        return Err(ModelLoadError::WeightBufferLengthMismatch);
    }
    if packed_weight_storage.len() != requirements.packed_weight_buffer_bytes {
        return Err(ModelLoadError::PackedWeightBufferLengthMismatch);
    }
    if tensor_buffer.len() < requirements.tensor_buffer_bytes {
        return Err(ModelLoadError::BufferTooSmall);
    }

    let manifest = ModelManifest::parse(
        &manifest_buffer[..requirements.manifest_buffer_bytes],
        reader.entries(),
    )?;
    let config = parse_decoder_config(
        &config_buffer[..requirements.config_buffer_bytes],
        &manifest,
    )?;
    let tokenizer_len = read_raw_checked_block(
        reader,
        manifest.tokenizer_block_index as usize,
        BLOCK_TOKENIZER,
        tokenizer_buffer,
    )?;
    let vocabulary_len = read_raw_checked_block(
        reader,
        manifest.vocabulary_block_index as usize,
        BLOCK_TOKEN_VOCAB,
        vocabulary_buffer,
    )?;
    let tokenizer = Tokenizer::parse(
        &tokenizer_buffer[..tokenizer_len],
        &vocabulary_buffer[..vocabulary_len],
    )?;
    if tokenizer.vocab_size() != manifest.vocabulary_size {
        return Err(ModelLoadError::InvalidModelConfig);
    }
    let bos_token_id = tokenizer.special_token_id(SpecialTokenKind::Bos);
    let eos_token_id = tokenizer
        .special_token_id(SpecialTokenKind::Eos)
        .ok_or(ModelLoadError::MissingEosToken)?;

    let mut ranges = Vec::new();
    ranges
        .try_reserve_exact(manifest.tensor_count as usize)
        .map_err(|_| ModelLoadError::AllocationFailed)?;
    let mut float_cursor = 0_usize;
    let mut packed_cursor = 0_usize;
    for index in 0..manifest.tensor_count as usize {
        let tensor = manifest
            .tensor(index)
            .ok_or(ModelLoadError::MissingTensor)?;
        let entry = reader
            .entries()
            .get(tensor.block_index as usize)
            .copied()
            .ok_or(ModelLoadError::InvalidBlock)?;
        validate_tensor_block(tensor, &entry)?;
        let block_len =
            usize::try_from(entry.stored_length).map_err(|_| ModelLoadError::SizeOverflow)?;
        if block_len > tensor_buffer.len() {
            return Err(ModelLoadError::BufferTooSmall);
        }
        reader.read_block_into(tensor.block_index as usize, &mut tensor_buffer[..block_len])?;
        match tensor.dtype {
            TensorDType::F32 => {
                let elements = usize::try_from(tensor.element_count)
                    .map_err(|_| ModelLoadError::SizeOverflow)?;
                let end = float_cursor
                    .checked_add(elements)
                    .ok_or(ModelLoadError::SizeOverflow)?;
                let target = weight_storage
                    .get_mut(float_cursor..end)
                    .ok_or(ModelLoadError::WeightBufferLengthMismatch)?;
                if block_len
                    != elements
                        .checked_mul(4)
                        .ok_or(ModelLoadError::SizeOverflow)?
                {
                    return Err(ModelLoadError::UnsupportedTensorEncoding);
                }
                for (value, bytes) in target
                    .iter_mut()
                    .zip(tensor_buffer[..block_len].chunks_exact(4))
                {
                    *value = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    if !value.is_finite() {
                        return Err(ModelLoadError::NonFiniteWeight);
                    }
                }
                ranges.push(TensorStorageRange {
                    tensor_id: tensor.tensor_id,
                    kind: StorageKind::F32,
                    offset: float_cursor,
                    length: elements,
                });
                float_cursor = end;
            }
            TensorDType::Ternary => {
                let end = packed_cursor
                    .checked_add(block_len)
                    .ok_or(ModelLoadError::SizeOverflow)?;
                let target = packed_weight_storage
                    .get_mut(packed_cursor..end)
                    .ok_or(ModelLoadError::PackedWeightBufferLengthMismatch)?;
                target.copy_from_slice(&tensor_buffer[..block_len]);
                ranges.push(TensorStorageRange {
                    tensor_id: tensor.tensor_id,
                    kind: StorageKind::Ternary5,
                    offset: packed_cursor,
                    length: block_len,
                });
                packed_cursor = end;
            }
            _ => return Err(ModelLoadError::UnsupportedTensorEncoding),
        }
    }
    if float_cursor != weight_storage.len() || packed_cursor != packed_weight_storage.len() {
        return Err(ModelLoadError::WeightBufferLengthMismatch);
    }

    let weights = build_loaded_weights(weight_storage, packed_weight_storage, &ranges, &manifest)?;
    Ok(LoadedDecoderArtifact {
        config,
        manifest,
        tokenizer,
        weights,
        bos_token_id,
        eos_token_id,
        requirements,
    })
}

fn build_loaded_weights<'a>(
    float_storage: &'a [f32],
    packed_storage: &'a [u8],
    ranges: &[TensorStorageRange],
    manifest: &ModelManifest<'_>,
) -> Result<LoadedDecoderWeights<'a>, ModelLoadError> {
    let token_embeddings =
        matrix_from_storage(1, 3, ranges, float_storage, packed_storage, manifest)?;
    let final_norm = f32_from_storage(2, ranges, float_storage)?;
    let layer_count =
        usize::try_from(manifest.layer_count).map_err(|_| ModelLoadError::SizeOverflow)?;
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(layer_count)
        .map_err(|_| ModelLoadError::AllocationFailed)?;
    for layer_index in 0..layer_count {
        let base = 16_u32
            .checked_add(
                u32::try_from(layer_index)
                    .map_err(|_| ModelLoadError::SizeOverflow)?
                    .checked_mul(16)
                    .ok_or(ModelLoadError::SizeOverflow)?,
            )
            .ok_or(ModelLoadError::SizeOverflow)?;
        let attention_norm = f32_from_storage(base, ranges, float_storage)?;
        let ffn_norm = f32_from_storage(base + 5, ranges, float_storage)?;
        let query_projection = matrix_from_storage(
            base + 1,
            base + 9,
            ranges,
            float_storage,
            packed_storage,
            manifest,
        )?;
        let key_projection = matrix_from_storage(
            base + 2,
            base + 10,
            ranges,
            float_storage,
            packed_storage,
            manifest,
        )?;
        let value_projection = matrix_from_storage(
            base + 3,
            base + 11,
            ranges,
            float_storage,
            packed_storage,
            manifest,
        )?;
        let attention_output = matrix_from_storage(
            base + 4,
            base + 12,
            ranges,
            float_storage,
            packed_storage,
            manifest,
        )?;
        let gate_projection = matrix_from_storage(
            base + 6,
            base + 13,
            ranges,
            float_storage,
            packed_storage,
            manifest,
        )?;
        let up_projection = matrix_from_storage(
            base + 7,
            base + 14,
            ranges,
            float_storage,
            packed_storage,
            manifest,
        )?;
        let down_projection = matrix_from_storage(
            base + 8,
            base + 15,
            ranges,
            float_storage,
            packed_storage,
            manifest,
        )?;
        layers.push(DecoderLayerWeights {
            attention_norm,
            query_projection,
            key_projection,
            value_projection,
            query_bias: None,
            key_bias: None,
            value_bias: None,
            ffn_norm,
            attention_output,
            gate_projection,
            up_projection,
            down_projection,
        });
    }
    Ok(LoadedDecoderWeights {
        token_embeddings,
        final_norm,
        layers,
    })
}

fn matrix_from_storage<'a>(
    tensor_id: u32,
    expected_scale_id: u32,
    ranges: &[TensorStorageRange],
    float_storage: &'a [f32],
    packed_storage: &'a [u8],
    manifest: &ModelManifest<'_>,
) -> Result<MatrixWeights<'a>, ModelLoadError> {
    let tensor = manifest
        .find_tensor(tensor_id)
        .ok_or(ModelLoadError::MissingTensor)?;
    let range = ranges
        .iter()
        .find(|range| range.tensor_id == tensor_id)
        .ok_or(ModelLoadError::MissingTensor)?;
    match (tensor.dtype, range.kind) {
        (TensorDType::F32, StorageKind::F32) => {
            if tensor.scale_tensor_id != NO_SCALE_TENSOR {
                return Err(ModelLoadError::UnsupportedTensorEncoding);
            }
            let end = range
                .offset
                .checked_add(range.length)
                .ok_or(ModelLoadError::SizeOverflow)?;
            Ok(MatrixWeights::F32(
                float_storage
                    .get(range.offset..end)
                    .ok_or(ModelLoadError::WeightBufferLengthMismatch)?,
            ))
        }
        (TensorDType::Ternary, StorageKind::Ternary5) => {
            if tensor.scale_tensor_id != expected_scale_id {
                return Err(ModelLoadError::UnsupportedTensorEncoding);
            }
            let packed_end = range
                .offset
                .checked_add(range.length)
                .ok_or(ModelLoadError::SizeOverflow)?;
            let packed = packed_storage
                .get(range.offset..packed_end)
                .ok_or(ModelLoadError::PackedWeightBufferLengthMismatch)?;
            let row_scales = f32_from_storage(expected_scale_id, ranges, float_storage)?;
            Ok(MatrixWeights::Ternary5 { packed, row_scales })
        }
        _ => Err(ModelLoadError::UnsupportedTensorEncoding),
    }
}

fn f32_from_storage<'a>(
    tensor_id: u32,
    ranges: &[TensorStorageRange],
    float_storage: &'a [f32],
) -> Result<&'a [f32], ModelLoadError> {
    let range = ranges
        .iter()
        .find(|range| range.tensor_id == tensor_id)
        .ok_or(ModelLoadError::MissingTensor)?;
    if range.kind != StorageKind::F32 {
        return Err(ModelLoadError::UnsupportedTensorEncoding);
    }
    let end = range
        .offset
        .checked_add(range.length)
        .ok_or(ModelLoadError::SizeOverflow)?;
    float_storage
        .get(range.offset..end)
        .ok_or(ModelLoadError::WeightBufferLengthMismatch)
}

fn validate_decoder_tensor_map(
    manifest: &ModelManifest<'_>,
    directory: &[DirectoryEntry],
    config: DecoderModelConfig,
) -> Result<(), ModelLoadError> {
    if manifest.architecture_id != ORION_DECODER_ARCHITECTURE_ID {
        return Err(ModelLoadError::UnsupportedArchitecture);
    }
    let hidden =
        u32::try_from(config.layer.hidden_size).map_err(|_| ModelLoadError::SizeOverflow)?;
    let kv_width = u32::try_from(
        config
            .layer
            .kv_heads
            .checked_mul(config.layer.head_dim)
            .ok_or(ModelLoadError::SizeOverflow)?,
    )
    .map_err(|_| ModelLoadError::SizeOverflow)?;
    let intermediate =
        u32::try_from(config.layer.intermediate_size).map_err(|_| ModelLoadError::SizeOverflow)?;
    let vocabulary =
        u32::try_from(config.vocabulary_size).map_err(|_| ModelLoadError::SizeOverflow)?;

    let mut expected_count = 2_u32
        .checked_add(
            manifest
                .layer_count
                .checked_mul(9)
                .ok_or(ModelLoadError::SizeOverflow)?,
        )
        .ok_or(ModelLoadError::SizeOverflow)?;
    let mut parameter_sum = 0_u64;
    validate_norm_tensor(
        manifest,
        directory,
        2,
        [hidden, 0, 0, 0],
        &mut parameter_sum,
    )?;
    validate_matrix_tensor(
        manifest,
        directory,
        MatrixTensorSpec {
            tensor_id: 1,
            dimensions: [vocabulary, hidden, 0, 0],
            rank: 2,
            scale_tensor_id: 3,
        },
        &mut expected_count,
        &mut parameter_sum,
    )?;

    for layer_index in 0..manifest.layer_count {
        let base = 16_u32
            .checked_add(
                layer_index
                    .checked_mul(16)
                    .ok_or(ModelLoadError::SizeOverflow)?,
            )
            .ok_or(ModelLoadError::SizeOverflow)?;
        validate_norm_tensor(
            manifest,
            directory,
            base,
            [hidden, 0, 0, 0],
            &mut parameter_sum,
        )?;
        validate_norm_tensor(
            manifest,
            directory,
            base + 5,
            [hidden, 0, 0, 0],
            &mut parameter_sum,
        )?;
        for (offset, dimensions, scale_offset) in [
            (1, [hidden, hidden, 0, 0], 9),
            (2, [kv_width, hidden, 0, 0], 10),
            (3, [kv_width, hidden, 0, 0], 11),
            (4, [hidden, hidden, 0, 0], 12),
            (6, [intermediate, hidden, 0, 0], 13),
            (7, [intermediate, hidden, 0, 0], 14),
            (8, [hidden, intermediate, 0, 0], 15),
        ] {
            validate_matrix_tensor(
                manifest,
                directory,
                MatrixTensorSpec {
                    tensor_id: base + offset,
                    dimensions,
                    rank: 2,
                    scale_tensor_id: base + scale_offset,
                },
                &mut expected_count,
                &mut parameter_sum,
            )?;
        }
    }

    if manifest.tensor_count != expected_count {
        return Err(ModelLoadError::TensorCountMismatch);
    }
    let mut expected_parameter_count = 0_u64;
    for index in 0..manifest.tensor_count as usize {
        let tensor = manifest
            .tensor(index)
            .ok_or(ModelLoadError::MissingTensor)?;
        if !is_expected_tensor_id(tensor.tensor_id, manifest)? {
            return Err(ModelLoadError::MissingTensor);
        }
        expected_parameter_count = expected_parameter_count
            .checked_add(tensor.element_count)
            .ok_or(ModelLoadError::SizeOverflow)?;
    }
    if parameter_sum != expected_parameter_count || parameter_sum != manifest.parameter_count {
        return Err(ModelLoadError::ParameterCountMismatch);
    }
    Ok(())
}

fn is_expected_tensor_id(
    tensor_id: u32,
    manifest: &ModelManifest<'_>,
) -> Result<bool, ModelLoadError> {
    if tensor_id == 1 || tensor_id == 2 {
        return Ok(true);
    }
    if tensor_id == 3 {
        return Ok(manifest
            .find_tensor(1)
            .is_some_and(|tensor| tensor.dtype == TensorDType::Ternary));
    }
    if tensor_id < 16 {
        return Ok(false);
    }
    let layer_index = (tensor_id - 16) / 16;
    if layer_index >= manifest.layer_count {
        return Ok(false);
    }
    let base = 16 + layer_index * 16;
    let offset = tensor_id - base;
    if offset <= 8 {
        return Ok(true);
    }
    if (9..=15).contains(&offset) {
        let matrix_offset = offset - 8;
        let matrix_id = base
            + if matrix_offset >= 5 {
                matrix_offset + 1
            } else {
                matrix_offset
            };
        let matrix = manifest
            .find_tensor(matrix_id)
            .ok_or(ModelLoadError::MissingTensor)?;
        return Ok(matrix.dtype == TensorDType::Ternary);
    }
    Ok(false)
}

fn validate_norm_tensor(
    manifest: &ModelManifest<'_>,
    directory: &[DirectoryEntry],
    tensor_id: u32,
    dimensions: [u32; 4],
    parameter_sum: &mut u64,
) -> Result<(), ModelLoadError> {
    let tensor = manifest
        .find_tensor(tensor_id)
        .ok_or(ModelLoadError::MissingTensor)?;
    if tensor.dtype != TensorDType::F32
        || tensor.quantization != 0
        || tensor.rank != 1
        || tensor.dimensions != dimensions
        || tensor.scale_tensor_id != NO_SCALE_TENSOR
    {
        return Err(ModelLoadError::TensorShapeMismatch);
    }
    let entry = directory
        .get(tensor.block_index as usize)
        .ok_or(ModelLoadError::InvalidBlock)?;
    validate_tensor_block(tensor, entry)?;
    *parameter_sum = parameter_sum
        .checked_add(tensor.element_count)
        .ok_or(ModelLoadError::SizeOverflow)?;
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct MatrixTensorSpec {
    tensor_id: u32,
    dimensions: [u32; 4],
    rank: u8,
    scale_tensor_id: u32,
}

fn validate_matrix_tensor(
    manifest: &ModelManifest<'_>,
    directory: &[DirectoryEntry],
    spec: MatrixTensorSpec,
    expected_count: &mut u32,
    parameter_sum: &mut u64,
) -> Result<(), ModelLoadError> {
    let tensor = manifest
        .find_tensor(spec.tensor_id)
        .ok_or(ModelLoadError::MissingTensor)?;
    if tensor.rank != spec.rank || tensor.dimensions != spec.dimensions {
        return Err(ModelLoadError::TensorShapeMismatch);
    }
    let rows = usize::try_from(spec.dimensions[0]).map_err(|_| ModelLoadError::SizeOverflow)?;
    match tensor.dtype {
        TensorDType::F32 => {
            if tensor.quantization != 0 || tensor.scale_tensor_id != NO_SCALE_TENSOR {
                return Err(ModelLoadError::UnsupportedTensorEncoding);
            }
        }
        TensorDType::Ternary => {
            if tensor.quantization != 1 || tensor.scale_tensor_id != spec.scale_tensor_id {
                return Err(ModelLoadError::UnsupportedTensorEncoding);
            }
            validate_norm_tensor(
                manifest,
                directory,
                spec.scale_tensor_id,
                [
                    u32::try_from(rows).map_err(|_| ModelLoadError::SizeOverflow)?,
                    0,
                    0,
                    0,
                ],
                parameter_sum,
            )?;
            *expected_count = expected_count
                .checked_add(1)
                .ok_or(ModelLoadError::SizeOverflow)?;
        }
        _ => return Err(ModelLoadError::UnsupportedTensorEncoding),
    }
    let entry = directory
        .get(tensor.block_index as usize)
        .ok_or(ModelLoadError::InvalidBlock)?;
    validate_tensor_block(tensor, entry)?;
    *parameter_sum = parameter_sum
        .checked_add(tensor.element_count)
        .ok_or(ModelLoadError::SizeOverflow)?;
    Ok(())
}

fn validate_tensor_block(
    tensor: TensorDescriptor,
    entry: &DirectoryEntry,
) -> Result<(), ModelLoadError> {
    if entry.block_kind != BLOCK_TENSOR_DATA
        || entry.quantization != tensor.quantization
        || entry.flags != 0
        || entry.checksum_kind != 1
    {
        return Err(ModelLoadError::InvalidBlock);
    }
    match tensor.dtype {
        TensorDType::F32 if tensor.quantization == 0 && entry.codec == CODEC_RAW => {
            let bytes = tensor
                .element_count
                .checked_mul(4)
                .ok_or(ModelLoadError::SizeOverflow)?;
            if entry.stored_length != bytes || entry.unpacked_length != bytes {
                return Err(ModelLoadError::UnsupportedTensorEncoding);
            }
        }
        TensorDType::Ternary if tensor.quantization == 1 && entry.codec == CODEC_TERNARY5 => {
            let packed_len = tensor
                .element_count
                .checked_add(4)
                .ok_or(ModelLoadError::SizeOverflow)?
                / 5;
            if entry.stored_length != packed_len || entry.unpacked_length != tensor.element_count {
                return Err(ModelLoadError::UnsupportedTensorEncoding);
            }
        }
        _ => return Err(ModelLoadError::UnsupportedTensorEncoding),
    }
    Ok(())
}

fn parse_decoder_config(
    bytes: &[u8],
    manifest: &ModelManifest<'_>,
) -> Result<DecoderModelConfig, ModelLoadError> {
    if bytes.len() != DECODER_CONFIG_BLOCK_LEN
        || bytes[0..4] != DECODER_CONFIG_MAGIC
        || read_u16(bytes, 4) != 1
        || read_u16(bytes, 6) != 0
        || read_u16(bytes, 8) as usize != DECODER_CONFIG_BLOCK_LEN
        || read_u16(bytes, 10) != 0
    {
        return Err(ModelLoadError::InvalidModelConfig);
    }
    let query_heads =
        usize::try_from(read_u32(bytes, 12)).map_err(|_| ModelLoadError::SizeOverflow)?;
    let kv_heads =
        usize::try_from(read_u32(bytes, 16)).map_err(|_| ModelLoadError::SizeOverflow)?;
    let intermediate_size =
        usize::try_from(read_u32(bytes, 20)).map_err(|_| ModelLoadError::SizeOverflow)?;
    let rope_theta = f32::from_bits(read_u32(bytes, 24));
    let rms_epsilon = f32::from_bits(read_u32(bytes, 28));
    let hidden_size =
        usize::try_from(manifest.hidden_size).map_err(|_| ModelLoadError::SizeOverflow)?;
    let vocabulary_size =
        usize::try_from(manifest.vocabulary_size).map_err(|_| ModelLoadError::SizeOverflow)?;
    let max_context =
        usize::try_from(manifest.max_context).map_err(|_| ModelLoadError::SizeOverflow)?;
    if query_heads == 0
        || kv_heads == 0
        || intermediate_size == 0
        || kv_heads > query_heads
        || query_heads % kv_heads != 0
        || hidden_size % query_heads != 0
        || (hidden_size / query_heads) % 2 != 0
        || !rope_theta.is_finite()
        || rope_theta <= 0.0
        || !rms_epsilon.is_finite()
        || rms_epsilon <= 0.0
    {
        return Err(ModelLoadError::InvalidModelDimensions);
    }
    Ok(DecoderModelConfig {
        layer: crate::decoder_layer::DecoderLayerConfig {
            hidden_size,
            query_heads,
            kv_heads,
            head_dim: hidden_size / query_heads,
            intermediate_size,
            rms_epsilon,
            rope_theta,
            rope_layout: RopeLayout::Interleaved,
        },
        vocabulary_size,
        max_context,
    })
}

fn checked_metadata_entry(
    directory: &[DirectoryEntry],
    index: usize,
    expected_kind: u16,
) -> Result<&DirectoryEntry, ModelLoadError> {
    let entry = directory.get(index).ok_or(ModelLoadError::InvalidBlock)?;
    if entry.block_kind != expected_kind
        || entry.codec != CODEC_RAW
        || entry.quantization != 0
        || entry.flags != 0
        || entry.checksum_kind != 1
        || entry.stored_length != entry.unpacked_length
    {
        return Err(ModelLoadError::InvalidBlock);
    }
    Ok(entry)
}

fn find_unique_block(
    directory: &[DirectoryEntry],
    expected_kind: u16,
) -> Result<usize, ModelLoadError> {
    let mut found = None;
    for (index, entry) in directory.iter().enumerate() {
        if entry.block_kind == expected_kind && found.replace(index).is_some() {
            return Err(ModelLoadError::DuplicateBlock);
        }
    }
    found.ok_or(ModelLoadError::MissingBlock)
}

fn read_raw_checked_block<R: Read + Seek>(
    reader: &mut OrxReader<R>,
    index: usize,
    expected_kind: u16,
    buffer: &mut [u8],
) -> Result<usize, ModelLoadError> {
    let entry = *reader
        .entries()
        .get(index)
        .ok_or(ModelLoadError::InvalidBlock)?;
    if entry.block_kind != expected_kind
        || entry.codec != CODEC_RAW
        || entry.quantization != 0
        || entry.flags != 0
        || entry.checksum_kind != 1
        || entry.stored_length != entry.unpacked_length
    {
        return Err(ModelLoadError::InvalidBlock);
    }
    let length = usize::try_from(entry.stored_length).map_err(|_| ModelLoadError::SizeOverflow)?;
    if buffer.len() < length {
        return Err(ModelLoadError::BufferTooSmall);
    }
    reader.read_block_into(index, &mut buffer[..length])?;
    Ok(length)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder_model::{DecoderModelScratch, OrionDecoder};
    use crate::generation::{
        generate_into, GenerationConfig, SamplerScratch, Sampling, StopReason,
    };
    use crate::linear::MatrixWeights;
    use orx_format::{codec::encode_ternary5, sha256, DIRECTORY_ENTRY_LEN, HEADER_LEN, MAGIC};
    use std::io::Cursor;
    use std::sync::atomic::AtomicBool;

    const VOCABULARY: usize = 257;
    const HIDDEN: usize = 4;
    const INTERMEDIATE: usize = 4;
    const KV_WIDTH: usize = 2;
    const LAYERS: usize = 1;
    const CONTEXT: usize = 4;
    const F32_WEIGHT_ELEMENTS: usize = 353;
    const PACKED_WEIGHT_BYTES: usize = 210;
    const LOGICAL_PARAMETER_COUNT: u64 = 1_397;
    const TENSOR_COUNT: usize = 13;

    struct TestTensor {
        id: u32,
        dtype: TensorDType,
        quantization: u8,
        rank: u8,
        dimensions: [u32; 4],
        element_count: u64,
        scale_tensor_id: u32,
        codec: u8,
        unpacked_length: u64,
        data: Vec<u8>,
    }

    fn tokenizer_blocks() -> (Vec<u8>, Vec<u8>) {
        let mut tokenizer = vec![0_u8; 48];
        tokenizer[0..4].copy_from_slice(b"OTK\0");
        tokenizer[4..6].copy_from_slice(&1_u16.to_le_bytes());
        tokenizer[6..8].copy_from_slice(&0_u16.to_le_bytes());
        tokenizer[8..10].copy_from_slice(&40_u16.to_le_bytes());
        tokenizer[10] = 1;
        tokenizer[11] = 0;
        tokenizer[12..16].copy_from_slice(&256_u32.to_le_bytes());
        tokenizer[16..20].copy_from_slice(&(VOCABULARY as u32).to_le_bytes());
        tokenizer[20..24].copy_from_slice(&0_u32.to_le_bytes());
        tokenizer[24..28].copy_from_slice(&1_u32.to_le_bytes());
        tokenizer[28..30].copy_from_slice(&16_u16.to_le_bytes());
        tokenizer[30..32].copy_from_slice(&8_u16.to_le_bytes());
        tokenizer[40..42].copy_from_slice(&(SpecialTokenKind::Eos as u16).to_le_bytes());
        tokenizer[44..48].copy_from_slice(&256_u32.to_le_bytes());

        let payload_offset = 16 + VOCABULARY * 8;
        let special = SpecialTokenKind::Eos.spelling().as_bytes();
        let mut vocabulary = vec![0_u8; payload_offset + 256 + special.len()];
        vocabulary[0..4].copy_from_slice(b"OTV\0");
        vocabulary[4..6].copy_from_slice(&1_u16.to_le_bytes());
        vocabulary[6..8].copy_from_slice(&0_u16.to_le_bytes());
        vocabulary[8..10].copy_from_slice(&16_u16.to_le_bytes());
        vocabulary[10..12].copy_from_slice(&8_u16.to_le_bytes());
        vocabulary[12..16].copy_from_slice(&(VOCABULARY as u32).to_le_bytes());

        let mut payload_cursor = 0_usize;
        for token_id in 0..VOCABULARY {
            let single_byte = [token_id as u8];
            let token: &[u8] = if token_id < 256 {
                &single_byte
            } else {
                special
            };
            let record = 16 + token_id * 8;
            vocabulary[record..record + 4].copy_from_slice(&(payload_cursor as u32).to_le_bytes());
            vocabulary[record + 4..record + 8].copy_from_slice(&(token.len() as u32).to_le_bytes());
            vocabulary
                [payload_offset + payload_cursor..payload_offset + payload_cursor + token.len()]
                .copy_from_slice(token);
            payload_cursor += token.len();
        }
        (tokenizer, vocabulary)
    }

    fn tokenizer_blocks_v2() -> (Vec<u8>, Vec<u8>) {
        let mut vocab: Vec<Option<Vec<u8>>> =
            (0_u16..=255).map(|byte| Some(vec![byte as u8])).collect();
        vocab.push(Some(b"<|eos|>".to_vec()));
        let data = orion_tokenizer::HfBpeData {
            vocab,
            merges: Vec::new(),
            added_tokens: vec![orion_tokenizer::HfAddedTokenData {
                token_id: 256,
                kind: Some(SpecialTokenKind::Eos),
                special: true,
            }],
            bos_token_id: None,
            eos_token_id: Some(256),
            pad_token_id: None,
        };
        data.serialize().expect("serialize HF-compatible tokenizer")
    }

    fn make_f32_tensor(id: u32, rank: u8, dimensions: [u32; 4], values: Vec<f32>) -> TestTensor {
        let element_count = values.len() as u64;
        let data = values
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<u8>>();
        TestTensor {
            id,
            dtype: TensorDType::F32,
            quantization: 0,
            rank,
            dimensions,
            element_count,
            scale_tensor_id: NO_SCALE_TENSOR,
            codec: CODEC_RAW,
            unpacked_length: data.len() as u64,
            data,
        }
    }

    fn make_ternary_tensor(
        id: u32,
        dimensions: [u32; 4],
        scale_tensor_id: u32,
        values: &[i8],
    ) -> TestTensor {
        let mut data = vec![0_u8; values.len().div_ceil(5)];
        encode_ternary5(values, &mut data).expect("encode TERNARY5 tensor");
        TestTensor {
            id,
            dtype: TensorDType::Ternary,
            quantization: 1,
            rank: 2,
            dimensions,
            element_count: values.len() as u64,
            scale_tensor_id,
            codec: CODEC_TERNARY5,
            unpacked_length: values.len() as u64,
            data,
        }
    }

    fn make_tensors() -> Vec<TestTensor> {
        let mut embedding = vec![0_i8; VOCABULARY * HIDDEN];
        embedding[HIDDEN..2 * HIDDEN].fill(1);
        embedding[256 * HIDDEN..257 * HIDDEN].fill(1);

        let mut embedding_scales = vec![1.0_f32; VOCABULARY];
        embedding_scales[256] = 2.0;

        let mut tensors = vec![
            make_ternary_tensor(1, [VOCABULARY as u32, HIDDEN as u32, 0, 0], 3, &embedding),
            make_f32_tensor(2, 1, [HIDDEN as u32, 0, 0, 0], vec![1.0; HIDDEN]),
            make_f32_tensor(3, 1, [VOCABULARY as u32, 0, 0, 0], embedding_scales),
            make_f32_tensor(16, 1, [HIDDEN as u32, 0, 0, 0], vec![1.0; HIDDEN]),
        ];

        let mut query_zeros = vec![0_i8; HIDDEN * HIDDEN];
        query_zeros.fill(0);
        tensors.push(make_ternary_tensor(
            17,
            [HIDDEN as u32, HIDDEN as u32, 0, 0],
            25,
            &query_zeros,
        ));
        tensors.push(make_f32_tensor(
            18,
            2,
            [KV_WIDTH as u32, HIDDEN as u32, 0, 0],
            vec![0.0; KV_WIDTH * HIDDEN],
        ));
        tensors.push(make_f32_tensor(
            19,
            2,
            [KV_WIDTH as u32, HIDDEN as u32, 0, 0],
            vec![0.0; KV_WIDTH * HIDDEN],
        ));
        tensors.push(make_f32_tensor(
            20,
            2,
            [HIDDEN as u32, HIDDEN as u32, 0, 0],
            vec![0.0; HIDDEN * HIDDEN],
        ));
        tensors.push(make_f32_tensor(
            21,
            1,
            [HIDDEN as u32, 0, 0, 0],
            vec![1.0; HIDDEN],
        ));
        tensors.push(make_f32_tensor(
            22,
            2,
            [INTERMEDIATE as u32, HIDDEN as u32, 0, 0],
            vec![0.0; INTERMEDIATE * HIDDEN],
        ));
        tensors.push(make_f32_tensor(
            23,
            2,
            [INTERMEDIATE as u32, HIDDEN as u32, 0, 0],
            vec![0.0; INTERMEDIATE * HIDDEN],
        ));
        tensors.push(make_f32_tensor(
            24,
            2,
            [HIDDEN as u32, INTERMEDIATE as u32, 0, 0],
            vec![0.0; HIDDEN * INTERMEDIATE],
        ));
        tensors.push(make_f32_tensor(
            25,
            1,
            [HIDDEN as u32, 0, 0, 0],
            vec![1.0; HIDDEN],
        ));
        tensors
    }

    fn write_tensor_descriptor(
        manifest: &mut [u8],
        record_index: usize,
        tensor: &TestTensor,
        block_index: u32,
    ) {
        let start = 80 + record_index * 48;
        manifest[start..start + 4].copy_from_slice(&tensor.id.to_le_bytes());
        manifest[start + 4..start + 8].copy_from_slice(&block_index.to_le_bytes());
        manifest[start + 8] = tensor.dtype as u8;
        manifest[start + 9] = tensor.quantization;
        manifest[start + 10] = tensor.rank;
        manifest[start + 11] = 0;
        for (dimension_index, dimension) in tensor.dimensions.iter().enumerate() {
            let offset = start + 12 + dimension_index * 4;
            manifest[offset..offset + 4].copy_from_slice(&dimension.to_le_bytes());
        }
        manifest[start + 28..start + 36].copy_from_slice(&tensor.element_count.to_le_bytes());
        manifest[start + 36..start + 40].copy_from_slice(&tensor.scale_tensor_id.to_le_bytes());
    }

    fn make_orx_file() -> Vec<u8> {
        let (tokenizer, vocabulary) = tokenizer_blocks();
        make_orx_file_with_tokenizer_blocks(tokenizer, vocabulary)
    }

    fn make_orx_file_with_tokenizer_blocks(tokenizer: Vec<u8>, vocabulary: Vec<u8>) -> Vec<u8> {
        let tensors = make_tensors();
        assert_eq!(tensors.len(), TENSOR_COUNT);

        let mut manifest = vec![0_u8; 80 + TENSOR_COUNT * 48];
        manifest[0..4].copy_from_slice(b"ORMF");
        manifest[4..6].copy_from_slice(&1_u16.to_le_bytes());
        manifest[6..8].copy_from_slice(&1_u16.to_le_bytes());
        manifest[8..10].copy_from_slice(&80_u16.to_le_bytes());
        manifest[10..12].copy_from_slice(&48_u16.to_le_bytes());
        manifest[16..32].copy_from_slice(b"ORION_DECODER_V1");
        manifest[32..36].copy_from_slice(&(VOCABULARY as u32).to_le_bytes());
        manifest[36..40].copy_from_slice(&(HIDDEN as u32).to_le_bytes());
        manifest[40..44].copy_from_slice(&(LAYERS as u32).to_le_bytes());
        manifest[44..48].copy_from_slice(&(CONTEXT as u32).to_le_bytes());
        manifest[48..52].copy_from_slice(&(TENSOR_COUNT as u32).to_le_bytes());
        manifest[52..56].copy_from_slice(&2_u32.to_le_bytes());
        manifest[56..60].copy_from_slice(&3_u32.to_le_bytes());
        manifest[60..68].copy_from_slice(&LOGICAL_PARAMETER_COUNT.to_le_bytes());
        manifest[68..72].copy_from_slice(&1_u32.to_le_bytes());

        for (index, tensor) in tensors.iter().enumerate() {
            write_tensor_descriptor(&mut manifest, index, tensor, 4 + index as u32);
        }

        let mut config = vec![0_u8; DECODER_CONFIG_BLOCK_LEN];
        config[0..4].copy_from_slice(&DECODER_CONFIG_MAGIC);
        config[4..6].copy_from_slice(&1_u16.to_le_bytes());
        config[6..8].copy_from_slice(&0_u16.to_le_bytes());
        config[8..10].copy_from_slice(&(DECODER_CONFIG_BLOCK_LEN as u16).to_le_bytes());
        config[12..16].copy_from_slice(&2_u32.to_le_bytes());
        config[16..20].copy_from_slice(&1_u32.to_le_bytes());
        config[20..24].copy_from_slice(&(INTERMEDIATE as u32).to_le_bytes());
        config[24..28].copy_from_slice(&10_000.0_f32.to_le_bytes());
        config[28..32].copy_from_slice(&1.0e-5_f32.to_le_bytes());

        let mut blocks: Vec<(u16, u8, u8, u64, Vec<u8>)> = vec![
            (
                BLOCK_MANIFEST,
                CODEC_RAW,
                0,
                manifest.len() as u64,
                manifest,
            ),
            (
                BLOCK_MODEL_CONFIG,
                CODEC_RAW,
                0,
                config.len() as u64,
                config,
            ),
            (
                BLOCK_TOKENIZER,
                CODEC_RAW,
                0,
                tokenizer.len() as u64,
                tokenizer,
            ),
            (
                BLOCK_TOKEN_VOCAB,
                CODEC_RAW,
                0,
                vocabulary.len() as u64,
                vocabulary,
            ),
        ];
        for tensor in tensors {
            blocks.push((
                BLOCK_TENSOR_DATA,
                tensor.codec,
                tensor.quantization,
                tensor.unpacked_length,
                tensor.data,
            ));
        }

        let directory_offset = HEADER_LEN;
        let directory_bytes = blocks.len() * DIRECTORY_ENTRY_LEN;
        let mut file = vec![0_u8; directory_offset + directory_bytes];
        let mut entry_data = Vec::new();
        for (kind, codec, quantization, unpacked_length, block) in &blocks {
            let padding = (8 - file.len() % 8) % 8;
            file.resize(file.len() + padding, 0);
            let offset = file.len();
            file.extend_from_slice(block);
            entry_data.push((
                *kind,
                *codec,
                *quantization,
                offset,
                block.len(),
                *unpacked_length,
                sha256(block),
            ));
        }

        file[0..4].copy_from_slice(&MAGIC);
        file[4..6].copy_from_slice(&0_u16.to_le_bytes());
        file[6..8].copy_from_slice(&0_u16.to_le_bytes());
        file[8..10].copy_from_slice(&1_u16.to_le_bytes());
        file[10..12].copy_from_slice(&(HEADER_LEN as u16).to_le_bytes());
        file[16..24].copy_from_slice(&(directory_offset as u64).to_le_bytes());
        file[24..28].copy_from_slice(&(blocks.len() as u32).to_le_bytes());
        file[28..32].copy_from_slice(&(DIRECTORY_ENTRY_LEN as u32).to_le_bytes());
        let file_size = file.len() as u64;
        file[32..40].copy_from_slice(&file_size.to_le_bytes());

        for (index, (kind, codec, quantization, offset, stored_len, unpacked_len, checksum)) in
            entry_data.iter().enumerate()
        {
            let start = directory_offset + index * DIRECTORY_ENTRY_LEN;
            file[start..start + 2].copy_from_slice(&kind.to_le_bytes());
            file[start + 2] = *codec;
            file[start + 3] = *quantization;
            file[start + 8..start + 16].copy_from_slice(&(*offset as u64).to_le_bytes());
            file[start + 16..start + 24].copy_from_slice(&(*stored_len as u64).to_le_bytes());
            file[start + 24..start + 32].copy_from_slice(&unpacked_len.to_le_bytes());
            file[start + 32..start + 36].copy_from_slice(&8_u32.to_le_bytes());
            file[start + 36..start + 38].copy_from_slice(&1_u16.to_le_bytes());
            file[start + 40..start + 72].copy_from_slice(checksum);
        }
        file
    }

    struct LoaderBuffers {
        tokenizer: Vec<u8>,
        vocabulary: Vec<u8>,
        tensor: Vec<u8>,
        weights_f32: Vec<f32>,
        weights_packed: Vec<u8>,
    }

    fn allocate_loader_buffers(requirements: DecoderLoadRequirements) -> LoaderBuffers {
        LoaderBuffers {
            tokenizer: vec![0_u8; requirements.tokenizer_buffer_bytes],
            vocabulary: vec![0_u8; requirements.vocabulary_buffer_bytes],
            tensor: vec![0_u8; requirements.tensor_buffer_bytes],
            weights_f32: vec![0.0_f32; requirements.weight_buffer_elements],
            weights_packed: vec![0_u8; requirements.packed_weight_buffer_bytes],
        }
    }

    #[test]
    fn inspects_loads_packed_orx_and_generates_eos_without_f32_expansion() {
        let file = make_orx_file();
        let mut reader = OrxReader::open(Cursor::new(file)).expect("valid ORX");
        let mut manifest_buffer = vec![0_u8; 80 + TENSOR_COUNT * 48];
        let mut config_buffer = vec![0_u8; DECODER_CONFIG_BLOCK_LEN];
        let requirements = inspect_decoder_load_requirements(
            &mut reader,
            &mut manifest_buffer,
            &mut config_buffer,
        )
        .expect("inspect model");

        assert_eq!(requirements.weight_buffer_elements, F32_WEIGHT_ELEMENTS);
        assert_eq!(requirements.packed_weight_buffer_bytes, PACKED_WEIGHT_BYTES);
        assert_eq!(requirements.kv_buffer_elements_each, LAYERS * CONTEXT * 2);
        assert_eq!(requirements.scratch_f64_elements, CONTEXT);

        let mut buffers = allocate_loader_buffers(requirements);
        let artifact = load_decoder_artifact(
            &mut reader,
            &mut manifest_buffer,
            &mut config_buffer,
            &mut buffers.tokenizer,
            &mut buffers.vocabulary,
            &mut buffers.tensor,
            &mut buffers.weights_f32,
            &mut buffers.weights_packed,
        )
        .expect("load ORX model");

        assert_eq!(artifact.config.vocabulary_size, VOCABULARY);
        assert_eq!(
            artifact.manifest.architecture_id,
            ORION_DECODER_ARCHITECTURE_ID
        );
        assert_eq!(artifact.bos_token_id, None);
        assert_eq!(artifact.eos_token_id, 256);
        assert_eq!(artifact.tokenizer.vocab_size(), VOCABULARY as u32);
        assert!(matches!(
            artifact.weights.token_embeddings,
            MatrixWeights::Ternary5 { .. }
        ));
        assert!(matches!(
            artifact.weights.layers[0].query_projection,
            MatrixWeights::Ternary5 { .. }
        ));

        let mut bpe_scratch = artifact
            .tokenizer
            .new_scratch(16)
            .expect("tokenizer scratch");
        let mut encoded = [0_u32; 16];
        let encoded_len = artifact
            .tokenizer
            .encode_into("ñ", &mut bpe_scratch, &mut encoded)
            .expect("encode UTF-8");
        let mut decoded = [0_u8; 16];
        let decoded_len = artifact
            .tokenizer
            .decode_into(&encoded[..encoded_len], &mut decoded)
            .expect("decode UTF-8");
        assert_eq!(&decoded[..decoded_len], "ñ".as_bytes());

        let model = OrionDecoder::new(artifact.config, artifact.weights.as_decoder_weights())
            .expect("validated decoder");
        let mut keys = vec![0.0_f32; requirements.kv_buffer_elements_each];
        let mut values = vec![0.0_f32; requirements.kv_buffer_elements_each];
        let mut hidden = [0.0_f32; HIDDEN];
        let mut final_normalized = [0.0_f32; HIDDEN];
        let mut residual = [0.0_f32; HIDDEN];
        let mut normalized = [0.0_f32; HIDDEN];
        let mut query = [0.0_f32; HIDDEN];
        let mut key = [0.0_f32; KV_WIDTH];
        let mut value = [0.0_f32; KV_WIDTH];
        let mut attention = [0.0_f32; HIDDEN];
        let mut scores = [0.0_f64; CONTEXT];
        let mut gate = [0.0_f32; INTERMEDIATE];
        let mut up = [0.0_f32; INTERMEDIATE];
        let scratch = DecoderModelScratch {
            hidden: &mut hidden,
            final_normalized: &mut final_normalized,
            layer: crate::decoder_layer::DecoderLayerScratch {
                residual: &mut residual,
                normalized: &mut normalized,
                query: &mut query,
                key: &mut key,
                value: &mut value,
                attention: &mut attention,
                scores: &mut scores,
                gate: &mut gate,
                up: &mut up,
            },
        };
        let mut session = model
            .create_session(&mut keys, &mut values, scratch)
            .expect("decoder session");
        let mut logits = vec![0.0_f32; VOCABULARY];
        let mut output = [0_u32; 1];
        let mut sampler = SamplerScratch::new(VOCABULARY).expect("sampler scratch");
        let cancellation = AtomicBool::new(false);
        let result = generate_into(
            &mut session,
            &[1],
            &mut output,
            &mut logits,
            &mut sampler,
            &cancellation,
            GenerationConfig {
                max_new_tokens: 1,
                eos_token_id: Some(artifact.eos_token_id),
                sampling: Sampling::Greedy,
                seed: 42,
            },
        )
        .expect("generate from TERNARY5 ORX model");

        assert_eq!(output[0], 256);
        assert_eq!(result.stop_reason, StopReason::Eos);
        assert_eq!(result.generated_tokens, 1);
    }

    #[test]
    fn loads_hugging_face_otk_v2_from_complete_orx_artifact() {
        let (tokenizer, vocabulary) = tokenizer_blocks_v2();
        let file = make_orx_file_with_tokenizer_blocks(tokenizer, vocabulary);
        let mut reader = OrxReader::open(Cursor::new(file)).expect("valid ORX");
        let mut manifest_buffer = vec![0_u8; 80 + TENSOR_COUNT * 48];
        let mut config_buffer = vec![0_u8; DECODER_CONFIG_BLOCK_LEN];
        let requirements = inspect_decoder_load_requirements(
            &mut reader,
            &mut manifest_buffer,
            &mut config_buffer,
        )
        .expect("inspect OTK v2 model");
        let mut buffers = allocate_loader_buffers(requirements);
        let artifact = load_decoder_artifact(
            &mut reader,
            &mut manifest_buffer,
            &mut config_buffer,
            &mut buffers.tokenizer,
            &mut buffers.vocabulary,
            &mut buffers.tensor,
            &mut buffers.weights_f32,
            &mut buffers.weights_packed,
        )
        .expect("load OTK v2 model");

        assert!(matches!(
            &artifact.tokenizer,
            orion_tokenizer::Tokenizer::HuggingFace(_)
        ));
        assert_eq!(artifact.eos_token_id, 256);
        assert_eq!(artifact.tokenizer.vocab_size(), VOCABULARY as u32);

        let mut scratch = artifact.tokenizer.new_scratch(32).expect("v2 scratch");
        let mut token_ids = [0_u32; 32];
        let count = artifact
            .tokenizer
            .encode_into("ñ<|eos|>", &mut scratch, &mut token_ids)
            .expect("encode UTF-8 and AddedToken");
        assert_eq!(token_ids[count - 1], 256);

        let mut decoded = [0_u8; 32];
        let length = artifact
            .tokenizer
            .decode_into(&token_ids[..count], &mut decoded)
            .expect("decode v2");
        assert_eq!(&decoded[..length], "ñ<|eos|>".as_bytes());
    }

    #[test]
    fn loader_rejects_directory_quantization_mismatch() {
        let mut reader = OrxReader::open(Cursor::new(make_orx_file())).expect("valid ORX");
        let mut manifest_buffer = vec![0_u8; 80 + TENSOR_COUNT * 48];
        reader
            .read_block_into(0, &mut manifest_buffer)
            .expect("read manifest");
        let manifest = ModelManifest::parse(&manifest_buffer, reader.entries()).expect("manifest");
        let tensor = manifest.tensor(0).expect("embedding descriptor");
        let mut entry = reader.entries()[tensor.block_index as usize];
        entry.quantization = 0;

        assert_eq!(
            validate_tensor_block(tensor, &entry),
            Err(ModelLoadError::InvalidBlock)
        );
    }

    #[test]
    fn loader_rejects_corrupted_packed_tensor_checksum() {
        let mut file = make_orx_file();
        let directory_offset = HEADER_LEN;
        let embedding_entry_index = 4;
        let entry = directory_offset + embedding_entry_index * DIRECTORY_ENTRY_LEN;
        let offset =
            u64::from_le_bytes(file[entry + 8..entry + 16].try_into().expect("offset")) as usize;
        file[offset] ^= 1;

        let mut reader = OrxReader::open(Cursor::new(file)).expect("ORX metadata is intact");
        let mut manifest_buffer = vec![0_u8; 80 + TENSOR_COUNT * 48];
        let mut config_buffer = vec![0_u8; DECODER_CONFIG_BLOCK_LEN];
        let requirements = inspect_decoder_load_requirements(
            &mut reader,
            &mut manifest_buffer,
            &mut config_buffer,
        )
        .expect("metadata is valid");
        let mut buffers = allocate_loader_buffers(requirements);

        assert_eq!(
            load_decoder_artifact(
                &mut reader,
                &mut manifest_buffer,
                &mut config_buffer,
                &mut buffers.tokenizer,
                &mut buffers.vocabulary,
                &mut buffers.tensor,
                &mut buffers.weights_f32,
                &mut buffers.weights_packed,
            )
            .err(),
            Some(ModelLoadError::Orx(ParseError::ChecksumMismatch))
        );
    }
}
