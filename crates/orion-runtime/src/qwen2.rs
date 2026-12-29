//! Perfil versionado de arquitectura Qwen2 para ORION.
//!
//! Este módulo define únicamente el contrato QDC1 y el mapa semántico ORMF.
//! No carga pesos ni amplía todavía la ruta de inferencia a BF16.

#![forbid(unsafe_code)]

use core::fmt;

use orx_format::{DirectoryEntry, BLOCK_TENSOR_DATA, CODEC_RAW};

use crate::attention::RopeLayout;
use crate::decoder_layer::DecoderLayerConfig;
use crate::decoder_model::DecoderModelConfig;
use crate::manifest::{ManifestError, ModelManifest, TensorDType, NO_SCALE_TENSOR};

/// ID de arquitectura ORMF para el perfil Qwen2 con sesgos Q/K/V y RoPE split-half.
pub const QWEN2_DECODER_ARCHITECTURE_ID: &str = "QWEN2_DECODER_V1";
/// Magic del bloque versionado Qwen Decoder Config.
pub const QWEN2_CONFIG_MAGIC: [u8; 4] = *b"QDC\0";
/// Longitud fija de QDC1.
pub const QWEN2_CONFIG_BLOCK_LEN: usize = 32;

/// QDC1 declara explícitamente split-half, bias Q/K/V y embeddings/LM head atados.
pub const QWEN2_CONFIG_FLAGS: u16 = 0b0000_0000_0000_0111;

/// Tipo de tensor dentro del bloque de 16 IDs reservado para cada capa Qwen2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Qwen2LayerTensor {
    AttentionNorm = 0,
    QueryWeight = 1,
    KeyWeight = 2,
    ValueWeight = 3,
    AttentionOutputWeight = 4,
    FfnNorm = 5,
    GateWeight = 6,
    UpWeight = 7,
    DownWeight = 8,
    QueryBias = 9,
    KeyBias = 10,
    ValueBias = 11,
}

/// Errores del perfil Qwen2 y su mapa de tensores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen2ProfileError {
    UnsupportedArchitecture,
    UnsupportedManifestRevision,
    InvalidConfigMagic,
    UnsupportedConfigVersion,
    InvalidConfigLength,
    UnsupportedConfigFlags,
    InvalidModelDimensions,
    InvalidTensorCount,
    InvalidTensorMap,
    SizeOverflow,
    Manifest(ManifestError),
}

impl fmt::Display for Qwen2ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }


}

impl std::error::Error for Qwen2ProfileError {}

impl From<ManifestError> for Qwen2ProfileError {
    fn from(error: ManifestError) -> Self {
        Self::Manifest(error)
    }
}

/// Configuración Qwen2 ya interpretada. Este perfil requiere bias Q/K/V y
/// embeddings atados; ambos quedan declarados en QDC1 y no se infieren.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen2ModelConfig {
    pub decoder: DecoderModelConfig,
    pub qkv_bias: bool,
    pub tied_embeddings: bool,
}

impl Qwen2ModelConfig {
    /// Parsea el bloque MODEL_CONFIG QDC1 asociado a un manifiesto QWEN2_DECODER_V1.
    pub fn parse(bytes: &[u8], manifest: &ModelManifest<'_>) -> Result<Self, Qwen2ProfileError> {
        if manifest.architecture_id != QWEN2_DECODER_ARCHITECTURE_ID {
            return Err(Qwen2ProfileError::UnsupportedArchitecture);
        }
        if manifest.schema_minor != 2 || manifest.model_config_block_index.is_none() {
            return Err(Qwen2ProfileError::UnsupportedManifestRevision);
        }
        if bytes.len() != QWEN2_CONFIG_BLOCK_LEN {
            return Err(Qwen2ProfileError::InvalidConfigLength);
        }
        if bytes[0..4] != QWEN2_CONFIG_MAGIC {
            return Err(Qwen2ProfileError::InvalidConfigMagic);
        }
        if read_u16(bytes, 4) != 1 || read_u16(bytes, 6) != 0 {
            return Err(Qwen2ProfileError::UnsupportedConfigVersion);
        }
        if usize::from(read_u16(bytes, 8)) != QWEN2_CONFIG_BLOCK_LEN {
            return Err(Qwen2ProfileError::InvalidConfigLength);
        }
        if read_u16(bytes, 10) != QWEN2_CONFIG_FLAGS {
            return Err(Qwen2ProfileError::UnsupportedConfigFlags);
        }

        let query_heads =
            usize::try_from(read_u32(bytes, 12)).map_err(|_| Qwen2ProfileError::SizeOverflow)?;
        let kv_heads =
            usize::try_from(read_u32(bytes, 16)).map_err(|_| Qwen2ProfileError::SizeOverflow)?;
        let intermediate_size =
            usize::try_from(read_u32(bytes, 20)).map_err(|_| Qwen2ProfileError::SizeOverflow)?;
        let rope_theta = f32::from_bits(read_u32(bytes, 24));
        let rms_epsilon = f32::from_bits(read_u32(bytes, 28));
        let hidden_size =
            usize::try_from(manifest.hidden_size).map_err(|_| Qwen2ProfileError::SizeOverflow)?;
        let vocabulary_size = usize::try_from(manifest.vocabulary_size)
            .map_err(|_| Qwen2ProfileError::SizeOverflow)?;
        let max_context =
            usize::try_from(manifest.max_context).map_err(|_| Qwen2ProfileError::SizeOverflow)?;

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
            return Err(Qwen2ProfileError::InvalidModelDimensions);
        }

        Ok(Self {
            decoder: DecoderModelConfig {
                layer: DecoderLayerConfig {
                    hidden_size,
                    query_heads,
                    kv_heads,
                    head_dim: hidden_size / query_heads,
                    intermediate_size,
                    rms_epsilon,
                    rope_theta,
                    rope_layout: RopeLayout::SplitHalf,
                },
                vocabulary_size,
                max_context,
            },
            qkv_bias: true,
            tied_embeddings: true,
        })
    }

    /// Serializa la configuración fija QDC1. No altera los índices del modelo ni pesos.
    pub fn serialize_config_block(self) -> Result<[u8; QWEN2_CONFIG_BLOCK_LEN], Qwen2ProfileError> {
        let layer = self.decoder.layer;
        if !self.qkv_bias
            || !self.tied_embeddings
            || layer.rope_layout != RopeLayout::SplitHalf
            || layer.query_heads == 0
            || layer.kv_heads == 0
            || layer.intermediate_size == 0
            || layer.kv_heads > layer.query_heads
            || layer.query_heads % layer.kv_heads != 0
            || layer.hidden_size % layer.query_heads != 0
            || layer.head_dim != layer.hidden_size / layer.query_heads
            || layer.head_dim % 2 != 0
            || self.decoder.vocabulary_size == 0
            || self.decoder.max_context == 0
            || !layer.rope_theta.is_finite()
            || layer.rope_theta <= 0.0
            || !layer.rms_epsilon.is_finite()
            || layer.rms_epsilon <= 0.0
        {
            return Err(Qwen2ProfileError::InvalidModelDimensions);
        }

        let mut bytes = [0_u8; QWEN2_CONFIG_BLOCK_LEN];
        bytes[0..4].copy_from_slice(&QWEN2_CONFIG_MAGIC);
        bytes[4..6].copy_from_slice(&1_u16.to_le_bytes());
        bytes[6..8].copy_from_slice(&0_u16.to_le_bytes());
        bytes[8..10].copy_from_slice(&(QWEN2_CONFIG_BLOCK_LEN as u16).to_le_bytes());
        bytes[10..12].copy_from_slice(&QWEN2_CONFIG_FLAGS.to_le_bytes());
        bytes[12..16].copy_from_slice(&to_u32(layer.query_heads)?.to_le_bytes());
        bytes[16..20].copy_from_slice(&to_u32(layer.kv_heads)?.to_le_bytes());
        bytes[20..24].copy_from_slice(&to_u32(layer.intermediate_size)?.to_le_bytes());
        bytes[24..28].copy_from_slice(&layer.rope_theta.to_bits().to_le_bytes());
        bytes[28..32].copy_from_slice(&layer.rms_epsilon.to_bits().to_le_bytes());
        Ok(bytes)
    }
}

/// Calcula el ID ORMF de un tensor dentro de una capa Qwen2.
/// Los IDs base 9..11 son bias Q/K/V; 12..15 quedan reservados.
pub fn qwen2_layer_tensor_id(layer_index: u32, tensor: Qwen2LayerTensor) -> Option<u32> {
    16_u32
        .checked_add(layer_index.checked_mul(16)?)?
        .checked_add(tensor as u32)
}

/// Valida que ORMF contenga exactamente el mapa semántico del perfil Qwen2.
///
/// Pesos de matriz: BF16 RAW. Normas y bias: F32 RAW (normalizados desde el
/// checkpoint al importar). La LM head está atada y reutiliza tensor_id=1.
pub fn validate_qwen2_tensor_map(
    manifest: &ModelManifest<'_>,
    directory: &[DirectoryEntry],
    config: Qwen2ModelConfig,
) -> Result<(), Qwen2ProfileError> {
    if manifest.architecture_id != QWEN2_DECODER_ARCHITECTURE_ID {
        return Err(Qwen2ProfileError::UnsupportedArchitecture);
    }
    if manifest.schema_minor != 2 || manifest.model_config_block_index.is_none() {
        return Err(Qwen2ProfileError::UnsupportedManifestRevision);
    }
    let layer = config.decoder.layer;
    if !config.qkv_bias
        || !config.tied_embeddings
        || layer.rope_layout != RopeLayout::SplitHalf
        || config.decoder.vocabulary_size != manifest.vocabulary_size as usize
        || config.decoder.max_context != manifest.max_context as usize
        || layer.hidden_size != manifest.hidden_size as usize
        || layer.query_heads == 0
        || layer.kv_heads == 0
        || layer.intermediate_size == 0
        || layer.kv_heads > layer.query_heads
        || layer.query_heads % layer.kv_heads != 0
        || layer.hidden_size % layer.query_heads != 0
        || layer.head_dim != layer.hidden_size / layer.query_heads
        || layer.head_dim % 2 != 0
        || !layer.rope_theta.is_finite()
        || layer.rope_theta <= 0.0
        || !layer.rms_epsilon.is_finite()
        || layer.rms_epsilon <= 0.0
    {
        return Err(Qwen2ProfileError::InvalidModelDimensions);
    }

    let hidden = to_u32(config.decoder.layer.hidden_size)?;
    let kv_width = to_u32(
        config
            .decoder
            .layer
            .kv_heads
            .checked_mul(config.decoder.layer.head_dim)
            .ok_or(Qwen2ProfileError::SizeOverflow)?,
    )?;
    let intermediate = to_u32(config.decoder.layer.intermediate_size)?;
    let vocabulary = to_u32(config.decoder.vocabulary_size)?;
    let expected_count = 2_u32
        .checked_add(
            manifest
                .layer_count
                .checked_mul(12)
                .ok_or(Qwen2ProfileError::SizeOverflow)?,
        )
        .ok_or(Qwen2ProfileError::SizeOverflow)?;
    if manifest.tensor_count != expected_count {
        return Err(Qwen2ProfileError::InvalidTensorCount);
    }

    validate_tensor(
        manifest,
        directory,
        1,
        TensorDType::Bf16,
        2,
        [vocabulary, hidden, 0, 0],
    )?;
    validate_tensor(
        manifest,
        directory,
        2,
        TensorDType::F32,
        1,
        [hidden, 0, 0, 0],
    )?;

    for layer_index in 0..manifest.layer_count {
        let tensor_specs = [
            (
                Qwen2LayerTensor::AttentionNorm,
                TensorDType::F32,
                1,
                [hidden, 0, 0, 0],
            ),
            (
                Qwen2LayerTensor::QueryWeight,
                TensorDType::Bf16,
                2,
                [hidden, hidden, 0, 0],
            ),
            (
                Qwen2LayerTensor::KeyWeight,
                TensorDType::Bf16,
                2,
                [kv_width, hidden, 0, 0],
            ),
            (
                Qwen2LayerTensor::ValueWeight,
                TensorDType::Bf16,
                2,
                [kv_width, hidden, 0, 0],
            ),
            (
                Qwen2LayerTensor::AttentionOutputWeight,
                TensorDType::Bf16,
                2,
                [hidden, hidden, 0, 0],
            ),
            (
                Qwen2LayerTensor::FfnNorm,
                TensorDType::F32,
                1,
                [hidden, 0, 0, 0],
            ),
            (
                Qwen2LayerTensor::GateWeight,
                TensorDType::Bf16,
                2,
                [intermediate, hidden, 0, 0],
            ),
            (
                Qwen2LayerTensor::UpWeight,
                TensorDType::Bf16,
                2,
                [intermediate, hidden, 0, 0],
            ),
            (
                Qwen2LayerTensor::DownWeight,
                TensorDType::Bf16,
                2,
                [hidden, intermediate, 0, 0],
            ),
            (
                Qwen2LayerTensor::QueryBias,
                TensorDType::F32,
                1,
                [hidden, 0, 0, 0],
            ),
            (
                Qwen2LayerTensor::KeyBias,
                TensorDType::F32,
                1,
                [kv_width, 0, 0, 0],
            ),
            (
                Qwen2LayerTensor::ValueBias,
                TensorDType::F32,
                1,
                [kv_width, 0, 0, 0],
            ),
        ];
        for (kind, dtype, rank, dimensions) in tensor_specs {
            let tensor_id =
                qwen2_layer_tensor_id(layer_index, kind).ok_or(Qwen2ProfileError::SizeOverflow)?;
            validate_tensor(manifest, directory, tensor_id, dtype, rank, dimensions)?;
        }
    }

    for index in 0..manifest.tensor_count as usize {
        let tensor = manifest
            .tensor(index)
            .ok_or(Qwen2ProfileError::InvalidTensorMap)?;
        if tensor.tensor_id == 0 || !is_qwen2_tensor_id(tensor.tensor_id, manifest.layer_count) {
            return Err(Qwen2ProfileError::InvalidTensorMap);
        }
    }
    Ok(())
}

fn is_qwen2_tensor_id(tensor_id: u32, layer_count: u32) -> bool {
    if tensor_id == 1 || tensor_id == 2 {
        return true;
    }
    if tensor_id < 16 {
        return false;
    }
    let base = (tensor_id - 16) / 16 * 16 + 16;
    let layer = (tensor_id - 16) / 16;
    let offset = tensor_id - base;
    layer < layer_count && offset <= Qwen2LayerTensor::ValueBias as u32
}

fn validate_tensor(
    manifest: &ModelManifest<'_>,
    directory: &[DirectoryEntry],
    tensor_id: u32,
    expected_dtype: TensorDType,
    expected_rank: u8,
    expected_dimensions: [u32; 4],
) -> Result<(), Qwen2ProfileError> {
    let tensor = manifest
        .find_tensor(tensor_id)
        .ok_or(Qwen2ProfileError::InvalidTensorMap)?;
    if tensor.dtype != expected_dtype
        || tensor.quantization != 0
        || tensor.rank != expected_rank
        || tensor.dimensions != expected_dimensions
        || tensor.scale_tensor_id != NO_SCALE_TENSOR
    {
        return Err(Qwen2ProfileError::InvalidTensorMap);
    }
    let block = directory
        .get(tensor.block_index as usize)
        .ok_or(Qwen2ProfileError::InvalidTensorMap)?;
    let element_size = match expected_dtype {
        TensorDType::F32 => 4_u64,
        TensorDType::Bf16 => 2_u64,
        _ => return Err(Qwen2ProfileError::InvalidTensorMap),
    };
    let expected_bytes = tensor
        .element_count
        .checked_mul(element_size)
        .ok_or(Qwen2ProfileError::SizeOverflow)?;
    if block.block_kind != BLOCK_TENSOR_DATA
        || block.codec != CODEC_RAW
        || block.quantization != 0
        || block.flags != 0
        || block.checksum_kind != 1
        || block.stored_length != expected_bytes
        || block.unpacked_length != expected_bytes
    {
        return Err(Qwen2ProfileError::InvalidTensorMap);
    }
    Ok(())
}

fn to_u32(value: usize) -> Result<u32, Qwen2ProfileError> {
    u32::try_from(value).map_err(|_| Qwen2ProfileError::SizeOverflow)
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
    use crate::manifest::{
        serialize_manifest, ManifestSpec, TensorDescriptor, MANIFEST_HEADER_LEN,
    };
    use orx_format::{BLOCK_MANIFEST, BLOCK_MODEL_CONFIG, BLOCK_TOKENIZER, BLOCK_TOKEN_VOCAB};

    const VOCABULARY: u32 = 151_936;
    const HIDDEN: u32 = 896;
    const INTERMEDIATE: u32 = 4_864;
    const LAYERS: u32 = 24;
    const CONTEXT: u32 = 8_192;
    const QUERY_HEADS: u32 = 14;
    const KV_HEADS: u32 = 2;
    const KV_WIDTH: u32 = 128;

    fn directory_entry(kind: u16, stored: u64) -> DirectoryEntry {
        DirectoryEntry {
            block_kind: kind,
            codec: CODEC_RAW,
            quantization: 0,
            flags: 0,
            offset: 0,
            stored_length: stored,
            unpacked_length: stored,
            alignment: 8,
            checksum_kind: 1,
            checksum: [0; 32],
        }
    }

    fn append_tensor(
        tensors: &mut Vec<TensorDescriptor>,
        directory: &mut Vec<DirectoryEntry>,
        tensor_id: u32,
        dtype: TensorDType,
        rank: u8,
        dimensions: [u32; 4],
    ) {
        let count = dimensions[..usize::from(rank)]
            .iter()
            .fold(1_u64, |product, dimension| product * u64::from(*dimension));
        let element_size = if dtype == TensorDType::F32 { 4 } else { 2 };
        let stored = count * element_size;
        let block_index = directory.len() as u32;
        directory.push(directory_entry(BLOCK_TENSOR_DATA, stored));
        tensors.push(TensorDescriptor {
            tensor_id,
            block_index,
            dtype,
            quantization: 0,
            rank,
            dimensions,
            element_count: count,
            scale_tensor_id: NO_SCALE_TENSOR,
        });
    }

    fn valid_fixture() -> (Vec<u8>, Vec<DirectoryEntry>, Qwen2ModelConfig) {
        let mut directory = vec![
            directory_entry(BLOCK_MANIFEST, 0),
            directory_entry(BLOCK_MODEL_CONFIG, QWEN2_CONFIG_BLOCK_LEN as u64),
            directory_entry(BLOCK_TOKENIZER, 16),
            directory_entry(BLOCK_TOKEN_VOCAB, 16),
        ];
        let mut tensors = Vec::new();
        append_tensor(
            &mut tensors,
            &mut directory,
            1,
            TensorDType::Bf16,
            2,
            [VOCABULARY, HIDDEN, 0, 0],
        );
        append_tensor(
            &mut tensors,
            &mut directory,
            2,
            TensorDType::F32,
            1,
            [HIDDEN, 0, 0, 0],
        );
        for layer in 0..LAYERS {
            let base = 16 + layer * 16;
            let specs = [
                (
                    Qwen2LayerTensor::AttentionNorm,
                    TensorDType::F32,
                    1,
                    [HIDDEN, 0, 0, 0],
                ),
                (
                    Qwen2LayerTensor::QueryWeight,
                    TensorDType::Bf16,
                    2,
                    [HIDDEN, HIDDEN, 0, 0],
                ),
                (
                    Qwen2LayerTensor::KeyWeight,
                    TensorDType::Bf16,
                    2,
                    [KV_WIDTH, HIDDEN, 0, 0],
                ),
                (
                    Qwen2LayerTensor::ValueWeight,
                    TensorDType::Bf16,
                    2,
                    [KV_WIDTH, HIDDEN, 0, 0],
                ),
                (
                    Qwen2LayerTensor::AttentionOutputWeight,
                    TensorDType::Bf16,
                    2,
                    [HIDDEN, HIDDEN, 0, 0],
                ),
                (
                    Qwen2LayerTensor::FfnNorm,
                    TensorDType::F32,
                    1,
                    [HIDDEN, 0, 0, 0],
                ),
                (
                    Qwen2LayerTensor::GateWeight,
                    TensorDType::Bf16,
                    2,
                    [INTERMEDIATE, HIDDEN, 0, 0],
                ),
                (
                    Qwen2LayerTensor::UpWeight,
                    TensorDType::Bf16,
                    2,
                    [INTERMEDIATE, HIDDEN, 0, 0],
                ),
                (
                    Qwen2LayerTensor::DownWeight,
                    TensorDType::Bf16,
                    2,
                    [HIDDEN, INTERMEDIATE, 0, 0],
                ),
                (
                    Qwen2LayerTensor::QueryBias,
                    TensorDType::F32,
                    1,
                    [HIDDEN, 0, 0, 0],
                ),
                (
                    Qwen2LayerTensor::KeyBias,
                    TensorDType::F32,
                    1,
                    [KV_WIDTH, 0, 0, 0],
                ),
                (
                    Qwen2LayerTensor::ValueBias,
                    TensorDType::F32,
                    1,
                    [KV_WIDTH, 0, 0, 0],
                ),
            ];
            for (kind, dtype, rank, dims) in specs {
                let id = base + kind as u32;
                append_tensor(&mut tensors, &mut directory, id, dtype, rank, dims);
            }
        }
        directory[0].stored_length = (MANIFEST_HEADER_LEN + tensors.len() * 48) as u64;
        directory[0].unpacked_length = directory[0].stored_length;
        let bytes = serialize_manifest(
            ManifestSpec {
                schema_minor: 2,
                architecture_id: QWEN2_DECODER_ARCHITECTURE_ID,
                vocabulary_size: VOCABULARY,
                hidden_size: HIDDEN,
                layer_count: LAYERS,
                max_context: CONTEXT,
                tokenizer_block_index: 2,
                vocabulary_block_index: 3,
                model_config_block_index: Some(1),
                tensors: &tensors,
            },
            &directory,
        )
        .expect("serialize Qwen2 manifest fixture");
        let manifest = ModelManifest::parse(&bytes, &directory).expect("parse manifest fixture");
        let config = Qwen2ModelConfig {
            decoder: DecoderModelConfig {
                layer: DecoderLayerConfig {
                    hidden_size: HIDDEN as usize,
                    query_heads: QUERY_HEADS as usize,
                    kv_heads: KV_HEADS as usize,
                    head_dim: 64,
                    intermediate_size: INTERMEDIATE as usize,
                    rms_epsilon: 1e-6,
                    rope_theta: 1_000_000.0,
                    rope_layout: RopeLayout::SplitHalf,
                },
                vocabulary_size: VOCABULARY as usize,
                max_context: CONTEXT as usize,
            },
            qkv_bias: true,
            tied_embeddings: true,
        };
        (bytes, directory, config)
    }

    #[test]
    fn qwen2_qdc1_round_trips_with_split_half_and_explicit_feature_flags() {
        let (bytes, directory, _) = valid_fixture();
        let manifest = ModelManifest::parse(&bytes, &directory).expect("manifest");
        let config = Qwen2ModelConfig {
            decoder: DecoderModelConfig {
                layer: DecoderLayerConfig {
                    hidden_size: HIDDEN as usize,
                    query_heads: QUERY_HEADS as usize,
                    kv_heads: KV_HEADS as usize,
                    head_dim: 64,
                    intermediate_size: INTERMEDIATE as usize,
                    rms_epsilon: 1e-6,
                    rope_theta: 1_000_000.0,
                    rope_layout: RopeLayout::SplitHalf,
                },
                vocabulary_size: VOCABULARY as usize,
                max_context: CONTEXT as usize,
            },
            qkv_bias: true,
            tied_embeddings: true,
        };
        let block = config.serialize_config_block().expect("serialize QDC1");
        let parsed = Qwen2ModelConfig::parse(&block, &manifest).expect("parse QDC1");
        assert_eq!(parsed.decoder.layer.rope_layout, RopeLayout::SplitHalf);
        assert_eq!(parsed.decoder.layer.query_heads, 14);
        assert_eq!(parsed.decoder.layer.kv_heads, 2);
        assert_eq!(parsed.decoder.layer.intermediate_size, 4_864);
        assert_eq!(parsed.decoder.layer.rope_theta, 1_000_000.0);
        assert!(parsed.qkv_bias);
        assert!(parsed.tied_embeddings);
        assert_eq!(block, config.serialize_config_block().expect("repeat"));
    }

    #[test]
    fn qwen2_tensor_map_validates_bf16_matrices_f32_norms_and_qkv_biases() {
        let (bytes, directory, _) = valid_fixture();
        let manifest = ModelManifest::parse(&bytes, &directory).expect("manifest");
        let block = valid_fixture().2.serialize_config_block().expect("QDC1");
        let config = Qwen2ModelConfig::parse(&block, &manifest).expect("config");
        validate_qwen2_tensor_map(&manifest, &directory, config).expect("Qwen2 semantic map");
        assert_eq!(manifest.tensor_count, 2 + 12 * LAYERS);
        assert_eq!(
            qwen2_layer_tensor_id(0, Qwen2LayerTensor::QueryBias),
            Some(25)
        );
        assert_eq!(
            qwen2_layer_tensor_id(0, Qwen2LayerTensor::ValueBias),
            Some(27)
        );
        assert_eq!(
            qwen2_layer_tensor_id(23, Qwen2LayerTensor::ValueBias),
            Some(395)
        );
    }

    #[test]
    fn qwen2_parser_rejects_an_orion_v1_manifest() {
        let (mut bytes, directory, config) = valid_fixture();
        bytes[16..32].fill(0);
        bytes[16..32].copy_from_slice(b"ORION_DECODER_V1");
        let manifest = ModelManifest::parse(&bytes, &directory).expect("valid V1 manifest");
        let block = config.serialize_config_block().expect("QDC1");
        assert_eq!(
            Qwen2ModelConfig::parse(&block, &manifest),
            Err(Qwen2ProfileError::UnsupportedArchitecture)
        );
    }

    #[test]
    fn qwen2_parser_rejects_missing_flags_wrong_architecture_and_bad_dimensions() {
        let (bytes, directory, config) = valid_fixture();
        let manifest = ModelManifest::parse(&bytes, &directory).expect("manifest");
        let mut block = config.serialize_config_block().expect("QDC1");
        block[10..12].copy_from_slice(&0b0000_0000_0000_0011_u16.to_le_bytes());
        assert_eq!(
            Qwen2ModelConfig::parse(&block, &manifest),
            Err(Qwen2ProfileError::UnsupportedConfigFlags)
        );

        block = config.serialize_config_block().expect("QDC1");
        block[12..16].copy_from_slice(&13_u32.to_le_bytes());
        assert_eq!(
            Qwen2ModelConfig::parse(&block, &manifest),
            Err(Qwen2ProfileError::InvalidModelDimensions)
        );
    }

    #[test]
    fn qwen2_tensor_map_rejects_config_detached_from_manifest_dimensions() {
        let (bytes, directory, mut config) = valid_fixture();
        let manifest = ModelManifest::parse(&bytes, &directory).expect("manifest");
        config.decoder.vocabulary_size -= 1;
        assert_eq!(
            validate_qwen2_tensor_map(&manifest, &directory, config),
            Err(Qwen2ProfileError::InvalidModelDimensions)
        );
    }

    #[test]
    fn qwen2_map_rejects_wrong_bias_length_and_non_bf16_matrix() {
        let (bytes, mut directory, config) = valid_fixture();
        let manifest = ModelManifest::parse(&bytes, &directory).expect("manifest");
        let block = config.serialize_config_block().expect("QDC1");
        let parsed_config = Qwen2ModelConfig::parse(&block, &manifest).expect("config");

        // tensor_id 25 is the first layer Q bias. Change its descriptor shape and
        // directory length while keeping the manifest internally self-consistent.
        let bias = manifest.find_tensor(25).expect("Q bias");
        directory[bias.block_index as usize].stored_length = (HIDDEN as u64 - 1) * 4;
        directory[bias.block_index as usize].unpacked_length = (HIDDEN as u64 - 1) * 4;
        let malformed_bytes = {
            let mut tensor = bias;
            tensor.dimensions = [HIDDEN - 1, 0, 0, 0];
            tensor.element_count = u64::from(HIDDEN - 1);
            let mut descriptors = Vec::new();
            for index in 0..manifest.tensor_count as usize {
                let mut descriptor = manifest.tensor(index).expect("descriptor");
                if descriptor.tensor_id == 25 {
                    descriptor = tensor;
                    descriptor.block_index = bias.block_index;
                }
                descriptors.push(descriptor);
            }
            serialize_manifest(
                ManifestSpec {
                    schema_minor: 2,
                    architecture_id: QWEN2_DECODER_ARCHITECTURE_ID,
                    vocabulary_size: VOCABULARY,
                    hidden_size: HIDDEN,
                    layer_count: LAYERS,
                    max_context: CONTEXT,
                    tokenizer_block_index: 2,
                    vocabulary_block_index: 3,
                    model_config_block_index: Some(1),
                    tensors: &descriptors,
                },
                &directory,
            )
            .expect("serialize mutated but well-formed manifest")
        };
        let malformed =
            ModelManifest::parse(&malformed_bytes, &directory).expect("manifest parses");
        assert_eq!(
            validate_qwen2_tensor_map(&malformed, &directory, parsed_config),
            Err(Qwen2ProfileError::InvalidTensorMap)
        );
    }

    #[test]
    fn qwen2_tensor_map_rejects_a_f32_projection_instead_of_bf16() {
        let (bytes, directory, config) = valid_fixture();
        let manifest = ModelManifest::parse(&bytes, &directory).expect("manifest");
        let block = config.serialize_config_block().expect("QDC1");
        let parsed_config = Qwen2ModelConfig::parse(&block, &manifest).expect("config");
        let query = manifest.find_tensor(17).expect("query projection");
        let mut changed_directory = directory.clone();
        let expected_f32_bytes = query.element_count * 4;
        changed_directory[query.block_index as usize].stored_length = expected_f32_bytes;
        changed_directory[query.block_index as usize].unpacked_length = expected_f32_bytes;

        let mut descriptors = Vec::new();
        for index in 0..manifest.tensor_count as usize {
            let mut descriptor = manifest.tensor(index).expect("descriptor");
            if descriptor.tensor_id == 17 {
                descriptor.dtype = TensorDType::F32;
            }
            descriptors.push(descriptor);
        }
        let changed_bytes = serialize_manifest(
            ManifestSpec {
                schema_minor: 2,
                architecture_id: QWEN2_DECODER_ARCHITECTURE_ID,
                vocabulary_size: VOCABULARY,
                hidden_size: HIDDEN,
                layer_count: LAYERS,
                max_context: CONTEXT,
                tokenizer_block_index: 2,
                vocabulary_block_index: 3,
                model_config_block_index: Some(1),
                tensors: &descriptors,
            },
            &changed_directory,
        )
        .expect("serialize internally consistent but incompatible map");
        let changed_manifest =
            ModelManifest::parse(&changed_bytes, &changed_directory).expect("manifest parses");
        assert_eq!(
            validate_qwen2_tensor_map(&changed_manifest, &changed_directory, parsed_config),
            Err(Qwen2ProfileError::InvalidTensorMap)
        );
    }
}
