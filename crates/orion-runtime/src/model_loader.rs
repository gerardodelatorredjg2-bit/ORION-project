//! Carga por bloques de modelos ORION Decoder Baseline desde ORX.
//!
//! El cargador valida ORMF v1.1, ODC1, las formas del grafo, OTK/OTV y los
//! checksums antes de exponer los pesos F32. Todos los buffers grandes son del
//! llamador: el cargador solo reserva el pequeño vector de descriptores de capa.

#![forbid(unsafe_code)]

use core::fmt;
use std::io::{Read, Seek};

use orion_tokenizer::{ByteBpeTokenizer, SpecialTokenKind, TokenizerError};
use orx_format::{
    reader::OrxReader, DirectoryEntry, ParseError, BLOCK_MANIFEST, BLOCK_MODEL_CONFIG,
    BLOCK_TENSOR_DATA, CODEC_RAW,
};

use crate::decoder_layer::DecoderLayerWeights;
use crate::decoder_model::{DecoderModelConfig, DecoderModelWeights};
use crate::kv_cache::{kv_cache_required_bytes, kv_cache_required_elements, KvCacheError};
use crate::manifest::{ManifestError, ModelManifest, TensorDType, NO_SCALE_TENSOR};

/// Identificador de arquitectura exacto que este loader puede ejecutar.
pub const ORION_DECODER_ARCHITECTURE_ID: &str = "ORION_DECODER_V1";
/// Magic del bloque de configuración de arquitectura.
pub const DECODER_CONFIG_MAGIC: [u8; 4] = *b"ODC\0";
/// Tamaño exacto del bloque ODC1.
pub const DECODER_CONFIG_BLOCK_LEN: usize = 32;

const BLOCK_TOKENIZER: u16 = 0x0003;
const BLOCK_TOKEN_VOCAB: u16 = 0x0004;

/// Requisitos de buffers y memoria para cargar y ejecutar un modelo ORION.
///
/// Los tamaños son capacidades mínimas. La suma no incluye el sistema operativo,
/// el allocator, el directorio ORX, logits/salida ni otras aplicaciones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderLoadRequirements {
    /// Bytes que ocupa el bloque MANIFEST.
    pub manifest_buffer_bytes: usize,
    /// Bytes que ocupa el bloque ODC1.
    pub config_buffer_bytes: usize,
    /// Bytes que ocupa OTK.
    pub tokenizer_buffer_bytes: usize,
    /// Bytes que ocupa OTV.
    pub vocabulary_buffer_bytes: usize,
    /// Capacidad mínima del buffer reutilizable para el mayor bloque de pesos.
    pub tensor_buffer_bytes: usize,
    /// Número exacto de pesos F32 que debe contener el storage del llamador.
    pub weight_buffer_elements: usize,
    /// Bytes de pesos residentes en F32.
    pub weight_buffer_bytes: usize,
    /// Elementos requeridos en cada uno de los buffers K y V.
    pub kv_buffer_elements_each: usize,
    /// Bytes combinados de ambos buffers KV.
    pub kv_cache_bytes_total: usize,
    /// Elementos F32 requeridos por scratch de modelo y de capa.
    pub scratch_f32_elements: usize,
    /// Elementos F64 requeridos para scores de atención.
    pub scratch_f64_elements: usize,
    /// Bytes totales de scratch de una sesión.
    pub scratch_bytes: usize,
}

/// Errores estables al inspeccionar o cargar un modelo ORX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelLoadError {
    /// El ORX no contiene el bloque requerido o lo duplica.
    MissingBlock,
    /// Un bloque requerido aparece más de una vez.
    DuplicateBlock,
    /// Tipo, codec, flags o checksum del bloque incompatibles.
    InvalidBlock,
    /// El buffer del llamador no alcanza la capacidad mínima.
    BufferTooSmall,
    /// El buffer de pesos no tiene el tamaño exacto solicitado.
    WeightBufferLengthMismatch,
    /// Arquitectura ORMF no soportada por este runtime.
    UnsupportedArchitecture,
    /// El archivo usa ORMF v1.0 o una revisión sin configuración ODC1.
    UnsupportedManifestRevision,
    /// El bloque ODC1 no respeta su esquema binario.
    InvalidModelConfig,
    /// Dimensiones del modelo no válidas para el decoder de referencia.
    InvalidModelDimensions,
    /// La cantidad de tensores no coincide con el mapa del decoder.
    TensorCountMismatch,
    /// Falta un tensor requerido por ID.
    MissingTensor,
    /// La forma de un tensor no coincide con el grafo de referencia.
    TensorShapeMismatch,
    /// La codificación de un tensor no es F32 RAW sin escala.
    UnsupportedTensorEncoding,
    /// El parámetro_count ORMF no coincide con el mapa esperado.
    ParameterCountMismatch,
    /// Algún peso contiene NaN o infinito.
    NonFiniteWeight,
    /// Falta EOS, requerido para terminar una generación.
    MissingEosToken,
    /// Desbordamiento al calcular memoria o dimensiones.
    SizeOverflow,
    /// No se pudo reservar el vector pequeño de descriptores de capas.
    AllocationFailed,
    /// Falló el lector ORX o la comprobación de checksum.
    Orx(ParseError),
    /// Falló la validación del manifiesto ORMF.
    Manifest(ManifestError),
    /// Falló el parser OTK/OTV.
    Tokenizer(TokenizerError),
    /// Falló el cálculo seguro de la KV cache.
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

/// Pesos ya decodificados a F32 y prestados desde el storage del llamador.
pub struct LoadedDecoderWeights<'a> {
    /// Embedding y matriz LM head compartida: [vocabulary_size, hidden_size].
    pub token_embeddings: &'a [f32],
    /// RMSNorm final: [hidden_size].
    pub final_norm: &'a [f32],
    /// Pesos por capa, en orden de ejecución.
    pub layers: Vec<DecoderLayerWeights<'a>>,
}

impl LoadedDecoderWeights<'_> {
    /// Construye la vista requerida por OrionDecoder sin copiar los pesos.
    pub fn as_decoder_weights(&self) -> DecoderModelWeights<'_> {
        DecoderModelWeights {
            token_embeddings: self.token_embeddings,
            final_norm: self.final_norm,
            layers: &self.layers,
        }
    }
}

/// Artefacto de modelo cargado; los bloques grandes siguen prestados.
///
/// El llamador debe mantener vivos el storage F32 y los buffers metadata mientras
/// use este artefacto, y mantener el artefacto mientras use el decoder.
pub struct LoadedDecoderArtifact<'weights, 'manifest, 'tokenizer> {
    /// Configuración completa derivada de ORMF + ODC1.
    pub config: DecoderModelConfig,
    /// Vista validada del manifiesto; presta manifest_buffer.
    pub manifest: ModelManifest<'manifest>,
    /// Tokenizador byte-BPE; presta tokenizer_buffer y vocabulary_buffer.
    pub tokenizer: ByteBpeTokenizer<'tokenizer>,
    /// Tensores F32; presta weight_storage.
    pub weights: LoadedDecoderWeights<'weights>,
    /// ID BOS opcional.
    pub bos_token_id: Option<u32>,
    /// ID EOS obligatorio.
    pub eos_token_id: u32,
    /// Requisitos calculados al inspeccionar el artefacto.
    pub requirements: DecoderLoadRequirements,
}

/// Inspecciona metadatos y calcula capacidades antes de reservar memoria.
///
/// El llamador obtiene los tamaños exactos de todos los buffers. Esta operación
/// ya comprueba checksums de MANIFEST y ODC1 y valida el mapa de tensores; los
/// bloques de pesos y el tokenizer se verifican al ejecutar load_decoder_artifact.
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
    if find_unique_block(reader.entries(), BLOCK_MODEL_CONFIG)? != config_index as usize {
        return Err(ModelLoadError::InvalidBlock);
    }
    if find_unique_block(reader.entries(), BLOCK_TOKENIZER)?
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

    let vocabulary_index = manifest.vocabulary_block_index as usize;
    let tokenizer_index = manifest.tokenizer_block_index as usize;
    let tokenizer_entry =
        checked_metadata_entry(reader.entries(), tokenizer_index, BLOCK_TOKENIZER)?;
    let vocabulary_entry =
        checked_metadata_entry(reader.entries(), vocabulary_index, BLOCK_TOKEN_VOCAB)?;

    let mut tensor_buffer_bytes = 0_usize;
    for index in 0..manifest.tensor_count as usize {
        let tensor = manifest
            .tensor(index)
            .ok_or(ModelLoadError::MissingTensor)?;
        let entry = reader
            .entries()
            .get(tensor.block_index as usize)
            .ok_or(ModelLoadError::InvalidBlock)?;
        require_checked_raw_tensor(entry)?;
        tensor_buffer_bytes = tensor_buffer_bytes
            .max(usize::try_from(entry.stored_length).map_err(|_| ModelLoadError::SizeOverflow)?);
    }

    let hidden = config.layer.hidden_size;
    let kv_width = config
        .layer
        .kv_heads
        .checked_mul(config.layer.head_dim)
        .ok_or(ModelLoadError::SizeOverflow)?;
    let layers = usize::try_from(manifest.layer_count).map_err(|_| ModelLoadError::SizeOverflow)?;
    let weight_buffer_elements =
        usize::try_from(manifest.parameter_count).map_err(|_| ModelLoadError::SizeOverflow)?;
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
        kv_buffer_elements_each,
        kv_cache_bytes_total,
        scratch_f32_elements,
        scratch_f64_elements,
        scratch_bytes,
    })
}

/// Carga un decoder desde un ORX por bloques sin materializar el archivo entero.
///
/// Todos los buffers de metadata, tensor y pesos los aporta el llamador. Los
/// pesos se leen bloque a bloque, se verifica SHA-256 y se expanden a F32 en el
/// storage final. Solo se reserva un Vec pequeño para los descriptores de capas.
#[allow(clippy::too_many_arguments)]
pub fn load_decoder_artifact<'weights, 'manifest, 'tokenizer, R: Read + Seek>(
    reader: &mut OrxReader<R>,
    manifest_buffer: &'manifest mut [u8],
    config_buffer: &mut [u8],
    tokenizer_buffer: &'tokenizer mut [u8],
    vocabulary_buffer: &'tokenizer mut [u8],
    tensor_buffer: &mut [u8],
    weight_storage: &'weights mut [f32],
) -> Result<LoadedDecoderArtifact<'weights, 'manifest, 'tokenizer>, ModelLoadError> {
    let requirements = inspect_decoder_load_requirements(reader, manifest_buffer, config_buffer)?;

    if weight_storage.len() != requirements.weight_buffer_elements {
        return Err(ModelLoadError::WeightBufferLengthMismatch);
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
    let tokenizer = ByteBpeTokenizer::parse(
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

    let mut cursor = 0_usize;
    for index in 0..manifest.tensor_count as usize {
        let tensor = manifest
            .tensor(index)
            .ok_or(ModelLoadError::MissingTensor)?;
        let entry = *reader
            .entries()
            .get(tensor.block_index as usize)
            .ok_or(ModelLoadError::InvalidBlock)?;
        require_checked_raw_tensor(&entry)?;
        let block_len =
            usize::try_from(entry.stored_length).map_err(|_| ModelLoadError::SizeOverflow)?;
        if block_len > tensor_buffer.len() {
            return Err(ModelLoadError::BufferTooSmall);
        }
        let element_count =
            usize::try_from(tensor.element_count).map_err(|_| ModelLoadError::SizeOverflow)?;
        let end = cursor
            .checked_add(element_count)
            .ok_or(ModelLoadError::SizeOverflow)?;
        let target = weight_storage
            .get_mut(cursor..end)
            .ok_or(ModelLoadError::WeightBufferLengthMismatch)?;

        reader.read_block_into(tensor.block_index as usize, &mut tensor_buffer[..block_len])?;
        for (value, bytes) in target
            .iter_mut()
            .zip(tensor_buffer[..block_len].chunks_exact(4))
        {
            *value = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if !value.is_finite() {
                return Err(ModelLoadError::NonFiniteWeight);
            }
        }
        cursor = end;
    }
    if cursor != weight_storage.len() {
        return Err(ModelLoadError::WeightBufferLengthMismatch);
    }

    let weights = build_loaded_weights(weight_storage, &manifest, config)?;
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
    storage: &'a [f32],
    manifest: &ModelManifest<'_>,
    config: DecoderModelConfig,
) -> Result<LoadedDecoderWeights<'a>, ModelLoadError> {
    let hidden = config.layer.hidden_size;
    let vocabulary = config.vocabulary_size;
    let kv_width = config
        .layer
        .kv_heads
        .checked_mul(config.layer.head_dim)
        .ok_or(ModelLoadError::SizeOverflow)?;
    let intermediate = config.layer.intermediate_size;
    let mut offset = 0_usize;

    let token_embeddings = take_weight_slice(
        storage,
        &mut offset,
        vocabulary
            .checked_mul(hidden)
            .ok_or(ModelLoadError::SizeOverflow)?,
    )?;
    let final_norm = take_weight_slice(storage, &mut offset, hidden)?;

    let layer_count =
        usize::try_from(manifest.layer_count).map_err(|_| ModelLoadError::SizeOverflow)?;
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(layer_count)
        .map_err(|_| ModelLoadError::AllocationFailed)?;

    for _ in 0..layer_count {
        let attention_norm = take_weight_slice(storage, &mut offset, hidden)?;
        let query_projection = take_weight_slice(
            storage,
            &mut offset,
            hidden
                .checked_mul(hidden)
                .ok_or(ModelLoadError::SizeOverflow)?,
        )?;
        let key_projection = take_weight_slice(
            storage,
            &mut offset,
            kv_width
                .checked_mul(hidden)
                .ok_or(ModelLoadError::SizeOverflow)?,
        )?;
        let value_projection = take_weight_slice(
            storage,
            &mut offset,
            kv_width
                .checked_mul(hidden)
                .ok_or(ModelLoadError::SizeOverflow)?,
        )?;
        let attention_output = take_weight_slice(
            storage,
            &mut offset,
            hidden
                .checked_mul(hidden)
                .ok_or(ModelLoadError::SizeOverflow)?,
        )?;
        let ffn_norm = take_weight_slice(storage, &mut offset, hidden)?;
        let gate_projection = take_weight_slice(
            storage,
            &mut offset,
            intermediate
                .checked_mul(hidden)
                .ok_or(ModelLoadError::SizeOverflow)?,
        )?;
        let up_projection = take_weight_slice(
            storage,
            &mut offset,
            intermediate
                .checked_mul(hidden)
                .ok_or(ModelLoadError::SizeOverflow)?,
        )?;
        let down_projection = take_weight_slice(
            storage,
            &mut offset,
            hidden
                .checked_mul(intermediate)
                .ok_or(ModelLoadError::SizeOverflow)?,
        )?;
        layers.push(DecoderLayerWeights {
            attention_norm,
            query_projection,
            key_projection,
            value_projection,
            attention_output,
            ffn_norm,
            gate_projection,
            up_projection,
            down_projection,
        });
    }

    if offset != storage.len() || u64::try_from(offset).ok() != Some(manifest.parameter_count) {
        return Err(ModelLoadError::ParameterCountMismatch);
    }

    Ok(LoadedDecoderWeights {
        token_embeddings,
        final_norm,
        layers,
    })
}

fn take_weight_slice<'a>(
    storage: &'a [f32],
    offset: &mut usize,
    length: usize,
) -> Result<&'a [f32], ModelLoadError> {
    let end = offset
        .checked_add(length)
        .ok_or(ModelLoadError::SizeOverflow)?;
    let slice = storage
        .get(*offset..end)
        .ok_or(ModelLoadError::WeightBufferLengthMismatch)?;
    *offset = end;
    Ok(slice)
}

fn validate_decoder_tensor_map(
    manifest: &ModelManifest<'_>,
    directory: &[DirectoryEntry],
    config: DecoderModelConfig,
) -> Result<(), ModelLoadError> {
    if manifest.architecture_id != ORION_DECODER_ARCHITECTURE_ID {
        return Err(ModelLoadError::UnsupportedArchitecture);
    }
    let layer = config.layer;
    let hidden = u32::try_from(layer.hidden_size).map_err(|_| ModelLoadError::SizeOverflow)?;
    let kv_width = u32::try_from(
        layer
            .kv_heads
            .checked_mul(layer.head_dim)
            .ok_or(ModelLoadError::SizeOverflow)?,
    )
    .map_err(|_| ModelLoadError::SizeOverflow)?;
    let intermediate =
        u32::try_from(layer.intermediate_size).map_err(|_| ModelLoadError::SizeOverflow)?;
    let vocabulary =
        u32::try_from(config.vocabulary_size).map_err(|_| ModelLoadError::SizeOverflow)?;

    let expected_count = 2_u32
        .checked_add(
            manifest
                .layer_count
                .checked_mul(9)
                .ok_or(ModelLoadError::SizeOverflow)?,
        )
        .ok_or(ModelLoadError::SizeOverflow)?;
    if manifest.tensor_count != expected_count {
        return Err(ModelLoadError::TensorCountMismatch);
    }

    let mut expected_parameters = 0_u64;
    let mut maximum_block = 0_u64;
    validate_tensor(
        manifest,
        directory,
        1,
        2,
        [vocabulary, hidden, 0, 0],
        &mut expected_parameters,
        &mut maximum_block,
    )?;
    validate_tensor(
        manifest,
        directory,
        2,
        1,
        [hidden, 0, 0, 0],
        &mut expected_parameters,
        &mut maximum_block,
    )?;

    for layer_index in 0..manifest.layer_count {
        let base = 16_u32
            .checked_add(
                layer_index
                    .checked_mul(16)
                    .ok_or(ModelLoadError::SizeOverflow)?,
            )
            .ok_or(ModelLoadError::SizeOverflow)?;
        let tensors = [
            (0, 1, [hidden, 0, 0, 0]),
            (1, 2, [hidden, hidden, 0, 0]),
            (2, 2, [kv_width, hidden, 0, 0]),
            (3, 2, [kv_width, hidden, 0, 0]),
            (4, 2, [hidden, hidden, 0, 0]),
            (5, 1, [hidden, 0, 0, 0]),
            (6, 2, [intermediate, hidden, 0, 0]),
            (7, 2, [intermediate, hidden, 0, 0]),
            (8, 2, [hidden, intermediate, 0, 0]),
        ];
        for (id_offset, rank, dimensions) in tensors {
            validate_tensor(
                manifest,
                directory,
                base + id_offset,
                rank,
                dimensions,
                &mut expected_parameters,
                &mut maximum_block,
            )?;
        }
    }

    if expected_parameters != manifest.parameter_count {
        return Err(ModelLoadError::ParameterCountMismatch);
    }
    Ok(())
}

fn validate_tensor(
    manifest: &ModelManifest<'_>,
    directory: &[DirectoryEntry],
    tensor_id: u32,
    expected_rank: u8,
    expected_dimensions: [u32; 4],
    parameter_sum: &mut u64,
    maximum_block: &mut u64,
) -> Result<(), ModelLoadError> {
    let tensor = manifest
        .find_tensor(tensor_id)
        .ok_or(ModelLoadError::MissingTensor)?;
    if tensor.rank != expected_rank || tensor.dimensions != expected_dimensions {
        return Err(ModelLoadError::TensorShapeMismatch);
    }
    if tensor.dtype != TensorDType::F32
        || tensor.quantization != 0
        || tensor.scale_tensor_id != NO_SCALE_TENSOR
    {
        return Err(ModelLoadError::UnsupportedTensorEncoding);
    }
    let entry = directory
        .get(tensor.block_index as usize)
        .ok_or(ModelLoadError::InvalidBlock)?;
    require_checked_raw_tensor(entry)?;
    *parameter_sum = parameter_sum
        .checked_add(tensor.element_count)
        .ok_or(ModelLoadError::SizeOverflow)?;
    *maximum_block = (*maximum_block).max(entry.stored_length);
    Ok(())
}

fn require_checked_raw_tensor(entry: &DirectoryEntry) -> Result<(), ModelLoadError> {
    if entry.block_kind != BLOCK_TENSOR_DATA
        || entry.codec != CODEC_RAW
        || entry.quantization != 0
        || entry.flags != 0
        || entry.checksum_kind != 1
        || entry.stored_length != entry.unpacked_length
    {
        return Err(ModelLoadError::UnsupportedTensorEncoding);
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
        },
        vocabulary_size,
        max_context,
    })
}

fn checked_metadata_entry<'a>(
    directory: &'a [DirectoryEntry],
    index: usize,
    expected_kind: u16,
) -> Result<&'a DirectoryEntry, ModelLoadError> {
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
        if entry.block_kind == expected_kind {
            if found.replace(index).is_some() {
                return Err(ModelLoadError::DuplicateBlock);
            }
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
    use orx_format::{sha256, DIRECTORY_ENTRY_LEN, HEADER_LEN, MAGIC};
    use std::io::Cursor;
    use std::sync::atomic::AtomicBool;

    const VOCABULARY: usize = 257;
    const HIDDEN: usize = 4;
    const INTERMEDIATE: usize = 4;
    const KV_WIDTH: usize = 2;
    const LAYERS: usize = 1;
    const CONTEXT: usize = 4;
    const WEIGHT_ELEMENTS: usize = 1_136;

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
                .copy_from_slice(&token);
            payload_cursor += token.len();
        }

        (tokenizer, vocabulary)
    }

    fn tensor_descriptor(
        bytes: &mut [u8],
        record_index: usize,
        tensor_id: u32,
        block_index: u32,
        rank: u8,
        dimensions: [u32; 4],
        element_count: u64,
    ) {
        let start = 80 + record_index * 48;
        bytes[start..start + 4].copy_from_slice(&tensor_id.to_le_bytes());
        bytes[start + 4..start + 8].copy_from_slice(&block_index.to_le_bytes());
        bytes[start + 8] = TensorDType::F32 as u8;
        bytes[start + 9] = 0;
        bytes[start + 10] = rank;
        bytes[start + 11] = 0;
        for (index, dimension) in dimensions.iter().enumerate() {
            let offset = start + 12 + index * 4;
            bytes[offset..offset + 4].copy_from_slice(&dimension.to_le_bytes());
        }
        bytes[start + 28..start + 36].copy_from_slice(&element_count.to_le_bytes());
        bytes[start + 36..start + 40].copy_from_slice(&NO_SCALE_TENSOR.to_le_bytes());
    }

    fn make_weights() -> Vec<Vec<u8>> {
        let mut tensors = Vec::new();
        let mut embedding = vec![0.0_f32; VOCABULARY * HIDDEN];
        embedding[HIDDEN..2 * HIDDEN].fill(1.0);
        embedding[256 * HIDDEN..257 * HIDDEN].fill(2.0);
        tensors.push(embedding);

        tensors.push(vec![1.0_f32; HIDDEN]);

        let mut layer = vec![
            vec![0.0_f32; HIDDEN],
            vec![0.0_f32; HIDDEN * HIDDEN],
            vec![0.0_f32; KV_WIDTH * HIDDEN],
            vec![0.0_f32; KV_WIDTH * HIDDEN],
            vec![0.0_f32; HIDDEN * HIDDEN],
            vec![0.0_f32; HIDDEN],
            vec![0.0_f32; INTERMEDIATE * HIDDEN],
            vec![0.0_f32; INTERMEDIATE * HIDDEN],
            vec![0.0_f32; HIDDEN * INTERMEDIATE],
        ];
        tensors.append(&mut layer);

        tensors
            .into_iter()
            .map(|values| {
                values
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<u8>>()
            })
            .collect()
    }

    fn make_orx_file() -> Vec<u8> {
        let (tokenizer, vocabulary) = tokenizer_blocks();
        let tensor_data = make_weights();
        let mut manifest = vec![0_u8; 80 + 11 * 48];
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
        manifest[48..52].copy_from_slice(&11_u32.to_le_bytes());
        manifest[52..56].copy_from_slice(&2_u32.to_le_bytes());
        manifest[56..60].copy_from_slice(&3_u32.to_le_bytes());
        manifest[60..68].copy_from_slice(&(WEIGHT_ELEMENTS as u64).to_le_bytes());
        manifest[68..72].copy_from_slice(&1_u32.to_le_bytes());

        tensor_descriptor(
            &mut manifest,
            0,
            1,
            4,
            2,
            [VOCABULARY as u32, HIDDEN as u32, 0, 0],
            (VOCABULARY * HIDDEN) as u64,
        );
        tensor_descriptor(
            &mut manifest,
            1,
            2,
            5,
            1,
            [HIDDEN as u32, 0, 0, 0],
            HIDDEN as u64,
        );
        let dims = [
            ([HIDDEN as u32, 0, 0, 0], HIDDEN as u64),
            (
                [HIDDEN as u32, HIDDEN as u32, 0, 0],
                (HIDDEN * HIDDEN) as u64,
            ),
            (
                [KV_WIDTH as u32, HIDDEN as u32, 0, 0],
                (KV_WIDTH * HIDDEN) as u64,
            ),
            (
                [KV_WIDTH as u32, HIDDEN as u32, 0, 0],
                (KV_WIDTH * HIDDEN) as u64,
            ),
            (
                [HIDDEN as u32, HIDDEN as u32, 0, 0],
                (HIDDEN * HIDDEN) as u64,
            ),
            ([HIDDEN as u32, 0, 0, 0], HIDDEN as u64),
            (
                [INTERMEDIATE as u32, HIDDEN as u32, 0, 0],
                (INTERMEDIATE * HIDDEN) as u64,
            ),
            (
                [INTERMEDIATE as u32, HIDDEN as u32, 0, 0],
                (INTERMEDIATE * HIDDEN) as u64,
            ),
            (
                [HIDDEN as u32, INTERMEDIATE as u32, 0, 0],
                (HIDDEN * INTERMEDIATE) as u64,
            ),
        ];
        for (layer_tensor, (dimensions, count)) in dims.into_iter().enumerate() {
            tensor_descriptor(
                &mut manifest,
                layer_tensor + 2,
                16 + layer_tensor as u32,
                6 + layer_tensor as u32,
                if layer_tensor == 0 || layer_tensor == 5 {
                    1
                } else {
                    2
                },
                dimensions,
                count,
            );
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

        let mut blocks = vec![
            (BLOCK_MANIFEST, manifest),
            (BLOCK_MODEL_CONFIG, config),
            (BLOCK_TOKENIZER, tokenizer),
            (BLOCK_TOKEN_VOCAB, vocabulary),
        ];
        for tensor in tensor_data {
            blocks.push((BLOCK_TENSOR_DATA, tensor));
        }

        let directory_offset = HEADER_LEN;
        let directory_bytes = blocks.len() * DIRECTORY_ENTRY_LEN;
        let mut file = vec![0_u8; directory_offset + directory_bytes];
        let mut entry_data = Vec::new();

        for (kind, block) in &blocks {
            let padding = (8 - file.len() % 8) % 8;
            file.resize(file.len() + padding, 0);
            let offset = file.len();
            file.extend_from_slice(block);
            entry_data.push((*kind, offset, block.len(), sha256(block)));
        }

        file[0..4].copy_from_slice(&MAGIC);
        file[4..6].copy_from_slice(&0_u16.to_le_bytes());
        file[6..8].copy_from_slice(&0_u16.to_le_bytes());
        file[8..10].copy_from_slice(&1_u16.to_le_bytes());
        file[10..12].copy_from_slice(&(HEADER_LEN as u16).to_le_bytes());
        file[16..24].copy_from_slice(&(directory_offset as u64).to_le_bytes());
        file[24..28].copy_from_slice(&(blocks.len() as u32).to_le_bytes());
        file[28..32].copy_from_slice(&(DIRECTORY_ENTRY_LEN as u32).to_le_bytes());
        file[32..40].copy_from_slice(&(file.len() as u64).to_le_bytes());

        for (index, (kind, offset, length, checksum)) in entry_data.iter().enumerate() {
            let start = directory_offset + index * DIRECTORY_ENTRY_LEN;
            file[start..start + 2].copy_from_slice(&kind.to_le_bytes());
            file[start + 2] = CODEC_RAW;
            file[start + 3] = 0;
            file[start + 8..start + 16].copy_from_slice(&(*offset as u64).to_le_bytes());
            file[start + 16..start + 24].copy_from_slice(&(*length as u64).to_le_bytes());
            file[start + 24..start + 32].copy_from_slice(&(*length as u64).to_le_bytes());
            file[start + 32..start + 36].copy_from_slice(&8_u32.to_le_bytes());
            file[start + 36..start + 38].copy_from_slice(&1_u16.to_le_bytes());
            file[start + 40..start + 72].copy_from_slice(checksum);
        }
        file
    }

    #[test]
    fn inspects_loads_and_generates_eos_from_complete_orx_model() {
        let file = make_orx_file();
        let mut reader = OrxReader::open(Cursor::new(file)).expect("valid ORX");
        let mut manifest_buffer = vec![0_u8; 80 + 11 * 48];
        let mut config_buffer = vec![0_u8; DECODER_CONFIG_BLOCK_LEN];
        let requirements = inspect_decoder_load_requirements(
            &mut reader,
            &mut manifest_buffer,
            &mut config_buffer,
        )
        .expect("inspect model");
        assert_eq!(requirements.weight_buffer_elements, WEIGHT_ELEMENTS);
        assert_eq!(
            requirements.kv_buffer_elements_each,
            LAYERS * CONTEXT * 1 * 2
        );
        assert_eq!(requirements.scratch_f64_elements, CONTEXT);

        let mut tokenizer_buffer = vec![0_u8; requirements.tokenizer_buffer_bytes];
        let mut vocabulary_buffer = vec![0_u8; requirements.vocabulary_buffer_bytes];
        let mut tensor_buffer = vec![0_u8; requirements.tensor_buffer_bytes];
        let mut weight_storage = vec![0.0_f32; requirements.weight_buffer_elements];
        let artifact = load_decoder_artifact(
            &mut reader,
            &mut manifest_buffer,
            &mut config_buffer,
            &mut tokenizer_buffer,
            &mut vocabulary_buffer,
            &mut tensor_buffer,
            &mut weight_storage,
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

        let mut bpe_scratch = orion_tokenizer::BpeScratch::new(16).expect("BPE scratch");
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
        let mut key = [0.0_f32; 2];
        let mut value = [0.0_f32; 2];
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
        .expect("generate from ORX model");

        assert_eq!(output[0], 256);
        assert_eq!(result.stop_reason, StopReason::Eos);
        assert_eq!(result.generated_tokens, 1);
    }

    #[test]
    fn loader_rejects_corrupted_tensor_checksum() {
        let mut file = make_orx_file();
        let directory_offset = HEADER_LEN;
        let tensor_index = 14;
        let entry = directory_offset + tensor_index * DIRECTORY_ENTRY_LEN;
        let offset =
            u64::from_le_bytes(file[entry + 8..entry + 16].try_into().expect("offset")) as usize;
        file[offset] ^= 1;

        let mut reader = OrxReader::open(Cursor::new(file)).expect("ORX metadata is intact");
        let mut manifest_buffer = vec![0_u8; 80 + 11 * 48];
        let mut config_buffer = vec![0_u8; DECODER_CONFIG_BLOCK_LEN];
        let requirements = inspect_decoder_load_requirements(
            &mut reader,
            &mut manifest_buffer,
            &mut config_buffer,
        )
        .expect("metadata is valid");
        let mut tokenizer_buffer = vec![0_u8; requirements.tokenizer_buffer_bytes];
        let mut vocabulary_buffer = vec![0_u8; requirements.vocabulary_buffer_bytes];
        let mut tensor_buffer = vec![0_u8; requirements.tensor_buffer_bytes];
        let mut weight_storage = vec![0.0_f32; requirements.weight_buffer_elements];

        assert_eq!(
            load_decoder_artifact(
                &mut reader,
                &mut manifest_buffer,
                &mut config_buffer,
                &mut tokenizer_buffer,
                &mut vocabulary_buffer,
                &mut tensor_buffer,
                &mut weight_storage,
            )
            .err(),
            Some(ModelLoadError::Orx(ParseError::ChecksumMismatch))
        );
    }
}
