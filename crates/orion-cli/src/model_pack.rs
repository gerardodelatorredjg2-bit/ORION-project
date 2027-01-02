//! Empaqueta un checkpoint Safetensors validado como un ORX ORION_DECODER_V1.
//!
//! El mapa semántico es deliberadamente estricto: no infiere capas ni tensores
//! por heurísticas. Solo acepta el contrato exacto del trainer ORION y F32.
//! Los payloads se copian por streaming en rangos de 64 KiB; no se materializan
//! las matrices completas en RAM.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use orion_import::{
    inspect_safetensors_shard_set, ImportLimits, ShardSetIndex, TargetDType, TensorMapping,
    TensorTransform,
};
use orion_runtime::manifest::{
    ManifestSpec, TensorDType, TensorDescriptor, MANIFEST_HEADER_LEN, MAX_TENSORS, NO_SCALE_TENSOR,
    TENSOR_DESCRIPTOR_LEN,
};
use orion_runtime::model_loader::{
    inspect_decoder_load_requirements, DECODER_CONFIG_BLOCK_LEN, DECODER_CONFIG_MAGIC,
};
use orion_runtime::model_pack::{write_model_orx_from_sources, ModelOrxSourceSpec};
use orion_tokenizer::{SpecialTokenKind, Tokenizer};
use orx_format::reader::OrxReader;
use orx_format::writer::{BlockData, BlockSourceInput};
use orx_format::{
    Sha256, BLOCK_MODEL_CONFIG, BLOCK_TENSOR_DATA, BLOCK_TOKENIZER, BLOCK_TOKEN_VOCAB, CODEC_RAW,
};

const ARCHITECTURE_ID: &str = "ORION_DECODER_V1";
const ARCHITECTURE_SCHEMA: &str = "orion-decoder-config-1";
const TRAINING_REPORT_SCHEMA: &str = "orion-training-result-1";
const CHECKPOINT_INDEX: &str = "model.safetensors.index.json";
const CONFIG_FILE: &str = "config.json";
const TRAINING_REPORT_FILE: &str = "training-report.json";
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_REPORT_BYTES: u64 = 16 * 1024 * 1024;
const MAX_TOKENIZER_BYTES: u64 = 256 * 1024 * 1024;

type PackResult<T> = Result<T, Box<dyn Error>>;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CheckpointConfig {
    model_id: String,
    architecture_id: String,
    architecture_config: ArchitectureConfig,
    parameter_count: u64,
    vocabulary_size: u32,
    max_context: u32,
    tie_word_embeddings: bool,
    tensor_dtype: String,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ArchitectureConfig {
    schema_version: String,
    vocabulary_size: u32,
    hidden_size: u32,
    layer_count: u32,
    query_heads: u32,
    kv_heads: u32,
    intermediate_size: u32,
    max_context: u32,
    rms_epsilon: f64,
    rope_theta: f64,
    rope_layout: String,
    tied_embeddings: bool,
    attention_bias: bool,
}

#[derive(Debug, Deserialize, Serialize)]
struct TrainingReport {
    schema_version: String,
    status: String,
    model_id: String,
    architecture_id: String,
    parameter_count: u64,
    test_opened: bool,
    test_included: bool,
    provenance: TrainingProvenance,
    checkpoint: CheckpointReport,
}

#[derive(Debug, Deserialize, Serialize)]
struct TrainingProvenance {
    tokenizer_bundle_sha256: String,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CheckpointReport {
    format: String,
    dtype: String,
    shards: BTreeMap<String, String>,
    index: String,
    total_tensor_bytes: u64,
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
struct ExpectedTensor {
    name: String,
    tensor_id: u32,
    dimensions: Vec<u64>,
}

#[derive(Debug)]
struct CliArgs {
    checkpoint_dir: PathBuf,
    tokenizer_otk: PathBuf,
    tokenizer_otv: PathBuf,
    output: PathBuf,
}

struct FiniteF32Reader {
    file: File,
    carry: [u8; 4],
    carry_len: usize,
}

impl FiniteF32Reader {
    fn new(file: File) -> Self {
        Self {
            file,
            carry: [0; 4],
            carry_len: 0,
        }
    }

    fn validate_value(bytes: [u8; 4]) -> io::Result<()> {
        let value = f32::from_le_bytes(bytes);
        if !value.is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Safetensors contiene un peso F32 no finito",
            ));
        }
        Ok(())
    }
}

impl Read for FiniteF32Reader {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if buffer.is_empty() {
            return Ok(0);
        }
        let count = self.file.read(buffer)?;
        if count == 0 {
            if self.carry_len != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "payload F32 truncado entre elementos",
                ));
            }
            return Ok(0);
        }

        let mut cursor = 0_usize;
        if self.carry_len > 0 {
            let needed = 4 - self.carry_len;
            let copied = needed.min(count);
            self.carry[self.carry_len..self.carry_len + copied].copy_from_slice(&buffer[..copied]);
            self.carry_len += copied;
            cursor += copied;
            if self.carry_len == 4 {
                Self::validate_value([self.carry[0], self.carry[1], self.carry[2], self.carry[3]])?;
                self.carry_len = 0;
            }
        }

        let complete_bytes = ((count - cursor) / 4) * 4;
        for value in buffer[cursor..cursor + complete_bytes].chunks_exact(4) {
            Self::validate_value([value[0], value[1], value[2], value[3]])?;
        }
        cursor += complete_bytes;

        let remaining = count - cursor;
        if remaining > 0 {
            self.carry[..remaining].copy_from_slice(&buffer[cursor..count]);
            self.carry_len = remaining;
        }
        Ok(count)
    }
}

impl Seek for FiniteF32Reader {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        if self.carry_len != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "seek antes de completar un valor F32",
            ));
        }
        self.file.seek(position)
    }
}

fn invalid(message: impl Into<String>) -> Box<dyn Error> {
    Box::new(io::Error::new(io::ErrorKind::InvalidData, message.into()))
}

fn checked_regular_file(path: &Path, max_bytes: u64, label: &str) -> PackResult<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(invalid(format!(
            "{label} debe ser un archivo regular y no un enlace simbólico"
        )));
    }
    if metadata.len() > max_bytes {
        return Err(invalid(format!(
            "{label} supera el límite de {max_bytes} bytes"
        )));
    }
    Ok(fs::read(path)?)
}

fn open_shard_file(root: &Path, name: &str) -> io::Result<File> {
    let path = root.join(name);
    let metadata = fs::symlink_metadata(&path)?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "el shard debe ser un archivo regular sin enlaces simbólicos",
        ));
    }
    let canonical = fs::canonicalize(&path)?;
    if canonical.parent() != Some(root) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "la ruta del shard sale del directorio de checkpoint",
        ));
    }
    File::open(canonical)
}

fn sha256_file(path: &Path) -> PackResult<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(hex(&digest.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        output.push(char::from(DIGITS[(byte >> 4) as usize]));
        output.push(char::from(DIGITS[(byte & 0x0f) as usize]));
    }
    output
}

fn tokenizer_bundle_sha256(tokenizer: &[u8], vocabulary: &[u8]) -> String {
    let mut artifacts = BTreeMap::new();
    artifacts.insert("tokenizer.otk", hex(&orx_format::sha256(tokenizer)));
    artifacts.insert("token_vocab.otv", hex(&orx_format::sha256(vocabulary)));
    let identity =
        serde_json::to_vec(&artifacts).expect("serializar BTreeMap de hashes no debería fallar");
    hex(&orx_format::sha256(&identity))
}

fn validate_architecture(config: &CheckpointConfig) -> PackResult<u64> {
    let a = &config.architecture_config;
    if config.model_id.trim().is_empty() {
        return Err(invalid("model_id está vacío"));
    }
    if config.architecture_id != ARCHITECTURE_ID
        || a.schema_version != ARCHITECTURE_SCHEMA
        || a.rope_layout != "interleaved"
        || !config.tie_word_embeddings
        || !a.tied_embeddings
        || a.attention_bias
    {
        return Err(invalid(
            "config.json no cumple el contrato ORION_DECODER_V1",
        ));
    }
    if config.vocabulary_size != a.vocabulary_size || config.max_context != a.max_context {
        return Err(invalid(
            "las dimensiones duplicadas en config.json no coinciden",
        ));
    }
    if a.layer_count > (MAX_TENSORS - 2) / 9 {
        return Err(invalid("layer_count supera el límite de descriptores ORMF"));
    }
    if a.vocabulary_size == 0
        || a.hidden_size == 0
        || a.layer_count == 0
        || a.query_heads == 0
        || a.kv_heads == 0
        || a.intermediate_size == 0
        || a.max_context == 0
        || a.kv_heads > a.query_heads
        || a.query_heads % a.kv_heads != 0
        || a.hidden_size % a.query_heads != 0
        || (a.hidden_size / a.query_heads) % 2 != 0
        || !a.rms_epsilon.is_finite()
        || a.rms_epsilon <= 0.0
        || !a.rope_theta.is_finite()
        || a.rope_theta <= 0.0
    {
        return Err(invalid(
            "las dimensiones de ORION_DECODER_V1 no son válidas",
        ));
    }
    let rope_theta = a.rope_theta as f32;
    let rms_epsilon = a.rms_epsilon as f32;
    if !rope_theta.is_finite()
        || rope_theta <= 0.0
        || !rms_epsilon.is_finite()
        || rms_epsilon <= 0.0
    {
        return Err(invalid(
            "rope_theta o rms_epsilon no se pueden representar como F32",
        ));
    }
    if config.tensor_dtype != "F32" {
        return Err(invalid(
            "esta versión del empaquetador solo admite checkpoint F32",
        ));
    }

    let hidden = u64::from(a.hidden_size);
    let kv_width = u64::from(a.kv_heads)
        .checked_mul(hidden / u64::from(a.query_heads))
        .ok_or_else(|| invalid("overflow al calcular kv_width"))?;
    let layer_matrices = 2_u64
        .checked_mul(hidden)
        .and_then(|v| v.checked_mul(hidden))
        .and_then(|v| {
            2_u64
                .checked_mul(kv_width)
                .and_then(|x| x.checked_mul(hidden))
                .and_then(|x| v.checked_add(x))
        })
        .and_then(|v| {
            3_u64
                .checked_mul(u64::from(a.intermediate_size))
                .and_then(|x| x.checked_mul(hidden))
                .and_then(|x| v.checked_add(x))
        })
        .ok_or_else(|| invalid("overflow al calcular matrices"))?;
    let matrix_count = u64::from(a.vocabulary_size)
        .checked_mul(hidden)
        .and_then(|v| {
            u64::from(a.layer_count)
                .checked_mul(layer_matrices)
                .and_then(|x| v.checked_add(x))
        })
        .ok_or_else(|| invalid("overflow al calcular parámetros"))?;
    let norm_count = u64::from(a.layer_count)
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .and_then(|v| v.checked_mul(hidden))
        .ok_or_else(|| invalid("overflow al calcular normas"))?;
    let total = matrix_count
        .checked_add(norm_count)
        .ok_or_else(|| invalid("overflow al sumar parámetros"))?;
    if total != config.parameter_count {
        return Err(invalid(
            "parameter_count no coincide con architecture_config",
        ));
    }
    Ok(total)
}

fn expected_tensors(config: &ArchitectureConfig) -> PackResult<Vec<ExpectedTensor>> {
    let hidden = u64::from(config.hidden_size);
    let kv_width = u64::from(config.kv_heads)
        .checked_mul(hidden / u64::from(config.query_heads))
        .ok_or_else(|| invalid("overflow al calcular kv_width"))?;
    let intermediate = u64::from(config.intermediate_size);
    let mut tensors = Vec::new();
    let tensor_count = usize::try_from(config.layer_count)
        .ok()
        .and_then(|count| count.checked_mul(9))
        .and_then(|count| count.checked_add(2))
        .ok_or_else(|| invalid("overflow al calcular el número de tensores"))?;
    tensors
        .try_reserve_exact(tensor_count)
        .map_err(|_| invalid("no hay memoria para el mapa de tensores"))?;
    tensors.push(ExpectedTensor {
        name: "token_embeddings.weight".to_string(),
        tensor_id: 1,
        dimensions: vec![u64::from(config.vocabulary_size), hidden],
    });
    tensors.push(ExpectedTensor {
        name: "final_norm.weight".to_string(),
        tensor_id: 2,
        dimensions: vec![hidden],
    });
    for layer in 0..config.layer_count {
        let base = 16_u32
            .checked_add(
                layer
                    .checked_mul(16)
                    .ok_or_else(|| invalid("overflow tensor id"))?,
            )
            .ok_or_else(|| invalid("overflow tensor id"))?;
        let prefix = format!("layers.{layer}.");
        let specs = [
            ("attention_norm.weight", 0_u32, vec![hidden]),
            ("query_projection.weight", 1, vec![hidden, hidden]),
            ("key_projection.weight", 2, vec![kv_width, hidden]),
            ("value_projection.weight", 3, vec![kv_width, hidden]),
            ("attention_output.weight", 4, vec![hidden, hidden]),
            ("ffn_norm.weight", 5, vec![hidden]),
            ("gate_projection.weight", 6, vec![intermediate, hidden]),
            ("up_projection.weight", 7, vec![intermediate, hidden]),
            ("down_projection.weight", 8, vec![hidden, intermediate]),
        ];
        for (suffix, offset, dimensions) in specs {
            tensors.push(ExpectedTensor {
                name: format!("{prefix}{suffix}"),
                tensor_id: base + offset,
                dimensions,
            });
        }
    }
    tensors.sort_by_key(|tensor| tensor.tensor_id);
    Ok(tensors)
}

fn validate_report(config: &CheckpointConfig, report: &TrainingReport) -> PackResult<()> {
    if report.schema_version != TRAINING_REPORT_SCHEMA
        || report.status != "completed"
        || report.model_id != config.model_id
        || report.architecture_id != ARCHITECTURE_ID
        || report.parameter_count != config.parameter_count
        || report.test_opened
        || report.test_included
    {
        return Err(invalid(
            "training-report.json no acredita un checkpoint ORION completado y compatible",
        ));
    }
    if report.checkpoint.format != "Safetensors"
        || report.checkpoint.dtype != "F32"
        || report.checkpoint.index != CHECKPOINT_INDEX
        || report.checkpoint.shards.is_empty()
    {
        return Err(invalid(
            "training-report.json no describe un checkpoint Safetensors F32 compatible",
        ));
    }
    if report.provenance.tokenizer_bundle_sha256.len() != 64
        || !report
            .provenance
            .tokenizer_bundle_sha256
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(invalid(
            "training-report no contiene un tokenizer_bundle_sha256 válido",
        ));
    }
    for (name, digest) in &report.checkpoint.shards {
        if name.is_empty()
            || digest.len() != 64
            || !digest.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(invalid(
                "training-report contiene un nombre o SHA-256 de shard no válido",
            ));
        }
    }
    Ok(())
}

fn validate_index_and_tensors(
    root: &Path,
    shard_set: &ShardSetIndex,
    expected: &[ExpectedTensor],
    report: &TrainingReport,
) -> PackResult<()> {
    let actual_names: BTreeSet<&str> = shard_set
        .tensors
        .iter()
        .map(|tensor| tensor.name.as_str())
        .collect();
    let expected_names: BTreeSet<&str> =
        expected.iter().map(|tensor| tensor.name.as_str()).collect();
    if actual_names != expected_names {
        return Err(invalid(
            "el checkpoint Safetensors no contiene exactamente los tensores esperados",
        ));
    }
    if shard_set.total_tensor_bytes != report.checkpoint.total_tensor_bytes {
        return Err(invalid(
            "total_tensor_bytes no coincide con training-report.json",
        ));
    }

    let actual_shards: BTreeSet<&str> = shard_set
        .shards
        .iter()
        .map(|shard| shard.file_name.as_str())
        .collect();
    let report_shards: BTreeSet<&str> = report
        .checkpoint
        .shards
        .keys()
        .map(String::as_str)
        .collect();
    if actual_shards != report_shards {
        return Err(invalid(
            "el conjunto de archivos shard no coincide con training-report.json",
        ));
    }
    if report.checkpoint.weight_map.len() != shard_set.tensors.len() {
        return Err(invalid(
            "weight_map del training report no coincide con los tensores Safetensors",
        ));
    }
    for tensor in &shard_set.tensors {
        if report.checkpoint.weight_map.get(&tensor.name) != Some(&tensor.shard_name) {
            return Err(invalid(format!(
                "weight_map no coincide para el tensor {}",
                tensor.name
            )));
        }
    }
    for (shard_name, expected_sha) in &report.checkpoint.shards {
        let path = root.join(shard_name);
        let actual_sha = sha256_file(&path)?;
        if !actual_sha.eq_ignore_ascii_case(expected_sha) {
            return Err(invalid(format!("SHA-256 cambió para {shard_name}")));
        }
    }

    Ok(())
}

fn build_mappings<'a>(expected: &'a [ExpectedTensor]) -> Vec<TensorMapping<'a>> {
    expected
        .iter()
        .enumerate()
        .map(|(index, tensor)| TensorMapping {
            source_name: tensor.name.as_str(),
            target_tensor_id: tensor.tensor_id,
            target_block_index: 4 + index as u32,
            target_dtype: TargetDType::F32,
            transform: TensorTransform::Copy,
        })
        .collect()
}

fn read_and_validate_tokenizer(
    otk: &Path,
    otv: &Path,
    vocab_size: u32,
) -> PackResult<(Vec<u8>, Vec<u8>)> {
    let tokenizer = checked_regular_file(otk, MAX_TOKENIZER_BYTES, "OTK")?;
    let vocabulary = checked_regular_file(otv, MAX_TOKENIZER_BYTES, "OTV")?;
    let parsed = Tokenizer::parse(&tokenizer, &vocabulary)
        .map_err(|error| invalid(format!("tokenizer OTK/OTV no válido: {error}")))?;
    if parsed.vocab_size() != vocab_size || parsed.special_token_id(SpecialTokenKind::Eos).is_none()
    {
        return Err(invalid(
            "el vocabulario OTK/OTV no coincide con el modelo o no contiene EOS",
        ));
    }
    Ok((tokenizer, vocabulary))
}

fn write_decoder_config(config: &ArchitectureConfig) -> Vec<u8> {
    let mut bytes = vec![0_u8; DECODER_CONFIG_BLOCK_LEN];
    bytes[0..4].copy_from_slice(&DECODER_CONFIG_MAGIC);
    bytes[4..6].copy_from_slice(&1_u16.to_le_bytes());
    bytes[6..8].copy_from_slice(&0_u16.to_le_bytes());
    bytes[8..10].copy_from_slice(&(DECODER_CONFIG_BLOCK_LEN as u16).to_le_bytes());
    bytes[10..12].copy_from_slice(&0_u16.to_le_bytes());
    bytes[12..16].copy_from_slice(&config.query_heads.to_le_bytes());
    bytes[16..20].copy_from_slice(&config.kv_heads.to_le_bytes());
    bytes[20..24].copy_from_slice(&config.intermediate_size.to_le_bytes());
    bytes[24..28].copy_from_slice(&(config.rope_theta as f32).to_bits().to_le_bytes());
    bytes[28..32].copy_from_slice(&(config.rms_epsilon as f32).to_bits().to_le_bytes());
    bytes
}

struct TempFileGuard {
    path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn open_output_temp(output: &Path) -> PackResult<(TempFileGuard, File)> {
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent = fs::canonicalize(parent)?;
    if !parent.is_dir() {
        return Err(invalid("el directorio destino no es una carpeta"));
    }
    let file_name = output
        .file_name()
        .ok_or_else(|| invalid("la ruta de salida no tiene nombre de archivo"))?;
    let final_path = parent.join(file_name);
    match fs::symlink_metadata(&final_path) {
        Ok(_) => {
            return Err(invalid(
                "el archivo ORX de salida ya existe; no se sobrescribe",
            ))
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(Box::new(error)),
    }
    let temp_name = format!("{}.tmp-{}", file_name.to_string_lossy(), std::process::id());
    let temp_path = parent.join(temp_name);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&temp_path)?;
    Ok((TempFileGuard { path: temp_path }, file))
}

fn pack_checkpoint(args: CliArgs) -> PackResult<serde_json::Value> {
    let root_meta = fs::symlink_metadata(&args.checkpoint_dir)?;
    if root_meta.file_type().is_symlink() || !root_meta.is_dir() {
        return Err(invalid(
            "checkpoint-dir debe ser una carpeta real y no un enlace simbólico",
        ));
    }
    let root = fs::canonicalize(&args.checkpoint_dir)?;
    let config_bytes =
        checked_regular_file(&root.join(CONFIG_FILE), MAX_CONFIG_BYTES, "config.json")?;
    let report_bytes = checked_regular_file(
        &root.join(TRAINING_REPORT_FILE),
        MAX_REPORT_BYTES,
        "training-report.json",
    )?;
    let config: CheckpointConfig = serde_json::from_slice(&config_bytes)?;
    let report: TrainingReport = serde_json::from_slice(&report_bytes)?;
    let parameter_count = validate_architecture(&config)?;
    validate_report(&config, &report)?;

    let (tokenizer, vocabulary) = read_and_validate_tokenizer(
        &args.tokenizer_otk,
        &args.tokenizer_otv,
        config.vocabulary_size,
    )?;
    let actual_tokenizer_bundle_sha = tokenizer_bundle_sha256(&tokenizer, &vocabulary);
    if !actual_tokenizer_bundle_sha.eq_ignore_ascii_case(&report.provenance.tokenizer_bundle_sha256)
    {
        return Err(invalid(
            "los archivos OTK/OTV no coinciden con tokenizer_bundle_sha256 del entrenamiento",
        ));
    }
    let index_path = root.join(CHECKPOINT_INDEX);
    let index_meta = fs::symlink_metadata(&index_path)?;
    if index_meta.file_type().is_symlink() || !index_meta.is_file() {
        return Err(invalid("el índice Safetensors debe ser un archivo regular"));
    }
    let mut index_reader = File::open(&index_path)?;
    let shard_set =
        inspect_safetensors_shard_set(&mut index_reader, ImportLimits::default(), |name| {
            open_shard_file(&root, name)
        })?;

    let expected = expected_tensors(&config.architecture_config)?;
    let expected_count: u64 = expected.iter().try_fold(0_u64, |sum, tensor| {
        let count = tensor
            .dimensions
            .iter()
            .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
            .ok_or_else(|| invalid("overflow en las dimensiones de un tensor"))?;
        sum.checked_add(count)
            .ok_or_else(|| invalid("overflow en el conteo de parámetros"))
    })?;
    if expected_count != parameter_count {
        return Err(invalid("el mapa de tensores no suma parameter_count"));
    }
    validate_index_and_tensors(&root, &shard_set, &expected, &report)?;

    let declarations = build_mappings(&expected);
    let validated = shard_set
        .validate_tensor_mappings(&declarations)
        .map_err(|error| invalid(format!("mapa Safetensors→ORMF rechazado: {error}")))?;
    if validated.len() != expected.len() {
        return Err(invalid("el número de asignaciones validadas no coincide"));
    }

    let mut descriptors = Vec::with_capacity(validated.len());
    for (mapping, expected_tensor) in validated.iter().zip(&expected) {
        let source = mapping.mapping.source;
        if source.name != expected_tensor.name
            || source.dtype != "F32"
            || source.shape != expected_tensor.dimensions
            || source.element_count != expected_tensor.dimensions.iter().product::<u64>()
            || mapping.mapping.target_dtype != TargetDType::F32
            || mapping.mapping.transform != TensorTransform::Copy
            || mapping.mapping.target_tensor_id != expected_tensor.tensor_id
        {
            return Err(invalid(format!(
                "forma, dtype o ID no coincide para {}",
                expected_tensor.name
            )));
        }
        descriptors.push(TensorDescriptor {
            tensor_id: mapping.mapping.target_tensor_id,
            block_index: mapping.mapping.target_block_index,
            dtype: TensorDType::F32,
            quantization: 0,
            rank: mapping.mapping.rank,
            dimensions: mapping.mapping.dimensions,
            element_count: mapping.mapping.element_count,
            scale_tensor_id: NO_SCALE_TENSOR,
        });
    }
    if descriptors
        .windows(2)
        .any(|pair| pair[0].tensor_id >= pair[1].tensor_id)
    {
        return Err(invalid(
            "los descriptores ORMF no están ordenados por tensor_id",
        ));
    }

    let model_config = write_decoder_config(&config.architecture_config);
    let mut tensor_sources = Vec::with_capacity(validated.len());
    for mapping in &validated {
        let shard_name = &shard_set
            .shards
            .get(mapping.shard_index)
            .ok_or_else(|| invalid("índice de shard fuera de rango"))?
            .file_name;
        let source = open_shard_file(&root, shard_name)?;
        tensor_sources.push(FiniteF32Reader::new(source));
    }

    let mut blocks = Vec::with_capacity(validated.len() + 3);
    blocks.push(BlockSourceInput {
        block_kind: BLOCK_TOKENIZER,
        codec: CODEC_RAW,
        quantization: 0,
        alignment: 8,
        unpacked_length: tokenizer.len() as u64,
        data: BlockData::Owned(tokenizer),
    });
    blocks.push(BlockSourceInput {
        block_kind: BLOCK_TOKEN_VOCAB,
        codec: CODEC_RAW,
        quantization: 0,
        alignment: 8,
        unpacked_length: vocabulary.len() as u64,
        data: BlockData::Owned(vocabulary),
    });
    blocks.push(BlockSourceInput {
        block_kind: BLOCK_MODEL_CONFIG,
        codec: CODEC_RAW,
        quantization: 0,
        alignment: 8,
        unpacked_length: model_config.len() as u64,
        data: BlockData::Owned(model_config),
    });
    for (mapping, source) in validated.iter().zip(tensor_sources.iter_mut()) {
        blocks.push(BlockSourceInput {
            block_kind: BLOCK_TENSOR_DATA,
            codec: CODEC_RAW,
            quantization: 0,
            alignment: 64,
            unpacked_length: mapping.mapping.output_byte_length,
            data: BlockData::Reader {
                source,
                offset: mapping.mapping.source.file_offset,
                length: mapping.mapping.source.byte_length,
            },
        });
    }

    let manifest = ManifestSpec {
        schema_minor: 1,
        architecture_id: ARCHITECTURE_ID,
        vocabulary_size: config.vocabulary_size,
        hidden_size: config.architecture_config.hidden_size,
        layer_count: config.architecture_config.layer_count,
        max_context: config.max_context,
        tokenizer_block_index: 1,
        vocabulary_block_index: 2,
        model_config_block_index: Some(3),
        tensors: &descriptors,
    };

    let (temp_guard, mut output_file) = open_output_temp(&args.output)?;
    let temp_path = temp_guard.path.clone();
    let write_result = write_model_orx_from_sources(
        ModelOrxSourceSpec {
            manifest,
            manifest_block_index: 0,
            blocks,
        },
        &mut output_file,
    );
    if let Err(error) = write_result {
        drop(output_file);
        return Err(invalid(format!(
            "no se pudo escribir el contenedor ORX: {error}"
        )));
    }
    output_file.flush()?;
    drop(output_file);
    drop(tensor_sources);

    let mut verification_file = File::open(&temp_path)?;
    let mut reader = OrxReader::open(&mut verification_file)?;
    let manifest_capacity = MANIFEST_HEADER_LEN
        .checked_add(
            descriptors
                .len()
                .checked_mul(TENSOR_DESCRIPTOR_LEN)
                .ok_or_else(|| invalid("overflow en ORMF"))?,
        )
        .ok_or_else(|| invalid("overflow en ORMF"))?;
    let mut manifest_buffer = vec![0_u8; manifest_capacity];
    let mut config_buffer = vec![0_u8; DECODER_CONFIG_BLOCK_LEN];
    let requirements =
        inspect_decoder_load_requirements(&mut reader, &mut manifest_buffer, &mut config_buffer)?;
    if requirements.weight_buffer_elements as u64 != parameter_count {
        drop(reader);
        drop(verification_file);
        return Err(invalid(
            "el ORX final no conserva el conteo exacto de parámetros",
        ));
    }
    drop(reader);
    drop(verification_file);

    for (shard_name, expected_sha) in &report.checkpoint.shards {
        let actual_sha = sha256_file(&root.join(shard_name))?;
        if !actual_sha.eq_ignore_ascii_case(expected_sha) {
            return Err(invalid(format!(
                "el shard {shard_name} cambió durante el empaquetado"
            )));
        }
    }

    let output_sha = sha256_file(&temp_path)?;
    let output_bytes = fs::metadata(&temp_path)?.len();
    let parent = fs::canonicalize(
        args.output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new(".")),
    )?;
    let final_path = parent.join(
        args.output
            .file_name()
            .ok_or_else(|| invalid("la salida no tiene nombre"))?,
    );
    fs::hard_link(&temp_path, &final_path)?;
    // TempFileGuard elimina el temporal al salir, también cuando cualquier
    // validación intermedia falla o el proceso devuelve un error.

    Ok(serde_json::json!({
        "status": "completed",
        "model_id": config.model_id,
        "architecture_id": ARCHITECTURE_ID,
        "parameter_count": parameter_count,
        "tensor_count": descriptors.len(),
        "vocabulary_size": config.vocabulary_size,
        "max_context": config.max_context,
        "dtype": "F32",
        "output": final_path,
        "output_bytes": output_bytes,
        "output_sha256": output_sha,
        "safetensors_tensor_bytes": shard_set.total_tensor_bytes,
        "runtime_validation": "inspect_decoder_load_requirements passed",
        "test_opened": false,
        "test_included": false
    }))
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let mut values = BTreeMap::<String, PathBuf>::new();
    let mut arguments = env::args_os().skip(1);
    while let Some(argument) = arguments.next() {
        let argument = argument.to_string_lossy().into_owned();
        if argument == "--help" || argument == "-h" {
            return Ok(None);
        }
        let value = arguments
            .next()
            .ok_or_else(|| format!("falta valor para {argument}"))?;
        let key = match argument.as_str() {
            "--checkpoint-dir" => "checkpoint-dir",
            "--tokenizer-otk" => "tokenizer-otk",
            "--tokenizer-otv" => "tokenizer-otv",
            "--output" => "output",
            _ => return Err(format!("opción desconocida: {argument}")),
        };
        if values
            .insert(key.to_string(), PathBuf::from(value))
            .is_some()
        {
            return Err(format!("opción repetida: {argument}"));
        }
    }
    let take = |key: &str| {
        values
            .get(key)
            .cloned()
            .ok_or_else(|| format!("falta --{key}"))
    };
    Ok(Some(CliArgs {
        checkpoint_dir: take("checkpoint-dir")?,
        tokenizer_otk: take("tokenizer-otk")?,
        tokenizer_otv: take("tokenizer-otv")?,
        output: take("output")?,
    }))
}

fn print_help() {
    println!(
        "orion-pack — empaqueta un checkpoint ORION_DECODER_V1 Safetensors como ORX\n\n\
         Uso:\n  orion-pack --checkpoint-dir DIR --tokenizer-otk FILE --tokenizer-otv FILE --output MODEL.orx\n\n\
         Requisitos:\n\
         - config.json y training-report.json de orion_training.train_decoder.\n\
         - model.safetensors.index.json y sus shards intactos.\n\
         - Tokenizer OTK/OTV v1 o v2 con el mismo vocabulario y token EOS.\n\
         - Solo tensores F32 del mapa exacto ORION_DECODER_V1.\n\n\
         El empaquetado transmite los pesos por streaming; no crea un duplicado global en RAM."
    );
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(Some(args)) => args,
        Ok(None) => {
            print_help();
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("orion-pack: {error}");
            print_help();
            return ExitCode::from(2);
        }
    };
    match pack_checkpoint(args) {
        Ok(report) => {
            println!(
                "{}",
                serde_json::to_string(&report).unwrap_or_else(|_| "{}".to_string())
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("orion-pack: {error}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use orion_runtime::decoder_layer::DecoderLayerScratch;
    use orion_runtime::decoder_model::{DecoderModelError, DecoderModelScratch, OrionDecoder};
    use orion_runtime::generation::AutoregressiveModel;
    use orion_runtime::model_loader::load_decoder_artifact;
    use orion_tokenizer::{train_byte_bpe, BpeTrainingConfig};
    use serde_json::json;

    fn write_safetensors(
        path: &Path,
        tensors: &[ExpectedTensor],
    ) -> (u64, BTreeMap<String, String>) {
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".to_string(), json!({"format":"pt"}));
        let mut payload = Vec::new();
        let mut weight_map = BTreeMap::new();
        for tensor in tensors {
            let count = tensor.dimensions.iter().product::<u64>() as usize;
            let start = payload.len();
            for index in 0..count {
                let value = if matches!(tensor.tensor_id, 2 | 16 | 21) {
                    1.0_f32
                } else {
                    let phase = (u64::from(tensor.tensor_id) * 13 + index as u64 * 7) % 29;
                    (phase as f32 - 14.0) * 0.01
                };
                payload.extend_from_slice(&value.to_le_bytes());
            }
            header.insert(
                tensor.name.clone(),
                json!({
                    "dtype": "F32",
                    "shape": tensor.dimensions,
                    "data_offsets": [start, payload.len()]
                }),
            );
            weight_map.insert(
                tensor.name.clone(),
                "model-00001-of-00001.safetensors".to_string(),
            );
        }
        let mut header_bytes = serde_json::to_vec(&header).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file = File::create(path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&payload).unwrap();
        (payload.len() as u64, weight_map)
    }

    #[test]
    fn packer_maps_expected_names_to_loader_tensor_ids_and_writes_orx() {
        let temp = std::env::temp_dir().join(format!("orion-pack-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp);
        fs::create_dir_all(&temp).unwrap();
        let checkpoint = temp.join("checkpoint");
        fs::create_dir_all(&checkpoint).unwrap();
        let config = CheckpointConfig {
            model_id: "ORION-Core-Synthetic".to_string(),
            architecture_id: ARCHITECTURE_ID.to_string(),
            architecture_config: ArchitectureConfig {
                schema_version: ARCHITECTURE_SCHEMA.to_string(),
                vocabulary_size: 270,
                hidden_size: 4,
                layer_count: 1,
                query_heads: 2,
                kv_heads: 1,
                intermediate_size: 8,
                max_context: 8,
                rms_epsilon: 1e-5,
                rope_theta: 10_000.0,
                rope_layout: "interleaved".to_string(),
                tied_embeddings: true,
                attention_bias: false,
            },
            parameter_count: 1236,
            vocabulary_size: 270,
            max_context: 8,
            tie_word_embeddings: true,
            tensor_dtype: "F32".to_string(),
        };
        let expected = expected_tensors(&config.architecture_config).unwrap();
        let index_path = checkpoint.join(CHECKPOINT_INDEX);
        let (total_size, weight_map) = write_safetensors(
            &checkpoint.join("model-00001-of-00001.safetensors"),
            &expected,
        );
        let index_doc = json!({
            "metadata": {"total_size": total_size},
            "weight_map": weight_map
        });
        fs::write(&index_path, serde_json::to_vec(&index_doc).unwrap()).unwrap();
        let shard_sha = sha256_file(&checkpoint.join("model-00001-of-00001.safetensors")).unwrap();
        let tokenizer = train_byte_bpe(
            &[
                "synthetic ORION tokenizer fixture",
                "synthetic ORION tokenizer fixture",
            ],
            BpeTrainingConfig {
                vocabulary_size: 270,
                min_frequency: 2,
            },
            &[SpecialTokenKind::Bos, SpecialTokenKind::Eos],
        )
        .unwrap();
        let (otk, otv) = tokenizer.serialize().unwrap();
        let report = TrainingReport {
            schema_version: TRAINING_REPORT_SCHEMA.to_string(),
            status: "completed".to_string(),
            model_id: config.model_id.clone(),
            architecture_id: ARCHITECTURE_ID.to_string(),
            parameter_count: config.parameter_count,
            test_opened: false,
            test_included: false,
            provenance: TrainingProvenance {
                tokenizer_bundle_sha256: tokenizer_bundle_sha256(&otk, &otv),
            },
            checkpoint: CheckpointReport {
                format: "Safetensors".to_string(),
                dtype: "F32".to_string(),
                shards: BTreeMap::from([(
                    "model-00001-of-00001.safetensors".to_string(),
                    shard_sha,
                )]),
                index: CHECKPOINT_INDEX.to_string(),
                total_tensor_bytes: total_size,
                weight_map: weight_map.clone(),
            },
        };
        fs::write(
            checkpoint.join(CONFIG_FILE),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        fs::write(
            checkpoint.join(TRAINING_REPORT_FILE),
            serde_json::to_vec(&report).unwrap(),
        )
        .unwrap();

        let otk_path = temp.join("tokenizer.otk");
        let otv_path = temp.join("token_vocab.otv");
        fs::write(&otk_path, otk).unwrap();
        fs::write(&otv_path, otv).unwrap();
        let output = temp.join("model.orx");

        let alternate_tokenizer = train_byte_bpe(
            &[
                "a different synthetic tokenizer fixture",
                "a different synthetic tokenizer fixture",
            ],
            BpeTrainingConfig {
                vocabulary_size: 270,
                min_frequency: 2,
            },
            &[SpecialTokenKind::Bos, SpecialTokenKind::Eos],
        )
        .unwrap();
        let (alternate_otk, alternate_otv) = alternate_tokenizer.serialize().unwrap();
        let alternate_otk_path = temp.join("alternate.otk");
        let alternate_otv_path = temp.join("alternate.otv");
        fs::write(&alternate_otk_path, alternate_otk).unwrap();
        fs::write(&alternate_otv_path, alternate_otv).unwrap();
        let mismatch = pack_checkpoint(CliArgs {
            checkpoint_dir: checkpoint.clone(),
            tokenizer_otk: alternate_otk_path,
            tokenizer_otv: alternate_otv_path,
            output: temp.join("mismatch.orx"),
        })
        .unwrap_err();
        assert!(mismatch.to_string().contains("tokenizer_bundle_sha256"));

        let result = pack_checkpoint(CliArgs {
            checkpoint_dir: checkpoint.clone(),
            tokenizer_otk: otk_path,
            tokenizer_otv: otv_path,
            output: output.clone(),
        })
        .unwrap();
        assert_eq!(result["status"], "completed");
        assert_eq!(result["parameter_count"], 1236);
        assert_eq!(result["tensor_count"], 11);
        assert!(output.is_file());

        let mut orx = OrxReader::open(File::open(&output).unwrap()).unwrap();
        let mut manifest = vec![0_u8; MANIFEST_HEADER_LEN + 11 * TENSOR_DESCRIPTOR_LEN];
        let mut decoder_config = vec![0_u8; DECODER_CONFIG_BLOCK_LEN];
        let requirements =
            inspect_decoder_load_requirements(&mut orx, &mut manifest, &mut decoder_config)
                .unwrap();
        assert_eq!(requirements.weight_buffer_elements, 1236);

        // Load the exact ORX through the production loader, then execute the
        // Rust decoder session on the prompt used to produce the PyTorch golden.
        let mut manifest_buffer = vec![0_u8; requirements.manifest_buffer_bytes];
        let mut config_buffer = vec![0_u8; requirements.config_buffer_bytes];
        let mut tokenizer_buffer = vec![0_u8; requirements.tokenizer_buffer_bytes];
        let mut vocabulary_buffer = vec![0_u8; requirements.vocabulary_buffer_bytes];
        let mut tensor_buffer = vec![0_u8; requirements.tensor_buffer_bytes];
        let mut weight_storage = vec![0.0_f32; requirements.weight_buffer_elements];
        let mut packed_weight_storage = vec![0_u8; requirements.packed_weight_buffer_bytes];
        let artifact = load_decoder_artifact(
            &mut orx,
            &mut manifest_buffer,
            &mut config_buffer,
            &mut tokenizer_buffer,
            &mut vocabulary_buffer,
            &mut tensor_buffer,
            &mut weight_storage,
            &mut packed_weight_storage,
        )
        .unwrap();

        let decoder_config = artifact.config;
        let hidden = decoder_config.layer.hidden_size;
        let kv_width = decoder_config.layer.kv_heads * decoder_config.layer.head_dim;
        let intermediate = decoder_config.layer.intermediate_size;
        let mut scratch_hidden = vec![0.0_f32; hidden];
        let mut scratch_final_normalized = vec![0.0_f32; hidden];
        let mut scratch_residual = vec![0.0_f32; hidden];
        let mut scratch_normalized = vec![0.0_f32; hidden];
        let mut scratch_query = vec![0.0_f32; hidden];
        let mut scratch_key = vec![0.0_f32; kv_width];
        let mut scratch_value = vec![0.0_f32; kv_width];
        let mut scratch_attention = vec![0.0_f32; hidden];
        let mut scratch_scores = vec![0.0_f64; decoder_config.max_context];
        let mut scratch_gate = vec![0.0_f32; intermediate];
        let mut scratch_up = vec![0.0_f32; intermediate];
        let scratch = DecoderModelScratch {
            hidden: &mut scratch_hidden,
            final_normalized: &mut scratch_final_normalized,
            layer: DecoderLayerScratch {
                residual: &mut scratch_residual,
                normalized: &mut scratch_normalized,
                query: &mut scratch_query,
                key: &mut scratch_key,
                value: &mut scratch_value,
                attention: &mut scratch_attention,
                scores: &mut scratch_scores,
                gate: &mut scratch_gate,
                up: &mut scratch_up,
            },
        };
        let decoder =
            OrionDecoder::new(decoder_config, artifact.weights.as_decoder_weights()).unwrap();
        let mut keys = vec![0.0_f32; requirements.kv_buffer_elements_each];
        let mut values = vec![0.0_f32; requirements.kv_buffer_elements_each];
        let mut session = decoder
            .create_session(&mut keys, &mut values, scratch)
            .unwrap();
        let prompt = [1_u32, 2, 3, 4];
        let mut logits = vec![0.0_f32; decoder_config.vocabulary_size];
        session.prefill(&prompt, &mut logits).unwrap();
        assert_eq!(session.context_len(), prompt.len());
        assert!(logits.iter().all(|value| value.is_finite()));

        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../fixtures/orion-decoder-v1-parity.json"
        ))
        .unwrap();
        let indices = fixture["sampled_logit_indices"].as_array().unwrap();
        let expected = fixture["sampled_logits"].as_array().unwrap();
        assert_eq!(indices.len(), expected.len());
        for (index, expected_value) in indices.iter().zip(expected) {
            let index = index.as_u64().unwrap() as usize;
            let expected_value = expected_value.as_f64().unwrap() as f32;
            let actual = logits[index];
            let difference = (actual - expected_value).abs();
            assert!(
                difference <= 3.0e-5,
                "logit[{index}] differs from PyTorch golden: actual={actual}, expected={expected_value}, abs_diff={difference}"
            );
        }
        let mut greedy_token = 0_usize;
        for index in 1..logits.len() {
            if logits[index] > logits[greedy_token] {
                greedy_token = index;
            }
        }
        assert_eq!(
            greedy_token,
            fixture["expected_greedy_token"].as_u64().unwrap() as usize
        );

        // Follow four greedy tokens through the same live KV-cache session.
        let incremental_steps = fixture["incremental_steps"].as_array().unwrap();
        assert_eq!(incremental_steps.len(), 4);
        let mut next_token = greedy_token as u32;
        let mut incremental_logits = vec![0.0_f32; decoder_config.vocabulary_size];
        for (step_index, step) in incremental_steps.iter().enumerate() {
            let recorded_token = step["token_id"].as_u64().unwrap() as u32;
            assert_eq!(
                recorded_token, next_token,
                "incremental token at step {step_index} must equal the previous greedy token"
            );

            session
                .advance(next_token, &mut incremental_logits)
                .unwrap();
            let expected_context_len = step["context_len"].as_u64().unwrap() as usize;
            assert_eq!(session.context_len(), expected_context_len);
            assert_eq!(expected_context_len, prompt.len() + step_index + 1);
            assert!(
                incremental_logits.iter().all(|value| value.is_finite()),
                "non-finite logits at incremental step {step_index}"
            );

            let step_expected = step["sampled_logits"].as_array().unwrap();
            assert_eq!(indices.len(), step_expected.len());
            for (index, expected_value) in indices.iter().zip(step_expected) {
                let index = index.as_u64().unwrap() as usize;
                let expected_value = expected_value.as_f64().unwrap() as f32;
                let actual = incremental_logits[index];
                let difference = (actual - expected_value).abs();
                assert!(
                    difference <= 3.0e-5,
                    "incremental step {step_index} logit[{index}] differs from PyTorch golden: actual={actual}, expected={expected_value}, abs_diff={difference}"
                );
            }

            let mut step_greedy = 0_usize;
            for index in 1..incremental_logits.len() {
                if incremental_logits[index] > incremental_logits[step_greedy] {
                    step_greedy = index;
                }
            }
            let expected_greedy = step["expected_greedy_token"].as_u64().unwrap() as usize;
            assert_eq!(step_greedy, expected_greedy);
            next_token = step_greedy as u32;
        }
        assert_eq!(session.context_len(), decoder_config.max_context as usize);

        // ContextFull must be a non-mutating boundary error: preserve both the
        // completed cache and the caller's logits buffer.
        let mut overflow_logits = vec![123.0_f32; decoder_config.vocabulary_size];
        assert_eq!(
            session.advance(next_token, &mut overflow_logits),
            Err(DecoderModelError::ContextFull)
        );
        assert_eq!(session.context_len(), decoder_config.max_context as usize);
        assert!(overflow_logits.iter().all(|value| *value == 123.0));

        // Repeated prefill calls must rebuild the requested context instead of
        // retaining KV entries from the previous full-length generation.
        let prefill_variants = fixture["prefill_variants"].as_array().unwrap();
        assert_eq!(prefill_variants.len(), 3);
        let mut variant_logits = vec![0.0_f32; decoder_config.vocabulary_size];
        for (variant_index, variant) in prefill_variants.iter().enumerate() {
            let sequence = variant["sequence"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap() as u32)
                .collect::<Vec<_>>();
            session.prefill(&sequence, &mut variant_logits).unwrap();
            let expected_context_len = variant["context_len"].as_u64().unwrap() as usize;
            assert_eq!(session.context_len(), expected_context_len);
            assert_eq!(expected_context_len, variant_index + 1);
            assert!(variant_logits.iter().all(|value| value.is_finite()));

            let expected = variant["sampled_logits"].as_array().unwrap();
            assert_eq!(indices.len(), expected.len());
            for (index, expected_value) in indices.iter().zip(expected) {
                let index = index.as_u64().unwrap() as usize;
                let expected_value = expected_value.as_f64().unwrap() as f32;
                let actual = variant_logits[index];
                let difference = (actual - expected_value).abs();
                assert!(
                    difference <= 3.0e-5,
                    "prefill variant {variant_index} logit[{index}] differs from PyTorch golden: actual={actual}, expected={expected_value}, abs_diff={difference}"
                );
            }
            let mut variant_greedy = 0_usize;
            for index in 1..variant_logits.len() {
                if variant_logits[index] > variant_logits[variant_greedy] {
                    variant_greedy = index;
                }
            }
            assert_eq!(
                variant_greedy,
                variant["expected_greedy_token"].as_u64().unwrap() as usize
            );
        }

        let _ = fs::remove_dir_all(&temp);
    }

    #[test]
    fn rejects_unexpected_or_missing_tensor_names() {
        let config = ArchitectureConfig {
            schema_version: ARCHITECTURE_SCHEMA.to_string(),
            vocabulary_size: 270,
            hidden_size: 4,
            layer_count: 1,
            query_heads: 2,
            kv_heads: 1,
            intermediate_size: 8,
            max_context: 8,
            rms_epsilon: 1e-5,
            rope_theta: 10_000.0,
            rope_layout: "interleaved".to_string(),
            tied_embeddings: true,
            attention_bias: false,
        };
        let expected = expected_tensors(&config).unwrap();
        assert_eq!(expected.len(), 11);
        let names: BTreeSet<&str> = expected.iter().map(|item| item.name.as_str()).collect();
        assert!(names.contains("token_embeddings.weight"));
        assert!(!names.contains("lm_head.weight"));
    }

    #[test]
    fn finite_reader_rejects_nan_or_infinity() {
        let path =
            std::env::temp_dir().join(format!("orion-finite-{}-nan.bin", std::process::id()));
        let _ = fs::remove_file(&path);
        fs::write(&path, f32::NAN.to_le_bytes()).unwrap();
        let mut reader = FiniteF32Reader::new(File::open(&path).unwrap());
        let mut actual = [0_u8; 4];
        let error = reader.read_exact(&mut actual).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        let _ = fs::remove_file(path);
    }
}
