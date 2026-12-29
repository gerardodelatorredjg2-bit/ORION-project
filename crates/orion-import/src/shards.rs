//! Índice y lectura de checkpoints Safetensors distribuidos en varios shards.
//!
//! Valida el índice global, los nombres de archivo, cada encabezado shard y la
//! correspondencia exacta entre weight_map y tensores reales. El payload sigue
//! en sus archivos y se copia por rangos, sin materializar el checkpoint.

#![forbid(unsafe_code)]

use core::fmt;
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{self, Read, Seek, Write};

use crate::mapping::{
    validate_one_tensor_mapping, MappingCopyError, MappingError, TensorMapping,
    ValidatedTensorMapping,
};
use crate::{inspect_safetensors, ImportError, ImportLimits, SafeTensorIndex, SourceTensorInfo};

const MAX_SHARDS: usize = 4096;

/// Límite del índice global: no se trata como payload del modelo.
const INDEX_BYTES_LIMIT: u64 = 100 * 1024 * 1024;

#[derive(Debug, Default)]
struct UniqueStringMap<V>(BTreeMap<String, V>);

impl<'de, V> Deserialize<'de> for UniqueStringMap<V>
where
    V: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct UniqueMapVisitor<V>(std::marker::PhantomData<V>);

        impl<'de, V> Visitor<'de> for UniqueMapVisitor<V>
        where
            V: Deserialize<'de>,
        {
            type Value = UniqueStringMap<V>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object with unique string keys")
            }

            fn visit_map<A>(self, mut access: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut values = BTreeMap::new();
                while let Some((key, value)) = access.next_entry::<String, V>()? {
                    if values.insert(key, value).is_some() {
                        return Err(serde::de::Error::custom("duplicate object key"));
                    }
                }
                Ok(UniqueStringMap(values))
            }
        }

        deserializer.deserialize_map(UniqueMapVisitor(std::marker::PhantomData))
    }
}

#[derive(Debug, Deserialize)]
struct ShardIndexDocument {
    #[serde(default)]
    metadata: UniqueStringMap<Value>,
    weight_map: UniqueStringMap<String>,
}

/// Información validada de un archivo shard. El índice no contiene sus pesos.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardFileInfo {
    /// Nombre de archivo relativo simple, validado sin separadores ni traversal.
    pub file_name: String,
    /// Índice Safetensors validado del archivo.
    pub index: SafeTensorIndex,
}

/// Localización de un tensor dentro de un checkpoint dividido.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardTensorInfo {
    /// Nombre literal del tensor.
    pub name: String,
    /// Nombre del shard que declara el índice global.
    pub shard_name: String,
    /// Descriptor y offset absoluto del tensor en ese shard.
    pub source: SourceTensorInfo,
}

/// Tensor validado para empaquetado, conservando qué shard contiene su origen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedShardTensorMapping<'a> {
    /// Mapeo numérico y semántico validado.
    pub mapping: ValidatedTensorMapping<'a>,
    /// Índice del shard dentro de `ShardSetIndex::shards`.
    pub shard_index: usize,
}

/// Índice validado de un conjunto completo de shards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardSetIndex {
    /// Metadatos libres del índice global, si los hubiera.
    pub metadata: BTreeMap<String, Value>,
    /// Archivos shard ordenados por nombre.
    pub shards: Vec<ShardFileInfo>,
    /// Tensores ordenados por nombre.
    pub tensors: Vec<ShardTensorInfo>,
    /// Suma de bytes tensoriales, sin encabezados ni padding.
    pub total_tensor_bytes: u64,
}

impl ShardSetIndex {
    /// Busca un tensor por su nombre global.
    pub fn tensor(&self, name: &str) -> Option<&ShardTensorInfo> {
        self.tensors
            .binary_search_by(|tensor| tensor.name.as_str().cmp(name))
            .ok()
            .and_then(|index| self.tensors.get(index))
    }

    /// Valida asignaciones semánticas a través de todos los shards.
    ///
    /// Comprueba duplicados globales y delega la validación de forma/dtype al
    /// validador común. El resultado se ordena por `target_tensor_id`.
    pub fn validate_tensor_mappings<'a>(
        &'a self,
        mappings: &[TensorMapping<'_>],
    ) -> Result<Vec<ValidatedShardTensorMapping<'a>>, MappingError> {
        const MAX_MAPPINGS: usize = 16_384;
        if mappings.is_empty() {
            return Err(MappingError::EmptyPlan);
        }
        if mappings.len() > MAX_MAPPINGS {
            return Err(MappingError::TooManyMappings);
        }

        let mut source_locations: HashMap<&str, (usize, &SourceTensorInfo)> = HashMap::new();
        source_locations
            .try_reserve(self.tensors.len())
            .map_err(|_| MappingError::AllocationFailed)?;

        for (shard_index, shard) in self.shards.iter().enumerate() {
            for source in &shard.index.tensors {
                if source_locations
                    .insert(source.name.as_str(), (shard_index, source))
                    .is_some()
                {
                    return Err(MappingError::DuplicateSourceTensor);
                }
            }
        }

        if source_locations.len() != self.tensors.len() {
            return Err(MappingError::SourceTensorNotFound);
        }
        let mut global_names = HashSet::new();
        global_names
            .try_reserve(self.tensors.len())
            .map_err(|_| MappingError::AllocationFailed)?;
        for tensor in &self.tensors {
            if !global_names.insert(tensor.name.as_str()) {
                return Err(MappingError::DuplicateSourceTensor);
            }
            let (shard_index, source) = source_locations
                .get(tensor.name.as_str())
                .copied()
                .ok_or(MappingError::SourceTensorNotFound)?;
            if self.shards[shard_index].file_name != tensor.shard_name || source != &tensor.source {
                return Err(MappingError::SourceTensorNotFound);
            }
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

        let mut validated = Vec::new();
        validated
            .try_reserve_exact(mappings.len())
            .map_err(|_| MappingError::AllocationFailed)?;

        for mapping in mappings {
            if !seen_sources.insert(mapping.source_name) {
                return Err(MappingError::DuplicateSourceTensor);
            }
            if !seen_ids.insert(mapping.target_tensor_id) {
                return Err(MappingError::DuplicateTensorId);
            }
            if !seen_blocks.insert(mapping.target_block_index) {
                return Err(MappingError::DuplicateBlockIndex);
            }

            let (shard_index, source) = source_locations
                .get(mapping.source_name)
                .copied()
                .ok_or(MappingError::SourceTensorNotFound)?;
            validated.push(ValidatedShardTensorMapping {
                mapping: validate_one_tensor_mapping(source, mapping)?,
                shard_index,
            });
        }

        validated.sort_by_key(|item| item.mapping.target_tensor_id);
        Ok(validated)
    }

    /// Copia o convierte un tensor mapeado desde el shard que lo contiene.
    ///
    /// Cada llamada abre el archivo nombrado por el índice validado; el
    /// descriptor y la asociación de shard se vuelven a comprobar antes de
    /// abrir el archivo. El destino se escribe por bloques de memoria acotada.
    pub fn copy_mapped_tensor_to<F, R, W>(
        &self,
        open_shard: &mut F,
        mapping: &ValidatedShardTensorMapping<'_>,
        destination: &mut W,
    ) -> Result<u64, ShardImportError>
    where
        F: FnMut(&str) -> io::Result<R>,
        R: Read + Seek,
        W: Write,
    {
        let shard = self
            .shards
            .get(mapping.shard_index)
            .ok_or(ShardIndexError::InvalidShardIndex)?;
        validate_shard_file_name(&shard.file_name)?;
        let global = self
            .tensor(&mapping.mapping.source.name)
            .ok_or(ShardIndexError::MissingIndexedTensor)?;
        if global.shard_name != shard.file_name || global.source != *mapping.mapping.source {
            return Err(ShardIndexError::InvalidShardIndex.into());
        }
        if shard.index.tensor(&mapping.mapping.source.name) != Some(mapping.mapping.source) {
            return Err(ShardIndexError::InvalidShardIndex.into());
        }
        let declaration = TensorMapping {
            source_name: &mapping.mapping.source.name,
            target_tensor_id: mapping.mapping.target_tensor_id,
            target_block_index: mapping.mapping.target_block_index,
            target_dtype: mapping.mapping.target_dtype,
            transform: mapping.mapping.transform,
        };
        let revalidated = validate_one_tensor_mapping(mapping.mapping.source, &declaration)
            .map_err(|_| ShardIndexError::InvalidShardIndex)?;
        if revalidated != mapping.mapping {
            return Err(ShardIndexError::InvalidShardIndex.into());
        }

        let mut source = open_shard(&shard.file_name).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                ShardImportError::Index(ShardIndexError::MissingShard)
            } else {
                ShardImportError::Io(error)
            }
        })?;
        shard
            .index
            .copy_mapped_tensor_to(&mut source, &mapping.mapping, destination)
            .map_err(ShardImportError::MappingCopy)
    }

    /// Copia un tensor desde el shard correspondiente usando memoria acotada.
    ///
    /// \`open_shard\` debe abrir el nombre relativo validado dentro del directorio
    /// permitido. Si se trabaja con contenido no confiable, el llamador debe
    /// impedir que enlaces simbólicos redirijan fuera de ese directorio.
    pub fn copy_tensor_to<F, R, W>(
        &self,
        open_shard: &mut F,
        tensor_name: &str,
        destination: &mut W,
    ) -> Result<u64, ShardImportError>
    where
        F: FnMut(&str) -> io::Result<R>,
        R: Read + Seek,
        W: Write,
    {
        let tensor = self
            .tensor(tensor_name)
            .ok_or(ImportError::TensorNotFound)
            .map_err(ShardImportError::Shard)?;
        validate_shard_file_name(&tensor.shard_name).map_err(ShardImportError::Index)?;
        let shard_index = self
            .shards
            .binary_search_by(|shard| shard.file_name.cmp(&tensor.shard_name))
            .map_err(|_| ShardIndexError::InvalidShardIndex)?;
        let shard = self
            .shards
            .get(shard_index)
            .ok_or(ShardIndexError::InvalidShardIndex)?;
        validate_shard_file_name(&shard.file_name).map_err(ShardImportError::Index)?;
        let source_tensor = shard
            .index
            .tensor(tensor_name)
            .ok_or(ShardIndexError::MissingIndexedTensor)
            .map_err(ShardImportError::Index)?;
        if source_tensor != &tensor.source {
            return Err(ShardIndexError::InvalidShardIndex.into());
        }
        let mut source = open_shard(&shard.file_name).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                ShardImportError::Index(ShardIndexError::MissingShard)
            } else {
                ShardImportError::Io(error)
            }
        })?;
        shard
            .index
            .copy_tensor_to(&mut source, tensor_name, destination)
            .map_err(ShardImportError::Shard)
    }
}

/// Errores al interpretar un índice global de shards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardIndexError {
    /// El índice JSON está vacío, mal formado o no cumple el esquema esperado.
    InvalidShardIndex,
    /// Nombre de shard vacío, con traversal, separadores o extensión incorrecta.
    UnsafeShardName,
    /// El número de archivos shard supera el límite.
    TooManyShards,
    /// El número de tensores global supera ImportLimits.
    TooManyTensors,
    /// El índice global referencia un shard que no se pudo abrir.
    MissingShard,
    /// El archivo contiene un tensor ausente del weight_map global.
    UnindexedTensor,
    /// El mismo tensor aparece físicamente en más de un shard.
    DuplicateShardTensor,
    /// Un tensor está en un shard diferente al declarado por weight_map.
    TensorShardMismatch,
    /// El índice global referencia un tensor que no aparece en ningún shard.
    MissingIndexedTensor,
    /// La suma de payloads excede el límite global.
    ShardSetTooLarge,
    /// metadata.total_size no coincide con la suma de payloads.
    IndexTotalSizeMismatch,
    /// No se pudo reservar memoria para índice o metadatos.
    AllocationFailed,
}

impl fmt::Display for ShardIndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ShardIndexError {}

/// Errores combinados de lectura de shard o validación del índice global.
#[derive(Debug)]
pub enum ShardImportError {
    /// Fallo al leer o abrir el índice/archivo.
    Io(io::Error),
    /// Un archivo shard individual no cumple el formato Safetensors.
    Shard(ImportError),
    /// El índice global no corresponde al conjunto de shards.
    Index(ShardIndexError),
    /// Error al copiar o convertir un tensor conforme al mapa.
    MappingCopy(MappingCopyError),
}

impl fmt::Display for ShardImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "I/O error: {error}"),
            Self::Shard(error) => write!(f, "invalid shard: {error}"),
            Self::Index(error) => write!(f, "invalid shard index: {error}"),
            Self::MappingCopy(error) => write!(f, "invalid mapped tensor: {error}"),
        }
    }
}

impl std::error::Error for ShardImportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Shard(error) => Some(error),
            Self::Index(error) => Some(error),
            Self::MappingCopy(error) => Some(error),
        }
    }
}

impl From<ShardIndexError> for ShardImportError {
    fn from(error: ShardIndexError) -> Self {
        Self::Index(error)
    }
}

impl From<MappingCopyError> for ShardImportError {
    fn from(error: MappingCopyError) -> Self {
        Self::MappingCopy(error)
    }
}

impl From<io::Error> for ShardImportError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

fn validate_shard_file_name(name: &str) -> Result<(), ShardIndexError> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.starts_with('.')
        || !name.ends_with(".safetensors")
        || name.bytes().any(|byte| {
            byte == b'/' || byte == b'\\' || byte == b':' || byte == 0 || byte.is_ascii_control()
        })
    {
        return Err(ShardIndexError::UnsafeShardName);
    }
    Ok(())
}

/// Inspecciona un conjunto Safetensors dividido en varios archivos.
///
/// El índice global debe ser JSON con \`weight_map\` y opcionalmente
/// \`metadata.total_size\`, como los índices publicados junto a checkpoints
/// sharded. \`open_shard\` recibe solo nombres de archivo simples ya validados.
///
/// Se valida que cada tensor del índice exista en el shard declarado, que
/// ningún tensor esté duplicado o sin indexar y que no falte ningún tensor
/// anunciado. Los límites de bytes de payload se aplican al conjunto completo.
pub fn inspect_safetensors_shard_set<I, F, R>(
    index_reader: &mut I,
    limits: ImportLimits,
    mut open_shard: F,
) -> Result<ShardSetIndex, ShardImportError>
where
    I: Read,
    F: FnMut(&str) -> io::Result<R>,
    R: Read + Seek,
{
    const INDEX_READ_BUFFER_BYTES: usize = 64 * 1024;
    let limit = INDEX_BYTES_LIMIT.min(limits.max_header_bytes);
    let mut index_bytes = Vec::new();
    let mut buffer = [0_u8; INDEX_READ_BUFFER_BYTES];
    let mut total_read = 0_u64;
    loop {
        let count = index_reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        let count_u64 = u64::try_from(count).map_err(|_| ShardIndexError::InvalidShardIndex)?;
        total_read = total_read
            .checked_add(count_u64)
            .ok_or(ShardIndexError::InvalidShardIndex)?;
        if total_read > limit {
            return Err(ShardIndexError::InvalidShardIndex.into());
        }
        index_bytes
            .try_reserve(count)
            .map_err(|_| ShardIndexError::AllocationFailed)?;
        index_bytes.extend_from_slice(&buffer[..count]);
    }

    let document: ShardIndexDocument =
        serde_json::from_slice(&index_bytes).map_err(|_| ShardIndexError::InvalidShardIndex)?;
    if document.weight_map.0.is_empty() {
        return Err(ShardIndexError::InvalidShardIndex.into());
    }
    if document.weight_map.0.len() > limits.max_tensors {
        return Err(ShardIndexError::TooManyTensors.into());
    }

    let mut shard_names = BTreeSet::new();
    for (tensor_name, shard_name) in &document.weight_map.0 {
        if tensor_name.is_empty() {
            return Err(ShardIndexError::InvalidShardIndex.into());
        }
        validate_shard_file_name(shard_name)?;
        shard_names.insert(shard_name.clone());
    }
    if shard_names.len() > MAX_SHARDS {
        return Err(ShardIndexError::TooManyShards.into());
    }

    let mut shards = Vec::new();
    shards
        .try_reserve_exact(shard_names.len())
        .map_err(|_| ShardIndexError::AllocationFailed)?;
    let mut tensors = Vec::new();
    tensors
        .try_reserve_exact(document.weight_map.0.len())
        .map_err(|_| ShardIndexError::AllocationFailed)?;
    let mut seen_names = HashSet::new();
    seen_names
        .try_reserve(document.weight_map.0.len())
        .map_err(|_| ShardIndexError::AllocationFailed)?;

    let mut total_tensor_bytes = 0_u64;
    for shard_name in shard_names {
        let mut shard_reader = open_shard(&shard_name).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                ShardImportError::Index(ShardIndexError::MissingShard)
            } else {
                ShardImportError::Io(error)
            }
        })?;
        let shard_index =
            inspect_safetensors(&mut shard_reader, limits).map_err(ShardImportError::Shard)?;

        total_tensor_bytes = total_tensor_bytes
            .checked_add(shard_index.total_tensor_bytes())
            .ok_or(ShardIndexError::ShardSetTooLarge)?;
        if total_tensor_bytes > limits.max_total_tensor_bytes {
            return Err(ShardIndexError::ShardSetTooLarge.into());
        }

        for source in &shard_index.tensors {
            if !seen_names.insert(source.name.clone()) {
                return Err(ShardIndexError::DuplicateShardTensor.into());
            }
            let declared_shard = document
                .weight_map
                .0
                .get(&source.name)
                .ok_or(ShardIndexError::UnindexedTensor)?;
            if declared_shard != &shard_name {
                return Err(ShardIndexError::TensorShardMismatch.into());
            }
            tensors.push(ShardTensorInfo {
                name: source.name.clone(),
                shard_name: shard_name.clone(),
                source: source.clone(),
            });
        }

        shards.push(ShardFileInfo {
            file_name: shard_name,
            index: shard_index,
        });
    }

    if seen_names.len() != document.weight_map.0.len() {
        return Err(ShardIndexError::MissingIndexedTensor.into());
    }

    if let Some(total_size) = document.metadata.0.get("total_size") {
        let expected = total_size
            .as_u64()
            .ok_or(ShardIndexError::InvalidShardIndex)?;
        if expected != total_tensor_bytes {
            return Err(ShardIndexError::IndexTotalSizeMismatch.into());
        }
    }

    tensors.sort_by(|left, right| left.name.cmp(&right.name));
    shards.sort_by(|left, right| left.file_name.cmp(&right.file_name));

    Ok(ShardSetIndex {
        metadata: document.metadata.0,
        shards,
        tensors,
        total_tensor_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TargetDType, TensorTransform};
    use std::collections::HashMap;
    use std::io::Cursor;

    fn safetensors_file(tensors: &[(&str, &[u8])]) -> Vec<u8> {
        let mut payload = Vec::new();
        let mut entries = Vec::new();
        for (name, bytes) in tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            let dtype = "U8";
            entries.push(format!(
                r#""{name}":{{"dtype":"{dtype}","shape":[{}],"data_offsets":[{start},{end}]}}"#,
                bytes.len()
            ));
        }
        let header = format!("{{{}}}", entries.join(","));
        let padded_len = header.len().div_ceil(8) * 8;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(padded_len as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(8 + padded_len, b' ');
        bytes.extend_from_slice(&payload);
        bytes
    }

    fn typed_safetensors_file(name: &str, dtype: &str, shape: &[u64], payload: &[u8]) -> Vec<u8> {
        let shape = shape
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let header = format!(
            r#"{{"{name}":{{"dtype":"{dtype}","shape":[{shape}],"data_offsets":[0,{}]}}}}"#,
            payload.len()
        );
        let padded_len = header.len().div_ceil(8) * 8;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(padded_len as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(8 + padded_len, b' ');
        bytes.extend_from_slice(payload);
        bytes
    }

    fn make_index(weight_map: &[(&str, &str)], total_size: Option<u64>) -> Vec<u8> {
        let entries = weight_map
            .iter()
            .map(|(tensor, shard)| {
                format!(
                    "{}:{}",
                    serde_json::to_string(tensor).expect("encode tensor name"),
                    serde_json::to_string(shard).expect("encode shard name")
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        match total_size {
            Some(total) => {
                format!(r#"{{"metadata":{{"total_size":{total}}},"weight_map":{{{entries}}}}}"#)
                    .into_bytes()
            }
            None => format!(r#"{{"weight_map":{{{entries}}}}}"#).into_bytes(),
        }
    }

    fn inspect_fixture(
        index: &[u8],
        files: &[(&str, Vec<u8>)],
        limits: ImportLimits,
    ) -> Result<ShardSetIndex, ShardImportError> {
        let lookup: HashMap<&str, Vec<u8>> = files
            .iter()
            .map(|(name, data)| (*name, data.clone()))
            .collect();
        let mut index_reader = Cursor::new(index.to_vec());
        inspect_safetensors_shard_set(&mut index_reader, limits, |name| {
            lookup
                .get(name)
                .cloned()
                .map(Cursor::new)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing shard"))
        })
    }

    #[test]
    fn validates_global_index_across_multiple_shards_and_copies_tensor() {
        let shard_a = safetensors_file(&[("embedding", &[1, 2, 3, 4][..])]);
        let shard_b = safetensors_file(&[("projection", &[5, 6, 7, 8][..])]);
        let index = make_index(
            &[
                ("embedding", "model-00001-of-00002.safetensors"),
                ("projection", "model-00002-of-00002.safetensors"),
            ],
            Some(8),
        );
        let files = [
            ("model-00001-of-00002.safetensors", shard_a),
            ("model-00002-of-00002.safetensors", shard_b),
        ];
        let set = inspect_fixture(&index, &files, ImportLimits::default()).expect("valid set");

        assert_eq!(set.shards.len(), 2);
        assert_eq!(set.tensors.len(), 2);
        assert_eq!(set.total_tensor_bytes, 8);
        assert_eq!(
            set.tensor("projection").expect("tensor").shard_name,
            files[1].0
        );

        let mut output = Vec::new();
        let copied = set
            .copy_tensor_to(
                &mut |name| {
                    files
                        .iter()
                        .find(|(file_name, _)| *file_name == name)
                        .map(|(_, bytes)| Cursor::new(bytes.clone()))
                        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing shard"))
                },
                "projection",
                &mut output,
            )
            .expect("copy tensor from named shard");
        assert_eq!(copied, 4);
        assert_eq!(output, [5, 6, 7, 8]);
    }

    #[test]
    fn rejects_path_traversal_and_non_safetensors_shard_names() {
        for unsafe_name in [
            "../outside.safetensors",
            "/tmp/outside.safetensors",
            r"..\outside.safetensors",
            "folder/model.safetensors",
            "model.gguf",
            ".hidden.safetensors",
        ] {
            let index = make_index(&[("tensor", unsafe_name)], None);
            let error = inspect_fixture(&index, &[], ImportLimits::default())
                .expect_err("unsafe shard name rejected");
            assert!(matches!(
                error,
                ShardImportError::Index(ShardIndexError::UnsafeShardName)
            ));
        }
    }

    #[test]
    fn rejects_missing_unindexed_and_misassigned_tensors() {
        let shard = safetensors_file(&[("actual", &[1, 2][..])]);
        let file = "model-00001-of-00001.safetensors";

        let missing = make_index(&[("absent", file)], None);
        assert!(matches!(
            inspect_fixture(&missing, &[(file, shard.clone())], ImportLimits::default()),
            Err(ShardImportError::Index(ShardIndexError::UnindexedTensor))
                | Err(ShardImportError::Index(
                    ShardIndexError::MissingIndexedTensor
                ))
        ));

        let other_file = "model-00002-of-00002.safetensors";
        let other_shard = safetensors_file(&[("other", &[3, 4][..])]);
        let wrong = make_index(&[("actual", other_file), ("other", file)], None);
        assert!(matches!(
            inspect_fixture(
                &wrong,
                &[(file, shard.clone()), (other_file, other_shard)],
                ImportLimits::default()
            ),
            Err(ShardImportError::Index(
                ShardIndexError::TensorShardMismatch
            ))
        ));

        let missing_index_entry = make_index(&[("actual", file), ("absent", file)], None);
        assert!(matches!(
            inspect_fixture(
                &missing_index_entry,
                &[(file, shard.clone())],
                ImportLimits::default()
            ),
            Err(ShardImportError::Index(
                ShardIndexError::MissingIndexedTensor
            ))
        ));

        let no_file = make_index(&[("actual", file)], None);
        assert!(matches!(
            inspect_fixture(&no_file, &[], ImportLimits::default()),
            Err(ShardImportError::Index(ShardIndexError::MissingShard))
        ));
    }

    #[test]
    fn enforces_aggregate_payload_and_total_size_metadata() {
        let shard_a = safetensors_file(&[("a", &[1, 2, 3, 4][..])]);
        let shard_b = safetensors_file(&[("b", &[5, 6, 7, 8][..])]);
        let files = [("a.safetensors", shard_a), ("b.safetensors", shard_b)];
        let index = make_index(&[("a", "a.safetensors"), ("b", "b.safetensors")], Some(7));

        let error = inspect_fixture(&index, &files, ImportLimits::default())
            .expect_err("incorrect total_size rejected");
        assert!(matches!(
            error,
            ShardImportError::Index(ShardIndexError::IndexTotalSizeMismatch)
        ));

        let index = make_index(&[("a", "a.safetensors"), ("b", "b.safetensors")], None);
        let limits = ImportLimits {
            max_total_tensor_bytes: 7,
            ..ImportLimits::default()
        };
        let error = inspect_fixture(&index, &files, limits).expect_err("aggregate limit enforced");
        assert!(matches!(
            error,
            ShardImportError::Index(ShardIndexError::ShardSetTooLarge)
        ));
    }

    #[test]
    fn rejects_tensor_file_assignment_when_weight_map_and_headers_disagree() {
        let shard_a = safetensors_file(&[("same", &[1, 2][..]), ("a_only", &[3, 4][..])]);
        let shard_b = safetensors_file(&[("same", &[5, 6][..]), ("b_only", &[7, 8][..])]);
        let index = make_index(
            &[
                ("same", "a.safetensors"),
                ("a_only", "a.safetensors"),
                ("b_only", "b.safetensors"),
            ],
            None,
        );
        let files = [("a.safetensors", shard_a), ("b.safetensors", shard_b)];

        let error = inspect_fixture(&index, &files, ImportLimits::default())
            .expect_err("duplicate tensor across shards rejected");
        assert!(matches!(
            error,
            ShardImportError::Index(ShardIndexError::DuplicateShardTensor)
        ));
    }
    #[test]
    fn validates_and_converts_explicit_mappings_across_multiple_shards() {
        let shard_a = typed_safetensors_file("tensor_a", "BF16", &[1], &[0x80, 0x3f]);
        let shard_b = typed_safetensors_file("tensor_b", "F32", &[1], &1.5_f32.to_le_bytes());
        let index = make_index(
            &[
                ("tensor_a", "weights-00001-of-00002.safetensors"),
                ("tensor_b", "weights-00002-of-00002.safetensors"),
            ],
            Some(6),
        );
        let files = [
            ("weights-00001-of-00002.safetensors", shard_a),
            ("weights-00002-of-00002.safetensors", shard_b),
        ];
        let set = inspect_fixture(&index, &files, ImportLimits::default())
            .expect("valid sharded checkpoint");
        let plan = set
            .validate_tensor_mappings(&[
                TensorMapping {
                    source_name: "tensor_b",
                    target_tensor_id: 2,
                    target_block_index: 4,
                    target_dtype: TargetDType::F32,
                    transform: TensorTransform::Copy,
                },
                TensorMapping {
                    source_name: "tensor_a",
                    target_tensor_id: 1,
                    target_block_index: 3,
                    target_dtype: TargetDType::F32,
                    transform: TensorTransform::BFloat16ToF32,
                },
            ])
            .expect("validate cross-shard tensor mapping");

        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].mapping.target_tensor_id, 1);
        assert_eq!(plan[1].mapping.target_tensor_id, 2);
        assert_ne!(plan[0].shard_index, plan[1].shard_index);

        let mut converted = Vec::new();
        set.copy_mapped_tensor_to(
            &mut |name| {
                files
                    .iter()
                    .find(|(file_name, _)| *file_name == name)
                    .map(|(_, bytes)| Cursor::new(bytes.clone()))
                    .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing shard"))
            },
            &plan[0],
            &mut converted,
        )
        .expect("convert BF16 from first shard");
        assert_eq!(converted, 1.0_f32.to_le_bytes());

        let mut copied = Vec::new();
        set.copy_mapped_tensor_to(
            &mut |name| {
                files
                    .iter()
                    .find(|(file_name, _)| *file_name == name)
                    .map(|(_, bytes)| Cursor::new(bytes.clone()))
                    .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing shard"))
            },
            &plan[1],
            &mut copied,
        )
        .expect("copy F32 from second shard");
        assert_eq!(copied, 1.5_f32.to_le_bytes());
    }

    #[test]
    fn rejects_cross_shard_duplicate_ids_blocks_and_tampered_shard_mapping() {
        let shard_a = typed_safetensors_file("a", "F32", &[1], &[0; 4]);
        let shard_b = typed_safetensors_file("b", "F32", &[1], &[0; 4]);
        let index = make_index(&[("a", "a.safetensors"), ("b", "b.safetensors")], Some(8));
        let files = [("a.safetensors", shard_a), ("b.safetensors", shard_b)];
        let set = inspect_fixture(&index, &files, ImportLimits::default()).expect("valid shards");

        let a = TensorMapping {
            source_name: "a",
            target_tensor_id: 1,
            target_block_index: 2,
            target_dtype: TargetDType::F32,
            transform: TensorTransform::Copy,
        };
        let b_duplicate_id = TensorMapping {
            source_name: "b",
            target_tensor_id: 1,
            target_block_index: 3,
            target_dtype: TargetDType::F32,
            transform: TensorTransform::Copy,
        };
        assert_eq!(
            set.validate_tensor_mappings(&[a, b_duplicate_id]),
            Err(MappingError::DuplicateTensorId)
        );
        let b_duplicate_block = TensorMapping {
            target_tensor_id: 2,
            target_block_index: 2,
            ..b_duplicate_id
        };
        assert_eq!(
            set.validate_tensor_mappings(&[a, b_duplicate_block]),
            Err(MappingError::DuplicateBlockIndex)
        );

        let mut mapping = set
            .validate_tensor_mappings(&[a])
            .expect("valid mapping")
            .remove(0);
        mapping.shard_index = 1;
        let mut destination = Vec::new();
        let error = set.copy_mapped_tensor_to(
            &mut |name| {
                files
                    .iter()
                    .find(|(file_name, _)| *file_name == name)
                    .map(|(_, bytes)| Cursor::new(bytes.clone()))
                    .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing shard"))
            },
            &mapping,
            &mut destination,
        );
        assert!(matches!(
            error,
            Err(ShardImportError::Index(ShardIndexError::InvalidShardIndex))
        ));
        assert!(destination.is_empty());
    }

    #[test]
    fn rejects_duplicate_json_keys_in_weight_map_and_metadata() {
        let shard = safetensors_file(&[("tensor", &[1][..])]);
        let file = "a.safetensors";
        for index in [
            format!(
                r#"{{"weight_map":{{"tensor":"{file}","tensor":"{file}"}}}}"#
            )
            .into_bytes(),
            format!(
                r#"{{"metadata":{{"total_size":1,"total_size":1}},"weight_map":{{"tensor":"{file}"}}}}"#
            )
            .into_bytes(),
        ] {
            let error = inspect_fixture(&index, &[(file, shard.clone())], ImportLimits::default())
                .expect_err("duplicate JSON key rejected");
            assert!(matches!(
                error,
                ShardImportError::Index(ShardIndexError::InvalidShardIndex)
            ));
        }
    }
}
