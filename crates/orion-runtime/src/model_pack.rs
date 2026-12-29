//! Construcción de archivos ORX completos a partir de bloques y metadatos ORMF.

#![forbid(unsafe_code)]

use core::fmt;
use std::io::{Seek, Write};

use orx_format::{
    writer::{
        plan_orx_directory, plan_orx_source_directory, write_orx, write_orx_from_sources,
        BlockData, BlockInput, BlockSourceInput, WriteError,
    },
    BLOCK_MANIFEST, CODEC_RAW,
};

use crate::manifest::{
    serialize_manifest, ManifestError, ManifestSpec, MANIFEST_HEADER_LEN, TENSOR_DESCRIPTOR_LEN,
};

/// Datos necesarios para empaquetar un modelo en un único archivo ORX.
///
/// `blocks` contiene todos los bloques excepto MANIFEST. Los índices dentro
/// de `manifest` y `manifest_block_index` se refieren al directorio final,
/// después de insertar MANIFEST en la posición indicada.
#[derive(Debug, Clone, Copy)]
pub struct ModelOrxSpec<'a> {
    /// Metadatos y descriptores ORMF.
    pub manifest: ManifestSpec<'a>,
    /// Posición de MANIFEST en el directorio final.
    pub manifest_block_index: usize,
    /// Bloques no-MANIFEST en su orden relativo final.
    pub blocks: &'a [BlockInput<'a>],
}

/// Variante de empaquetado completo para datos procedentes de archivos o slices.
///
/// Los bloques pueden ser `Borrowed`, `Owned` (para metadatos pequeños) o
/// `Reader` (rangos `Read + Seek`). El empaquetador consume el vector para
/// insertar el MANIFEST y conservar los rangos sin materializar sus bytes.
pub struct ModelOrxSourceSpec<'a> {
    /// Metadatos y descriptores ORMF.
    pub manifest: ManifestSpec<'a>,
    /// Posición de MANIFEST en el directorio final.
    pub manifest_block_index: usize,
    /// Bloques no-MANIFEST en su orden relativo final.
    pub blocks: Vec<BlockSourceInput<'a>>,
}

/// Construye ORMF y escribe un modelo ORX usando rangos de origen.
///
/// A diferencia de `write_model_orx`, los tensores pueden permanecer en
/// archivos: `BlockData::Reader` transmite cada rango con un buffer fijo de
/// 64 KiB. Solo el manifiesto (tamaño proporcional al número de tensores) y
/// los metadatos del directorio se mantienen en memoria. La primera pasada
/// genera los checksums y valida las formas almacenadas; la segunda escribe
/// y verifica de nuevo los checksums para detectar cambios del origen.
///
/// El destino debe estar vacío. Escribe preferiblemente a un temporal y
/// renómbralo al destino definitivo solo tras el éxito.
pub fn write_model_orx_from_sources<W: Write + Seek>(
    spec: ModelOrxSourceSpec<'_>,
    output: &mut W,
) -> Result<u64, ModelPackError> {
    let ModelOrxSourceSpec {
        manifest,
        manifest_block_index,
        mut blocks,
    } = spec;

    if manifest_block_index > blocks.len() {
        return Err(ModelPackError::InvalidManifestIndex);
    }
    if blocks
        .iter()
        .any(|block| block.block_kind == BLOCK_MANIFEST)
    {
        return Err(ModelPackError::ManifestBlockAlreadyProvided);
    }

    let total_blocks = blocks
        .len()
        .checked_add(1)
        .ok_or(ModelPackError::SizeOverflow)?;
    if total_blocks > 65_536 || total_blocks > u32::MAX as usize {
        return Err(ModelPackError::Manifest(ManifestError::DirectoryTooLarge));
    }

    let descriptor_bytes = manifest
        .tensors
        .len()
        .checked_mul(TENSOR_DESCRIPTOR_LEN)
        .ok_or(ModelPackError::SizeOverflow)?;
    let manifest_length = MANIFEST_HEADER_LEN
        .checked_add(descriptor_bytes)
        .ok_or(ModelPackError::SizeOverflow)?;
    let manifest_unpacked_length =
        u64::try_from(manifest_length).map_err(|_| ModelPackError::SizeOverflow)?;

    let mut placeholder = Vec::new();
    placeholder
        .try_reserve_exact(manifest_length)
        .map_err(|_| ModelPackError::AllocationFailed)?;
    placeholder.resize(manifest_length, 0);

    blocks
        .try_reserve(1)
        .map_err(|_| ModelPackError::AllocationFailed)?;
    blocks.insert(
        manifest_block_index,
        BlockSourceInput {
            block_kind: BLOCK_MANIFEST,
            codec: CODEC_RAW,
            quantization: 0,
            alignment: 8,
            unpacked_length: manifest_unpacked_length,
            data: BlockData::Owned(placeholder),
        },
    );

    let directory = plan_orx_source_directory(&mut blocks).map_err(ModelPackError::Writer)?;
    let manifest_bytes =
        serialize_manifest(manifest, &directory).map_err(ModelPackError::Manifest)?;
    if manifest_bytes.len() != manifest_length {
        return Err(ModelPackError::SizeOverflow);
    }
    blocks[manifest_block_index].data = BlockData::Owned(manifest_bytes);

    write_orx_from_sources(&mut blocks, output).map_err(ModelPackError::Writer)
}

/// Errores del empaquetador de modelos ORX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelPackError {
    /// El índice de inserción MANIFEST está fuera de rango.
    InvalidManifestIndex,
    /// Los bloques de entrada ya incluyen MANIFEST.
    ManifestBlockAlreadyProvided,
    /// El cálculo de tamaños desbordó.
    SizeOverflow,
    /// No se pudo reservar memoria para metadatos o bloques.
    AllocationFailed,
    /// El manifiesto no es coherente con el directorio.
    Manifest(ManifestError),
    /// El escritor físico ORX rechazó la salida.
    Writer(WriteError),
}

impl fmt::Display for ModelPackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ModelPackError {}

/// Construye MANIFEST automáticamente y escribe un modelo ORX completo.
///
/// La función inserta un MANIFEST provisional del tamaño exacto, prepara la
/// vista de directorio que necesita el serializador ORMF, genera el manifiesto
/// definitivo y delega la escritura física a `orx-format::writer::write_orx`.
/// Los bloques de pesos se pasan por referencia y no se concatenan en una
/// segunda copia global en RAM.
///
/// El destino debe estar vacío. Para archivos existentes, ábrase con truncado.
pub fn write_model_orx<W: Write + Seek>(
    spec: ModelOrxSpec<'_>,
    output: &mut W,
) -> Result<u64, ModelPackError> {
    if spec.manifest_block_index > spec.blocks.len() {
        return Err(ModelPackError::InvalidManifestIndex);
    }
    if spec
        .blocks
        .iter()
        .any(|block| block.block_kind == BLOCK_MANIFEST)
    {
        return Err(ModelPackError::ManifestBlockAlreadyProvided);
    }

    let total_blocks = spec
        .blocks
        .len()
        .checked_add(1)
        .ok_or(ModelPackError::SizeOverflow)?;
    if total_blocks > 65_536 || total_blocks > u32::MAX as usize {
        return Err(ModelPackError::Manifest(ManifestError::DirectoryTooLarge));
    }

    let descriptor_bytes = spec
        .manifest
        .tensors
        .len()
        .checked_mul(TENSOR_DESCRIPTOR_LEN)
        .ok_or(ModelPackError::SizeOverflow)?;
    let manifest_length = MANIFEST_HEADER_LEN
        .checked_add(descriptor_bytes)
        .ok_or(ModelPackError::SizeOverflow)?;
    let manifest_unpacked_length =
        u64::try_from(manifest_length).map_err(|_| ModelPackError::SizeOverflow)?;

    let mut placeholder = Vec::new();
    placeholder
        .try_reserve_exact(manifest_length)
        .map_err(|_| ModelPackError::AllocationFailed)?;
    placeholder.resize(manifest_length, 0);

    let manifest_block = BlockInput {
        block_kind: BLOCK_MANIFEST,
        codec: CODEC_RAW,
        quantization: 0,
        alignment: 8,
        unpacked_length: manifest_unpacked_length,
        data: &placeholder,
    };

    let mut blocks = Vec::new();
    blocks
        .try_reserve_exact(total_blocks)
        .map_err(|_| ModelPackError::AllocationFailed)?;
    blocks.extend_from_slice(&spec.blocks[..spec.manifest_block_index]);
    blocks.push(manifest_block);
    blocks.extend_from_slice(&spec.blocks[spec.manifest_block_index..]);

    // El planner comparte el preflight exacto del escritor físico y devuelve
    // las mismas entradas que terminarán en el directorio del archivo.
    let directory = plan_orx_directory(&blocks).map_err(ModelPackError::Writer)?;

    let manifest_bytes =
        serialize_manifest(spec.manifest, &directory).map_err(ModelPackError::Manifest)?;
    if manifest_bytes.len() != manifest_length {
        return Err(ModelPackError::SizeOverflow);
    }
    blocks[spec.manifest_block_index].data = &manifest_bytes;

    write_orx(&blocks, output).map_err(ModelPackError::Writer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{ModelManifest, TensorDType, TensorDescriptor, NO_SCALE_TENSOR};
    use orion_tokenizer::{train_byte_bpe, BpeTrainingConfig, ByteBpeTokenizer, SpecialTokenKind};
    use orx_format::{Container, BLOCK_TENSOR_DATA, BLOCK_TOKENIZER, BLOCK_TOKEN_VOCAB};
    use std::io::Cursor;

    #[test]
    fn builds_complete_orx_with_validated_manifest_tokenizer_and_weights() {
        let trained = train_byte_bpe(
            &["ORION local model fixture", "ORION local model fixture"],
            BpeTrainingConfig {
                vocabulary_size: 270,
                min_frequency: 2,
            },
            &[SpecialTokenKind::Bos, SpecialTokenKind::Eos],
        )
        .expect("train fixture tokenizer");
        let (tokenizer_block, vocabulary_block) =
            trained.serialize().expect("serialize fixture tokenizer");

        let weights = [0_u8; 16];
        let blocks = [
            BlockInput {
                block_kind: BLOCK_TOKENIZER,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 8,
                unpacked_length: tokenizer_block.len() as u64,
                data: &tokenizer_block,
            },
            BlockInput {
                block_kind: BLOCK_TOKEN_VOCAB,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 8,
                unpacked_length: vocabulary_block.len() as u64,
                data: &vocabulary_block,
            },
            BlockInput {
                block_kind: BLOCK_TENSOR_DATA,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 16,
                unpacked_length: weights.len() as u64,
                data: &weights,
            },
        ];
        let tensors = [TensorDescriptor {
            tensor_id: 1,
            block_index: 3,
            dtype: TensorDType::F32,
            quantization: 0,
            rank: 2,
            dimensions: [2, 2, 0, 0],
            element_count: 4,
            scale_tensor_id: NO_SCALE_TENSOR,
        }];
        let spec = ModelOrxSpec {
            manifest: ManifestSpec {
                schema_minor: 0,
                architecture_id: "ORION_TEST_V1",
                vocabulary_size: trained.vocab_size() as u32,
                hidden_size: 16,
                layer_count: 2,
                max_context: 64,
                tokenizer_block_index: 1,
                vocabulary_block_index: 2,
                model_config_block_index: None,
                tensors: &tensors,
            },
            manifest_block_index: 0,
            blocks: &blocks,
        };

        let mut output = Cursor::new(Vec::new());
        let file_size = write_model_orx(spec, &mut output).expect("write complete model ORX");
        assert_eq!(file_size as usize, output.get_ref().len());

        let container = Container::parse(output.get_ref()).expect("parse complete ORX");
        let manifest = ModelManifest::from_container(&container).expect("load ORMF metadata");
        assert_eq!(manifest.architecture_id, "ORION_TEST_V1");
        assert_eq!(manifest.parameter_count, 4);
        assert_eq!(container.entries.len(), 4);

        let tokenizer_index = manifest.tokenizer_block_index as usize;
        let vocabulary_index = manifest.vocabulary_block_index as usize;
        let tokenizer = ByteBpeTokenizer::parse(
            container.block(tokenizer_index).expect("tokenizer block"),
            container.block(vocabulary_index).expect("vocabulary block"),
        )
        .expect("load packed tokenizer");
        assert_eq!(tokenizer.vocab_size(), manifest.vocabulary_size);
        assert_eq!(container.block(3), Some(&weights[..]));
        assert!(container
            .entries
            .iter()
            .all(|entry| entry.checksum_kind == 1));
    }

    #[test]
    fn rejects_duplicate_manifest_and_bad_insertion_index() {
        let data = [0_u8; 4];
        let invalid = [BlockInput {
            block_kind: BLOCK_MANIFEST,
            codec: CODEC_RAW,
            quantization: 0,
            alignment: 8,
            unpacked_length: 4,
            data: &data,
        }];
        let tensors = [TensorDescriptor {
            tensor_id: 1,
            block_index: 1,
            dtype: TensorDType::F32,
            quantization: 0,
            rank: 1,
            dimensions: [1, 0, 0, 0],
            element_count: 1,
            scale_tensor_id: NO_SCALE_TENSOR,
        }];
        let base = ManifestSpec {
            schema_minor: 0,
            architecture_id: "ORION_TEST",
            vocabulary_size: 1,
            hidden_size: 1,
            layer_count: 1,
            max_context: 1,
            tokenizer_block_index: 1,
            vocabulary_block_index: 2,
            model_config_block_index: None,
            tensors: &tensors,
        };
        let mut output = Cursor::new(Vec::new());

        assert_eq!(
            write_model_orx(
                ModelOrxSpec {
                    manifest: base,
                    manifest_block_index: 0,
                    blocks: &invalid,
                },
                &mut output,
            ),
            Err(ModelPackError::ManifestBlockAlreadyProvided)
        );

        assert_eq!(
            write_model_orx(
                ModelOrxSpec {
                    manifest: base,
                    manifest_block_index: 1,
                    blocks: &[],
                },
                &mut output,
            ),
            Err(ModelPackError::InvalidManifestIndex)
        );
    }

    #[test]
    fn builds_complete_orx_from_file_backed_tensor_ranges() {
        let trained = train_byte_bpe(
            &["streamed ORION fixture", "streamed ORION fixture"],
            BpeTrainingConfig {
                vocabulary_size: 270,
                min_frequency: 2,
            },
            &[SpecialTokenKind::Bos, SpecialTokenKind::Eos],
        )
        .expect("train fixture tokenizer");
        let (tokenizer_block, vocabulary_block) =
            trained.serialize().expect("serialize fixture tokenizer");

        let weights = [0_u8; 16];
        let mut weight_source = Cursor::new([vec![0xEE], weights.to_vec(), vec![0xFF]].concat());
        let tensors = [TensorDescriptor {
            tensor_id: 1,
            block_index: 3,
            dtype: TensorDType::F32,
            quantization: 0,
            rank: 2,
            dimensions: [2, 2, 0, 0],
            element_count: 4,
            scale_tensor_id: NO_SCALE_TENSOR,
        }];
        let blocks = vec![
            BlockSourceInput {
                block_kind: BLOCK_TOKENIZER,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 8,
                unpacked_length: tokenizer_block.len() as u64,
                data: BlockData::Borrowed(&tokenizer_block),
            },
            BlockSourceInput {
                block_kind: BLOCK_TOKEN_VOCAB,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 8,
                unpacked_length: vocabulary_block.len() as u64,
                data: BlockData::Borrowed(&vocabulary_block),
            },
            BlockSourceInput {
                block_kind: BLOCK_TENSOR_DATA,
                codec: CODEC_RAW,
                quantization: 0,
                alignment: 64,
                unpacked_length: weights.len() as u64,
                data: BlockData::Reader {
                    source: &mut weight_source,
                    offset: 1,
                    length: weights.len() as u64,
                },
            },
        ];
        let spec = ModelOrxSourceSpec {
            manifest: ManifestSpec {
                schema_minor: 0,
                architecture_id: "ORION_TEST_STREAM",
                vocabulary_size: u32::try_from(trained.vocab_size())
                    .expect("fixture vocabulary fits ORMF u32"),
                hidden_size: 16,
                layer_count: 2,
                max_context: 64,
                tokenizer_block_index: 1,
                vocabulary_block_index: 2,
                model_config_block_index: None,
                tensors: &tensors,
            },
            manifest_block_index: 0,
            blocks,
        };

        let mut output = Cursor::new(Vec::new());
        let file_size = write_model_orx_from_sources(spec, &mut output)
            .expect("write ORX using file-backed tensor");
        assert_eq!(file_size as usize, output.get_ref().len());

        let container = Container::parse(output.get_ref()).expect("parse streamed ORX");
        let manifest = ModelManifest::from_container(&container).expect("load ORMF");
        assert_eq!(manifest.architecture_id, "ORION_TEST_STREAM");
        assert_eq!(manifest.parameter_count, 4);
        assert_eq!(container.block(3), Some(&weights[..]));
        assert!(container
            .entries
            .iter()
            .all(|entry| entry.checksum_kind == 1));

        let tokenizer = ByteBpeTokenizer::parse(
            container
                .block(manifest.tokenizer_block_index as usize)
                .expect("tokenizer block"),
            container
                .block(manifest.vocabulary_block_index as usize)
                .expect("vocabulary block"),
        )
        .expect("reload streamed tokenizer");
        assert_eq!(tokenizer.vocab_size(), manifest.vocabulary_size);
    }
}
