//! Construcción de archivos ORX completos a partir de bloques y metadatos ORMF.

#![forbid(unsafe_code)]

use core::fmt;
use std::io::{Seek, Write};

use orx_format::{
    writer::{write_orx, BlockInput, WriteError},
    DirectoryEntry, BLOCK_MANIFEST, CODEC_RAW,
};

use crate::manifest::{
    serialize_manifest, ManifestError, ManifestSpec, MANIFEST_HEADER_LEN,
    TENSOR_DESCRIPTOR_LEN,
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

/// Errores del empaquetador de modelos ORX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelPackError {
    /// El índice de inserción MANIFEST está fuera de rango.
    InvalidManifestIndex,
    /// Los bloques de entrada ya incluyen MANIFEST.
    ManifestBlockAlreadyProvided,
    /// El diseño de offsets/alineaciones no puede representarse.
    InvalidBlockLayout,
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
    if spec.blocks.iter().any(|block| block.block_kind == BLOCK_MANIFEST) {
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

    // ModelManifest::parse necesita metadatos del directorio; offsets y hashes
    // finales se calculan después por write_orx. Aquí se construye una vista de
    // directorio internamente coherente con el mismo orden, tamaños y alineación.
    let mut directory = Vec::new();
    directory
        .try_reserve_exact(total_blocks)
        .map_err(|_| ModelPackError::AllocationFailed)?;
    let mut cursor = 64_u64;
    for block in &blocks {
        if block.data.is_empty()
            || block.unpacked_length == 0
            || block.alignment == 0
            || !block.alignment.is_power_of_two()
        {
            return Err(ModelPackError::InvalidBlockLayout);
        }
        let mask = u64::from(block.alignment - 1);
        cursor = cursor
            .checked_add(mask)
            .map(|value| value & !mask)
            .ok_or(ModelPackError::SizeOverflow)?;
        let stored_length =
            u64::try_from(block.data.len()).map_err(|_| ModelPackError::SizeOverflow)?;
        directory.push(DirectoryEntry {
            block_kind: block.block_kind,
            codec: block.codec,
            quantization: block.quantization,
            flags: 0,
            offset: cursor,
            stored_length,
            unpacked_length: block.unpacked_length,
            alignment: block.alignment,
            checksum_kind: 0,
            checksum: [0; 32],
        });
        cursor = cursor
            .checked_add(stored_length)
            .ok_or(ModelPackError::SizeOverflow)?;
    }

    let manifest_bytes = serialize_manifest(spec.manifest, &directory)
        .map_err(ModelPackError::Manifest)?;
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
        assert_eq!(tokenizer.vocab_size() as u32, manifest.vocabulary_size);
        assert_eq!(container.block(3), Some(&weights[..]));
        assert!(container.entries.iter().all(|entry| entry.checksum_kind == 1));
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
}
