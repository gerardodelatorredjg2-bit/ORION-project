//! Runtime de tokenización ORION.
//!
//! OTK v1 mantiene byte-BPE nativo con normalización identidad. OTK v2 añade
//! un perfil ByteLevel BPE con NFC e IDs externos preservados. Ambos formatos
//! usan bloques OTK/OTV prestados y scratch preasignado por el llamador.

#![forbid(unsafe_code)]

pub mod hf;

pub use hf::{
    HfAddedTokenData, HfBpeData, HfBpeScratch, HfByteBpeTokenizer, HfTokenizerError,
    HF_BYTELEVEL_PRETOKENIZER_REGEX,
};

use core::cmp::Reverse;
use core::fmt;
use std::collections::{BinaryHeap, HashMap, HashSet};

const TOKENIZER_MAGIC: [u8; 4] = *b"OTK\0";
const VOCAB_MAGIC: [u8; 4] = *b"OTV\0";
const TOKENIZER_HEADER_LEN: usize = 40;
const VOCAB_HEADER_LEN: usize = 16;
const MERGE_RECORD_LEN: usize = 16;
const SPECIAL_RECORD_LEN: usize = 8;
const VOCAB_RECORD_LEN: usize = 8;
const BASE_BYTE_COUNT: u32 = 256;
const MAX_VOCAB_SIZE: u32 = 65_536;
const MAX_MERGES: u32 = MAX_VOCAB_SIZE - BASE_BYTE_COUNT;
const MAX_SPECIAL_TOKENS: u32 = 13;
const INVALID_NODE: u32 = u32::MAX;

/// ID de un token de control conocido por ORION.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u16)]
pub enum SpecialTokenKind {
    /// Inicio de secuencia.
    Bos = 1,
    /// Fin de secuencia.
    Eos = 2,
    /// Padding.
    Pad = 3,
    /// Token desconocido opcional; la cobertura byte-level no lo necesita.
    Unknown = 4,
    /// Emisor usuario.
    User = 5,
    /// Emisor asistente.
    Assistant = 6,
    /// Emisor sistema.
    System = 7,
    /// Emisor herramienta.
    Tool = 8,
    /// Inicio de mensaje.
    ImStart = 9,
    /// Separador entre cabecera y cuerpo.
    ImSep = 10,
    /// Fin de mensaje.
    ImEnd = 11,
    /// Inicio de llamada a herramienta.
    ToolCall = 12,
    /// Resultado de herramienta.
    ToolResult = 13,
}

impl SpecialTokenKind {
    pub(crate) fn parse(value: u16) -> Result<Self, TokenizerError> {
        match value {
            1 => Ok(Self::Bos),
            2 => Ok(Self::Eos),
            3 => Ok(Self::Pad),
            4 => Ok(Self::Unknown),
            5 => Ok(Self::User),
            6 => Ok(Self::Assistant),
            7 => Ok(Self::System),
            8 => Ok(Self::Tool),
            9 => Ok(Self::ImStart),
            10 => Ok(Self::ImSep),
            11 => Ok(Self::ImEnd),
            12 => Ok(Self::ToolCall),
            13 => Ok(Self::ToolResult),
            _ => Err(TokenizerError::InvalidSpecialToken),
        }
    }

    /// Representación textual canónica almacenada en el vocabulario.
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Bos => "<|bos|>",
            Self::Eos => "<|eos|>",
            Self::Pad => "<|pad|>",
            Self::Unknown => "<|unk|>",
            Self::User => "<|user|>",
            Self::Assistant => "<|assistant|>",
            Self::System => "<|system|>",
            Self::Tool => "<|tool|>",
            Self::ImStart => "<|im_start|>",
            Self::ImSep => "<|im_sep|>",
            Self::ImEnd => "<|im_end|>",
            Self::ToolCall => "<|tool_call|>",
            Self::ToolResult => "<|tool_result|>",
        }
    }
}

/// Errores de parsing y ejecución del tokenizador.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerError {
    /// El encabezado OTK/OTV está truncado.
    Truncated,
    /// Magic incorrecto.
    InvalidMagic,
    /// Versión de tokenizador no soportada.
    UnsupportedVersion,
    /// Tamaño fijo de encabezado o registro incorrecto.
    InvalidRecordSize,
    /// Algoritmo distinto de byte-BPE.
    UnsupportedAlgorithm,
    /// Normalización distinta de las admitidas por el formato solicitado.
    UnsupportedNormalization,
    /// OTK v2 y sus errores de parseo/codificación.
    HuggingFace(HfTokenizerError),
    /// El scratch no corresponde al formato del tokenizador.
    ScratchFormatMismatch,
    /// Flags o campos reservados no definidos.
    UnsupportedFlags,
    /// Cantidad de tokens/merges/specials fuera de límites.
    InvalidTokenCount,
    /// Longitud total de los bloques incompatible con sus tablas.
    InvalidBlockLength,
    /// Vocabulario incompleto o sin todos los bytes base.
    MissingByteToken,
    /// Tabla de vocabulario con offsets, solapamientos o huecos.
    InvalidVocabularyOffsets,
    /// Orden de pares BPE no canónico o repetido.
    InvalidMergeOrder,
    /// ID de resultado BPE no válido o repetido.
    InvalidMergeResultId,
    /// El token resultante no concatena los dos tokens padres.
    InvalidMergeToken,
    /// Registro o spelling de token especial incorrecto.
    InvalidSpecialToken,
    /// ID de token inexistente.
    UnknownTokenId,
    /// El buffer temporal no tiene capacidad suficiente.
    ScratchTooSmall,
    /// El buffer de salida es demasiado pequeño.
    OutputTooSmall,
    /// Desbordamiento al calcular tamaños.
    SizeOverflow,
    /// No se pudo reservar memoria para scratch.
    AllocationFailed,
    /// El entrenador no recibió ningún documento.
    EmptyTrainingCorpus,
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for TokenizerError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MergeRule {
    left_id: u32,
    right_id: u32,
    result_id: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TokenVocab<'a> {
    records: &'a [u8],
    payload: &'a [u8],
    token_count: u32,
}

impl<'a> TokenVocab<'a> {
    fn parse(bytes: &'a [u8], expected_count: u32) -> Result<Self, TokenizerError> {
        if bytes.len() < VOCAB_HEADER_LEN {
            return Err(TokenizerError::Truncated);
        }
        if bytes[0..4] != VOCAB_MAGIC {
            return Err(TokenizerError::InvalidMagic);
        }
        if read_u16(bytes, 4) != 1 || read_u16(bytes, 6) != 0 {
            return Err(TokenizerError::UnsupportedVersion);
        }
        if usize::from(read_u16(bytes, 8)) != VOCAB_HEADER_LEN
            || usize::from(read_u16(bytes, 10)) != VOCAB_RECORD_LEN
        {
            return Err(TokenizerError::InvalidRecordSize);
        }
        let token_count = read_u32(bytes, 12);
        if token_count != expected_count || token_count < BASE_BYTE_COUNT {
            return Err(TokenizerError::InvalidTokenCount);
        }

        let record_bytes = usize::try_from(token_count)
            .ok()
            .and_then(|count| count.checked_mul(VOCAB_RECORD_LEN))
            .ok_or(TokenizerError::SizeOverflow)?;
        let payload_offset = VOCAB_HEADER_LEN
            .checked_add(record_bytes)
            .ok_or(TokenizerError::SizeOverflow)?;
        if payload_offset > bytes.len() {
            return Err(TokenizerError::InvalidBlockLength);
        }
        let records = &bytes[VOCAB_HEADER_LEN..payload_offset];
        let payload = &bytes[payload_offset..];

        let mut expected_offset = 0_u64;
        for index in 0..token_count as usize {
            let record_offset = index * VOCAB_RECORD_LEN;
            let offset = read_u32(records, record_offset);
            let length = read_u32(records, record_offset + 4);
            if length == 0 || u64::from(offset) != expected_offset {
                return Err(TokenizerError::InvalidVocabularyOffsets);
            }
            expected_offset = expected_offset
                .checked_add(u64::from(length))
                .ok_or(TokenizerError::SizeOverflow)?;
        }
        if expected_offset != payload.len() as u64 {
            return Err(TokenizerError::InvalidVocabularyOffsets);
        }

        Ok(Self {
            records,
            payload,
            token_count,
        })
    }

    fn token_bytes(&self, token_id: u32) -> Option<&'a [u8]> {
        if token_id >= self.token_count {
            return None;
        }
        let index = usize::try_from(token_id).ok()?;
        let record_offset = index.checked_mul(VOCAB_RECORD_LEN)?;
        let offset = usize::try_from(read_u32(self.records, record_offset)).ok()?;
        let length = usize::try_from(read_u32(self.records, record_offset + 4)).ok()?;
        let end = offset.checked_add(length)?;
        self.payload.get(offset..end)
    }
}

/// Vista prestada de un tokenizador byte-BPE serializado.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteBpeTokenizer<'a> {
    merge_records: &'a [u8],
    special_records: &'a [u8],
    merge_count: u32,
    special_count: u32,
    vocab: TokenVocab<'a>,
}

impl<'a> ByteBpeTokenizer<'a> {
    /// Valida y abre los bloques TOKENIZER (OTK) y TOKEN_VOCAB (OTV).
    ///
    /// Los bytes de ambos bloques permanecen prestados. El método valida que
    /// todos los 256 bytes iniciales existan y que cada merge reconstruya
    /// exactamente los bytes de sus dos tokens padre.
    pub fn parse(
        tokenizer_block: &'a [u8],
        vocabulary_block: &'a [u8],
    ) -> Result<Self, TokenizerError> {
        if tokenizer_block.len() < TOKENIZER_HEADER_LEN {
            return Err(TokenizerError::Truncated);
        }
        if tokenizer_block[0..4] != TOKENIZER_MAGIC {
            return Err(TokenizerError::InvalidMagic);
        }
        if read_u16(tokenizer_block, 4) != 1 || read_u16(tokenizer_block, 6) != 0 {
            return Err(TokenizerError::UnsupportedVersion);
        }
        if usize::from(read_u16(tokenizer_block, 8)) != TOKENIZER_HEADER_LEN
            || usize::from(read_u16(tokenizer_block, 28)) != MERGE_RECORD_LEN
            || usize::from(read_u16(tokenizer_block, 30)) != SPECIAL_RECORD_LEN
        {
            return Err(TokenizerError::InvalidRecordSize);
        }
        if tokenizer_block[10] != 1 {
            return Err(TokenizerError::UnsupportedAlgorithm);
        }
        if tokenizer_block[11] != 0 {
            return Err(TokenizerError::UnsupportedNormalization);
        }
        if read_u32(tokenizer_block, 12) != BASE_BYTE_COUNT {
            return Err(TokenizerError::MissingByteToken);
        }
        if read_u32(tokenizer_block, 32) != 0 || read_u32(tokenizer_block, 36) != 0 {
            return Err(TokenizerError::UnsupportedFlags);
        }

        let vocab_count = read_u32(tokenizer_block, 16);
        let merge_count = read_u32(tokenizer_block, 20);
        let special_count = read_u32(tokenizer_block, 24);
        if vocab_count > MAX_VOCAB_SIZE
            || merge_count > MAX_MERGES
            || special_count > MAX_SPECIAL_TOKENS
            || vocab_count != BASE_BYTE_COUNT + merge_count + special_count
        {
            return Err(TokenizerError::InvalidTokenCount);
        }

        let merge_bytes = usize::try_from(merge_count)
            .ok()
            .and_then(|count| count.checked_mul(MERGE_RECORD_LEN))
            .ok_or(TokenizerError::SizeOverflow)?;
        let special_bytes = usize::try_from(special_count)
            .ok()
            .and_then(|count| count.checked_mul(SPECIAL_RECORD_LEN))
            .ok_or(TokenizerError::SizeOverflow)?;
        let expected_length = TOKENIZER_HEADER_LEN
            .checked_add(merge_bytes)
            .and_then(|length| length.checked_add(special_bytes))
            .ok_or(TokenizerError::SizeOverflow)?;
        if tokenizer_block.len() != expected_length {
            return Err(TokenizerError::InvalidBlockLength);
        }

        let merge_start = TOKENIZER_HEADER_LEN;
        let merge_end = merge_start + merge_bytes;
        let special_records = &tokenizer_block[merge_end..];
        let merge_records = &tokenizer_block[merge_start..merge_end];
        let vocab = TokenVocab::parse(vocabulary_block, vocab_count)?;

        for byte in 0..BASE_BYTE_COUNT {
            if vocab.token_bytes(byte) != Some(&[byte as u8][..]) {
                return Err(TokenizerError::MissingByteToken);
            }
        }

        // Cada resultado BPE debe aparecer exactamente una vez y ocupar un ID
        // consecutivo; el ID determina la prioridad de merge.
        let mut result_ids = [0_u64; 1_020];
        let mut previous_pair = None;

        for index in 0..merge_count as usize {
            let offset = index * MERGE_RECORD_LEN;
            let rule = MergeRule {
                left_id: read_u32(merge_records, offset),
                right_id: read_u32(merge_records, offset + 4),
                result_id: read_u32(merge_records, offset + 8),
            };
            if read_u32(merge_records, offset + 12) != 0 {
                return Err(TokenizerError::UnsupportedFlags);
            }

            let pair = (rule.left_id, rule.right_id);
            if previous_pair.is_some_and(|previous| pair <= previous) {
                return Err(TokenizerError::InvalidMergeOrder);
            }
            previous_pair = Some(pair);

            let first_result = BASE_BYTE_COUNT;
            let end_result = BASE_BYTE_COUNT + merge_count;
            if rule.result_id < first_result
                || rule.result_id >= end_result
                || rule.left_id >= rule.result_id
                || rule.right_id >= rule.result_id
            {
                return Err(TokenizerError::InvalidMergeResultId);
            }
            let rank = (rule.result_id - BASE_BYTE_COUNT) as usize;
            let word = rank / 64;
            let bit = rank % 64;
            let mask = 1_u64 << bit;
            if result_ids[word] & mask != 0 {
                return Err(TokenizerError::InvalidMergeResultId);
            }
            result_ids[word] |= mask;

            let left = vocab
                .token_bytes(rule.left_id)
                .ok_or(TokenizerError::InvalidMergeResultId)?;
            let right = vocab
                .token_bytes(rule.right_id)
                .ok_or(TokenizerError::InvalidMergeResultId)?;
            let merged = vocab
                .token_bytes(rule.result_id)
                .ok_or(TokenizerError::InvalidMergeResultId)?;
            let merged_length = left
                .len()
                .checked_add(right.len())
                .ok_or(TokenizerError::SizeOverflow)?;
            if merged.len() != merged_length
                || merged.get(..left.len()) != Some(left)
                || merged.get(left.len()..) != Some(right)
            {
                return Err(TokenizerError::InvalidMergeToken);
            }
        }

        let mut previous_kind = 0_u16;
        for index in 0..special_count as usize {
            let offset = index * SPECIAL_RECORD_LEN;
            let kind_value = read_u16(special_records, offset);
            let kind = SpecialTokenKind::parse(kind_value)?;
            let reserved = read_u16(special_records, offset + 2);
            let token_id = read_u32(special_records, offset + 4);
            let expected_id = BASE_BYTE_COUNT + merge_count + index as u32;
            if reserved != 0 || kind_value <= previous_kind || token_id != expected_id {
                return Err(TokenizerError::InvalidSpecialToken);
            }
            previous_kind = kind_value;

            let token_bytes = vocab
                .token_bytes(token_id)
                .ok_or(TokenizerError::InvalidSpecialToken)?;
            if token_bytes != kind.spelling().as_bytes() {
                return Err(TokenizerError::InvalidSpecialToken);
            }
        }

        Ok(Self {
            merge_records,
            special_records,
            merge_count,
            special_count,
            vocab,
        })
    }

    /// Número total de tokens, incluidos bytes base, merges y especiales.
    pub fn vocab_size(&self) -> u32 {
        self.vocab.token_count
    }

    /// Número de fusiones BPE aprendidas.
    pub fn merge_count(&self) -> u32 {
        self.merge_count
    }

    /// Obtiene el ID de un token especial opcional.
    pub fn special_token_id(&self, kind: SpecialTokenKind) -> Option<u32> {
        let mut low = 0_usize;
        let mut high = self.special_count as usize;
        while low < high {
            let middle = low + (high - low) / 2;
            let offset = middle * SPECIAL_RECORD_LEN;
            let current = read_u16(self.special_records, offset);
            match current.cmp(&(kind as u16)) {
                core::cmp::Ordering::Less => low = middle + 1,
                core::cmp::Ordering::Greater => high = middle,
                core::cmp::Ordering::Equal => {
                    return Some(read_u32(self.special_records, offset + 4));
                }
            }
        }
        None
    }

    /// Bytes representados por un ID de token.
    pub fn token_bytes(&self, token_id: u32) -> Option<&'a [u8]> {
        self.vocab.token_bytes(token_id)
    }

    /// Codifica texto UTF-8 con BPE, escribiendo IDs en un buffer del llamador.
    ///
    /// La longitud máxima de salida nunca supera el número de bytes de entrada.
    /// El scratch se puede reutilizar para cada prompt o paso de generación.
    /// Los tokens especiales no se insertan automáticamente: el protocolo de
    /// conversación debe añadirlos explícitamente mediante special_token_id().
    pub fn encode_into(
        &self,
        text: &str,
        scratch: &mut BpeScratch,
        output: &mut [u32],
    ) -> Result<usize, TokenizerError> {
        let input = text.as_bytes();
        if input.len() > scratch.nodes.capacity() {
            return Err(TokenizerError::ScratchTooSmall);
        }
        let required_heap_capacity = input
            .len()
            .checked_mul(2)
            .ok_or(TokenizerError::SizeOverflow)?;
        if scratch.heap.capacity() < required_heap_capacity {
            return Err(TokenizerError::ScratchTooSmall);
        }
        if output.len() < input.len() {
            return Err(TokenizerError::OutputTooSmall);
        }

        scratch.nodes.clear();
        scratch.heap.clear();

        for (index, &byte) in input.iter().enumerate() {
            let node_index = index as u32;
            scratch.nodes.push(Node {
                token_id: u32::from(byte),
                previous: if index == 0 {
                    INVALID_NODE
                } else {
                    node_index - 1
                },
                next: if index + 1 == input.len() {
                    INVALID_NODE
                } else {
                    node_index + 1
                },
                generation: 0,
            });
        }

        for index in 0..input.len().saturating_sub(1) {
            self.queue_pair(scratch, index as u32, (index + 1) as u32)?;
        }

        while let Some(Reverse(candidate)) = scratch.heap.pop() {
            let Some(left) = scratch.nodes.get(candidate.left as usize).copied() else {
                continue;
            };
            let right_index = left.next;
            if right_index == INVALID_NODE {
                continue;
            }
            let Some(right) = scratch.nodes.get(right_index as usize).copied() else {
                continue;
            };
            if left.generation != candidate.left_generation
                || right.generation != candidate.right_generation
                || left.token_id == INVALID_NODE
                || right.token_id == INVALID_NODE
                || right.previous != candidate.left
            {
                continue;
            }

            let Some(rule) = self.find_merge(left.token_id, right.token_id) else {
                continue;
            };
            if rule.result_id - BASE_BYTE_COUNT != candidate.rank {
                continue;
            }

            let previous = left.previous;
            let next = right.next;
            {
                let left_node = &mut scratch.nodes[candidate.left as usize];
                left_node.token_id = rule.result_id;
                left_node.next = next;
                left_node.generation = left_node.generation.wrapping_add(1);
            }
            {
                let right_node = &mut scratch.nodes[right_index as usize];
                right_node.token_id = INVALID_NODE;
                right_node.generation = right_node.generation.wrapping_add(1);
            }
            if next != INVALID_NODE {
                scratch.nodes[next as usize].previous = candidate.left;
            }

            if previous != INVALID_NODE {
                self.queue_pair(scratch, previous, candidate.left)?;
            }
            if next != INVALID_NODE {
                self.queue_pair(scratch, candidate.left, next)?;
            }
        }

        let mut written = 0_usize;
        let mut current = if input.is_empty() { INVALID_NODE } else { 0 };
        while current != INVALID_NODE {
            let node = scratch
                .nodes
                .get(current as usize)
                .ok_or(TokenizerError::ScratchTooSmall)?;
            if written >= output.len() {
                return Err(TokenizerError::OutputTooSmall);
            }
            output[written] = node.token_id;
            written += 1;
            current = node.next;
        }
        Ok(written)
    }

    /// Decodifica IDs a bytes UTF-8 en un buffer proporcionado por el llamador.
    ///
    /// Primero calcula el tamaño completo, por lo que un buffer insuficiente o
    /// un ID desconocido no deja el resultado parcialmente escrito.
    pub fn decode_into(
        &self,
        token_ids: &[u32],
        output: &mut [u8],
    ) -> Result<usize, TokenizerError> {
        let mut required = 0_usize;
        for &token_id in token_ids {
            let bytes = self
                .vocab
                .token_bytes(token_id)
                .ok_or(TokenizerError::UnknownTokenId)?;
            required = required
                .checked_add(bytes.len())
                .ok_or(TokenizerError::SizeOverflow)?;
        }
        if output.len() < required {
            return Err(TokenizerError::OutputTooSmall);
        }

        let mut offset = 0_usize;
        for &token_id in token_ids {
            let bytes = self
                .vocab
                .token_bytes(token_id)
                .ok_or(TokenizerError::UnknownTokenId)?;
            let end = offset + bytes.len();
            output[offset..end].copy_from_slice(bytes);
            offset = end;
        }
        Ok(required)
    }

    fn queue_pair(
        &self,
        scratch: &mut BpeScratch,
        left_index: u32,
        right_index: u32,
    ) -> Result<(), TokenizerError> {
        let left = *scratch
            .nodes
            .get(left_index as usize)
            .ok_or(TokenizerError::ScratchTooSmall)?;
        let right = *scratch
            .nodes
            .get(right_index as usize)
            .ok_or(TokenizerError::ScratchTooSmall)?;
        if left.token_id == INVALID_NODE
            || right.token_id == INVALID_NODE
            || left.next != right_index
            || right.previous != left_index
        {
            return Ok(());
        }

        let Some(rule) = self.find_merge(left.token_id, right.token_id) else {
            return Ok(());
        };
        if scratch.heap.len() >= scratch.heap.capacity() {
            return Err(TokenizerError::ScratchTooSmall);
        }
        scratch.heap.push(Reverse(MergeCandidate {
            rank: rule.result_id - BASE_BYTE_COUNT,
            left: left_index,
            left_generation: left.generation,
            right_generation: right.generation,
        }));
        Ok(())
    }

    fn find_merge(&self, left_id: u32, right_id: u32) -> Option<MergeRule> {
        let mut low = 0_usize;
        let mut high = self.merge_count as usize;
        let target = (left_id, right_id);

        while low < high {
            let middle = low + (high - low) / 2;
            let offset = middle * MERGE_RECORD_LEN;
            let pair = (
                read_u32(self.merge_records, offset),
                read_u32(self.merge_records, offset + 4),
            );
            match pair.cmp(&target) {
                core::cmp::Ordering::Less => low = middle + 1,
                core::cmp::Ordering::Greater => high = middle,
                core::cmp::Ordering::Equal => {
                    return Some(MergeRule {
                        left_id,
                        right_id,
                        result_id: read_u32(self.merge_records, offset + 8),
                    });
                }
            }
        }
        None
    }
}

/// Unified runtime view for ORION OTK v1 and Hugging Face-compatible OTK v2.
pub enum Tokenizer<'a> {
    /// Native ORION byte-BPE v1.
    Native(ByteBpeTokenizer<'a>),
    /// External ByteLevel BPE v2 with NFC, Unicode pretokenization and AddedTokens.
    HuggingFace(Box<HfByteBpeTokenizer<'a>>),
}

/// Scratch selected for the tokenizer format loaded from ORX.
pub enum TokenizerScratch {
    Native(BpeScratch),
    HuggingFace(HfBpeScratch),
}

impl<'a> Tokenizer<'a> {
    /// Detect and parse OTK v1/v2.
    pub fn parse(
        tokenizer_block: &'a [u8],
        vocabulary_block: &'a [u8],
    ) -> Result<Self, TokenizerError> {
        if tokenizer_block.len() < 6 {
            return Err(TokenizerError::Truncated);
        }
        match read_u16(tokenizer_block, 4) {
            1 => Ok(Self::Native(ByteBpeTokenizer::parse(
                tokenizer_block,
                vocabulary_block,
            )?)),
            2 => Ok(Self::HuggingFace(Box::new(
                HfByteBpeTokenizer::parse(tokenizer_block, vocabulary_block)
                    .map_err(TokenizerError::HuggingFace)?,
            ))),
            _ => Err(TokenizerError::UnsupportedVersion),
        }
    }

    pub fn vocab_size(&self) -> u32 {
        match self {
            Self::Native(tokenizer) => tokenizer.vocab_size(),
            Self::HuggingFace(tokenizer) => tokenizer.vocab_size(),
        }
    }

    pub fn merge_count(&self) -> u32 {
        match self {
            Self::Native(tokenizer) => tokenizer.merge_count(),
            Self::HuggingFace(tokenizer) => tokenizer.merge_count(),
        }
    }

    pub fn special_token_id(&self, kind: SpecialTokenKind) -> Option<u32> {
        match self {
            Self::Native(tokenizer) => tokenizer.special_token_id(kind),
            Self::HuggingFace(tokenizer) => tokenizer.special_token_id(kind),
        }
    }

    pub fn token_bytes(&self, token_id: u32) -> Option<&'a [u8]> {
        match self {
            Self::Native(tokenizer) => tokenizer.token_bytes(token_id),
            Self::HuggingFace(tokenizer) => tokenizer.token_bytes(token_id),
        }
    }

    /// Allocate correctly typed scratch before inference.
    pub fn new_scratch(
        &self,
        maximum_input_bytes: usize,
    ) -> Result<TokenizerScratch, TokenizerError> {
        match self {
            Self::Native(_) => Ok(TokenizerScratch::Native(BpeScratch::new(
                maximum_input_bytes,
            )?)),
            Self::HuggingFace(_) => Ok(TokenizerScratch::HuggingFace(
                HfBpeScratch::new(maximum_input_bytes).map_err(TokenizerError::HuggingFace)?,
            )),
        }
    }

    /// Encode with the selected format; v2 also recognizes AddedTokens.
    pub fn encode_into(
        &self,
        text: &str,
        scratch: &mut TokenizerScratch,
        output: &mut [u32],
    ) -> Result<usize, TokenizerError> {
        match (self, scratch) {
            (Self::Native(tokenizer), TokenizerScratch::Native(scratch)) => {
                tokenizer.encode_into(text, scratch, output)
            }
            (Self::HuggingFace(tokenizer), TokenizerScratch::HuggingFace(scratch)) => tokenizer
                .encode_into(text, scratch, output)
                .map_err(TokenizerError::HuggingFace),
            _ => Err(TokenizerError::ScratchFormatMismatch),
        }
    }

    /// Decode token IDs into a caller-owned byte buffer.
    pub fn decode_into(
        &self,
        token_ids: &[u32],
        output: &mut [u8],
    ) -> Result<usize, TokenizerError> {
        match self {
            Self::Native(tokenizer) => tokenizer.decode_into(token_ids, output),
            Self::HuggingFace(tokenizer) => tokenizer
                .decode_into(token_ids, output)
                .map_err(TokenizerError::HuggingFace),
        }
    }
}

/// Scratch reutilizable para la codificación BPE.
///
/// La reserva se hace una sola vez al crear el scratch. encode_into solo limpia
/// y reutiliza los buffers existentes; si el texto supera la capacidad, falla
/// explícitamente en lugar de ampliar memoria durante la inferencia.
pub struct BpeScratch {
    nodes: Vec<Node>,
    heap: BinaryHeap<Reverse<MergeCandidate>>,
}

impl BpeScratch {
    /// Reserva capacidad para un máximo de bytes de entrada.
    pub fn new(maximum_input_bytes: usize) -> Result<Self, TokenizerError> {
        if maximum_input_bytes >= u32::MAX as usize {
            return Err(TokenizerError::SizeOverflow);
        }
        // Initial pairs are at most n-1. Each successful merge pops one
        // candidate and enqueues at most two, so the live heap never exceeds
        // 2*n-2 entries. Reserve 2*n to keep encoding allocation-free.
        let heap_capacity = maximum_input_bytes
            .checked_mul(2)
            .ok_or(TokenizerError::SizeOverflow)?;

        let mut nodes = Vec::new();
        nodes
            .try_reserve_exact(maximum_input_bytes)
            .map_err(|_| TokenizerError::AllocationFailed)?;
        let mut heap = BinaryHeap::new();
        heap.try_reserve_exact(heap_capacity)
            .map_err(|_| TokenizerError::AllocationFailed)?;

        Ok(Self { nodes, heap })
    }

    /// Capacidad máxima de bytes que se puede codificar sin crecer.
    pub fn capacity(&self) -> usize {
        self.nodes.capacity()
    }
}

#[derive(Debug, Clone, Copy)]
struct Node {
    token_id: u32,
    previous: u32,
    next: u32,
    generation: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MergeCandidate {
    rank: u32,
    left: u32,
    left_generation: u32,
    right_generation: u32,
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

/// Configuración del entrenador byte-BPE offline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BpeTrainingConfig {
    /// Tamaño final objetivo, incluidos los tokens especiales.
    pub vocabulary_size: u32,
    /// Frecuencia mínima de un par para convertirlo en merge.
    pub min_frequency: u64,
}

impl Default for BpeTrainingConfig {
    fn default() -> Self {
        Self {
            vocabulary_size: 32_000,
            min_frequency: 2,
        }
    }
}

/// Tokenizador entrenado que puede serializarse en los bloques OTK y OTV.
#[derive(Debug, Clone)]
pub struct TrainedByteBpe {
    tokens: Vec<Vec<u8>>,
    merges: Vec<MergeRule>,
    special_tokens: Vec<SpecialTokenKind>,
}

impl TrainedByteBpe {
    /// Número de tokens del vocabulario serializado.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Número de merges aprendidos.
    pub fn merge_count(&self) -> usize {
        self.merges.len()
    }

    /// Serializa los bloques TOKENIZER (OTK) y TOKEN_VOCAB (OTV).
    pub fn serialize(&self) -> Result<(Vec<u8>, Vec<u8>), TokenizerError> {
        let vocab_count =
            u32::try_from(self.tokens.len()).map_err(|_| TokenizerError::InvalidTokenCount)?;
        let merge_count =
            u32::try_from(self.merges.len()).map_err(|_| TokenizerError::InvalidTokenCount)?;
        let special_count = u32::try_from(self.special_tokens.len())
            .map_err(|_| TokenizerError::InvalidTokenCount)?;
        if vocab_count != BASE_BYTE_COUNT + merge_count + special_count
            || vocab_count > MAX_VOCAB_SIZE
            || special_count > MAX_SPECIAL_TOKENS
        {
            return Err(TokenizerError::InvalidTokenCount);
        }

        let merge_bytes = self
            .merges
            .len()
            .checked_mul(MERGE_RECORD_LEN)
            .ok_or(TokenizerError::SizeOverflow)?;
        let special_bytes = self
            .special_tokens
            .len()
            .checked_mul(SPECIAL_RECORD_LEN)
            .ok_or(TokenizerError::SizeOverflow)?;
        let mut tokenizer_block = Vec::new();
        tokenizer_block
            .try_reserve_exact(
                TOKENIZER_HEADER_LEN
                    .checked_add(merge_bytes)
                    .and_then(|length| length.checked_add(special_bytes))
                    .ok_or(TokenizerError::SizeOverflow)?,
            )
            .map_err(|_| TokenizerError::AllocationFailed)?;
        tokenizer_block.extend_from_slice(&TOKENIZER_MAGIC);
        push_u16(&mut tokenizer_block, 1);
        push_u16(&mut tokenizer_block, 0);
        push_u16(&mut tokenizer_block, TOKENIZER_HEADER_LEN as u16);
        tokenizer_block.push(1);
        tokenizer_block.push(0);
        push_u32(&mut tokenizer_block, BASE_BYTE_COUNT);
        push_u32(&mut tokenizer_block, vocab_count);
        push_u32(&mut tokenizer_block, merge_count);
        push_u32(&mut tokenizer_block, special_count);
        push_u16(&mut tokenizer_block, MERGE_RECORD_LEN as u16);
        push_u16(&mut tokenizer_block, SPECIAL_RECORD_LEN as u16);
        push_u32(&mut tokenizer_block, 0);
        push_u32(&mut tokenizer_block, 0);

        let mut ordered_merges = self.merges.clone();
        ordered_merges.sort_by_key(|rule| (rule.left_id, rule.right_id));
        for rule in ordered_merges {
            push_u32(&mut tokenizer_block, rule.left_id);
            push_u32(&mut tokenizer_block, rule.right_id);
            push_u32(&mut tokenizer_block, rule.result_id);
            push_u32(&mut tokenizer_block, 0);
        }

        for (index, &kind) in self.special_tokens.iter().enumerate() {
            push_u16(&mut tokenizer_block, kind as u16);
            push_u16(&mut tokenizer_block, 0);
            push_u32(
                &mut tokenizer_block,
                BASE_BYTE_COUNT + merge_count + index as u32,
            );
        }

        let records_bytes = self
            .tokens
            .len()
            .checked_mul(VOCAB_RECORD_LEN)
            .ok_or(TokenizerError::SizeOverflow)?;
        let mut vocabulary_block = Vec::new();
        vocabulary_block
            .try_reserve_exact(
                VOCAB_HEADER_LEN
                    .checked_add(records_bytes)
                    .ok_or(TokenizerError::SizeOverflow)?,
            )
            .map_err(|_| TokenizerError::AllocationFailed)?;
        vocabulary_block.extend_from_slice(&VOCAB_MAGIC);
        push_u16(&mut vocabulary_block, 1);
        push_u16(&mut vocabulary_block, 0);
        push_u16(&mut vocabulary_block, VOCAB_HEADER_LEN as u16);
        push_u16(&mut vocabulary_block, VOCAB_RECORD_LEN as u16);
        push_u32(&mut vocabulary_block, vocab_count);

        let mut payload = Vec::new();
        for token in &self.tokens {
            let offset = u32::try_from(payload.len()).map_err(|_| TokenizerError::SizeOverflow)?;
            let length = u32::try_from(token.len()).map_err(|_| TokenizerError::SizeOverflow)?;
            push_u32(&mut vocabulary_block, offset);
            push_u32(&mut vocabulary_block, length);
            payload
                .try_reserve(token.len())
                .map_err(|_| TokenizerError::AllocationFailed)?;
            payload.extend_from_slice(token);
        }
        vocabulary_block
            .try_reserve(payload.len())
            .map_err(|_| TokenizerError::AllocationFailed)?;
        vocabulary_block.extend_from_slice(&payload);

        Ok((tokenizer_block, vocabulary_block))
    }
}

/// Entrena merges BPE deterministas sobre un corpus ya seleccionado y limpio.
///
/// La función opera sobre secuencias separadas: nunca crea merges que atraviesen
/// los límites entre documentos. En los empates gana el par lexicográficamente
/// menor, por lo que el resultado no depende del orden de iteración del HashMap.
/// El entrenamiento es una tarea offline; el proceso de inferencia solo carga
/// los bloques serializados y no ejecuta esta fase.
pub fn train_byte_bpe(
    corpus: &[&str],
    config: BpeTrainingConfig,
    special_tokens: &[SpecialTokenKind],
) -> Result<TrainedByteBpe, TokenizerError> {
    if corpus.is_empty() {
        return Err(TokenizerError::EmptyTrainingCorpus);
    }
    if config.min_frequency == 0
        || special_tokens.len() > MAX_SPECIAL_TOKENS as usize
        || config.vocabulary_size > MAX_VOCAB_SIZE
        || config.vocabulary_size
            < BASE_BYTE_COUNT + u32::try_from(special_tokens.len()).unwrap_or(u32::MAX)
    {
        return Err(TokenizerError::InvalidTokenCount);
    }
    if special_tokens.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(TokenizerError::InvalidSpecialToken);
    }

    let mut tokens = Vec::with_capacity(config.vocabulary_size as usize);
    let mut known_tokens = HashSet::new();
    for byte in 0_u16..256 {
        let token = vec![byte as u8];
        known_tokens.insert(token.clone());
        tokens.push(token);
    }
    // Reserve control spellings so ordinary text merges can never shadow a
    // dedicated token ID. The encoder never auto-inserts these control IDs.
    for &kind in special_tokens {
        known_tokens.insert(kind.spelling().as_bytes().to_vec());
    }

    let mut sequences = Vec::with_capacity(corpus.len());
    for document in corpus {
        sequences.push(
            document
                .as_bytes()
                .iter()
                .map(|&byte| u32::from(byte))
                .collect::<Vec<_>>(),
        );
    }

    let merge_target = config.vocabulary_size
        - BASE_BYTE_COUNT
        - u32::try_from(special_tokens.len()).map_err(|_| TokenizerError::InvalidTokenCount)?;
    let mut merges = Vec::with_capacity(merge_target as usize);

    while merges.len() < merge_target as usize {
        let mut frequencies: HashMap<(u32, u32), u64> = HashMap::new();
        for sequence in &sequences {
            for pair in sequence.windows(2) {
                let count = frequencies.entry((pair[0], pair[1])).or_insert(0);
                *count = count.checked_add(1).ok_or(TokenizerError::SizeOverflow)?;
            }
        }

        let mut best: Option<((u32, u32), u64, Vec<u8>)> = None;
        for (pair, frequency) in frequencies {
            if frequency < config.min_frequency {
                continue;
            }
            let left = tokens
                .get(pair.0 as usize)
                .ok_or(TokenizerError::InvalidMergeResultId)?;
            let right = tokens
                .get(pair.1 as usize)
                .ok_or(TokenizerError::InvalidMergeResultId)?;
            let mut merged = Vec::with_capacity(
                left.len()
                    .checked_add(right.len())
                    .ok_or(TokenizerError::SizeOverflow)?,
            );
            merged.extend_from_slice(left);
            merged.extend_from_slice(right);
            if known_tokens.contains(&merged) {
                continue;
            }

            let replace = match &best {
                None => true,
                Some((best_pair, best_frequency, _)) => {
                    frequency > *best_frequency
                        || (frequency == *best_frequency && pair < *best_pair)
                }
            };
            if replace {
                best = Some((pair, frequency, merged));
            }
        }

        let Some(((left_id, right_id), _frequency, merged_token)) = best else {
            break;
        };
        let result_id =
            u32::try_from(tokens.len()).map_err(|_| TokenizerError::InvalidTokenCount)?;
        tokens.push(merged_token.clone());
        known_tokens.insert(merged_token);
        merges.push(MergeRule {
            left_id,
            right_id,
            result_id,
        });

        for sequence in &mut sequences {
            let mut updated = Vec::with_capacity(sequence.len());
            let mut index = 0_usize;
            while index < sequence.len() {
                if index + 1 < sequence.len()
                    && sequence[index] == left_id
                    && sequence[index + 1] == right_id
                {
                    updated.push(result_id);
                    index += 2;
                } else {
                    updated.push(sequence[index]);
                    index += 1;
                }
            }
            *sequence = updated;
        }
    }

    for &kind in special_tokens {
        tokens.push(kind.spelling().as_bytes().to_vec());
    }

    Ok(TrainedByteBpe {
        tokens,
        merges,
        special_tokens: special_tokens.to_vec(),
    })
}

fn push_u16(bytes: &mut Vec<u8>, value: u16) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_u16(bytes: &mut Vec<u8>, value: u16) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_u32(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn fixture() -> (Vec<u8>, Vec<u8>) {
        let tokens: Vec<Vec<u8>> = (0_u16..256)
            .map(|byte| vec![byte as u8])
            .chain([
                b" h".to_vec(),
                b"hi".to_vec(),
                b"<|bos|>".to_vec(),
                b"<|eos|>".to_vec(),
            ])
            .collect();

        let mut tokenizer = Vec::new();
        tokenizer.extend_from_slice(&TOKENIZER_MAGIC);
        push_u16(&mut tokenizer, 1);
        push_u16(&mut tokenizer, 0);
        push_u16(&mut tokenizer, TOKENIZER_HEADER_LEN as u16);
        tokenizer.push(1);
        tokenizer.push(0);
        push_u32(&mut tokenizer, BASE_BYTE_COUNT);
        push_u32(&mut tokenizer, tokens.len() as u32);
        push_u32(&mut tokenizer, 2);
        push_u32(&mut tokenizer, 2);
        push_u16(&mut tokenizer, MERGE_RECORD_LEN as u16);
        push_u16(&mut tokenizer, SPECIAL_RECORD_LEN as u16);
        push_u32(&mut tokenizer, 0);
        push_u32(&mut tokenizer, 0);

        // La tabla se ordena por (left_id, right_id), mientras que result_id
        // conserva el rango de prioridad BPE.
        push_u32(&mut tokenizer, u32::from(b' '));
        push_u32(&mut tokenizer, u32::from(b'h'));
        push_u32(&mut tokenizer, 256);
        push_u32(&mut tokenizer, 0);
        push_u32(&mut tokenizer, u32::from(b'h'));
        push_u32(&mut tokenizer, u32::from(b'i'));
        push_u32(&mut tokenizer, 257);
        push_u32(&mut tokenizer, 0);

        push_u16(&mut tokenizer, SpecialTokenKind::Bos as u16);
        push_u16(&mut tokenizer, 0);
        push_u32(&mut tokenizer, 258);
        push_u16(&mut tokenizer, SpecialTokenKind::Eos as u16);
        push_u16(&mut tokenizer, 0);
        push_u32(&mut tokenizer, 259);

        let mut vocabulary = Vec::new();
        vocabulary.extend_from_slice(&VOCAB_MAGIC);
        push_u16(&mut vocabulary, 1);
        push_u16(&mut vocabulary, 0);
        push_u16(&mut vocabulary, VOCAB_HEADER_LEN as u16);
        push_u16(&mut vocabulary, VOCAB_RECORD_LEN as u16);
        push_u32(&mut vocabulary, tokens.len() as u32);

        let mut payload = Vec::new();
        for token in &tokens {
            push_u32(&mut vocabulary, payload.len() as u32);
            push_u32(&mut vocabulary, token.len() as u32);
            payload.extend_from_slice(token);
        }
        vocabulary.extend_from_slice(&payload);

        (tokenizer, vocabulary)
    }

    #[test]
    fn parses_model_and_exposes_special_token_ids() {
        let (tokenizer_bytes, vocabulary_bytes) = fixture();
        let tokenizer =
            ByteBpeTokenizer::parse(&tokenizer_bytes, &vocabulary_bytes).expect("valid tokenizer");

        assert_eq!(tokenizer.vocab_size(), 260);
        assert_eq!(tokenizer.merge_count(), 2);
        assert_eq!(tokenizer.special_token_id(SpecialTokenKind::Bos), Some(258));
        assert_eq!(tokenizer.special_token_id(SpecialTokenKind::Eos), Some(259));
        assert_eq!(tokenizer.special_token_id(SpecialTokenKind::Pad), None);
        assert_eq!(
            tokenizer.token_bytes(258),
            Some(SpecialTokenKind::Bos.spelling().as_bytes())
        );
    }

    #[test]
    fn byte_bpe_merges_by_rank_and_round_trips() {
        let (tokenizer_bytes, vocabulary_bytes) = fixture();
        let tokenizer =
            ByteBpeTokenizer::parse(&tokenizer_bytes, &vocabulary_bytes).expect("valid tokenizer");
        let text = "hi hi";
        let mut scratch = BpeScratch::new(64).expect("scratch");
        let mut encoded = [0_u32; 64];
        let count = tokenizer
            .encode_into(text, &mut scratch, &mut encoded)
            .expect("encode");

        assert_eq!(&encoded[..count], &[257, 256, u32::from(b'i')]);

        let mut decoded = [0_u8; 64];
        let length = tokenizer
            .decode_into(&encoded[..count], &mut decoded)
            .expect("decode");
        assert_eq!(&decoded[..length], text.as_bytes());
    }

    #[test]
    fn byte_fallback_round_trips_spanish_emojis_symbols_and_nul() {
        let (tokenizer_bytes, vocabulary_bytes) = fixture();
        let tokenizer =
            ByteBpeTokenizer::parse(&tokenizer_bytes, &vocabulary_bytes).expect("valid tokenizer");
        let text = "Español: ¡qué día! 🦆 — ciencia, café, programación.\0";
        let mut scratch = BpeScratch::new(256).expect("scratch");
        let mut encoded = [0_u32; 256];
        let count = tokenizer
            .encode_into(text, &mut scratch, &mut encoded)
            .expect("encode");

        let mut decoded = [0_u8; 256];
        let length = tokenizer
            .decode_into(&encoded[..count], &mut decoded)
            .expect("decode");
        assert_eq!(&decoded[..length], text.as_bytes());
        assert_eq!(std::str::from_utf8(&decoded[..length]), Ok(text));
    }

    #[test]
    fn encode_reuses_scratch_and_rejects_small_buffers() {
        let (tokenizer_bytes, vocabulary_bytes) = fixture();
        let tokenizer =
            ByteBpeTokenizer::parse(&tokenizer_bytes, &vocabulary_bytes).expect("valid tokenizer");
        let mut scratch = BpeScratch::new(8).expect("scratch");

        assert_eq!(
            tokenizer.encode_into("this is too long", &mut scratch, &mut [0_u32; 32]),
            Err(TokenizerError::ScratchTooSmall)
        );
        assert_eq!(
            tokenizer.encode_into("hi", &mut scratch, &mut [0_u32; 1]),
            Err(TokenizerError::OutputTooSmall)
        );
        let mut output = [0_u32; 8];
        assert_eq!(
            tokenizer.encode_into("hi", &mut scratch, &mut output),
            Ok(1)
        );
        assert_eq!(tokenizer.encode_into("", &mut scratch, &mut output), Ok(0));
    }

    #[test]
    fn decoder_is_transactional_for_small_buffers_and_invalid_ids() {
        let (tokenizer_bytes, vocabulary_bytes) = fixture();
        let tokenizer =
            ByteBpeTokenizer::parse(&tokenizer_bytes, &vocabulary_bytes).expect("valid tokenizer");
        let mut output = [0xA5_u8; 1];

        assert_eq!(
            tokenizer.decode_into(&[257], &mut output),
            Err(TokenizerError::OutputTooSmall)
        );
        assert_eq!(output, [0xA5; 1]);
        assert_eq!(
            tokenizer.decode_into(&[u32::MAX], &mut output),
            Err(TokenizerError::UnknownTokenId)
        );
        assert_eq!(output, [0xA5; 1]);
    }

    #[test]
    fn rejects_wrong_version_and_corrupted_merge_output() {
        let (mut tokenizer_bytes, vocabulary_bytes) = fixture();
        tokenizer_bytes[4..6].copy_from_slice(&2_u16.to_le_bytes());
        assert_eq!(
            ByteBpeTokenizer::parse(&tokenizer_bytes, &vocabulary_bytes),
            Err(TokenizerError::UnsupportedVersion)
        );

        let (tokenizer_bytes, mut vocabulary_bytes) = fixture();
        let payload_start = VOCAB_HEADER_LEN + 260 * VOCAB_RECORD_LEN;
        vocabulary_bytes[payload_start + 256] = b'X';
        assert_eq!(
            ByteBpeTokenizer::parse(&tokenizer_bytes, &vocabulary_bytes),
            Err(TokenizerError::InvalidMergeToken)
        );
    }

    #[test]
    fn rejects_noncanonical_merge_pairs_and_special_spellings() {
        let (mut tokenizer_bytes, vocabulary_bytes) = fixture();
        let second_merge = TOKENIZER_HEADER_LEN + MERGE_RECORD_LEN;
        tokenizer_bytes[second_merge..second_merge + 4]
            .copy_from_slice(&u32::from(b' ').to_le_bytes());
        tokenizer_bytes[second_merge + 4..second_merge + 8]
            .copy_from_slice(&u32::from(b'h').to_le_bytes());
        assert_eq!(
            ByteBpeTokenizer::parse(&tokenizer_bytes, &vocabulary_bytes),
            Err(TokenizerError::InvalidMergeOrder)
        );

        let (mut tokenizer_bytes, mut vocabulary_bytes) = fixture();
        let second_special = TOKENIZER_HEADER_LEN + 2 * MERGE_RECORD_LEN + SPECIAL_RECORD_LEN;
        tokenizer_bytes[second_special..second_special + 2]
            .copy_from_slice(&(SpecialTokenKind::Eos as u16).to_le_bytes());
        let payload_start = VOCAB_HEADER_LEN + 260 * VOCAB_RECORD_LEN;
        vocabulary_bytes[payload_start + 260] = b'X';
        assert_eq!(
            ByteBpeTokenizer::parse(&tokenizer_bytes, &vocabulary_bytes),
            Err(TokenizerError::InvalidSpecialToken)
        );
    }

    #[test]
    fn trainer_is_deterministic_and_serializes_a_loadable_model() {
        let corpus = ["banana banana", "banana banana", "banana bandana"];
        let config = BpeTrainingConfig {
            vocabulary_size: 280,
            min_frequency: 2,
        };
        let specials = [SpecialTokenKind::Bos, SpecialTokenKind::Eos];

        let first = train_byte_bpe(&corpus, config, &specials).expect("train first tokenizer");
        let second = train_byte_bpe(&corpus, config, &specials).expect("train second tokenizer");
        assert_eq!(first.merge_count(), second.merge_count());
        assert_eq!(first.vocab_size(), second.vocab_size());

        let (otk_a, otv_a) = first.serialize().expect("serialize first tokenizer");
        let (otk_b, otv_b) = second.serialize().expect("serialize second tokenizer");
        assert_eq!(otk_a, otk_b);
        assert_eq!(otv_a, otv_b);

        let loaded = ByteBpeTokenizer::parse(&otk_a, &otv_a).expect("reload serialized tokenizer");
        assert_eq!(loaded.vocab_size() as usize, first.vocab_size());
        assert_eq!(
            loaded.special_token_id(SpecialTokenKind::Bos),
            Some(256 + loaded.merge_count())
        );

        let text = "banana bandana 🦆";
        let mut scratch = BpeScratch::new(text.len()).expect("scratch");
        let mut ids = vec![0_u32; text.len()];
        let count = loaded
            .encode_into(text, &mut scratch, &mut ids)
            .expect("encode with trained tokenizer");
        let mut decoded = vec![0_u8; text.len()];
        let byte_count = loaded
            .decode_into(&ids[..count], &mut decoded)
            .expect("decode with trained tokenizer");
        assert_eq!(&decoded[..byte_count], text.as_bytes());
    }

    #[test]
    fn trainer_never_creates_regular_tokens_with_special_spellings() {
        let corpus = ["<|bos|> <|eos|>", "<|bos|> <|eos|>"];
        let trained = train_byte_bpe(
            &corpus,
            BpeTrainingConfig {
                vocabulary_size: 280,
                min_frequency: 2,
            },
            &[SpecialTokenKind::Bos, SpecialTokenKind::Eos],
        )
        .expect("training");
        let special_start = trained.tokens.len() - 2;

        assert_eq!(
            trained.tokens[special_start],
            SpecialTokenKind::Bos.spelling().as_bytes()
        );
        assert_eq!(
            trained.tokens[special_start + 1],
            SpecialTokenKind::Eos.spelling().as_bytes()
        );
        assert_eq!(
            trained.tokens[..special_start]
                .iter()
                .filter(|token| token.as_slice() == SpecialTokenKind::Bos.spelling().as_bytes())
                .count(),
            0
        );
    }

    #[test]
    fn trainer_rejects_empty_corpus_invalid_frequency_and_unsorted_specials() {
        let config = BpeTrainingConfig {
            vocabulary_size: 260,
            min_frequency: 1,
        };
        assert_eq!(
            train_byte_bpe(&[], config, &[]).unwrap_err(),
            TokenizerError::EmptyTrainingCorpus
        );

        assert_eq!(
            train_byte_bpe(
                &["data"],
                BpeTrainingConfig {
                    vocabulary_size: 260,
                    min_frequency: 0,
                },
                &[]
            )
            .unwrap_err(),
            TokenizerError::InvalidTokenCount
        );

        assert_eq!(
            train_byte_bpe(
                &["data"],
                config,
                &[SpecialTokenKind::Eos, SpecialTokenKind::Bos]
            )
            .unwrap_err(),
            TokenizerError::InvalidSpecialToken
        );
    }

    #[test]
    fn empty_text_produces_no_tokens() {
        let (tokenizer_bytes, vocabulary_bytes) = fixture();
        let tokenizer =
            ByteBpeTokenizer::parse(&tokenizer_bytes, &vocabulary_bytes).expect("valid tokenizer");
        let mut scratch = BpeScratch::new(0).expect("empty scratch");
        assert_eq!(tokenizer.encode_into("", &mut scratch, &mut []), Ok(0));
    }
}
