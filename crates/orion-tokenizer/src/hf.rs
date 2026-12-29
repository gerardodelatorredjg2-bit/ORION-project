//! Hugging Face BPE / ByteLevel tokenizer runtime (OTK/OTV v2).
#![forbid(unsafe_code)]

use core::cmp::Reverse;
use core::fmt;
use regex::Regex;
use std::collections::BinaryHeap;
use unicode_normalization::UnicodeNormalization;

use crate::SpecialTokenKind;

const TOKENIZER_MAGIC: [u8; 4] = *b"OTK\0";
const VOCAB_MAGIC: [u8; 4] = *b"OTV\0";
const TOKENIZER_HEADER_LEN: usize = 52;
const VOCAB_HEADER_LEN: usize = 16;
const MERGE_RECORD_LEN: usize = 16;
const ADDED_RECORD_LEN: usize = 16;
const VOCAB_RECORD_LEN: usize = 8;
const BASE_BYTE_COUNT: u32 = 256;
const MAX_VOCAB_SIZE: u32 = 1_000_000;
const MAX_ADDED_TOKENS: u32 = 65_536;
const INVALID_NODE: u32 = u32::MAX;
const FLAG_ADDED_SPECIAL: u16 = 1;
const KNOWN_ADDED_FLAGS: u16 = FLAG_ADDED_SPECIAL;

/// Exact GPT-2/Qwen ByteLevel regex as stored in Hugging Face tokenizer.json.
pub const HF_BYTELEVEL_PRETOKENIZER_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Runtime-equivalent expression without look-around (not supported by Rust regex).
/// The final whitespace arm already covers every run matched by the look-ahead arm.
const HF_BYTELEVEL_RUNTIME_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+";
/// Error while parsing or using the compatible external BPE tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HfTokenizerError {
    Truncated,
    InvalidMagic,
    UnsupportedVersion,
    InvalidRecordSize,
    UnsupportedAlgorithm,
    UnsupportedNormalization,
    UnsupportedPretokenizer,
    UnsupportedByteEncoding,
    UnsupportedFlags,
    InvalidTokenCount,
    InvalidBlockLength,
    InvalidVocabularyOffsets,
    InvalidBaseByteMap,
    InvalidMergeOrder,
    InvalidMergeResultId,
    InvalidMergeToken,
    InvalidAddedToken,
    InvalidSpecialToken,
    UnknownTokenId,
    InvalidUtf8,
    PretokenizerGap,
    ScratchTooSmall,
    OutputTooSmall,
    SizeOverflow,
    AllocationFailed,
}

impl fmt::Display for HfTokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for HfTokenizerError {}

#[derive(Debug, Clone, Copy)]
struct MergeRule {
    result_id: u32,
}

#[derive(Debug, Clone, Copy)]
struct MergeCandidate {
    rank: u32,
    left: u32,
    left_generation: u32,
    right_generation: u32,
}
impl PartialEq for MergeCandidate {
    fn eq(&self, other: &Self) -> bool {
        (
            self.rank,
            self.left,
            self.left_generation,
            self.right_generation,
        ) == (
            other.rank,
            other.left,
            other.left_generation,
            other.right_generation,
        )
    }
}
impl Eq for MergeCandidate {}
impl PartialOrd for MergeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MergeCandidate {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        (
            self.rank,
            self.left,
            self.left_generation,
            self.right_generation,
        )
            .cmp(&(
                other.rank,
                other.left,
                other.left_generation,
                other.right_generation,
            ))
    }
}

#[derive(Debug, Clone, Copy)]
struct Node {
    token_id: u32,
    previous: u32,
    next: u32,
    generation: u32,
}

/// Added-token metadata accepted by the offline converter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfAddedTokenData {
    pub token_id: u32,
    pub kind: Option<SpecialTokenKind>,
    pub special: bool,
}

/// BPE data after the tokenizer.json byte alphabet has been decoded to bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfBpeData {
    /// Indexed by original token ID. None means a reserved model-vocabulary slot.
    pub vocab: Vec<Option<Vec<u8>>>,
    /// Merge tuples in original rank order: (left_id, right_id, result_id).
    pub merges: Vec<(u32, u32, u32)>,
    pub added_tokens: Vec<HfAddedTokenData>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
}

impl HfBpeData {
    /// Serialize to OTK/OTV v2 and validate the result with the production parser.
    pub fn serialize(&self) -> Result<(Vec<u8>, Vec<u8>), HfTokenizerError> {
        let vocab_count =
            u32::try_from(self.vocab.len()).map_err(|_| HfTokenizerError::InvalidTokenCount)?;
        let merge_count =
            u32::try_from(self.merges.len()).map_err(|_| HfTokenizerError::InvalidTokenCount)?;
        let added_count = u32::try_from(self.added_tokens.len())
            .map_err(|_| HfTokenizerError::InvalidTokenCount)?;
        if !(BASE_BYTE_COUNT..=MAX_VOCAB_SIZE).contains(&vocab_count)
            || merge_count > vocab_count.saturating_sub(BASE_BYTE_COUNT)
            || added_count > MAX_ADDED_TOKENS
        {
            return Err(HfTokenizerError::InvalidTokenCount);
        }

        for id in [self.bos_token_id, self.eos_token_id, self.pad_token_id]
            .into_iter()
            .flatten()
        {
            if id >= vocab_count
                || self.vocab[id as usize]
                    .as_ref()
                    .map_or(true, |bytes| bytes.is_empty())
            {
                return Err(HfTokenizerError::InvalidSpecialToken);
            }
        }

        let merge_end = BASE_BYTE_COUNT
            .checked_add(merge_count)
            .ok_or(HfTokenizerError::SizeOverflow)?;
        let mut pairs = Vec::new();
        pairs
            .try_reserve_exact(self.merges.len())
            .map_err(|_| HfTokenizerError::AllocationFailed)?;
        for (rank, &(left, right, result)) in self.merges.iter().enumerate() {
            let expected = BASE_BYTE_COUNT
                .checked_add(u32::try_from(rank).map_err(|_| HfTokenizerError::SizeOverflow)?)
                .ok_or(HfTokenizerError::SizeOverflow)?;
            if result != expected
                || left >= result
                || right >= result
                || self
                    .vocab
                    .get(result as usize)
                    .and_then(Option::as_ref)
                    .is_none()
            {
                return Err(HfTokenizerError::InvalidMergeResultId);
            }
            pairs.push((left, right));
        }
        pairs.sort_unstable();
        if pairs.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(HfTokenizerError::InvalidMergeOrder);
        }

        let mut added = self.added_tokens.clone();
        added.sort_by_key(|token| token.token_id);
        if added
            .windows(2)
            .any(|pair| pair[0].token_id == pair[1].token_id)
        {
            return Err(HfTokenizerError::InvalidAddedToken);
        }
        let mut seen_spellings: Vec<Vec<u8>> = Vec::new();
        for token in &added {
            if token.token_id < merge_end
                || token.token_id >= vocab_count
                || self.vocab[token.token_id as usize].as_ref().is_none()
            {
                return Err(HfTokenizerError::InvalidAddedToken);
            }
            let spelling = self.vocab[token.token_id as usize].as_ref().unwrap();
            if token.kind.is_some() && !token.special {
                return Err(HfTokenizerError::InvalidSpecialToken);
            }
            if seen_spellings.iter().any(|existing| existing == spelling) {
                return Err(HfTokenizerError::InvalidAddedToken);
            }
            seen_spellings.push(spelling.clone());
        }

        let merge_bytes = self
            .merges
            .len()
            .checked_mul(MERGE_RECORD_LEN)
            .ok_or(HfTokenizerError::SizeOverflow)?;
        let added_bytes = added
            .len()
            .checked_mul(ADDED_RECORD_LEN)
            .ok_or(HfTokenizerError::SizeOverflow)?;
        let expected_tokenizer_len = TOKENIZER_HEADER_LEN
            .checked_add(merge_bytes)
            .and_then(|n| n.checked_add(added_bytes))
            .ok_or(HfTokenizerError::SizeOverflow)?;

        let mut tokenizer_block = Vec::new();
        tokenizer_block
            .try_reserve_exact(expected_tokenizer_len)
            .map_err(|_| HfTokenizerError::AllocationFailed)?;
        tokenizer_block.extend_from_slice(&TOKENIZER_MAGIC);
        push_u16(&mut tokenizer_block, 2);
        push_u16(&mut tokenizer_block, 0);
        push_u16(&mut tokenizer_block, TOKENIZER_HEADER_LEN as u16);
        tokenizer_block.push(1); // BPE
        tokenizer_block.push(1); // NFC
        tokenizer_block.push(1); // GPT2/Qwen Unicode split regex
        tokenizer_block.push(1); // GPT2 ByteLevel byte alphabet
        push_u16(&mut tokenizer_block, 0);
        push_u32(&mut tokenizer_block, vocab_count);
        push_u32(&mut tokenizer_block, merge_count);
        push_u32(&mut tokenizer_block, added_count);
        push_u16(&mut tokenizer_block, MERGE_RECORD_LEN as u16);
        push_u16(&mut tokenizer_block, ADDED_RECORD_LEN as u16);
        push_u32(&mut tokenizer_block, self.bos_token_id.unwrap_or(u32::MAX));
        push_u32(&mut tokenizer_block, self.eos_token_id.unwrap_or(u32::MAX));
        push_u32(&mut tokenizer_block, self.pad_token_id.unwrap_or(u32::MAX));
        push_u32(&mut tokenizer_block, 0);
        push_u32(&mut tokenizer_block, 0);

        let mut sorted_merges = self.merges.clone();
        sorted_merges.sort_by_key(|&(left, right, _)| (left, right));
        for (left, right, result) in sorted_merges {
            push_u32(&mut tokenizer_block, left);
            push_u32(&mut tokenizer_block, right);
            push_u32(&mut tokenizer_block, result);
            push_u32(&mut tokenizer_block, 0);
        }
        for token in added {
            push_u32(&mut tokenizer_block, token.token_id);
            push_u16(
                &mut tokenizer_block,
                token.kind.map_or(0, |kind| kind as u16),
            );
            push_u16(
                &mut tokenizer_block,
                if token.special { FLAG_ADDED_SPECIAL } else { 0 },
            );
            tokenizer_block.extend_from_slice(&[0; 8]);
        }

        let record_bytes = self
            .vocab
            .len()
            .checked_mul(VOCAB_RECORD_LEN)
            .ok_or(HfTokenizerError::SizeOverflow)?;
        let mut vocabulary_block = Vec::new();
        vocabulary_block
            .try_reserve(
                VOCAB_HEADER_LEN
                    .checked_add(record_bytes)
                    .ok_or(HfTokenizerError::SizeOverflow)?,
            )
            .map_err(|_| HfTokenizerError::AllocationFailed)?;
        vocabulary_block.extend_from_slice(&VOCAB_MAGIC);
        push_u16(&mut vocabulary_block, 2);
        push_u16(&mut vocabulary_block, 0);
        push_u16(&mut vocabulary_block, VOCAB_HEADER_LEN as u16);
        push_u16(&mut vocabulary_block, VOCAB_RECORD_LEN as u16);
        push_u32(&mut vocabulary_block, vocab_count);

        let mut payload = Vec::new();
        for token in &self.vocab {
            let offset =
                u32::try_from(payload.len()).map_err(|_| HfTokenizerError::SizeOverflow)?;
            match token {
                Some(bytes) if !bytes.is_empty() => {
                    let length =
                        u32::try_from(bytes.len()).map_err(|_| HfTokenizerError::SizeOverflow)?;
                    push_u32(&mut vocabulary_block, offset);
                    push_u32(&mut vocabulary_block, length);
                    payload
                        .try_reserve(bytes.len())
                        .map_err(|_| HfTokenizerError::AllocationFailed)?;
                    payload.extend_from_slice(bytes);
                }
                None => {
                    push_u32(&mut vocabulary_block, offset);
                    push_u32(&mut vocabulary_block, 0);
                }
                Some(_) => return Err(HfTokenizerError::InvalidAddedToken),
            }
        }
        vocabulary_block
            .try_reserve(payload.len())
            .map_err(|_| HfTokenizerError::AllocationFailed)?;
        vocabulary_block.extend_from_slice(&payload);

        HfByteBpeTokenizer::parse(&tokenizer_block, &vocabulary_block)?;
        Ok((tokenizer_block, vocabulary_block))
    }
}

#[derive(Debug, Clone, Copy)]
struct HfVocab<'a> {
    records: &'a [u8],
    payload: &'a [u8],
    token_count: u32,
}

impl<'a> HfVocab<'a> {
    fn parse(bytes: &'a [u8], expected_count: u32) -> Result<Self, HfTokenizerError> {
        if bytes.len() < VOCAB_HEADER_LEN {
            return Err(HfTokenizerError::Truncated);
        }
        if bytes[0..4] != VOCAB_MAGIC {
            return Err(HfTokenizerError::InvalidMagic);
        }
        if read_u16(bytes, 4) != 2 || read_u16(bytes, 6) != 0 {
            return Err(HfTokenizerError::UnsupportedVersion);
        }
        if usize::from(read_u16(bytes, 8)) != VOCAB_HEADER_LEN
            || usize::from(read_u16(bytes, 10)) != VOCAB_RECORD_LEN
        {
            return Err(HfTokenizerError::InvalidRecordSize);
        }
        let token_count = read_u32(bytes, 12);
        if token_count != expected_count
            || !(BASE_BYTE_COUNT..=MAX_VOCAB_SIZE).contains(&token_count)
        {
            return Err(HfTokenizerError::InvalidTokenCount);
        }
        let record_bytes = usize::try_from(token_count)
            .ok()
            .and_then(|count| count.checked_mul(VOCAB_RECORD_LEN))
            .ok_or(HfTokenizerError::SizeOverflow)?;
        let payload_offset = VOCAB_HEADER_LEN
            .checked_add(record_bytes)
            .ok_or(HfTokenizerError::SizeOverflow)?;
        if payload_offset > bytes.len() {
            return Err(HfTokenizerError::InvalidBlockLength);
        }
        let records = &bytes[VOCAB_HEADER_LEN..payload_offset];
        let payload = &bytes[payload_offset..];
        let mut expected_offset = 0_u64;
        for index in 0..token_count as usize {
            let offset = index * VOCAB_RECORD_LEN;
            if u64::from(read_u32(records, offset)) != expected_offset {
                return Err(HfTokenizerError::InvalidVocabularyOffsets);
            }
            expected_offset = expected_offset
                .checked_add(u64::from(read_u32(records, offset + 4)))
                .ok_or(HfTokenizerError::SizeOverflow)?;
        }
        if expected_offset != payload.len() as u64 {
            return Err(HfTokenizerError::InvalidVocabularyOffsets);
        }
        Ok(Self {
            records,
            payload,
            token_count,
        })
    }

    fn token_bytes(&self, id: u32) -> Option<&'a [u8]> {
        if id >= self.token_count {
            return None;
        }
        let offset = usize::try_from(id).ok()?.checked_mul(VOCAB_RECORD_LEN)?;
        let start = usize::try_from(read_u32(self.records, offset)).ok()?;
        let length = usize::try_from(read_u32(self.records, offset + 4)).ok()?;
        if length == 0 {
            return None;
        }
        self.payload.get(start..start.checked_add(length)?)
    }
}

/// OTK/OTV v2 parser and offline-independent runtime for GPT2/Qwen ByteLevel BPE.
pub struct HfByteBpeTokenizer<'a> {
    merge_records: &'a [u8],
    added_records: &'a [u8],
    merge_count: u32,
    added_count: u32,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    pad_token_id: Option<u32>,
    vocab: HfVocab<'a>,
    base_ids: [u32; 256],
    pretokenizer: Regex,
}

impl<'a> HfByteBpeTokenizer<'a> {
    /// Parse v2 tokenizer/vocabulary blocks; token bytes remain borrowed.
    pub fn parse(
        tokenizer_block: &'a [u8],
        vocabulary_block: &'a [u8],
    ) -> Result<Self, HfTokenizerError> {
        if tokenizer_block.len() < TOKENIZER_HEADER_LEN {
            return Err(HfTokenizerError::Truncated);
        }
        if tokenizer_block[0..4] != TOKENIZER_MAGIC {
            return Err(HfTokenizerError::InvalidMagic);
        }
        if read_u16(tokenizer_block, 4) != 2 || read_u16(tokenizer_block, 6) != 0 {
            return Err(HfTokenizerError::UnsupportedVersion);
        }
        if usize::from(read_u16(tokenizer_block, 8)) != TOKENIZER_HEADER_LEN
            || usize::from(read_u16(tokenizer_block, 28)) != MERGE_RECORD_LEN
            || usize::from(read_u16(tokenizer_block, 30)) != ADDED_RECORD_LEN
        {
            return Err(HfTokenizerError::InvalidRecordSize);
        }
        if tokenizer_block[10] != 1 {
            return Err(HfTokenizerError::UnsupportedAlgorithm);
        }
        if tokenizer_block[11] != 1 {
            return Err(HfTokenizerError::UnsupportedNormalization);
        }
        if tokenizer_block[12] != 1 {
            return Err(HfTokenizerError::UnsupportedPretokenizer);
        }
        if tokenizer_block[13] != 1 {
            return Err(HfTokenizerError::UnsupportedByteEncoding);
        }
        if read_u16(tokenizer_block, 14) != 0
            || read_u32(tokenizer_block, 44) != 0
            || read_u32(tokenizer_block, 48) != 0
        {
            return Err(HfTokenizerError::UnsupportedFlags);
        }

        let vocab_count = read_u32(tokenizer_block, 16);
        let merge_count = read_u32(tokenizer_block, 20);
        let added_count = read_u32(tokenizer_block, 24);
        if !(BASE_BYTE_COUNT..=MAX_VOCAB_SIZE).contains(&vocab_count)
            || merge_count > vocab_count.saturating_sub(BASE_BYTE_COUNT)
            || added_count > MAX_ADDED_TOKENS
        {
            return Err(HfTokenizerError::InvalidTokenCount);
        }
        let merge_bytes = usize::try_from(merge_count)
            .ok()
            .and_then(|count| count.checked_mul(MERGE_RECORD_LEN))
            .ok_or(HfTokenizerError::SizeOverflow)?;
        let added_bytes = usize::try_from(added_count)
            .ok()
            .and_then(|count| count.checked_mul(ADDED_RECORD_LEN))
            .ok_or(HfTokenizerError::SizeOverflow)?;
        let expected_len = TOKENIZER_HEADER_LEN
            .checked_add(merge_bytes)
            .and_then(|length| length.checked_add(added_bytes))
            .ok_or(HfTokenizerError::SizeOverflow)?;
        if tokenizer_block.len() != expected_len {
            return Err(HfTokenizerError::InvalidBlockLength);
        }

        let bos = optional_id(read_u32(tokenizer_block, 32));
        let eos = optional_id(read_u32(tokenizer_block, 36));
        let pad = optional_id(read_u32(tokenizer_block, 40));
        let vocab = HfVocab::parse(vocabulary_block, vocab_count)?;
        for id in [bos, eos, pad].into_iter().flatten() {
            if vocab.token_bytes(id).is_none() {
                return Err(HfTokenizerError::InvalidSpecialToken);
            }
        }

        let mut base_ids = [u32::MAX; 256];
        let mut seen_bytes = [false; 256];
        for id in 0..BASE_BYTE_COUNT {
            let token = vocab
                .token_bytes(id)
                .ok_or(HfTokenizerError::InvalidBaseByteMap)?;
            if token.len() != 1 {
                return Err(HfTokenizerError::InvalidBaseByteMap);
            }
            let byte = usize::from(token[0]);
            if seen_bytes[byte] {
                return Err(HfTokenizerError::InvalidBaseByteMap);
            }
            seen_bytes[byte] = true;
            base_ids[byte] = id;
        }
        if seen_bytes.iter().any(|seen| !seen) {
            return Err(HfTokenizerError::InvalidBaseByteMap);
        }

        let merge_start = TOKENIZER_HEADER_LEN;
        let added_start = merge_start + merge_bytes;
        let merge_records = &tokenizer_block[merge_start..added_start];
        let added_records = &tokenizer_block[added_start..];

        let mut result_ids = Vec::new();
        result_ids
            .try_reserve_exact(merge_count as usize)
            .map_err(|_| HfTokenizerError::AllocationFailed)?;
        result_ids.resize(merge_count as usize, false);
        let mut previous_pair = None;
        for index in 0..merge_count as usize {
            let offset = index * MERGE_RECORD_LEN;
            let left = read_u32(merge_records, offset);
            let right = read_u32(merge_records, offset + 4);
            let result = read_u32(merge_records, offset + 8);
            if read_u32(merge_records, offset + 12) != 0 {
                return Err(HfTokenizerError::UnsupportedFlags);
            }
            let pair = (left, right);
            if previous_pair.is_some_and(|previous| pair <= previous) {
                return Err(HfTokenizerError::InvalidMergeOrder);
            }
            previous_pair = Some(pair);
            if result < BASE_BYTE_COUNT
                || result >= BASE_BYTE_COUNT + merge_count
                || left >= result
                || right >= result
            {
                return Err(HfTokenizerError::InvalidMergeResultId);
            }
            let rank = usize::try_from(result - BASE_BYTE_COUNT)
                .map_err(|_| HfTokenizerError::SizeOverflow)?;
            if result_ids[rank] {
                return Err(HfTokenizerError::InvalidMergeResultId);
            }
            result_ids[rank] = true;
            let left_bytes = vocab
                .token_bytes(left)
                .ok_or(HfTokenizerError::InvalidMergeResultId)?;
            let right_bytes = vocab
                .token_bytes(right)
                .ok_or(HfTokenizerError::InvalidMergeResultId)?;
            let merged = vocab
                .token_bytes(result)
                .ok_or(HfTokenizerError::InvalidMergeResultId)?;
            let expected_len = left_bytes
                .len()
                .checked_add(right_bytes.len())
                .ok_or(HfTokenizerError::SizeOverflow)?;
            if merged.len() != expected_len
                || merged.get(..left_bytes.len()) != Some(left_bytes)
                || merged.get(left_bytes.len()..) != Some(right_bytes)
            {
                return Err(HfTokenizerError::InvalidMergeToken);
            }
        }
        if result_ids.iter().any(|seen| !seen) {
            return Err(HfTokenizerError::InvalidMergeResultId);
        }

        let mut previous_id = None;
        for index in 0..added_count as usize {
            let offset = index * ADDED_RECORD_LEN;
            let id = read_u32(added_records, offset);
            let kind = read_u16(added_records, offset + 4);
            let flags = read_u16(added_records, offset + 6);
            if read_u64(added_records, offset + 8) != 0
                || flags & !KNOWN_ADDED_FLAGS != 0
                || id < BASE_BYTE_COUNT + merge_count
                || id >= vocab_count
                || previous_id.is_some_and(|previous| id <= previous)
                || vocab.token_bytes(id).is_none()
            {
                return Err(HfTokenizerError::InvalidAddedToken);
            }
            if kind != 0
                && (flags & FLAG_ADDED_SPECIAL == 0 || SpecialTokenKind::parse(kind).is_err())
            {
                return Err(HfTokenizerError::InvalidSpecialToken);
            }
            previous_id = Some(id);
        }

        let pretokenizer = Regex::new(HF_BYTELEVEL_RUNTIME_REGEX)
            .map_err(|_| HfTokenizerError::UnsupportedPretokenizer)?;

        Ok(Self {
            merge_records,
            added_records,
            merge_count,
            added_count,
            bos_token_id: bos,
            eos_token_id: eos,
            pad_token_id: pad,
            vocab,
            base_ids,
            pretokenizer,
        })
    }

    pub fn vocab_size(&self) -> u32 {
        self.vocab.token_count
    }

    pub fn merge_count(&self) -> u32 {
        self.merge_count
    }

    pub fn special_token_id(&self, kind: SpecialTokenKind) -> Option<u32> {
        let configured = match kind {
            SpecialTokenKind::Bos => self.bos_token_id,
            SpecialTokenKind::Eos => self.eos_token_id,
            SpecialTokenKind::Pad => self.pad_token_id,
            _ => None,
        };
        configured.or_else(|| {
            (0..self.added_count as usize).find_map(|index| {
                let offset = index * ADDED_RECORD_LEN;
                (read_u16(self.added_records, offset + 4) == kind as u16)
                    .then_some(read_u32(self.added_records, offset))
            })
        })
    }

    pub fn token_bytes(&self, token_id: u32) -> Option<&'a [u8]> {
        self.vocab.token_bytes(token_id)
    }

    /// Encode NFC text, matching added tokens literally before pre-tokenization.
    pub fn encode_into(
        &self,
        text: &str,
        scratch: &mut HfBpeScratch,
        output: &mut [u32],
    ) -> Result<usize, HfTokenizerError> {
        if text.len() > scratch.maximum_input_bytes {
            return Err(HfTokenizerError::ScratchTooSmall);
        }
        if output.len() < text.len() {
            return Err(HfTokenizerError::OutputTooSmall);
        }

        let bytes = text.as_bytes();
        let mut cursor = 0_usize;
        let mut plain_start = 0_usize;
        let mut written = 0_usize;
        while cursor < bytes.len() {
            if let Some((id, matched_len)) = self.find_added_at(bytes, cursor) {
                written +=
                    self.encode_plain(&bytes[plain_start..cursor], scratch, output, written)?;
                if written >= output.len() {
                    return Err(HfTokenizerError::OutputTooSmall);
                }
                output[written] = id;
                written += 1;
                cursor = cursor
                    .checked_add(matched_len)
                    .ok_or(HfTokenizerError::SizeOverflow)?;
                plain_start = cursor;
            } else {
                cursor = cursor
                    .checked_add(utf8_width(bytes[cursor]))
                    .ok_or(HfTokenizerError::SizeOverflow)?;
            }
        }
        written += self.encode_plain(&bytes[plain_start..], scratch, output, written)?;
        Ok(written)
    }

    fn find_added_at(&self, input: &[u8], start: usize) -> Option<(u32, usize)> {
        let mut best: Option<(u32, usize)> = None;
        for index in 0..self.added_count as usize {
            let offset = index * ADDED_RECORD_LEN;
            let id = read_u32(self.added_records, offset);
            let spelling = self.vocab.token_bytes(id)?;
            if input.get(start..start.checked_add(spelling.len())?) == Some(spelling)
                && best.map_or(true, |(_, length)| spelling.len() > length)
            {
                best = Some((id, spelling.len()));
            }
        }
        best
    }

    fn encode_plain(
        &self,
        input: &[u8],
        scratch: &mut HfBpeScratch,
        output: &mut [u32],
        output_offset: usize,
    ) -> Result<usize, HfTokenizerError> {
        if input.is_empty() {
            return Ok(0);
        }
        let original = std::str::from_utf8(input).map_err(|_| HfTokenizerError::InvalidUtf8)?;
        scratch.normalized.clear();
        for ch in original.nfc() {
            let mut buffer = [0_u8; 4];
            let encoded = ch.encode_utf8(&mut buffer).as_bytes();
            if scratch.normalized.len().saturating_add(encoded.len())
                > scratch.normalized.capacity()
            {
                return Err(HfTokenizerError::ScratchTooSmall);
            }
            scratch.normalized.extend_from_slice(encoded);
        }
        let normalized =
            std::str::from_utf8(&scratch.normalized).map_err(|_| HfTokenizerError::InvalidUtf8)?;

        let mut previous_end = 0_usize;
        let mut written = output_offset;
        let mut pending_prefix_start = None;
        let mut matches = self.pretokenizer.find_iter(normalized).peekable();
        while let Some(matched) = matches.next() {
            if matched.start() != previous_end {
                return Err(HfTokenizerError::PretokenizerGap);
            }

            let segment_start = pending_prefix_start.take().unwrap_or(matched.start());
            let piece = &normalized[matched.start()..matched.end()];
            let trailing_split = if piece.chars().all(char::is_whitespace)
                && !piece.contains('\n')
                && !piece.contains('\r')
            {
                matches.peek().and_then(|next| {
                    let next_piece = &normalized[next.start()..next.end()];
                    let first = next_piece.chars().next()?;
                    if first.is_whitespace() {
                        return None;
                    }
                    piece
                        .char_indices()
                        .next_back()
                        .map(|(offset, _)| (matched.start() + offset, first.is_numeric()))
                        .filter(|(offset, _)| *offset > matched.start())
                })
            } else {
                None
            };

            // The original Qwen regex ends with \s+(?!\S)|\s+. When a whitespace
            // run is followed by a number, the look-ahead splits its final character
            // into a distinct segment (numbers have no optional leading-space arm).
            // Before letters/punctuation, that same final character belongs to the
            // next segment through the regex's optional prefix arm.
            let mut detached_whitespace_start = None;
            let segment_end = if let Some((split_start, followed_by_number)) = trailing_split {
                if followed_by_number {
                    detached_whitespace_start = Some(split_start);
                } else {
                    pending_prefix_start = Some(split_start);
                }
                split_start
            } else {
                matched.end()
            };

            if segment_start < segment_end {
                let count = self.encode_bpe_bytes(
                    &scratch.normalized[segment_start..segment_end],
                    &mut scratch.nodes,
                    &mut scratch.heap,
                    output,
                    written,
                )?;
                written = written
                    .checked_add(count)
                    .ok_or(HfTokenizerError::SizeOverflow)?;
            }
            if let Some(detached_start) = detached_whitespace_start {
                let count = self.encode_bpe_bytes(
                    &scratch.normalized[detached_start..matched.end()],
                    &mut scratch.nodes,
                    &mut scratch.heap,
                    output,
                    written,
                )?;
                written = written
                    .checked_add(count)
                    .ok_or(HfTokenizerError::SizeOverflow)?;
            }
            previous_end = matched.end();
        }
        if previous_end != normalized.len() {
            return Err(HfTokenizerError::PretokenizerGap);
        }
        Ok(written - output_offset)
    }

    fn encode_bpe_bytes(
        &self,
        input: &[u8],
        nodes: &mut Vec<Node>,
        heap: &mut BinaryHeap<Reverse<MergeCandidate>>,
        output: &mut [u32],
        output_offset: usize,
    ) -> Result<usize, HfTokenizerError> {
        if input.len() > nodes.capacity() || heap.capacity() < input.len().saturating_mul(2) {
            return Err(HfTokenizerError::ScratchTooSmall);
        }
        nodes.clear();
        heap.clear();
        for (index, byte) in input.iter().copied().enumerate() {
            let node_index = u32::try_from(index).map_err(|_| HfTokenizerError::SizeOverflow)?;
            nodes.push(Node {
                token_id: self.base_ids[usize::from(byte)],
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
            self.queue_pair(nodes, heap, index as u32, (index + 1) as u32)?;
        }

        while let Some(Reverse(candidate)) = heap.pop() {
            let Some(left) = nodes.get(candidate.left as usize).copied() else {
                continue;
            };
            let right_index = left.next;
            if right_index == INVALID_NODE {
                continue;
            }
            let Some(right) = nodes.get(right_index as usize).copied() else {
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
                let node = &mut nodes[candidate.left as usize];
                node.token_id = rule.result_id;
                node.next = next;
                node.generation = node.generation.wrapping_add(1);
            }
            {
                let node = &mut nodes[right_index as usize];
                node.token_id = INVALID_NODE;
                node.generation = node.generation.wrapping_add(1);
            }
            if next != INVALID_NODE {
                nodes[next as usize].previous = candidate.left;
            }
            if previous != INVALID_NODE {
                self.queue_pair(nodes, heap, previous, candidate.left)?;
            }
            if next != INVALID_NODE {
                self.queue_pair(nodes, heap, candidate.left, next)?;
            }
        }

        let mut count = 0_usize;
        let mut current = if input.is_empty() { INVALID_NODE } else { 0 };
        while current != INVALID_NODE {
            let node = nodes
                .get(current as usize)
                .ok_or(HfTokenizerError::ScratchTooSmall)?;
            let target = output_offset
                .checked_add(count)
                .ok_or(HfTokenizerError::SizeOverflow)?;
            if target >= output.len() {
                return Err(HfTokenizerError::OutputTooSmall);
            }
            output[target] = node.token_id;
            count += 1;
            current = node.next;
        }
        Ok(count)
    }

    fn queue_pair(
        &self,
        nodes: &mut [Node],
        heap: &mut BinaryHeap<Reverse<MergeCandidate>>,
        left_index: u32,
        right_index: u32,
    ) -> Result<(), HfTokenizerError> {
        let left = *nodes
            .get(left_index as usize)
            .ok_or(HfTokenizerError::ScratchTooSmall)?;
        let right = *nodes
            .get(right_index as usize)
            .ok_or(HfTokenizerError::ScratchTooSmall)?;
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
        if heap.len() >= heap.capacity() {
            return Err(HfTokenizerError::ScratchTooSmall);
        }
        heap.push(Reverse(MergeCandidate {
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
                        result_id: read_u32(self.merge_records, offset + 8),
                    })
                }
            }
        }
        None
    }

    /// Decode token IDs to the raw UTF-8 byte stream.
    pub fn decode_into(
        &self,
        token_ids: &[u32],
        output: &mut [u8],
    ) -> Result<usize, HfTokenizerError> {
        let mut required = 0_usize;
        for id in token_ids {
            let bytes = self
                .vocab
                .token_bytes(*id)
                .ok_or(HfTokenizerError::UnknownTokenId)?;
            required = required
                .checked_add(bytes.len())
                .ok_or(HfTokenizerError::SizeOverflow)?;
        }
        if output.len() < required {
            return Err(HfTokenizerError::OutputTooSmall);
        }
        let mut offset = 0_usize;
        for id in token_ids {
            let bytes = self
                .vocab
                .token_bytes(*id)
                .ok_or(HfTokenizerError::UnknownTokenId)?;
            let end = offset + bytes.len();
            output[offset..end].copy_from_slice(bytes);
            offset = end;
        }
        Ok(required)
    }
}

/// Caller-owned scratch for NFC normalization and segmented BPE.
pub struct HfBpeScratch {
    nodes: Vec<Node>,
    heap: BinaryHeap<Reverse<MergeCandidate>>,
    normalized: Vec<u8>,
    maximum_input_bytes: usize,
}

impl HfBpeScratch {
    /// Reserve buffers before inference; encode_into performs no growth.
    pub fn new(maximum_input_bytes: usize) -> Result<Self, HfTokenizerError> {
        if maximum_input_bytes >= u32::MAX as usize {
            return Err(HfTokenizerError::SizeOverflow);
        }
        let node_capacity = maximum_input_bytes
            .checked_mul(4)
            .ok_or(HfTokenizerError::SizeOverflow)?;
        let heap_capacity = node_capacity
            .checked_mul(2)
            .ok_or(HfTokenizerError::SizeOverflow)?;
        let mut nodes = Vec::new();
        nodes
            .try_reserve_exact(node_capacity)
            .map_err(|_| HfTokenizerError::AllocationFailed)?;
        let mut heap = BinaryHeap::new();
        heap.try_reserve_exact(heap_capacity)
            .map_err(|_| HfTokenizerError::AllocationFailed)?;
        let mut normalized = Vec::new();
        normalized
            .try_reserve_exact(node_capacity)
            .map_err(|_| HfTokenizerError::AllocationFailed)?;
        Ok(Self {
            nodes,
            heap,
            normalized,
            maximum_input_bytes,
        })
    }

    pub fn capacity(&self) -> usize {
        self.maximum_input_bytes
    }

    pub fn maximum_output_tokens(&self) -> usize {
        self.nodes.capacity()
    }
}

fn optional_id(value: u32) -> Option<u32> {
    (value != u32::MAX).then_some(value)
}
fn utf8_width(first: u8) -> usize {
    match first {
        0x00..=0x7f => 1,
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => 1,
    }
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
fn push_u16(bytes: &mut Vec<u8>, value: u16) {
    bytes.extend_from_slice(&value.to_le_bytes());
}
fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn byte_level_vocab() -> Vec<Option<Vec<u8>>> {
        (0_u16..256).map(|byte| Some(vec![byte as u8])).collect()
    }

    #[test]
    fn serializer_roundtrips_preserved_ids_added_tokens_and_reserved_slots() {
        let mut vocab = byte_level_vocab();
        vocab.push(Some(b"hi".to_vec())); // merge result 256
        vocab.push(Some(b"<|im_end|>".to_vec())); // added token 257
        vocab.push(None); // reserved model-vocab ID 258
        let data = HfBpeData {
            vocab,
            merges: vec![(u32::from(b'h'), u32::from(b'i'), 256)],
            added_tokens: vec![HfAddedTokenData {
                token_id: 257,
                kind: Some(SpecialTokenKind::ImEnd),
                special: true,
            }],
            bos_token_id: None,
            eos_token_id: Some(257),
            pad_token_id: Some(0),
        };
        let (otk, otv) = data.serialize().expect("serialize v2");
        let tokenizer = HfByteBpeTokenizer::parse(&otk, &otv).expect("parse v2");
        assert_eq!(tokenizer.vocab_size(), 259);
        assert_eq!(tokenizer.special_token_id(SpecialTokenKind::Eos), Some(257));
        assert_eq!(
            tokenizer.special_token_id(SpecialTokenKind::ImEnd),
            Some(257)
        );
        assert_eq!(tokenizer.special_token_id(SpecialTokenKind::Pad), Some(0));
        assert_eq!(tokenizer.token_bytes(258), None);

        let mut scratch = HfBpeScratch::new(64).expect("scratch");
        let mut ids = [0_u32; 256];
        let count = tokenizer
            .encode_into("hi<|im_end|>", &mut scratch, &mut ids)
            .expect("encode");
        assert_eq!(&ids[..count], &[256, 257]);

        let mut decoded = [0_u8; 64];
        let length = tokenizer
            .decode_into(&ids[..count], &mut decoded)
            .expect("decode");
        assert_eq!(&decoded[..length], b"hi<|im_end|>");
        assert_eq!(
            tokenizer.decode_into(&[258], &mut decoded),
            Err(HfTokenizerError::UnknownTokenId)
        );
    }

    #[test]
    fn normalizes_nfc_and_applies_bpe_only_inside_pretokenized_segments() {
        let mut vocab = byte_level_vocab();
        vocab.push(Some(b"ab".to_vec()));
        vocab.push(Some(b"ab ".to_vec()));
        let data = HfBpeData {
            vocab,
            merges: vec![
                (u32::from(b'a'), u32::from(b'b'), 256),
                (256, u32::from(b' '), 257),
            ],
            added_tokens: Vec::new(),
            bos_token_id: None,
            eos_token_id: None,
            pad_token_id: None,
        };
        let (otk, otv) = data.serialize().expect("serialize");
        let tokenizer = HfByteBpeTokenizer::parse(&otk, &otv).expect("parse");
        let mut scratch = HfBpeScratch::new(64).expect("scratch");
        let mut ids = [0_u32; 256];
        let count = tokenizer
            .encode_into("ab ab", &mut scratch, &mut ids)
            .expect("encode");
        // Word pieces and whitespace are separate pretokenizer segments; merges do not cross segments.
        assert_eq!(&ids[..count], &[256, u32::from(b' '), 256]);

        let decomposed = "e\u{301}";
        let count = tokenizer
            .encode_into(decomposed, &mut scratch, &mut ids)
            .expect("NFC encode");
        assert_eq!(count, 2);
        assert_eq!(&ids[..count], &[u32::from(0xc3_u8), u32::from(0xa9_u8)]);
        let mut decoded = [0_u8; 16];
        let length = tokenizer
            .decode_into(&ids[..count], &mut decoded)
            .expect("decode");
        assert_eq!(std::str::from_utf8(&decoded[..length]), Ok("é"));
    }

    #[test]
    fn keeps_complete_bytelevel_whitespace_runs_before_text_and_at_end() {
        let mut vocab = byte_level_vocab();
        vocab.push(Some(b" x".to_vec()));
        vocab.push(Some(b"  ".to_vec()));
        let data = HfBpeData {
            vocab,
            merges: vec![
                (u32::from(b' '), u32::from(b'x'), 256),
                (u32::from(b' '), u32::from(b' '), 257),
            ],
            added_tokens: Vec::new(),
            bos_token_id: None,
            eos_token_id: None,
            pad_token_id: None,
        };
        let (otk, otv) = data.serialize().expect("serialize");
        let tokenizer = HfByteBpeTokenizer::parse(&otk, &otv).expect("parse");
        let mut scratch = HfBpeScratch::new(32).expect("scratch");
        let mut ids = [0_u32; 16];

        let count = tokenizer
            .encode_into("  x", &mut scratch, &mut ids)
            .expect("encode spaces before non-space");
        assert_eq!(&ids[..count], &[u32::from(b' '), 256]);

        let count = tokenizer
            .encode_into("  ", &mut scratch, &mut ids)
            .expect("encode trailing spaces");
        assert_eq!(&ids[..count], &[257]);
    }

    #[test]
    fn keeps_the_final_space_separate_before_qwen_digit_segments() {
        let mut vocab = byte_level_vocab();
        vocab.push(Some(b"  ".to_vec()));
        let data = HfBpeData {
            vocab,
            merges: vec![(u32::from(b' '), u32::from(b' '), 256)],
            added_tokens: Vec::new(),
            bos_token_id: None,
            eos_token_id: None,
            pad_token_id: None,
        };
        let (otk, otv) = data.serialize().expect("serialize");
        let tokenizer = HfByteBpeTokenizer::parse(&otk, &otv).expect("parse");
        let mut scratch = HfBpeScratch::new(32).expect("scratch");
        let mut ids = [0_u32; 16];

        let count = tokenizer
            .encode_into(" 1", &mut scratch, &mut ids)
            .expect("encode two spaces before a number");
        assert_eq!(&ids[..count], &[u32::from(b' '), u32::from(b' '), u32::from(b'1')]);

        let count = tokenizer
            .encode_into("   1", &mut scratch, &mut ids)
            .expect("encode three spaces before a number");
        assert_eq!(&ids[..count], &[256, u32::from(b' '), u32::from(b'1')]);
    }

    #[test]
    fn rejects_duplicate_added_ids_wrong_byte_map_and_unknown_flags() {
        let mut vocab = byte_level_vocab();
        vocab.push(Some(b"<|end|>".to_vec()));
        let mut data = HfBpeData {
            vocab,
            merges: Vec::new(),
            added_tokens: vec![HfAddedTokenData {
                token_id: 256,
                kind: None,
                special: false,
            }],
            bos_token_id: None,
            eos_token_id: None,
            pad_token_id: None,
        };
        let (mut otk, otv) = data.serialize().expect("serialize");
        let added_offset = TOKENIZER_HEADER_LEN;
        otk[added_offset..added_offset + 4].copy_from_slice(&257_u32.to_le_bytes());
        assert!(matches!(
            HfByteBpeTokenizer::parse(&otk, &otv),
            Err(HfTokenizerError::InvalidAddedToken)
        ));

        data.vocab[1] = Some(vec![0]);
        assert_eq!(data.serialize(), Err(HfTokenizerError::InvalidBaseByteMap));
    }
}
