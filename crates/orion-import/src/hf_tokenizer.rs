//! Strict offline converter for Hugging Face tokenizer.json ByteLevel BPE.
#![forbid(unsafe_code)]

use core::fmt;
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Number, Value};
use std::collections::{BTreeMap, HashMap};

use orion_tokenizer::{
    HfAddedTokenData, HfBpeData, HfTokenizerError, SpecialTokenKind,
    HF_BYTELEVEL_PRETOKENIZER_REGEX,
};

const MAX_TOKENIZER_JSON_BYTES: usize = 64 * 1024 * 1024;

/// Model-level vocabulary settings that tokenizer.json alone does not declare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HfTokenizerImportOptions {
    /// Exact output vocabulary size expected by the model config (may include reserved slots).
    pub model_vocab_size: u32,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
}

/// Validation errors for importing a tokenizer.json.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HfTokenizerImportError {
    InvalidJson,
    DuplicateJsonKey,
    UnsupportedJsonVersion,
    UnsupportedNormalizer,
    UnsupportedPreTokenizer,
    UnsupportedPostProcessor,
    UnsupportedDecoder,
    UnsupportedModel,
    InvalidVocabulary,
    InvalidByteAlphabet,
    InvalidMerge,
    InvalidAddedToken,
    InvalidTokenId,
    InvalidSpecialTokenId,
    InvalidVocabularySize,
    AllocationFailed,
    InputTooLarge,
    Tokenizer(HfTokenizerError),
}

impl fmt::Display for HfTokenizerImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for HfTokenizerImportError {}

impl From<HfTokenizerError> for HfTokenizerImportError {
    fn from(error: HfTokenizerError) -> Self {
        Self::Tokenizer(error)
    }
}

/// JSON tree that rejects duplicate keys at every nesting level.
struct StrictJsonValue(Value);

impl<'de> Deserialize<'de> for StrictJsonValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct StrictVisitor;

        impl<'de> Visitor<'de> for StrictVisitor {
            type Value = StrictJsonValue;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON value with unique object keys")
            }

            fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Bool(value)))
            }
            fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Number(Number::from(value))))
            }
            fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Number(Number::from(value))))
            }
            fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Number::from_f64(value)
                    .map(Value::Number)
                    .map(StrictJsonValue)
                    .ok_or_else(|| E::custom("non-finite JSON number"))
            }
            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::String(value.to_owned())))
            }
            fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::String(value)))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Null))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Null))
            }
            fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut values = Vec::new();
                while let Some(value) = sequence.next_element::<StrictJsonValue>()? {
                    values.push(value.0);
                }
                Ok(StrictJsonValue(Value::Array(values)))
            }
            fn visit_map<A>(self, mut object: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut values = Map::new();
                while let Some((key, value)) = object.next_entry::<String, StrictJsonValue>()? {
                    if values.contains_key(&key) {
                        return Err(serde::de::Error::custom("duplicate JSON object key"));
                    }
                    values.insert(key, value.0);
                }
                Ok(StrictJsonValue(Value::Object(values)))
            }
        }

        deserializer.deserialize_any(StrictVisitor)
    }
}

fn object(value: &Value) -> Result<&Map<String, Value>, HfTokenizerImportError> {
    value.as_object().ok_or(HfTokenizerImportError::InvalidJson)
}
fn required<'a>(value: &'a Value, key: &str) -> Result<&'a Value, HfTokenizerImportError> {
    object(value)?
        .get(key)
        .ok_or(HfTokenizerImportError::InvalidJson)
}
fn string(value: &Value) -> Result<&str, HfTokenizerImportError> {
    value.as_str().ok_or(HfTokenizerImportError::InvalidJson)
}
fn bool_value(value: &Value) -> Result<bool, HfTokenizerImportError> {
    value.as_bool().ok_or(HfTokenizerImportError::InvalidJson)
}
fn number_u32(value: &Value) -> Result<u32, HfTokenizerImportError> {
    u32::try_from(value.as_u64().ok_or(HfTokenizerImportError::InvalidJson)?)
        .map_err(|_| HfTokenizerImportError::InvalidTokenId)
}
fn check_bytelevel_node(
    value: &Value,
    unsupported: HfTokenizerImportError,
) -> Result<(), HfTokenizerImportError> {
    if string(required(value, "type")?)? != "ByteLevel"
        || bool_value(required(value, "add_prefix_space")?)?
        || bool_value(required(value, "trim_offsets")?)?
        || bool_value(required(value, "use_regex")?)?
    {
        return Err(unsupported);
    }
    Ok(())
}

/// Convert tokenizer.json to ORION OTK/OTV v2.
///
/// This intentionally supports one strict profile: NFC, the Qwen/GPT2 Unicode
/// split regex followed by ByteLevel, ByteLevel post-processing/decoding, and
/// BPE without dropout, unknown fallback, prefix or suffix rewriting.
///
/// The supplied model vocabulary size preserves trailing reserved IDs that
/// tokenizer.json may not list. BOS/EOS/PAD IDs are taken from the model config,
/// not guessed from the tokenizer's textual spellings.
pub fn import_huggingface_tokenizer_json(
    json: &[u8],
    options: HfTokenizerImportOptions,
) -> Result<(Vec<u8>, Vec<u8>), HfTokenizerImportError> {
    if json.len() > MAX_TOKENIZER_JSON_BYTES {
        return Err(HfTokenizerImportError::InputTooLarge);
    }
    let root: StrictJsonValue = serde_json::from_slice(json).map_err(|error| {
        if error.to_string().contains("duplicate JSON object key") {
            HfTokenizerImportError::DuplicateJsonKey
        } else {
            HfTokenizerImportError::InvalidJson
        }
    })?;
    let root = root.0;
    if string(required(&root, "version")?)? != "1.0" {
        return Err(HfTokenizerImportError::UnsupportedJsonVersion);
    }
    if object(&root)?
        .get("truncation")
        .is_some_and(|value| !value.is_null())
        || object(&root)?
            .get("padding")
            .is_some_and(|value| !value.is_null())
    {
        return Err(HfTokenizerImportError::UnsupportedModel);
    }

    let normalizer = required(&root, "normalizer")?;
    if string(required(normalizer, "type")?)? != "NFC" {
        return Err(HfTokenizerImportError::UnsupportedNormalizer);
    }

    let pretokenizer = required(&root, "pre_tokenizer")?;
    if string(required(pretokenizer, "type")?)? != "Sequence" {
        return Err(HfTokenizerImportError::UnsupportedPreTokenizer);
    }
    let pretokenizers = required(pretokenizer, "pretokenizers")?
        .as_array()
        .ok_or(HfTokenizerImportError::UnsupportedPreTokenizer)?;
    if pretokenizers.len() != 2 {
        return Err(HfTokenizerImportError::UnsupportedPreTokenizer);
    }
    let split = &pretokenizers[0];
    if string(required(split, "type")?)? != "Split"
        || string(required(split, "behavior")?)? != "Isolated"
        || bool_value(required(split, "invert")?)?
        || string(required(required(split, "pattern")?, "Regex")?)?
            != HF_BYTELEVEL_PRETOKENIZER_REGEX
    {
        return Err(HfTokenizerImportError::UnsupportedPreTokenizer);
    }
    check_bytelevel_node(
        &pretokenizers[1],
        HfTokenizerImportError::UnsupportedPreTokenizer,
    )?;
    check_bytelevel_node(
        required(&root, "post_processor")?,
        HfTokenizerImportError::UnsupportedPostProcessor,
    )?;
    check_bytelevel_node(
        required(&root, "decoder")?,
        HfTokenizerImportError::UnsupportedDecoder,
    )?;

    let model = required(&root, "model")?;
    if string(required(model, "type")?)? != "BPE"
        || !required(model, "dropout")?.is_null()
        || !required(model, "unk_token")?.is_null()
        || !string(required(model, "continuing_subword_prefix")?)?.is_empty()
        || !string(required(model, "end_of_word_suffix")?)?.is_empty()
        || bool_value(required(model, "fuse_unk")?)?
        || bool_value(required(model, "byte_fallback")?)?
    {
        return Err(HfTokenizerImportError::UnsupportedModel);
    }

    let vocabulary = required(model, "vocab")?;
    let vocabulary_object = object(vocabulary)?;
    if vocabulary_object.len() < 256 {
        return Err(HfTokenizerImportError::InvalidVocabulary);
    }
    let model_vocab_size = options.model_vocab_size;
    if !(256..=1_000_000).contains(&model_vocab_size) {
        return Err(HfTokenizerImportError::InvalidVocabularySize);
    }

    let byte_decoder = gpt2_byte_decoder()?;
    let mut id_to_piece: BTreeMap<u32, &str> = BTreeMap::new();
    let mut piece_to_id: HashMap<&str, u32> = HashMap::new();
    piece_to_id
        .try_reserve(vocabulary_object.len())
        .map_err(|_| HfTokenizerImportError::AllocationFailed)?;

    let mut pieces = Vec::new();
    pieces
        .try_reserve_exact(vocabulary_object.len())
        .map_err(|_| HfTokenizerImportError::AllocationFailed)?;
    for (piece, id_value) in vocabulary_object {
        let id = number_u32(id_value)?;
        if id >= model_vocab_size
            || piece_to_id.insert(piece.as_str(), id).is_some()
            || id_to_piece.insert(id, piece.as_str()).is_some()
        {
            return Err(HfTokenizerImportError::InvalidTokenId);
        }
        pieces.push((id, piece.as_str()));
    }
    pieces.sort_by_key(|(id, _)| *id);

    // The BPE vocabulary must cover every base/merge ID contiguously, starting at 0.
    let bpe_count = u32::try_from(vocabulary_object.len())
        .map_err(|_| HfTokenizerImportError::InvalidVocabulary)?;
    if bpe_count < 256 || bpe_count > model_vocab_size {
        return Err(HfTokenizerImportError::InvalidVocabulary);
    }
    for expected in 0..bpe_count {
        if !id_to_piece.contains_key(&expected) {
            return Err(HfTokenizerImportError::InvalidVocabulary);
        }
    }
    let mut vocab = Vec::new();
    vocab
        .try_reserve_exact(model_vocab_size as usize)
        .map_err(|_| HfTokenizerImportError::AllocationFailed)?;
    vocab.resize_with(model_vocab_size as usize, || None);

    let mut piece_bytes = HashMap::new();
    piece_bytes
        .try_reserve(vocabulary_object.len())
        .map_err(|_| HfTokenizerImportError::AllocationFailed)?;
    for (id, piece) in &pieces {
        let bytes = decode_bytelevel_piece(piece, &byte_decoder)?;
        if bytes.is_empty() {
            return Err(HfTokenizerImportError::InvalidVocabulary);
        }
        vocab[*id as usize] = Some(bytes.clone());
        piece_bytes.insert(*piece, bytes);
    }

    let merge_values = required(model, "merges")?
        .as_array()
        .ok_or(HfTokenizerImportError::InvalidMerge)?;
    if merge_values.len() != vocabulary_object.len().saturating_sub(256) {
        return Err(HfTokenizerImportError::InvalidMerge);
    }
    let mut merges = Vec::new();
    merges
        .try_reserve_exact(merge_values.len())
        .map_err(|_| HfTokenizerImportError::AllocationFailed)?;
    for (rank, value) in merge_values.iter().enumerate() {
        let merge = string(value)?;
        let (left_piece, right_piece) = merge
            .split_once(' ')
            .ok_or(HfTokenizerImportError::InvalidMerge)?;
        if left_piece.is_empty() || right_piece.is_empty() || right_piece.contains(' ') {
            return Err(HfTokenizerImportError::InvalidMerge);
        }
        let left = *piece_to_id
            .get(left_piece)
            .ok_or(HfTokenizerImportError::InvalidMerge)?;
        let right = *piece_to_id
            .get(right_piece)
            .ok_or(HfTokenizerImportError::InvalidMerge)?;
        let combined = format!("{left_piece}{right_piece}");
        let result = *piece_to_id
            .get(combined.as_str())
            .ok_or(HfTokenizerImportError::InvalidMerge)?;
        let expected_id = 256_u32
            .checked_add(u32::try_from(rank).map_err(|_| HfTokenizerImportError::InvalidMerge)?)
            .ok_or(HfTokenizerImportError::InvalidMerge)?;
        if result != expected_id {
            return Err(HfTokenizerImportError::InvalidMerge);
        }
        let left_bytes = piece_bytes
            .get(left_piece)
            .ok_or(HfTokenizerImportError::InvalidMerge)?;
        let right_bytes = piece_bytes
            .get(right_piece)
            .ok_or(HfTokenizerImportError::InvalidMerge)?;
        let result_bytes = piece_bytes
            .get(combined.as_str())
            .ok_or(HfTokenizerImportError::InvalidMerge)?;
        if result_bytes.len() != left_bytes.len() + right_bytes.len()
            || !result_bytes.starts_with(left_bytes)
            || result_bytes.get(left_bytes.len()..) != Some(right_bytes.as_slice())
        {
            return Err(HfTokenizerImportError::InvalidMerge);
        }
        merges.push((left, right, result));
    }

    let added_values = required(&root, "added_tokens")?
        .as_array()
        .ok_or(HfTokenizerImportError::InvalidAddedToken)?;
    let mut added_tokens = Vec::new();
    added_tokens
        .try_reserve_exact(added_values.len())
        .map_err(|_| HfTokenizerImportError::AllocationFailed)?;
    let mut seen_added_ids = HashMap::new();
    let mut seen_added_spellings = HashMap::new();
    for value in added_values {
        let content = string(required(value, "content")?)?;
        let id = number_u32(required(value, "id")?)?;
        if id < bpe_count
            || id >= model_vocab_size
            || seen_added_ids.insert(id, ()).is_some()
            || seen_added_spellings.insert(content, ()).is_some()
            || bool_value(required(value, "single_word")?)?
            || bool_value(required(value, "lstrip")?)?
            || bool_value(required(value, "rstrip")?)?
            || bool_value(required(value, "normalized")?)?
        {
            return Err(HfTokenizerImportError::InvalidAddedToken);
        }
        let special = bool_value(required(value, "special")?)?;
        let kind = if special {
            canonical_special_kind(content)
        } else {
            None
        };
        vocab[id as usize] = Some(content.as_bytes().to_vec());
        added_tokens.push(HfAddedTokenData {
            token_id: id,
            kind,
            special,
        });
    }

    for id in [
        options.bos_token_id,
        options.eos_token_id,
        options.pad_token_id,
    ]
    .into_iter()
    .flatten()
    {
        if id >= model_vocab_size || vocab[id as usize].is_none() {
            return Err(HfTokenizerImportError::InvalidSpecialTokenId);
        }
    }

    let data = HfBpeData {
        vocab,
        merges,
        added_tokens,
        bos_token_id: options.bos_token_id,
        eos_token_id: options.eos_token_id,
        pad_token_id: options.pad_token_id,
    };
    data.serialize().map_err(HfTokenizerImportError::Tokenizer)
}

fn canonical_special_kind(content: &str) -> Option<SpecialTokenKind> {
    match content {
        "<|bos|>" => Some(SpecialTokenKind::Bos),
        "<|eos|>" => Some(SpecialTokenKind::Eos),
        "<|pad|>" => Some(SpecialTokenKind::Pad),
        "<|unk|>" => Some(SpecialTokenKind::Unknown),
        "<|user|>" => Some(SpecialTokenKind::User),
        "<|assistant|>" => Some(SpecialTokenKind::Assistant),
        "<|system|>" => Some(SpecialTokenKind::System),
        "<|tool|>" => Some(SpecialTokenKind::Tool),
        "<|im_start|>" => Some(SpecialTokenKind::ImStart),
        "<|im_sep|>" => Some(SpecialTokenKind::ImSep),
        "<|im_end|>" => Some(SpecialTokenKind::ImEnd),
        "<|tool_call|>" => Some(SpecialTokenKind::ToolCall),
        "<|tool_result|>" => Some(SpecialTokenKind::ToolResult),
        _ => None,
    }
}

fn decode_bytelevel_piece(
    piece: &str,
    decoder: &HashMap<char, u8>,
) -> Result<Vec<u8>, HfTokenizerImportError> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve(piece.len())
        .map_err(|_| HfTokenizerImportError::AllocationFailed)?;
    for character in piece.chars() {
        bytes.push(
            *decoder
                .get(&character)
                .ok_or(HfTokenizerImportError::InvalidByteAlphabet)?,
        );
    }
    Ok(bytes)
}

fn gpt2_byte_decoder() -> Result<HashMap<char, u8>, HfTokenizerImportError> {
    let mut visible = Vec::<u16>::new();
    for value in 33_u16..=126 {
        visible.push(value);
    }
    for value in 161_u16..=172 {
        visible.push(value);
    }
    for value in 174_u16..=255 {
        visible.push(value);
    }
    let mut codepoints = visible.clone();
    let mut next = 0_u32;
    let mut is_visible = [false; 256];
    for value in &visible {
        is_visible[*value as usize] = true;
    }
    for byte in 0_u16..=255 {
        if !is_visible[byte as usize] {
            codepoints.push(
                u16::try_from(256_u32 + next)
                    .map_err(|_| HfTokenizerImportError::InvalidByteAlphabet)?,
            );
            visible.push(byte);
            next += 1;
        }
    }
    if visible.len() != 256 || codepoints.len() != 256 {
        return Err(HfTokenizerImportError::InvalidByteAlphabet);
    }
    let mut reverse = HashMap::new();
    reverse
        .try_reserve(256)
        .map_err(|_| HfTokenizerImportError::AllocationFailed)?;
    for (byte, codepoint) in visible.into_iter().zip(codepoints) {
        let character = char::from_u32(u32::from(codepoint))
            .ok_or(HfTokenizerImportError::InvalidByteAlphabet)?;
        reverse.insert(
            character,
            u8::try_from(byte).map_err(|_| HfTokenizerImportError::InvalidByteAlphabet)?,
        );
    }
    Ok(reverse)
}

#[cfg(test)]
mod tests {
    use super::*;
    use orion_tokenizer::{HfBpeScratch, HfByteBpeTokenizer};

    fn tiny_tokenizer_json() -> Vec<u8> {
        let decoder = gpt2_byte_decoder().expect("byte alphabet");
        let base = (0_u16..=255)
            .map(|byte| {
                let character = decoder
                    .iter()
                    .find_map(|(character, value)| (*value == byte as u8).then_some(*character))
                    .expect("byte exists");
                (character.to_string(), byte as u32)
            })
            .collect::<Vec<_>>();
        let mut vocab = serde_json::Map::new();
        for (piece, id) in base {
            vocab.insert(piece, Value::from(id));
        }
        vocab.insert("hi".to_owned(), Value::from(256_u32));
        let root = serde_json::json!({
            "version": "1.0",
            "normalizer": {"type":"NFC"},
            "pre_tokenizer": {
                "type":"Sequence",
                "pretokenizers":[
                    {"type":"Split","pattern":{"Regex":HF_BYTELEVEL_PRETOKENIZER_REGEX},"behavior":"Isolated","invert":false},
                    {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}
                ]
            },
            "post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "model":{
                "type":"BPE","dropout":null,"unk_token":null,
                "continuing_subword_prefix":"","end_of_word_suffix":"",
                "fuse_unk":false,"byte_fallback":false,
                "vocab":vocab,"merges":["h i"]
            },
            "added_tokens":[
                {"id":257,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
            ]
        });
        serde_json::to_vec(&root).expect("json")
    }

    #[test]
    fn imports_bytelevel_vocab_and_added_tokens_without_changing_ids() {
        let json = tiny_tokenizer_json();
        let (otk, otv) = import_huggingface_tokenizer_json(
            &json,
            HfTokenizerImportOptions {
                model_vocab_size: 260,
                bos_token_id: None,
                eos_token_id: Some(257),
                pad_token_id: None,
            },
        )
        .expect("import");
        let tokenizer = HfByteBpeTokenizer::parse(&otk, &otv).expect("v2 parse");
        assert_eq!(tokenizer.vocab_size(), 260);
        assert_eq!(
            tokenizer.special_token_id(SpecialTokenKind::ImEnd),
            Some(257)
        );
        let mut scratch = HfBpeScratch::new(32).expect("scratch");
        let mut output = [0_u32; 32];
        let count = tokenizer
            .encode_into("hi<|im_end|>", &mut scratch, &mut output)
            .expect("encode");
        assert_eq!(&output[..count], &[256, 257]);
    }

    fn tiny_tokenizer_json_with_space_merge() -> Vec<u8> {
        let mut root: Value =
            serde_json::from_slice(&tiny_tokenizer_json()).expect("parse tiny tokenizer fixture");
        let space = gpt2_byte_decoder()
            .expect("byte alphabet")
            .into_iter()
            .find_map(|(character, byte)| (byte == b' ').then_some(character))
            .expect("GPT-2 visible space");
        let space_piece = space.to_string();
        let double_space_piece = format!("{space}{space}");

        let model = root
            .get_mut("model")
            .and_then(Value::as_object_mut)
            .expect("model object");
        model
            .get_mut("vocab")
            .and_then(Value::as_object_mut)
            .expect("vocabulary object")
            .insert(double_space_piece, Value::from(257_u32));
        model
            .get_mut("merges")
            .and_then(Value::as_array_mut)
            .expect("merges array")
            .push(Value::String(format!("{space_piece} {space_piece}")));
        root.get_mut("added_tokens")
            .and_then(Value::as_array_mut)
            .and_then(|tokens| tokens.first_mut())
            .and_then(Value::as_object_mut)
            .expect("added token object")
            .insert("id".to_owned(), Value::from(258_u32));
        serde_json::to_vec(&root).expect("serialize reference fixture")
    }

    #[test]
    fn matches_huggingface_tokenizers_reference_on_bytelevel_unicode_and_whitespace() {
        let json = tiny_tokenizer_json_with_space_merge();
        let reference =
            tokenizers::Tokenizer::from_bytes(&json).expect("load Hugging Face Tokenizers 0.22.1");
        let (otk, otv) = import_huggingface_tokenizer_json(
            &json,
            HfTokenizerImportOptions {
                model_vocab_size: 260,
                bos_token_id: None,
                eos_token_id: Some(258),
                pad_token_id: None,
            },
        )
        .expect("import tokenizer fixture");
        let tokenizer = HfByteBpeTokenizer::parse(&otk, &otv).expect("parse OTK/OTV");
        let mut scratch = HfBpeScratch::new(256).expect("scratch");
        let mut actual = [0_u32; 256];

        for input in [
            " 1",
            "   1",
            "  1  2",
            "hi<|im_end|>",
            "¡Hola, mundo!",
            "cafe\u{301}",
            "नमस्ते 世界 😀",
            "tabs\tand\nnewlines  ",
        ] {
            let expected = reference
                .encode(input, false)
                .expect("reference encode")
                .get_ids()
                .to_vec();
            let count = tokenizer
                .encode_into(input, &mut scratch, &mut actual)
                .expect("ORION encode");
            assert_eq!(
                &actual[..count],
                expected.as_slice(),
                "Hugging Face Tokenizers ID mismatch for {input:?}"
            );
        }
    }

    #[test]
    fn preserves_reserved_vocabulary_ids_and_rejects_duplicates_or_unsupported_pipeline() {
        let json = tiny_tokenizer_json();
        let (otk, otv) = import_huggingface_tokenizer_json(
            &json,
            HfTokenizerImportOptions {
                model_vocab_size: 300,
                bos_token_id: None,
                eos_token_id: Some(257),
                pad_token_id: None,
            },
        )
        .expect("import reserved ids");
        let tokenizer = HfByteBpeTokenizer::parse(&otk, &otv).expect("parse");
        assert_eq!(tokenizer.vocab_size(), 300);
        assert_eq!(tokenizer.token_bytes(299), None);

        let duplicate = br#"{"version":"1.0","version":"1.0"}"#;
        assert_eq!(
            import_huggingface_tokenizer_json(
                duplicate,
                HfTokenizerImportOptions {
                    model_vocab_size: 300,
                    bos_token_id: None,
                    eos_token_id: None,
                    pad_token_id: None
                }
            ),
            Err(HfTokenizerImportError::DuplicateJsonKey)
        );

        let unsupported = String::from_utf8(json)
            .expect("json string")
            .replace("\"NFC\"", "\"Lowercase\"");
        assert_eq!(
            import_huggingface_tokenizer_json(
                unsupported.as_bytes(),
                HfTokenizerImportOptions {
                    model_vocab_size: 260,
                    bos_token_id: None,
                    eos_token_id: None,
                    pad_token_id: None
                }
            ),
            Err(HfTokenizerImportError::UnsupportedNormalizer)
        );
    }
}
