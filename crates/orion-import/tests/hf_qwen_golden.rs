//! Golden interoperability test against the official Hugging Face Tokenizers runtime.
//!
//! CI downloads a pinned public Qwen2.5 tokenizer and generates expected IDs
//! with the reference Python package. Local runs skip this network-backed
//! integration test unless both environment variables are present.

use std::env;
use std::fs;

use orion_import::{import_huggingface_tokenizer_json, HfTokenizerImportOptions};
use orion_tokenizer::{SpecialTokenKind, Tokenizer};

const MODEL_VOCAB_SIZE: u32 = 151_936;
const BOS_TOKEN_ID: u32 = 151_643;
const EOS_TOKEN_ID: u32 = 151_645;
const PAD_TOKEN_ID: u32 = 151_643;

#[derive(Debug, serde::Deserialize)]
struct GoldenFile {
    tokenizer_revision: String,
    reference_library: String,
    cases: Vec<GoldenCase>,
}

#[derive(Debug, serde::Deserialize)]
struct GoldenCase {
    text: String,
    normalized: String,
    ids: Vec<u32>,
}

#[test]
fn qwen_bytelevel_bpe_matches_huggingface_reference_ids() {
    let Some(tokenizer_path) = env::var_os("ORION_QWEN_TOKENIZER_JSON") else {
        eprintln!("Qwen golden test skipped: ORION_QWEN_TOKENIZER_JSON is not set");
        return;
    };
    let Some(golden_path) = env::var_os("ORION_QWEN_GOLDEN_JSON") else {
        eprintln!("Qwen golden test skipped: ORION_QWEN_GOLDEN_JSON is not set");
        return;
    };

    let tokenizer_json = fs::read(tokenizer_path).expect("read pinned Qwen tokenizer.json");
    let golden_bytes = fs::read(golden_path).expect("read Hugging Face golden ID file");
    let golden: GoldenFile =
        serde_json::from_slice(&golden_bytes).expect("parse Hugging Face golden ID file");

    assert_eq!(
        golden.tokenizer_revision,
        "7ae557604adf67be50417f59c2c2f167def9a775"
    );
    assert_eq!(golden.reference_library, "tokenizers");
    assert!(
        golden.cases.len() >= 7,
        "golden corpus must cover multiple scripts and boundaries"
    );

    let (otk, otv) = import_huggingface_tokenizer_json(
        &tokenizer_json,
        HfTokenizerImportOptions {
            model_vocab_size: MODEL_VOCAB_SIZE,
            bos_token_id: Some(BOS_TOKEN_ID),
            eos_token_id: Some(EOS_TOKEN_ID),
            pad_token_id: Some(PAD_TOKEN_ID),
        },
    )
    .expect("import pinned Qwen tokenizer profile");

    let tokenizer = Tokenizer::parse(&otk, &otv).expect("parse generated OTK/OTV v2");
    assert_eq!(tokenizer.vocab_size(), MODEL_VOCAB_SIZE);
    assert_eq!(
        tokenizer.special_token_id(SpecialTokenKind::Bos),
        Some(BOS_TOKEN_ID)
    );
    assert_eq!(
        tokenizer.special_token_id(SpecialTokenKind::Pad),
        Some(PAD_TOKEN_ID)
    );
    assert_eq!(
        tokenizer.special_token_id(SpecialTokenKind::Eos),
        Some(EOS_TOKEN_ID)
    );
    assert_eq!(
        tokenizer.special_token_id(SpecialTokenKind::ImStart),
        Some(151_644)
    );
    assert_eq!(
        tokenizer.special_token_id(SpecialTokenKind::ImEnd),
        Some(EOS_TOKEN_ID)
    );

    for (case_index, case) in golden.cases.iter().enumerate() {
        let mut scratch = tokenizer
            .new_scratch(case.text.len().max(1))
            .expect("allocate tokenizer scratch");
        let mut actual_ids = vec![0_u32; case.text.len()];
        let actual_count = tokenizer
            .encode_into(&case.text, &mut scratch, &mut actual_ids)
            .unwrap_or_else(|error| panic!("encode case {case_index}: {error}"));
        actual_ids.truncate(actual_count);

        assert_eq!(
            actual_ids, case.ids,
            "token IDs differ from Hugging Face for case {case_index}: {:?}",
            case.text
        );

        let mut decoded = vec![0_u8; case.normalized.len()];
        let decoded_count = tokenizer
            .decode_into(&actual_ids, &mut decoded)
            .unwrap_or_else(|error| panic!("decode case {case_index}: {error}"));
        decoded.truncate(decoded_count);
        assert_eq!(
            decoded,
            case.normalized.as_bytes(),
            "decode differs from NFC-normalized input for case {case_index}"
        );
    }
}
