use std::hint::black_box;
use std::time::Instant;

use orion_tokenizer::{
    train_byte_bpe, BpeScratch, BpeTrainingConfig, ByteBpeTokenizer, SpecialTokenKind,
};

const ITERATIONS: usize = 2_000;

fn main() {
    let corpus = [
        "ORION es una inteligencia artificial local, ligera y de código verificable. ",
        "El motor procesa español, símbolos, matemáticas, ciencia y programación. ",
        "La inferencia no depende de servicios remotos ni de APIs de pago. ",
        "La memoria se mide con presupuestos claros y buffers reutilizables. ",
    ];
    let trained = train_byte_bpe(
        &corpus,
        BpeTrainingConfig {
            vocabulary_size: 1_024,
            min_frequency: 2,
        },
        &[SpecialTokenKind::Bos, SpecialTokenKind::Eos],
    )
    .expect("train benchmark tokenizer");
    let (otk, otv) = trained.serialize().expect("serialize benchmark tokenizer");
    let tokenizer = ByteBpeTokenizer::parse(&otk, &otv).expect("parse benchmark tokenizer");

    let input = "ORION funciona offline. Español, acentos, ¡sí! Ciencia, código Rust, matrices ternarias, memoria de 2 GiB, números 12345 y emoji 🦆. ".repeat(8);
    let mut scratch = BpeScratch::new(input.len()).expect("scratch");
    let mut output = vec![0_u32; input.len()];

    let start = Instant::now();
    let mut token_count = 0_usize;
    for _ in 0..ITERATIONS {
        token_count = tokenizer
            .encode_into(black_box(&input), &mut scratch, &mut output)
            .expect("encode benchmark input");
        black_box(&output[..token_count]);
    }
    let elapsed = start.elapsed();
    let processed_bytes = input.len().saturating_mul(ITERATIONS);
    let bytes_per_second = processed_bytes as f64 / elapsed.as_secs_f64();
    let tokens_per_second = token_count.saturating_mul(ITERATIONS) as f64 / elapsed.as_secs_f64();
    let tokens_per_byte = token_count as f64 / input.len() as f64;

    println!("Tokenizer: byte-BPE v1");
    println!("Vocab size: {}", tokenizer.vocab_size());
    println!("Merges: {}", tokenizer.merge_count());
    println!("Input bytes: {}", input.len());
    println!("Output tokens: {}", token_count);
    println!("Tokens per byte: {:.4}", tokens_per_byte);
    println!("Iterations: {ITERATIONS}");
    println!("Encode throughput: {:.0} bytes/s", bytes_per_second);
    println!("Token throughput: {:.0} tokens/s", tokens_per_second);
    println!("Elapsed: {:.3?}", elapsed);
}
