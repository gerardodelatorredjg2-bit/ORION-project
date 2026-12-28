//! Microbenchmark de RoPE y Grouped-Query Attention incremental.
//!
//! Ejecutar con: cargo bench -p orion-runtime --bench attention.
//! Mide primitivas aisladas, no el decoder completo ni tokens/s de inferencia.

use std::hint::black_box;
use std::time::Instant;

use orion_runtime::attention::{
    grouped_query_attention_f32, rope_apply_in_place, AttentionError, GqaConfig,
};

fn main() -> Result<(), AttentionError> {
    const QUERY_HEADS: usize = 8;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 64;
    const CONTEXT: usize = 128;
    const ITERATIONS: usize = 100;

    let mut query: Vec<f32> = (0..QUERY_HEADS * HEAD_DIM)
        .map(|index| (index as f32 % 29.0 - 14.0) * 0.01)
        .collect();
    let base_query = query.clone();
    let keys: Vec<f32> = (0..CONTEXT * KV_HEADS * HEAD_DIM)
        .map(|index| (index as f32 % 31.0 - 15.0) * 0.01)
        .collect();
    let values: Vec<f32> = (0..CONTEXT * KV_HEADS * HEAD_DIM)
        .map(|index| (index as f32 % 37.0 - 18.0) * 0.02)
        .collect();
    let mut scores = vec![0.0_f64; CONTEXT];
    let mut output = vec![0.0_f32; QUERY_HEADS * HEAD_DIM];

    let rope_start = Instant::now();
    for position in 0..ITERATIONS {
        query.copy_from_slice(&base_query);
        rope_apply_in_place(
            black_box(&mut query),
            QUERY_HEADS,
            HEAD_DIM,
            position as u32,
            10_000.0,
        )?;
    }
    let rope_elapsed = rope_start.elapsed();

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        grouped_query_attention_f32(
            black_box(&query),
            black_box(&keys),
            black_box(&values),
            GqaConfig {
                query_heads: QUERY_HEADS,
                kv_heads: KV_HEADS,
                head_dim: HEAD_DIM,
                context_len: CONTEXT,
            },
            black_box(&mut scores),
            black_box(&mut output),
        )?;
    }
    let attention_elapsed = start.elapsed();
    black_box(&output);

    println!("ORION RoPE + incremental GQA microbenchmark");
    println!(
        "query_heads={QUERY_HEADS}, kv_heads={KV_HEADS}, head_dim={HEAD_DIM}, context={CONTEXT}"
    );
    println!("iterations={ITERATIONS}");
    println!("RoPE: {rope_elapsed:?}");
    println!(
        "GQA: {attention_elapsed:?}, tokens/s={:.0}",
        ITERATIONS as f64 / attention_elapsed.as_secs_f64()
    );
    println!("note: primitive-only benchmark; excludes projections, KV writes, MLP, tokenizer and model loading");

    Ok(())
}
