//! Microbenchmark de las operaciones vectoriales básicas de ORION.
//!
//! Ejecutar con: cargo bench -p orion-runtime --bench core_ops.
//! Mide operaciones aisladas, no una inferencia de modelo completo.

use std::hint::black_box;
use std::time::Instant;

use orion_runtime::ops::{
    argmax_f32, embedding_lookup_f32, residual_add_in_place, rms_norm_f32, silu_mul_in_place,
    softmax_in_place, MathError,
};
use orion_runtime::simd::selected_backend;

fn report(name: &str, elements: usize, iterations: usize, elapsed: std::time::Duration) {
    let total = elements.saturating_mul(iterations);
    let rate = total as f64 / elapsed.as_secs_f64();
    println!("{name}: {rate:.0} elements/s, {elapsed:?}");
}

fn main() -> Result<(), MathError> {
    const ELEMENTS: usize = 16_384;
    const ITERATIONS: usize = 500;

    let input: Vec<f32> = (0..ELEMENTS)
        .map(|index| (index as f32 % 257.0 - 128.0) / 64.0)
        .collect();
    let scale = vec![1.0_f32; ELEMENTS];
    let mut output = vec![0.0_f32; ELEMENTS];

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        rms_norm_f32(
            black_box(&input),
            black_box(&scale),
            1.0e-5,
            black_box(&mut output),
        )?;
    }
    report("RMSNorm", ELEMENTS, ITERATIONS, start.elapsed());

    let mut gate = input.clone();
    let up = vec![0.75_f32; ELEMENTS];
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        silu_mul_in_place(black_box(&mut gate), black_box(&up))?;
    }
    report("SiLUxUp", ELEMENTS, ITERATIONS, start.elapsed());

    let mut logits = input.clone();
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        logits.copy_from_slice(&input);
        softmax_in_place(black_box(&mut logits))?;
    }
    report("Softmax", ELEMENTS, ITERATIONS, start.elapsed());

    let mut residual = input.clone();
    let residual_source = vec![0.125_f32; ELEMENTS];
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        residual_add_in_place(black_box(&mut residual), black_box(&residual_source))?;
    }
    report("ResidualAdd", ELEMENTS, ITERATIONS, start.elapsed());
    println!("ResidualAdd backend: {:?}", selected_backend());

    const VOCABULARY: usize = 4_096;
    const EMBEDDING: usize = 256;
    let embedding_table = vec![0.25_f32; VOCABULARY * EMBEDDING];
    let mut embedding_output = vec![0.0_f32; EMBEDDING];
    let start = Instant::now();
    for token in 0..ITERATIONS {
        embedding_lookup_f32(
            black_box(&embedding_table),
            VOCABULARY,
            EMBEDDING,
            token % VOCABULARY,
            black_box(&mut embedding_output),
        )?;
    }
    report("EmbeddingLookup", EMBEDDING, ITERATIONS, start.elapsed());

    let start = Instant::now();
    let mut selected = 0_usize;
    for _ in 0..ITERATIONS {
        selected ^= argmax_f32(black_box(&input))?;
    }
    black_box(selected);
    report("Argmax", ELEMENTS, ITERATIONS, start.elapsed());

    println!("note: isolated vector-operation microbenchmarks; not full model inference");
    Ok(())
}
