//! Microbenchmark exclusivo del codec TERNARY5.
//!
//! Ejecutar con: cargo bench -p orx-format --bench ternary5.
//! No mide kernels matemáticos ni generación de tokens.

use std::hint::black_box;
use std::time::Instant;

use orx_format::codec::{self, Ternary5Error};

fn main() -> Result<(), Ternary5Error> {
    const WEIGHT_COUNT: usize = 1_000_000;
    const ITERATIONS: usize = 100;

    let values: Vec<i8> = (0..WEIGHT_COUNT)
        .map(|index| match index % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect();
    let encoded_len =
        codec::ternary5_encoded_len(values.len()).ok_or(Ternary5Error::InvalidLength)?;
    let mut encoded = vec![0_u8; encoded_len];
    let mut decoded = vec![0_i8; values.len()];

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        codec::encode_ternary5(black_box(&values), black_box(&mut encoded))?;
    }
    let encode_elapsed = start.elapsed();

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        codec::decode_ternary5(black_box(&encoded), values.len(), black_box(&mut decoded))?;
    }
    let decode_elapsed = start.elapsed();

    if decoded != values {
        return Err(Ternary5Error::InvalidCode);
    }

    let total_weights = WEIGHT_COUNT.saturating_mul(ITERATIONS);
    let encode_rate = total_weights as f64 / encode_elapsed.as_secs_f64();
    let decode_rate = total_weights as f64 / decode_elapsed.as_secs_f64();

    println!("ORX TERNARY5 codec benchmark");
    println!("weights per iteration: {WEIGHT_COUNT}");
    println!("iterations: {ITERATIONS}");
    println!("packed bytes: {}", encoded.len());
    println!("uncompressed i8 bytes: {}", values.len());
    println!(
        "storage ratio: {:.3}x",
        values.len() as f64 / encoded.len() as f64
    );
    println!("encode: {encode_rate:.0} weights/s ({encode_elapsed:?})");
    println!("decode: {decode_rate:.0} weights/s ({decode_elapsed:?})");
    println!("note: codec-only benchmark; not a model inference benchmark");

    Ok(())
}
