//! Microbenchmark de TERNARY5 y su primer kernel de CPU.
//!
//! Ejecutar con: cargo bench -p orx-format --bench ternary5
//! Mide codec y matvec, no generación de tokens de un modelo completo.

use std::hint::black_box;
use std::time::Instant;

use orx_format::codec::{self, ternary5_matvec_f32, Ternary5Error};

fn main() -> Result<(), Ternary5Error> {
    const WEIGHT_COUNT: usize = 1_000_000;
    const ITERATIONS: usize = 20;
    const ROWS: usize = 512;
    const COLUMNS: usize = 256;
    const MATVEC_ITERATIONS: usize = 30;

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

    let groups_per_row =
        codec::ternary5_encoded_len(COLUMNS).ok_or(Ternary5Error::InvalidLength)?;
    let mut matrix: Vec<i8> = (0..ROWS * COLUMNS)
        .map(|index| match index % 7 {
            0 | 4 => -1,
            1 | 3 => 1,
            _ => 0,
        })
        .collect();
    let mut packed_matrix = vec![0_u8; ROWS * groups_per_row];

    for (row_index, row_values) in matrix.chunks(COLUMNS).enumerate() {
        let packed_start = row_index * groups_per_row;
        codec::encode_ternary5(
            row_values,
            &mut packed_matrix[packed_start..packed_start + groups_per_row],
        )?;
    }

    let activations: Vec<f32> = (0..COLUMNS)
        .map(|index| (index as f32 + 1.0) / COLUMNS as f32)
        .collect();
    let scales = vec![0.125_f32; ROWS];
    let mut packed_output = vec![0.0_f32; ROWS];
    let mut reference_output = vec![0.0_f32; ROWS];

    let start = Instant::now();
    for _ in 0..MATVEC_ITERATIONS {
        ternary5_matvec_f32(
            black_box(&packed_matrix),
            ROWS,
            COLUMNS,
            black_box(&activations),
            black_box(&scales),
            black_box(&mut packed_output),
        )?;
    }
    let matvec_elapsed = start.elapsed();

    let start = Instant::now();
    for _ in 0..MATVEC_ITERATIONS {
        for (row_index, output_value) in reference_output.iter_mut().enumerate() {
            let row_start = row_index * COLUMNS;
            let row_end = row_start + COLUMNS;
            let sum = matrix[row_start..row_end]
                .iter()
                .zip(&activations)
                .fold(0.0_f32, |acc, (&weight, &activation)| {
                    acc + f32::from(weight) * activation
                });
            *output_value = sum * scales[row_index];
        }
        black_box(&reference_output);
    }
    let reference_elapsed = start.elapsed();

    let max_error = packed_output
        .iter()
        .zip(&reference_output)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    if max_error > 1.0e-4 {
        return Err(Ternary5Error::InvalidValue);
    }

    let total_weights = WEIGHT_COUNT.saturating_mul(ITERATIONS);
    let encode_rate = total_weights as f64 / encode_elapsed.as_secs_f64();
    let decode_rate = total_weights as f64 / decode_elapsed.as_secs_f64();
    let uncompressed_bytes = values.len();
    let packed_bytes = encoded.len();

    println!("ORX TERNARY5 CPU microbenchmark");
    println!("codec weights per iteration: {WEIGHT_COUNT}");
    println!("codec iterations: {ITERATIONS}");
    println!("packed bytes: {packed_bytes}");
    println!("uncompressed i8 bytes: {uncompressed_bytes}");
    println!(
        "storage ratio: {:.3}x",
        uncompressed_bytes as f64 / packed_bytes as f64
    );
    println!("encode: {encode_rate:.0} weights/s ({encode_elapsed:?})");
    println!("decode: {decode_rate:.0} weights/s ({decode_elapsed:?})");
    println!(
        "packed matvec: {} rows x {} columns, {} iterations ({matvec_elapsed:?})",
        ROWS, COLUMNS, MATVEC_ITERATIONS
    );
    println!(
        "i8 reference matvec: {} rows x {} columns, {} iterations ({reference_elapsed:?})",
        ROWS, COLUMNS, MATVEC_ITERATIONS
    );
    println!("max packed/reference absolute error: {max_error:.8}");
    println!("note: microbenchmark only; not a full model inference benchmark");

    matrix.clear();
    Ok(())
}
