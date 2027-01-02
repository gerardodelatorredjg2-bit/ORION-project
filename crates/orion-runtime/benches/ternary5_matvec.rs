//! Benchmark de ORION TERNARY5 matrix-vector.
//!
//! Ejecutar con: cargo bench -p orion-runtime --bench ternary5_matvec.
//! Compara SIMD TERNARY5, el kernel packed escalar anterior y referencia i8.

use std::hint::black_box;
use std::time::Instant;

use orion_runtime::kernels::ValidatedTernary5Matrix;
use orion_runtime::simd::selected_backend;
use orx_format::codec::{encode_ternary5, ternary5_encoded_len, Ternary5Error};

fn run_case(rows: usize, columns: usize, iterations: usize) -> Result<(), Ternary5Error> {
    let count = rows * columns;
    let matrix: Vec<i8> = (0..count)
        .map(|index| match index % 7 {
            0 | 4 => -1,
            1 | 3 => 1,
            _ => 0,
        })
        .collect();

    let packed_len = ternary5_encoded_len(matrix.len()).ok_or(Ternary5Error::InvalidLength)?;
    let mut packed = vec![0_u8; packed_len];
    encode_ternary5(&matrix, &mut packed)?;

    let activations: Vec<f32> = (0..columns)
        .map(|index| (index as f32 + 1.0) / columns as f32)
        .collect();
    let scales = vec![0.125_f32; rows];
    let validated = ValidatedTernary5Matrix::new(&packed, rows, columns, &scales)?;
    let mut simd_output = vec![0.0_f32; rows];
    let mut scalar_output = vec![0.0_f32; rows];
    let mut i8_output = vec![0.0_f32; rows];

    let start = Instant::now();
    for _ in 0..iterations {
        black_box(&validated)
            .matvec_simd_experimental(black_box(&activations), black_box(&mut simd_output))?;
    }
    let simd_elapsed = start.elapsed();

    let start = Instant::now();
    for _ in 0..iterations {
        black_box(&validated).matvec(
            black_box(&activations),
            black_box(&mut scalar_output),
        )?;
    }
    let scalar_elapsed = start.elapsed();

    let start = Instant::now();
    for _ in 0..iterations {
        for (row, result) in i8_output.iter_mut().enumerate() {
            let row_start = row * columns;
            let row_end = row_start + columns;
            let sum = matrix[row_start..row_end]
                .iter()
                .zip(&activations)
                .fold(0.0_f32, |acc, (&weight, &activation)| {
                    acc + f32::from(weight) * activation
                });
            *result = sum * scales[row];
        }
        black_box(&i8_output);
    }
    let i8_elapsed = start.elapsed();

    let max_error = simd_output
        .iter()
        .zip(&scalar_output)
        .chain(simd_output.iter().zip(&i8_output))
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    if max_error > 1.0e-4 {
        return Err(Ternary5Error::InvalidValue);
    }

    let total_rows = rows.saturating_mul(iterations);
    let total_weights = total_rows.saturating_mul(columns);
    let simd_rate = total_weights as f64 / simd_elapsed.as_secs_f64();
    let scalar_rate = total_weights as f64 / scalar_elapsed.as_secs_f64();
    let i8_rate = total_weights as f64 / i8_elapsed.as_secs_f64();

    println!("shape: {rows} rows x {columns} columns, {iterations} iterations");
    println!(
        "storage: {} packed bytes vs {} i8 bytes ({:.3}x smaller)",
        packed.len(),
        matrix.len(),
        matrix.len() as f64 / packed.len() as f64
    );
    println!(
        "weights/s: SIMD-experimental={simd_rate:.0}, packed-scalar-default={scalar_rate:.0}, i8={i8_rate:.0}"
    );
    println!(
        "experimental SIMD vs scalar: {:.3}x; vs i8: {:.3}x; max error: {max_error:.8}",
        simd_rate / scalar_rate,
        simd_rate / i8_rate,
    );
    Ok(())
}

fn main() -> Result<(), Ternary5Error> {
    println!("ORION TERNARY5 matrix-vector benchmark");
    println!("selected SIMD backend: {:?}", selected_backend());
    for (rows, columns, iterations) in [
        (512_usize, 256_usize, 200_usize),
        (512_usize, 1_024_usize, 50_usize),
        (512_usize, 4_096_usize, 13_usize),
    ] {
        run_case(rows, columns, iterations)?;
    }
    println!("note: reused validated matrix view; benchmark is not full model inference");
    Ok(())
}
