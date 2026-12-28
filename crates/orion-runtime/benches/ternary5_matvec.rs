//! Benchmark del kernel ORION TERNARY5 matriz-vector.
//!
//! Ejecutar con: cargo bench -p orion-runtime --bench ternary5_matvec.
//! Compara la ruta empaquetada con una referencia escalar i8.

use std::hint::black_box;
use std::time::Instant;

use orion_runtime::kernels::ternary5_matvec_f32;
use orx_format::codec::{encode_ternary5, ternary5_encoded_len, Ternary5Error};

fn main() -> Result<(), Ternary5Error> {
    const ROWS: usize = 512;
    const COLUMNS: usize = 256;
    const ITERATIONS: usize = 30;

    let matrix: Vec<i8> = (0..ROWS * COLUMNS)
        .map(|index| match index % 7 {
            0 | 4 => -1,
            1 | 3 => 1,
            _ => 0,
        })
        .collect();

    let groups_per_row =
        ternary5_encoded_len(COLUMNS).ok_or(Ternary5Error::InvalidLength)?;
    let mut packed_matrix = vec![0_u8; ROWS * groups_per_row];

    for (row_index, row_values) in matrix.chunks(COLUMNS).enumerate() {
        let packed_start = row_index * groups_per_row;
        encode_ternary5(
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
    for _ in 0..ITERATIONS {
        ternary5_matvec_f32(
            black_box(&packed_matrix),
            ROWS,
            COLUMNS,
            black_box(&activations),
            black_box(&scales),
            black_box(&mut packed_output),
        )?;
    }
    let packed_elapsed = start.elapsed();

    let start = Instant::now();
    for _ in 0..ITERATIONS {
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

    let total_rows = ROWS.saturating_mul(ITERATIONS);
    let total_weights = total_rows.saturating_mul(COLUMNS);
    let packed_rows_per_second = total_rows as f64 / packed_elapsed.as_secs_f64();
    let reference_rows_per_second = total_rows as f64 / reference_elapsed.as_secs_f64();
    let packed_weights_per_second = total_weights as f64 / packed_elapsed.as_secs_f64();
    let reference_weights_per_second = total_weights as f64 / reference_elapsed.as_secs_f64();

    println!("ORION TERNARY5 matrix-vector CPU benchmark");
    println!("matrix: {ROWS} rows x {COLUMNS} columns");
    println!("iterations: {ITERATIONS}");
    println!("packed matrix bytes: {}", packed_matrix.len());
    println!("i8 reference matrix bytes: {}", matrix.len());
    println!(
        "matrix storage ratio: {:.3}x",
        matrix.len() as f64 / packed_matrix.len() as f64
    );
    println!(
        "packed: {packed_rows_per_second:.0} rows/s, {packed_weights_per_second:.0} weights/s ({packed_elapsed:?})"
    );
    println!(
        "i8 reference: {reference_rows_per_second:.0} rows/s, {reference_weights_per_second:.0} weights/s ({reference_elapsed:?})"
    );
    println!("max absolute error: {max_error:.8}");
    println!("note: scalar microbenchmark only; not full model inference");

    Ok(())
}
