//! Benchmark de la proyección densa f32 de referencia de ORION.
//!
//! Ejecutar con: cargo bench -p orion-runtime --bench linear.
//! Mide un kernel aislado, no una capa neuronal ni inferencia completa.

use std::hint::black_box;
use std::time::Instant;

use orion_runtime::linear::{dense_matvec_f32, LinearError};

fn main() -> Result<(), LinearError> {
    const ROWS: usize = 512;
    const COLUMNS: usize = 512;
    const ITERATIONS: usize = 100;

    let weights: Vec<f32> = (0..ROWS * COLUMNS)
        .map(|index| ((index % 31) as f32 - 15.0) * 0.001)
        .collect();
    let activations: Vec<f32> = (0..COLUMNS)
        .map(|index| (index as f32 + 1.0) / COLUMNS as f32)
        .collect();
    let mut output = vec![0.0_f32; ROWS];

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        dense_matvec_f32(
            black_box(&weights),
            ROWS,
            COLUMNS,
            black_box(&activations),
            black_box(&mut output),
        )?;
    }
    let elapsed = start.elapsed();
    black_box(&output);

    let matrix_values = ROWS.saturating_mul(COLUMNS);
    let total_values = matrix_values.saturating_mul(ITERATIONS);
    let weights_per_second = total_values as f64 / elapsed.as_secs_f64();
    let operations_per_second = (2 * total_values) as f64 / elapsed.as_secs_f64();

    println!("ORION dense f32 matrix-vector reference");
    println!("shape: [{ROWS}, {COLUMNS}], iterations: {ITERATIONS}");
    println!("weights/s: {weights_per_second:.0}");
    println!("approx. GFLOP/s: {:.4}", operations_per_second / 1.0e9);
    println!("elapsed: {elapsed:?}");
    println!("note: scalar reference microbenchmark; not full model inference");

    Ok(())
}
