//! Benchmark de ORION para comparar varias representaciones ternarias.
//!
//! Ejecutar con: cargo bench -p orion-runtime --bench ternary5_matvec.
//! Mide validación/coste de crear sidecar además del camino caliente.

use std::hint::black_box;
use std::time::Instant;

use orion_runtime::kernels::{
    ValidatedTernary2MatrixExperimental, ValidatedTernary5Matrix,
};
use orion_runtime::simd::selected_backend;
use orx_format::codec::{
    decode_ternary5_group, encode_ternary5, ternary5_encoded_len, Ternary5Error,
};

fn repack_ternary5_to_ternary2(
    packed_t5: &[u8],
    value_count: usize,
) -> Result<Vec<u8>, Ternary5Error> {
    let byte_len = value_count
        .checked_add(3)
        .ok_or(Ternary5Error::InvalidLength)?
        / 4;
    let mut packed_t2 = vec![0_u8; byte_len];

    for (group_index, &packed_code) in packed_t5.iter().enumerate() {
        let decoded = decode_ternary5_group(packed_code)?;
        for (offset, &weight) in decoded.iter().enumerate() {
            let index = group_index
                .checked_mul(5)
                .and_then(|base| base.checked_add(offset))
                .ok_or(Ternary5Error::InvalidLength)?;
            if index >= value_count {
                break;
            }
            let code = match weight {
                0 => 0b00,
                1 => 0b01,
                -1 => 0b10,
                _ => return Err(Ternary5Error::InvalidValue),
            };
            packed_t2[index / 4] |= code << ((index % 4) * 2);
        }
    }
    Ok(packed_t2)
}

fn run_case(rows: usize, columns: usize, iterations: usize) -> Result<(), Ternary5Error> {
    let count = rows
        .checked_mul(columns)
        .ok_or(Ternary5Error::InvalidLength)?;
    let matrix: Vec<i8> = (0..count)
        .map(|index| match index % 7 {
            0 | 4 => -1,
            1 | 3 => 1,
            _ => 0,
        })
        .collect();

    let packed_len = ternary5_encoded_len(matrix.len()).ok_or(Ternary5Error::InvalidLength)?;
    let mut packed_t5 = vec![0_u8; packed_len];
    encode_ternary5(&matrix, &mut packed_t5)?;

    let t5_validation_start = Instant::now();
    let t5_view = ValidatedTernary5Matrix::new(
        &packed_t5,
        rows,
        columns,
        &vec![0.125_f32; rows],
    )?;
    let t5_validation_elapsed = t5_validation_start.elapsed();

    let repack_start = Instant::now();
    let packed_t2 = repack_ternary5_to_ternary2(&packed_t5, count)?;
    let repack_elapsed = repack_start.elapsed();

    let scales = vec![0.125_f32; rows];
    let t2_validation_start = Instant::now();
    let t2_view =
        ValidatedTernary2MatrixExperimental::new(&packed_t2, rows, columns, &scales)?;
    let t2_validation_elapsed = t2_validation_start.elapsed();

    let activations: Vec<f32> = (0..columns)
        .map(|index| (index as f32 + 1.0) / columns as f32)
        .collect();
    let mut t5_simd_output = vec![0.0_f32; rows];
    let mut t5_scalar_output = vec![0.0_f32; rows];
    let mut t2_simd_output = vec![0.0_f32; rows];
    let mut i8_output = vec![0.0_f32; rows];

    let start = Instant::now();
    for _ in 0..iterations {
        black_box(&t5_view).matvec_simd_experimental(
            black_box(&activations),
            black_box(&mut t5_simd_output),
        )?;
    }
    let t5_simd_elapsed = start.elapsed();

    let start = Instant::now();
    for _ in 0..iterations {
        black_box(&t5_view).matvec(
            black_box(&activations),
            black_box(&mut t5_scalar_output),
        )?;
    }
    let t5_scalar_elapsed = start.elapsed();

    let start = Instant::now();
    for _ in 0..iterations {
        black_box(&t2_view).matvec_simd_experimental(
            black_box(&activations),
            black_box(&mut t2_simd_output),
        )?;
    }
    let t2_simd_elapsed = start.elapsed();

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

    let max_error = t5_simd_output
        .iter()
        .zip(&t5_scalar_output)
        .chain(t2_simd_output.iter().zip(&t5_scalar_output))
        .chain(i8_output.iter().zip(&t5_scalar_output))
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    if max_error > 1.0e-4 {
        return Err(Ternary5Error::InvalidValue);
    }

    let total_weights = rows.saturating_mul(iterations).saturating_mul(columns);
    let t5_simd_rate = total_weights as f64 / t5_simd_elapsed.as_secs_f64();
    let t5_scalar_rate = total_weights as f64 / t5_scalar_elapsed.as_secs_f64();
    let t2_simd_rate = total_weights as f64 / t2_simd_elapsed.as_secs_f64();
    let i8_rate = total_weights as f64 / i8_elapsed.as_secs_f64();

    let t5_ns_per_matvec = t5_scalar_elapsed.as_nanos() as f64 / iterations as f64;
    let t2_ns_per_matvec = t2_simd_elapsed.as_nanos() as f64 / iterations as f64;
    let setup_extra_ns =
        (repack_elapsed + t2_validation_elapsed).as_nanos() as f64;
    let ns_saved_per_matvec = t5_ns_per_matvec - t2_ns_per_matvec;
    let break_even_matvecs = if ns_saved_per_matvec > 0.0 {
        Some(setup_extra_ns / ns_saved_per_matvec)
    } else {
        None
    };

    println!("shape: {rows} rows x {columns} columns, {iterations} iterations");
    println!(
        "storage bytes: TERNARY5={}, 2-bit sidecar={}, i8={} (T5={:.2}x, T2={:.2}x smaller than i8)",
        packed_t5.len(),
        packed_t2.len(),
        matrix.len(),
        matrix.len() as f64 / packed_t5.len() as f64,
        matrix.len() as f64 / packed_t2.len() as f64,
    );
    println!(
        "setup: T5 validation={:.3} ms, T5->T2 repack={:.3} ms, T2 validation={:.3} ms",
        t5_validation_elapsed.as_secs_f64() * 1.0e3,
        repack_elapsed.as_secs_f64() * 1.0e3,
        t2_validation_elapsed.as_secs_f64() * 1.0e3,
    );
    println!(
        "weights/s: T5 scalar={t5_scalar_rate:.0}, T5 SIMD={t5_simd_rate:.0}, T2 SIMD={t2_simd_rate:.0}, i8={i8_rate:.0}"
    );
    match break_even_matvecs {
        Some(count) => println!(
            "sidecar break-even: ~{count:.1} matvecs after T5 validation (extra setup={setup_extra_ns:.0} ns)"
        ),
        None => println!(
            "sidecar break-even: not reached; T2 hot matvec is not faster (extra setup={setup_extra_ns:.0} ns)"
        ),
    }
    println!(
        "relative to T5 scalar: T5 SIMD={:.3}x, T2 SIMD={:.3}x, i8={:.3}x; max error={max_error:.8}",
        t5_simd_rate / t5_scalar_rate,
        t2_simd_rate / t5_scalar_rate,
        i8_rate / t5_scalar_rate,
    );
    Ok(())
}

fn main() -> Result<(), Ternary5Error> {
    println!("ORION ternary matrix-vector representation benchmark");
    println!("selected SIMD backend: {:?}", selected_backend());
    println!("note: 2-bit is a temporary sidecar, not an ORX format");
    for (rows, columns, iterations) in [
        (512_usize, 256_usize, 200_usize),
        (512_usize, 1_024_usize, 50_usize),
        (512_usize, 4_096_usize, 13_usize),
    ] {
        run_case(rows, columns, iterations)?;
    }
    println!("note: reused validated views; benchmark is not full model inference");
    Ok(())
}
