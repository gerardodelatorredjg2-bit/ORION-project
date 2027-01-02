//! Benchmark de las siete proyecciones lineales de una capa ORION-Core-0.5B.
//!
//! Compara TERNARY5 packed scalar, un sidecar TERNARY2 SIMD experimental e i8.
//! El benchmark incluye Q/K/V/O/Gate/Up/Down en una pasada por capa.
//! No ejecuta atención ni FFN completo; mide el conjunto de proyecciones lineales.

use std::hint::black_box;
use std::time::Instant;

use orion_runtime::kernels::{ValidatedTernary2MatrixExperimental, ValidatedTernary5Matrix};
use orion_runtime::simd::selected_backend;
use orx_format::codec::{
    decode_ternary5_group, encode_ternary5, ternary5_encoded_len, Ternary5Error,
};

const HIDDEN: usize = 1_024;
const KV_WIDTH: usize = 256;
const INTERMEDIATE: usize = 4_096;
const ITERATIONS: usize = 3;

struct ProjectionStorage {
    name: &'static str,
    rows: usize,
    columns: usize,
    t5: Vec<u8>,
    t2: Vec<u8>,
    i8: Vec<i8>,
    scales: Vec<f32>,
    activations: Vec<f32>,
}

fn encode_t2_from_t5(packed_t5: &[u8], value_count: usize) -> Result<Vec<u8>, Ternary5Error> {
    let packed_len = value_count
        .checked_add(3)
        .ok_or(Ternary5Error::InvalidLength)?
        / 4;
    let mut packed_t2 = vec![0_u8; packed_len];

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

fn make_i8(rows: usize, columns: usize, seed: usize) -> Vec<i8> {
    (0..rows * columns)
        .map(|index| match (index * 17 + index / 11 + seed) % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect()
}

fn make_projection(
    name: &'static str,
    rows: usize,
    columns: usize,
    seed: usize,
) -> Result<ProjectionStorage, Ternary5Error> {
    let i8 = make_i8(rows, columns, seed);
    let packed_len = ternary5_encoded_len(i8.len()).ok_or(Ternary5Error::InvalidLength)?;
    let mut t5 = vec![0_u8; packed_len];
    encode_ternary5(&i8, &mut t5)?;
    let scales = vec![0.125_f32; rows];
    let activations = (0..columns)
        .map(|index| ((index * 13 + seed * 7) % 47) as f32 * 0.03125 - 0.5)
        .collect();

    Ok(ProjectionStorage {
        name,
        rows,
        columns,
        t5,
        t2: Vec::new(),
        i8,
        scales,
        activations,
    })
}

fn i8_matvec(
    matrix: &[i8],
    rows: usize,
    columns: usize,
    activations: &[f32],
    scales: &[f32],
    output: &mut [f32],
) {
    for (row, result) in output.iter_mut().enumerate() {
        let start = row * columns;
        let end = start + columns;
        let sum = matrix[start..end]
            .iter()
            .zip(activations)
            .fold(0.0_f32, |acc, (&weight, &activation)| {
                acc + f32::from(weight) * activation
            });
        *result = sum * scales[row];
    }
}

fn main() -> Result<(), Ternary5Error> {
    let specs = [
        ("Q", HIDDEN, HIDDEN),
        ("K", KV_WIDTH, HIDDEN),
        ("V", KV_WIDTH, HIDDEN),
        ("O", HIDDEN, HIDDEN),
        ("Gate", INTERMEDIATE, HIDDEN),
        ("Up", INTERMEDIATE, HIDDEN),
        ("Down", HIDDEN, INTERMEDIATE),
    ];

    let mut storage = Vec::with_capacity(specs.len());
    for (index, (name, rows, columns)) in specs.into_iter().enumerate() {
        storage.push(make_projection(name, rows, columns, index + 1)?);
    }

    let repack_start = Instant::now();
    for projection in &mut storage {
        projection.t2 = encode_t2_from_t5(&projection.t5, projection.i8.len())?;
    }
    let repack_elapsed = repack_start.elapsed();

    // The storage vectors are now fixed and can be safely borrowed by validated views.
    let t5_validation_start = Instant::now();
    let t5_views: Vec<ValidatedTernary5Matrix<'_>> = storage
        .iter()
        .map(|projection| {
            ValidatedTernary5Matrix::new(
                &projection.t5,
                projection.rows,
                projection.columns,
                &projection.scales,
            )
        })
        .collect::<Result<_, _>>()?;
    let t5_validation_elapsed = t5_validation_start.elapsed();

    let t2_validation_start = Instant::now();
    let t2_views: Vec<ValidatedTernary2MatrixExperimental<'_>> = storage
        .iter()
        .map(|projection| {
            ValidatedTernary2MatrixExperimental::new(
                &projection.t2,
                projection.rows,
                projection.columns,
                &projection.scales,
            )
        })
        .collect::<Result<_, _>>()?;
    let t2_validation_elapsed = t2_validation_start.elapsed();

    let mut t5_outputs: Vec<Vec<f32>> = storage
        .iter()
        .map(|projection| vec![0.0_f32; projection.rows])
        .collect();
    let mut t2_outputs = t5_outputs.clone();
    let mut i8_outputs = t5_outputs.clone();

    let total_weights: usize = storage
        .iter()
        .map(|projection| projection.rows * projection.columns)
        .sum();
    let t5_bytes: usize = storage
        .iter()
        .map(|projection| projection.t5.len() + projection.scales.len() * 4)
        .sum();
    let t2_bytes: usize = storage
        .iter()
        .map(|projection| projection.t2.len() + projection.scales.len() * 4)
        .sum();
    let i8_bytes: usize = storage
        .iter()
        .map(|projection| projection.i8.len() + projection.scales.len() * 4)
        .sum();

    let t5_start = Instant::now();
    for _ in 0..ITERATIONS {
        for (index, projection) in storage.iter().enumerate() {
            t5_views[index].matvec(
                black_box(&projection.activations),
                black_box(&mut t5_outputs[index]),
            )?;
        }
        black_box(&t5_outputs);
    }
    let t5_elapsed = t5_start.elapsed();

    let t2_start = Instant::now();
    for _ in 0..ITERATIONS {
        for (index, projection) in storage.iter().enumerate() {
            t2_views[index].matvec_simd_experimental(
                black_box(&projection.activations),
                black_box(&mut t2_outputs[index]),
            )?;
        }
        black_box(&t2_outputs);
    }
    let t2_elapsed = t2_start.elapsed();

    let i8_start = Instant::now();
    for _ in 0..ITERATIONS {
        for (index, projection) in storage.iter().enumerate() {
            i8_matvec(
                black_box(&projection.i8),
                projection.rows,
                projection.columns,
                black_box(&projection.activations),
                &projection.scales,
                &mut i8_outputs[index],
            );
        }
        black_box(&i8_outputs);
    }
    let i8_elapsed = i8_start.elapsed();

    let mut max_error = 0.0_f32;
    for ((t5_output, t2_output), i8_output) in t5_outputs
        .iter()
        .zip(&t2_outputs)
        .zip(&i8_outputs)
    {
        for (reference, candidate) in t5_output.iter().zip(t2_output).chain(t5_output.iter().zip(i8_output)) {
            max_error = max_error.max((reference - candidate).abs());
        }
    }
    if max_error > 1.0e-4 {
        return Err(Ternary5Error::InvalidValue);
    }

    let projections_per_layer = storage.len();
    let t5_ns_per_layer = t5_elapsed.as_nanos() as f64 / ITERATIONS as f64;
    let t2_ns_per_layer = t2_elapsed.as_nanos() as f64 / ITERATIONS as f64;
    let setup_extra_ns = (repack_elapsed + t2_validation_elapsed).as_nanos() as f64;
    let break_even = if t5_ns_per_layer > t2_ns_per_layer {
        Some(setup_extra_ns / (t5_ns_per_layer - t2_ns_per_layer))
    } else {
        None
    };

    println!("ORION-Core-0.5B one-layer linear projection suite");
    println!("selected SIMD backend: {:?}", selected_backend());
    println!(
        "projection widths: hidden={HIDDEN}, kv={KV_WIDTH}, intermediate={INTERMEDIATE}, projections={projections_per_layer}"
    );
    for projection in &storage {
        println!(
            "  {}: {} x {}",
            projection.name, projection.rows, projection.columns
        );
    }
    println!("synthetic matrix weights per layer: {total_weights}");
    println!("stored bytes incl. row scales: T5={t5_bytes}, T2={t2_bytes}, i8={i8_bytes}");
    println!(
        "T5/T2/i8 storage ratio vs i8: {:.2}x / {:.2}x / 1.00x",
        i8_bytes as f64 / t5_bytes as f64,
        i8_bytes as f64 / t2_bytes as f64
    );
    println!(
        "setup: T5 validation={:.3} ms, T5->T2 repack={:.3} ms, T2 validation={:.3} ms",
        t5_validation_elapsed.as_secs_f64() * 1.0e3,
        repack_elapsed.as_secs_f64() * 1.0e3,
        t2_validation_elapsed.as_secs_f64() * 1.0e3,
    );
    println!(
        "layer projection suite: T5 scalar={:.3} ms, T2 SIMD={:.3} ms, i8={:.3} ms",
        t5_elapsed.as_secs_f64() * 1.0e3 / ITERATIONS as f64,
        t2_elapsed.as_secs_f64() * 1.0e3 / ITERATIONS as f64,
        i8_elapsed.as_secs_f64() * 1.0e3 / ITERATIONS as f64,
    );
    match break_even {
        Some(count) => {
            println!("sidecar break-even: ~{count:.1} layer forward(s) after sidecar validation")
        }
        None => println!("sidecar break-even: not reached; T2 layer projections are not faster"),
    }
    println!(
        "relative throughput: T2/T5={:.3}x, i8/T5={:.3}x; max error={max_error:.8}",
        t5_elapsed.as_secs_f64() / t2_elapsed.as_secs_f64(),
        t5_elapsed.as_secs_f64() / i8_elapsed.as_secs_f64(),
    );
    println!("note: seven synthetic linear projections only; excludes attention, FFN activation, KV cache and LM head");

    Ok(())
}
