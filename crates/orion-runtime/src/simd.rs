//! Dispatch SIMD opcional con fallback escalar.
//!
//! Solo la suma residual tiene una ruta SIMD real en esta revisión. El resto de
//! los kernels conserva su implementación de referencia hasta que cada ruta
//! vectorizada tenga benchmarks y pruebas de equivalencia propios.

#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::OnceLock;

/// Backend elegido una vez por proceso según las capacidades de la CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdBackend {
    /// Implementación portable sin intrinsics.
    Scalar,
    /// Implementación x86/x86_64 con AVX2.
    Avx2,
    /// Implementación AArch64 con NEON.
    Neon,
}

static SELECTED_BACKEND: OnceLock<SimdBackend> = OnceLock::new();

/// Devuelve el backend disponible de mayor prioridad en esta compilación.
///
/// La detección se almacena con OnceLock para no consultar las características
/// de la CPU en cada operación.
pub fn selected_backend() -> SimdBackend {
    *SELECTED_BACKEND.get_or_init(detect_backend)
}

fn detect_backend() -> SimdBackend {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return SimdBackend::Avx2;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return SimdBackend::Neon;
        }
    }

    SimdBackend::Scalar
}

/// Suma dos slices previamente validados. No reserva memoria.
pub(crate) fn residual_add_validated(values: &mut [f32], residual: &[f32]) {
    debug_assert_eq!(values.len(), residual.len());

    match selected_backend() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdBackend::Avx2 => {
            // SAFETY: detect_backend selecciona AVX2 solo tras verificar la CPU.
            // Las longitudes coinciden y los intrinsics usan cargas no alineadas
            // dentro de chunks de ocho elementos válidos.
            unsafe { residual_add_avx2(values, residual) };
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            // SAFETY: detect_backend selecciona NEON solo tras verificar la CPU.
            // Las longitudes coinciden y los intrinsics usan chunks válidos de 4.
            unsafe { residual_add_neon(values, residual) };
        }
        _ => residual_add_scalar(values, residual),
    }
}

/// Producto punto entre pesos ternarios ya decodificados y activaciones F32.
///
/// La expansión temporal se limita a un bloque pequeño de i8 proporcionado por
/// el llamador. AVX2 procesa ocho pesos por iteración y NEON ocho; las colas
/// usan aritmética escalar. No reserva memoria.
pub(crate) fn ternary5_dot_f32(weights: &[i8], activations: &[f32]) -> f32 {
    debug_assert_eq!(weights.len(), activations.len());
    match selected_backend() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdBackend::Avx2 => {
            // SAFETY: detect_backend solo selecciona AVX2 tras comprobar la CPU.
            unsafe { ternary5_dot_avx2(weights, activations) }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            // SAFETY: detect_backend solo selecciona NEON tras comprobar la CPU.
            unsafe { ternary5_dot_neon(weights, activations) }
        }
        _ => ternary5_dot_scalar(weights, activations),
    }
}

fn ternary5_dot_scalar(weights: &[i8], activations: &[f32]) -> f32 {
    weights
        .iter()
        .zip(activations)
        .fold(0.0_f32, |sum, (&weight, &activation)| {
            sum + f32::from(weight) * activation
        })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn ternary5_dot_avx2(weights: &[i8], activations: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        _mm256_add_ps, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps, _mm256_loadu_ps,
        _mm256_mul_ps, _mm256_setzero_ps, _mm256_storeu_ps, _mm_loadl_epi64,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps, _mm256_loadu_ps,
        _mm256_mul_ps, _mm256_setzero_ps, _mm256_storeu_ps, _mm_loadl_epi64,
    };

    debug_assert_eq!(weights.len(), activations.len());
    let vector_length = (weights.len() / 8) * 8;
    let mut accumulator = unsafe { _mm256_setzero_ps() };

    for (weight_chunk, activation_chunk) in weights[..vector_length]
        .chunks_exact(8)
        .zip(activations[..vector_length].chunks_exact(8))
    {
        // SAFETY: cada slice tiene ocho i8 legibles; se carga exactamente 64 bits.
        let packed_weights = unsafe { _mm_loadl_epi64(weight_chunk.as_ptr().cast()) };
        // SAFETY: packed_weights contiene ocho i8 y AVX2 los extiende a ocho i32.
        let integer_weights = unsafe { _mm256_cvtepi8_epi32(packed_weights) };
        // SAFETY: conversión de ocho i32 válidos a ocho F32.
        let float_weights = unsafe { _mm256_cvtepi32_ps(integer_weights) };
        // SAFETY: activation_chunk contiene ocho F32 contiguos.
        let activation_values = unsafe { _mm256_loadu_ps(activation_chunk.as_ptr()) };
        // SAFETY: suma y producto de vectores AVX2 válidos.
        accumulator = unsafe {
            _mm256_add_ps(
                accumulator,
                _mm256_mul_ps(float_weights, activation_values),
            )
        };
    }

    let mut lanes = [0.0_f32; 8];
    // SAFETY: lanes ofrece ocho F32 contiguos para almacenar el acumulador.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), accumulator) };
    let mut sum = lanes.into_iter().fold(0.0_f32, |total, lane| total + lane);
    for (&weight, &activation) in weights[vector_length..]
        .iter()
        .zip(&activations[vector_length..])
    {
        sum += f32::from(weight) * activation;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn ternary5_dot_neon(weights: &[i8], activations: &[f32]) -> f32 {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vcvtq_f32_s32, vdupq_n_f32, vget_high_s16, vget_low_s16,
        vld1_s8, vld1q_f32, vmovl_s16, vmovl_s8, vmulq_f32,
    };

    debug_assert_eq!(weights.len(), activations.len());
    let vector_length = (weights.len() / 8) * 8;
    let mut accumulator_low = unsafe { vdupq_n_f32(0.0) };
    let mut accumulator_high = unsafe { vdupq_n_f32(0.0) };

    for (weight_chunk, activation_chunk) in weights[..vector_length]
        .chunks_exact(8)
        .zip(activations[..vector_length].chunks_exact(8))
    {
        // SAFETY: weight_chunk contiene ocho i8 contiguos.
        let weights_i8 = unsafe { vld1_s8(weight_chunk.as_ptr()) };
        // SAFETY: extensión signada de ocho i8 a ocho i16.
        let weights_i16 = unsafe { vmovl_s8(weights_i8) };
        // SAFETY: cada mitad contiene cuatro i16 válidos.
        let weights_low_i32 = unsafe { vmovl_s16(vget_low_s16(weights_i16)) };
        // SAFETY: cada mitad contiene cuatro i16 válidos.
        let weights_high_i32 = unsafe { vmovl_s16(vget_high_s16(weights_i16)) };
        // SAFETY: conversión de cuatro i32 a cuatro F32.
        let weights_low_f32 = unsafe { vcvtq_f32_s32(weights_low_i32) };
        // SAFETY: conversión de cuatro i32 a cuatro F32.
        let weights_high_f32 = unsafe { vcvtq_f32_s32(weights_high_i32) };
        let (activation_low, activation_high) = activation_chunk.split_at(4);
        // SAFETY: ambas mitades contienen cuatro F32 contiguos.
        let activations_low = unsafe { vld1q_f32(activation_low.as_ptr()) };
        // SAFETY: ambas mitades contienen cuatro F32 contiguos.
        let activations_high = unsafe { vld1q_f32(activation_high.as_ptr()) };
        // SAFETY: operaciones NEON sobre vectores de cuatro F32.
        accumulator_low = unsafe {
            vaddq_f32(
                accumulator_low,
                vmulq_f32(weights_low_f32, activations_low),
            )
        };
        // SAFETY: operaciones NEON sobre vectores de cuatro F32.
        accumulator_high = unsafe {
            vaddq_f32(
                accumulator_high,
                vmulq_f32(weights_high_f32, activations_high),
            )
        };
    }

    // SAFETY: reducción horizontal de dos vectores NEON válidos.
    let mut sum = unsafe { vaddvq_f32(vaddq_f32(accumulator_low, accumulator_high)) };
    for (&weight, &activation) in weights[vector_length..]
        .iter()
        .zip(&activations[vector_length..])
    {
        sum += f32::from(weight) * activation;
    }
    sum
}

fn residual_add_scalar(values: &mut [f32], residual: &[f32]) {
    for (value, &other) in values.iter_mut().zip(residual) {
        *value += other;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn residual_add_avx2(values: &mut [f32], residual: &[f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{_mm256_add_ps, _mm256_loadu_ps, _mm256_storeu_ps};
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{_mm256_add_ps, _mm256_loadu_ps, _mm256_storeu_ps};

    let vector_length = (values.len() / 8) * 8;
    let (vector_values, tail_values) = values.split_at_mut(vector_length);
    let (vector_residual, tail_residual) = residual.split_at(vector_length);

    for (destination, source) in vector_values
        .chunks_exact_mut(8)
        .zip(vector_residual.chunks_exact(8))
    {
        // SAFETY: cada chunk contiene exactamente ocho f32 válidos.
        let left = unsafe { _mm256_loadu_ps(destination.as_ptr()) };
        // SAFETY: cada chunk contiene exactamente ocho f32 válidos.
        let right = unsafe { _mm256_loadu_ps(source.as_ptr()) };
        let sum = _mm256_add_ps(left, right);
        // SAFETY: destination es un chunk mutable válido de ocho f32.
        unsafe { _mm256_storeu_ps(destination.as_mut_ptr(), sum) };
    }

    residual_add_scalar(tail_values, tail_residual);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn residual_add_neon(values: &mut [f32], residual: &[f32]) {
    use std::arch::aarch64::{vaddq_f32, vld1q_f32, vst1q_f32};

    let vector_length = (values.len() / 4) * 4;
    let (vector_values, tail_values) = values.split_at_mut(vector_length);
    let (vector_residual, tail_residual) = residual.split_at(vector_length);

    for (destination, source) in vector_values
        .chunks_exact_mut(4)
        .zip(vector_residual.chunks_exact(4))
    {
        // SAFETY: cada chunk contiene exactamente cuatro f32 válidos.
        let left = unsafe { vld1q_f32(destination.as_ptr()) };
        // SAFETY: cada chunk contiene exactamente cuatro f32 válidos.
        let right = unsafe { vld1q_f32(source.as_ptr()) };
        let sum = vaddq_f32(left, right);
        // SAFETY: destination es un chunk mutable válido de cuatro f32.
        unsafe { vst1q_f32(destination.as_mut_ptr(), sum) };
    }

    residual_add_scalar(tail_values, tail_residual);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ternary5_dot_dispatch_matches_scalar_for_vector_and_tail_lengths() {
        for length in 0..=257 {
            let weights: Vec<i8> = (0..length)
                .map(|index| match index % 3 {
                    0 => -1,
                    1 => 0,
                    _ => 1,
                })
                .collect();
            let activations: Vec<f32> = (0..length)
                .map(|index| (index as f32 % 37.0) * 0.125 - 2.0)
                .collect();
            let expected = ternary5_dot_scalar(&weights, &activations);
            let actual = ternary5_dot_f32(&weights, &activations);
            let tolerance = 1.0e-4 * expected.abs().max(1.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "backend={:?}, length={length}, actual={actual}, expected={expected}",
                selected_backend()
            );
        }
    }

    #[test]
    fn selected_backend_is_stable_and_supported_by_current_target() {
        let first = selected_backend();
        let second = selected_backend();
        assert_eq!(first, second);

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        assert_eq!(first, SimdBackend::Scalar);
    }

    #[test]
    fn dispatched_add_matches_scalar_for_vector_and_tail_lengths() {
        for length in 0..=41 {
            let mut expected: Vec<f32> =
                (0..length).map(|index| index as f32 * 0.25 - 3.0).collect();
            let mut actual = expected.clone();
            let residual: Vec<f32> = (0..length)
                .map(|index| 2.0 - index as f32 * 0.125)
                .collect();

            residual_add_scalar(&mut expected, &residual);
            residual_add_validated(&mut actual, &residual);

            assert_eq!(actual, expected, "length={length}");
        }
    }

    #[test]
    fn dispatched_add_supports_non_vector_aligned_slice_starts() {
        let mut actual = [99.0_f32; 19];
        let mut expected = [99.0_f32; 19];
        let residual = [0.5_f32; 19];

        residual_add_validated(&mut actual[1..18], &residual[1..18]);
        residual_add_scalar(&mut expected[1..18], &residual[1..18]);

        assert_eq!(actual, expected);
        assert_eq!(actual[0], 99.0);
        assert_eq!(actual[18], 99.0);
    }
}
