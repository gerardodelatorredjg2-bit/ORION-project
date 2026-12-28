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
            let mut expected: Vec<f32> = (0..length)
                .map(|index| index as f32 * 0.25 - 3.0)
                .collect();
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
