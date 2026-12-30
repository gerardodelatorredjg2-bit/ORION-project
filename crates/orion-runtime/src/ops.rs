//! Operaciones vectoriales de referencia para el runtime ORION.
//!
//! Todas las operaciones trabajan sobre slices proporcionados por el llamador.
//! No crean tensores temporales ni dependen de una GPU o crates externos.

#![forbid(unsafe_code)]

use crate::linear::bf16_to_f32;
use orx_format::codec::{decode_ternary5_group, ternary5_encoded_len, Ternary5Error};

/// Errores de dimensiones y estabilidad numérica de las operaciones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathError {
    /// Una entrada está vacía o las dimensiones no coinciden.
    InvalidLength,
    /// El epsilon de RMSNorm debe ser positivo y finito.
    InvalidEpsilon,
    /// Una entrada contiene NaN o infinito.
    NonFiniteInput,
    /// Una operación produjo un resultado no representable como f32 finito.
    NumericOverflow,
    /// El ID de token está fuera del vocabulario.
    TokenOutOfRange,
    /// La codificación TERNARY5 contiene códigos o padding inválidos.
    Ternary5(Ternary5Error),
}

/// RMSNorm sobre un vector, con escala aprendida.
///
/// Calcula input[i] * rsqrt(mean(input * input) + epsilon) * scale[i].
/// Todos los buffers deben tener la misma longitud. No realiza asignaciones.
pub fn rms_norm_f32(
    input: &[f32],
    scale: &[f32],
    epsilon: f32,
    output: &mut [f32],
) -> Result<(), MathError> {
    if input.is_empty() || scale.len() != input.len() || output.len() != input.len() {
        return Err(MathError::InvalidLength);
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(MathError::InvalidEpsilon);
    }

    let mut sum_squares = 0.0_f32;
    for (&value, &weight) in input.iter().zip(scale) {
        if !value.is_finite() || !weight.is_finite() {
            return Err(MathError::NonFiniteInput);
        }
        sum_squares += value * value;
    }

    if !sum_squares.is_finite() {
        return Err(MathError::NumericOverflow);
    }

    let mean_square = sum_squares / input.len() as f32;
    let denominator = mean_square + epsilon;
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(MathError::NumericOverflow);
    }

    let inverse_rms = 1.0 / denominator.sqrt();
    if !inverse_rms.is_finite() {
        return Err(MathError::NumericOverflow);
    }

    // Preflight: los errores numéricos no deben dejar una salida parcialmente escrita.
    for (&value, &weight) in input.iter().zip(scale) {
        if !(value * inverse_rms * weight).is_finite() {
            return Err(MathError::NumericOverflow);
        }
    }

    for ((&value, &weight), output_value) in input.iter().zip(scale).zip(output.iter_mut()) {
        *output_value = value * inverse_rms * weight;
    }

    Ok(())
}

/// Aplica una compuerta SiLU por un vector Up, en el buffer de gate.
///
/// Calcula SiLU(gate[i]) * up[i], donde SiLU(x) = x * sigmoid(x).
/// Es una primitiva fused de tipo SwiGLU. No crea un vector intermedio.
pub fn silu_mul_in_place(gate: &mut [f32], up: &[f32]) -> Result<(), MathError> {
    if gate.len() != up.len() {
        return Err(MathError::InvalidLength);
    }

    // Valida todo antes de tocar el buffer, para mantener semántica transaccional.
    for (&value, &up_value) in gate.iter().zip(up) {
        if !value.is_finite() || !up_value.is_finite() {
            return Err(MathError::NonFiniteInput);
        }
        if !silu_product(value, up_value).is_finite() {
            return Err(MathError::NumericOverflow);
        }
    }

    for (gate_value, &up_value) in gate.iter_mut().zip(up) {
        *gate_value = silu_product(*gate_value, up_value);
    }

    Ok(())
}

#[inline]
fn silu_product(value: f32, up_value: f32) -> f32 {
    let sigmoid = 1.0 / (1.0 + (-value).exp());
    (value * sigmoid) * up_value
}

/// Softmax estable in-place.
///
/// Resta el máximo antes de calcular exponentes para evitar overflow. Rechaza
/// vectores vacíos y entradas no finitas. No necesita un buffer auxiliar.
pub fn softmax_in_place(values: &mut [f32]) -> Result<(), MathError> {
    if values.is_empty() {
        return Err(MathError::InvalidLength);
    }

    let mut maximum = f32::NEG_INFINITY;
    for &value in values.iter() {
        if !value.is_finite() {
            return Err(MathError::NonFiniteInput);
        }
        maximum = maximum.max(value);
    }

    let mut sum = 0.0_f32;
    for value in values.iter_mut() {
        *value = (*value - maximum).exp();
        sum += *value;
    }

    if !sum.is_finite() || sum <= 0.0 {
        return Err(MathError::NumericOverflow);
    }

    for value in values.iter_mut() {
        *value /= sum;
    }

    Ok(())
}

/// Suma residual in-place: values[i] += residual[i].
pub fn residual_add_in_place(values: &mut [f32], residual: &[f32]) -> Result<(), MathError> {
    if values.len() != residual.len() {
        return Err(MathError::InvalidLength);
    }

    for (&value, &residual_value) in values.iter().zip(residual) {
        if !value.is_finite() || !residual_value.is_finite() {
            return Err(MathError::NonFiniteInput);
        }
        if !(value + residual_value).is_finite() {
            return Err(MathError::NumericOverflow);
        }
    }

    crate::simd::residual_add_validated(values, residual);
    Ok(())
}

/// Copia un embedding desde una tabla row-major a un buffer del llamador.
///
/// La tabla debe contener exactamente vocabulary_size * embedding_size valores.
pub fn embedding_lookup_f32(
    table: &[f32],
    vocabulary_size: usize,
    embedding_size: usize,
    token_id: usize,
    output: &mut [f32],
) -> Result<(), MathError> {
    if vocabulary_size == 0 || embedding_size == 0 || output.len() != embedding_size {
        return Err(MathError::InvalidLength);
    }

    let expected_len = vocabulary_size
        .checked_mul(embedding_size)
        .ok_or(MathError::InvalidLength)?;
    if table.len() != expected_len {
        return Err(MathError::InvalidLength);
    }
    if token_id >= vocabulary_size {
        return Err(MathError::TokenOutOfRange);
    }

    let start = token_id
        .checked_mul(embedding_size)
        .ok_or(MathError::InvalidLength)?;
    let end = start
        .checked_add(embedding_size)
        .ok_or(MathError::InvalidLength)?;
    let embedding = table.get(start..end).ok_or(MathError::InvalidLength)?;
    if embedding.iter().any(|value| !value.is_finite()) {
        return Err(MathError::NonFiniteInput);
    }
    output.copy_from_slice(embedding);

    Ok(())
}

/// Copia una fila de embeddings BF16 a un vector de trabajo F32.
///
/// La tabla permanece en BF16; solo el embedding seleccionado se convierte
/// para alimentar las operaciones actuales del decoder.
pub fn embedding_lookup_bf16_f32(
    table: &[u16],
    vocabulary_size: usize,
    embedding_size: usize,
    token_id: usize,
    output: &mut [f32],
) -> Result<(), MathError> {
    if vocabulary_size == 0 || embedding_size == 0 || output.len() != embedding_size {
        return Err(MathError::InvalidLength);
    }
    let expected_len = vocabulary_size
        .checked_mul(embedding_size)
        .ok_or(MathError::InvalidLength)?;
    if table.len() != expected_len {
        return Err(MathError::InvalidLength);
    }
    if token_id >= vocabulary_size {
        return Err(MathError::TokenOutOfRange);
    }
    let start = token_id
        .checked_mul(embedding_size)
        .ok_or(MathError::InvalidLength)?;
    let end = start
        .checked_add(embedding_size)
        .ok_or(MathError::InvalidLength)?;
    let embedding = table.get(start..end).ok_or(MathError::InvalidLength)?;
    if embedding
        .iter()
        .any(|weight| !bf16_to_f32(*weight).is_finite())
    {
        return Err(MathError::NonFiniteInput);
    }
    for (target, &weight) in output.iter_mut().zip(embedding) {
        *target = bf16_to_f32(weight);
    }
    Ok(())
}

/// Copia un embedding TERNARY5 sin expandir la tabla.
///
/// Se usa una escala F32 por fila/token. La validez de todo el flujo packed
/// se comprueba al construir el modelo; aquí solo se leen los grupos usados.
pub fn embedding_lookup_ternary5_f32(
    packed: &[u8],
    row_scales: &[f32],
    vocabulary_size: usize,
    embedding_size: usize,
    token_id: usize,
    output: &mut [f32],
) -> Result<(), MathError> {
    if vocabulary_size == 0 || embedding_size == 0 || output.len() != embedding_size {
        return Err(MathError::InvalidLength);
    }
    let elements = vocabulary_size
        .checked_mul(embedding_size)
        .ok_or(MathError::InvalidLength)?;
    let expected_bytes = ternary5_encoded_len(elements).ok_or(MathError::InvalidLength)?;
    if packed.len() != expected_bytes || row_scales.len() != vocabulary_size {
        return Err(MathError::InvalidLength);
    }
    if token_id >= vocabulary_size {
        return Err(MathError::TokenOutOfRange);
    }
    let scale = row_scales[token_id];
    if !scale.is_finite() {
        return Err(MathError::NonFiniteInput);
    }

    let row_start = token_id
        .checked_mul(embedding_size)
        .ok_or(MathError::InvalidLength)?;
    let row_end = row_start
        .checked_add(embedding_size)
        .ok_or(MathError::InvalidLength)?;
    let first_group = row_start / 5;
    let end_group = ternary5_encoded_len(row_end).ok_or(MathError::InvalidLength)?;

    // Valida todos los grupos de la fila antes de modificar el embedding.
    for code in packed.iter().take(end_group).skip(first_group) {
        decode_ternary5_group(*code).map_err(MathError::Ternary5)?;
    }
    for (group_index, code) in packed.iter().enumerate().take(end_group).skip(first_group) {
        let decoded = decode_ternary5_group(*code).map_err(MathError::Ternary5)?;
        let group_start = group_index * 5;
        for (position, weight) in decoded.into_iter().enumerate() {
            let global_index = group_start + position;
            if (row_start..row_end).contains(&global_index) {
                let column = global_index - row_start;
                let value = f32::from(weight) * scale;
                if !value.is_finite() {
                    return Err(MathError::NumericOverflow);
                }
                output[column] = value;
            }
        }
    }
    Ok(())
}

/// Índice del valor máximo. En caso de empate devuelve el primer índice.
pub fn argmax_f32(values: &[f32]) -> Result<usize, MathError> {
    let (&first, rest) = values.split_first().ok_or(MathError::InvalidLength)?;
    if !first.is_finite() {
        return Err(MathError::NonFiniteInput);
    }

    let mut best_index = 0_usize;
    let mut best_value = first;

    for (offset, &value) in rest.iter().enumerate() {
        if !value.is_finite() {
            return Err(MathError::NonFiniteInput);
        }
        if value > best_value {
            best_value = value;
            best_index = offset + 1;
        }
    }

    Ok(best_index)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual={actual}, expected={expected}, tolerance={tolerance}"
        );
    }

    #[test]
    fn rms_norm_matches_reference_values() {
        let input = [3.0_f32, 4.0];
        let scale = [1.0_f32, 1.0];
        let mut output = [0.0_f32; 2];

        rms_norm_f32(&input, &scale, 1.0e-6, &mut output).expect("rms norm");

        assert_close(output[0], 0.8485281, 1.0e-5);
        assert_close(output[1], 1.1313708, 1.0e-5);
    }

    #[test]
    fn rms_norm_rejects_bad_shapes_epsilon_and_non_finite_input() {
        assert_eq!(
            rms_norm_f32(&[1.0], &[1.0, 2.0], 1.0e-6, &mut [0.0]),
            Err(MathError::InvalidLength)
        );
        assert_eq!(
            rms_norm_f32(&[1.0], &[1.0], 0.0, &mut [0.0]),
            Err(MathError::InvalidEpsilon)
        );
        assert_eq!(
            rms_norm_f32(&[f32::NAN], &[1.0], 1.0e-6, &mut [0.0]),
            Err(MathError::NonFiniteInput)
        );
    }

    #[test]
    fn silu_multiply_matches_reference_values() {
        let mut gate = [0.0_f32, 1.0, -1.0];
        let up = [2.0_f32, 2.0, 2.0];

        silu_mul_in_place(&mut gate, &up).expect("silu multiply");

        assert_close(gate[0], 0.0, 1.0e-6);
        assert_close(gate[1], 1.4621172, 1.0e-5);
        assert_close(gate[2], -0.5378828, 1.0e-5);
    }

    #[test]
    fn silu_multiply_rejects_shape_and_non_finite_input() {
        assert_eq!(
            silu_mul_in_place(&mut [1.0], &[1.0, 2.0]),
            Err(MathError::InvalidLength)
        );
        assert_eq!(
            silu_mul_in_place(&mut [f32::INFINITY], &[1.0]),
            Err(MathError::NonFiniteInput)
        );
    }

    #[test]
    fn rms_norm_does_not_partially_write_output_on_overflow() {
        let mut output = [17.0_f32, 19.0];
        assert_eq!(
            rms_norm_f32(&[0.0, 1.0], &[1.0, f32::MAX], 1.0e-6, &mut output),
            Err(MathError::NumericOverflow)
        );
        assert_eq!(output, [17.0, 19.0]);
    }

    #[test]
    fn silu_multiply_does_not_partially_modify_gate_on_overflow() {
        let mut gate = [0.0_f32, 100.0];
        let original = gate;
        assert_eq!(
            silu_mul_in_place(&mut gate, &[1.0, f32::MAX]),
            Err(MathError::NumericOverflow)
        );
        assert_eq!(gate, original);
    }

    #[test]
    fn softmax_is_stable_for_large_logits() {
        let mut values = [1000.0_f32, 1001.0];

        softmax_in_place(&mut values).expect("softmax");

        assert_close(values[0], 0.26894143, 1.0e-5);
        assert_close(values[1], 0.7310586, 1.0e-5);
        assert_close(values[0] + values[1], 1.0, 1.0e-6);
    }

    #[test]
    fn softmax_rejects_empty_and_non_finite_inputs() {
        assert_eq!(softmax_in_place(&mut []), Err(MathError::InvalidLength));
        assert_eq!(
            softmax_in_place(&mut [0.0, f32::NAN]),
            Err(MathError::NonFiniteInput)
        );
    }

    #[test]
    fn residual_add_updates_the_destination_in_place() {
        let mut values = [1.0_f32, 2.0, 3.0];

        residual_add_in_place(&mut values, &[4.0, 5.0, 6.0]).expect("residual add");

        assert_eq!(values, [5.0, 7.0, 9.0]);
    }

    #[test]
    fn residual_add_rejects_mismatched_shapes_and_overflow() {
        assert_eq!(
            residual_add_in_place(&mut [1.0], &[1.0, 2.0]),
            Err(MathError::InvalidLength)
        );
        let mut values = [f32::MAX];
        assert_eq!(
            residual_add_in_place(&mut values, &[f32::MAX]),
            Err(MathError::NumericOverflow)
        );
        assert_eq!(values, [f32::MAX]);
    }

    #[test]
    fn bf16_embedding_lookup_converts_only_the_selected_row() {
        let table = [0x3f80_u16, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0];
        let mut output = [0.0_f32; 3];
        embedding_lookup_bf16_f32(&table, 2, 3, 1, &mut output)
            .expect("BF16 embedding lookup");
        assert_eq!(output, [4.0, 5.0, 6.0]);

        let mut unchanged = [11.0_f32; 3];
        assert_eq!(
            embedding_lookup_bf16_f32(&table, 2, 3, 2, &mut unchanged),
            Err(MathError::TokenOutOfRange)
        );
        assert_eq!(unchanged, [11.0; 3]);
    }

    #[test]
    fn embedding_lookup_copies_one_row_without_allocating() {
        let table = [0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0];
        let mut output = [0.0_f32; 2];

        embedding_lookup_f32(&table, 3, 2, 2, &mut output).expect("embedding lookup");

        assert_eq!(output, [4.0, 5.0]);
    }

    #[test]
    fn bf16_embedding_lookup_rejects_non_finite_values_without_partial_output() {
        let table = [0x3f80_u16, 0x7f80];
        let mut output = [7.0_f32; 2];
        assert_eq!(
            embedding_lookup_bf16_f32(&table, 1, 2, 0, &mut output),
            Err(MathError::NonFiniteInput)
        );
        assert_eq!(output, [7.0; 2]);
    }

    #[test]
    fn embedding_lookup_rejects_invalid_id_dimensions_and_values() {
        assert_eq!(
            embedding_lookup_f32(&[0.0; 6], 3, 2, 3, &mut [0.0; 2]),
            Err(MathError::TokenOutOfRange)
        );
        assert_eq!(
            embedding_lookup_f32(&[0.0; 5], 3, 2, 1, &mut [0.0; 2]),
            Err(MathError::InvalidLength)
        );
        assert_eq!(
            embedding_lookup_f32(&[0.0, f32::NAN], 1, 2, 0, &mut [0.0; 2]),
            Err(MathError::NonFiniteInput)
        );
    }

    #[test]
    fn argmax_returns_first_maximum_and_rejects_bad_values() {
        assert_eq!(argmax_f32(&[1.0, 3.0, 3.0, 2.0]), Ok(1));
        assert_eq!(argmax_f32(&[]), Err(MathError::InvalidLength));
        assert_eq!(
            argmax_f32(&[1.0, f32::INFINITY]),
            Err(MathError::NonFiniteInput)
        );
    }
}
