//! Primitivas de posición y atención para el decoder de referencia ORION.
//!
//! Estas operaciones procesan un token de consulta contra un prefijo KV ya
//! almacenado. El llamador controla la capacidad de la caché y proporciona
//! todos los buffers temporales. No se realizan asignaciones ni se usa unsafe.

#![forbid(unsafe_code)]

/// Errores de forma y estabilidad numérica de RoPE y atención agrupada.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionError {
    /// Una dimensión es cero, incompatible o su producto desborda.
    InvalidShape,
    /// theta de RoPE debe ser positivo y finito.
    InvalidRopeTheta,
    /// El buffer scratch de scores no cubre todo el contexto activo.
    ScratchTooSmall,
    /// Una entrada contiene NaN o infinito.
    NonFiniteInput,
    /// Una componente rotada no se puede representar como f32 finito.
    NumericOverflow,
}

/// Emparejamiento de coordenadas que utiliza RoPE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeLayout {
    /// Pares adyacentes (x0,y0,x1,y1,...), usado por el decoder ORION v1.
    Interleaved,
    /// Mitades contiguas: x[0..d/2] y y[d/2..d], usado por Qwen2/Llama.
    SplitHalf,
}

/// Aplica Rotary Position Embedding (RoPE) intercalado, conservando la API v1.
pub fn rope_apply_in_place(
    values: &mut [f32],
    heads: usize,
    head_dim: usize,
    position: u32,
    theta: f32,
) -> Result<(), AttentionError> {
    rope_apply_in_place_with_layout(
        values,
        heads,
        head_dim,
        position,
        theta,
        RopeLayout::Interleaved,
    )
}

/// Aplica RoPE in-place al layout indicado.
///
/// `values` usa layout [heads, head_dim]. Para ambos layouts la frecuencia
/// del par i es `theta^(-2*i/head_dim)` y el ángulo `position * frequency`.
/// No reserva memoria y valida todas las salidas antes de modificar el vector.
pub fn rope_apply_in_place_with_layout(
    values: &mut [f32],
    heads: usize,
    head_dim: usize,
    position: u32,
    theta: f32,
    layout: RopeLayout,
) -> Result<(), AttentionError> {
    if heads == 0 || head_dim == 0 || head_dim % 2 != 0 {
        return Err(AttentionError::InvalidShape);
    }
    let expected = heads
        .checked_mul(head_dim)
        .ok_or(AttentionError::InvalidShape)?;
    if values.len() != expected {
        return Err(AttentionError::InvalidShape);
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(AttentionError::InvalidRopeTheta);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(AttentionError::NonFiniteInput);
    }

    let theta = f64::from(theta);
    let max_f32 = f64::from(f32::MAX);
    let half = head_dim / 2;

    // Preflight: un overflow no debe dejar el vector parcialmente rotado.
    for pair in 0..half {
        let exponent = -2.0 * pair as f64 / head_dim as f64;
        let frequency = theta.powf(exponent);
        let angle = f64::from(position) * frequency;
        let (sin, cos) = angle.sin_cos();

        for head in 0..heads {
            let base = head * head_dim;
            let (x_index, y_index) = match layout {
                RopeLayout::Interleaved => (base + pair * 2, base + pair * 2 + 1),
                RopeLayout::SplitHalf => (base + pair, base + pair + half),
            };
            let x = f64::from(values[x_index]);
            let y = f64::from(values[y_index]);
            let rotated_x = x * cos - y * sin;
            let rotated_y = x * sin + y * cos;
            if !rotated_x.is_finite()
                || !rotated_y.is_finite()
                || rotated_x > max_f32
                || rotated_x < -max_f32
                || rotated_y > max_f32
                || rotated_y < -max_f32
            {
                return Err(AttentionError::NumericOverflow);
            }
        }
    }

    for pair in 0..half {
        let exponent = -2.0 * pair as f64 / head_dim as f64;
        let frequency = theta.powf(exponent);
        let angle = f64::from(position) * frequency;
        let (sin, cos) = angle.sin_cos();

        for head in 0..heads {
            let base = head * head_dim;
            let (x_index, y_index) = match layout {
                RopeLayout::Interleaved => (base + pair * 2, base + pair * 2 + 1),
                RopeLayout::SplitHalf => (base + pair, base + pair + half),
            };
            let x = f64::from(values[x_index]);
            let y = f64::from(values[y_index]);
            values[x_index] = (x * cos - y * sin) as f32;
            values[y_index] = (x * sin + y * cos) as f32;
        }
    }

    Ok(())
}

/// Atención causal incremental con Grouped-Query Attention (GQA).
///
/// `query` tiene layout [query_heads, head_dim]. `keys` y `values` contienen
/// únicamente el prefijo causal activo y usan layout [context_len, kv_heads,
/// head_dim]. Para cada grupo de query heads se comparte una cabeza KV:
/// `kv_head = query_head / (query_heads / kv_heads)`.
///
/// `scores` debe tener al menos context_len elementos f64 y se reutiliza entre
/// cabezas. `output` tiene layout [query_heads, head_dim]. La normalización
/// aplica softmax estable sobre el contexto y escala Q·K por 1/sqrt(head_dim).
///
/// Esta API calcula un único token de consulta, no un bloque de prefill. Para
/// respetar causalidad, el llamador debe pasar solo K/V de posiciones anteriores
/// y actuales, nunca posiciones futuras. No modifica la KV cache ni asigna RAM.
/// Dimensiones de una operación GQA incremental.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GqaConfig {
    /// Número de cabezas de consulta.
    pub query_heads: usize,
    /// Número de cabezas de clave/valor.
    pub kv_heads: usize,
    /// Dimensión por cabeza.
    pub head_dim: usize,
    /// Número de posiciones en el prefijo KV activo.
    pub context_len: usize,
}

pub fn grouped_query_attention_f32(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    config: GqaConfig,
    scores: &mut [f64],
    output: &mut [f32],
) -> Result<(), AttentionError> {
    let GqaConfig {
        query_heads,
        kv_heads,
        head_dim,
        context_len,
    } = config;

    if query_heads == 0
        || kv_heads == 0
        || head_dim == 0
        || context_len == 0
        || query_heads % kv_heads != 0
    {
        return Err(AttentionError::InvalidShape);
    }

    let query_len = query_heads
        .checked_mul(head_dim)
        .ok_or(AttentionError::InvalidShape)?;
    let kv_width = kv_heads
        .checked_mul(head_dim)
        .ok_or(AttentionError::InvalidShape)?;
    let cache_len = context_len
        .checked_mul(kv_width)
        .ok_or(AttentionError::InvalidShape)?;
    if query.len() != query_len
        || keys.len() != cache_len
        || values.len() != cache_len
        || output.len() != query_len
    {
        return Err(AttentionError::InvalidShape);
    }
    if scores.len() < context_len {
        return Err(AttentionError::ScratchTooSmall);
    }
    if query.iter().any(|value| !value.is_finite())
        || keys.iter().any(|value| !value.is_finite())
        || values.iter().any(|value| !value.is_finite())
    {
        return Err(AttentionError::NonFiniteInput);
    }

    let heads_per_kv = query_heads / kv_heads;
    let scale = 1.0_f64 / (head_dim as f64).sqrt();

    for query_head in 0..query_heads {
        let kv_head = query_head / heads_per_kv;
        let query_start = query_head * head_dim;
        let query_vector = &query[query_start..query_start + head_dim];

        let mut maximum = f64::NEG_INFINITY;
        for (position, score_slot) in scores.iter_mut().take(context_len).enumerate() {
            let kv_start = position * kv_width + kv_head * head_dim;
            let key_vector = &keys[kv_start..kv_start + head_dim];
            let dot = query_vector
                .iter()
                .zip(key_vector)
                .fold(0.0_f64, |sum, (&q, &k)| sum + f64::from(q) * f64::from(k));
            let score = dot * scale;
            *score_slot = score;
            maximum = maximum.max(score);
        }

        let mut denominator = 0.0_f64;
        for score in scores.iter_mut().take(context_len) {
            *score = (*score - maximum).exp();
            denominator += *score;
        }

        let output_start = query_head * head_dim;
        for dimension in 0..head_dim {
            let mut sum = 0.0_f64;
            for (position, &unnormalized_weight) in scores.iter().take(context_len).enumerate() {
                let kv_index = position * kv_width + kv_head * head_dim + dimension;
                let probability = unnormalized_weight / denominator;
                sum += probability * f64::from(values[kv_index]);
            }
            output[output_start + dimension] = sum as f32;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_at_zero_position_is_identity() {
        let mut values = [1.0_f32, 2.0, -3.0, 4.0];
        let original = values;
        rope_apply_in_place(&mut values, 2, 2, 0, 10_000.0).expect("rope");
        assert_eq!(values, original);
    }

    #[test]
    fn rope_rotates_interleaved_pair_at_position_one() {
        let mut values = [1.0_f32, 0.0];
        rope_apply_in_place(&mut values, 1, 2, 1, 10_000.0).expect("rope");
        assert!((values[0] - 1.0_f32.cos()).abs() < 1.0e-6);
        assert!((values[1] - 1.0_f32.sin()).abs() < 1.0e-6);
    }

    #[test]
    fn rope_split_half_pairs_first_and_second_dimensions() {
        let mut values = [1.0_f32, 0.0, 0.0, 0.0];
        rope_apply_in_place_with_layout(
            &mut values,
            1,
            4,
            1,
            10_000.0,
            RopeLayout::SplitHalf,
        )
        .expect("split-half RoPE");
        assert!((values[0] - 1.0_f32.cos()).abs() < 1.0e-6);
        assert!(values[1].abs() < 1.0e-6);
        assert!((values[2] - 1.0_f32.sin()).abs() < 1.0e-6);
        assert!(values[3].abs() < 1.0e-6);
    }

    #[test]
    fn rope_applies_same_position_to_each_head() {
        let mut values = [1.0_f32, 0.0, 1.0, 0.0];
        rope_apply_in_place(&mut values, 2, 2, 7, 10_000.0).expect("rope");
        assert_eq!(values[0], values[2]);
        assert_eq!(values[1], values[3]);
    }

    #[test]
    fn rope_rejects_invalid_dimensions_and_theta() {
        let mut values = [1.0_f32; 3];
        assert_eq!(
            rope_apply_in_place(&mut values, 1, 3, 0, 10_000.0),
            Err(AttentionError::InvalidShape)
        );
        let mut values = [1.0_f32; 2];
        assert_eq!(
            rope_apply_in_place(&mut values, 1, 2, 0, f32::NAN),
            Err(AttentionError::InvalidRopeTheta)
        );
    }

    #[test]
    fn rope_rejects_non_finite_input_without_modifying_it() {
        let mut values = [1.0_f32, f32::INFINITY];
        let original = values;
        assert_eq!(
            rope_apply_in_place(&mut values, 1, 2, 3, 10_000.0),
            Err(AttentionError::NonFiniteInput)
        );
        assert_eq!(values, original);
    }

    #[test]
    fn rope_rejects_f32_output_overflow_transactionally() {
        let mut values = [f32::MAX, f32::MAX];
        let original = values;
        assert_eq!(
            rope_apply_in_place(&mut values, 1, 2, 1, 10_000.0),
            Err(AttentionError::NumericOverflow)
        );
        assert_eq!(values, original);
    }

    #[test]
    fn gqa_shares_each_kv_head_across_its_query_group() {
        let query = [1.0_f32, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0];
        let keys = [1.0_f32, 0.0, 0.0, 1.0];
        let values = [10.0_f32, 20.0, 30.0, 40.0];
        let mut scores = [0.0_f64; 1];
        let mut output = [0.0_f32; 8];

        grouped_query_attention_f32(
            &query,
            &keys,
            &values,
            GqaConfig {
                query_heads: 4,
                kv_heads: 2,
                head_dim: 2,
                context_len: 1,
            },
            &mut scores,
            &mut output,
        )
        .expect("GQA");

        assert_eq!(output, [10.0, 20.0, 10.0, 20.0, 30.0, 40.0, 30.0, 40.0]);
    }

    #[test]
    fn gqa_softmax_is_stable_for_large_finite_logits() {
        let query = [1.0e20_f32, 0.0];
        let keys = [1.0e20_f32, 0.0, 0.0, 1.0e20_f32];
        let values = [2.0_f32, 4.0, 6.0, 8.0];
        let mut scores = [0.0_f64; 2];
        let mut output = [0.0_f32; 2];

        grouped_query_attention_f32(
            &query,
            &keys,
            &values,
            GqaConfig {
                query_heads: 1,
                kv_heads: 1,
                head_dim: 2,
                context_len: 2,
            },
            &mut scores,
            &mut output,
        )
        .expect("GQA");
        assert!(output[0].is_finite());
        assert!(output[1].is_finite());
        assert!((output[0] - 2.0).abs() < 1.0e-5);
        assert!((output[1] - 4.0).abs() < 1.0e-5);
    }

    #[test]
    fn gqa_rejects_incompatible_shapes() {
        let mut scores = [0.0_f64; 2];
        let mut output = [99.0_f32; 2];
        assert_eq!(
            grouped_query_attention_f32(
                &[1.0, 0.0],
                &[1.0, 0.0],
                &[1.0, 0.0],
                GqaConfig {
                    query_heads: 1,
                    kv_heads: 2,
                    head_dim: 2,
                    context_len: 1,
                },
                &mut scores,
                &mut output
            ),
            Err(AttentionError::InvalidShape)
        );
        assert_eq!(output, [99.0, 99.0]);
    }

    #[test]
    fn gqa_requires_caller_provided_score_scratch() {
        let mut output = [77.0_f32, 77.0];
        assert_eq!(
            grouped_query_attention_f32(
                &[1.0, 0.0],
                &[1.0, 0.0, 0.0, 1.0],
                &[3.0, 4.0, 5.0, 6.0],
                GqaConfig {
                    query_heads: 1,
                    kv_heads: 1,
                    head_dim: 2,
                    context_len: 2,
                },
                &mut [0.0_f64; 1],
                &mut output
            ),
            Err(AttentionError::ScratchTooSmall)
        );
        assert_eq!(output, [77.0, 77.0]);
    }

    #[test]
    fn gqa_rejects_non_finite_inputs_before_writing_output() {
        let mut output = [77.0_f32, 77.0];
        assert_eq!(
            grouped_query_attention_f32(
                &[1.0, 0.0],
                &[1.0, f32::NAN],
                &[3.0, 4.0],
                GqaConfig {
                    query_heads: 1,
                    kv_heads: 1,
                    head_dim: 2,
                    context_len: 1,
                },
                &mut [0.0_f64; 1],
                &mut output
            ),
            Err(AttentionError::NonFiniteInput)
        );
        assert_eq!(output, [77.0, 77.0]);
    }
}
