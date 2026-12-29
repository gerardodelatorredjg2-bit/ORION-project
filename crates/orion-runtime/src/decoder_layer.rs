//! Ejecución de un bloque decoder pre-norm para ORION.
//!
//! Ejecuta un único token en una capa: RMSNorm, Q/K/V, RoPE, escritura KV,
//! GQA causal incremental, proyección de salida y MLP SwiGLU. Los pesos y todos
//! los buffers de trabajo pertenecen al llamador. No reserva memoria.
//!
//! Una capa que no sea la última deja un token pendiente en KvCache. La última
//! capa confirma el token solo después de completar atención, MLP y residuales.
//! Si una capa devuelve error después de escribir K/V, el llamador debe invocar
//! discard_pending_token antes de reintentar la sesión.

#![forbid(unsafe_code)]

use crate::attention::{
    grouped_query_attention_f32, rope_apply_in_place_with_layout, AttentionError, GqaConfig,
    RopeLayout,
};
use crate::kv_cache::{KvCache, KvCacheError};
use crate::linear::{
    matrix_matvec_f32_validated, validate_matrix_weights, LinearError, MatrixWeights,
};
use crate::ops::{residual_add_in_place, rms_norm_f32, silu_mul_in_place, MathError};

/// Parámetros dimensionales y numéricos de un bloque decoder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecoderLayerConfig {
    /// Dimensión del estado residual.
    pub hidden_size: usize,
    /// Número de cabezas de consulta.
    pub query_heads: usize,
    /// Número de cabezas de clave/valor.
    pub kv_heads: usize,
    /// Dimensión de cada cabeza.
    pub head_dim: usize,
    /// Dimensión intermedia del MLP SwiGLU.
    pub intermediate_size: usize,
    /// Epsilon de ambas operaciones RMSNorm.
    pub rms_epsilon: f32,
    /// Base de frecuencias RoPE, normalmente 10000.
    pub rope_theta: f32,
    /// Layout de pares RoPE: intercalado (ORION v1) o split-half (Qwen2/Llama).
    pub rope_layout: RopeLayout,
}

/// Pesos de una capa ORION Decoder Baseline v1.
///
/// Las proyecciones admiten F32 row-major o TERNARY5 empaquetado con una escala
/// F32 por fila. No llevan bias en esta revisión. Q/O usan
/// [hidden_size, hidden_size], K/V [kv_heads*head_dim, hidden_size],
/// Gate/Up [intermediate_size, hidden_size] y Down
/// [hidden_size, intermediate_size]. Q/K/V pueden llevar bias opcional.
#[derive(Debug, Clone, Copy)]
pub struct DecoderLayerWeights<'a> {
    /// Escala aprendida de RMSNorm pre-atención: [hidden_size].
    pub attention_norm: &'a [f32],
    /// Proyección Q: [hidden_size, hidden_size].
    pub query_projection: MatrixWeights<'a>,
    /// Proyección K: [kv_heads*head_dim, hidden_size].
    pub key_projection: MatrixWeights<'a>,
    /// Proyección V: [kv_heads*head_dim, hidden_size].
    pub value_projection: MatrixWeights<'a>,
    /// Bias Q opcional [hidden_size].
    pub query_bias: Option<&'a [f32]>,
    /// Bias K opcional [kv_heads*head_dim].
    pub key_bias: Option<&'a [f32]>,
    /// Bias V opcional [kv_heads*head_dim].
    pub value_bias: Option<&'a [f32]>,
    /// Escala aprendida de RMSNorm pre-MLP: [hidden_size].
    pub ffn_norm: &'a [f32],
    /// Proyección de salida de atención: [hidden_size, hidden_size].
    pub attention_output: MatrixWeights<'a>,
    /// Proyección Gate: [intermediate_size, hidden_size].
    pub gate_projection: MatrixWeights<'a>,
    /// Proyección Up: [intermediate_size, hidden_size].
    pub up_projection: MatrixWeights<'a>,
    /// Proyección Down: [hidden_size, intermediate_size].
    pub down_projection: MatrixWeights<'a>,
}

/// Buffers reutilizables requeridos por el forward de una capa.
///
/// residual/normalized/query/attention tienen longitud hidden_size;
/// key/value, kv_heads*head_dim; gate/up, intermediate_size; scores tiene al
/// menos position+1 elementos. Todos los slices deben ser disjuntos.
pub struct DecoderLayerScratch<'a> {
    /// Copia del estado de entrada para la primera suma residual.
    pub residual: &'a mut [f32],
    /// Buffer temporal para RMSNorm.
    pub normalized: &'a mut [f32],
    /// Q proyectada; después de GQA se reutiliza para la proyección O.
    pub query: &'a mut [f32],
    /// K proyectada y rotada.
    pub key: &'a mut [f32],
    /// V proyectada.
    pub value: &'a mut [f32],
    /// Salida GQA; después se reutiliza como salida del MLP Down.
    pub attention: &'a mut [f32],
    /// Scores f64 reutilizables de atención.
    pub scores: &'a mut [f64],
    /// Activación Gate, convertida in-place en SiLU(Gate)*Up.
    pub gate: &'a mut [f32],
    /// Activación Up.
    pub up: &'a mut [f32],
}

/// Errores de configuración, buffers o kernels de una capa decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoderLayerError {
    /// Dimensiones incompatibles o parámetros numéricos inválidos.
    InvalidConfiguration,
    /// Índice de capa fuera del rango de la KV cache.
    LayerIndexOutOfRange,
    /// La posición no coincide con el contexto actual o excede su capacidad.
    InvalidPosition,
    /// Pesos o scratch con longitudes incorrectas.
    BufferLengthMismatch,
    /// Falló una proyección densa.
    Linear(LinearError),
    /// Falló una operación vectorial.
    Math(MathError),
    /// Falló RoPE o GQA.
    Attention(AttentionError),
    /// Falló la escritura o confirmación de KV.
    Cache(KvCacheError),
}

impl core::fmt::Display for DecoderLayerError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DecoderLayerError {}

impl From<LinearError> for DecoderLayerError {
    fn from(error: LinearError) -> Self {
        Self::Linear(error)
    }
}

impl From<MathError> for DecoderLayerError {
    fn from(error: MathError) -> Self {
        Self::Math(error)
    }
}

impl From<AttentionError> for DecoderLayerError {
    fn from(error: AttentionError) -> Self {
        Self::Attention(error)
    }
}

impl From<KvCacheError> for DecoderLayerError {
    fn from(error: KvCacheError) -> Self {
        Self::Cache(error)
    }
}

/// Ejecuta un token a través de una capa pre-norm del decoder.
///
/// hidden se actualiza solo cuando todos los kernels de la capa han terminado.
/// position debe ser igual a cache.context_len() y las capas se deben invocar
/// en orden ascendente para ese token. La última capa confirma la nueva posición
/// en la caché; las demás dejan la escritura pendiente.
///
/// No incluye embedding inicial, RMSNorm final, proyección de vocabulario,
/// tokenización ni bucle de generación. Una capa no es un modelo conversacional.
pub fn decoder_layer_forward(
    config: DecoderLayerConfig,
    layer_index: usize,
    position: u32,
    weights: DecoderLayerWeights<'_>,
    hidden: &mut [f32],
    scratch: &mut DecoderLayerScratch<'_>,
    cache: &mut KvCache<'_>,
) -> Result<(), DecoderLayerError> {
    decoder_layer_forward_impl(
        config,
        layer_index,
        position,
        weights,
        hidden,
        scratch,
        cache,
        true,
    )
}

/// Ejecuta una capa cuyos pesos ya fueron validados al crear el modelo.
///
/// Esta variante evita recorrer todos los bytes TERNARY5 en cada token. Solo
/// debe llamarse después de una validación completa de cada matriz inmutable.
pub(crate) fn decoder_layer_forward_validated(
    config: DecoderLayerConfig,
    layer_index: usize,
    position: u32,
    weights: DecoderLayerWeights<'_>,
    hidden: &mut [f32],
    scratch: &mut DecoderLayerScratch<'_>,
    cache: &mut KvCache<'_>,
) -> Result<(), DecoderLayerError> {
    decoder_layer_forward_impl(
        config,
        layer_index,
        position,
        weights,
        hidden,
        scratch,
        cache,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn decoder_layer_forward_impl(
    config: DecoderLayerConfig,
    layer_index: usize,
    position: u32,
    weights: DecoderLayerWeights<'_>,
    hidden: &mut [f32],
    scratch: &mut DecoderLayerScratch<'_>,
    cache: &mut KvCache<'_>,
    validate_weights: bool,
) -> Result<(), DecoderLayerError> {
    let hidden_size = config.hidden_size;
    let intermediate_size = config.intermediate_size;

    if hidden_size == 0
        || intermediate_size == 0
        || config.query_heads == 0
        || config.kv_heads == 0
        || config.head_dim == 0
        || config.query_heads % config.kv_heads != 0
        || config.head_dim % 2 != 0
        || !config.rms_epsilon.is_finite()
        || config.rms_epsilon <= 0.0
        || !config.rope_theta.is_finite()
        || config.rope_theta <= 0.0
    {
        return Err(DecoderLayerError::InvalidConfiguration);
    }

    let query_width = config
        .query_heads
        .checked_mul(config.head_dim)
        .ok_or(DecoderLayerError::InvalidConfiguration)?;
    let kv_width = config
        .kv_heads
        .checked_mul(config.head_dim)
        .ok_or(DecoderLayerError::InvalidConfiguration)?;
    if query_width != hidden_size
        || cache.kv_heads() != config.kv_heads
        || cache.head_dim() != config.head_dim
    {
        return Err(DecoderLayerError::InvalidConfiguration);
    }

    if layer_index >= cache.layer_count() {
        return Err(DecoderLayerError::LayerIndexOutOfRange);
    }
    let position_index =
        usize::try_from(position).map_err(|_| DecoderLayerError::InvalidPosition)?;
    let active_context = position_index
        .checked_add(1)
        .ok_or(DecoderLayerError::InvalidPosition)?;
    if position_index != cache.context_len() || active_context > cache.max_context() {
        return Err(DecoderLayerError::InvalidPosition);
    }
    if scratch.scores.len() < active_context {
        return Err(DecoderLayerError::BufferLengthMismatch);
    }

    if hidden.len() != hidden_size
        || scratch.residual.len() != hidden_size
        || scratch.normalized.len() != hidden_size
        || scratch.query.len() != hidden_size
        || scratch.key.len() != kv_width
        || scratch.value.len() != kv_width
        || scratch.attention.len() != hidden_size
        || scratch.gate.len() != intermediate_size
        || scratch.up.len() != intermediate_size
        || weights.attention_norm.len() != hidden_size
        || weights.ffn_norm.len() != hidden_size
    {
        return Err(DecoderLayerError::BufferLengthMismatch);
    }

    if validate_weights {
        validate_projection_bias(weights.query_bias, hidden_size)?;
        validate_projection_bias(weights.key_bias, kv_width)?;
        validate_projection_bias(weights.value_bias, kv_width)?;
        validate_matrix_weights(weights.query_projection, hidden_size, hidden_size)?;
        validate_matrix_weights(weights.key_projection, kv_width, hidden_size)?;
        validate_matrix_weights(weights.value_projection, kv_width, hidden_size)?;
        validate_matrix_weights(weights.attention_output, hidden_size, hidden_size)?;
        validate_matrix_weights(weights.gate_projection, intermediate_size, hidden_size)?;
        validate_matrix_weights(weights.up_projection, intermediate_size, hidden_size)?;
        validate_matrix_weights(weights.down_projection, hidden_size, intermediate_size)?;
    }

    if hidden.iter().any(|value| !value.is_finite()) {
        return Err(DecoderLayerError::Math(MathError::NonFiniteInput));
    }

    scratch.residual.copy_from_slice(hidden);

    // Atención pre-norm y proyecciones Q/K/V.
    rms_norm_f32(
        hidden,
        weights.attention_norm,
        config.rms_epsilon,
        scratch.normalized,
    )?;
    matrix_matvec_f32_validated(
        weights.query_projection,
        hidden_size,
        hidden_size,
        scratch.normalized,
        scratch.query,
    )?;
    matrix_matvec_f32_validated(
        weights.key_projection,
        kv_width,
        hidden_size,
        scratch.normalized,
        scratch.key,
    )?;
    matrix_matvec_f32_validated(
        weights.value_projection,
        kv_width,
        hidden_size,
        scratch.normalized,
        scratch.value,
    )?;

    if let Some(bias) = weights.query_bias {
        residual_add_in_place(scratch.query, bias)?;
    }
    if let Some(bias) = weights.key_bias {
        residual_add_in_place(scratch.key, bias)?;
    }
    if let Some(bias) = weights.value_bias {
        residual_add_in_place(scratch.value, bias)?;
    }

    rope_apply_in_place_with_layout(
        scratch.query,
        config.query_heads,
        config.head_dim,
        position,
        config.rope_theta,
        config.rope_layout,
    )?;
    rope_apply_in_place_with_layout(
        scratch.key,
        config.kv_heads,
        config.head_dim,
        position,
        config.rope_theta,
        config.rope_layout,
    )?;

    let cached = cache.append_layer(layer_index, scratch.key, scratch.value)?;
    grouped_query_attention_f32(
        scratch.query,
        cached.keys,
        cached.values,
        GqaConfig {
            query_heads: config.query_heads,
            kv_heads: config.kv_heads,
            head_dim: config.head_dim,
            context_len: cached.context_len,
        },
        scratch.scores,
        scratch.attention,
    )?;

    // Proyección O y primer residual. query ya no contiene datos necesarios de Q.
    matrix_matvec_f32_validated(
        weights.attention_output,
        hidden_size,
        hidden_size,
        scratch.attention,
        scratch.query,
    )?;
    residual_add_in_place(scratch.query, scratch.residual)?;

    // MLP pre-norm SwiGLU.
    rms_norm_f32(
        scratch.query,
        weights.ffn_norm,
        config.rms_epsilon,
        scratch.normalized,
    )?;
    matrix_matvec_f32_validated(
        weights.gate_projection,
        intermediate_size,
        hidden_size,
        scratch.normalized,
        scratch.gate,
    )?;
    matrix_matvec_f32_validated(
        weights.up_projection,
        intermediate_size,
        hidden_size,
        scratch.normalized,
        scratch.up,
    )?;
    silu_mul_in_place(scratch.gate, scratch.up)?;
    matrix_matvec_f32_validated(
        weights.down_projection,
        hidden_size,
        intermediate_size,
        scratch.gate,
        scratch.attention,
    )?;
    residual_add_in_place(scratch.attention, scratch.query)?;

    // La última capa confirma el token solo después del forward completo.
    if layer_index + 1 == cache.layer_count() {
        cache.commit_token()?;
    }
    hidden.copy_from_slice(scratch.attention);

    Ok(())
}

fn validate_projection_bias(
    bias: Option<&[f32]>,
    expected_len: usize,
) -> Result<(), DecoderLayerError> {
    if let Some(values) = bias {
        if values.len() != expected_len {
            return Err(DecoderLayerError::BufferLengthMismatch);
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(DecoderLayerError::Math(MathError::NonFiniteInput));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_weights<'a>(
        identity: &'a [f32; 4],
        norm: &'a [f32; 2],
        down: &'a [f32; 4],
    ) -> DecoderLayerWeights<'a> {
        DecoderLayerWeights {
            attention_norm: norm,
            query_projection: MatrixWeights::F32(identity),
            key_projection: MatrixWeights::F32(identity),
            value_projection: MatrixWeights::F32(identity),
            query_bias: None,
            key_bias: None,
            value_bias: None,
            ffn_norm: norm,
            attention_output: MatrixWeights::F32(identity),
            gate_projection: MatrixWeights::F32(identity),
            up_projection: MatrixWeights::F32(identity),
            down_projection: MatrixWeights::F32(down),
        }
    }

    fn tiny_config() -> DecoderLayerConfig {
        DecoderLayerConfig {
            hidden_size: 2,
            query_heads: 1,
            kv_heads: 1,
            head_dim: 2,
            intermediate_size: 2,
            rms_epsilon: 1.0e-5,
            rope_theta: 10_000.0,
            rope_layout: RopeLayout::Interleaved,
        }
    }

    #[derive(Default)]
    struct TinyScratch {
        residual: [f32; 2],
        normalized: [f32; 2],
        query: [f32; 2],
        key: [f32; 2],
        value: [f32; 2],
        attention: [f32; 2],
        scores: [f64; 2],
        gate: [f32; 2],
        up: [f32; 2],
    }

    impl TinyScratch {
        fn as_scratch(&mut self) -> DecoderLayerScratch<'_> {
            DecoderLayerScratch {
                residual: &mut self.residual,
                normalized: &mut self.normalized,
                query: &mut self.query,
                key: &mut self.key,
                value: &mut self.value,
                attention: &mut self.attention,
                scores: &mut self.scores,
                gate: &mut self.gate,
                up: &mut self.up,
            }
        }
    }

    #[test]
    fn executes_tiny_decoder_layer_and_commits_cache() {
        let identity = [1.0_f32, 0.0, 0.0, 1.0];
        let norm = [1.0_f32, 1.0];
        let weights = make_weights(&identity, &norm, &identity);
        let mut hidden = [1.0_f32, 0.0];
        let mut buffers = TinyScratch::default();
        let mut scratch = buffers.as_scratch();
        let mut keys = [0.0_f32; 4];
        let mut values = [0.0_f32; 4];
        let mut cache = KvCache::new(&mut keys, &mut values, 1, 2, 1, 2).expect("KV cache");

        decoder_layer_forward(
            tiny_config(),
            0,
            0,
            weights,
            &mut hidden,
            &mut scratch,
            &mut cache,
        )
        .expect("decoder layer");

        assert!(hidden.iter().all(|value| value.is_finite()));
        assert!((3.9..4.2).contains(&hidden[0]));
        assert!(hidden[1].abs() < 1.0e-6);
        assert_eq!(cache.context_len(), 1);
        assert!(!cache.has_pending_token());
    }

    #[test]
    fn qkv_biases_are_added_after_projection_and_before_attention() {
        let identity = [1.0_f32, 0.0, 0.0, 1.0];
        let norm = [1.0_f32, 1.0];
        let base = make_weights(&identity, &norm, &identity);
        let query_bias = [0.25_f32, -0.25];
        let key_bias = [0.5_f32, 0.0];
        let value_bias = [2.0_f32, -1.0];
        let weights = DecoderLayerWeights {
            query_bias: Some(&query_bias),
            key_bias: Some(&key_bias),
            value_bias: Some(&value_bias),
            ..base
        };
        let mut hidden = [1.0_f32, 0.0];
        let mut buffers = TinyScratch::default();
        let mut scratch = buffers.as_scratch();
        let mut keys = [0.0_f32; 4];
        let mut values = [0.0_f32; 4];
        let mut cache = KvCache::new(&mut keys, &mut values, 1, 2, 1, 2).expect("KV cache");

        decoder_layer_forward(
            tiny_config(),
            0,
            0,
            weights,
            &mut hidden,
            &mut scratch,
            &mut cache,
        )
        .expect("decoder layer with QKV biases");

        assert!(hidden.iter().all(|value| value.is_finite()));
        assert_eq!(cache.context_len(), 1);
        drop(cache);
        let expected_value = 1.0_f32 / (1.0_f32 + 1.0e-5).sqrt() + 2.0;
        assert!((values[0] - expected_value).abs() < 1.0e-4);
    }

    #[test]
    fn rejects_qkv_bias_with_incorrect_shape_before_writing_cache() {
        let identity = [1.0_f32, 0.0, 0.0, 1.0];
        let norm = [1.0_f32, 1.0];
        let base = make_weights(&identity, &norm, &identity);
        let short_bias = [0.5_f32];
        let weights = DecoderLayerWeights {
            query_bias: Some(&short_bias),
            ..base
        };
        let original = [1.0_f32, 0.0];
        let mut hidden = original;
        let mut buffers = TinyScratch::default();
        let mut scratch = buffers.as_scratch();
        let mut keys = [0.0_f32; 4];
        let mut values = [0.0_f32; 4];
        let mut cache = KvCache::new(&mut keys, &mut values, 1, 2, 1, 2).expect("KV cache");

        assert_eq!(
            decoder_layer_forward(
                tiny_config(),
                0,
                0,
                weights,
                &mut hidden,
                &mut scratch,
                &mut cache,
            ),
            Err(DecoderLayerError::BufferLengthMismatch)
        );
        assert_eq!(hidden, original);
        assert_eq!(cache.context_len(), 0);
        assert!(!cache.has_pending_token());
    }

    #[test]
    fn non_final_layer_leaves_cache_pending_until_last_layer() {
        let identity = [1.0_f32, 0.0, 0.0, 1.0];
        let norm = [1.0_f32, 1.0];
        let weights = make_weights(&identity, &norm, &identity);
        let mut hidden = [1.0_f32, 0.0];
        let mut buffers = TinyScratch::default();
        let mut scratch = buffers.as_scratch();
        let mut keys = [0.0_f32; 8];
        let mut values = [0.0_f32; 8];
        let mut cache = KvCache::new(&mut keys, &mut values, 2, 2, 1, 2).expect("KV cache");

        decoder_layer_forward(
            tiny_config(),
            0,
            0,
            weights,
            &mut hidden,
            &mut scratch,
            &mut cache,
        )
        .expect("first layer");
        assert_eq!(cache.context_len(), 0);
        assert!(cache.has_pending_token());

        decoder_layer_forward(
            tiny_config(),
            1,
            0,
            weights,
            &mut hidden,
            &mut scratch,
            &mut cache,
        )
        .expect("second layer");
        assert_eq!(cache.context_len(), 1);
        assert!(!cache.has_pending_token());
        assert!(hidden.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn mlp_overflow_keeps_hidden_unmodified_and_cache_discardable() {
        let identity = [1.0_f32, 0.0, 0.0, 1.0];
        let norm = [1.0_f32, 1.0];
        let huge_down = [f32::MAX, 0.0, 0.0, 1.0];
        let weights = make_weights(&identity, &norm, &huge_down);
        let original = [1.0_f32, 0.0];
        let mut hidden = original;
        let mut buffers = TinyScratch::default();
        let mut scratch = buffers.as_scratch();
        let mut keys = [0.0_f32; 4];
        let mut values = [0.0_f32; 4];
        let mut cache = KvCache::new(&mut keys, &mut values, 1, 2, 1, 2).expect("KV cache");

        assert_eq!(
            decoder_layer_forward(
                tiny_config(),
                0,
                0,
                weights,
                &mut hidden,
                &mut scratch,
                &mut cache,
            ),
            Err(DecoderLayerError::Linear(LinearError::NumericOverflow))
        );
        assert_eq!(hidden, original);
        assert_eq!(cache.context_len(), 0);
        assert!(cache.has_pending_token());
        cache.discard_pending_token();
        assert!(!cache.has_pending_token());
    }
}
