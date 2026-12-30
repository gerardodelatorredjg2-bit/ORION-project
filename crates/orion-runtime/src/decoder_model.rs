//! Modelo decoder completo de referencia para ORION.
//!
//! Este módulo une embedding, todas las capas decoder, RMSNorm final y la
//! cabeza de vocabulario con embeddings compartidos. La sesión implementa
//! AutoregressiveModel y mantiene KV en buffers externos de capacidad fija.
//! Los pesos se suministran como slices validados; la carga ORX y el tokenizer
//! siguen siendo responsabilidades de capas superiores.
//
//! No contiene pesos entrenados ni promete calidad conversacional.

#![forbid(unsafe_code)]

use core::fmt;

use crate::decoder_layer::{
    decoder_layer_forward_validated, DecoderLayerConfig, DecoderLayerError, DecoderLayerScratch,
    DecoderLayerWeights,
};
use crate::generation::AutoregressiveModel;
use crate::kv_cache::{kv_cache_required_elements, KvCache, KvCacheError};
use crate::linear::{
    matrix_matvec_f32_validated, validate_matrix_weights, LinearError, MatrixWeights,
};
use crate::ops::{
    embedding_lookup_bf16_f32, embedding_lookup_f32, embedding_lookup_ternary5_f32, rms_norm_f32,
    MathError,
};

/// Configuración global de una pila ORION Decoder Baseline v1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecoderModelConfig {
    /// Dimensiones y parámetros compartidos por cada capa.
    pub layer: DecoderLayerConfig,
    /// Cantidad de filas de la tabla de embedding y de logits.
    pub vocabulary_size: usize,
    /// Contexto máximo de la KV cache, en tokens.
    pub max_context: usize,
}

/// Pesos de la pila decoder.
///
/// token_embeddings también se usa como matriz LM head (pesos compartidos).
/// Las matrices pueden ser F32 row-major o TERNARY5 packed con escala F32 por fila;
/// las normas permanecen como slices F32 prestados durante la vida del modelo.
#[derive(Debug, Clone, Copy)]
pub struct DecoderModelWeights<'a> {
    /// Tabla [vocabulary_size, hidden_size].
    pub token_embeddings: MatrixWeights<'a>,
    /// Escala RMSNorm final [hidden_size].
    pub final_norm: &'a [f32],
    /// Pesos de capa en orden de ejecución, longitud layer_count.
    pub layers: &'a [DecoderLayerWeights<'a>],
}

/// Buffers temporales reutilizables de una sesión decoder.
///
/// Todos los slices deben tener almacenamiento disjunto. Ningún método reserva
/// memoria ni cambia la capacidad de estos buffers.
pub struct DecoderModelScratch<'a> {
    /// Estado residual actual [hidden_size].
    pub hidden: &'a mut [f32],
    /// Salida de la RMSNorm final [hidden_size].
    pub final_normalized: &'a mut [f32],
    /// Scratch reutilizado por cada capa de la pila.
    pub layer: DecoderLayerScratch<'a>,
}

/// Modelo decoder inmutable que puede crear varias sesiones independientes.
#[derive(Debug, Clone, Copy)]
pub struct OrionDecoder<'a> {
    config: DecoderModelConfig,
    weights: DecoderModelWeights<'a>,
}

/// Sesión autoregresiva con estado KV propio y buffers prestados.
pub struct OrionDecoderSession<'model, 'weights, 'buffers> {
    model: &'model OrionDecoder<'weights>,
    cache: KvCache<'buffers>,
    scratch: DecoderModelScratch<'buffers>,
}

/// Errores de validación o ejecución de una pila decoder completa.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoderModelError {
    /// La configuración global o de las capas es inconsistente.
    InvalidConfiguration,
    /// Las formas de pesos o buffers scratch no coinciden con la configuración.
    BufferLengthMismatch,
    /// Un peso contiene NaN o infinito.
    NonFiniteWeights,
    /// El prompt no contiene ningún token.
    EmptyPrompt,
    /// Un token de entrada queda fuera del vocabulario.
    TokenOutOfRange,
    /// El contexto está lleno o el prompt excede su capacidad.
    ContextFull,
    /// Una operación vectorial falló.
    Math(MathError),
    /// Una proyección densa falló.
    Linear(LinearError),
    /// Una capa decoder falló.
    Layer(DecoderLayerError),
    /// La KV cache falló.
    Cache(KvCacheError),
}

impl fmt::Display for DecoderModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DecoderModelError {}

impl From<MathError> for DecoderModelError {
    fn from(error: MathError) -> Self {
        Self::Math(error)
    }
}

impl From<LinearError> for DecoderModelError {
    fn from(error: LinearError) -> Self {
        Self::Linear(error)
    }
}

impl From<DecoderLayerError> for DecoderModelError {
    fn from(error: DecoderLayerError) -> Self {
        Self::Layer(error)
    }
}

impl From<KvCacheError> for DecoderModelError {
    fn from(error: KvCacheError) -> Self {
        Self::Cache(error)
    }
}

impl<'weights> OrionDecoder<'weights> {
    /// Valida dimensiones y todos los pesos una sola vez al crear el modelo.
    ///
    /// La función no copia ni reserva almacenamiento. El llamador debe
    /// conservar los slices de pesos mientras el modelo o sus sesiones existan.
    pub fn new(
        config: DecoderModelConfig,
        weights: DecoderModelWeights<'weights>,
    ) -> Result<Self, DecoderModelError> {
        validate_config(config, weights)?;
        Ok(Self { config, weights })
    }

    /// Configuración validada del modelo.
    pub fn config(&self) -> DecoderModelConfig {
        self.config
    }

    /// Número de capas del modelo.
    pub fn layer_count(&self) -> usize {
        self.weights.layers.len()
    }

    /// Crea una sesión con KV cache y scratch aportados por el llamador.
    ///
    /// Cada buffer K/V debe contener exactamente
    /// layer_count * max_context * kv_heads * head_dim elementos F32.
    /// Los slices de KV y scratch no deben solaparse entre sí.
    pub fn create_session<'model, 'buffers>(
        &'model self,
        keys: &'buffers mut [f32],
        values: &'buffers mut [f32],
        scratch: DecoderModelScratch<'buffers>,
    ) -> Result<OrionDecoderSession<'model, 'weights, 'buffers>, DecoderModelError> {
        validate_scratch(self.config, &scratch)?;

        let cache = KvCache::new(
            keys,
            values,
            self.weights.layers.len(),
            self.config.max_context,
            self.config.layer.kv_heads,
            self.config.layer.head_dim,
        )?;

        Ok(OrionDecoderSession {
            model: self,
            cache,
            scratch,
        })
    }
}

impl OrionDecoderSession<'_, '_, '_> {
    /// Número de tokens confirmados en el estado de esta sesión.
    pub fn context_len(&self) -> usize {
        self.cache.context_len()
    }

    /// Capacidad máxima de contexto de la sesión.
    pub fn max_context(&self) -> usize {
        self.cache.max_context()
    }

    /// Reinicia el contexto sin borrar ni reasignar los buffers KV.
    pub fn reset_session(&mut self) {
        self.cache.reset();
    }

    fn forward_token(
        &mut self,
        token_id: u32,
        logits: &mut [f32],
    ) -> Result<(), DecoderModelError> {
        let vocabulary_size = self.model.config.vocabulary_size;
        if token_id as u64 >= vocabulary_size as u64 {
            return Err(DecoderModelError::TokenOutOfRange);
        }
        if logits.len() != vocabulary_size {
            return Err(DecoderModelError::BufferLengthMismatch);
        }
        if self.cache.context_len() >= self.model.config.max_context {
            return Err(DecoderModelError::ContextFull);
        }

        let result = self.forward_token_inner(token_id, logits);
        if result.is_err() {
            // Si una capa deja escrituras parciales, o el head falla después del
            // commit de KV, se descarta toda la sesión para evitar estado ambiguo.
            self.cache.reset();
        }
        result
    }

    fn forward_token_inner(
        &mut self,
        token_id: u32,
        logits: &mut [f32],
    ) -> Result<(), DecoderModelError> {
        let config = self.model.config;
        let position =
            u32::try_from(self.cache.context_len()).map_err(|_| DecoderModelError::ContextFull)?;
        let hidden_size = config.layer.hidden_size;

        match self.model.weights.token_embeddings {
            MatrixWeights::F32(table) => embedding_lookup_f32(
                table,
                config.vocabulary_size,
                hidden_size,
                token_id as usize,
                self.scratch.hidden,
            )?,
            MatrixWeights::Bf16(table) => embedding_lookup_bf16_f32(
                table,
                config.vocabulary_size,
                hidden_size,
                token_id as usize,
                self.scratch.hidden,
            )?,
            MatrixWeights::Ternary5 { packed, row_scales } => embedding_lookup_ternary5_f32(
                packed,
                row_scales,
                config.vocabulary_size,
                hidden_size,
                token_id as usize,
                self.scratch.hidden,
            )?,
        }

        for (layer_index, layer_weights) in self.model.weights.layers.iter().enumerate() {
            decoder_layer_forward_validated(
                config.layer,
                layer_index,
                position,
                *layer_weights,
                self.scratch.hidden,
                &mut self.scratch.layer,
                &mut self.cache,
            )?;
        }

        rms_norm_f32(
            self.scratch.hidden,
            self.model.weights.final_norm,
            config.layer.rms_epsilon,
            self.scratch.final_normalized,
        )?;

        // LM head tied: reutiliza la matriz de embeddings sin almacenar otra copia.
        matrix_matvec_f32_validated(
            self.model.weights.token_embeddings,
            config.vocabulary_size,
            hidden_size,
            self.scratch.final_normalized,
            logits,
        )?;

        Ok(())
    }
}

impl AutoregressiveModel for OrionDecoderSession<'_, '_, '_> {
    type Error = DecoderModelError;

    fn vocab_size(&self) -> usize {
        self.model.config.vocabulary_size
    }

    fn reset(&mut self) {
        self.cache.reset();
    }

    fn prefill(&mut self, prompt: &[u32], logits: &mut [f32]) -> Result<(), Self::Error> {
        self.cache.reset();

        if prompt.is_empty() {
            return Err(DecoderModelError::EmptyPrompt);
        }
        if prompt.len() > self.model.config.max_context {
            return Err(DecoderModelError::ContextFull);
        }
        if logits.len() != self.model.config.vocabulary_size {
            return Err(DecoderModelError::BufferLengthMismatch);
        }
        if prompt
            .iter()
            .any(|token_id| *token_id as u64 >= self.model.config.vocabulary_size as u64)
        {
            return Err(DecoderModelError::TokenOutOfRange);
        }

        for &token_id in prompt {
            self.forward_token(token_id, logits)?;
        }
        Ok(())
    }

    fn advance(&mut self, token_id: u32, logits: &mut [f32]) -> Result<(), Self::Error> {
        self.forward_token(token_id, logits)
    }
}

fn validate_config(
    config: DecoderModelConfig,
    weights: DecoderModelWeights<'_>,
) -> Result<(), DecoderModelError> {
    let layer = config.layer;
    if config.vocabulary_size == 0
        || config.vocabulary_size > u32::MAX as usize
        || config.max_context == 0
        || config.max_context > u32::MAX as usize
        || weights.layers.is_empty()
        || layer.hidden_size == 0
        || layer.intermediate_size == 0
        || layer.query_heads == 0
        || layer.kv_heads == 0
        || layer.head_dim == 0
        || layer.query_heads % layer.kv_heads != 0
        || layer.query_heads.checked_mul(layer.head_dim) != Some(layer.hidden_size)
        || layer.head_dim % 2 != 0
        || !layer.rms_epsilon.is_finite()
        || layer.rms_epsilon <= 0.0
        || !layer.rope_theta.is_finite()
        || layer.rope_theta <= 0.0
    {
        return Err(DecoderModelError::InvalidConfiguration);
    }

    let hidden = layer.hidden_size;
    let kv_width = layer
        .kv_heads
        .checked_mul(layer.head_dim)
        .ok_or(DecoderModelError::InvalidConfiguration)?;
    if weights.final_norm.len() != hidden {
        return Err(DecoderModelError::BufferLengthMismatch);
    }
    if !all_finite(weights.final_norm) {
        return Err(DecoderModelError::NonFiniteWeights);
    }
    validate_model_matrix(weights.token_embeddings, config.vocabulary_size, hidden)?;

    for layer_weights in weights.layers {
        if layer_weights.attention_norm.len() != hidden || layer_weights.ffn_norm.len() != hidden {
            return Err(DecoderModelError::BufferLengthMismatch);
        }
        if !all_finite(layer_weights.attention_norm) || !all_finite(layer_weights.ffn_norm) {
            return Err(DecoderModelError::NonFiniteWeights);
        }
        validate_model_bias(layer_weights.query_bias, hidden)?;
        validate_model_bias(layer_weights.key_bias, kv_width)?;
        validate_model_bias(layer_weights.value_bias, kv_width)?;
        validate_model_matrix(layer_weights.query_projection, hidden, hidden)?;
        validate_model_matrix(layer_weights.key_projection, kv_width, hidden)?;
        validate_model_matrix(layer_weights.value_projection, kv_width, hidden)?;
        validate_model_matrix(layer_weights.attention_output, hidden, hidden)?;
        validate_model_matrix(
            layer_weights.gate_projection,
            layer.intermediate_size,
            hidden,
        )?;
        validate_model_matrix(layer_weights.up_projection, layer.intermediate_size, hidden)?;
        validate_model_matrix(
            layer_weights.down_projection,
            hidden,
            layer.intermediate_size,
        )?;
    }

    // Comprueba también los productos de la caché antes de crear una sesión.
    kv_cache_required_elements(
        weights.layers.len(),
        config.max_context,
        layer.kv_heads,
        layer.head_dim,
    )?;

    Ok(())
}

fn validate_model_matrix(
    weights: MatrixWeights<'_>,
    rows: usize,
    columns: usize,
) -> Result<(), DecoderModelError> {
    validate_matrix_weights(weights, rows, columns).map_err(|error| match error {
        LinearError::InvalidLength => DecoderModelError::BufferLengthMismatch,
        LinearError::NonFiniteInput => DecoderModelError::NonFiniteWeights,
        other => DecoderModelError::Linear(other),
    })
}

fn validate_model_bias(bias: Option<&[f32]>, expected_len: usize) -> Result<(), DecoderModelError> {
    if let Some(values) = bias {
        if values.len() != expected_len {
            return Err(DecoderModelError::BufferLengthMismatch);
        }
        if !all_finite(values) {
            return Err(DecoderModelError::NonFiniteWeights);
        }
    }
    Ok(())
}

fn validate_scratch(
    config: DecoderModelConfig,
    scratch: &DecoderModelScratch<'_>,
) -> Result<(), DecoderModelError> {
    let hidden = config.layer.hidden_size;
    let kv_width = config
        .layer
        .kv_heads
        .checked_mul(config.layer.head_dim)
        .ok_or(DecoderModelError::InvalidConfiguration)?;
    let intermediate = config.layer.intermediate_size;
    let layer = &scratch.layer;

    if scratch.hidden.len() != hidden
        || scratch.final_normalized.len() != hidden
        || layer.residual.len() != hidden
        || layer.normalized.len() != hidden
        || layer.query.len() != hidden
        || layer.key.len() != kv_width
        || layer.value.len() != kv_width
        || layer.attention.len() != hidden
        || layer.scores.len() < config.max_context
        || layer.gate.len() != intermediate
        || layer.up.len() != intermediate
    {
        return Err(DecoderModelError::BufferLengthMismatch);
    }

    Ok(())
}

fn all_finite(values: &[f32]) -> bool {
    values.iter().all(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::RopeLayout;
    use crate::generation::{
        generate_into, GenerationConfig, SamplerScratch, Sampling, StopReason,
    };
    use crate::kv_cache::kv_cache_required_elements;
    use std::sync::atomic::AtomicBool;

    const VOCABULARY: usize = 4;
    const HIDDEN: usize = 4;
    const LAYERS: usize = 2;
    const CONTEXT: usize = 4;
    const INTERMEDIATE: usize = 4;

    struct TinyScratch {
        hidden: [f32; HIDDEN],
        final_normalized: [f32; HIDDEN],
        residual: [f32; HIDDEN],
        normalized: [f32; HIDDEN],
        query: [f32; HIDDEN],
        key: [f32; 2],
        value: [f32; 2],
        attention: [f32; HIDDEN],
        scores: Vec<f64>,
        gate: [f32; INTERMEDIATE],
        up: [f32; INTERMEDIATE],
    }

    impl Default for TinyScratch {
        fn default() -> Self {
            Self {
                hidden: [0.0; HIDDEN],
                final_normalized: [0.0; HIDDEN],
                residual: [0.0; HIDDEN],
                normalized: [0.0; HIDDEN],
                query: [0.0; HIDDEN],
                key: [0.0; 2],
                value: [0.0; 2],
                attention: [0.0; HIDDEN],
                scores: vec![0.0; CONTEXT],
                gate: [0.0; INTERMEDIATE],
                up: [0.0; INTERMEDIATE],
            }
        }
    }

    impl TinyScratch {
        fn as_scratch(&mut self) -> DecoderModelScratch<'_> {
            DecoderModelScratch {
                hidden: &mut self.hidden,
                final_normalized: &mut self.final_normalized,
                layer: DecoderLayerScratch {
                    residual: &mut self.residual,
                    normalized: &mut self.normalized,
                    query: &mut self.query,
                    key: &mut self.key,
                    value: &mut self.value,
                    attention: &mut self.attention,
                    scores: &mut self.scores,
                    gate: &mut self.gate,
                    up: &mut self.up,
                },
            }
        }
    }

    fn tiny_config() -> DecoderModelConfig {
        DecoderModelConfig {
            layer: DecoderLayerConfig {
                hidden_size: HIDDEN,
                query_heads: 2,
                kv_heads: 1,
                head_dim: 2,
                intermediate_size: INTERMEDIATE,
                rms_epsilon: 1.0e-5,
                rope_theta: 10_000.0,
                rope_layout: RopeLayout::Interleaved,
            },
            vocabulary_size: VOCABULARY,
            max_context: CONTEXT,
        }
    }

    fn tiny_weights<'a>(
        attention_norm: &'a [f32; 4],
        square: &'a [f32; 16],
        kv: &'a [f32; 8],
        ffn: &'a [f32; 16],
    ) -> [DecoderLayerWeights<'a>; LAYERS] {
        let layer = DecoderLayerWeights {
            attention_norm,
            query_projection: MatrixWeights::F32(square),
            key_projection: MatrixWeights::F32(kv),
            value_projection: MatrixWeights::F32(kv),
            query_bias: None,
            key_bias: None,
            value_bias: None,
            ffn_norm: attention_norm,
            attention_output: MatrixWeights::F32(square),
            gate_projection: MatrixWeights::F32(ffn),
            up_projection: MatrixWeights::F32(ffn),
            down_projection: MatrixWeights::F32(ffn),
        };
        [layer; LAYERS]
    }

    fn make_model<'a>(
        embeddings: &'a [f32; 16],
        final_norm: &'a [f32; 4],
        layers: &'a [DecoderLayerWeights<'a>; LAYERS],
    ) -> OrionDecoder<'a> {
        OrionDecoder::new(
            tiny_config(),
            DecoderModelWeights {
                token_embeddings: MatrixWeights::F32(embeddings),
                final_norm,
                layers,
            },
        )
        .expect("tiny decoder model")
    }

    fn make_session<'model, 'weights, 'buffers>(
        model: &'model OrionDecoder<'weights>,
        keys: &'buffers mut [f32],
        values: &'buffers mut [f32],
        scratch: DecoderModelScratch<'buffers>,
    ) -> OrionDecoderSession<'model, 'weights, 'buffers> {
        model
            .create_session(keys, values, scratch)
            .expect("tiny decoder session")
    }

    #[test]
    fn full_stack_prefills_advances_and_resets_with_fixed_kv_storage() {
        let embeddings = [
            1.0_f32, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        let norm = [1.0_f32; HIDDEN];
        let attention_norm = [1.0_f32; HIDDEN];
        let square = [0.0_f32; 16];
        let kv = [0.0_f32; 8];
        let ffn = [0.0_f32; 16];
        let layers = tiny_weights(&attention_norm, &square, &kv, &ffn);
        let model = make_model(&embeddings, &norm, &layers);
        let elements = kv_cache_required_elements(LAYERS, CONTEXT, 1, 2).expect("KV elements");
        let mut keys = vec![0.0_f32; elements];
        let mut values = vec![0.0_f32; elements];
        let mut scratch_buffers = TinyScratch::default();
        let scratch = scratch_buffers.as_scratch();
        let mut session = make_session(&model, &mut keys, &mut values, scratch);
        let mut logits = [0.0_f32; VOCABULARY];

        session.prefill(&[0, 1], &mut logits).expect("prefill");
        assert_eq!(session.context_len(), 2);
        assert!(logits.iter().all(|value| value.is_finite()));
        assert!(logits[1] > logits[0]);

        session.advance(2, &mut logits).expect("advance");
        assert_eq!(session.context_len(), 3);
        assert!(logits[2] > logits[1]);

        assert_eq!(
            session.advance(VOCABULARY as u32, &mut logits),
            Err(DecoderModelError::TokenOutOfRange)
        );
        assert_eq!(session.context_len(), 3);

        session.reset_session();
        assert_eq!(session.context_len(), 0);
    }

    #[test]
    fn resets_kv_context_when_final_norm_fails_after_layer_commit() {
        let embeddings = [
            1.0_f32, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        let huge_final_norm = [f32::MAX; HIDDEN];
        let attention_norm = [1.0_f32; HIDDEN];
        let square = [0.0_f32; 16];
        let kv = [0.0_f32; 8];
        let ffn = [0.0_f32; 16];
        let layers = tiny_weights(&attention_norm, &square, &kv, &ffn);
        let model = OrionDecoder::new(
            tiny_config(),
            DecoderModelWeights {
                token_embeddings: MatrixWeights::F32(&embeddings),
                final_norm: &huge_final_norm,
                layers: &layers,
            },
        )
        .expect("finite weights are accepted at construction");
        let elements = kv_cache_required_elements(LAYERS, CONTEXT, 1, 2).expect("KV elements");
        let mut keys = vec![0.0_f32; elements];
        let mut values = vec![0.0_f32; elements];
        let mut scratch_buffers = TinyScratch::default();
        let scratch = scratch_buffers.as_scratch();
        let mut session = make_session(&model, &mut keys, &mut values, scratch);
        let mut logits = [0.0_f32; VOCABULARY];

        assert_eq!(
            session.prefill(&[0], &mut logits),
            Err(DecoderModelError::Math(MathError::NumericOverflow))
        );
        // La última capa ya había confirmado la posición; el wrapper debe
        // descartar también ese avance si la norma/head final falla.
        assert_eq!(session.context_len(), 0);
    }

    #[test]
    fn decoder_stack_runs_through_the_autoregressive_generation_loop() {
        let embeddings = [
            1.0_f32, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        let norm = [1.0_f32; HIDDEN];
        let attention_norm = [1.0_f32; HIDDEN];
        let square = [0.0_f32; 16];
        let kv = [0.0_f32; 8];
        let ffn = [0.0_f32; 16];
        let layers = tiny_weights(&attention_norm, &square, &kv, &ffn);
        let model = make_model(&embeddings, &norm, &layers);
        let elements = kv_cache_required_elements(LAYERS, CONTEXT, 1, 2).expect("KV elements");
        let mut keys = vec![0.0_f32; elements];
        let mut values = vec![0.0_f32; elements];
        let mut scratch_buffers = TinyScratch::default();
        let scratch = scratch_buffers.as_scratch();
        let mut session = make_session(&model, &mut keys, &mut values, scratch);
        let mut output = [0_u32; 2];
        let mut logits = [0.0_f32; VOCABULARY];
        let mut sampler = SamplerScratch::new(VOCABULARY).expect("sampler");
        let cancellation = AtomicBool::new(false);

        let result = generate_into(
            &mut session,
            &[1],
            &mut output,
            &mut logits,
            &mut sampler,
            &cancellation,
            GenerationConfig {
                max_new_tokens: 2,
                eos_token_id: None,
                sampling: Sampling::Greedy,
                seed: 7,
            },
        )
        .expect("generation");

        assert_eq!(result.generated_tokens, 2);
        assert_eq!(result.stop_reason, StopReason::MaxTokens);
        assert_eq!(output, [1, 1]);
        // generate_into solo avanza el token generado cuando necesita sus
        // logits siguientes; el último token emitido queda pendiente de procesar.
        assert_eq!(session.context_len(), 2);
    }

    #[test]
    fn rejects_bad_weight_shapes_and_non_finite_weights() {
        let embeddings = [1.0_f32; 16];
        let norm = [1.0_f32; HIDDEN];
        let attention_norm = [1.0_f32; HIDDEN];
        let square = [0.0_f32; 16];
        let kv = [0.0_f32; 8];
        let ffn = [0.0_f32; 16];
        let mut layers = tiny_weights(&attention_norm, &square, &kv, &ffn);

        let invalid_layer = DecoderLayerWeights {
            query_projection: MatrixWeights::F32(&[0.0_f32; 4]),
            ..layers[0]
        };
        layers[0] = invalid_layer;
        assert_eq!(
            OrionDecoder::new(
                tiny_config(),
                DecoderModelWeights {
                    token_embeddings: MatrixWeights::F32(&embeddings),
                    final_norm: &norm,
                    layers: &layers,
                },
            )
            .err(),
            Some(DecoderModelError::BufferLengthMismatch)
        );

        let mut non_finite_norm = norm;
        non_finite_norm[2] = f32::NAN;
        let layers = tiny_weights(&attention_norm, &square, &kv, &ffn);
        assert_eq!(
            OrionDecoder::new(
                tiny_config(),
                DecoderModelWeights {
                    token_embeddings: MatrixWeights::F32(&embeddings),
                    final_norm: &non_finite_norm,
                    layers: &layers,
                },
            )
            .err(),
            Some(DecoderModelError::NonFiniteWeights)
        );
    }

    #[test]
    fn rejects_empty_and_overlong_prompts_without_partial_context() {
        let embeddings = [1.0_f32; 16];
        let norm = [1.0_f32; HIDDEN];
        let attention_norm = [1.0_f32; HIDDEN];
        let square = [0.0_f32; 16];
        let kv = [0.0_f32; 8];
        let ffn = [0.0_f32; 16];
        let layers = tiny_weights(&attention_norm, &square, &kv, &ffn);
        let model = make_model(&embeddings, &norm, &layers);
        let elements = kv_cache_required_elements(LAYERS, CONTEXT, 1, 2).expect("KV elements");
        let mut keys = vec![0.0_f32; elements];
        let mut values = vec![0.0_f32; elements];
        let mut scratch_buffers = TinyScratch::default();
        let scratch = scratch_buffers.as_scratch();
        let mut session = make_session(&model, &mut keys, &mut values, scratch);
        let mut logits = [0.0_f32; VOCABULARY];

        assert_eq!(
            session.prefill(&[], &mut logits),
            Err(DecoderModelError::EmptyPrompt)
        );
        assert_eq!(
            session.prefill(&[0, 1, 2, 3, 0], &mut logits),
            Err(DecoderModelError::ContextFull)
        );
        assert_eq!(session.context_len(), 0);
    }

    #[test]
    fn session_constructor_rejects_short_scratch_before_execution() {
        let embeddings = [1.0_f32; 16];
        let norm = [1.0_f32; HIDDEN];
        let attention_norm = [1.0_f32; HIDDEN];
        let square = [0.0_f32; 16];
        let kv = [0.0_f32; 8];
        let ffn = [0.0_f32; 16];
        let layers = tiny_weights(&attention_norm, &square, &kv, &ffn);
        let model = make_model(&embeddings, &norm, &layers);
        let elements = kv_cache_required_elements(LAYERS, CONTEXT, 1, 2).expect("KV elements");
        let mut keys = vec![0.0_f32; elements];
        let mut values = vec![0.0_f32; elements];
        let mut scratch_buffers = TinyScratch {
            scores: vec![0.0_f64; 2],
            ..TinyScratch::default()
        };
        let scratch = scratch_buffers.as_scratch();

        assert_eq!(
            model.create_session(&mut keys, &mut values, scratch).err(),
            Some(DecoderModelError::BufferLengthMismatch)
        );
    }
}
