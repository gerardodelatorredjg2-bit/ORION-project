//! Bucle autoregresivo desacoplado de una arquitectura neuronal concreta.
//!
//! El modelo mantiene su estado y su KV cache en buffers preasignados. Este
//! módulo gobierna prefill, logits, sampling, EOS, límites y cancelación.
//! Los buffers de logits, salida y scratch pertenecen al llamador.

#![forbid(unsafe_code)]

use core::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

/// Modelo autoregresivo que produce logits del siguiente token.
///
/// reset limpia el estado de la sesión sin liberar capacidad.
/// prefill procesa el prompt y escribe los logits del token siguiente.
/// advance consume el token recién generado y escribe los logits siguientes.
/// La implementación concreta no debe ampliar cachés más allá de su límite.
pub trait AutoregressiveModel {
    /// Tipo de error propio de la implementación del modelo.
    type Error;

    /// Número de IDs de token que puede producir el modelo.
    fn vocab_size(&self) -> usize;

    /// Reinicia el estado temporal de una conversación.
    fn reset(&mut self);

    /// Procesa el prompt y genera logits iniciales.
    fn prefill(&mut self, prompt: &[u32], logits: &mut [f32]) -> Result<(), Self::Error>;

    /// Consume el token anterior y genera logits del siguiente paso.
    fn advance(&mut self, token_id: u32, logits: &mut [f32]) -> Result<(), Self::Error>;
}

/// Política para seleccionar el siguiente token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sampling {
    /// Mayor logit; los empates se resuelven por el ID menor.
    Greedy,
    /// Muestreo sobre los k logits mayores.
    TopK {
        /// Cantidad de candidatos, entre 1 y vocab_size.
        k: usize,
        /// Temperatura finita mayor que cero.
        temperature: f32,
    },
    /// Muestreo sobre el conjunto mínimo cuya masa supera p.
    TopP {
        /// Umbral de masa acumulada, en (0, 1].
        p: f32,
        /// Temperatura finita mayor que cero.
        temperature: f32,
    },
}

/// Configuración de una sesión de generación.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenerationConfig {
    /// Máximo de tokens nuevos, incluido EOS si se genera.
    pub max_new_tokens: usize,
    /// ID EOS opcional; se incluye en el buffer de salida cuando aparece.
    pub eos_token_id: Option<u32>,
    /// Política de muestreo.
    pub sampling: Sampling,
    /// Semilla reproducible para TopK y TopP.
    pub seed: u64,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            eos_token_id: None,
            sampling: Sampling::Greedy,
            seed: 0x4F52_494F_4E2D_3031,
        }
    }
}

/// Razón por la que terminó la generación.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// El modelo emitió el token EOS configurado.
    Eos,
    /// Se alcanzó max_new_tokens.
    MaxTokens,
    /// El llamador solicitó cancelar la generación.
    Cancelled,
}

/// Resumen de una generación completada.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationResult {
    /// Cantidad de IDs escritos en output; incluye EOS cuando aparece.
    pub generated_tokens: usize,
    /// Causa de terminación.
    pub stop_reason: StopReason,
    /// Semilla utilizada por el muestreador.
    pub seed: u64,
}

/// Errores detectados antes o durante el bucle de generación.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationError<E> {
    /// El modelo declara vocabulario vacío o fuera del espacio de IDs u32.
    InvalidVocabularySize,
    /// El buffer de logits no cubre todos los IDs de vocabulario.
    LogitsBufferTooSmall,
    /// La salida no puede almacenar max_new_tokens.
    OutputBufferTooSmall,
    /// El scratch no tiene capacidad para el vocabulario requerido.
    SamplerScratchTooSmall,
    /// EOS queda fuera del vocabulario.
    InvalidEosToken,
    /// Un ID del prompt queda fuera del vocabulario.
    PromptTokenOutOfRange,
    /// Configuración TopK o TopP inválida.
    InvalidSamplingConfiguration,
    /// El modelo produjo un logit NaN o infinito.
    NonFiniteLogit,
    /// El modelo devolvió un error durante prefill o advance.
    Model(E),
}

impl<E: fmt::Debug> fmt::Display for GenerationError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl<E: fmt::Debug> std::error::Error for GenerationError<E> {}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Candidate {
    token_id: u32,
    logit: f32,
}

/// Almacenamiento reutilizable para TopK y TopP.
///
/// Reserva la capacidad al construirlo; el bucle de generación borra y rellena
/// el vector sin solicitar memoria adicional.
pub struct SamplerScratch {
    candidates: Vec<Candidate>,
}

impl SamplerScratch {
    /// Reserva capacidad para el vocabulario completo.
    pub fn new(vocabulary_size: usize) -> Result<Self, GenerationError<()>> {
        if vocabulary_size > u32::MAX as usize {
            return Err(GenerationError::InvalidVocabularySize);
        }
        let mut candidates = Vec::new();
        candidates
            .try_reserve_exact(vocabulary_size)
            .map_err(|_| GenerationError::SamplerScratchTooSmall)?;
        Ok(Self { candidates })
    }

    /// Capacidad de candidatos disponible sin volver a asignar.
    pub fn capacity(&self) -> usize {
        self.candidates.capacity()
    }
}

/// Genera tokens hasta alcanzar EOS, el límite o una cancelación.
///
/// La salida, logits y scratch son buffers del llamador. Para Greedy no se
/// necesita capacidad en el scratch; TopK y TopP requieren vocab_size slots.
/// El modelo controla el límite de contexto y el tamaño de su estado.
///
/// Si el modelo falla tras producir algunos tokens, ese prefijo puede quedar
/// escrito en output; en caso de error no se devuelve un resumen.
pub fn generate_into<M: AutoregressiveModel>(
    model: &mut M,
    prompt: &[u32],
    output: &mut [u32],
    logits: &mut [f32],
    scratch: &mut SamplerScratch,
    cancellation: &AtomicBool,
    config: GenerationConfig,
) -> Result<GenerationResult, GenerationError<M::Error>> {
    let vocabulary_size = model.vocab_size();
    if vocabulary_size == 0 || vocabulary_size > u32::MAX as usize {
        return Err(GenerationError::InvalidVocabularySize);
    }
    if logits.len() < vocabulary_size {
        return Err(GenerationError::LogitsBufferTooSmall);
    }
    if output.len() < config.max_new_tokens {
        return Err(GenerationError::OutputBufferTooSmall);
    }
    if let Some(eos) = config.eos_token_id {
        if eos as u64 >= vocabulary_size as u64 {
            return Err(GenerationError::InvalidEosToken);
        }
    }
    if prompt
        .iter()
        .any(|token| *token as u64 >= vocabulary_size as u64)
    {
        return Err(GenerationError::PromptTokenOutOfRange);
    }
    validate_sampling(config.sampling, vocabulary_size)?;

    if config.max_new_tokens == 0 {
        return Ok(GenerationResult {
            generated_tokens: 0,
            stop_reason: StopReason::MaxTokens,
            seed: config.seed,
        });
    }
    if !matches!(config.sampling, Sampling::Greedy) && scratch.capacity() < vocabulary_size {
        return Err(GenerationError::SamplerScratchTooSmall);
    }
    if cancellation.load(Ordering::Relaxed) {
        return Ok(GenerationResult {
            generated_tokens: 0,
            stop_reason: StopReason::Cancelled,
            seed: config.seed,
        });
    }

    model.reset();
    model
        .prefill(prompt, &mut logits[..vocabulary_size])
        .map_err(GenerationError::Model)?;

    let mut random = XorShift64Star::new(config.seed);
    let mut generated_tokens = 0_usize;

    for step in 0..config.max_new_tokens {
        if cancellation.load(Ordering::Relaxed) {
            return Ok(GenerationResult {
                generated_tokens,
                stop_reason: StopReason::Cancelled,
                seed: config.seed,
            });
        }

        let next_token = sample_next(
            &logits[..vocabulary_size],
            config.sampling,
            scratch,
            &mut random,
        )
        .map_err(|error| match error {
            SamplingError::InvalidConfiguration => GenerationError::InvalidSamplingConfiguration,
            SamplingError::NonFiniteLogit => GenerationError::NonFiniteLogit,
            SamplingError::ScratchTooSmall => GenerationError::SamplerScratchTooSmall,
        })?;

        output[generated_tokens] = next_token;
        generated_tokens += 1;

        if config.eos_token_id == Some(next_token) {
            return Ok(GenerationResult {
                generated_tokens,
                stop_reason: StopReason::Eos,
                seed: config.seed,
            });
        }

        if step + 1 < config.max_new_tokens {
            if cancellation.load(Ordering::Relaxed) {
                return Ok(GenerationResult {
                    generated_tokens,
                    stop_reason: StopReason::Cancelled,
                    seed: config.seed,
                });
            }
            model
                .advance(next_token, &mut logits[..vocabulary_size])
                .map_err(GenerationError::Model)?;
        }
    }

    Ok(GenerationResult {
        generated_tokens,
        stop_reason: StopReason::MaxTokens,
        seed: config.seed,
    })
}

fn validate_sampling<E>(
    sampling: Sampling,
    vocabulary_size: usize,
) -> Result<(), GenerationError<E>> {
    match sampling {
        Sampling::Greedy => Ok(()),
        Sampling::TopK { k, temperature } => {
            if k == 0 || k > vocabulary_size || !temperature.is_finite() || temperature <= 0.0 {
                Err(GenerationError::InvalidSamplingConfiguration)
            } else {
                Ok(())
            }
        }
        Sampling::TopP { p, temperature } => {
            if !p.is_finite()
                || p <= 0.0
                || p > 1.0
                || !temperature.is_finite()
                || temperature <= 0.0
            {
                Err(GenerationError::InvalidSamplingConfiguration)
            } else {
                Ok(())
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SamplingError {
    InvalidConfiguration,
    NonFiniteLogit,
    ScratchTooSmall,
}

fn sample_next(
    logits: &[f32],
    sampling: Sampling,
    scratch: &mut SamplerScratch,
    random: &mut XorShift64Star,
) -> Result<u32, SamplingError> {
    if logits.is_empty() {
        return Err(SamplingError::InvalidConfiguration);
    }
    if logits.iter().any(|logit| !logit.is_finite()) {
        return Err(SamplingError::NonFiniteLogit);
    }

    if matches!(sampling, Sampling::Greedy) {
        let mut best_index = 0_usize;
        for index in 1..logits.len() {
            if logits[index] > logits[best_index] {
                best_index = index;
            }
        }
        return u32::try_from(best_index).map_err(|_| SamplingError::InvalidConfiguration);
    }

    if scratch.candidates.capacity() < logits.len() {
        return Err(SamplingError::ScratchTooSmall);
    }
    scratch.candidates.clear();
    for (index, &logit) in logits.iter().enumerate() {
        let token_id = u32::try_from(index).map_err(|_| SamplingError::InvalidConfiguration)?;
        scratch.candidates.push(Candidate { token_id, logit });
    }

    match sampling {
        Sampling::Greedy => unreachable!("Greedy returned above"),
        Sampling::TopK { k, temperature } => {
            if k == 0 || k > logits.len() || !temperature.is_finite() || temperature <= 0.0 {
                return Err(SamplingError::InvalidConfiguration);
            }
            if k < scratch.candidates.len() {
                scratch
                    .candidates
                    .select_nth_unstable_by(k, compare_candidates);
                scratch.candidates[..k].sort_unstable_by(compare_candidates);
            } else {
                scratch.candidates.sort_unstable_by(compare_candidates);
            }
            weighted_pick(&scratch.candidates[..k], temperature, random)
        }
        Sampling::TopP { p, temperature } => {
            if !p.is_finite()
                || p <= 0.0
                || p > 1.0
                || !temperature.is_finite()
                || temperature <= 0.0
            {
                return Err(SamplingError::InvalidConfiguration);
            }
            scratch.candidates.sort_unstable_by(compare_candidates);

            let maximum = scratch.candidates[0].logit;
            let total_mass = scratch
                .candidates
                .iter()
                .map(|candidate| normalized_weight(candidate.logit, maximum, temperature))
                .sum::<f64>();
            if !total_mass.is_finite() || total_mass <= 0.0 {
                return Err(SamplingError::NonFiniteLogit);
            }

            let target_mass = total_mass * f64::from(p);
            let mut kept_mass = 0.0_f64;
            let mut kept_count = 0_usize;
            for candidate in &scratch.candidates {
                kept_mass += normalized_weight(candidate.logit, maximum, temperature);
                kept_count += 1;
                if kept_mass >= target_mass {
                    break;
                }
            }
            weighted_pick(&scratch.candidates[..kept_count], temperature, random)
        }
    }
}

fn compare_candidates(left: &Candidate, right: &Candidate) -> core::cmp::Ordering {
    right
        .logit
        .total_cmp(&left.logit)
        .then_with(|| left.token_id.cmp(&right.token_id))
}

fn normalized_weight(logit: f32, maximum: f32, temperature: f32) -> f64 {
    ((f64::from(logit) - f64::from(maximum)) / f64::from(temperature)).exp()
}

fn weighted_pick(
    candidates: &[Candidate],
    temperature: f32,
    random: &mut XorShift64Star,
) -> Result<u32, SamplingError> {
    let maximum = candidates
        .iter()
        .map(|candidate| candidate.logit)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut total_mass = 0.0_f64;
    for candidate in candidates {
        total_mass += normalized_weight(candidate.logit, maximum, temperature);
    }
    if !total_mass.is_finite() || total_mass <= 0.0 {
        return Err(SamplingError::NonFiniteLogit);
    }

    let threshold = random.next_f64() * total_mass;
    let mut cumulative = 0.0_f64;
    for candidate in candidates {
        cumulative += normalized_weight(candidate.logit, maximum, temperature);
        if threshold < cumulative {
            return Ok(candidate.token_id);
        }
    }
    candidates
        .last()
        .map(|candidate| candidate.token_id)
        .ok_or(SamplingError::InvalidConfiguration)
}

struct XorShift64Star {
    state: u64,
}

impl XorShift64Star {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut value = self.state;
        value ^= value >> 12;
        value ^= value << 25;
        value ^= value >> 27;
        self.state = value;
        value.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum MockError {
        Prefill,
        Advance,
    }

    struct ScriptedModel {
        vocabulary_size: usize,
        step: usize,
        prefill_calls: usize,
        advance_calls: usize,
        fail_prefill: bool,
        fail_advance: bool,
        non_finite_at_step: Option<usize>,
        tie_logits: bool,
    }

    impl ScriptedModel {
        fn new(vocabulary_size: usize) -> Self {
            Self {
                vocabulary_size,
                step: 0,
                prefill_calls: 0,
                advance_calls: 0,
                fail_prefill: false,
                fail_advance: false,
                non_finite_at_step: None,
                tie_logits: false,
            }
        }

        fn fill_logits(&self, logits: &mut [f32]) {
            if self.tie_logits {
                logits.fill(1.0);
                return;
            }
            logits.fill(-8.0);
            match self.step {
                0 => logits[1] = 5.0,
                1 => logits[2] = 6.0,
                _ => logits[3] = 7.0,
            }
            if self.non_finite_at_step == Some(self.step) {
                logits[0] = f32::NAN;
            }
        }
    }

    impl AutoregressiveModel for ScriptedModel {
        type Error = MockError;

        fn vocab_size(&self) -> usize {
            self.vocabulary_size
        }

        fn reset(&mut self) {
            self.step = 0;
        }

        fn prefill(&mut self, _prompt: &[u32], logits: &mut [f32]) -> Result<(), Self::Error> {
            self.prefill_calls += 1;
            if self.fail_prefill {
                return Err(MockError::Prefill);
            }
            self.fill_logits(logits);
            Ok(())
        }

        fn advance(&mut self, _token_id: u32, logits: &mut [f32]) -> Result<(), Self::Error> {
            self.advance_calls += 1;
            if self.fail_advance {
                return Err(MockError::Advance);
            }
            self.step += 1;
            self.fill_logits(logits);
            Ok(())
        }
    }

    fn basic_config() -> GenerationConfig {
        GenerationConfig {
            max_new_tokens: 4,
            eos_token_id: Some(3),
            sampling: Sampling::Greedy,
            seed: 7,
        }
    }

    #[test]
    fn greedy_generation_stops_at_eos_and_includes_eos_id() {
        let mut model = ScriptedModel::new(4);
        let mut output = [0_u32; 4];
        let mut logits = [0.0_f32; 4];
        let mut scratch = SamplerScratch::new(4).expect("scratch");
        let cancellation = AtomicBool::new(false);

        let result = generate_into(
            &mut model,
            &[0, 1],
            &mut output,
            &mut logits,
            &mut scratch,
            &cancellation,
            basic_config(),
        )
        .expect("generation");

        assert_eq!(result.generated_tokens, 3);
        assert_eq!(result.stop_reason, StopReason::Eos);
        assert_eq!(&output[..3], &[1, 2, 3]);
        assert_eq!(model.prefill_calls, 1);
        assert_eq!(model.advance_calls, 2);
    }

    #[test]
    fn greedy_ties_select_the_smallest_token_id() {
        let mut model = ScriptedModel::new(4);
        model.tie_logits = true;
        let mut output = [0_u32; 1];
        let mut logits = [0.0_f32; 4];
        let mut scratch = SamplerScratch::new(0).expect("empty scratch");
        let cancellation = AtomicBool::new(false);
        let config = GenerationConfig {
            max_new_tokens: 1,
            eos_token_id: None,
            sampling: Sampling::Greedy,
            seed: 0,
        };

        let result = generate_into(
            &mut model,
            &[],
            &mut output,
            &mut logits,
            &mut scratch,
            &cancellation,
            config,
        )
        .expect("generation");

        assert_eq!(result.generated_tokens, 1);
        assert_eq!(output[0], 0);
    }

    #[test]
    fn seeded_top_k_generation_is_reproducible() {
        let config = GenerationConfig {
            sampling: Sampling::TopK {
                k: 3,
                temperature: 0.8,
            },
            ..basic_config()
        };
        let mut first_model = ScriptedModel::new(4);
        let mut second_model = ScriptedModel::new(4);
        let mut first_output = [0_u32; 4];
        let mut second_output = [0_u32; 4];
        let mut first_logits = [0.0_f32; 4];
        let mut second_logits = [0.0_f32; 4];
        let mut first_scratch = SamplerScratch::new(4).expect("scratch");
        let mut second_scratch = SamplerScratch::new(4).expect("scratch");
        let cancellation = AtomicBool::new(false);

        let first = generate_into(
            &mut first_model,
            &[],
            &mut first_output,
            &mut first_logits,
            &mut first_scratch,
            &cancellation,
            config,
        )
        .expect("first generation");
        let second = generate_into(
            &mut second_model,
            &[],
            &mut second_output,
            &mut second_logits,
            &mut second_scratch,
            &cancellation,
            config,
        )
        .expect("second generation");

        assert_eq!(first, second);
        assert_eq!(
            &first_output[..first.generated_tokens],
            &second_output[..second.generated_tokens]
        );
    }

    #[test]
    fn top_p_with_small_threshold_keeps_only_the_maximum_logit() {
        let mut model = ScriptedModel::new(4);
        let mut output = [0_u32; 1];
        let mut logits = [0.0_f32; 4];
        let mut scratch = SamplerScratch::new(4).expect("scratch");
        let cancellation = AtomicBool::new(false);
        let config = GenerationConfig {
            max_new_tokens: 1,
            eos_token_id: None,
            sampling: Sampling::TopP {
                p: 0.01,
                temperature: 1.0,
            },
            seed: 99,
        };

        let result = generate_into(
            &mut model,
            &[],
            &mut output,
            &mut logits,
            &mut scratch,
            &cancellation,
            config,
        )
        .expect("generation");

        assert_eq!(result.generated_tokens, 1);
        assert_eq!(output[0], 1);
    }

    #[test]
    fn cancellation_before_prefill_does_not_touch_model_or_output() {
        let mut model = ScriptedModel::new(4);
        let mut output = [99_u32; 4];
        let mut logits = [0.0_f32; 4];
        let mut scratch = SamplerScratch::new(4).expect("scratch");
        let cancellation = AtomicBool::new(true);

        let result = generate_into(
            &mut model,
            &[],
            &mut output,
            &mut logits,
            &mut scratch,
            &cancellation,
            basic_config(),
        )
        .expect("cancelled result");

        assert_eq!(result.stop_reason, StopReason::Cancelled);
        assert_eq!(result.generated_tokens, 0);
        assert_eq!(model.prefill_calls, 0);
        assert_eq!(output, [99; 4]);
    }

    #[test]
    fn cancellation_after_a_token_returns_the_generated_prefix() {
        struct CancellingModel<'a> {
            cancellation: &'a AtomicBool,
            inner: ScriptedModel,
        }

        impl AutoregressiveModel for CancellingModel<'_> {
            type Error = MockError;

            fn vocab_size(&self) -> usize {
                self.inner.vocab_size()
            }

            fn reset(&mut self) {
                self.inner.reset();
            }

            fn prefill(&mut self, prompt: &[u32], logits: &mut [f32]) -> Result<(), Self::Error> {
                self.inner.prefill(prompt, logits)
            }

            fn advance(&mut self, token_id: u32, logits: &mut [f32]) -> Result<(), Self::Error> {
                self.cancellation.store(true, Ordering::Relaxed);
                self.inner.advance(token_id, logits)
            }
        }

        let cancellation = AtomicBool::new(false);
        let mut model = CancellingModel {
            cancellation: &cancellation,
            inner: ScriptedModel::new(4),
        };
        let mut output = [0_u32; 4];
        let mut logits = [0.0_f32; 4];
        let mut scratch = SamplerScratch::new(4).expect("scratch");

        let result = generate_into(
            &mut model,
            &[],
            &mut output,
            &mut logits,
            &mut scratch,
            &cancellation,
            basic_config(),
        )
        .expect("cancelled generation");

        assert_eq!(result.stop_reason, StopReason::Cancelled);
        assert_eq!(result.generated_tokens, 1);
        assert_eq!(output[0], 1);
    }

    #[test]
    fn rejects_invalid_eos_prompt_output_logits_and_sampler_before_model_calls() {
        let mut model = ScriptedModel::new(4);
        let mut output = [0_u32; 4];
        let mut logits = [0.0_f32; 4];
        let mut scratch = SamplerScratch::new(4).expect("scratch");
        let cancellation = AtomicBool::new(false);

        let mut config = basic_config();
        config.eos_token_id = Some(4);
        assert_eq!(
            generate_into(
                &mut model,
                &[],
                &mut output,
                &mut logits,
                &mut scratch,
                &cancellation,
                config
            ),
            Err(GenerationError::InvalidEosToken)
        );

        assert_eq!(
            generate_into(
                &mut model,
                &[4],
                &mut output,
                &mut logits,
                &mut scratch,
                &cancellation,
                basic_config()
            ),
            Err(GenerationError::PromptTokenOutOfRange)
        );
        let mut short_output = [0_u32; 1];
        assert_eq!(
            generate_into(
                &mut model,
                &[],
                &mut short_output,
                &mut logits,
                &mut scratch,
                &cancellation,
                basic_config()
            ),
            Err(GenerationError::OutputBufferTooSmall)
        );

        let mut short_logits = [0.0_f32; 2];
        assert_eq!(
            generate_into(
                &mut model,
                &[],
                &mut [0_u32; 4],
                &mut short_logits,
                &mut scratch,
                &cancellation,
                basic_config()
            ),
            Err(GenerationError::LogitsBufferTooSmall)
        );

        let mut bad_sampling = basic_config();
        bad_sampling.sampling = Sampling::TopK {
            k: 0,
            temperature: 1.0,
        };
        assert_eq!(
            generate_into(
                &mut model,
                &[],
                &mut [0_u32; 4],
                &mut logits,
                &mut scratch,
                &cancellation,
                bad_sampling
            ),
            Err(GenerationError::InvalidSamplingConfiguration)
        );

        assert_eq!(model.prefill_calls, 0);
    }

    #[test]
    fn rejects_short_sampler_scratch_and_non_finite_model_logits() {
        let mut model = ScriptedModel::new(4);
        let mut output = [0_u32; 4];
        let mut logits = [0.0_f32; 4];
        let mut scratch = SamplerScratch::new(2).expect("short scratch");
        let cancellation = AtomicBool::new(false);
        let config = GenerationConfig {
            max_new_tokens: 2,
            eos_token_id: None,
            sampling: Sampling::TopP {
                p: 0.9,
                temperature: 1.0,
            },
            seed: 1,
        };

        assert_eq!(
            generate_into(
                &mut model,
                &[],
                &mut output,
                &mut logits,
                &mut scratch,
                &cancellation,
                config
            ),
            Err(GenerationError::SamplerScratchTooSmall)
        );
        assert_eq!(model.prefill_calls, 0);

        scratch = SamplerScratch::new(4).expect("scratch");
        model.non_finite_at_step = Some(0);
        assert_eq!(
            generate_into(
                &mut model,
                &[],
                &mut output,
                &mut logits,
                &mut scratch,
                &cancellation,
                basic_config()
            ),
            Err(GenerationError::NonFiniteLogit)
        );
        assert_eq!(model.advance_calls, 0);
    }

    #[test]
    fn propagates_model_errors() {
        let mut model = ScriptedModel::new(4);
        let mut output = [0_u32; 4];
        let mut logits = [0.0_f32; 4];
        let mut scratch = SamplerScratch::new(4).expect("scratch");
        let cancellation = AtomicBool::new(false);
        model.fail_prefill = true;

        assert_eq!(
            generate_into(
                &mut model,
                &[],
                &mut output,
                &mut logits,
                &mut scratch,
                &cancellation,
                basic_config()
            ),
            Err(GenerationError::Model(MockError::Prefill))
        );

        model.fail_prefill = false;
        model.fail_advance = true;
        let result = generate_into(
            &mut model,
            &[],
            &mut output,
            &mut logits,
            &mut scratch,
            &cancellation,
            basic_config(),
        );
        assert_eq!(result, Err(GenerationError::Model(MockError::Advance)));
    }

    #[test]
    fn zero_token_limit_does_not_prefill() {
        let mut model = ScriptedModel::new(4);
        let mut output = [];
        let mut logits = [0.0_f32; 4];
        let mut scratch = SamplerScratch::new(0).expect("empty scratch");
        let cancellation = AtomicBool::new(false);
        let config = GenerationConfig {
            max_new_tokens: 0,
            ..basic_config()
        };

        let result = generate_into(
            &mut model,
            &[],
            &mut output,
            &mut logits,
            &mut scratch,
            &cancellation,
            config,
        )
        .expect("zero token result");
        assert_eq!(result.generated_tokens, 0);
        assert_eq!(result.stop_reason, StopReason::MaxTokens);
        assert_eq!(model.prefill_calls, 0);
    }
}
