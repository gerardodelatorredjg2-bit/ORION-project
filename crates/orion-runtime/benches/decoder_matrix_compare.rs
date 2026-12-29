//! Comparación end-to-end de inferencia F32 frente a TERNARY5 packed.
//!
//! Ejecutar con:
//! cargo bench -p orion-runtime --bench decoder_matrix_compare
//!
//! Ambos modelos usan la misma arquitectura, formas y pesos F32 de origen.
//! El modelo TERNARY5 cuantiza esos pesos por fila una sola vez antes de medir.
//! El benchmark mide prefill real del decoder sintético, no un checkpoint ni
//! calidad conversacional. También informa el error de logits frente a F32.

use std::hint::black_box;
use std::time::{Duration, Instant};

use orion_runtime::decoder_layer::{DecoderLayerConfig, DecoderLayerScratch, DecoderLayerWeights};
use orion_runtime::decoder_model::{
    DecoderModelConfig, DecoderModelScratch, DecoderModelWeights, OrionDecoder,
};
use orion_runtime::generation::AutoregressiveModel;
use orion_runtime::kv_cache::kv_cache_required_elements;
use orion_runtime::linear::MatrixWeights;
use orx_format::codec::{encode_ternary5, ternary5_encoded_len};

const VOCABULARY: usize = 512;
const HIDDEN: usize = 64;
const QUERY_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = HIDDEN / QUERY_HEADS;
const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
const INTERMEDIATE: usize = 128;
const LAYERS: usize = 2;
const CONTEXT: usize = 32;
const PROMPT_LEN: usize = 24;
const ITERATIONS: usize = 12;

struct FloatLayer {
    attention_norm: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    ffn_norm: Vec<f32>,
    attention_output: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

struct FloatModelStorage {
    embeddings: Vec<f32>,
    final_norm: Vec<f32>,
    layers: Vec<FloatLayer>,
}

struct PackedMatrix {
    rows: usize,
    columns: usize,
    bytes: Vec<u8>,
    scales: Vec<f32>,
}

struct PackedLayer {
    attention_norm: Vec<f32>,
    query: PackedMatrix,
    key: PackedMatrix,
    value: PackedMatrix,
    ffn_norm: Vec<f32>,
    attention_output: PackedMatrix,
    gate: PackedMatrix,
    up: PackedMatrix,
    down: PackedMatrix,
}

struct PackedModelStorage {
    embeddings: PackedMatrix,
    final_norm: Vec<f32>,
    layers: Vec<PackedLayer>,
}

struct SessionBuffers {
    keys: Vec<f32>,
    values: Vec<f32>,
    hidden: Vec<f32>,
    final_normalized: Vec<f32>,
    residual: Vec<f32>,
    normalized: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    attention: Vec<f32>,
    scores: Vec<f64>,
    gate: Vec<f32>,
    up: Vec<f32>,
}

impl SessionBuffers {
    fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let kv_elements = kv_cache_required_elements(LAYERS, CONTEXT, KV_HEADS, HEAD_DIM)?;
        Ok(Self {
            keys: vec![0.0; kv_elements],
            values: vec![0.0; kv_elements],
            hidden: vec![0.0; HIDDEN],
            final_normalized: vec![0.0; HIDDEN],
            residual: vec![0.0; HIDDEN],
            normalized: vec![0.0; HIDDEN],
            query: vec![0.0; HIDDEN],
            key: vec![0.0; KV_WIDTH],
            value: vec![0.0; KV_WIDTH],
            attention: vec![0.0; HIDDEN],
            scores: vec![0.0; CONTEXT],
            gate: vec![0.0; INTERMEDIATE],
            up: vec![0.0; INTERMEDIATE],
        })
    }

    fn scratch(&mut self) -> DecoderModelScratch<'_> {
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

fn deterministic_values(rows: usize, columns: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    let mut values = Vec::with_capacity(rows * columns);
    for _ in 0..rows * columns {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let mixed = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let unit = (mixed >> 40) as f32 / ((1_u32 << 24) - 1) as f32;
        values.push((unit - 0.5) * 0.08);
    }
    values
}

fn make_float_model() -> FloatModelStorage {
    let mut layers = Vec::with_capacity(LAYERS);
    for index in 0..LAYERS {
        let seed = 100 + (index as u64) * 20;
        layers.push(FloatLayer {
            attention_norm: vec![1.0; HIDDEN],
            query: deterministic_values(HIDDEN, HIDDEN, seed + 1),
            key: deterministic_values(KV_WIDTH, HIDDEN, seed + 2),
            value: deterministic_values(KV_WIDTH, HIDDEN, seed + 3),
            ffn_norm: vec![1.0; HIDDEN],
            attention_output: deterministic_values(HIDDEN, HIDDEN, seed + 4),
            gate: deterministic_values(INTERMEDIATE, HIDDEN, seed + 5),
            up: deterministic_values(INTERMEDIATE, HIDDEN, seed + 6),
            down: deterministic_values(HIDDEN, INTERMEDIATE, seed + 7),
        });
    }

    FloatModelStorage {
        embeddings: deterministic_values(VOCABULARY, HIDDEN, 7),
        final_norm: vec![1.0; HIDDEN],
        layers,
    }
}

fn quantize_rows(
    values: &[f32],
    rows: usize,
    columns: usize,
) -> Result<PackedMatrix, Box<dyn std::error::Error>> {
    assert_eq!(values.len(), rows * columns);
    let mut ternary = vec![0_i8; values.len()];
    let mut scales = vec![1.0_f32; rows];

    for row in 0..rows {
        let start = row * columns;
        let slice = &values[start..start + columns];
        let mean_absolute = slice.iter().map(|value| value.abs()).sum::<f32>() / columns as f32;
        let threshold = mean_absolute * 0.55;
        let mut selected_sum = 0.0_f32;
        let mut selected_count = 0_usize;

        for (column, value) in slice.iter().copied().enumerate() {
            if value.abs() >= threshold && value != 0.0 {
                ternary[start + column] = if value.is_sign_negative() { -1 } else { 1 };
                selected_sum += value.abs();
                selected_count += 1;
            }
        }
        if selected_count != 0 {
            scales[row] = selected_sum / selected_count as f32;
        }
    }

    let encoded_length = ternary5_encoded_len(ternary.len()).ok_or("TERNARY5 length overflow")?;
    let mut bytes = vec![0_u8; encoded_length];
    encode_ternary5(&ternary, &mut bytes)?;

    Ok(PackedMatrix {
        rows,
        columns,
        bytes,
        scales,
    })
}

fn make_packed_model(
    float: &FloatModelStorage,
) -> Result<PackedModelStorage, Box<dyn std::error::Error>> {
    let mut layers = Vec::with_capacity(LAYERS);
    for layer in &float.layers {
        layers.push(PackedLayer {
            attention_norm: layer.attention_norm.clone(),
            query: quantize_rows(&layer.query, HIDDEN, HIDDEN)?,
            key: quantize_rows(&layer.key, KV_WIDTH, HIDDEN)?,
            value: quantize_rows(&layer.value, KV_WIDTH, HIDDEN)?,
            ffn_norm: layer.ffn_norm.clone(),
            attention_output: quantize_rows(&layer.attention_output, HIDDEN, HIDDEN)?,
            gate: quantize_rows(&layer.gate, INTERMEDIATE, HIDDEN)?,
            up: quantize_rows(&layer.up, INTERMEDIATE, HIDDEN)?,
            down: quantize_rows(&layer.down, HIDDEN, INTERMEDIATE)?,
        });
    }

    Ok(PackedModelStorage {
        embeddings: quantize_rows(&float.embeddings, VOCABULARY, HIDDEN)?,
        final_norm: float.final_norm.clone(),
        layers,
    })
}

fn float_layer_weights(layers: &[FloatLayer]) -> Vec<DecoderLayerWeights<'_>> {
    layers
        .iter()
        .map(|layer| DecoderLayerWeights {
            attention_norm: &layer.attention_norm,
            query_projection: MatrixWeights::F32(&layer.query),
            key_projection: MatrixWeights::F32(&layer.key),
            value_projection: MatrixWeights::F32(&layer.value),
            ffn_norm: &layer.ffn_norm,
            attention_output: MatrixWeights::F32(&layer.attention_output),
            gate_projection: MatrixWeights::F32(&layer.gate),
            up_projection: MatrixWeights::F32(&layer.up),
            down_projection: MatrixWeights::F32(&layer.down),
        })
        .collect()
}

fn packed_layer_weights(layers: &[PackedLayer]) -> Vec<DecoderLayerWeights<'_>> {
    layers
        .iter()
        .map(|layer| DecoderLayerWeights {
            attention_norm: &layer.attention_norm,
            query_projection: MatrixWeights::Ternary5 {
                packed: &layer.query.bytes,
                row_scales: &layer.query.scales,
            },
            key_projection: MatrixWeights::Ternary5 {
                packed: &layer.key.bytes,
                row_scales: &layer.key.scales,
            },
            value_projection: MatrixWeights::Ternary5 {
                packed: &layer.value.bytes,
                row_scales: &layer.value.scales,
            },
            ffn_norm: &layer.ffn_norm,
            attention_output: MatrixWeights::Ternary5 {
                packed: &layer.attention_output.bytes,
                row_scales: &layer.attention_output.scales,
            },
            gate_projection: MatrixWeights::Ternary5 {
                packed: &layer.gate.bytes,
                row_scales: &layer.gate.scales,
            },
            up_projection: MatrixWeights::Ternary5 {
                packed: &layer.up.bytes,
                row_scales: &layer.up.scales,
            },
            down_projection: MatrixWeights::Ternary5 {
                packed: &layer.down.bytes,
                row_scales: &layer.down.scales,
            },
        })
        .collect()
}

fn float_storage_bytes(storage: &FloatModelStorage) -> usize {
    let mut elements = storage.embeddings.len() + storage.final_norm.len();
    for layer in &storage.layers {
        elements += layer.attention_norm.len()
            + layer.query.len()
            + layer.key.len()
            + layer.value.len()
            + layer.ffn_norm.len()
            + layer.attention_output.len()
            + layer.gate.len()
            + layer.up.len()
            + layer.down.len();
    }
    elements * core::mem::size_of::<f32>()
}

fn packed_matrix_bytes(matrix: &PackedMatrix) -> usize {
    matrix.bytes.len() + matrix.scales.len() * core::mem::size_of::<f32>()
}

fn packed_storage_bytes(storage: &PackedModelStorage) -> usize {
    let mut bytes = storage.final_norm.len() * core::mem::size_of::<f32>();
    bytes += packed_matrix_bytes(&storage.embeddings);
    for layer in &storage.layers {
        bytes += (layer.attention_norm.len() + layer.ffn_norm.len()) * core::mem::size_of::<f32>();
        bytes += packed_matrix_bytes(&layer.query);
        bytes += packed_matrix_bytes(&layer.key);
        bytes += packed_matrix_bytes(&layer.value);
        bytes += packed_matrix_bytes(&layer.attention_output);
        bytes += packed_matrix_bytes(&layer.gate);
        bytes += packed_matrix_bytes(&layer.up);
        bytes += packed_matrix_bytes(&layer.down);
    }
    bytes
}

fn make_config() -> DecoderModelConfig {
    DecoderModelConfig {
        layer: DecoderLayerConfig {
            hidden_size: HIDDEN,
            query_heads: QUERY_HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            intermediate_size: INTERMEDIATE,
            rms_epsilon: 1.0e-5,
            rope_theta: 10_000.0,
        },
        vocabulary_size: VOCABULARY,
        max_context: CONTEXT,
    }
}

fn measure_prefill(
    model: &OrionDecoder<'_>,
    prompt: &[u32],
) -> Result<(Duration, Vec<f32>), Box<dyn std::error::Error>> {
    let kv_elements = kv_cache_required_elements(LAYERS, CONTEXT, KV_HEADS, HEAD_DIM)?;
    let mut keys = vec![0.0_f32; kv_elements];
    let mut values = vec![0.0_f32; kv_elements];
    let mut scratch_storage = SessionBuffers::new()?;
    let scratch = scratch_storage.scratch();
    let mut session = model.create_session(&mut keys, &mut values, scratch)?;
    let mut logits = vec![0.0_f32; VOCABULARY];

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        session.prefill(black_box(prompt), black_box(&mut logits))?;
        black_box(&logits);
    }
    let elapsed = start.elapsed();
    Ok((elapsed, logits))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let float_storage = make_float_model();
    let packed_storage = make_packed_model(&float_storage)?;
    let float_layers = float_layer_weights(&float_storage.layers);
    let packed_layers = packed_layer_weights(&packed_storage.layers);

    let config = make_config();
    let float_model = OrionDecoder::new(
        config,
        DecoderModelWeights {
            token_embeddings: MatrixWeights::F32(&float_storage.embeddings),
            final_norm: &float_storage.final_norm,
            layers: &float_layers,
        },
    )?;
    let packed_model = OrionDecoder::new(
        config,
        DecoderModelWeights {
            token_embeddings: MatrixWeights::Ternary5 {
                packed: &packed_storage.embeddings.bytes,
                row_scales: &packed_storage.embeddings.scales,
            },
            final_norm: &packed_storage.final_norm,
            layers: &packed_layers,
        },
    )?;

    let prompt: Vec<u32> = (0..PROMPT_LEN)
        .map(|index| ((index * 17 + 1) % VOCABULARY) as u32)
        .collect();

    let (float_elapsed, float_logits) = measure_prefill(&float_model, &prompt)?;
    let (packed_elapsed, packed_logits) = measure_prefill(&packed_model, &prompt)?;

    let mut absolute_error_sum = 0.0_f64;
    let mut max_absolute_error = 0.0_f32;
    for (float_logit, packed_logit) in float_logits.iter().zip(&packed_logits) {
        let error = (float_logit - packed_logit).abs();
        absolute_error_sum += f64::from(error);
        max_absolute_error = max_absolute_error.max(error);
    }
    let mean_absolute_logit_error = absolute_error_sum / VOCABULARY as f64;
    let tokens_per_run = PROMPT_LEN * ITERATIONS;
    let float_tokens_per_second =
        tokens_per_run as f64 / float_elapsed.as_secs_f64();
    let packed_tokens_per_second =
        tokens_per_run as f64 / packed_elapsed.as_secs_f64();
    let packed_over_float = packed_tokens_per_second / float_tokens_per_second;
    let float_bytes = float_storage_bytes(&float_storage);
    let packed_bytes = packed_storage_bytes(&packed_storage);

    println!("ORION complete decoder: F32 vs TERNARY5 packed");
    println!(
        "shape: vocab={VOCABULARY}, hidden={HIDDEN}, layers={LAYERS}, query_heads={QUERY_HEADS}, kv_heads={KV_HEADS}, intermediate={INTERMEDIATE}"
    );
    println!(
        "prefill_tokens={PROMPT_LEN}, iterations={ITERATIONS}, measured_tokens={tokens_per_run}"
    );
    println!("F32 model weights: {float_bytes} bytes");
    println!("TERNARY5 model weights + row scales + F32 norms: {packed_bytes} bytes");
    println!(
        "weight_storage_ratio={:.2}x",
        float_bytes as f64 / packed_bytes as f64
    );
    println!(
        "F32 prefill: {:.0} tokens/s ({float_elapsed:?})",
        float_tokens_per_second
    );
    println!(
        "TERNARY5 prefill: {:.0} tokens/s ({packed_elapsed:?})",
        packed_tokens_per_second
    );
    println!("TERNARY5/F32 throughput ratio: {packed_over_float:.3}x");
    println!(
        "logit_error: mean_abs={mean_absolute_logit_error:.6}, max_abs={max_absolute_error:.6}"
    );
    println!(
        "note: deterministic synthetic weights; full two-layer model prefill only; not a trained model, quality test, or physical-device RSS measurement"
    );

    Ok(())
}
