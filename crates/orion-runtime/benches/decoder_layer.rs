//! Microbenchmark de un forward incremental de un bloque decoder ORION.
//!
//! Ejecutar con: cargo bench -p orion-runtime --bench decoder_layer.
//! Mide una capa con pesos sintéticos y KV cache preasignada, no un LLM entrenado.

use std::hint::black_box;
use std::time::Instant;

use orion_runtime::attention::RopeLayout;
use orion_runtime::decoder_layer::{
    decoder_layer_forward, DecoderLayerConfig, DecoderLayerScratch, DecoderLayerWeights,
};
use orion_runtime::kv_cache::{kv_cache_required_elements, KvCache};
use orion_runtime::linear::MatrixWeights;

fn diagonal(rows: usize, columns: usize, scale: f32) -> Vec<f32> {
    let mut values = vec![0.0_f32; rows * columns];
    for index in 0..rows.min(columns) {
        values[index * columns + index] = scale;
    }
    values
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const HIDDEN: usize = 64;
    const QUERY_HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = HIDDEN / QUERY_HEADS;
    const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
    const INTERMEDIATE: usize = 128;
    const CONTEXT: usize = 32;
    const ITERATIONS: usize = 4;

    let norm = vec![1.0_f32; HIDDEN];
    let q_projection = diagonal(HIDDEN, HIDDEN, 0.1);
    let k_projection = diagonal(KV_WIDTH, HIDDEN, 0.1);
    let v_projection = diagonal(KV_WIDTH, HIDDEN, 0.1);
    let o_projection = diagonal(HIDDEN, HIDDEN, 0.1);
    let gate_projection = diagonal(INTERMEDIATE, HIDDEN, 0.01);
    let up_projection = diagonal(INTERMEDIATE, HIDDEN, 0.01);
    let down_projection = diagonal(HIDDEN, INTERMEDIATE, 0.01);
    let weights = DecoderLayerWeights {
        attention_norm: &norm,
        query_projection: MatrixWeights::F32(&q_projection),
        key_projection: MatrixWeights::F32(&k_projection),
        value_projection: MatrixWeights::F32(&v_projection),
        query_bias: None,
        key_bias: None,
        value_bias: None,
        ffn_norm: &norm,
        attention_output: MatrixWeights::F32(&o_projection),
        gate_projection: MatrixWeights::F32(&gate_projection),
        up_projection: MatrixWeights::F32(&up_projection),
        down_projection: MatrixWeights::F32(&down_projection),
    };
    let config = DecoderLayerConfig {
        hidden_size: HIDDEN,
        query_heads: QUERY_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        intermediate_size: INTERMEDIATE,
        rms_epsilon: 1.0e-5,
        rope_theta: 10_000.0,
        rope_layout: RopeLayout::Interleaved,
    };

    let elements = kv_cache_required_elements(1, CONTEXT, KV_HEADS, HEAD_DIM)?;
    let mut keys = vec![0.0_f32; elements];
    let mut values = vec![0.0_f32; elements];
    let mut cache = KvCache::new(&mut keys, &mut values, 1, CONTEXT, KV_HEADS, HEAD_DIM)?;

    let mut hidden = vec![0.0_f32; HIDDEN];
    let mut residual = vec![0.0_f32; HIDDEN];
    let mut normalized = vec![0.0_f32; HIDDEN];
    let mut query = vec![0.0_f32; HIDDEN];
    let mut key = vec![0.0_f32; KV_WIDTH];
    let mut value = vec![0.0_f32; KV_WIDTH];
    let mut attention = vec![0.0_f32; HIDDEN];
    let mut scores = vec![0.0_f64; CONTEXT];
    let mut gate = vec![0.0_f32; INTERMEDIATE];
    let mut up = vec![0.0_f32; INTERMEDIATE];
    let mut scratch = DecoderLayerScratch {
        residual: &mut residual,
        normalized: &mut normalized,
        query: &mut query,
        key: &mut key,
        value: &mut value,
        attention: &mut attention,
        scores: &mut scores,
        gate: &mut gate,
        up: &mut up,
    };

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        cache.reset();
        for position in 0..CONTEXT {
            hidden.fill(0.01);
            decoder_layer_forward(
                config,
                0,
                u32::try_from(position)?,
                weights,
                &mut hidden,
                &mut scratch,
                &mut cache,
            )?;
        }
        black_box(&hidden);
        black_box(cache.context_len());
    }
    let elapsed = start.elapsed();
    let tokens = ITERATIONS * CONTEXT;
    println!("ORION decoder layer CPU microbenchmark");
    println!("hidden={HIDDEN}, query_heads={QUERY_HEADS}, kv_heads={KV_HEADS}, intermediate={INTERMEDIATE}, context={CONTEXT}");
    println!("iterations={ITERATIONS}, completed_tokens={tokens}");
    println!(
        "decoder_layer_tokens/s={:.0}",
        tokens as f64 / elapsed.as_secs_f64()
    );
    println!("elapsed={elapsed:?}");
    println!("note: one synthetic decoder layer; excludes trained weights, ORX loader, tokenizer, final LM head and full-model generation");

    Ok(())
}
