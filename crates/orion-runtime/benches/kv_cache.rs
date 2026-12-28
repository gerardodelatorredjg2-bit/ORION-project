//! Microbenchmark de escrituras por token en la KV cache fija.
//!
//! Ejecutar con: cargo bench -p orion-runtime --bench kv_cache.
//! Mide solo el almacenamiento incremental de K/V en buffers preasignados.

use std::hint::black_box;
use std::time::Instant;

use orion_runtime::kv_cache::{kv_cache_required_elements, KvCache, KvCacheError};

fn main() -> Result<(), KvCacheError> {
    const LAYERS: usize = 4;
    const CONTEXT: usize = 128;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 32;
    const ITERATIONS: usize = 20;

    let elements = kv_cache_required_elements(LAYERS, CONTEXT, KV_HEADS, HEAD_DIM)?;
    let mut keys = vec![0.0_f32; elements];
    let mut values = vec![0.0_f32; elements];
    let key = vec![0.125_f32; KV_HEADS * HEAD_DIM];
    let value = vec![-0.25_f32; KV_HEADS * HEAD_DIM];
    let mut cache = KvCache::new(
        &mut keys,
        &mut values,
        LAYERS,
        CONTEXT,
        KV_HEADS,
        HEAD_DIM,
    )?;

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        cache.reset();
        for _position in 0..CONTEXT {
            for layer in 0..LAYERS {
                let view = cache.append_layer(layer, &key, &value)?;
                black_box(view.keys);
                black_box(view.values);
                drop(view);
            }
        }
        black_box(cache.context_len());
    }
    let elapsed = start.elapsed();
    let tokens = ITERATIONS * CONTEXT;
    let total_bytes = cache.memory_bytes();

    println!("ORION fixed KV cache write benchmark");
    println!("layers={LAYERS}, context={CONTEXT}, kv_heads={KV_HEADS}, head_dim={HEAD_DIM}");
    println!("iterations={ITERATIONS}, cache_tokens={tokens}");
    println!("cache_write_tokens/s={:.0}", tokens as f64 / elapsed.as_secs_f64());
    println!("allocated K+V bytes={total_bytes}");
    println!("elapsed={elapsed:?}");
    println!("note: preallocated cache writes only; excludes attention, projections and full-model inference");

    Ok(())
}
