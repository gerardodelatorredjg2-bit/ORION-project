use std::convert::Infallible;
use std::hint::black_box;
use std::time::Instant;

use orion_runtime::generation::{
    generate_into, AutoregressiveModel, GenerationConfig, SamplerScratch, Sampling,
};
use std::sync::atomic::AtomicBool;

const VOCAB_SIZE: usize = 32_000;
const GENERATED_TOKENS: usize = 64;

struct ConstantLogitsModel {
    vocabulary_size: usize,
}

impl AutoregressiveModel for ConstantLogitsModel {
    type Error = Infallible;

    fn vocab_size(&self) -> usize {
        self.vocabulary_size
    }

    fn reset(&mut self) {}

    fn prefill(&mut self, _prompt: &[u32], logits: &mut [f32]) -> Result<(), Self::Error> {
        for (index, logit) in logits.iter_mut().enumerate() {
            *logit = ((index * 17 % 97) as f32) * 0.05 - 2.4;
        }
        Ok(())
    }

    fn advance(&mut self, _token_id: u32, _logits: &mut [f32]) -> Result<(), Self::Error> {
        Ok(())
    }
}

fn run(sampling: Sampling, label: &str) {
    let mut model = ConstantLogitsModel {
        vocabulary_size: VOCAB_SIZE,
    };
    let mut logits = vec![0.0_f32; VOCAB_SIZE];
    let mut output = vec![0_u32; GENERATED_TOKENS];
    let mut scratch = SamplerScratch::new(VOCAB_SIZE).expect("sampler scratch");
    let cancellation = AtomicBool::new(false);
    let config = GenerationConfig {
        max_new_tokens: GENERATED_TOKENS,
        eos_token_id: None,
        sampling,
        seed: 42,
    };

    let start = Instant::now();
    let result = generate_into(
        &mut model,
        &[],
        &mut output,
        &mut logits,
        &mut scratch,
        &cancellation,
        config,
    )
    .expect("generate benchmark tokens");
    let elapsed = start.elapsed();
    let tokens_per_second = result.generated_tokens as f64 / elapsed.as_secs_f64();

    black_box(&output[..result.generated_tokens]);
    println!(
        "{label}: vocab={VOCAB_SIZE} generated={} elapsed={:.3?} sampler_tokens/s={:.0}",
        result.generated_tokens, elapsed, tokens_per_second
    );
}

fn main() {
    run(Sampling::Greedy, "Greedy");
    run(
        Sampling::TopK {
            k: 40,
            temperature: 0.8,
        },
        "TopK",
    );
    run(
        Sampling::TopP {
            p: 0.9,
            temperature: 0.8,
        },
        "TopP",
    );
}
