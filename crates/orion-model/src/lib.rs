//! Arquitectura de referencia ORION Decoder v1.
//!
//! Incluye configuración binaria ORCF, validación de tensores y un decoder
//! Transformer causal con RoPE, GQA, RMSNorm, SwiGLU y KV cache acotada.

#![forbid(unsafe_code)]

pub mod config;
pub mod transformer;

pub use config::{ConfigError, DecoderConfig};
pub use transformer::{
    DecoderError, DecoderLayerWeights, DecoderModel, DecoderWeights, LinearWeights,
};
