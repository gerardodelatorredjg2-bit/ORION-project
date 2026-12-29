//! Lectores de checkpoints externos para la fase de importación de ORION.
//!
//! Este crate está separado del runtime de inferencia. Su primer lector abre
//! Safetensors con Read + Seek, valida el encabezado y las tablas de offsets,
//! y permite copiar un tensor a un buffer del llamador o transmitirlo a un
//! escritor sin cargar el archivo completo en RAM.

#![forbid(unsafe_code)]

mod safetensors;

pub use safetensors::{
    SafeTensorDType, SafeTensorError, SafeTensorLimits, SafeTensorMetadata, SafeTensorReader,
    SafeTensorTensorInfo,
};
