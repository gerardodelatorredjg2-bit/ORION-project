//! Herramienta de inspección ORX sin dependencias de red.

use std::env;
use std::fs::File;
use std::process::ExitCode;

use orion_runtime::manifest::ModelManifest;
use orion_tokenizer::Tokenizer;
use orx_format::{reader::OrxReader, BLOCK_MANIFEST};

const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;
const MAX_TOKENIZER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_VOCAB_BYTES: u64 = 64 * 1024 * 1024;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("orion-inspect: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut arguments = env::args_os();
    let program = arguments.next().unwrap_or_default();
    let path = match (arguments.next(), arguments.next()) {
        (Some(path), None) => path,
        _ => {
            let name = program.to_string_lossy();
            return Err(format!("uso: {} <archivo.orx>", name));
        }
    };

    let file =
        File::open(&path).map_err(|error| format!("no se pudo abrir el archivo: {error}"))?;
    let mut reader =
        OrxReader::open(file).map_err(|error| format!("contenedor ORX inválido: {error}"))?;

    let header = reader.header();
    println!(
        "ORX {}.{}.{}",
        header.version.major, header.version.minor, header.version.patch
    );
    println!("Tamaño: {} bytes", header.file_size);
    println!("Bloques: {}", reader.entries().len());

    let manifest_index = reader
        .entries()
        .iter()
        .position(|entry| entry.block_kind == BLOCK_MANIFEST)
        .ok_or_else(|| "falta el bloque MANIFEST".to_owned())?;
    let manifest_entry = reader.entries()[manifest_index];

    if manifest_entry.codec != orx_format::CODEC_RAW || manifest_entry.quantization != 0 {
        return Err("el bloque MANIFEST debe usar RAW sin cuantización".to_owned());
    }
    if manifest_entry.stored_length > MAX_MANIFEST_BYTES {
        return Err("el manifiesto supera el límite de inspección de 1 MiB".to_owned());
    }

    let manifest_length = usize::try_from(manifest_entry.stored_length)
        .map_err(|_| "el manifiesto no cabe en el espacio direccionable".to_owned())?;
    let mut manifest_bytes = vec![0_u8; manifest_length];
    reader
        .read_block_into(manifest_index, &mut manifest_bytes)
        .map_err(|error| format!("no se pudo leer/verificar el manifiesto: {error}"))?;

    let manifest = ModelManifest::parse(&manifest_bytes, reader.entries())
        .map_err(|error| format!("esquema de manifiesto inválido: {error}"))?;

    println!("Arquitectura: {}", manifest.architecture_id);
    println!("Vocabulario: {}", manifest.vocabulary_size);
    println!("Dimensión oculta: {}", manifest.hidden_size);
    println!("Capas: {}", manifest.layer_count);
    println!("Contexto máximo: {}", manifest.max_context);
    println!("Tensores: {}", manifest.tensor_count);
    println!("Parámetros declarados: {}", manifest.parameter_count);

    let tokenizer_index = usize::try_from(manifest.tokenizer_block_index)
        .map_err(|_| "índice de tokenizer no direccionable".to_owned())?;
    let vocab_index = usize::try_from(manifest.vocabulary_block_index)
        .map_err(|_| "índice de vocabulario no direccionable".to_owned())?;
    let tokenizer_entry = *reader
        .entries()
        .get(tokenizer_index)
        .ok_or_else(|| "índice de tokenizer fuera del directorio".to_owned())?;
    let vocab_entry = *reader
        .entries()
        .get(vocab_index)
        .ok_or_else(|| "índice de vocabulario fuera del directorio".to_owned())?;
    if tokenizer_entry.stored_length > MAX_TOKENIZER_BYTES {
        return Err("el bloque tokenizer supera el límite de 64 MiB".to_owned());
    }
    if vocab_entry.stored_length > MAX_VOCAB_BYTES {
        return Err("el bloque de vocabulario supera el límite de 64 MiB".to_owned());
    }

    let tokenizer_length = usize::try_from(tokenizer_entry.stored_length)
        .map_err(|_| "bloque tokenizer no direccionable".to_owned())?;
    let vocab_length = usize::try_from(vocab_entry.stored_length)
        .map_err(|_| "bloque vocabulario no direccionable".to_owned())?;
    let mut tokenizer_bytes = vec![0_u8; tokenizer_length];
    let mut vocab_bytes = vec![0_u8; vocab_length];
    reader
        .read_block_into(tokenizer_index, &mut tokenizer_bytes)
        .map_err(|error| format!("no se pudo leer/verificar el tokenizer: {error}"))?;
    reader
        .read_block_into(vocab_index, &mut vocab_bytes)
        .map_err(|error| format!("no se pudo leer/verificar el vocabulario: {error}"))?;
    let tokenizer = Tokenizer::parse(&tokenizer_bytes, &vocab_bytes)
        .map_err(|error| format!("tokenizer ORION inválido: {error}"))?;
    match tokenizer {
        Tokenizer::Native(_) => println!("Tokenizer: OTK/OTV v1 (byte-BPE nativo)"),
        Tokenizer::HuggingFace(_) => println!("Tokenizer: OTK/OTV v2 (ByteLevel BPE)"),
    }
    println!("Tokens: {}", tokenizer.vocab_size());
    println!("Merges: {}", tokenizer.merge_count());
    println!("Descriptores de tensor:");
    for index in 0..manifest.tensor_count as usize {
        let tensor = manifest
            .tensor(index)
            .ok_or_else(|| format!("descriptor de tensor inválido en posición {index}"))?;
        println!(
            "  id={} bloque={} tipo={:?} cuant={} forma={:?} elementos={} escala={}",
            tensor.tensor_id,
            tensor.block_index,
            tensor.dtype,
            tensor.quantization,
            &tensor.dimensions[..usize::from(tensor.rank)],
            tensor.element_count,
            if tensor.scale_tensor_id == u32::MAX {
                "ninguna".to_owned()
            } else {
                tensor.scale_tensor_id.to_string()
            }
        );
    }

    println!(
        "Nota: se verificaron los checksums del manifiesto y de los bloques OTK/OTV. Los checksums de pesos se comprueban al leer cada bloque durante la carga."
    );
    Ok(())
}
