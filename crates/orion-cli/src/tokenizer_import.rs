//! CLI offline para convertir tokenizer.json al formato ORION OTK/OTV v2.

use std::collections::HashSet;
use std::env;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use orion_import::{import_huggingface_tokenizer_json, HfTokenizerImportOptions};
use orion_tokenizer::Tokenizer;

const MAX_INPUT_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
struct CliOptions {
    input: PathBuf,
    output_otk: PathBuf,
    output_otv: PathBuf,
    model_vocab_size: u32,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    pad_token_id: Option<u32>,
}

fn usage() -> &'static str {
    "Uso:
  orion-tokenizer-import --input tokenizer.json --vocab-size N \\
      --out-otk tokenizer.otk --out-otv tokenizer.otv \\
      [--bos-id N] [--eos-id N] [--pad-id N]

Convierte offline el perfil ByteLevel BPE admitido de Hugging Face tokenizer.json
a los bloques ORION OTK/OTV v2. Los IDs y el tamaño del vocabulario se preservan.

No sobrescribe archivos existentes. Los dos archivos de salida se escriben solo
cuando la conversión y la validación del par OTK/OTV han terminado correctamente."
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("orion-tokenizer-import: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let options = match parse_arguments(env::args_os())? {
        Some(options) => options,
        None => {
            println!("{}", usage());
            return Ok(());
        }
    };

    let json = read_tokenizer_json(&options.input)?;
    let (otk, otv) = import_huggingface_tokenizer_json(
        &json,
        HfTokenizerImportOptions {
            model_vocab_size: options.model_vocab_size,
            bos_token_id: options.bos_token_id,
            eos_token_id: options.eos_token_id,
            pad_token_id: options.pad_token_id,
        },
    )
    .map_err(|error| format!("tokenizer.json no compatible con el perfil soportado: {error}"))?;

    let tokenizer = Tokenizer::parse(&otk, &otv)
        .map_err(|error| format!("los bloques OTK/OTV generados no son válidos: {error}"))?;
    if tokenizer.vocab_size() != options.model_vocab_size {
        return Err("el tamaño del vocabulario generado no coincide con --vocab-size".to_owned());
    }

    write_output_pair(&options.output_otk, &otk, &options.output_otv, &otv)?;

    println!("Conversión correcta: OTK/OTV v2 (ByteLevel BPE)");
    println!("Vocabulario: {} IDs", tokenizer.vocab_size());
    println!("Merges: {}", tokenizer.merge_count());
    println!(
        "OTK: {} bytes -> {}",
        otk.len(),
        options.output_otk.display()
    );
    println!(
        "OTV: {} bytes -> {}",
        otv.len(),
        options.output_otv.display()
    );
    println!("Los IDs originales se conservaron; BOS/EOS/PAD proceden de los argumentos.");
    Ok(())
}

fn parse_arguments<I>(arguments: I) -> Result<Option<CliOptions>, String>
where
    I: IntoIterator<Item = OsString>,
{
    let mut arguments = arguments.into_iter();
    arguments.next();

    let mut seen = HashSet::new();
    let mut input = None;
    let mut output_otk = None;
    let mut output_otv = None;
    let mut model_vocab_size = None;
    let mut bos_token_id = None;
    let mut eos_token_id = None;
    let mut pad_token_id = None;

    while let Some(argument) = arguments.next() {
        let flag = argument
            .into_string()
            .map_err(|_| "los nombres de argumento deben ser UTF-8".to_owned())?;
        if flag == "--help" || flag == "-h" {
            return Ok(None);
        }
        if !seen.insert(flag.clone()) {
            return Err(format!("argumento repetido: {flag}"));
        }

        let value = arguments
            .next()
            .ok_or_else(|| format!("falta el valor de {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--out-otk" => output_otk = Some(PathBuf::from(value)),
            "--out-otv" => output_otv = Some(PathBuf::from(value)),
            "--vocab-size" => {
                model_vocab_size = Some(parse_u32(&value, "--vocab-size")?);
            }
            "--bos-id" => bos_token_id = Some(parse_u32(&value, "--bos-id")?),
            "--eos-id" => eos_token_id = Some(parse_u32(&value, "--eos-id")?),
            "--pad-id" => pad_token_id = Some(parse_u32(&value, "--pad-id")?),
            _ => return Err(format!("argumento desconocido: {flag}\n\n{}", usage())),
        }
    }

    let input = input.ok_or_else(|| format!("falta --input\n\n{}", usage()))?;
    let output_otk = output_otk.ok_or_else(|| format!("falta --out-otk\n\n{}", usage()))?;
    let output_otv = output_otv.ok_or_else(|| format!("falta --out-otv\n\n{}", usage()))?;
    let model_vocab_size =
        model_vocab_size.ok_or_else(|| format!("falta --vocab-size\n\n{}", usage()))?;

    if model_vocab_size < 256 {
        return Err("--vocab-size debe ser al menos 256".to_owned());
    }
    if output_otk == output_otv {
        return Err("--out-otk y --out-otv deben ser rutas distintas".to_owned());
    }

    Ok(Some(CliOptions {
        input,
        output_otk,
        output_otv,
        model_vocab_size,
        bos_token_id,
        eos_token_id,
        pad_token_id,
    }))
}

fn parse_u32(value: &OsString, flag: &str) -> Result<u32, String> {
    value
        .to_str()
        .ok_or_else(|| format!("valor no UTF-8 para {flag}"))?
        .parse::<u32>()
        .map_err(|_| format!("valor numérico inválido para {flag}"))
}

fn read_tokenizer_json(path: &Path) -> Result<Vec<u8>, String> {
    let metadata = fs::metadata(path)
        .map_err(|error| format!("no se pudo inspeccionar {}: {error}", path.display()))?;
    if metadata.len() > MAX_INPUT_BYTES {
        return Err("tokenizer.json supera el límite de 64 MiB".to_owned());
    }

    let reserve = usize::try_from(metadata.len())
        .map_err(|_| "tokenizer.json no cabe en el espacio direccionable".to_owned())?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(reserve)
        .map_err(|_| "no se pudo reservar memoria para tokenizer.json".to_owned())?;
    File::open(path)
        .map_err(|error| format!("no se pudo abrir {}: {error}", path.display()))?
        .take(MAX_INPUT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("no se pudo leer {}: {error}", path.display()))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_INPUT_BYTES {
        return Err("tokenizer.json creció y superó el límite de 64 MiB".to_owned());
    }
    Ok(bytes)
}

/// Crea los dos archivos nuevos sin reemplazar salidas existentes.
///
/// Si la segunda escritura falla, elimina la primera salida creada por esta
/// operación para no dejar un par aparentemente completo.
fn write_output_pair(
    output_otk: &Path,
    otk: &[u8],
    output_otv: &Path,
    otv: &[u8],
) -> Result<(), String> {
    if output_otk == output_otv {
        return Err("las rutas OTK y OTV deben ser distintas".to_owned());
    }
    write_exclusive(output_otk, otk)?;
    if let Err(error) = write_exclusive(output_otv, otv) {
        let _ = fs::remove_file(output_otk);
        return Err(error);
    }
    Ok(())
}

fn write_exclusive(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| {
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                format!("no se sobrescribe un archivo existente: {}", path.display())
            } else {
                format!("no se pudo crear {}: {error}", path.display())
            }
        })?;

    if let Err(error) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(format!("no se pudo completar {}: {error}", path.display()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TEST_DIR: AtomicUsize = AtomicUsize::new(0);

    fn temporary_directory() -> PathBuf {
        let id = NEXT_TEST_DIR.fetch_add(1, Ordering::Relaxed);
        let directory = env::temp_dir().join(format!(
            "orion-tokenizer-import-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&directory).expect("create temp test directory");
        directory
    }

    #[test]
    fn parses_explicit_model_ids_and_paths() {
        let values = [
            "orion-tokenizer-import",
            "--input",
            "tokenizer.json",
            "--vocab-size",
            "151936",
            "--out-otk",
            "tokenizer.otk",
            "--out-otv",
            "token_vocab.otv",
            "--eos-id",
            "151645",
            "--pad-id",
            "151643",
        ]
        .into_iter()
        .map(OsString::from);
        let options = parse_arguments(values)
            .expect("valid args")
            .expect("options");
        assert_eq!(options.input, PathBuf::from("tokenizer.json"));
        assert_eq!(options.model_vocab_size, 151_936);
        assert_eq!(options.eos_token_id, Some(151_645));
        assert_eq!(options.pad_token_id, Some(151_643));
        assert_eq!(options.bos_token_id, None);
    }

    #[test]
    fn rejects_duplicate_flags_missing_values_and_same_output_path() {
        let repeated = [
            "orion-tokenizer-import",
            "--input",
            "a.json",
            "--input",
            "b.json",
        ]
        .into_iter()
        .map(OsString::from);
        assert!(parse_arguments(repeated).is_err());

        let missing = ["orion-tokenizer-import", "--input"]
            .into_iter()
            .map(OsString::from);
        assert!(parse_arguments(missing).is_err());

        let same = [
            "orion-tokenizer-import",
            "--input",
            "a.json",
            "--vocab-size",
            "256",
            "--out-otk",
            "same.bin",
            "--out-otv",
            "same.bin",
        ]
        .into_iter()
        .map(OsString::from);
        assert!(parse_arguments(same).is_err());
    }

    #[test]
    fn rolls_back_first_output_when_second_output_already_exists() {
        let directory = temporary_directory();
        let otk_path = directory.join("tokenizer.otk");
        let otv_path = directory.join("token_vocab.otv");
        fs::write(&otv_path, b"existing").expect("pre-create OTV");

        assert!(write_output_pair(&otk_path, b"new-otk", &otv_path, b"new-otv").is_err());
        assert!(!otk_path.exists());
        assert_eq!(fs::read(&otv_path).expect("read existing OTV"), b"existing");

        fs::remove_dir_all(directory).expect("remove temp test directory");
    }

    #[test]
    fn writes_both_blocks_and_refuses_to_overwrite_existing_outputs() {
        let directory = temporary_directory();
        let otk_path = directory.join("tokenizer.otk");
        let otv_path = directory.join("token_vocab.otv");

        write_output_pair(&otk_path, b"otk-block", &otv_path, b"otv-block").expect("write outputs");
        assert_eq!(fs::read(&otk_path).expect("read OTK"), b"otk-block");
        assert_eq!(fs::read(&otv_path).expect("read OTV"), b"otv-block");

        assert!(write_output_pair(&otk_path, b"replacement", &otv_path, b"replacement").is_err());
        assert_eq!(
            fs::read(&otk_path).expect("read original OTK"),
            b"otk-block"
        );
        assert_eq!(
            fs::read(&otv_path).expect("read original OTV"),
            b"otv-block"
        );

        fs::remove_dir_all(directory).expect("remove temp test directory");
    }
}
