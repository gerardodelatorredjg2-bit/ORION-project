"""Entrenador SFT/pretraining de ORION_DECODER_V1 sobre ORSQ validado.

El entrenador solo abre train.orsq y validation.orsq; nunca recibe una ruta de
test ni intenta localizar test.orsq. Los checkpoints se escriben en shards
Safetensors F32, un shard por embedding, capa y norma final.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Iterator

from .architecture import DecoderArchitecture
from .orsq import OrsqError, OrsqReader
from .preflight import (
    PREFLIGHT_SCHEMA,
    PreflightError,
    _validate_run_manifest,
)
from .reference_decoder import ReferenceDecoderError, build_reference_decoder

SEQUENCE_SCHEMA = "orion-sequence-dataset-1"
TRAINER_VERSION = "0.2.0"
MAX_MANIFEST_BYTES = 16 * 1024 * 1024


class TrainingError(ValueError):
    """Manifiestos, datasets o configuración de entrenamiento no válidos."""


@dataclass(frozen=True)
class CheckedInputs:
    run: dict[str, Any]
    preflight: dict[str, Any]
    sequence_manifest: dict[str, Any]
    architecture: DecoderArchitecture
    sequence_dir: Path
    train_reader: OrsqReader
    validation_reader: OrsqReader
    run_manifest_sha256: str
    preflight_report_sha256: str
    sequence_manifest_sha256: str
    train_orsq_sha256: str
    validation_orsq_sha256: str


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"clave JSON duplicada: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"constante JSON no válida: {value}")


def _read_json(path: Path, *, label: str) -> tuple[dict[str, Any], bytes]:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise TrainingError(f"{label} debe ser un archivo regular, no un enlace simbólico")
    try:
        raw = source.read_bytes()
    except OSError as exc:
        raise TrainingError(f"no se pudo leer {label}: {exc}") from exc
    if len(raw) > MAX_MANIFEST_BYTES:
        raise TrainingError(f"{label} supera el límite de 16 MiB")
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise TrainingError(f"{label} no contiene JSON UTF-8 válido: {exc}") from exc
    if not isinstance(value, dict):
        raise TrainingError(f"{label} debe contener un objeto JSON")
    return value, raw


def _sha256_file(path: Path, *, label: str) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise TrainingError(f"no se pudo calcular SHA-256 de {label}: {exc}") from exc
    return digest.hexdigest()


def _sha256_value(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise TrainingError(f"{label} debe ser un SHA-256 hexadecimal")
    return value


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise TrainingError(f"{label} debe ser un entero positivo")
    return value


def _validate_split_metadata(
    *,
    split: str,
    sequence_dir: Path,
    manifest_entry: Any,
    preflight_entry: Any,
    vocabulary_size: int,
    sequence_length: int,
) -> tuple[OrsqReader, str]:
    if not isinstance(manifest_entry, dict) or not isinstance(preflight_entry, dict):
        raise TrainingError(f"faltan metadatos validados para el split {split}")
    expected_file = f"{split}.orsq"
    if manifest_entry.get("file") != expected_file:
        raise TrainingError(f"sequence-manifest.{split}.file debe ser {expected_file!r}")
    source_file = f"{split}.jsonl"
    if manifest_entry.get("source_file") != source_file:
        raise TrainingError(
            f"sequence-manifest.{split}.source_file debe ser {source_file!r}"
        )
    if preflight_entry.get("file") != source_file:
        raise TrainingError(f"preflight.{split}.file no coincide con {source_file}")
    expected_source_sha = _sha256_value(
        preflight_entry.get("sha256"),
        label=f"preflight.checked_splits.{split}.sha256",
    )
    actual_source_sha = _sha256_value(
        manifest_entry.get("source_sha256"),
        label=f"sequence-manifest.splits.{split}.source_sha256",
    )
    if expected_source_sha != actual_source_sha:
        raise TrainingError(
            f"el hash de origen {split}.jsonl no coincide entre preflight y ORSQ"
        )
    expected_records = _positive_int(
        preflight_entry.get("records"),
        label=f"preflight.checked_splits.{split}.records",
    )
    actual_records = _positive_int(
        manifest_entry.get("source_records"),
        label=f"sequence-manifest.splits.{split}.source_records",
    )
    if expected_records != actual_records:
        raise TrainingError(f"el conteo de registros fuente de {split} no coincide")
    if preflight_entry.get("use") != (
        "training" if split == "train" else "validation_only"
    ):
        raise TrainingError(f"el split {split} tiene un uso no permitido en preflight")

    expected_sha = _sha256_value(
        manifest_entry.get("sha256"),
        label=f"sequence-manifest.splits.{split}.sha256",
    )
    path = sequence_dir / expected_file
    if path.is_symlink() or not path.is_file():
        raise TrainingError(f"falta el archivo ORSQ regular {expected_file}")
    if path.stat().st_size != _positive_int(
        manifest_entry.get("bytes"),
        label=f"sequence-manifest.splits.{split}.bytes",
    ):
        raise TrainingError(f"el tamaño de {expected_file} cambió")
    actual_sha = _sha256_file(path, label=expected_file)
    if actual_sha != expected_sha:
        raise TrainingError(f"SHA-256 de {expected_file} no coincide con el manifiesto")

    try:
        reader = OrsqReader.open(path, max_sequence_length=sequence_length)
    except OrsqError as exc:
        raise TrainingError(f"{expected_file} no supera la validación ORSQ: {exc}") from exc
    if reader.header.vocabulary_size != vocabulary_size:
        raise TrainingError(f"{expected_file} usa otro tamaño de vocabulario")
    if reader.header.sequence_count != _positive_int(
        manifest_entry.get("sequences"),
        label=f"sequence-manifest.splits.{split}.sequences",
    ):
        raise TrainingError(f"el número de secuencias de {expected_file} no coincide")
    if reader.header.total_tokens != _positive_int(
        manifest_entry.get("tokens"),
        label=f"sequence-manifest.splits.{split}.tokens",
    ):
        raise TrainingError(f"el total de tokens de {expected_file} no coincide")
    if reader.header.body_sha256 != manifest_entry.get("body_sha256"):
        raise TrainingError(f"body_sha256 de {expected_file} no coincide")
    _positive_int(
        manifest_entry.get("target_tokens"),
        label=f"sequence-manifest.splits.{split}.target_tokens",
    )
    return reader, actual_sha


def validate_training_inputs(
    *,
    run_manifest_path: Path,
    preflight_report_path: Path,
    sequence_manifest_path: Path,
    sequence_dir: Path,
) -> CheckedInputs:
    sequence_root = Path(sequence_dir)
    if sequence_root.is_symlink() or not sequence_root.is_dir():
        raise TrainingError(
            "sequence_dir debe ser una carpeta existente y no un enlace simbólico"
        )
    run, run_bytes = _read_json(Path(run_manifest_path), label="run manifest")
    preflight, preflight_bytes = _read_json(
        Path(preflight_report_path),
        label="preflight report",
    )
    sequence, sequence_bytes = _read_json(
        Path(sequence_manifest_path),
        label="sequence manifest",
    )
    try:
        checked_run = _validate_run_manifest(run)
    except PreflightError as exc:
        raise TrainingError(f"run manifest no aprobado o incompatible: {exc}") from exc

    if checked_run["purpose"] not in {"pretraining", "sft"}:
        raise TrainingError("el entrenador solo admite purpose=pretraining o purpose=sft")
    if checked_run["model"]["architecture_id"] != "ORION_DECODER_V1":
        raise TrainingError("el entrenador actual solo admite ORION_DECODER_V1")
    try:
        architecture = DecoderArchitecture.from_mapping(
            run["model"]["architecture_config"]
        )
    except Exception as exc:
        raise TrainingError(f"architecture_config no válida: {exc}") from exc

    if preflight.get("schema_version") != PREFLIGHT_SCHEMA:
        raise TrainingError("preflight.schema_version no es compatible")
    if preflight.get("status") != "ready_to_start":
        raise TrainingError("preflight.status debe ser ready_to_start")
    if preflight.get("training_started") is not False:
        raise TrainingError("preflight debe ser un informe previo, no una ejecución")
    if preflight.get("test_sealed") is not True:
        raise TrainingError("preflight no confirma que test permanece sellado")
    if preflight.get("run_id") != checked_run["run_id"]:
        raise TrainingError("preflight pertenece a otro run_id")
    run_sha = hashlib.sha256(run_bytes).hexdigest()
    if preflight.get("run_manifest_sha256") != run_sha:
        raise TrainingError("run manifest cambió después del preflight")

    preflight_model = preflight.get("model")
    if not isinstance(preflight_model, dict):
        raise TrainingError("preflight.model debe ser un objeto")
    if preflight_model.get("model_id") != checked_run["model"]["model_id"]:
        raise TrainingError("preflight.model_id no coincide con run manifest")
    if preflight_model.get("architecture_id") != "ORION_DECODER_V1":
        raise TrainingError("preflight no corresponde a ORION_DECODER_V1")
    if preflight_model.get("parameter_target") != architecture.parameter_count:
        raise TrainingError("preflight.parameter_target no coincide con la arquitectura")
    if preflight_model.get("tokenizer_id") != checked_run["model"]["tokenizer_id"]:
        raise TrainingError("preflight.tokenizer_id no coincide con run manifest")
    if preflight_model.get("tokenizer_sha256") != checked_run["model"]["tokenizer_sha256"]:
        raise TrainingError("preflight.tokenizer_sha256 no coincide con run manifest")
    if preflight_model.get("vocabulary_size") != architecture.vocabulary_size:
        raise TrainingError("preflight.vocabulary_size no coincide con la arquitectura")

    recipe = checked_run["recipe"]
    if preflight.get("recipe") != recipe:
        raise TrainingError("preflight.recipe no coincide con run manifest")
    if sequence.get("schema_version") != SEQUENCE_SCHEMA:
        raise TrainingError("sequence-manifest.schema_version no es compatible")
    if sequence.get("format") != "ORSQ v1":
        raise TrainingError("sequence manifest debe declarar ORSQ v1")
    for field, expected in (
        ("run_id", checked_run["run_id"]),
        ("model_id", checked_run["model"]["model_id"]),
        ("architecture_id", "ORION_DECODER_V1"),
        ("corpus_id", preflight.get("corpus_id")),
        ("corpus_manifest_sha256", preflight.get("corpus_manifest_sha256")),
        ("audit_report_sha256", preflight.get("audit_report_sha256")),
        ("tokenizer_id", checked_run["model"]["tokenizer_id"]),
        ("tokenizer_bundle_sha256", checked_run["model"]["tokenizer_sha256"]),
        ("vocabulary_size", architecture.vocabulary_size),
        ("sequence_length", recipe["sequence_length"]),
    ):
        if sequence.get(field) != expected:
            raise TrainingError(f"sequence-manifest.{field} no coincide con los manifiestos aprobados")
    if sequence.get("test_opened") is not False or sequence.get("test_included") is not False:
        raise TrainingError("sequence manifest no confirma la exclusión del split test")

    splits = sequence.get("splits")
    preflight_splits = preflight.get("checked_splits")
    if not isinstance(splits, dict) or not isinstance(preflight_splits, dict):
        raise TrainingError("faltan los mapas de splits de sequence manifest o preflight")
    # Deliberadamente solo se consultan train y validation. No se abre ni se
    # resuelve ningún archivo, ruta o entrada de metadatos correspondiente a test.
    train_reader, train_sha = _validate_split_metadata(
        split="train",
        sequence_dir=Path(sequence_dir),
        manifest_entry=splits.get("train"),
        preflight_entry=preflight_splits.get("train"),
        vocabulary_size=architecture.vocabulary_size,
        sequence_length=recipe["sequence_length"],
    )
    validation_reader, validation_sha = _validate_split_metadata(
        split="validation",
        sequence_dir=Path(sequence_dir),
        manifest_entry=splits.get("validation"),
        preflight_entry=preflight_splits.get("validation"),
        vocabulary_size=architecture.vocabulary_size,
        sequence_length=recipe["sequence_length"],
    )
    return CheckedInputs(
        run=run,
        preflight=preflight,
        sequence_manifest=sequence,
        architecture=architecture,
        sequence_dir=Path(sequence_dir),
        train_reader=train_reader,
        validation_reader=validation_reader,
        run_manifest_sha256=run_sha,
        preflight_report_sha256=hashlib.sha256(preflight_bytes).hexdigest(),
        sequence_manifest_sha256=hashlib.sha256(sequence_bytes).hexdigest(),
        train_orsq_sha256=train_sha,
        validation_orsq_sha256=validation_sha,
    )


def _buffered_shuffle(
    reader: OrsqReader,
    *,
    buffer_size: int,
    rng: random.Random,
) -> Iterator[tuple[list[int], list[bool]]]:
    source = iter(reader.iter_sequences())
    buffer: list[tuple[list[int], list[bool]]] = []
    for _ in range(buffer_size):
        try:
            buffer.append(next(source))
        except StopIteration:
            break
    while buffer:
        index = rng.randrange(len(buffer))
        selected = buffer[index]
        try:
            buffer[index] = next(source)
        except StopIteration:
            buffer.pop(index)
        yield selected


def _micro_batches(
    reader: OrsqReader,
    *,
    batch_size: int,
    rng: random.Random | None = None,
    shuffle_buffer: int = 0,
) -> Iterator[list[tuple[list[int], list[bool]]]]:
    stream = (
        _buffered_shuffle(reader, buffer_size=shuffle_buffer, rng=rng)
        if rng is not None and shuffle_buffer > 0
        else reader.iter_sequences()
    )
    batch: list[tuple[list[int], list[bool]]] = []
    for sequence in stream:
        batch.append(sequence)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _collate(
    sequences: list[tuple[list[int], list[bool]]],
    *,
    torch: Any,
) -> tuple[Any, Any, Any, Any]:
    lengths = [len(token_ids) - 1 for token_ids, _mask in sequences]
    if not lengths or min(lengths) < 1:
        raise TrainingError("el batch contiene una secuencia demasiado corta")
    width = max(lengths)
    input_ids = torch.zeros((len(sequences), width), dtype=torch.long)
    labels = torch.zeros((len(sequences), width), dtype=torch.long)
    valid_mask = torch.zeros((len(sequences), width), dtype=torch.bool)
    loss_mask = torch.zeros((len(sequences), width), dtype=torch.bool)
    for row, ((token_ids, mask), length) in enumerate(zip(sequences, lengths)):
        input_ids[row, :length] = torch.tensor(token_ids[:-1], dtype=torch.long)
        labels[row, :length] = torch.tensor(token_ids[1:], dtype=torch.long)
        valid_mask[row, :length] = True
        loss_mask[row, :length] = torch.tensor(mask[1:], dtype=torch.bool)
    return input_ids, labels, valid_mask, loss_mask


def _autocast_context(torch: Any, *, device: Any, precision: str) -> Any:
    if precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


def _optimizer_update(
    *,
    model: Any,
    optimizer: Any,
    scaler: Any,
    micro_batches: list[list[tuple[list[int], list[bool]]]],
    torch: Any,
    functional: Any,
    device: Any,
    precision: str,
) -> tuple[float, int]:
    prepared = [
        _collate(batch, torch=torch)
        for batch in micro_batches
    ]
    total_targets = sum(int(mask.sum().item()) for _ids, _labels, _valid, mask in prepared)
    if total_targets <= 0:
        raise TrainingError("el grupo de acumulación no contiene objetivos supervisados")
    optimizer.zero_grad(set_to_none=True)
    loss_sum_value = 0.0
    for input_ids, labels, valid_mask, loss_mask in prepared:
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        valid_mask = valid_mask.to(device)
        loss_mask = loss_mask.to(device)
        with _autocast_context(torch, device=device, precision=precision):
            logits = model(input_ids, valid_mask=valid_mask)
            token_losses = functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                reduction="none",
            ).view_as(labels)
            loss_sum = token_losses.masked_select(loss_mask).sum()
            scaled_loss = loss_sum / float(total_targets)
        if not bool(torch.isfinite(loss_sum).item()):
            raise TrainingError("la pérdida de entrenamiento no es finita")
        scaler.scale(scaled_loss).backward()
        loss_sum_value += float(loss_sum.detach().item())

    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    if not bool(torch.isfinite(grad_norm).item()):
        raise TrainingError("la norma de gradiente no es finita")
    scaler.step(optimizer)
    scaler.update()
    return loss_sum_value, total_targets


def _evaluate(
    *,
    model: Any,
    reader: OrsqReader,
    batch_size: int,
    torch: Any,
    functional: Any,
    device: Any,
    precision: str,
) -> dict[str, float | int]:
    model.eval()
    total_loss = 0.0
    total_targets = 0
    with torch.no_grad():
        for batch in _micro_batches(reader, batch_size=batch_size):
            input_ids, labels, valid_mask, loss_mask = _collate(batch, torch=torch)
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            valid_mask = valid_mask.to(device)
            loss_mask = loss_mask.to(device)
            with _autocast_context(torch, device=device, precision=precision):
                logits = model(input_ids, valid_mask=valid_mask)
                token_losses = functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                    reduction="none",
                ).view_as(labels)
                loss_sum = token_losses.masked_select(loss_mask).sum()
            if not bool(torch.isfinite(loss_sum).item()):
                raise TrainingError("la pérdida de validación no es finita")
            total_loss += float(loss_sum.item())
            total_targets += int(loss_mask.sum().item())
    if total_targets <= 0:
        raise TrainingError("validation no contiene objetivos supervisados")
    mean_loss = total_loss / total_targets
    return {
        "loss": mean_loss,
        "target_tokens": total_targets,
    }


def _write_json_exclusive(path: Path, value: dict[str, Any]) -> None:
    encoded = (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    with path.open("xb") as handle:
        handle.write(encoded)
        handle.flush()


def _save_safetensors_shards(
    *,
    model: Any,
    architecture: DecoderArchitecture,
    output_dir: Path,
    save_file: Any,
) -> dict[str, Any]:
    parameters = dict(model.named_parameters())
    groups: list[list[str]] = [["token_embeddings.weight"]]
    for layer_index in range(architecture.layer_count):
        prefix = f"layers.{layer_index}."
        groups.append([name for name in parameters if name.startswith(prefix)])
    groups.append(["final_norm.weight"])
    flattened = [name for group in groups for name in group]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(parameters):
        raise TrainingError("el mapa de parámetros no coincide con ORION_DECODER_V1")

    weight_map: dict[str, str] = {}
    total_size = 0
    shard_hashes: dict[str, str] = {}
    shard_count = len(groups)
    for shard_index, names in enumerate(groups, start=1):
        filename = f"model-{shard_index:05d}-of-{shard_count:05d}.safetensors"
        shard_path = output_dir / filename
        tensors: dict[str, Any] = {}
        for name in names:
            parameter = parameters[name]
            if parameter.dtype != model.token_embeddings.weight.dtype:
                raise TrainingError(f"parámetro con dtype inesperado: {name}")
            cpu_tensor = parameter.detach().to(device="cpu", dtype=parameter.dtype).contiguous()
            tensors[name] = cpu_tensor
            weight_map[name] = filename
            total_size += parameter.numel() * parameter.element_size()
        save_file(
            tensors,
            str(shard_path),
            metadata={"format": "pt", "architecture": "ORION_DECODER_V1"},
        )
        shard_hashes[filename] = _sha256_file(shard_path, label=filename)

    _write_json_exclusive(
        output_dir / "model.safetensors.index.json",
        {
            "metadata": {"total_size": total_size},
            "weight_map": weight_map,
        },
    )
    return {
        "weight_map": weight_map,
        "total_size": total_size,
        "shards": shard_hashes,
    }


def _initialize_training_weights(model: Any, *, torch: Any, layer_count: int) -> str:
    """Use a stable GPT-style init; tied token embeddings must not keep nn.Embedding's std=1."""
    with torch.no_grad():
        for _name, parameter in model.named_parameters():
            if parameter.ndim == 1:
                parameter.fill_(1.0)
            else:
                torch.nn.init.normal_(parameter, mean=0.0, std=0.02)
        residual_scale = 1.0 / math.sqrt(2.0 * layer_count)
        for layer in model.layers:
            layer.attention_output.weight.mul_(residual_scale)
            layer.down_projection.weight.mul_(residual_scale)
    return "normal_std_0.02_residual_projections_scaled_1_sqrt_2_layers"


def _adamw_parameter_groups(
    model: Any,
    *,
    weight_decay: float,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    decay_parameters = [
        parameter for parameter in model.parameters() if parameter.ndim >= 2
    ]
    no_decay_parameters = [
        parameter for parameter in model.parameters() if parameter.ndim < 2
    ]
    if not decay_parameters or not no_decay_parameters:
        raise TrainingError("faltan grupos de parámetros para AdamW")
    groups = [
        {"params": decay_parameters, "weight_decay": weight_decay},
        {"params": no_decay_parameters, "weight_decay": 0.0},
    ]
    return groups, {
        "decay_parameter_count": sum(parameter.numel() for parameter in decay_parameters),
        "no_decay_parameter_count": sum(parameter.numel() for parameter in no_decay_parameters),
    }


def _select_device(torch: Any, requested: str) -> Any:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise TrainingError("se solicitó CUDA pero no hay una GPU CUDA disponible")
    return torch.device(requested)


def _enable_deterministic_execution(torch: Any) -> dict[str, Any]:
    """Enable strict deterministic PyTorch execution and return the previous process settings."""
    cudnn = torch.backends.cudnn
    cuda_matmul = torch.backends.cuda.matmul
    previous = {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": bool(cudnn.deterministic),
        "cudnn_benchmark": bool(cudnn.benchmark),
        "cudnn_allow_tf32": bool(cudnn.allow_tf32),
        "cuda_matmul_allow_tf32": bool(cuda_matmul.allow_tf32),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    # PyTorch requires this before the first CUDA BLAS operation for deterministic
    # cuBLAS kernels. Save/restore the caller's environment after the run.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    cudnn.deterministic = True
    cudnn.benchmark = False
    cudnn.allow_tf32 = False
    cuda_matmul.allow_tf32 = False
    return previous


def _restore_deterministic_execution(torch: Any, previous: dict[str, Any]) -> None:
    """Restore global PyTorch/backend settings changed for one training run."""
    torch.use_deterministic_algorithms(
        bool(previous["deterministic_algorithms"]),
        warn_only=bool(previous["deterministic_warn_only"]),
    )
    torch.backends.cudnn.deterministic = bool(previous["cudnn_deterministic"])
    torch.backends.cudnn.benchmark = bool(previous["cudnn_benchmark"])
    torch.backends.cudnn.allow_tf32 = bool(previous["cudnn_allow_tf32"])
    torch.backends.cuda.matmul.allow_tf32 = bool(previous["cuda_matmul_allow_tf32"])
    original_workspace = previous["cublas_workspace_config"]
    if original_workspace is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = str(original_workspace)


def train_decoder(
    *,
    run_manifest_path: Path,
    preflight_report_path: Path,
    sequence_manifest_path: Path,
    sequence_dir: Path,
    output_dir: Path,
    device_name: str = "auto",
    shuffle_buffer: int = 512,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Ejecuta el entrenamiento y publica un checkpoint Safetensors sin sobrescribir.

    max_steps permite limitar una ejecución de depuración; el informe conserva
    tanto la receta aprobada como el límite explícito aplicado.
    """
    if isinstance(shuffle_buffer, bool) or not isinstance(shuffle_buffer, int) or shuffle_buffer < 1:
        raise TrainingError("shuffle_buffer debe ser un entero positivo")
    if max_steps is not None and (
        isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1
    ):
        raise TrainingError("max_steps debe ser un entero positivo")
    checked = validate_training_inputs(
        run_manifest_path=Path(run_manifest_path),
        preflight_report_path=Path(preflight_report_path),
        sequence_manifest_path=Path(sequence_manifest_path),
        sequence_dir=Path(sequence_dir),
    )
    recipe = checked.run["recipe"]
    precision = recipe["precision"]
    if precision not in {"fp32", "bf16", "fp16"}:
        raise TrainingError("precision debe ser fp32, bf16 o fp16")

    destination = Path(output_dir)
    if destination.exists() or destination.is_symlink():
        raise TrainingError(f"output_dir ya existe; no se sobrescribe: {destination}")
    sequence_root = Path(sequence_dir).resolve(strict=True)
    resolved_destination = destination.resolve(strict=False)
    if resolved_destination == sequence_root or resolved_destination.is_relative_to(sequence_root):
        raise TrainingError("output_dir no puede ubicarse dentro del directorio ORSQ")

    try:
        import torch
        import torch.nn.functional as functional
        import safetensors
        from safetensors.torch import save_file
    except ImportError as exc:
        raise TrainingError(
            "faltan dependencias de entrenamiento; instala training/requirements-trainer.txt"
        ) from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    device = _select_device(torch, device_name)
    if precision == "fp16" and device.type != "cuda":
        raise TrainingError("precision=fp16 requiere CUDA; usa fp32 o bf16 en CPU")
    if precision not in {"fp32", "bf16", "fp16"}:
        raise TrainingError("precision debe ser fp32, bf16 o fp16")

    seed = recipe["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    try:
        model = build_reference_decoder(checked.architecture)
    except ReferenceDecoderError:
        raise
    initializer = _initialize_training_weights(
        model,
        torch=torch,
        layer_count=checked.architecture.layer_count,
    )
    parameter_groups, optimizer_group_counts = _adamw_parameter_groups(
        model,
        weight_decay=recipe["weight_decay"],
    )
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        parameter_groups,
        lr=recipe["learning_rate"],
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(precision == "fp16" and device.type == "cuda"),
    )
    determinism_state = _enable_deterministic_execution(torch)

    try:
        destination.mkdir(parents=False, exist_ok=False)
        total_train_loss = 0.0
        total_train_targets = 0
        optimizer_steps = 0
        trained_sequences = 0
        requested_epochs = float(recipe["epochs"])
        remaining_sequences = math.ceil(
            requested_epochs * checked.train_reader.header.sequence_count
        )
        batch_size = recipe["micro_batch_size"]
        accumulation = recipe["gradient_accumulation_steps"]
        sequence_count = checked.train_reader.header.sequence_count

        for epoch_index in range(math.ceil(requested_epochs)):
            epoch_budget = min(sequence_count, remaining_sequences)
            remaining_sequences -= epoch_budget
            if epoch_budget <= 0:
                break

            accumulation_group: list[list[tuple[list[int], list[bool]]]] = []
            micro_batch: list[tuple[list[int], list[bool]]] = []
            consumed = 0
            stream = _buffered_shuffle(
                checked.train_reader,
                buffer_size=min(shuffle_buffer, sequence_count),
                rng=rng,
            )
            for sequence in stream:
                if consumed >= epoch_budget or (
                    max_steps is not None and optimizer_steps >= max_steps
                ):
                    # Continúa drenando el ORSQ para completar su verificación SHA.
                    continue
                consumed += 1
                trained_sequences += 1
                micro_batch.append(sequence)
                if len(micro_batch) == batch_size:
                    accumulation_group.append(micro_batch)
                    micro_batch = []
                if len(accumulation_group) == accumulation:
                    loss_sum, target_count = _optimizer_update(
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        micro_batches=accumulation_group,
                        torch=torch,
                        functional=functional,
                        device=device,
                        precision=precision,
                    )
                    total_train_loss += loss_sum
                    total_train_targets += target_count
                    optimizer_steps += 1
                    accumulation_group = []
            if micro_batch:
                accumulation_group.append(micro_batch)
            if accumulation_group and (
                max_steps is None or optimizer_steps < max_steps
            ):
                loss_sum, target_count = _optimizer_update(
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    micro_batches=accumulation_group,
                    torch=torch,
                    functional=functional,
                    device=device,
                    precision=precision,
                )
                total_train_loss += loss_sum
                total_train_targets += target_count
                optimizer_steps += 1
            if max_steps is not None and optimizer_steps >= max_steps:
                break

        if optimizer_steps <= 0 or total_train_targets <= 0:
            raise TrainingError("la receta no produjo ningún paso de optimización")
        train_loss = total_train_loss / total_train_targets
        validation = _evaluate(
            model=model,
            reader=checked.validation_reader,
            batch_size=batch_size,
            torch=torch,
            functional=functional,
            device=device,
            precision=precision,
        )
        shard_info = _save_safetensors_shards(
            model=model,
            architecture=checked.architecture,
            output_dir=destination,
            save_file=save_file,
        )
        _write_json_exclusive(
            destination / "config.json",
            {
                "model_id": checked.run["model"]["model_id"],
                "architecture_id": "ORION_DECODER_V1",
                "architecture_config": asdict(checked.architecture),
                "parameter_count": checked.architecture.parameter_count,
                "vocabulary_size": checked.architecture.vocabulary_size,
                "max_context": checked.architecture.max_context,
                "tie_word_embeddings": True,
                "tensor_dtype": "F32",
            },
        )

        try:
            torch_version = torch.__version__
        except Exception:
            torch_version = "unknown"
        try:
            safetensors_version = safetensors.__version__
        except Exception:
            safetensors_version = "unknown"
        report = {
            "schema_version": "orion-training-result-1",
            "trainer_version": TRAINER_VERSION,
            "status": "completed",
            "run_id": checked.run["run_id"],
            "model_id": checked.run["model"]["model_id"],
            "architecture_id": "ORION_DECODER_V1",
            "parameter_count": checked.architecture.parameter_count,
            "device": str(device),
            "precision": precision,
            "seed": seed,
            "determinism": {
                "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "scope": "same software versions and hardware; cross-device bit identity is not guaranteed",
            },
            "recipe": recipe,
            "max_steps_override": max_steps,
            "optimizer": "AdamW",
            "optimizer_parameter_groups": optimizer_group_counts,
            "initializer": initializer,
            "gradient_accumulation_steps": accumulation,
            "gradient_clip_norm": 1.0,
            "epochs_requested": requested_epochs,
            "sequences_used": trained_sequences,
            "optimizer_steps": optimizer_steps,
            "train_loss": train_loss,
            "train_target_tokens": total_train_targets,
            "validation_loss": validation["loss"],
            "validation_target_tokens": validation["target_tokens"],
            "versions": {
                "python": platform.python_version(),
                "pytorch": str(torch_version),
                "safetensors": str(safetensors_version),
            },
            "provenance": {
                "run_manifest_sha256": checked.run_manifest_sha256,
                "preflight_report_sha256": checked.preflight_report_sha256,
                "sequence_manifest_sha256": checked.sequence_manifest_sha256,
                "corpus_id": checked.sequence_manifest["corpus_id"],
                "corpus_manifest_sha256": checked.sequence_manifest["corpus_manifest_sha256"],
                "audit_report_sha256": checked.sequence_manifest["audit_report_sha256"],
                "tokenizer_id": checked.sequence_manifest["tokenizer_id"],
                "tokenizer_bundle_sha256": checked.sequence_manifest["tokenizer_bundle_sha256"],
                "train_orsq_sha256": checked.train_orsq_sha256,
                "validation_orsq_sha256": checked.validation_orsq_sha256,
            },
            "checkpoint": {
                "format": "Safetensors",
                "dtype": "F32",
                "shards": shard_info["shards"],
                "index": "model.safetensors.index.json",
                "total_tensor_bytes": shard_info["total_size"],
                "weight_map": shard_info["weight_map"],
            },
            "test_opened": False,
            "test_included": False,
            "notes": [
                "Only train.orsq is used for gradient updates.",
                "validation.orsq is used only for loss evaluation.",
                "No test path or test file is opened by this trainer.",
                "Checkpoint tensors are F32 master parameters; optimizer state is not included.",
                "This report records a training run, not a quality certification or Rust-logit parity result.",
            ],
        }
        _write_json_exclusive(destination / "training-report.json", report)
        return report
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    finally:
        _restore_deterministic_execution(torch, determinism_state)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orion-train-decoder",
        description="Entrena ORION_DECODER_V1 desde ORSQ validado y exporta Safetensors.",
    )
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--preflight-report", type=Path, required=True)
    parser.add_argument("--sequence-manifest", type=Path, required=True)
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--shuffle-buffer", type=int, default=512)
    parser.add_argument("--max-steps", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = train_decoder(
            run_manifest_path=args.run_manifest,
            preflight_report_path=args.preflight_report,
            sequence_manifest_path=args.sequence_manifest,
            sequence_dir=args.sequence_dir,
            output_dir=args.output_dir,
            device_name=args.device,
            shuffle_buffer=args.shuffle_buffer,
            max_steps=args.max_steps,
        )
    except (TrainingError, OrsqError, PreflightError, OSError) as exc:
        print(f"orion-train-decoder: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
