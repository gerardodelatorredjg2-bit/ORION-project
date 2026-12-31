"""Preflight estricto y reproducible para ejecutar entrenamiento ORION-Core.

Esta herramienta verifica configuración, revisión de derechos, manifiestos y
hashes de los splits. Nunca inicia un entrenamiento ni modifica los datos.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

from .architecture import ArchitectureError, DecoderArchitecture

TOOL_VERSION = "0.1.0"
RUN_SCHEMA = "orion-training-run-1"
AUDIT_SCHEMA = "orion-corpus-audit-1"
PREFLIGHT_SCHEMA = "orion-training-preflight-1"
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_JSONL_LINE_BYTES = 8 * 1024 * 1024
SPLITS = ("train", "validation", "test")
PLACEHOLDERS = {"", "pending", "todo", "tbd", "unknown", "unspecified", "none", "null"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class PreflightError(ValueError):
    """Configuración o artefactos que no cumplen las garantías del preflight."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"clave JSON duplicada: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"constante JSON no válida: {value}")


def _load_json(path: Path, *, label: str) -> tuple[Any, bytes]:
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_JSON_BYTES + 1)
    except OSError as exc:
        raise PreflightError(f"no se pudo leer {label}: {exc}") from exc
    if len(raw) > MAX_JSON_BYTES:
        raise PreflightError(f"{label} supera el límite de {MAX_JSON_BYTES} bytes")
    try:
        parsed = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise PreflightError(f"{label} no contiene JSON UTF-8 válido: {exc}") from exc
    return parsed, raw


def _object(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PreflightError(f"{label} debe ser un objeto JSON")
    return value


def _text(mapping: dict[str, Any], key: str, *, label: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise PreflightError(f"{label}.{key} debe ser texto no vacío")
    if value.strip().lower() in PLACEHOLDERS:
        raise PreflightError(f"{label}.{key} no puede ser un marcador pendiente")
    return value.strip()


def _positive_int(mapping: dict[str, Any], key: str, *, label: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise PreflightError(f"{label}.{key} debe ser un entero positivo")
    return value


def _nonnegative_int(mapping: dict[str, Any], key: str, *, label: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PreflightError(f"{label}.{key} debe ser un entero no negativo")
    return value


def _finite_number(
    mapping: dict[str, Any],
    key: str,
    *,
    label: str,
    minimum: float,
    inclusive: bool,
) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PreflightError(f"{label}.{key} debe ser numérico")
    number = float(value)
    if not math.isfinite(number):
        raise PreflightError(f"{label}.{key} debe ser finito")
    invalid = number < minimum if inclusive else number <= minimum
    if invalid:
        comparator = "mayor o igual" if inclusive else "mayor"
        raise PreflightError(f"{label}.{key} debe ser {comparator} que {minimum}")
    return number


def _sha256_value(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise PreflightError(f"{label} debe ser un SHA-256 hexadecimal de 64 caracteres")
    return value


def _date(value: str, *, label: str) -> None:
    try:
        dt.date.fromisoformat(value[:10])
    except (TypeError, ValueError) as exc:
        raise PreflightError(f"{label} debe contener una fecha ISO válida") from exc


def _file_sha256(path: Path, *, label: str) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise PreflightError(f"no se pudo leer {label}: {exc}") from exc
    return digest.hexdigest()


def _count_and_validate_jsonl(path: Path, *, expected_split: str) -> int:
    count = 0
    try:
        with path.open("rb") as handle:
            for line_number, raw in enumerate(handle, start=1):
                if len(raw) > MAX_JSONL_LINE_BYTES:
                    raise PreflightError(
                        f"{path.name}: línea {line_number} supera el límite de "
                        f"{MAX_JSONL_LINE_BYTES} bytes"
                    )
                if not raw.strip():
                    raise PreflightError(f"{path.name}: línea vacía en {line_number}")
                try:
                    record = json.loads(
                        raw.decode("utf-8"),
                        object_pairs_hook=_unique_object,
                        parse_constant=_reject_constant,
                    )
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    raise PreflightError(
                        f"{path.name}: JSON inválido en línea {line_number}: {exc}"
                    ) from exc
                if not isinstance(record, dict) or record.get("split") != expected_split:
                    raise PreflightError(
                        f"{path.name}: la línea {line_number} no pertenece al split "
                        f"{expected_split}"
                    )
                record_id = record.get("id")
                if not isinstance(record_id, str) or not record_id.strip():
                    raise PreflightError(
                        f"{path.name}: falta id en la línea {line_number}"
                    )
                count += 1
    except OSError as exc:
        raise PreflightError(f"no se pudo validar {path.name}: {exc}") from exc
    return count


def _validate_run_manifest(run: dict[str, Any]) -> dict[str, Any]:
    if run.get("schema_version") != RUN_SCHEMA:
        raise PreflightError(f"run.schema_version debe ser {RUN_SCHEMA!r}")
    if run.get("status") != "approved":
        raise PreflightError("run.status debe ser 'approved' antes del preflight")

    _text(run, "run_id", label="run")
    purpose = _text(run, "purpose", label="run")
    if purpose not in {"pretraining", "sft", "preference", "evaluation"}:
        raise PreflightError("run.purpose debe ser pretraining, sft, preference o evaluation")

    approval = _object(run.get("approval"), label="run.approval")
    _text(approval, "reviewed_by", label="run.approval")
    reviewed_at = _text(approval, "reviewed_at", label="run.approval")
    _date(reviewed_at, label="run.approval.reviewed_at")
    _text(approval, "evidence_uri", label="run.approval")
    _text(approval, "notes", label="run.approval")

    model = _object(run.get("model"), label="run.model")
    _text(model, "model_id", label="run.model")
    _text(model, "family", label="run.model")
    parameter_target = _positive_int(model, "parameter_target", label="run.model")
    architecture_id = _text(model, "architecture_id", label="run.model")

    tokenizer = _object(model.get("tokenizer"), label="run.model.tokenizer")
    _text(tokenizer, "id", label="run.model.tokenizer")
    tokenizer_sha = _sha256_value(
        tokenizer.get("sha256"), label="run.model.tokenizer.sha256"
    )
    vocabulary_size = _positive_int(
        tokenizer, "vocabulary_size", label="run.model.tokenizer"
    )

    recipe = _object(run.get("recipe"), label="run.recipe")
    seed = _nonnegative_int(recipe, "seed", label="run.recipe")
    sequence_length = _positive_int(recipe, "sequence_length", label="run.recipe")
    micro_batch_size = _positive_int(recipe, "micro_batch_size", label="run.recipe")
    gradient_accumulation_steps = _positive_int(
        recipe, "gradient_accumulation_steps", label="run.recipe"
    )
    epochs = _finite_number(
        recipe, "epochs", label="run.recipe", minimum=0.0, inclusive=False
    )
    learning_rate = _finite_number(
        recipe, "learning_rate", label="run.recipe", minimum=0.0, inclusive=False
    )
    weight_decay = _finite_number(
        recipe, "weight_decay", label="run.recipe", minimum=0.0, inclusive=True
    )
    precision = _text(recipe, "precision", label="run.recipe")
    if precision not in {"fp32", "fp16", "bf16"}:
        raise PreflightError("run.recipe.precision debe ser fp32, fp16 o bf16")

    architecture_summary: dict[str, Any] | None = None
    if architecture_id == "ORION_DECODER_V1":
        architecture_config = _object(
            model.get("architecture_config"),
            label="run.model.architecture_config",
        )
        try:
            decoder = DecoderArchitecture.from_mapping(architecture_config)
        except ArchitectureError as exc:
            raise PreflightError(f"run.model.architecture_config: {exc}") from exc
        if decoder.vocabulary_size != vocabulary_size:
            raise PreflightError(
                "architecture_config.vocabulary_size no coincide con tokenizer.vocabulary_size"
            )
        if decoder.parameter_count != parameter_target:
            raise PreflightError(
                "run.model.parameter_target no coincide con el conteo exacto "
                f"de ORION_DECODER_V1 ({decoder.parameter_count})"
            )
        if sequence_length > decoder.max_context:
            raise PreflightError(
                "run.recipe.sequence_length supera architecture_config.max_context"
            )
        architecture_summary = {
            "architecture_id": architecture_id,
            "parameter_count": decoder.parameter_count,
            "head_dim": decoder.head_dim,
            "kv_width": decoder.kv_width,
            "memory_estimates": decoder.memory_estimates(),
        }

    data = _object(run.get("data"), label="run.data")
    expected_corpus_id = _text(data, "expected_corpus_id", label="run.data")
    training_splits = data.get("training_splits")
    if training_splits != ["train"]:
        raise PreflightError(
            "run.data.training_splits debe ser exactamente ['train']; "
            "validation y test nunca entran al entrenamiento"
        )
    if data.get("validation_split") != "validation":
        raise PreflightError("run.data.validation_split debe ser 'validation'")
    if data.get("sealed_test_split") != "test":
        raise PreflightError("run.data.sealed_test_split debe ser 'test'")
    if data.get("include_test_in_training") is not False:
        raise PreflightError("run.data.include_test_in_training debe ser false")

    return {
        "run_id": run["run_id"],
        "purpose": purpose,
        "model": {
            "model_id": model["model_id"],
            "family": model["family"],
            "parameter_target": parameter_target,
            "architecture_id": architecture_id,
            "tokenizer_id": tokenizer["id"],
            "tokenizer_sha256": tokenizer_sha,
            "vocabulary_size": vocabulary_size,
        },
        "architecture_summary": architecture_summary,
        "recipe": {
            "seed": seed,
            "sequence_length": sequence_length,
            "micro_batch_size": micro_batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "precision": precision,
        },
        "expected_corpus_id": expected_corpus_id,
    }


def run_preflight(
    *,
    run_manifest_path: Path,
    audit_report_path: Path,
    corpus_manifest_path: Path,
    data_dir: Path,
) -> dict[str, Any]:
    """Comprueba una ejecución aprobada y devuelve un informe listo para revisión.

    La función es de solo lectura. No modifica manifiestos, splits o pesos, y no
    lanza ningún proceso de entrenamiento.
    """
    run_path = Path(run_manifest_path)
    audit_path = Path(audit_report_path)
    corpus_path = Path(corpus_manifest_path)
    splits_dir = Path(data_dir)

    for path, label in (
        (run_path, "run manifest"),
        (audit_path, "audit report"),
        (corpus_path, "corpus manifest"),
    ):
        if path.is_symlink() or not path.is_file():
            raise PreflightError(f"{label} debe ser un archivo regular, no un enlace simbólico")
    if splits_dir.is_symlink() or not splits_dir.is_dir():
        raise PreflightError("data_dir debe ser una carpeta existente, no un enlace simbólico")

    run_raw, run_bytes = _load_json(run_path, label="run manifest")
    audit_raw, _audit_bytes = _load_json(audit_path, label="audit report")
    corpus_raw, _corpus_bytes = _load_json(corpus_path, label="corpus manifest")
    run = _validate_run_manifest(_object(run_raw, label="run manifest"))
    audit = _object(audit_raw, label="audit report")
    corpus = _object(corpus_raw, label="corpus manifest")

    if audit.get("schema_version") != AUDIT_SCHEMA:
        raise PreflightError(f"audit.schema_version debe ser {AUDIT_SCHEMA!r}")
    if audit.get("status") != "ready":
        raise PreflightError(
            f"corpus audit no está ready (status={audit.get('status')!r})"
        )
    if corpus.get("schema_version") != "orion-corpus-manifest-1":
        raise PreflightError("corpus manifest.schema_version no es compatible")

    corpus_id = corpus.get("corpus_id")
    if not isinstance(corpus_id, str) or corpus_id != run["expected_corpus_id"]:
        raise PreflightError("run.data.expected_corpus_id no coincide con el corpus manifest")
    if audit.get("corpus_id") != corpus_id:
        raise PreflightError("audit.corpus_id no coincide con el corpus manifest")

    current_manifest_sha = hashlib.sha256(_corpus_bytes).hexdigest()
    audited_manifest_sha = _sha256_value(
        audit.get("manifest_sha256"), label="audit.manifest_sha256"
    )
    if current_manifest_sha != audited_manifest_sha:
        raise PreflightError("SHA-256 del corpus manifest cambió después de la auditoría")

    records_by_split = _object(audit.get("records_by_split"), label="audit.records_by_split")
    outputs = _object(audit.get("outputs"), label="audit.outputs")
    accepted_records = audit.get("accepted_records")
    if isinstance(accepted_records, bool) or not isinstance(accepted_records, int) or accepted_records <= 0:
        raise PreflightError("audit.accepted_records debe ser un entero positivo")

    checked_splits: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        report_count = records_by_split.get(split)
        if isinstance(report_count, bool) or not isinstance(report_count, int) or report_count <= 0:
            raise PreflightError(f"el split {split} debe contener registros")
        filename = f"{split}.jsonl"
        output = _object(outputs.get(filename), label=f"audit.outputs.{filename}")
        expected_count = output.get("records")
        if expected_count != report_count:
            raise PreflightError(f"audit.outputs.{filename}.records no coincide con records_by_split")
        expected_sha = _sha256_value(
            output.get("sha256"), label=f"audit.outputs.{filename}.sha256"
        )

        split_path = splits_dir / filename
        if split_path.is_symlink() or not split_path.is_file():
            raise PreflightError(f"falta el archivo regular {filename}")
        actual_sha = _file_sha256(split_path, label=filename)
        if actual_sha != expected_sha:
            raise PreflightError(f"SHA-256 de {filename} cambió después de la auditoría")
        actual_count = _count_and_validate_jsonl(split_path, expected_split=split)
        if actual_count != expected_count:
            raise PreflightError(
                f"cantidad de registros de {filename} cambió: "
                f"esperados {expected_count}, encontrados {actual_count}"
            )

        use = {
            "train": "training",
            "validation": "validation_only",
            "test": "sealed_evaluation_only",
        }[split]
        checked_splits[split] = {
            "file": filename,
            "records": actual_count,
            "sha256": actual_sha,
            "use": use,
        }

    if sum(item["records"] for item in checked_splits.values()) != accepted_records:
        raise PreflightError("audit.accepted_records no coincide con la suma de los splits")

    return {
        "schema_version": PREFLIGHT_SCHEMA,
        "tool_version": TOOL_VERSION,
        "status": "ready_to_start",
        "run_id": run["run_id"],
        "purpose": run["purpose"],
        "model": run["model"],
        "architecture_summary": run["architecture_summary"],
        "recipe": run["recipe"],
        "corpus_id": corpus_id,
        "run_manifest_sha256": hashlib.sha256(run_bytes).hexdigest(),
        "corpus_manifest_sha256": current_manifest_sha,
        "audit_report_sha256": hashlib.sha256(_audit_bytes).hexdigest(),
        "accepted_records": accepted_records,
        "checked_splits": checked_splits,
        "test_sealed": True,
        "training_started": False,
        "notes": [
            "Este informe solo habilita una revisión previa; no inicia entrenamiento.",
            "train es el único split permitido para optimización.",
            "validation se reserva para selección y seguimiento; test permanece sellado.",
            "La aprobación de derechos sigue siendo una declaración humana documentada.",
        ],
    }


def write_report_exclusive(path: Path, report: dict[str, Any]) -> None:
    """Publica un informe JSON nuevo sin sobrescribir ninguna salida existente."""
    destination = Path(path)
    if destination.parent.exists() and not destination.parent.is_dir():
        raise PreflightError("la carpeta del informe preflight no es un directorio")
    try:
        encoded = (
            json.dumps(
                report,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PreflightError(f"el informe preflight no se puede serializar: {exc}") from exc

    created = False
    try:
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        created = True
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise PreflightError(f"no se sobrescribe el informe preflight existente: {destination}") from exc
    except OSError as exc:
        if created:
            try:
                destination.unlink()
            except OSError:
                pass
        raise PreflightError(f"no se pudo escribir el informe preflight: {exc}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orion-training-preflight",
        description="Verifica manifiestos y hashes antes de un entrenamiento ORION-Core.",
    )
    parser.add_argument("--run-manifest", required=True, type=Path)
    parser.add_argument("--audit-report", required=True, type=Path)
    parser.add_argument("--corpus-manifest", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_preflight(
            run_manifest_path=args.run_manifest,
            audit_report_path=args.audit_report,
            corpus_manifest_path=args.corpus_manifest,
            data_dir=args.data_dir,
        )
        write_report_exclusive(args.report, report)
    except (PreflightError, OSError) as exc:
        print(f"orion-training-preflight: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
