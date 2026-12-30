"""Preflight estricto para experimentos de entrenamiento ORION-Core.

Solo comprueba manifiestos, derechos, hashes y splits. No carga PyTorch,
no descarga datos, no invoca modelos maestros y no inicia entrenamiento.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

from .audit import _canonical_json, _parse_json

RUN_SCHEMA = "orion-training-run-1"
AUDIT_SCHEMA = "orion-corpus-audit-1"
CORPUS_SCHEMA = "orion-corpus-manifest-1"
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_FILE_BYTES = 64 * 1024 * 1024 * 1024
RUN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,127}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
PLACEHOLDERS = {"pending", "tbd", "unknown", "unspecified", "latest", "main", "master"}


class PreflightError(ValueError):
    """El experimento no cumple el contrato reproducible o de procedencia."""


def _read_json(path: Path, *, label: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise PreflightError(f"{label} debe ser un archivo regular, no un enlace simbólico")
    size = path.stat().st_size
    if size > MAX_JSON_BYTES:
        raise PreflightError(f"{label} supera el límite de 16 MiB")
    try:
        return _parse_json(path.read_bytes(), where=str(path))
    except (OSError, ValueError) as exc:
        raise PreflightError(f"no se pudo leer {label}: {exc}") from exc


def _require_object(value: Any, *, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PreflightError(f"{where} debe ser un objeto JSON")
    return value


def _require_text(mapping: dict[str, Any], key: str, *, where: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise PreflightError(f"{where}.{key} debe ser texto no vacío")
    if value.strip().lower() in PLACEHOLDERS:
        raise PreflightError(f"{where}.{key} no puede ser un placeholder")
    return value


def _require_int(mapping: dict[str, Any], key: str, *, where: str, minimum: int = 1) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PreflightError(f"{where}.{key} debe ser un entero >= {minimum}")
    return value


def _require_sha(mapping: dict[str, Any], key: str, *, where: str) -> str:
    value = _require_text(mapping, key, where=where)
    if not SHA256_RE.fullmatch(value):
        raise PreflightError(f"{where}.{key} debe ser SHA-256 hexadecimal de 64 caracteres")
    return value


def _sha256_file(path: Path) -> tuple[str, int, int]:
    if path.is_symlink() or not path.is_file():
        raise PreflightError(f"el split {path.name} debe ser un archivo regular, no un enlace")
    digest = hashlib.sha256()
    byte_count = 0
    line_count = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            byte_count += len(chunk)
            if byte_count > MAX_FILE_BYTES:
                raise PreflightError(f"el split {path.name} supera el límite de tamaño")
            digest.update(chunk)
            line_count += chunk.count(b"\n")
    return digest.hexdigest(), byte_count, line_count


def _validate_run_manifest(run: dict[str, Any]) -> dict[str, Any]:
    if run.get("schema_version") != RUN_SCHEMA:
        raise PreflightError(f"schema_version debe ser {RUN_SCHEMA}")
    run_id = _require_text(run, "run_id", where="run")
    if not RUN_ID_RE.fullmatch(run_id):
        raise PreflightError("run.run_id contiene caracteres no admitidos")
    if run.get("status") != "approved":
        raise PreflightError("run.status debe ser approved tras revisión humana del experimento")
    approval = _require_object(run.get("approval"), where="run.approval")
    _require_text(approval, "reviewed_by", where="run.approval")
    reviewed_at = _require_text(approval, "reviewed_at", where="run.approval")
    _require_text(approval, "evidence_uri", where="run.approval")
    _require_text(approval, "notes", where="run.approval")
    try:
        datetime.date.fromisoformat(reviewed_at[:10])
    except ValueError as exc:
        raise PreflightError("run.approval.reviewed_at debe contener una fecha ISO") from exc

    purpose = run.get("purpose")
    if purpose not in {"pretraining", "sft", "distillation", "baseline"}:
        raise PreflightError("run.purpose no es una etapa admitida")

    model = _require_object(run.get("model"), where="run.model")
    model_id = _require_text(model, "model_id", where="run.model")
    family = _require_text(model, "family", where="run.model")
    architecture_id = _require_text(model, "architecture_id", where="run.model")
    parameter_target = _require_int(model, "parameter_target", where="run.model")
    tokenizer = _require_object(model.get("tokenizer"), where="run.model.tokenizer")
    tokenizer_id = _require_text(tokenizer, "id", where="run.model.tokenizer")
    tokenizer_sha = _require_sha(tokenizer, "sha256", where="run.model.tokenizer")
    vocabulary_size = _require_int(tokenizer, "vocabulary_size", where="run.model.tokenizer", minimum=256)

    recipe = _require_object(run.get("recipe"), where="run.recipe")
    seed = recipe.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise PreflightError("run.recipe.seed debe ser un entero >= 0")
    sequence_length = _require_int(recipe, "sequence_length", where="run.recipe")
    micro_batch_size = _require_int(recipe, "micro_batch_size", where="run.recipe")
    gradient_accumulation_steps = _require_int(
        recipe, "gradient_accumulation_steps", where="run.recipe"
    )
    epochs = recipe.get("epochs")
    if isinstance(epochs, bool) or not isinstance(epochs, (int, float)) or not math.isfinite(float(epochs)) or epochs <= 0:
        raise PreflightError("run.recipe.epochs debe ser un número finito > 0")
    learning_rate = recipe.get("learning_rate")
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not math.isfinite(float(learning_rate)) or learning_rate <= 0:
        raise PreflightError("run.recipe.learning_rate debe ser un número finito > 0")
    weight_decay = recipe.get("weight_decay")
    if isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float)) or not math.isfinite(float(weight_decay)) or weight_decay < 0:
        raise PreflightError("run.recipe.weight_decay debe ser un número finito >= 0")
    precision = recipe.get("precision")
    if precision not in {"bf16", "fp16", "fp32"}:
        raise PreflightError("run.recipe.precision debe ser bf16, fp16 o fp32")

    data = _require_object(run.get("data"), where="run.data")
    expected_corpus_id = _require_text(data, "expected_corpus_id", where="run.data")
    if data.get("training_splits") != ["train"]:
        raise PreflightError("run.data.training_splits debe ser exactamente ['train']")
    if data.get("validation_split") != "validation":
        raise PreflightError("run.data.validation_split debe ser validation")
    if data.get("sealed_test_split") != "test":
        raise PreflightError("run.data.sealed_test_split debe ser test")
    if data.get("include_test_in_training") is not False:
        raise PreflightError("test debe estar sellado y fuera del entrenamiento")

    teacher_summary = None
    if purpose == "distillation":
        teacher = _require_object(run.get("teacher"), where="run.teacher")
        teacher_id = _require_text(teacher, "model_id", where="run.teacher")
        teacher_revision = _require_text(teacher, "revision", where="run.teacher")
        if not REVISION_RE.fullmatch(teacher_revision):
            raise PreflightError("run.teacher.revision debe ser una revisión SHA de 40 caracteres")
        teacher_license = _require_text(teacher, "license", where="run.teacher")
        teacher_terms_uri = _require_text(teacher, "terms_uri", where="run.teacher")
        prompt_version = _require_text(run, "prompt_template_version", where="run")
        teacher_summary = {
            "model_id": teacher_id,
            "revision": teacher_revision,
            "license": teacher_license,
            "terms_uri": teacher_terms_uri,
            "prompt_template_version": prompt_version,
        }

    return {
        "run_id": run_id,
        "purpose": purpose,
        "model": {
            "model_id": model_id,
            "family": family,
            "architecture_id": architecture_id,
            "parameter_target": parameter_target,
            "tokenizer_id": tokenizer_id,
            "tokenizer_sha256": tokenizer_sha,
            "vocabulary_size": vocabulary_size,
        },
        "recipe": {
            "seed": seed,
            "sequence_length": sequence_length,
            "micro_batch_size": micro_batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "epochs": float(epochs),
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "precision": precision,
        },
        "data": {
            "expected_corpus_id": expected_corpus_id,
            "training_splits": ["train"],
            "validation_split": "validation",
            "sealed_test_split": "test",
        },
        "teacher": teacher_summary,
    }


def _validate_corpus_manifest(manifest: dict[str, Any], audit_report: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    if manifest.get("schema_version") != CORPUS_SCHEMA:
        raise PreflightError(f"corpus manifest schema_version debe ser {CORPUS_SCHEMA}")
    corpus_id = _require_text(manifest, "corpus_id", where="corpus_manifest")
    if corpus_id != audit_report.get("corpus_id"):
        raise PreflightError("corpus_id no coincide entre manifiesto y reporte de auditoría")

    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise PreflightError("corpus_manifest.sources debe ser una lista no vacía")
    source_by_id: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(sources):
        source = _require_object(item, where=f"corpus_manifest.sources[{index}]")
        source_id = _require_text(source, "id", where=f"corpus_manifest.sources[{index}]")
        if source_id in source_by_id:
            raise PreflightError(f"source_id duplicado en corpus manifest: {source_id}")
        rights = _require_object(source.get("rights_review"), where=f"{source_id}.rights_review")
        if rights.get("status") != "approved":
            raise PreflightError(f"fuente {source_id} no tiene rights_review approved")
        _require_text(rights, "reviewed_by", where=f"{source_id}.rights_review")
        reviewed_at = _require_text(rights, "reviewed_at", where=f"{source_id}.rights_review")
        _require_text(rights, "evidence_uri", where=f"{source_id}.rights_review")
        _require_text(rights, "notes", where=f"{source_id}.rights_review")
        try:
            datetime.date.fromisoformat(reviewed_at[:10])
        except ValueError as exc:
            raise PreflightError(f"{source_id}: reviewed_at debe contener fecha ISO") from exc
        source_by_id[source_id] = source

    report_sources = audit_report.get("sources")
    if not isinstance(report_sources, list) or not report_sources:
        raise PreflightError("audit report no contiene sus fuentes")
    report_by_id = {
        item.get("id"): item
        for item in report_sources
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    if len(report_sources) != len(report_by_id) or set(report_by_id) != set(source_by_id):
        raise PreflightError("las fuentes del reporte no coinciden con el manifiesto de corpus")
    for source_id, source in source_by_id.items():
        report_source = report_by_id[source_id]
        if report_source.get("rights_review_status") != "approved":
            raise PreflightError(f"audit report no confirma derechos aprobados para {source_id}")
        for field, report_field in (("uri", "uri"), ("revision", "revision"), ("license", "license")):
            expected = source.get("license") if field == "license" else source.get(field)
            if expected != report_source.get(report_field):
                raise PreflightError(f"{source_id}: {field} no coincide entre manifiesto y auditoría")
    return corpus_id, sources


def run_preflight(
    *,
    run_manifest_path: Path,
    audit_report_path: Path,
    corpus_manifest_path: Path,
    data_dir: Path,
) -> dict[str, Any]:
    for label, path in (
        ("run manifest", run_manifest_path),
        ("audit report", audit_report_path),
        ("corpus manifest", corpus_manifest_path),
    ):
        if path.is_symlink():
            raise PreflightError(f"{label} no puede ser un enlace simbólico")
    if data_dir.is_symlink():
        raise PreflightError("data_dir no puede ser un enlace simbólico")
    run_manifest_path = run_manifest_path.resolve()
    audit_report_path = audit_report_path.resolve()
    corpus_manifest_path = corpus_manifest_path.resolve()
    data_dir = data_dir.resolve()

    run_manifest = _require_object(_read_json(run_manifest_path, label="run manifest"), where="run manifest")
    audit_report = _require_object(_read_json(audit_report_path, label="audit report"), where="audit report")
    corpus_manifest = _require_object(
        _read_json(corpus_manifest_path, label="corpus manifest"),
        where="corpus manifest",
    )

    parsed_run = _validate_run_manifest(run_manifest)
    if audit_report.get("schema_version") != AUDIT_SCHEMA:
        raise PreflightError(f"audit report schema_version debe ser {AUDIT_SCHEMA}")
    if audit_report.get("status") != "ready":
        raise PreflightError(f"corpus audit no está ready: {audit_report.get('status')!r}")
    if audit_report.get("rejected_records") != 0:
        raise PreflightError("el corpus contiene registros rechazados")
    if (
        isinstance(audit_report.get("accepted_records"), bool)
        or not isinstance(audit_report.get("accepted_records"), int)
        or audit_report["accepted_records"] <= 0
    ):
        raise PreflightError("audit report no contiene registros admitidos")
    if audit_report.get("missing_splits") != []:
        raise PreflightError("el corpus tiene splits ausentes")

    corpus_id, corpus_sources = _validate_corpus_manifest(corpus_manifest, audit_report)
    if corpus_id != parsed_run["data"]["expected_corpus_id"]:
        raise PreflightError("run manifest apunta a un corpus_id distinto")

    teacher_sources = [
        source for source in corpus_sources if source.get("kind") == "teacher_synthetic"
    ]
    if teacher_sources and parsed_run["purpose"] != "distillation":
        raise PreflightError(
            "un corpus con fuentes teacher_synthetic requiere purpose=distillation"
        )
    if parsed_run["purpose"] == "distillation":
        if not teacher_sources:
            raise PreflightError("purpose=distillation requiere al menos una fuente teacher_synthetic")
        selected_teacher = parsed_run["teacher"]
        for source in teacher_sources:
            teacher = _require_object(source.get("teacher"), where=f"{source.get('id')}.teacher")
            expected = {
                "model_id": selected_teacher["model_id"],
                "revision": selected_teacher["revision"],
                "license": selected_teacher["license"],
                "terms_uri": selected_teacher["terms_uri"],
            }
            for field, value in expected.items():
                if teacher.get(field) != value:
                    raise PreflightError(
                        f"{source.get('id')}: metadata del maestro no coincide con run.teacher.{field}"
                    )
            if source.get("prompt_template_version") != selected_teacher["prompt_template_version"]:
                raise PreflightError(
                    f"{source.get('id')}: prompt_template_version no coincide con el run manifest"
                )

    manifest_bytes = corpus_manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if audit_report.get("manifest_sha256") != manifest_sha:
        raise PreflightError("SHA-256 del corpus manifest no coincide con audit report")

    records_by_split = audit_report.get("records_by_split")
    outputs = audit_report.get("outputs")
    if not isinstance(records_by_split, dict) or not isinstance(outputs, dict):
        raise PreflightError("audit report carece de counts/outputs por split")

    checked_splits: dict[str, Any] = {}
    if sum(
        value for value in records_by_split.values()
        if isinstance(value, int) and not isinstance(value, bool)
    ) != audit_report["accepted_records"]:
        raise PreflightError("accepted_records no coincide con records_by_split")
    for split in ("train", "validation", "test"):
        expected_records = records_by_split.get(split)
        if isinstance(expected_records, bool) or not isinstance(expected_records, int) or expected_records <= 0:
            raise PreflightError(f"el split {split} debe contener registros")
        file_name = f"{split}.jsonl"
        output_info = outputs.get(file_name)
        if not isinstance(output_info, dict):
            raise PreflightError(f"audit report no contiene {file_name}")
        path = data_dir / file_name
        digest, byte_count, line_count = _sha256_file(path)
        expected_sha = output_info.get("sha256")
        if digest != expected_sha:
            raise PreflightError(f"SHA-256 de {file_name} cambió desde la auditoría")
        if output_info.get("records") != expected_records or line_count != expected_records:
            raise PreflightError(f"conteo de registros de {file_name} no coincide con audit report")
        checked_splits[split] = {
            "file": file_name,
            "records": line_count,
            "bytes": byte_count,
            "sha256": digest,
            "use": "training" if split == "train" else ("validation_only" if split == "validation" else "sealed_evaluation_only"),
        }

    run_manifest_sha = hashlib.sha256(run_manifest_path.read_bytes()).hexdigest()
    audit_report_sha = hashlib.sha256(audit_report_path.read_bytes()).hexdigest()
    return {
        "schema_version": "orion-training-preflight-1",
        "status": "ready_to_start",
        "run_id": parsed_run["run_id"],
        "purpose": parsed_run["purpose"],
        "model": parsed_run["model"],
        "recipe": parsed_run["recipe"],
        "teacher": parsed_run["teacher"],
        "corpus_id": corpus_id,
        "run_manifest_sha256": run_manifest_sha,
        "corpus_manifest_sha256": manifest_sha,
        "audit_report_sha256": audit_report_sha,
        "audit_status": audit_report["status"],
        "accepted_records": audit_report["accepted_records"],
        "rejected_records": audit_report["rejected_records"],
        "checked_splits": checked_splits,
        "test_sealed": True,
        "training_started": False,
    }


def write_report_exclusive(path: Path, report: dict[str, Any]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (_canonical_json(report) + "\n").encode("utf-8")
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise PreflightError(f"no se sobrescribe el preflight report: {path}") from exc
    except OSError as exc:
        if descriptor is not None:
            os.close(descriptor)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise PreflightError(f"no se pudo escribir el preflight report: {exc}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orion-training-preflight",
        description="Comprueba derechos, hashes, configuración y separación de splits antes de entrenar.",
    )
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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
        write_report_exclusive(args.output, report)
    except (PreflightError, OSError) as exc:
        print(f"orion-training-preflight: {exc}", file=sys.stderr)
        return 2
    print(_canonical_json(report))
    print("Preflight correcto. No se ha iniciado ningún entrenamiento.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
