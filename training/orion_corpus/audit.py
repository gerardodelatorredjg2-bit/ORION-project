"""Audita y separa corpus JSONL para ORION-Core.

Solo usa la biblioteca estándar. No descarga datasets, no infiere licencias y no
acepta ejemplos de fuentes sin revisión de derechos aprobada.
"""

from __future__ import annotations

import argparse
import hashlib
import datetime
import json
import os
import re
import sqlite3
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO

TOOL_VERSION = "0.1.0"
MANIFEST_SCHEMA = "orion-corpus-manifest-1"
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_LINE_BYTES = 8 * 1024 * 1024
MAX_TEXT_CHARS = 2_000_000
MAX_MESSAGES = 256
MAX_MESSAGE_CHARS = 1_000_000
MAX_REJECTION_SAMPLES = 100
VALID_SOURCE_KINDS = {
    "public_dataset",
    "teacher_synthetic",
    "curated",
    "public_domain",
    "user_provided",
}
VALID_SPLITS = {"train", "validation", "test"}
SPLIT_PRIORITY = {"test": 0, "validation": 1, "train": 2}
VALID_RECORD_KINDS = {"text", "sft"}
LANGUAGE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")
REVISION_PLACEHOLDERS = {"main", "master", "latest", "head", "unknown", "unspecified"}


class AuditError(ValueError):
    """Error fatal de manifiesto, configuración o archivos de entrada."""


class DuplicateJsonKeyError(ValueError):
    """JSON con una clave repetida en el mismo objeto."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJsonKeyError(f"clave JSON duplicada: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"constante JSON no válida: {value}")


def _parse_json(data: str | bytes, *, where: str) -> Any:
    try:
        return json.loads(
            data,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, UnicodeDecodeError, DuplicateJsonKeyError, ValueError) as exc:
        raise ValueError(f"JSON inválido en {where}: {exc}") from exc


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _require_string(
    mapping: dict[str, Any],
    key: str,
    *,
    where: str,
    max_length: int = 4096,
) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise AuditError(f"{where}: falta el campo de texto {key!r}")
    if len(value) > max_length:
        raise AuditError(f"{where}: {key!r} excede {max_length} caracteres")
    return value


def _validate_teacher(source: dict[str, Any], *, where: str) -> None:
    teacher = source.get("teacher")
    if not isinstance(teacher, dict):
        raise AuditError(f"{where}: teacher_synthetic requiere un objeto teacher")
    for key in ("model_id", "revision", "license", "terms_uri"):
        _require_string(teacher, key, where=f"{where}.teacher")
    if teacher["revision"].strip().lower() in REVISION_PLACEHOLDERS:
        raise AuditError(f"{where}.teacher: revision debe estar fijada")
    _require_string(source, "prompt_template_version", where=where)
    generation = source.get("generation_config")
    if not isinstance(generation, dict) or not generation:
        raise AuditError(f"{where}: generation_config debe ser un objeto no vacío")


def load_manifest(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], str]:
    try:
        with path.open("rb") as manifest_file:
            raw = manifest_file.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES:
            raise AuditError("el manifiesto supera el límite de 16 MiB")
    except OSError as exc:
        raise AuditError(f"no se pudo leer el manifiesto {path}: {exc}") from exc
    digest = hashlib.sha256(raw).hexdigest()
    try:
        document = _parse_json(raw, where=str(path))
    except ValueError as exc:
        raise AuditError(str(exc)) from exc
    if not isinstance(document, dict):
        raise AuditError("el manifiesto debe ser un objeto JSON")
    if document.get("schema_version") != MANIFEST_SCHEMA:
        raise AuditError(f"schema_version debe ser {MANIFEST_SCHEMA!r}")
    _require_string(document, "corpus_id", where="manifest")
    sources = document.get("sources")
    if not isinstance(sources, list) or not sources:
        raise AuditError("manifest.sources debe ser una lista no vacía")

    source_map: dict[str, dict[str, Any]] = {}
    for index, source in enumerate(sources):
        where = f"manifest.sources[{index}]"
        if not isinstance(source, dict):
            raise AuditError(f"{where}: cada fuente debe ser un objeto")
        source_id = _require_string(source, "id", where=where, max_length=256)
        if source_id in source_map:
            raise AuditError(f"{where}: source id duplicado {source_id!r}")
        kind = _require_string(source, "kind", where=where)
        if kind not in VALID_SOURCE_KINDS:
            raise AuditError(f"{where}: source kind no admitido {kind!r}")
        _require_string(source, "name", where=where)
        _require_string(source, "uri", where=where)
        revision = _require_string(source, "revision", where=where)
        if revision.strip().lower() in REVISION_PLACEHOLDERS:
            raise AuditError(f"{where}: revision debe estar fijada, no usar {revision!r}")
        _require_string(source, "license", where=where)

        review = source.get("rights_review")
        if not isinstance(review, dict):
            raise AuditError(f"{where}: falta rights_review")
        status = _require_string(review, "status", where=f"{where}.rights_review")
        if status not in {"approved", "pending", "rejected"}:
            raise AuditError(f"{where}: rights_review.status no válido")
        if status == "approved":
            for key in ("reviewed_by", "reviewed_at", "evidence_uri", "notes"):
                _require_string(review, key, where=f"{where}.rights_review")
            try:
                datetime.date.fromisoformat(review["reviewed_at"][:10])
            except ValueError as exc:
                raise AuditError(f"{where}: rights_review.reviewed_at debe empezar con una fecha ISO válida") from exc
        if kind == "teacher_synthetic":
            _validate_teacher(source, where=where)

        source_map[source_id] = {
            **source,
            "_approved": status == "approved",
        }
    return document, source_map, digest


def _normalise_text(text: str, *, where: str) -> str:
    if "\x00" in text:
        raise ValueError(f"{where}: texto contiene NUL")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"{where}: texto excede {MAX_TEXT_CHARS} caracteres")
    normalised = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    try:
        normalised.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{where}: Unicode inválido") from exc
    if not normalised.strip():
        raise ValueError(f"{where}: texto vacío")
    return normalised


def _normalise_record(
    record: Any,
    sources: dict[str, dict[str, Any]],
    *,
    line_number: int,
) -> tuple[dict[str, Any], str, bool]:
    where = f"line {line_number}"
    if not isinstance(record, dict):
        raise ValueError(f"{where}: cada registro debe ser un objeto JSON")
    allowed_keys = {"id", "source_id", "language", "split", "kind", "text", "messages", "metadata"}
    unknown_keys = set(record) - allowed_keys
    if unknown_keys:
        raise ValueError(f"{where}: campos desconocidos: {', '.join(sorted(unknown_keys))}")
    metadata = record.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError(f"{where}: metadata debe ser un objeto")
    record_id = _require_string(record, "id", where=where, max_length=256)
    source_id = _require_string(record, "source_id", where=where, max_length=256)
    language = _require_string(record, "language", where=where, max_length=64)
    if not LANGUAGE_RE.fullmatch(language):
        raise ValueError(f"{where}: language debe ser una etiqueta tipo BCP-47")
    split = _require_string(record, "split", where=where, max_length=32)
    if split not in VALID_SPLITS:
        raise ValueError(f"{where}: split debe ser train, validation o test")
    kind = _require_string(record, "kind", where=where, max_length=32)
    if kind not in VALID_RECORD_KINDS:
        raise ValueError(f"{where}: kind debe ser text o sft")
    source = sources.get(source_id)
    if source is None:
        raise ValueError(f"{where}: source_id desconocido {source_id!r}")
    if not source["_approved"]:
        raise PermissionError(f"{where}: fuente {source_id!r} sin revisión de derechos aprobada")

    if kind == "text":
        text = record.get("text")
        if not isinstance(text, str):
            raise ValueError(f"{where}: kind=text requiere text de tipo string")
        payload = {"text": _normalise_text(text, where=where)}
        canonical_content = payload
    else:
        messages = record.get("messages")
        if not isinstance(messages, list) or not 2 <= len(messages) <= MAX_MESSAGES:
            raise ValueError(f"{where}: kind=sft requiere 2..{MAX_MESSAGES} mensajes")
        cleaned: list[dict[str, str]] = []
        has_user = False
        has_assistant = False
        for message_index, message in enumerate(messages):
            message_where = f"{where}.messages[{message_index}]"
            if not isinstance(message, dict):
                raise ValueError(f"{message_where}: mensaje debe ser objeto")
            role = _require_string(message, "role", where=message_where, max_length=32)
            if role not in {"system", "user", "assistant"}:
                raise ValueError(f"{message_where}: role no admitido {role!r}")
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError(f"{message_where}: content debe ser string")
            if len(content) > MAX_MESSAGE_CHARS:
                raise ValueError(f"{message_where}: content demasiado largo")
            cleaned_content = _normalise_text(content, where=message_where)
            cleaned.append({"role": role, "content": cleaned_content})
            has_user |= role == "user"
            has_assistant |= role == "assistant"
        if not has_user or not has_assistant or cleaned[-1]["role"] != "assistant":
            raise ValueError(f"{where}: SFT requiere user y assistant, y debe terminar en assistant")
        payload = {"messages": cleaned}
        canonical_content = payload

    # No se incluyen ID, fuente ni split: el mismo contenido no puede filtrarse
    # entre entrenamiento, validación y test por venir de dos datasets distintos.
    fingerprint_input = {
        "kind": kind,
        "content": canonical_content,
    }
    fingerprint = hashlib.sha256(_canonical_json(fingerprint_input).encode("utf-8")).hexdigest()
    normalised_record = {
        "id": record_id,
        "source_id": source_id,
        "language": language.lower(),
        "split": split,
        "kind": kind,
        **payload,
        **({"metadata": metadata} if metadata else {}),
    }
    return normalised_record, fingerprint, True


def _read_jsonl(handle: BinaryIO, digest: Any):
    line_number = 0
    while True:
        raw = handle.readline(MAX_LINE_BYTES + 1)
        if not raw:
            break
        line_number += 1
        digest.update(raw)
        if len(raw) > MAX_LINE_BYTES:
            while raw and not raw.endswith(b"\n"):
                raw = handle.readline(64 * 1024)
                digest.update(raw)
            yield line_number, None, "line_too_large"
            continue
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError:
            yield line_number, None, "invalid_utf8"
            continue
        if not line.strip():
            yield line_number, None, "blank_line"
            continue
        try:
            yield line_number, _parse_json(line, where=f"line {line_number}"), None
        except ValueError:
            yield line_number, None, "invalid_json"


def _write_jsonl(path: Path, rows: sqlite3.Cursor) -> tuple[int, str]:
    count = 0
    digest = hashlib.sha256()
    with path.open("wb") as output:
        for (serialized,) in rows:
            line = serialized.encode("utf-8") + b"\n"
            output.write(line)
            digest.update(line)
            count += 1
        output.flush()
    return count, digest.hexdigest()


def audit_corpus(
    *,
    manifest_path: Path,
    input_path: Path,
    output_dir: Path,
    allow_rejected: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    input_path = input_path.resolve()
    output_dir = output_dir.resolve()
    if not manifest_path.is_file() or not input_path.is_file():
        raise AuditError("manifest e input deben ser archivos existentes")
    if input_path == manifest_path:
        raise AuditError("manifest e input no pueden ser el mismo archivo")
    if output_dir == input_path.parent or output_dir == manifest_path.parent:
        # No se permiten reemplazos ambiguos dentro de la carpeta de origen.
        raise AuditError("output-dir debe ser una carpeta distinta de las carpetas de entrada")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_names = ["train.jsonl", "validation.jsonl", "test.jsonl", "audit-report.json"]
    existing = [name for name in output_names if (output_dir / name).exists()]
    if existing and not force:
        raise AuditError(
            "ya existen salidas; usa una carpeta nueva o --force: " + ", ".join(existing)
        )
    if any((output_dir / name).is_dir() for name in output_names):
        raise AuditError("una ruta de salida coincide con un directorio")

    manifest, sources, manifest_digest = load_manifest(manifest_path)
    source_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    rejected_counts: Counter[str] = Counter()
    rejection_samples: list[dict[str, Any]] = []
    deduplication_samples: list[dict[str, Any]] = []
    duplicate_replacements = 0
    deduplicated_records = 0
    input_digest = hashlib.sha256()
    input_records = 0
    candidate_records = 0
    hard_block = False

    with tempfile.TemporaryDirectory(prefix=".orion-corpus-audit-", dir=output_dir) as temporary:
        database_path = Path(temporary) / "dedupe.sqlite3"
        with sqlite3.connect(database_path) as database:
            database.execute("PRAGMA journal_mode=OFF")
            database.execute("PRAGMA synchronous=OFF")
            database.execute(
                """
                CREATE TABLE records (
                    fingerprint TEXT PRIMARY KEY,
                    record_id TEXT NOT NULL UNIQUE,
                    line_number INTEGER NOT NULL,
                    split TEXT NOT NULL,
                    language TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    serialized TEXT NOT NULL
                )
                """
            )
            with input_path.open("rb") as input_handle:
                for line_number, record, parse_error in _read_jsonl(input_handle, input_digest):
                    input_records += 1
                    if parse_error:
                        rejected_counts[parse_error] += 1
                        if len(rejection_samples) < MAX_REJECTION_SAMPLES:
                            rejection_samples.append({"line": line_number, "reason": parse_error})
                        continue
                    try:
                        normalised, fingerprint, _ = _normalise_record(
                            record, sources, line_number=line_number
                        )
                    except PermissionError as exc:
                        reason = "source_not_approved"
                        hard_block = True
                        rejected_counts[reason] += 1
                        if len(rejection_samples) < MAX_REJECTION_SAMPLES:
                            rejection_samples.append({"line": line_number, "reason": reason, "detail": str(exc)})
                        continue
                    except ValueError as exc:
                        detail = str(exc)
                        reason = "invalid_record"
                        rejected_counts[reason] += 1
                        if len(rejection_samples) < MAX_REJECTION_SAMPLES:
                            rejection_samples.append({"line": line_number, "reason": reason, "detail": detail})
                        continue

                    candidate_records += 1
                    existing_id = database.execute(
                        "SELECT fingerprint FROM records WHERE record_id = ?",
                        (normalised["id"],),
                    ).fetchone()
                    if existing_id is not None:
                        rejected_counts["duplicate_id"] += 1
                        if len(rejection_samples) < MAX_REJECTION_SAMPLES:
                            rejection_samples.append({"line": line_number, "reason": "duplicate_id"})
                        continue

                    existing_content = database.execute(
                        "SELECT record_id, split FROM records WHERE fingerprint = ?",
                        (fingerprint,),
                    ).fetchone()
                    if existing_content is not None:
                        old_id, old_split = existing_content
                        deduplicated_records += 1
                        new_priority = SPLIT_PRIORITY[normalised["split"]]
                        old_priority = SPLIT_PRIORITY[old_split]
                        if new_priority >= old_priority:
                            if len(deduplication_samples) < MAX_REJECTION_SAMPLES:
                                deduplication_samples.append({
                                    "line": line_number,
                                    "kept_split": old_split,
                                })
                            continue
                        database.execute("DELETE FROM records WHERE fingerprint = ?", (fingerprint,))
                        duplicate_replacements += 1
                        if len(deduplication_samples) < MAX_REJECTION_SAMPLES:
                            deduplication_samples.append({
                                "line": line_number,
                                "replaced_id": old_id,
                            })

                    database.execute(
                        """
                        INSERT INTO records
                        (fingerprint, record_id, line_number, split, language, source_id, serialized)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            fingerprint,
                            normalised["id"],
                            line_number,
                            normalised["split"],
                            normalised["language"],
                            normalised["source_id"],
                            _canonical_json(normalised),
                        ),
                    )
            database.commit()

            for split in ("train", "validation", "test"):
                split_counts[split] = database.execute(
                    "SELECT COUNT(*) FROM records WHERE split = ?", (split,)
                ).fetchone()[0]
            for language, count in database.execute(
                "SELECT language, COUNT(*) FROM records GROUP BY language ORDER BY language"
            ):
                language_counts[language] = count
            for source_id, count in database.execute(
                "SELECT source_id, COUNT(*) FROM records GROUP BY source_id ORDER BY source_id"
            ):
                source_counts[source_id] = count

            rejected_total = sum(rejected_counts.values())
            status = "ready"
            if hard_block:
                status = "blocked_unapproved_source"
            elif sum(split_counts.values()) == 0:
                status = "blocked_empty_corpus"
            elif rejected_total and not allow_rejected:
                status = "blocked_rejections"

            report: dict[str, Any] = {
                "schema_version": "orion-corpus-audit-1",
                "tool_version": TOOL_VERSION,
                "status": status,
                "corpus_id": manifest["corpus_id"],
                "manifest_sha256": manifest_digest,
                "input_sha256": input_digest.hexdigest(),
                "input_records": input_records,
                "candidate_records": candidate_records,
                "accepted_records": sum(split_counts.values()),
                "rejected_records": rejected_total,
                "rejected_by_reason": dict(sorted(rejected_counts.items())),
                "deduplicated_records": deduplicated_records,
                "duplicate_content_replacements": duplicate_replacements,
                "records_by_split": dict(split_counts),
                "missing_splits": [split for split in ("train", "validation", "test") if split_counts[split] == 0],
                "records_by_language": dict(sorted(language_counts.items())),
                "records_by_source": dict(sorted(source_counts.items())),
                "sources": [
                    {
                        "id": source["id"],
                        "kind": source["kind"],
                        "name": source["name"],
                        "uri": source["uri"],
                        "revision": source["revision"],
                        "license": source["license"],
                        "rights_review_status": source["rights_review"]["status"],
                        "teacher": (
                            {
                                "model_id": source["teacher"]["model_id"],
                                "revision": source["teacher"]["revision"],
                                "license": source["teacher"]["license"],
                                "terms_uri": source["teacher"]["terms_uri"],
                                "prompt_template_version": source["prompt_template_version"],
                            }
                            if source["kind"] == "teacher_synthetic"
                            else None
                        ),
                    }
                    for source in manifest["sources"]
                ],
                "rejection_samples": rejection_samples,
                "deduplication_samples": deduplication_samples,
                "outputs": {},
                "notes": [
                    "La aprobación de derechos es una declaración registrada, no una verificación legal automática.",
                    "No se descarga, ejecuta ni consulta ningún modelo maestro.",
                    "La prioridad de deduplicación entre splits es test > validation > train.",
                ],
            }

            temporary_dir = Path(temporary)
            if status == "ready":
                for split in ("train", "validation", "test"):
                    temporary_output = temporary_dir / f"{split}.jsonl"
                    cursor = database.execute(
                        "SELECT serialized FROM records WHERE split = ? ORDER BY line_number, record_id",
                        (split,),
                    )
                    count, digest = _write_jsonl(temporary_output, cursor)
                    report["outputs"][f"{split}.jsonl"] = {
                        "records": count,
                        "sha256": digest,
                    }
            report_bytes = (_canonical_json(report) + "\n").encode("utf-8")
            temporary_report = temporary_dir / "audit-report.json"
            temporary_report.write_bytes(report_bytes)

            # No se publican splits en modo bloqueado. El reporte sí se conserva
            # para explicar los rechazos y poder corregir el manifiesto/corpus.
            if status == "ready":
                for split in ("train", "validation", "test"):
                    source = temporary_dir / f"{split}.jsonl"
                    destination = output_dir / source.name
                    os.replace(source, destination)
            os.replace(temporary_report, output_dir / "audit-report.json")

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orion-corpus-audit",
        description="Audita un JSONL con procedencia/licencias y separa train/validation/test.",
    )
    parser.add_argument("--manifest", required=True, type=Path, help="manifiesto JSON de fuentes y derechos")
    parser.add_argument("--input", required=True, type=Path, help="corpus JSONL en UTF-8")
    parser.add_argument("--output-dir", required=True, type=Path, help="carpeta de salidas")
    parser.add_argument("--allow-rejected", action="store_true", help="permite una salida parcial por errores de registros; nunca omite el bloqueo de derechos")
    parser.add_argument("--force", action="store_true", help="reemplaza las cuatro salidas si ya existen")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = audit_corpus(
            manifest_path=args.manifest,
            input_path=args.input,
            output_dir=args.output_dir,
            allow_rejected=args.allow_rejected,
            force=args.force,
        )
    except (AuditError, OSError, sqlite3.Error) as exc:
        print(f"orion-corpus-audit: {exc}", file=sys.stderr)
        return 2
    print(_canonical_json(report))
    if report["status"] != "ready":
        print(
            "Corpus bloqueado: revisa audit-report.json; no se publicaron archivos de splits.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
