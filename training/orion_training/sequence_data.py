"""Prepara secuencias ORSQ desde train/validation auditados y un tokenizer ORION fijado.

El archivo test nunca se abre ni se acepta como argumento.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Any, Iterator

from .preflight import PreflightError, _validate_run_manifest
from .orsq import OrsqError, OrsqReader

TOOL_VERSION = "0.1.0"
CORPUS_SCHEMA = "orion-corpus-manifest-1"
AUDIT_SCHEMA = "orion-corpus-audit-1"
TOKENIZER_SCHEMA = "orion-tokenizer-artifact-1"
SEQUENCE_SCHEMA = "orion-sequence-dataset-1"
ORSQ_MAGIC = b"ORSQ"
ORSQ_VERSION = 1
ORSQ_HEADER = struct.Struct("<4sHHIIQQ32s")
ORSQ_RECORD_HEADER = struct.Struct("<II")
ORSQ_HEADER_BYTES = ORSQ_HEADER.size
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_JSONL_LINE_BYTES = 8 * 1024 * 1024
MAX_TEXT_CHARS = 131_072
MAX_RECORD_TOKENS = 262_144
MAX_MESSAGES = 256
SPECIAL_SPELLINGS = (
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|unk|>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<|tool|>",
    "<|im_start|>",
    "<|im_sep|>",
    "<|im_end|>",
    "<|tool_call|>",
    "<|tool_result|>",
)
ROLE_TOKENS = {
    "system": "<|system|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
}


class SequenceDataError(ValueError):
    """Manifiesto, fuente, tokenizer o registro no compatible con ORSQ."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"clave JSON duplicada: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"constante JSON no válida: {value}")


def _parse_json(raw: bytes, *, label: str) -> Any:
    if len(raw) > MAX_JSON_BYTES:
        raise SequenceDataError(f"{label} supera 16 MiB")
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise SequenceDataError(f"{label} no contiene JSON UTF-8 válido: {exc}") from exc


def _object(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SequenceDataError(f"{label} debe ser un objeto JSON")
    return value


def _text(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SequenceDataError(f"{label} debe ser texto no vacío")
    return value.strip()


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SequenceDataError(f"{label} debe ser un entero positivo")
    return value


def _sha256_file(path: Path, *, label: str) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise SequenceDataError(f"no se pudo leer {label}: {exc}") from exc
    return digest.hexdigest()


def _read_regular_json(path: Path, *, label: str) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink() or not path.is_file():
        raise SequenceDataError(f"{label} debe ser un archivo regular y no un enlace simbólico")
    try:
        if path.stat().st_size > MAX_JSON_BYTES:
            raise SequenceDataError(f"{label} supera 16 MiB")
        raw = path.read_bytes()
    except OSError as exc:
        raise SequenceDataError(f"no se pudo leer {label}: {exc}") from exc
    return _object(_parse_json(raw, label=label), label=label), raw


def _approved_source_ids(
    corpus: dict[str, Any], audit: dict[str, Any]
) -> tuple[set[str], dict[str, int]]:
    manifest_sources = corpus.get("sources")
    audit_sources = audit.get("sources")
    records_by_source = _object(
        audit.get("records_by_source"), label="audit.records_by_source"
    )
    if not isinstance(manifest_sources, list) or not isinstance(audit_sources, list):
        raise SequenceDataError("el manifiesto y la auditoría deben listar sus fuentes")

    manifest_status: dict[str, str] = {}
    for index, raw_source in enumerate(manifest_sources):
        source = _object(raw_source, label=f"corpus.sources[{index}]")
        source_id = _text(source.get("id"), label=f"corpus.sources[{index}].id")
        if source_id in manifest_status:
            raise SequenceDataError(f"source_id duplicado en corpus manifest: {source_id}")
        rights = _object(
            source.get("rights_review"),
            label=f"corpus.sources[{index}].rights_review",
        )
        manifest_status[source_id] = _text(
            rights.get("status"),
            label=f"corpus.sources[{index}].rights_review.status",
        )

    audit_status: dict[str, str] = {}
    for index, raw_source in enumerate(audit_sources):
        source = _object(raw_source, label=f"audit.sources[{index}]")
        source_id = _text(source.get("id"), label=f"audit.sources[{index}].id")
        if source_id in audit_status:
            raise SequenceDataError(f"source_id duplicado en audit report: {source_id}")
        audit_status[source_id] = _text(
            source.get("rights_review_status"),
            label=f"audit.sources[{index}].rights_review_status",
        )

    source_totals: dict[str, int] = {}
    for source_id, raw_count in records_by_source.items():
        count = _positive_int(raw_count, label=f"audit.records_by_source.{source_id}")
        if source_id not in manifest_status or source_id not in audit_status:
            raise SequenceDataError(
                f"la auditoría usa una fuente ausente del manifiesto: {source_id}"
            )
        if manifest_status[source_id] != "approved" or audit_status[source_id] != "approved":
            raise SequenceDataError(
                f"la fuente {source_id} no tiene aprobación humana registrada"
            )
        source_totals[source_id] = count

    accepted_records = _positive_int(
        audit.get("accepted_records"), label="audit.accepted_records"
    )
    if sum(source_totals.values()) != accepted_records:
        raise SequenceDataError(
            "audit.records_by_source no coincide con audit.accepted_records"
        )
    if not source_totals:
        raise SequenceDataError("no hay fuentes aprobadas con registros aceptados")
    return set(source_totals), source_totals


def _validate_record_shape(
    record: dict[str, Any], *, split: str, line_number: int
) -> None:
    label = f"{split}.jsonl línea {line_number}"
    _text(record.get("id"), label=f"{label}.id")
    _text(record.get("source_id"), label=f"{label}.source_id")
    if record.get("split") != split:
        raise SequenceDataError(f"{label}: split debe ser {split}")

    kind = record.get("kind")
    if kind == "text":
        content = record.get("text")
        if not isinstance(content, str) or not content.strip():
            raise SequenceDataError(f"{label}: kind=text requiere text no vacío")
        contents = [content]
    elif kind == "sft":
        messages = record.get("messages")
        if not isinstance(messages, list) or not 2 <= len(messages) <= MAX_MESSAGES:
            raise SequenceDataError(
                f"{label}: kind=sft requiere entre 2 y {MAX_MESSAGES} mensajes"
            )
        roles: list[str] = []
        contents = []
        for index, raw_message in enumerate(messages):
            message = _object(raw_message, label=f"{label}.messages[{index}]")
            role = _text(message.get("role"), label=f"{label}.messages[{index}].role")
            if role not in ROLE_TOKENS:
                raise SequenceDataError(f"{label}: role no admitido: {role}")
            content = message.get("content")
            if not isinstance(content, str):
                raise SequenceDataError(f"{label}: message.content debe ser texto")
            roles.append(role)
            contents.append(content)
        if "user" not in roles or "assistant" not in roles or roles[-1] != "assistant":
            raise SequenceDataError(
                f"{label}: SFT requiere user y assistant, y debe terminar en assistant"
            )
    else:
        raise SequenceDataError(f"{label}: kind debe ser text o sft")

    for content in contents:
        if len(content) > MAX_TEXT_CHARS or "\x00" in content:
            raise SequenceDataError(
                f"{label}: contenido supera {MAX_TEXT_CHARS} caracteres o contiene NUL"
            )
        for spelling in SPECIAL_SPELLINGS:
            if spelling in content:
                raise SequenceDataError(
                    f"{label}: contiene token de control literal {spelling}"
                )


def _validate_split_file(
    path: Path,
    *,
    split: str,
    expected_sha256: str,
    expected_records: int,
    approved_source_ids: set[str],
) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise SequenceDataError(
            f"{split}.jsonl debe ser un archivo regular y no un enlace simbólico"
        )

    digest = hashlib.sha256()
    count = 0
    source_counts: dict[str, int] = {}
    ids: set[str] = set()
    try:
        with path.open("rb") as handle:
            for line_number, raw in enumerate(handle, start=1):
                digest.update(raw)
                if len(raw) > MAX_JSONL_LINE_BYTES:
                    raise SequenceDataError(f"{split}.jsonl línea {line_number} supera 8 MiB")
                if not raw.strip():
                    raise SequenceDataError(f"{split}.jsonl contiene línea vacía")
                record = _object(
                    _parse_json(raw, label=f"{split}.jsonl línea {line_number}"),
                    label=f"{split}.jsonl línea {line_number}",
                )
                _validate_record_shape(record, split=split, line_number=line_number)
                record_id = record["id"]
                if record_id in ids:
                    raise SequenceDataError(f"{split}.jsonl contiene id duplicado: {record_id}")
                ids.add(record_id)
                source_id = record["source_id"]
                if source_id not in approved_source_ids:
                    raise SequenceDataError(
                        f"{split}.jsonl línea {line_number}: fuente sin aprobación: {source_id}"
                    )
                source_counts[source_id] = source_counts.get(source_id, 0) + 1
                count += 1
    except OSError as exc:
        raise SequenceDataError(f"no se pudo leer {split}.jsonl: {exc}") from exc

    actual_sha = digest.hexdigest()
    if actual_sha != expected_sha256:
        raise SequenceDataError(
            f"SHA-256 de {split}.jsonl no coincide con la auditoría"
        )
    if count != expected_records:
        raise SequenceDataError(
            f"{split}.jsonl tiene {count} registros; la auditoría declara {expected_records}"
        )
    return {
        "sha256": actual_sha,
        "records": count,
        "source_counts": dict(sorted(source_counts.items())),
    }


def _load_corpus_and_run(
    *,
    train_jsonl: Path,
    validation_jsonl: Path,
    corpus_manifest_path: Path,
    audit_report_path: Path,
    run_manifest_path: Path,
) -> dict[str, Any]:
    corpus, corpus_bytes = _read_regular_json(
        corpus_manifest_path, label="corpus manifest"
    )
    audit, audit_bytes = _read_regular_json(audit_report_path, label="audit report")
    run, _run_bytes = _read_regular_json(run_manifest_path, label="training run manifest")

    if corpus.get("schema_version") != CORPUS_SCHEMA:
        raise SequenceDataError(f"corpus.schema_version debe ser {CORPUS_SCHEMA!r}")
    if audit.get("schema_version") != AUDIT_SCHEMA or audit.get("status") != "ready":
        raise SequenceDataError("audit report no está en schema compatible y estado ready")
    corpus_id = _text(corpus.get("corpus_id"), label="corpus.corpus_id")
    if audit.get("corpus_id") != corpus_id:
        raise SequenceDataError("audit.corpus_id no coincide con corpus manifest")

    corpus_sha = hashlib.sha256(corpus_bytes).hexdigest()
    audit_sha = hashlib.sha256(audit_bytes).hexdigest()
    if audit.get("manifest_sha256") != corpus_sha:
        raise SequenceDataError("SHA-256 del corpus manifest no coincide con la auditoría")

    try:
        checked_run = _validate_run_manifest(run)
    except PreflightError as exc:
        raise SequenceDataError(f"training run manifest: {exc}") from exc
    if checked_run["expected_corpus_id"] != corpus_id:
        raise SequenceDataError("run.data.expected_corpus_id no coincide con el corpus")
    if checked_run["model"]["architecture_id"] != "ORION_DECODER_V1":
        raise SequenceDataError("el preparador ORSQ v1 solo admite ORION_DECODER_V1")
    data_config = _object(run.get("data"), label="run.data")
    if data_config.get("training_splits") != ["train"]:
        raise SequenceDataError("solo train puede ser entrada de optimización")
    if data_config.get("validation_split") != "validation":
        raise SequenceDataError("validation_split debe ser validation")
    if data_config.get("sealed_test_split") != "test" or data_config.get("include_test_in_training") is not False:
        raise SequenceDataError("test debe permanecer sellado y fuera del entrenamiento")

    outputs = _object(audit.get("outputs"), label="audit.outputs")
    records_by_split = _object(
        audit.get("records_by_split"), label="audit.records_by_split"
    )
    approved_source_ids, _source_totals = _approved_source_ids(corpus, audit)
    expected: dict[str, dict[str, Any]] = {}
    for split, path in (("train", train_jsonl), ("validation", validation_jsonl)):
        output = _object(
            outputs.get(f"{split}.jsonl"),
            label=f"audit.outputs.{split}.jsonl",
        )
        count = _positive_int(
            records_by_split.get(split),
            label=f"audit.records_by_split.{split}",
        )
        if output.get("records") != count:
            raise SequenceDataError(
                f"audit.outputs.{split}.jsonl.records no coincide con records_by_split"
            )
        sha = output.get("sha256")
        if (
            not isinstance(sha, str)
            or len(sha) != 64
            or any(character not in "0123456789abcdef" for character in sha)
        ):
            raise SequenceDataError(f"audit.outputs.{split}.jsonl.sha256 no es válido")
        expected[split] = {
            **_validate_split_file(
                path,
                split=split,
                expected_sha256=sha,
                expected_records=count,
                approved_source_ids=approved_source_ids,
            )
        }

    return {
        "corpus": corpus,
        "audit": audit,
        "run": run,
        "checked_run": checked_run,
        "corpus_id": corpus_id,
        "corpus_manifest_sha256": corpus_sha,
        "audit_report_sha256": audit_sha,
        "approved_source_ids": sorted(approved_source_ids),
        "splits": expected,
    }


def _load_tokenizer(
    tokenizer_dir: Path,
    *,
    corpus_info: dict[str, Any],
) -> dict[str, Any]:
    if tokenizer_dir.is_symlink() or not tokenizer_dir.is_dir():
        raise SequenceDataError("tokenizer_dir debe ser una carpeta real")
    manifest_path = tokenizer_dir / "tokenizer-manifest.json"
    manifest, _manifest_bytes = _read_regular_json(
        manifest_path, label="tokenizer manifest"
    )
    if manifest.get("schema_version") != TOKENIZER_SCHEMA:
        raise SequenceDataError(f"tokenizer manifest.schema_version debe ser {TOKENIZER_SCHEMA!r}")
    if manifest.get("runtime_format") != "OTK/OTV v2":
        raise SequenceDataError("el tokenizer debe estar exportado como OTK/OTV v2")
    if manifest.get("corpus_id") != corpus_info["corpus_id"]:
        raise SequenceDataError("el tokenizer se entrenó con otro corpus")
    if manifest.get("corpus_manifest_sha256") != corpus_info["corpus_manifest_sha256"]:
        raise SequenceDataError("tokenizer manifest no coincide con el SHA del corpus manifest")
    if manifest.get("audit_report_sha256") != corpus_info["audit_report_sha256"]:
        raise SequenceDataError("tokenizer manifest no coincide con el SHA del audit report")
    train_info = corpus_info["splits"]["train"]
    if manifest.get("train_split_sha256") != train_info["sha256"]:
        raise SequenceDataError("el tokenizer se entrenó con otro train split")

    artifacts = _object(manifest.get("artifacts"), label="tokenizer manifest.artifacts")
    artifact_paths: dict[str, Path] = {}
    for filename in ("tokenizer.json", "tokenizer.otk", "token_vocab.otv"):
        path = tokenizer_dir / filename
        if path.is_symlink() or not path.is_file():
            raise SequenceDataError(f"falta archivo regular de tokenizer: {filename}")
        entry = _object(artifacts.get(filename), label=f"tokenizer manifest.artifacts.{filename}")
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise SequenceDataError(f"SHA-256 inválido para {filename}")
        if _sha256_file(path, label=filename) != expected_sha:
            raise SequenceDataError(f"SHA-256 de {filename} no coincide con tokenizer manifest")
        if entry.get("bytes") != path.stat().st_size:
            raise SequenceDataError(f"tamaño de {filename} no coincide con tokenizer manifest")
        artifact_paths[filename] = path

    bundle_identity = json.dumps(
        {
            "tokenizer.otk": artifacts["tokenizer.otk"]["sha256"],
            "token_vocab.otv": artifacts["token_vocab.otv"]["sha256"],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    bundle_sha = hashlib.sha256(bundle_identity).hexdigest()
    if manifest.get("tokenizer_bundle_sha256") != bundle_sha:
        raise SequenceDataError("tokenizer_bundle_sha256 no coincide con los hashes OTK/OTV")

    vocab_size = _positive_int(
        manifest.get("vocabulary_size"),
        label="tokenizer manifest.vocabulary_size",
    )
    try:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(artifact_paths["tokenizer.json"]))
    except ImportError as exc:
        raise SequenceDataError(
            "falta tokenizers==0.19.1; instala training/requirements-tokenizer.txt"
        ) from exc
    except Exception as exc:
        raise SequenceDataError(f"no se pudo cargar tokenizer.json: {exc}") from exc

    if tokenizer.get_vocab_size(with_added_tokens=True) != vocab_size:
        raise SequenceDataError("tokenizer.json tiene un tamaño de vocabulario distinto")
    special_tokens = _object(
        manifest.get("special_token_ids"),
        label="tokenizer manifest.special_token_ids",
    )
    token_ids: dict[str, int] = {}
    for spelling in SPECIAL_SPELLINGS:
        expected_id = special_tokens.get(spelling)
        actual_id = tokenizer.token_to_id(spelling)
        if (
            isinstance(expected_id, bool)
            or not isinstance(expected_id, int)
            or actual_id != expected_id
            or not 0 <= expected_id < vocab_size
        ):
            raise SequenceDataError(f"token especial {spelling} no coincide con su ID declarado")
        token_ids[spelling] = expected_id

    run_tokenizer = corpus_info["checked_run"]["model"]
    if run_tokenizer["tokenizer_id"] != manifest.get("tokenizer_id"):
        raise SequenceDataError("run.model.tokenizer.id no coincide con tokenizer manifest")
    if run_tokenizer["tokenizer_sha256"] != bundle_sha:
        raise SequenceDataError("run.model.tokenizer.sha256 no coincide con tokenizer bundle")
    if run_tokenizer["vocabulary_size"] != vocab_size:
        raise SequenceDataError("run.model.tokenizer.vocabulary_size no coincide")
    return {
        "tokenizer": tokenizer,
        "manifest": manifest,
        "bundle_sha256": bundle_sha,
        "vocabulary_size": vocab_size,
        "special_token_ids": token_ids,
        "artifact_paths": artifact_paths,
    }


def _encode_content(tokenizer: Any, content: str, *, label: str) -> list[int]:
    if not isinstance(content, str) or not content.strip():
        raise SequenceDataError(f"{label}: contenido vacío")
    if len(content) > MAX_TEXT_CHARS or "\x00" in content:
        raise SequenceDataError(
            f"{label}: contenido supera {MAX_TEXT_CHARS} caracteres o contiene NUL"
        )
    for spelling in SPECIAL_SPELLINGS:
        if spelling in content:
            raise SequenceDataError(f"{label}: token de control literal {spelling}")
    try:
        return [int(token_id) for token_id in tokenizer.encode(content, add_special_tokens=False).ids]
    except Exception as exc:
        raise SequenceDataError(f"{label}: tokenizer no pudo codificar contenido: {exc}") from exc


def _record_tokens(
    record: dict[str, Any],
    *,
    tokenizer: Any,
    special_ids: dict[str, int],
    line_number: int,
    split: str,
) -> tuple[list[int], list[bool]]:
    label = f"{split}.jsonl línea {line_number}"
    ids: list[int] = [special_ids["<|bos|>"]]
    masks: list[bool] = [False]

    if record["kind"] == "text":
        content_ids = _encode_content(tokenizer, record["text"], label=label)
        if len(ids) + len(content_ids) + 1 > MAX_RECORD_TOKENS:
            raise SequenceDataError(
                f"{label}: registro supera {MAX_RECORD_TOKENS} tokens"
            )
        ids.extend(content_ids)
        masks.extend([True] * len(content_ids))
    else:
        for index, message in enumerate(record["messages"]):
            role = message["role"]
            assistant_target = role == "assistant"
            content_ids = _encode_content(
                tokenizer,
                message["content"],
                label=f"{label}.messages[{index}]",
            )
            additional_tokens = 3 + len(content_ids) + 1
            if len(ids) + additional_tokens + 1 > MAX_RECORD_TOKENS:
                raise SequenceDataError(
                    f"{label}: conversación supera {MAX_RECORD_TOKENS} tokens"
                )
            ids.extend(
                (
                    special_ids["<|im_start|>"],
                    special_ids[ROLE_TOKENS[role]],
                    special_ids["<|im_sep|>"],
                )
            )
            masks.extend((False, False, False))
            ids.extend(content_ids)
            masks.extend([assistant_target] * len(content_ids))
            ids.append(special_ids["<|im_end|>"])
            masks.append(assistant_target)

    ids.append(special_ids["<|eos|>"])
    masks.append(True)
    if len(ids) > MAX_RECORD_TOKENS:
        raise SequenceDataError(
            f"{label}: registro supera {MAX_RECORD_TOKENS} tokens"
        )
    return ids, masks


def _chunk_token_sequence(
    token_ids: list[int],
    loss_mask: list[bool],
    *,
    sequence_length: int,
    window_stats: dict[str, int],
) -> Iterator[tuple[list[int], list[bool]]]:
    if len(token_ids) != len(loss_mask):
        raise SequenceDataError("token IDs y loss mask no tienen el mismo tamaño")
    start = 0
    while start < len(token_ids):
        end = min(start + sequence_length, len(token_ids))
        chunk_ids = token_ids[start:end]
        chunk_mask = loss_mask[start:end].copy()
        if start > 0:
            # El primer token es contexto solapado, no un objetivo duplicado.
            chunk_mask[0] = False
        if len(chunk_ids) < 2:
            raise SequenceDataError("secuencia demasiado corta para causal LM")
        if any(chunk_mask[1:]):
            yield chunk_ids, chunk_mask
        else:
            # Ventanas user/system sin ningún objetivo assistant solo consumirían
            # cómputo. La ventana siguiente conserva el contexto reciente.
            window_stats["context_only_windows_skipped"] = (
                window_stats.get("context_only_windows_skipped", 0) + 1
            )
        if end == len(token_ids):
            break
        start = end - 1


def _iter_split_records(
    path: Path,
    *,
    split: str,
    tokenizer: Any,
    special_ids: dict[str, int],
    sequence_length: int,
    expected_sha256: str,
    expected_records: int,
    approved_source_ids: set[str],
    window_stats: dict[str, int],
) -> Iterator[tuple[list[int], list[bool]]]:
    digest = hashlib.sha256()
    seen = 0
    try:
        with path.open("rb") as handle:
            for line_number, raw in enumerate(handle, start=1):
                digest.update(raw)
                if len(raw) > MAX_JSONL_LINE_BYTES:
                    raise SequenceDataError(f"{split}.jsonl línea {line_number} supera 8 MiB")
                if not raw.strip():
                    raise SequenceDataError(f"{split}.jsonl línea {line_number} está vacía")
                record = _object(
                    _parse_json(raw, label=f"{split}.jsonl línea {line_number}"),
                    label=f"{split}.jsonl línea {line_number}",
                )
                _validate_record_shape(record, split=split, line_number=line_number)
                source_id = _text(
                    record.get("source_id"),
                    label=f"{split}.jsonl línea {line_number}.source_id",
                )
                if source_id not in approved_source_ids:
                    raise SequenceDataError(
                        f"{split}.jsonl línea {line_number}: fuente no aprobada"
                    )
                ids, masks = _record_tokens(
                    record,
                    tokenizer=tokenizer,
                    special_ids=special_ids,
                    line_number=line_number,
                    split=split,
                )
                seen += 1
                yield from _chunk_token_sequence(
                    ids,
                    masks,
                    sequence_length=sequence_length,
                    window_stats=window_stats,
                )
    except OSError as exc:
        raise SequenceDataError(f"no se pudo reabrir {split}.jsonl: {exc}") from exc

    if digest.hexdigest() != expected_sha256 or seen != expected_records:
        raise SequenceDataError(
            f"{split}.jsonl cambió durante la preparación de secuencias"
        )


def _write_orsq(
    path: Path,
    *,
    split: str,
    records: Iterator[tuple[list[int], list[bool]]],
    vocabulary_size: int,
) -> dict[str, Any]:
    body_digest = hashlib.sha256()
    sequence_count = 0
    total_tokens = 0
    target_tokens = 0
    try:
        with path.open("xb+") as handle:
            handle.write(b"\0" * ORSQ_HEADER_BYTES)
            for token_ids, loss_mask in records:
                if len(token_ids) != len(loss_mask) or len(token_ids) < 2:
                    raise SequenceDataError(f"{split}: secuencia o máscara inválida")
                if any(token_id < 0 or token_id >= vocabulary_size for token_id in token_ids):
                    raise SequenceDataError(f"{split}: token ID fuera del vocabulario")
                mask_bytes_len = (len(token_ids) + 7) // 8
                mask_bytes = bytearray(mask_bytes_len)
                for index, enabled in enumerate(loss_mask):
                    if enabled:
                        mask_bytes[index // 8] |= 1 << (index % 8)
                record_header = ORSQ_RECORD_HEADER.pack(len(token_ids), mask_bytes_len)
                id_bytes = struct.pack(f"<{len(token_ids)}I", *token_ids)
                payload = record_header + id_bytes + mask_bytes
                handle.write(payload)
                body_digest.update(payload)
                sequence_count += 1
                total_tokens += len(token_ids)
                target_tokens += sum(loss_mask)

            if sequence_count == 0 or target_tokens == 0:
                raise SequenceDataError(f"{split}: no se generaron objetivos de entrenamiento")
            header = ORSQ_HEADER.pack(
                ORSQ_MAGIC,
                ORSQ_VERSION,
                0,
                ORSQ_HEADER_BYTES,
                vocabulary_size,
                sequence_count,
                total_tokens,
                body_digest.digest(),
            )
            handle.seek(0)
            handle.write(header)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise SequenceDataError(f"no se sobrescribe un ORSQ existente: {path}") from exc
    except OSError as exc:
        raise SequenceDataError(f"no se pudo escribir ORSQ {path.name}: {exc}") from exc

    return {
        "file": path.name,
        "sequences": sequence_count,
        "tokens": total_tokens,
        "target_tokens": target_tokens,
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path, label=path.name),
        "body_sha256": body_digest.hexdigest(),
    }


def prepare_sequence_data(
    *,
    train_jsonl: Path,
    validation_jsonl: Path,
    corpus_manifest_path: Path,
    audit_report_path: Path,
    run_manifest_path: Path,
    tokenizer_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Genera archivos ORSQ para train y validation; no acepta ni abre test."""
    corpus_info = _load_corpus_and_run(
        train_jsonl=Path(train_jsonl),
        validation_jsonl=Path(validation_jsonl),
        corpus_manifest_path=Path(corpus_manifest_path),
        audit_report_path=Path(audit_report_path),
        run_manifest_path=Path(run_manifest_path),
    )
    tokenizer_info = _load_tokenizer(Path(tokenizer_dir), corpus_info=corpus_info)
    sequence_length = corpus_info["checked_run"]["recipe"]["sequence_length"]
    if sequence_length < 2:
        raise SequenceDataError("sequence_length debe ser al menos 2")
    approved_source_ids, _source_totals = _approved_source_ids(
        corpus_info["corpus"], corpus_info["audit"]
    )
    destination = Path(output_dir)
    if destination.exists() or destination.is_symlink():
        raise SequenceDataError(f"output_dir ya existe; no se sobrescribe: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = tokenizer_info["tokenizer"]
    special_ids = tokenizer_info["special_token_ids"]
    vocabulary_size = tokenizer_info["vocabulary_size"]
    try:
        destination.mkdir(parents=False, exist_ok=False)
        split_reports: dict[str, Any] = {}
        for split, input_path in (
            ("train", Path(train_jsonl)),
            ("validation", Path(validation_jsonl)),
        ):
            checked = corpus_info["splits"][split]
            window_stats = {"context_only_windows_skipped": 0}
            iterator = _iter_split_records(
                input_path,
                split=split,
                tokenizer=tokenizer,
                special_ids=special_ids,
                sequence_length=sequence_length,
                expected_sha256=checked["sha256"],
                expected_records=checked["records"],
                approved_source_ids=approved_source_ids,
                window_stats=window_stats,
            )
            ors_path = destination / f"{split}.orsq"
            split_reports[split] = _write_orsq(
                ors_path,
                split=split,
                records=iterator,
                vocabulary_size=vocabulary_size,
            )
            split_reports[split]["records"] = checked["records"]
            # Preserve the exact audited JSONL provenance in the ORSQ manifest.
            split_reports[split]["source_file"] = f"{split}.jsonl"
            split_reports[split]["source_sha256"] = checked["sha256"]
            split_reports[split]["source_records"] = checked["records"]
            split_reports[split]["context_only_windows_skipped"] = window_stats[
                "context_only_windows_skipped"
            ]
            try:
                verified = OrsqReader.open(
                    ors_path,
                    max_sequence_length=sequence_length,
                )
            except OrsqError as exc:
                raise SequenceDataError(
                    f"el archivo {ors_path.name} no supera la validación ORSQ: {exc}"
                ) from exc
            if (
                verified.header.vocabulary_size != vocabulary_size
                or verified.header.sequence_count != split_reports[split]["sequences"]
                or verified.header.total_tokens != split_reports[split]["tokens"]
                or verified.header.body_sha256 != split_reports[split]["body_sha256"]
            ):
                raise SequenceDataError(
                    f"el encabezado ORSQ de {ors_path.name} no coincide con el informe generado"
                )

        sequence_bundle = json.dumps(
            {
                "train.orsq": split_reports["train"]["sha256"],
                "validation.orsq": split_reports["validation"]["sha256"],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        report = {
            "schema_version": SEQUENCE_SCHEMA,
            "tool_version": TOOL_VERSION,
            "format": "ORSQ v1",
            "run_id": corpus_info["checked_run"]["run_id"],
            "model_id": corpus_info["checked_run"]["model"]["model_id"],
            "architecture_id": "ORION_DECODER_V1",
            "corpus_id": corpus_info["corpus_id"],
            "corpus_manifest_sha256": corpus_info["corpus_manifest_sha256"],
            "audit_report_sha256": corpus_info["audit_report_sha256"],
            "tokenizer_id": tokenizer_info["manifest"]["tokenizer_id"],
            "tokenizer_bundle_sha256": tokenizer_info["bundle_sha256"],
            "vocabulary_size": vocabulary_size,
            "sequence_length": sequence_length,
            "loss_mask_semantics": (
                "bit i marks token[i] as a supervised target; the causal trainer "
                "must shift labels by one and use mask[1:] with logits[:-1]"
            ),
            "chat_template": (
                "<|bos|><|im_start|><|role|><|im_sep|>content<|im_end|>...<|eos|>"
            ),
            "splits": split_reports,
            "sequence_bundle_sha256": hashlib.sha256(sequence_bundle).hexdigest(),
            "test_opened": False,
            "test_included": False,
            "notes": [
                "Only train and validation JSONL files are opened.",
                "User/system message tokens have loss mask 0; assistant message content and assistant turn endings have loss mask 1.",
                "Text records supervise all content tokens and EOS; BOS is context only.",
                "Long records are split into context windows with one token overlap; the overlapped first token is not supervised twice.",
                "Windows without any supervised target are skipped and counted; later windows retain the most recent context.",
                "Source approval is a recorded human attestation, not an automatic legal determination.",
            ],
        }
        (destination / "sequence-manifest.json").write_text(
            json.dumps(
                report,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return report
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orion-sequence-prepare",
        description="Prepara secuencias ORSQ desde train/validation auditados y tokenizer ORION.",
    )
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = prepare_sequence_data(
            train_jsonl=args.train_jsonl,
            validation_jsonl=args.validation_jsonl,
            corpus_manifest_path=args.corpus_manifest,
            audit_report_path=args.audit_report,
            run_manifest_path=args.run_manifest,
            tokenizer_dir=args.tokenizer_dir,
            output_dir=args.output_dir,
        )
    except (SequenceDataError, OSError, struct.error) as exc:
        print(f"orion-sequence-prepare: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"orion-sequence-prepare: error interno de preparación: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
