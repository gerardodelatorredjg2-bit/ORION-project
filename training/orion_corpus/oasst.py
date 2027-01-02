"""Adaptador offline OASST1 flat-messages JSONL -> ORION SFT JSONL.

No descarga datos. Requiere que el registro local contenga una revisión humana
aprobada para OASST1 y que el operador confirme la revisión usada al exportar.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import math
import os
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO

from .audit import MAX_LINE_BYTES, _canonical_json, _parse_json

TOOL_VERSION = "0.1.0"
REGISTRY_SCHEMA = "orion-core-source-registry-1"
SOURCE_ID = "oasst1-human-conversations"
DATASET_ID = "OpenAssistant/oasst1"
PINNED_REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
MAX_REGISTRY_BYTES = 16 * 1024 * 1024
MAX_TEXT_CHARS = 1_000_000
MAX_CONVERSATION_MESSAGES = 256
MAX_CONVERSATION_DEPTH = 256
MAX_REPORT_SAMPLES = 100


class OasstImportError(ValueError):
    """Error de permisos, configuración, formato o escritura del adaptador."""


def _require_text(value: Any, *, field: str, limit: int = 4096) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OasstImportError(f"campo requerido inválido: {field}")
    if len(value) > limit:
        raise OasstImportError(f"campo excede el límite: {field}")
    return value


def load_approved_oasst_source(registry_path: Path, confirmed_revision: str) -> dict[str, Any]:
    if confirmed_revision != PINNED_REVISION:
        raise OasstImportError(
            "la revisión confirmada no coincide con la revisión OASST1 fijada en ORION"
        )
    try:
        raw = registry_path.read_bytes()
    except OSError as exc:
        raise OasstImportError(f"no se pudo leer el registro {registry_path}: {exc}") from exc
    if len(raw) > MAX_REGISTRY_BYTES:
        raise OasstImportError("el registro de fuentes supera 16 MiB")
    try:
        document = _parse_json(raw, where=str(registry_path))
    except ValueError as exc:
        raise OasstImportError(str(exc)) from exc
    if not isinstance(document, dict) or document.get("schema_version") != REGISTRY_SCHEMA:
        raise OasstImportError("versión de registro de fuentes no admitida")

    sources = document.get("sources")
    if not isinstance(sources, list):
        raise OasstImportError("registry.sources debe ser una lista")

    matches = [
        item for item in sources
        if isinstance(item, dict) and item.get("id") == SOURCE_ID
    ]
    if len(matches) != 1:
        raise OasstImportError("el registro debe contener exactamente una fuente OASST1")
    source = matches[0]
    if source.get("dataset_id") != DATASET_ID or source.get("revision") != PINNED_REVISION:
        raise OasstImportError("la identidad o revisión del origen OASST1 no coincide")
    if source.get("source_kind") != "public_dataset":
        raise OasstImportError("OASST1 debe declararse como public_dataset")

    rights = source.get("rights_review")
    if not isinstance(rights, dict) or rights.get("status") != "approved":
        raise OasstImportError(
            "OASST1 sigue sin revisión de derechos aprobada; el adaptador no procesará datos"
        )
    for field in ("reviewed_by", "reviewed_at", "evidence_uri", "notes"):
        _require_text(rights.get(field), field=f"rights_review.{field}")
    try:
        datetime.date.fromisoformat(rights["reviewed_at"][:10])
    except ValueError as exc:
        raise OasstImportError("rights_review.reviewed_at debe contener una fecha ISO") from exc
    _require_text(source.get("declared_license"), field="declared_license")
    return source


def _open_input(path: Path) -> BinaryIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def _extract_pii_signal(labels: Any) -> tuple[float, int] | None:
    """Return the reviewed PII fraction/count, or None when the signal is unusable.

    OASST1 JSON exports use a mapping (labels["pii"] = {value, count}); some
    Parquet-to-JSON exports expose the same map as parallel name/value/count
    arrays. We accept these representations only when exactly one valid PII
    annotation exists and its count is positive.
    """
    entries: list[tuple[Any, Any]] = []
    if isinstance(labels, dict):
        if {"name", "value", "count"}.issubset(labels):
            names, values, counts = labels.get("name"), labels.get("value"), labels.get("count")
            if not (
                isinstance(names, list)
                and isinstance(values, list)
                and isinstance(counts, list)
                and len(names) == len(values) == len(counts)
            ):
                return None
            entries = [
                (name, {"value": value, "count": count})
                for name, value, count in zip(names, values, counts)
            ]
        elif "pii" in labels:
            entries = [("pii", labels.get("pii"))]
        else:
            return None
    elif isinstance(labels, list):
        entries = [
            (item.get("name"), item)
            for item in labels
            if isinstance(item, dict) and item.get("name") == "pii"
        ]
        # A list with no PII record is not evidence of a clean message.
        if not entries:
            return None
    else:
        return None

    pii_entries = [(name, value) for name, value in entries if name == "pii"]
    if len(pii_entries) != 1:
        return None
    payload = pii_entries[0][1]
    if not isinstance(payload, dict):
        return None
    value = payload.get("value")
    count = payload.get("count")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count <= 0
    ):
        return None
    return float(value), count


def _pii_filter_reason(row: dict[str, Any]) -> str | None:
    signal = _extract_pii_signal(row.get("labels"))
    if signal is None:
        return "pii_signal_unavailable"
    value, _count = signal
    if value > 0.0:
        return "pii_flagged"
    return None


def _read_rows(handle: BinaryIO, digest: Any):
    line_number = 0
    while True:
        raw = handle.readline(MAX_LINE_BYTES + 1)
        if not raw:
            break
        line_number += 1
        digest.update(raw)
        if len(raw) > MAX_LINE_BYTES:
            raise OasstImportError(f"la línea {line_number} supera el límite de 8 MiB")
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise OasstImportError(f"UTF-8 inválido en la línea {line_number}") from exc
        if not line.strip():
            raise OasstImportError(f"línea vacía en el export OASST1: {line_number}")
        try:
            row = _parse_json(line, where=f"line {line_number}")
        except ValueError as exc:
            raise OasstImportError(str(exc)) from exc
        yield line_number, row


def _insert_row(
    database: sqlite3.Connection,
    row: Any,
    *,
    line_number: int,
    language: str,
    counters: Counter[str],
) -> None:
    if not isinstance(row, dict):
        raise OasstImportError(f"la fila {line_number} no es un objeto JSON")

    message_id = row.get("message_id")
    tree_id = row.get("message_tree_id")
    parent_id = row.get("parent_id")
    role = row.get("role")
    rank = row.get("rank")

    # Estos campos definen la estructura del árbol y la selección por votos.
    # Si faltan o son incoherentes, abortamos: no debemos promover otra rama
    # porque una alternativa preferida haya quedado invisible.
    if not isinstance(message_id, str) or not message_id.strip() or len(message_id) > 128:
        raise OasstImportError(f"message_id estructural inválido en la fila {line_number}")
    if not isinstance(tree_id, str) or not tree_id.strip() or len(tree_id) > 128:
        raise OasstImportError(f"message_tree_id estructural inválido en la fila {line_number}")
    if parent_id is not None and (
        not isinstance(parent_id, str) or not parent_id.strip() or len(parent_id) > 128
    ):
        raise OasstImportError(f"parent_id estructural inválido en la fila {line_number}")
    if role not in {"prompter", "assistant"}:
        raise OasstImportError(f"role desconocido en la fila {line_number}: {role!r}")
    if role == "prompter":
        if rank is not None:
            raise OasstImportError(f"rank de prompter inesperado en la fila {line_number}")
        rank_value = None
    else:
        if rank is not None and (
            isinstance(rank, bool) or not isinstance(rank, int) or rank < 0
        ):
            raise OasstImportError(f"rank de assistant inválido en la fila {line_number}")
        # OASST1 puede omitir rank cuando solo existe una respuesta hermana.
        rank_value = rank

    text = row.get("text")
    text_valid = isinstance(text, str) and bool(text.strip()) and len(text) <= MAX_TEXT_CHARS and "\x00" not in text
    language_value = row.get("lang")
    language_valid = isinstance(language_value, str) and bool(language_value.strip())

    filter_reason: str | None = None
    if row.get("tree_state") != "ready_for_export":
        filter_reason = "not_ready_for_export"
    elif row.get("deleted") is not False:
        filter_reason = "deleted_or_unknown"
    elif row.get("review_result") is not True:
        filter_reason = "unreviewed_or_rejected"
    elif row.get("synthetic") is not False:
        filter_reason = "synthetic_or_unknown"
    elif not language_valid:
        filter_reason = "invalid_language"
    elif language_value != language:
        filter_reason = "other_language"
    elif not text_valid:
        filter_reason = "invalid_text"
    else:
        filter_reason = _pii_filter_reason(row)

    eligible = filter_reason is None
    stored_text = text if text_valid else ""
    try:
        database.execute(
            """
            INSERT INTO messages
            (message_id, tree_id, parent_id, role, text, language, rank,
             eligible, filter_reason, line_number)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message_id,
                tree_id,
                parent_id,
                role,
                stored_text,
                language_value if language_valid else "",
                rank_value,
                1 if eligible else 0,
                filter_reason,
                line_number,
            ),
        )
    except sqlite3.IntegrityError as exc:
        if "UNIQUE constraint failed" in str(exc):
            raise OasstImportError(f"message_id duplicado: {message_id}") from exc
        raise

    counters["stored_structural_messages"] += 1
    if role == "assistant" and rank_value is not None and rank_value > 0:
        counters["ranked_alternative_messages"] += 1
    if eligible:
        counters["accepted_source_messages"] += 1
    else:
        counters[filter_reason or "filtered"] += 1


def _is_preferred_assistant(
    database: sqlite3.Connection,
    *,
    message_id: str,
    parent_id: str | None,
    tree_id: str,
    rank: int | None,
) -> bool:
    if parent_id is None:
        return False
    siblings = database.execute(
        """
        SELECT message_id, rank
        FROM messages
        WHERE parent_id = ? AND tree_id = ? AND role = 'assistant'
        ORDER BY line_number, message_id
        """,
        (parent_id, tree_id),
    ).fetchall()
    if len(siblings) == 1:
        sibling_id, sibling_rank = siblings[0]
        return sibling_id == message_id and sibling_rank in (None, 0)

    # Si hay alternativas, todas deben tener rangos definidos y únicos. Se
    # selecciona rank=0 aunque esa fila esté filtrada: no se "promociona" rank=1.
    ranks = [sibling_rank for _, sibling_rank in siblings]
    if not siblings or any(value is None for value in ranks):
        return False
    if len(set(ranks)) != len(ranks):
        return False
    winners = [sibling_id for sibling_id, sibling_rank in siblings if sibling_rank == 0]
    return len(winners) == 1 and winners[0] == message_id and rank == 0


def _conversation_for_target(
    database: sqlite3.Connection,
    target_id: str,
) -> tuple[list[dict[str, str]] | None, str | None, str | None, list[str] | None]:
    current_id: str | None = target_id
    chain: list[tuple[str, str | None, str, str, str, int | None, int, str | None]] = []
    visited: set[str] = set()
    target_tree: str | None = None

    while current_id is not None:
        if current_id in visited:
            return None, "cycle", None, None
        if len(chain) >= MAX_CONVERSATION_DEPTH:
            return None, "conversation_too_deep", None, None
        visited.add(current_id)
        row = database.execute(
            """
            SELECT message_id, parent_id, tree_id, role, text, rank, eligible, filter_reason
            FROM messages WHERE message_id = ?
            """,
            (current_id,),
        ).fetchone()
        if row is None:
            return None, "missing_ancestor", None, None
        message_id, parent_id, tree_id, role, text, rank, eligible, filter_reason = row
        if target_tree is None:
            target_tree = tree_id
        elif tree_id != target_tree:
            return None, "cross_tree_parent", None, None
        if not eligible:
            return None, "filtered_ancestor:" + str(filter_reason), None, None
        if role == "assistant" and not _is_preferred_assistant(
            database,
            message_id=message_id,
            parent_id=parent_id,
            tree_id=tree_id,
            rank=rank,
        ):
            return None, "nonpreferred_or_ambiguous_assistant", None, None
        chain.append(row)
        current_id = parent_id

    chain.reverse()
    if len(chain) < 2 or len(chain) > MAX_CONVERSATION_MESSAGES:
        return None, "invalid_conversation_length", None, None
    if chain[0][1] is not None or chain[0][3] != "prompter":
        return None, "invalid_root", None, None
    if chain[-1][0] != target_id or chain[-1][3] != "assistant":
        return None, "invalid_target", None, None

    messages: list[dict[str, str]] = []
    message_ids: list[str] = []
    for index, row in enumerate(chain):
        message_id, _, _, role, text, _, _, _ = row
        expected_role = "prompter" if index % 2 == 0 else "assistant"
        if role != expected_role:
            return None, "non_alternating_roles", None, None
        messages.append({
            "role": "user" if role == "prompter" else "assistant",
            "content": text,
        })
        message_ids.append(message_id)

    if messages[-1]["role"] != "assistant":
        return None, "conversation_does_not_end_with_assistant", None, None
    return messages, None, target_tree, message_ids

def convert_oasst_messages(
    *,
    registry_path: Path,
    input_path: Path,
    output_path: Path,
    confirmed_revision: str,
    source_split: str,
    language: str = "es",
) -> dict[str, Any]:
    source = load_approved_oasst_source(registry_path, confirmed_revision)
    if source_split not in {"train", "validation"}:
        raise OasstImportError("source_split debe ser train o validation")
    if language != "es" and language != "en":
        raise OasstImportError("esta versión del adaptador solo admite es y en")
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    if not input_path.is_file():
        raise OasstImportError("input debe ser un archivo JSONL o JSONL.GZ existente")
    if input_path == output_path:
        raise OasstImportError("input y output no pueden ser el mismo archivo")
    if output_path.exists():
        raise OasstImportError("no se sobrescribe un archivo de salida existente")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counters: Counter[str] = Counter()
    rejected_conversations: Counter[str] = Counter()
    rejection_samples: list[dict[str, str]] = []
    input_digest = hashlib.sha256()
    output_digest = hashlib.sha256()
    output_count = 0
    source_file_size = input_path.stat().st_size

    with tempfile.TemporaryDirectory(prefix=".orion-oasst-adapter-", dir=output_path.parent) as temporary:
        database_path = Path(temporary) / "messages.sqlite3"
        staged_output = Path(temporary) / "converted.jsonl"
        with sqlite3.connect(database_path) as database:
            database.execute("PRAGMA journal_mode=OFF")
            database.execute("PRAGMA synchronous=OFF")
            database.execute(
                """
                CREATE TABLE messages (
                    message_id TEXT PRIMARY KEY,
                    tree_id TEXT NOT NULL,
                    parent_id TEXT,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    language TEXT NOT NULL,
                    rank INTEGER,
                    eligible INTEGER NOT NULL,
                    filter_reason TEXT,
                    line_number INTEGER NOT NULL
                )
                """
            )
            database.execute("CREATE INDEX messages_parent_idx ON messages(parent_id)")
            database.execute(
                "CREATE INDEX messages_targets_idx ON messages(role, rank, line_number)"
            )

            try:
                with _open_input(input_path) as handle:
                    for line_number, row in _read_rows(handle, input_digest):
                        counters["input_records"] += 1
                        _insert_row(
                            database,
                            row,
                            line_number=line_number,
                            language=language,
                            counters=counters,
                        )
            except (OSError, EOFError, gzip.BadGzipFile) as exc:
                raise OasstImportError(f"no se pudo leer el input: {exc}") from exc

            database.commit()
            target_assistants = database.execute(
                """
                SELECT message_id, parent_id, tree_id, rank
                FROM messages
                WHERE role = 'assistant' AND eligible = 1 AND (rank = 0 OR rank IS NULL)
                ORDER BY line_number, message_id
                """
            )

            with staged_output.open("wb") as output:
                for target_id, parent_id, tree_id, rank in target_assistants:
                    if not _is_preferred_assistant(
                        database,
                        message_id=target_id,
                        parent_id=parent_id,
                        tree_id=tree_id,
                        rank=rank,
                    ):
                        rejected_conversations["not_preferred_or_ambiguous_rank"] += 1
                        continue

                    messages, reason, tree_id, message_ids = _conversation_for_target(
                        database, target_id
                    )
                    if reason is not None or messages is None or tree_id is None or message_ids is None:
                        rejected_conversations[reason or "invalid_conversation"] += 1
                        if len(rejection_samples) < MAX_REPORT_SAMPLES:
                            rejection_samples.append({"message_id": target_id, "reason": reason or "invalid_conversation"})
                        continue

                    record = {
                        "id": f"oasst1-{target_id}",
                        "source_id": source["id"],
                        "language": language,
                        "split": source_split,
                        "kind": "sft",
                        "messages": messages,
                        "metadata": {
                            "origin_dataset_id": DATASET_ID,
                            "origin_revision": PINNED_REVISION,
                            "source_split": source_split,
                            "message_tree_id": tree_id,
                            "message_ids": message_ids,
                            "assistant_rank": rank,
                        },
                    }
                    line = (_canonical_json(record) + "\n").encode("utf-8")
                    output.write(line)
                    output_digest.update(line)
                    output_count += 1
                output.flush()
                os.fsync(output.fileno())

            if output_count == 0:
                raise OasstImportError(
                    "no se generaron conversaciones; revisa idioma, filtros y estructura del export"
                )

            # Link creation is atomic and refuses to replace an existing file.
            try:
                os.link(staged_output, output_path)
            except FileExistsError as exc:
                raise OasstImportError("la ruta de salida ya existe; no se sobrescribe") from exc
            except OSError as exc:
                raise OasstImportError(f"no se pudo publicar el archivo de salida: {exc}") from exc

    return {
        "schema_version": "orion-oasst-adapter-1",
        "tool_version": TOOL_VERSION,
        "dataset_id": DATASET_ID,
        "source_id": source["id"],
        "source_revision": PINNED_REVISION,
        "declared_license": source["declared_license"],
        "rights_review_status": source["rights_review"]["status"],
        "reviewed_by": source["rights_review"]["reviewed_by"],
        "reviewed_at": source["rights_review"]["reviewed_at"],
        "input_file": input_path.name,
        "input_file_size": source_file_size,
        "input_sha256": input_digest.hexdigest(),
        "output_file": str(output_path),
        "output_records": output_count,
        "output_sha256": output_digest.hexdigest(),
        "source_split": source_split,
        "language": language,
        "source_counts": dict(sorted(counters.items())),
        "rejected_conversations": dict(sorted(rejected_conversations.items())),
        "rejection_samples": rejection_samples,
        "notes": [
            "El adaptador no descarga datos; el operador proporciona un JSONL/JSONL.GZ local del split indicado.",
            "El manifiesto y el auditor ORION siguen siendo la puerta final de admisión antes de entrenar.",
            "La selección rank=0 solo escoge respuestas mejor clasificadas según el campo rank del dataset.",
            "Se excluyen mensajes con labels.pii.value positivo y también los que no tengan una señal PII válida y contada.",
            "La señal PII agregada no garantiza ausencia de datos personales; una revisión manual independiente sigue siendo obligatoria.",
            "La aprobación de derechos es una revisión humana registrada, no una validación legal automática.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orion-oasst-adapter",
        description="Convierte un export local de OASST1 a conversaciones SFT ORION, bajo revisión de derechos aprobada.",
    )
    parser.add_argument("--registry", type=Path, required=True, help="source-registry.json con revisión humana aprobada")
    parser.add_argument("--input", type=Path, required=True, help="export flat-messages JSONL/JSONL.GZ del split")
    parser.add_argument("--output", type=Path, required=True, help="SFT JSONL de salida; no sobrescribe")
    parser.add_argument("--source-revision", required=True, help="SHA del repositorio OASST1 usado al exportar")
    parser.add_argument("--source-split", choices=("train", "validation"), required=True)
    parser.add_argument("--language", choices=("es", "en"), default="es")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = convert_oasst_messages(
            registry_path=args.registry,
            input_path=args.input,
            output_path=args.output,
            confirmed_revision=args.source_revision,
            source_split=args.source_split,
            language=args.language,
        )
    except (OasstImportError, OSError, sqlite3.Error) as exc:
        print(f"orion-oasst-adapter: {exc}", file=sys.stderr)
        return 2
    print(_canonical_json(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
