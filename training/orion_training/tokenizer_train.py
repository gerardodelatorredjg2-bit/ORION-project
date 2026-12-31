"""Entrena el tokenizer ORION desde train.jsonl auditado y aprobado, sin red."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterator

TOOL_VERSION = "0.1.0"
AUDIT_SCHEMA = "orion-corpus-audit-1"
CORPUS_SCHEMA = "orion-corpus-manifest-1"
ARTIFACT_SCHEMA = "orion-tokenizer-artifact-1"
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_JSONL_LINE_BYTES = 8 * 1024 * 1024
MAX_DOCUMENT_CHARS = 1_000_000
HF_BYTELEVEL_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
SPECIAL_TOKENS = (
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


class TokenizerTrainingError(ValueError):
    """Fuente, configuración o artefactos no válidos para entrenar el tokenizer."""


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
        raise TokenizerTrainingError(f"{label} supera 16 MiB")
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise TokenizerTrainingError(f"{label} no contiene JSON UTF-8 válido: {exc}") from exc


def _require_object(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TokenizerTrainingError(f"{label} debe ser un objeto JSON")
    return value


def _require_text(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TokenizerTrainingError(f"{label} debe ser texto no vacío")
    return value.strip()


def _positive_count(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise TokenizerTrainingError(f"{label} debe ser un entero positivo")
    return value


def _sha256_file(path: Path, *, label: str) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise TokenizerTrainingError(f"no se pudo leer {label}: {exc}") from exc
    return digest.hexdigest()


def _approved_source_ids(
    corpus: dict[str, Any], audit: dict[str, Any]
) -> tuple[set[str], dict[str, int]]:
    manifest_sources = corpus.get("sources")
    audit_sources = audit.get("sources")
    records_by_source = _require_object(
        audit.get("records_by_source"), label="audit.records_by_source"
    )
    if not isinstance(manifest_sources, list) or not isinstance(audit_sources, list):
        raise TokenizerTrainingError("el manifiesto y la auditoría deben listar sus fuentes")

    manifest_status: dict[str, str] = {}
    for index, raw_source in enumerate(manifest_sources):
        source = _require_object(raw_source, label=f"corpus.sources[{index}]")
        source_id = _require_text(source.get("id"), label=f"corpus.sources[{index}].id")
        if source_id in manifest_status:
            raise TokenizerTrainingError(f"source_id duplicado en corpus manifest: {source_id}")
        rights = _require_object(
            source.get("rights_review"),
            label=f"corpus.sources[{index}].rights_review",
        )
        manifest_status[source_id] = _require_text(
            rights.get("status"),
            label=f"corpus.sources[{index}].rights_review.status",
        )

    audit_status: dict[str, str] = {}
    for index, raw_source in enumerate(audit_sources):
        source = _require_object(raw_source, label=f"audit.sources[{index}]")
        source_id = _require_text(source.get("id"), label=f"audit.sources[{index}].id")
        if source_id in audit_status:
            raise TokenizerTrainingError(f"source_id duplicado en audit report: {source_id}")
        audit_status[source_id] = _require_text(
            source.get("rights_review_status"),
            label=f"audit.sources[{index}].rights_review_status",
        )

    source_totals: dict[str, int] = {}
    for source_id, raw_count in records_by_source.items():
        count = _positive_count(raw_count, label=f"audit.records_by_source.{source_id}")
        if source_id not in manifest_status or source_id not in audit_status:
            raise TokenizerTrainingError(
                f"la auditoría usa una fuente ausente del manifiesto: {source_id}"
            )
        if manifest_status[source_id] != "approved" or audit_status[source_id] != "approved":
            raise TokenizerTrainingError(
                f"la fuente {source_id} no tiene aprobación humana registrada"
            )
        source_totals[source_id] = count

    accepted_records = _positive_count(
        audit.get("accepted_records"), label="audit.accepted_records"
    )
    if sum(source_totals.values()) != accepted_records:
        raise TokenizerTrainingError(
            "audit.records_by_source no coincide con audit.accepted_records"
        )
    if not source_totals:
        raise TokenizerTrainingError("no hay fuentes aprobadas con registros aceptados")
    return set(source_totals), source_totals


def _extract_document(record: dict[str, Any], *, line_number: int) -> str:
    has_text = isinstance(record.get("text"), str)
    has_messages = isinstance(record.get("messages"), list)
    if has_text == has_messages:
        raise TokenizerTrainingError(
            f"train.jsonl línea {line_number}: se requiere exactamente text o messages"
        )

    if has_text:
        document = record["text"]
    else:
        messages = record["messages"]
        if not messages:
            raise TokenizerTrainingError(
                f"train.jsonl línea {line_number}: messages está vacío"
            )
        chunks: list[str] = []
        for index, raw_message in enumerate(messages):
            message = _require_object(
                raw_message,
                label=f"train.jsonl línea {line_number}.messages[{index}]",
            )
            _require_text(message.get("role"), label="message.role")
            content = message.get("content")
            if not isinstance(content, str):
                raise TokenizerTrainingError(
                    f"train.jsonl línea {line_number}: message.content debe ser texto"
                )
            chunks.append(content)
        document = "\n".join(chunks)

    if not isinstance(document, str) or not document.strip():
        raise TokenizerTrainingError(
            f"train.jsonl línea {line_number}: documento vacío"
        )
    if len(document) > MAX_DOCUMENT_CHARS:
        raise TokenizerTrainingError(
            f"train.jsonl línea {line_number}: documento supera 1.000.000 caracteres"
        )
    if "\x00" in document:
        raise TokenizerTrainingError(
            f"train.jsonl línea {line_number}: documento contiene NUL"
        )
    for special in SPECIAL_TOKENS:
        if special in document:
            raise TokenizerTrainingError(
                f"train.jsonl línea {line_number}: contiene el token de control literal "
                f"{special}; escápalo antes de entrenar el tokenizer"
            )
    return document


def _validate_train_split(
    train_path: Path,
    *,
    expected_sha256: str,
    expected_records: int,
    approved_source_ids: set[str],
    audit_source_totals: dict[str, int],
) -> dict[str, Any]:
    digest = hashlib.sha256()
    count = 0
    source_counts: dict[str, int] = {}
    try:
        with train_path.open("rb") as handle:
            for line_number, raw in enumerate(handle, start=1):
                digest.update(raw)
                if len(raw) > MAX_JSONL_LINE_BYTES:
                    raise TokenizerTrainingError(
                        f"train.jsonl línea {line_number} supera 8 MiB"
                    )
                if not raw.strip():
                    raise TokenizerTrainingError(
                        f"train.jsonl contiene una línea vacía en {line_number}"
                    )
                record = _require_object(
                    _parse_json(raw, label=f"train.jsonl línea {line_number}"),
                    label=f"train.jsonl línea {line_number}",
                )
                _require_text(record.get("id"), label=f"train.jsonl línea {line_number}.id")
                if record.get("split") != "train":
                    raise TokenizerTrainingError(
                        f"train.jsonl línea {line_number}: split debe ser train"
                    )
                source_id = _require_text(
                    record.get("source_id"),
                    label=f"train.jsonl línea {line_number}.source_id",
                )
                if source_id not in approved_source_ids:
                    raise TokenizerTrainingError(
                        f"train.jsonl línea {line_number}: fuente sin aprobación: {source_id}"
                    )
                _extract_document(record, line_number=line_number)
                source_counts[source_id] = source_counts.get(source_id, 0) + 1
                count += 1
    except OSError as exc:
        raise TokenizerTrainingError(f"no se pudo leer train.jsonl: {exc}") from exc

    actual_sha = digest.hexdigest()
    if actual_sha != expected_sha256:
        raise TokenizerTrainingError(
            "SHA-256 de train.jsonl no coincide con la auditoría; no se entrena"
        )
    if count != expected_records:
        raise TokenizerTrainingError(
            f"train.jsonl tiene {count} registros; la auditoría declara {expected_records}"
        )
    for source_id, source_count in source_counts.items():
        if source_count > audit_source_totals[source_id]:
            raise TokenizerTrainingError(
                f"train.jsonl supera el total auditado para la fuente {source_id}"
            )
    return {
        "train_sha256": actual_sha,
        "train_records": count,
        "train_source_counts": dict(sorted(source_counts.items())),
    }


def _load_and_verify_inputs(
    *,
    train_jsonl: Path,
    corpus_manifest_path: Path,
    audit_report_path: Path,
) -> dict[str, Any]:
    for path, label in (
        (train_jsonl, "train.jsonl"),
        (corpus_manifest_path, "corpus manifest"),
        (audit_report_path, "audit report"),
    ):
        if path.is_symlink() or not path.is_file():
            raise TokenizerTrainingError(
                f"{label} debe ser un archivo regular y no un enlace simbólico"
            )

    try:
        if corpus_manifest_path.stat().st_size > MAX_JSON_BYTES:
            raise TokenizerTrainingError("corpus manifest supera 16 MiB")
        if audit_report_path.stat().st_size > MAX_JSON_BYTES:
            raise TokenizerTrainingError("audit report supera 16 MiB")
        manifest_raw = corpus_manifest_path.read_bytes()
        audit_raw = audit_report_path.read_bytes()
    except OSError as exc:
        raise TokenizerTrainingError(f"no se pudieron leer manifiestos: {exc}") from exc

    corpus = _require_object(
        _parse_json(manifest_raw, label="corpus manifest"),
        label="corpus manifest",
    )
    audit = _require_object(
        _parse_json(audit_raw, label="audit report"),
        label="audit report",
    )
    if corpus.get("schema_version") != CORPUS_SCHEMA:
        raise TokenizerTrainingError(f"corpus.schema_version debe ser {CORPUS_SCHEMA!r}")
    if audit.get("schema_version") != AUDIT_SCHEMA:
        raise TokenizerTrainingError(f"audit.schema_version debe ser {AUDIT_SCHEMA!r}")
    if audit.get("status") != "ready":
        raise TokenizerTrainingError(
            f"corpus audit no está ready: {audit.get('status')!r}"
        )

    corpus_id = _require_text(corpus.get("corpus_id"), label="corpus.corpus_id")
    if audit.get("corpus_id") != corpus_id:
        raise TokenizerTrainingError("audit.corpus_id no coincide con corpus manifest")
    manifest_sha256 = hashlib.sha256(manifest_raw).hexdigest()
    if audit.get("manifest_sha256") != manifest_sha256:
        raise TokenizerTrainingError(
            "SHA-256 del corpus manifest no coincide con la auditoría"
        )

    outputs = _require_object(audit.get("outputs"), label="audit.outputs")
    train_output = _require_object(
        outputs.get("train.jsonl"), label="audit.outputs.train.jsonl"
    )
    expected_sha = train_output.get("sha256")
    if (
        not isinstance(expected_sha, str)
        or len(expected_sha) != 64
        or any(character not in "0123456789abcdef" for character in expected_sha)
    ):
        raise TokenizerTrainingError("audit.outputs.train.jsonl.sha256 no es válido")

    records_by_split = _require_object(
        audit.get("records_by_split"), label="audit.records_by_split"
    )
    train_records = _positive_count(
        records_by_split.get("train"),
        label="audit.records_by_split.train",
    )
    if train_output.get("records") != train_records:
        raise TokenizerTrainingError(
            "audit.outputs.train.jsonl.records no coincide con records_by_split.train"
        )

    approved_source_ids, source_totals = _approved_source_ids(corpus, audit)
    split_info = _validate_train_split(
        train_jsonl,
        expected_sha256=expected_sha,
        expected_records=train_records,
        approved_source_ids=approved_source_ids,
        audit_source_totals=source_totals,
    )
    return {
        "corpus_id": corpus_id,
        "corpus_manifest_sha256": manifest_sha256,
        "audit_report_sha256": hashlib.sha256(audit_raw).hexdigest(),
        "approved_source_ids": sorted(approved_source_ids),
        **split_info,
    }


def _iter_train_documents(
    train_path: Path,
    *,
    expected_sha256: str,
    expected_records: int,
    approved_source_ids: set[str],
) -> Iterator[str]:
    digest = hashlib.sha256()
    count = 0
    try:
        with train_path.open("rb") as handle:
            for line_number, raw in enumerate(handle, start=1):
                digest.update(raw)
                if len(raw) > MAX_JSONL_LINE_BYTES:
                    raise TokenizerTrainingError(
                        f"train.jsonl línea {line_number} supera 8 MiB durante lectura"
                    )
                record = _require_object(
                    _parse_json(raw, label=f"train.jsonl línea {line_number}"),
                    label=f"train.jsonl línea {line_number}",
                )
                if record.get("split") != "train":
                    raise TokenizerTrainingError(
                        f"train.jsonl línea {line_number}: split cambió durante entrenamiento"
                    )
                source_id = _require_text(
                    record.get("source_id"),
                    label=f"train.jsonl línea {line_number}.source_id",
                )
                if source_id not in approved_source_ids:
                    raise TokenizerTrainingError(
                        f"train.jsonl línea {line_number}: fuente no aprobada"
                    )
                document = _extract_document(record, line_number=line_number)
                count += 1
                yield document
    except OSError as exc:
        raise TokenizerTrainingError(f"no se pudo reabrir train.jsonl: {exc}") from exc

    if digest.hexdigest() != expected_sha256 or count != expected_records:
        raise TokenizerTrainingError(
            "train.jsonl cambió durante el entrenamiento del tokenizer"
        )


def _build_tokenizer(train_jsonl: Path, *, info: dict[str, Any], vocab_size: int, min_frequency: int) -> tuple[Any, str]:
    try:
        from tokenizers import (
            AddedToken,
            Regex,
            Tokenizer,
            decoders,
            models,
            normalizers,
            pre_tokenizers,
            processors,
            trainers,
            __version__ as tokenizers_version,
        )
    except ImportError as exc:
        raise TokenizerTrainingError(
            "falta la dependencia tokenizers; instala training/requirements-tokenizer.txt"
        ) from exc

    if vocab_size < 256 + len(SPECIAL_TOKENS) + 1 or vocab_size > 65_536:
        raise TokenizerTrainingError("vocab_size debe estar entre 270 y 65.536")
    if isinstance(min_frequency, bool) or not isinstance(min_frequency, int) or min_frequency < 1:
        raise TokenizerTrainingError("min_frequency debe ser un entero positivo")

    tokenizer = Tokenizer(
        models.BPE(
            dropout=None,
            unk_token=None,
            continuing_subword_prefix="",
            end_of_word_suffix="",
            fuse_unk=False,
            byte_fallback=False,
        )
    )
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(HF_BYTELEVEL_REGEX), behavior="isolated"),
            pre_tokenizers.ByteLevel(
                add_prefix_space=False,
                use_regex=False,
            ),
        ]
    )
    tokenizer.post_processor = processors.ByteLevel(
        trim_offsets=False,
        add_prefix_space=False,
    )
    tokenizer.decoder = decoders.ByteLevel()

    base_vocab_size = vocab_size - len(SPECIAL_TOKENS)
    trainer = trainers.BpeTrainer(
        vocab_size=base_vocab_size,
        min_frequency=min_frequency,
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
        show_progress=False,
    )
    tokenizer.train_from_iterator(
        _iter_train_documents(
            train_jsonl,
            expected_sha256=info["train_sha256"],
            expected_records=info["train_records"],
            approved_source_ids=set(info["approved_source_ids"]),
        ),
        trainer=trainer,
        length=info["train_records"],
    )
    actual_base_vocab_size = tokenizer.get_vocab_size(with_added_tokens=False)
    if actual_base_vocab_size != base_vocab_size:
        raise TokenizerTrainingError(
            f"el corpus solo produjo {actual_base_vocab_size} tokens BPE base; "
            f"se requieren {base_vocab_size}. No se crean IDs de vocabulario sin entrenar."
        )

    special_added = [
        AddedToken(
            spelling,
            single_word=False,
            lstrip=False,
            rstrip=False,
            normalized=False,
            special=True,
        )
        for spelling in SPECIAL_TOKENS
    ]
    added_count = tokenizer.add_special_tokens(special_added)
    if added_count != len(SPECIAL_TOKENS):
        raise TokenizerTrainingError(
            "no se pudieron añadir los 13 tokens especiales después del vocabulario BPE"
        )
    if tokenizer.get_vocab_size(with_added_tokens=True) != vocab_size:
        raise TokenizerTrainingError("el tokenizer final no tiene el vocabulario exacto")
    return tokenizer, tokenizers_version


def train_tokenizer(
    *,
    train_jsonl: Path,
    corpus_manifest_path: Path,
    audit_report_path: Path,
    output_dir: Path,
    importer_path: Path,
    vocab_size: int = 32_768,
    min_frequency: int = 2,
) -> dict[str, Any]:
    """Entrena ByteLevel BPE con el split train auditado y genera OTK/OTV v2."""
    info = _load_and_verify_inputs(
        train_jsonl=Path(train_jsonl),
        corpus_manifest_path=Path(corpus_manifest_path),
        audit_report_path=Path(audit_report_path),
    )
    importer = Path(importer_path)
    if importer.is_symlink() or not importer.is_file():
        raise TokenizerTrainingError("orion-tokenizer-import debe ser un ejecutable regular")
    destination = Path(output_dir)
    if destination.exists() or destination.is_symlink():
        raise TokenizerTrainingError(
            f"output_dir ya existe; no se sobrescribe: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)

    tokenizer, tokenizers_version = _build_tokenizer(
        Path(train_jsonl),
        info=info,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
    )
    special_ids: dict[str, int] = {}
    for spelling in SPECIAL_TOKENS:
        token_id = tokenizer.token_to_id(spelling)
        if token_id is None:
            raise TokenizerTrainingError(f"no se asignó ID a {spelling}")
        special_ids[spelling] = token_id

    try:
        destination.mkdir(parents=False, exist_ok=False)
        tokenizer_json_path = destination / "tokenizer.json"
        tokenizer_document = json.loads(tokenizer.to_str(pretty=True))
        pretokenizer = tokenizer_document.get("pre_tokenizer")
        if (
            not isinstance(pretokenizer, dict)
            or pretokenizer.get("type") != "Sequence"
            or not isinstance(pretokenizer.get("pretokenizers"), list)
            or len(pretokenizer["pretokenizers"]) != 2
            or pretokenizer["pretokenizers"][0].get("type") != "Split"
            or pretokenizer["pretokenizers"][1].get("type") != "ByteLevel"
        ):
            raise TokenizerTrainingError(
                "la biblioteca produjo un pre-tokenizer distinto del perfil ByteLevel ORION"
            )

        # tokenizers 0.19.1 representa los campos BPE vacíos como null.
        # ORION OTK v2 exige cadenas vacías explícitas: ambas formas describen
        # el mismo comportamiento, pero el formato canónico evita ambigüedad.
        model_config = tokenizer_document.get("model")
        if not isinstance(model_config, dict) or model_config.get("type") != "BPE":
            raise TokenizerTrainingError("el modelo tokenizer.json no es BPE")
        model_config["continuing_subword_prefix"] = ""
        model_config["end_of_word_suffix"] = ""

        # tokenizers 0.19.1 serializa trim_offsets=true en ByteLevel aunque
        # el offset trimming no interviene en la secuencia de IDs. ORION OTK v2
        # fija explícitamente false en PreTokenizer/PostProcessor/Decoder para
        # obtener un JSON canónico compatible con el importador Rust.
        bytelevel_nodes = (
            pretokenizer["pretokenizers"][1],
            tokenizer_document.get("post_processor"),
            tokenizer_document.get("decoder"),
        )
        for index, node in enumerate(bytelevel_nodes):
            if not isinstance(node, dict) or node.get("type") != "ByteLevel":
                raise TokenizerTrainingError(
                    f"nodo ByteLevel ORION no válido en posición {index}"
                )
            node["add_prefix_space"] = False
            node["trim_offsets"] = False
            node["use_regex"] = False

        tokenizer_json = json.dumps(
            tokenizer_document,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        ) + "\n"
        try:
            from tokenizers import Tokenizer
            Tokenizer.from_str(tokenizer_json)
        except Exception as exc:
            raise TokenizerTrainingError(
                f"tokenizer.json normalizado no puede recargarse: {exc}"
            ) from exc
        tokenizer_json_path.write_text(tokenizer_json, encoding="utf-8")

        otk_path = destination / "tokenizer.otk"
        otv_path = destination / "token_vocab.otv"
        command = [
            str(importer),
            "--input",
            str(tokenizer_json_path),
            "--vocab-size",
            str(vocab_size),
            "--out-otk",
            str(otk_path),
            "--out-otv",
            str(otv_path),
            "--bos-id",
            str(special_ids["<|bos|>"]),
            "--eos-id",
            str(special_ids["<|eos|>"]),
            "--pad-id",
            str(special_ids["<|pad|>"]),
        ]
        conversion = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if conversion.returncode != 0:
            try:
                tokenizer_document = json.loads(
                    tokenizer_json_path.read_text(encoding="utf-8")
                )
                pretokenizer_details = json.dumps(
                    {
                        "root_keys": sorted(tokenizer_document),
                        "normalizer": tokenizer_document.get("normalizer"),
                        "pre_tokenizer": tokenizer_document.get("pre_tokenizer"),
                        "post_processor": tokenizer_document.get("post_processor"),
                        "decoder": tokenizer_document.get("decoder"),
                        "model_keys": sorted(tokenizer_document.get("model", {})),
                        "model": {
                            key: tokenizer_document.get("model", {}).get(key)
                            for key in (
                                "type",
                                "dropout",
                                "unk_token",
                                "continuing_subword_prefix",
                                "end_of_word_suffix",
                                "fuse_unk",
                                "byte_fallback",
                            )
                        },
                        "added_tokens_sample": tokenizer_document.get("added_tokens", [])[:1],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            except (OSError, json.JSONDecodeError):
                pretokenizer_details = "<no disponible>"
            raise TokenizerTrainingError(
                "orion-tokenizer-import rechazó el tokenizer.json: "
                + (conversion.stderr.strip() or conversion.stdout.strip())
                + "; pre_tokenizer emitido="
                + pretokenizer_details
            )

        merge_count = vocab_size - 256 - len(SPECIAL_TOKENS)
        artifact_hashes = {
            "tokenizer.json": {
                "sha256": _sha256_file(tokenizer_json_path, label="tokenizer.json"),
                "bytes": tokenizer_json_path.stat().st_size,
            },
            "tokenizer.otk": {
                "sha256": _sha256_file(otk_path, label="tokenizer.otk"),
                "bytes": otk_path.stat().st_size,
            },
            "token_vocab.otv": {
                "sha256": _sha256_file(otv_path, label="token_vocab.otv"),
                "bytes": otv_path.stat().st_size,
            },
        }
        bundle_identity = json.dumps(
            {
                "tokenizer.otk": artifact_hashes["tokenizer.otk"]["sha256"],
                "token_vocab.otv": artifact_hashes["token_vocab.otv"]["sha256"],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        tokenizer_bundle_sha256 = hashlib.sha256(bundle_identity).hexdigest()
        report = {
            "schema_version": ARTIFACT_SCHEMA,
            "tool_version": TOOL_VERSION,
            "tokenizer_id": (
                f"orion-core-bytelevel-bpe-{vocab_size}-{info['train_sha256'][:12]}"
            ),
            "runtime_format": "OTK/OTV v2",
            "algorithm": "ByteLevel BPE",
            "normalizer": "NFC",
            "pretokenizer_regex": HF_BYTELEVEL_REGEX,
            "tokenizers_version": tokenizers_version,
            "vocabulary_size": vocab_size,
            "tokenizer_bundle_sha256": tokenizer_bundle_sha256,
            "base_byte_tokens": 256,
            "merge_count": merge_count,
            "special_token_ids": special_ids,
            "min_frequency": min_frequency,
            "corpus_id": info["corpus_id"],
            "corpus_manifest_sha256": info["corpus_manifest_sha256"],
            "audit_report_sha256": info["audit_report_sha256"],
            "train_split_sha256": info["train_sha256"],
            "train_records": info["train_records"],
            "train_source_counts": info["train_source_counts"],
            "approved_source_ids": info["approved_source_ids"],
            "artifacts": artifact_hashes,
            "notes": [
                "Solo se entrena con train.jsonl; validation y test no se leen.",
                "Todas las fuentes usadas deben tener rights_review.status=approved.",
                "Los tokens especiales se agregan después de aprender merges para reservar IDs finales.",
                "Los IDs ORION se validan mediante orion-tokenizer-import antes de publicar.",
                "Este artefacto no implica que el modelo de lenguaje haya sido entrenado.",
            ],
        }
        manifest_path = destination / "tokenizer-manifest.json"
        manifest_path.write_text(
            json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        return report
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orion-tokenizer-train",
        description="Entrena ByteLevel BPE desde train.jsonl auditado y exporta OTK/OTV v2.",
    )
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--importer", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=32_768)
    parser.add_argument("--min-frequency", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = train_tokenizer(
            train_jsonl=args.train_jsonl,
            corpus_manifest_path=args.corpus_manifest,
            audit_report_path=args.audit_report,
            output_dir=args.output_dir,
            importer_path=args.importer,
            vocab_size=args.vocab_size,
            min_frequency=args.min_frequency,
        )
    except (TokenizerTrainingError, OSError, subprocess.SubprocessError) as exc:
        print(f"orion-tokenizer-train: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"orion-tokenizer-train: error interno de tokenizers: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
