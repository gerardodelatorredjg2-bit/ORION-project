"""Lector incremental y validador seguro de secuencias ORSQ v1."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Iterator

ORSQ_MAGIC = b"ORSQ"
ORSQ_VERSION = 1
ORSQ_HEADER = struct.Struct("<4sHHIIQQ32s")
ORSQ_RECORD_HEADER = struct.Struct("<II")
ORSQ_HEADER_BYTES = ORSQ_HEADER.size
DEFAULT_MAX_SEQUENCE_LENGTH = 16_384
MAX_SEQUENCE_LENGTH_LIMIT = 1_048_576
COPY_CHUNK_BYTES = 64 * 1024


class OrsqError(ValueError):
    """Contenedor ORSQ inválido, truncado o fuera de límites."""


@dataclass(frozen=True)
class OrsqHeader:
    """Metadatos validados del encabezado ORSQ v1."""

    vocabulary_size: int
    sequence_count: int
    total_tokens: int
    body_sha256: str
    file_bytes: int
    version: int = ORSQ_VERSION


class OrsqReader:
    """Valida ORSQ por streaming y permite iterar registros uno por uno.

    La validación inicial recorre el payload con buffers limitados. La iteración
    vuelve a calcular el digest para detectar modificaciones posteriores al
    momento de apertura. No conserva todo el dataset en memoria.
    """

    def __init__(self, path: Path, header: OrsqHeader, max_sequence_length: int) -> None:
        self.path = path
        self.header = header
        self.max_sequence_length = max_sequence_length

    @classmethod
    def open(
        cls,
        path: Path,
        *,
        max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    ) -> "OrsqReader":
        source = Path(path)
        if source.is_symlink() or not source.is_file():
            raise OrsqError("ORSQ debe ser un archivo regular y no un enlace simbólico")
        if (
            isinstance(max_sequence_length, bool)
            or not isinstance(max_sequence_length, int)
            or not 2 <= max_sequence_length <= MAX_SEQUENCE_LENGTH_LIMIT
        ):
            raise OrsqError(
                "max_sequence_length debe estar entre 2 y "
                f"{MAX_SEQUENCE_LENGTH_LIMIT}"
            )

        try:
            file_bytes = source.stat().st_size
            if file_bytes < ORSQ_HEADER_BYTES:
                raise OrsqError("archivo ORSQ truncado antes del encabezado")
            with source.open("rb") as handle:
                raw_header = handle.read(ORSQ_HEADER_BYTES)
        except OSError as exc:
            raise OrsqError(f"no se pudo inspeccionar ORSQ: {exc}") from exc

        if len(raw_header) != ORSQ_HEADER_BYTES:
            raise OrsqError("encabezado ORSQ incompleto")
        magic, version, flags, header_len, vocab_size, seq_count, total_tokens, body_sha = (
            ORSQ_HEADER.unpack(raw_header)
        )
        if magic != ORSQ_MAGIC:
            raise OrsqError("magic ORSQ incorrecto")
        if version != ORSQ_VERSION:
            raise OrsqError("versión ORSQ no soportada")
        if flags != 0 or header_len != ORSQ_HEADER_BYTES:
            raise OrsqError("flags o tamaño de encabezado ORSQ no admitidos")
        if vocab_size <= 0 or seq_count <= 0 or total_tokens <= 0:
            raise OrsqError("vocabulario, secuencias y tokens deben ser positivos")
        if body_sha == b"\0" * 32:
            raise OrsqError("body_sha256 no puede ser cero")

        header = OrsqHeader(
            vocabulary_size=vocab_size,
            sequence_count=seq_count,
            total_tokens=total_tokens,
            body_sha256=body_sha.hex(),
            file_bytes=file_bytes,
        )
        reader = cls(source, header, max_sequence_length)
        reader._scan_and_verify()
        return reader

    @staticmethod
    def _read_exact(handle, size: int, *, label: str) -> bytes:
        chunks: list[bytes] = []
        remaining = size
        while remaining:
            chunk = handle.read(min(remaining, COPY_CHUNK_BYTES))
            if not chunk:
                raise OrsqError(f"ORSQ truncado al leer {label}")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _iter_checked_records(self) -> Iterator[tuple[list[int], list[bool]]]:
        digest = hashlib.sha256()
        seen_tokens = 0
        try:
            with self.path.open("rb") as handle:
                raw_header = self._read_exact(
                    handle,
                    ORSQ_HEADER_BYTES,
                    label="encabezado",
                )
                parsed = ORSQ_HEADER.unpack(raw_header)
                if (
                    parsed[0] != ORSQ_MAGIC
                    or parsed[1] != ORSQ_VERSION
                    or parsed[2] != 0
                    or parsed[3] != ORSQ_HEADER_BYTES
                    or parsed[4] != self.header.vocabulary_size
                    or parsed[5] != self.header.sequence_count
                    or parsed[6] != self.header.total_tokens
                    or parsed[7].hex() != self.header.body_sha256
                ):
                    raise OrsqError("el encabezado ORSQ cambió después de validarse")

                for record_index in range(self.header.sequence_count):
                    record_header = self._read_exact(
                        handle,
                        ORSQ_RECORD_HEADER.size,
                        label=f"registro {record_index}",
                    )
                    digest.update(record_header)
                    token_count, mask_length = ORSQ_RECORD_HEADER.unpack(record_header)
                    if token_count < 2 or token_count > self.max_sequence_length:
                        raise OrsqError(
                            f"registro {record_index}: token_count fuera de límites"
                        )
                    expected_mask_length = (token_count + 7) // 8
                    if mask_length != expected_mask_length:
                        raise OrsqError(
                            f"registro {record_index}: longitud de loss mask incorrecta"
                        )

                    ids_bytes_length = token_count * 4
                    ids_bytes = self._read_exact(
                        handle,
                        ids_bytes_length,
                        label=f"IDs del registro {record_index}",
                    )
                    digest.update(ids_bytes)
                    token_ids = list(
                        struct.unpack(f"<{token_count}I", ids_bytes)
                    )
                    if any(token_id >= self.header.vocabulary_size for token_id in token_ids):
                        raise OrsqError(
                            f"registro {record_index}: token ID fuera del vocabulario"
                        )

                    mask_bytes = self._read_exact(
                        handle,
                        mask_length,
                        label=f"loss mask del registro {record_index}",
                    )
                    digest.update(mask_bytes)
                    remainder = token_count % 8
                    if remainder:
                        valid_bits = (1 << remainder) - 1
                        if mask_bytes[-1] & ~valid_bits:
                            raise OrsqError(
                                f"registro {record_index}: bits de padding de la máscara no son cero"
                            )
                    loss_mask = [
                        bool(mask_bytes[index // 8] & (1 << (index % 8)))
                        for index in range(token_count)
                    ]
                    if not any(loss_mask[1:]):
                        raise OrsqError(
                            f"registro {record_index}: no contiene ningún objetivo supervisado"
                        )
                    seen_tokens += token_count
                    yield token_ids, loss_mask

                if handle.read(1):
                    raise OrsqError("ORSQ contiene datos extra tras el último registro")
        except OSError as exc:
            raise OrsqError(f"no se pudo leer ORSQ: {exc}") from exc

        if seen_tokens != self.header.total_tokens:
            raise OrsqError("total_tokens del encabezado no coincide con los registros")
        if digest.hexdigest() != self.header.body_sha256:
            raise OrsqError("SHA-256 del cuerpo ORSQ no coincide")

    def _scan_and_verify(self) -> None:
        for _record in self._iter_checked_records():
            pass

    def iter_sequences(
        self,
        *,
        start_index: int = 0,
    ) -> Iterator[tuple[list[int], list[bool]]]:
        """Itera desde un índice lógico sin omitir la verificación SHA-256 completa."""
        if (
            isinstance(start_index, bool)
            or not isinstance(start_index, int)
            or not 0 <= start_index <= self.header.sequence_count
        ):
            raise OrsqError("start_index fuera del rango de secuencias ORSQ")
        for index, record in enumerate(self._iter_checked_records()):
            if index >= start_index:
                yield record

    def sequences_at(
        self,
        indices: list[int],
    ) -> dict[int, tuple[list[int], list[bool]]]:
        """Recupera registros concretos en una pasada y verifica todo el ORSQ."""
        if len(indices) != len(set(indices)):
            raise OrsqError("índices de recuperación ORSQ duplicados")
        if any(
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < self.header.sequence_count
            for index in indices
        ):
            raise OrsqError("índice de recuperación ORSQ fuera de rango")
        wanted = set(indices)
        recovered: dict[int, tuple[list[int], list[bool]]] = {}
        for index, record in enumerate(self.iter_sequences()):
            if index in wanted:
                recovered[index] = record
        if set(recovered) != wanted:
            raise OrsqError("no se pudieron recuperar todos los registros ORSQ")
        return recovered

    def summary(self) -> dict[str, int | str]:
        return {
            "format": "ORSQ v1",
            "vocabulary_size": self.header.vocabulary_size,
            "sequence_count": self.header.sequence_count,
            "total_tokens": self.header.total_tokens,
            "body_sha256": self.header.body_sha256,
            "file_bytes": self.header.file_bytes,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orion-orsq-inspect",
        description="Valida un dataset ORSQ v1 sin cargarlo completo en memoria.",
    )
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument(
        "--max-sequence-length",
        type=int,
        default=DEFAULT_MAX_SEQUENCE_LENGTH,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        reader = OrsqReader.open(
            args.file,
            max_sequence_length=args.max_sequence_length,
        )
        # Iterate again so the CLI also verifies the file remained unchanged.
        count = sum(1 for _ in reader.iter_sequences())
        result = reader.summary()
        result["records_read"] = count
    except (OrsqError, OSError) as exc:
        print(f"orion-orsq-inspect: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
