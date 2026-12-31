from __future__ import annotations

import hashlib
from pathlib import Path
import struct
import tempfile
import unittest

from orion_training.orsq import (
    DEFAULT_MAX_SEQUENCE_LENGTH,
    MAX_SEQUENCE_LENGTH_LIMIT,
    ORSQ_HEADER,
    ORSQ_RECORD_HEADER,
    OrsqError,
    OrsqReader,
)


def make_orsq(
    path: Path,
    sequences: list[tuple[list[int], list[bool]]],
    *,
    vocabulary_size: int = 16,
) -> None:
    body = bytearray()
    total_tokens = 0
    for token_ids, loss_mask in sequences:
        if len(token_ids) != len(loss_mask):
            raise ValueError("test fixture masks mismatch")
        mask_bytes = bytearray((len(token_ids) + 7) // 8)
        for index, enabled in enumerate(loss_mask):
            if enabled:
                mask_bytes[index // 8] |= 1 << (index % 8)
        body.extend(ORSQ_RECORD_HEADER.pack(len(token_ids), len(mask_bytes)))
        body.extend(struct.pack(f"<{len(token_ids)}I", *token_ids))
        body.extend(mask_bytes)
        total_tokens += len(token_ids)
    header = ORSQ_HEADER.pack(
        b"ORSQ",
        1,
        0,
        ORSQ_HEADER.size,
        vocabulary_size,
        len(sequences),
        total_tokens,
        hashlib.sha256(body).digest(),
    )
    path.write_bytes(header + body)


class OrsqReaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.path = self.root / "sample.orsq"
        self.sequences = [
            ([1, 2, 3], [False, True, True]),
            ([4, 5], [False, True]),
        ]
        make_orsq(self.path, self.sequences)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_reads_valid_sequences_and_checks_body_digest(self) -> None:
        reader = OrsqReader.open(self.path, max_sequence_length=8)
        self.assertEqual(reader.header.sequence_count, 2)
        self.assertEqual(reader.header.total_tokens, 5)
        self.assertEqual(reader.header.vocabulary_size, 16)
        self.assertEqual(
            list(reader.iter_sequences()),
            self.sequences,
        )

    def test_rejects_wrong_magic_version_and_header_flags(self) -> None:
        raw = bytearray(self.path.read_bytes())
        raw[0:4] = b"NOPE"
        self.path.write_bytes(raw)
        with self.assertRaisesRegex(OrsqError, "magic"):
            OrsqReader.open(self.path)

        make_orsq(self.path, self.sequences)
        raw = bytearray(self.path.read_bytes())
        raw[4:6] = struct.pack("<H", 9)
        self.path.write_bytes(raw)
        with self.assertRaisesRegex(OrsqError, "versión"):
            OrsqReader.open(self.path)

        make_orsq(self.path, self.sequences)
        raw = bytearray(self.path.read_bytes())
        raw[6:8] = struct.pack("<H", 1)
        self.path.write_bytes(raw)
        with self.assertRaisesRegex(OrsqError, "flags"):
            OrsqReader.open(self.path)

    def test_rejects_checksum_mismatch_and_trailing_data(self) -> None:
        raw = bytearray(self.path.read_bytes())
        raw[-1] ^= 0x01
        self.path.write_bytes(raw)
        with self.assertRaisesRegex(OrsqError, "SHA-256"):
            OrsqReader.open(self.path)

        make_orsq(self.path, self.sequences)
        with self.path.open("ab") as handle:
            handle.write(b"extra")
        with self.assertRaisesRegex(OrsqError, "datos extra"):
            OrsqReader.open(self.path)

    def test_rejects_truncated_header_and_record(self) -> None:
        self.path.write_bytes(b"ORSQ")
        with self.assertRaisesRegex(OrsqError, "truncado"):
            OrsqReader.open(self.path)

        body = ORSQ_RECORD_HEADER.pack(3, 1) + struct.pack("<3I", 1, 2, 3)
        header = ORSQ_HEADER.pack(
            b"ORSQ",
            1,
            0,
            ORSQ_HEADER.size,
            16,
            1,
            3,
            hashlib.sha256(body).digest(),
        )
        self.path.write_bytes(header + body)
        with self.assertRaisesRegex(OrsqError, "truncado"):
            OrsqReader.open(self.path)

    def test_rejects_token_ids_outside_vocabulary(self) -> None:
        make_orsq(self.path, [([1, 2, 16], [False, True, True])], vocabulary_size=16)
        with self.assertRaisesRegex(OrsqError, "fuera del vocabulario"):
            OrsqReader.open(self.path)

    def test_rejects_bad_mask_length_and_nonzero_padding_bits(self) -> None:
        body = ORSQ_RECORD_HEADER.pack(3, 2) + struct.pack("<3I", 1, 2, 3) + b"\x02\x00"
        header = ORSQ_HEADER.pack(
            b"ORSQ",
            1,
            0,
            ORSQ_HEADER.size,
            16,
            1,
            3,
            hashlib.sha256(body).digest(),
        )
        self.path.write_bytes(header + body)
        with self.assertRaisesRegex(OrsqError, "longitud de loss mask"):
            OrsqReader.open(self.path)

        body = ORSQ_RECORD_HEADER.pack(3, 1) + struct.pack("<3I", 1, 2, 3) + b"\x0a"
        header = ORSQ_HEADER.pack(
            b"ORSQ",
            1,
            0,
            ORSQ_HEADER.size,
            16,
            1,
            3,
            hashlib.sha256(body).digest(),
        )
        self.path.write_bytes(header + body)
        with self.assertRaisesRegex(OrsqError, "padding"):
            OrsqReader.open(self.path)

    def test_rejects_sequences_above_configured_context_limit(self) -> None:
        make_orsq(self.path, [([1, 2, 3], [False, True, True])])
        with self.assertRaisesRegex(OrsqError, "fuera de límites"):
            OrsqReader.open(self.path, max_sequence_length=2)

    def test_detects_file_mutation_after_open_when_iterating(self) -> None:
        reader = OrsqReader.open(self.path, max_sequence_length=8)
        raw = bytearray(self.path.read_bytes())
        raw[ORSQ_HEADER.size + ORSQ_RECORD_HEADER.size] = 7
        self.path.write_bytes(raw)
        iterator = reader.iter_sequences()
        next(iterator)
        with self.assertRaisesRegex(OrsqError, "SHA-256"):
            list(iterator)

    def test_default_sequence_limit_is_bounded(self) -> None:
        self.assertEqual(DEFAULT_MAX_SEQUENCE_LENGTH, 16_384)
        self.assertGreaterEqual(DEFAULT_MAX_SEQUENCE_LENGTH, 2)

    def test_rejects_sequence_with_no_supervised_target(self) -> None:
        make_orsq(self.path, [([1, 2, 3], [False, False, False])])
        with self.assertRaisesRegex(OrsqError, "ningún objetivo"):
            OrsqReader.open(self.path)

    def test_rejects_absolute_sequence_length_limit(self) -> None:
        with self.assertRaisesRegex(OrsqError, "1.048.576"):
            OrsqReader.open(
                self.path,
                max_sequence_length=MAX_SEQUENCE_LENGTH_LIMIT + 1,
            )

    def test_rejects_configured_length_above_absolute_memory_limit(self) -> None:
        with self.assertRaisesRegex(OrsqError, str(MAX_SEQUENCE_LENGTH_LIMIT)):
            OrsqReader.open(
                self.path,
                max_sequence_length=MAX_SEQUENCE_LENGTH_LIMIT + 1,
            )


if __name__ == "__main__":
    unittest.main()
