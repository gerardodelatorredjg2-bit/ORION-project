from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

from orion_training.sequence_data import (
    MAX_TEXT_CHARS,
    _chunk_token_sequence,
    ORSQ_HEADER,
    ORSQ_RECORD_HEADER,
    SequenceDataError,
    prepare_sequence_data,
)
from orion_training.tokenizer_train import train_tokenizer


class SequenceDataPreparationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data_dir = self.root / "audited"
        self.data_dir.mkdir()
        self.train_path = self.data_dir / "train.jsonl"
        self.validation_path = self.data_dir / "validation.jsonl"
        self.test_path = self.data_dir / "test.jsonl"
        self.manifest_path = self.root / "corpus-manifest.json"
        self.audit_path = self.data_dir / "audit-report.json"
        self.run_path = self.root / "run.json"
        self.tokenizer_dir = self.root / "tokenizer-artifact"
        self.output_dir = self.root / "sequence-dataset"
        self.importer = Path(
            os.environ.get("ORION_TOKENIZER_IMPORT", "target/debug/orion-tokenizer-import")
        )

        body = (
            "La inteligencia artificial debe responder con claridad y precisión. "
            "ORION aprende español, ciencia, historia, matemáticas y programación. "
        ) * 60
        self.train_records = [
            {
                "id": "train-sft-001",
                "source_id": "fixture-source",
                "language": "es",
                "split": "train",
                "kind": "sft",
                "messages": [
                    {"role": "user", "content": "¿Cuál es la capital de México?"},
                    {"role": "assistant", "content": "La respuesta de ORION. " + body},
                ],
            }
        ]
        self.validation_records = [
            {
                "id": "validation-sft-001",
                "source_id": "fixture-source",
                "language": "es",
                "split": "validation",
                "kind": "sft",
                "messages": [
                    {"role": "user", "content": "¿Cuánto es dos más dos?"},
                    {"role": "assistant", "content": "Cuatro."},
                ],
            }
        ]
        self.test_records = [
            {
                "id": "sealed-test-001",
                "source_id": "fixture-source",
                "language": "es",
                "split": "test",
                "kind": "sft",
                "messages": [
                    {"role": "user", "content": "No se debe abrir test."},
                    {"role": "assistant", "content": "Fixture sellado."},
                ],
            }
        ]
        self._write_inputs()
        self._train_tokenizer()
        self._write_run_manifest()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @staticmethod
    def _jsonl_bytes(records: list[dict[str, object]]) -> bytes:
        return (
            "".join(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
                for record in records
            )
        ).encode("utf-8")

    def _write_inputs(self) -> None:
        train_bytes = self._jsonl_bytes(self.train_records)
        validation_bytes = self._jsonl_bytes(self.validation_records)
        test_bytes = self._jsonl_bytes(self.test_records)
        self.train_path.write_bytes(train_bytes)
        self.validation_path.write_bytes(validation_bytes)
        # A propósito no se crea test.jsonl: el preparador no debe abrirlo.

        manifest = {
            "schema_version": "orion-corpus-manifest-1",
            "corpus_id": "orion-sequence-fixture",
            "sources": [
                {
                    "id": "fixture-source",
                    "kind": "public_dataset",
                    "name": "Synthetic test fixture",
                    "uri": "local:sequence-fixture",
                    "revision": "fixture-v1",
                    "license": "CC0-1.0",
                    "rights_review": {
                        "status": "approved",
                        "reviewed_by": "unit-test",
                        "reviewed_at": "2026-12-31",
                        "evidence_uri": "local:test-evidence",
                        "notes": "Datos sintéticos exclusivos de CI.",
                    },
                }
            ],
        }
        manifest_bytes = (
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")
        self.manifest_path.write_bytes(manifest_bytes)

        audit = {
            "schema_version": "orion-corpus-audit-1",
            "status": "ready",
            "corpus_id": manifest["corpus_id"],
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "accepted_records": 3,
            "records_by_source": {"fixture-source": 3},
            "records_by_split": {"train": 1, "validation": 1, "test": 1},
            "sources": [
                {
                    "id": "fixture-source",
                    "rights_review_status": "approved",
                }
            ],
            "outputs": {
                "train.jsonl": {
                    "records": 1,
                    "sha256": hashlib.sha256(train_bytes).hexdigest(),
                },
                "validation.jsonl": {
                    "records": 1,
                    "sha256": hashlib.sha256(validation_bytes).hexdigest(),
                },
                "test.jsonl": {
                    "records": 1,
                    "sha256": hashlib.sha256(test_bytes).hexdigest(),
                },
            },
        }
        self.audit_path.write_text(
            json.dumps(audit, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n",
            encoding="utf-8",
        )

    def _train_tokenizer(self) -> None:
        if not self.importer.is_file():
            self.skipTest("orion-tokenizer-import binary is unavailable")
        self.tokenizer_report = train_tokenizer(
            train_jsonl=self.train_path,
            corpus_manifest_path=self.manifest_path,
            audit_report_path=self.audit_path,
            output_dir=self.tokenizer_dir,
            importer_path=self.importer,
            vocab_size=300,
            min_frequency=1,
        )

    def _write_run_manifest(self) -> None:
        self.run_config = {
            "schema_version": "orion-training-run-1",
            "status": "approved",
            "run_id": "orion-sequence-fixture-run",
            "purpose": "sft",
            "approval": {
                "reviewed_by": "unit-test",
                "reviewed_at": "2026-12-31",
                "evidence_uri": "local:test-run-evidence",
                "notes": "Fixture sintético para tests automáticos.",
            },
            "model": {
                "model_id": "ORION-Core-Test",
                "family": "ORION-Core",
                "parameter_target": 93248,
                "architecture_id": "ORION_DECODER_V1",
                "architecture_config": {
                    "schema_version": "orion-decoder-config-1",
                    "vocabulary_size": 300,
                    "hidden_size": 64,
                    "layer_count": 2,
                    "query_heads": 4,
                    "kv_heads": 2,
                    "intermediate_size": 128,
                    "max_context": 64,
                    "rms_epsilon": 1e-5,
                    "rope_theta": 10000.0,
                    "rope_layout": "interleaved",
                    "tied_embeddings": True,
                    "attention_bias": False,
                },
                "tokenizer": {
                    "id": self.tokenizer_report["tokenizer_id"],
                    "sha256": self.tokenizer_report["tokenizer_bundle_sha256"],
                    "vocabulary_size": 300,
                },
            },
            "recipe": {
                "seed": 7,
                "sequence_length": 64,
                "micro_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "epochs": 1,
                "learning_rate": 0.0001,
                "weight_decay": 0.01,
                "precision": "fp32",
            },
            "data": {
                "expected_corpus_id": "orion-sequence-fixture",
                "training_splits": ["train"],
                "validation_split": "validation",
                "sealed_test_split": "test",
                "include_test_in_training": False,
            },
        }
        self.run_path.write_text(
            json.dumps(self.run_config, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )

    def _prepare(self) -> dict[str, object]:
        return prepare_sequence_data(
            train_jsonl=self.train_path,
            validation_jsonl=self.validation_path,
            corpus_manifest_path=self.manifest_path,
            audit_report_path=self.audit_path,
            run_manifest_path=self.run_path,
            tokenizer_dir=self.tokenizer_dir,
            output_dir=self.output_dir,
        )

    @staticmethod
    def _read_orsq(path: Path) -> tuple[dict[str, object], list[tuple[list[int], list[bool]]]]:
        raw = path.read_bytes()
        if len(raw) < ORSQ_HEADER.size:
            raise AssertionError("ORSQ file shorter than header")
        magic, version, flags, header_len, vocab_size, count, total_tokens, body_sha = (
            ORSQ_HEADER.unpack(raw[: ORSQ_HEADER.size])
        )
        if hashlib.sha256(raw[header_len:]).digest() != body_sha:
            raise AssertionError("ORSQ body checksum mismatch")
        cursor = header_len
        sequences: list[tuple[list[int], list[bool]]] = []
        counted_tokens = 0
        for _ in range(count):
            token_count, mask_bytes_len = ORSQ_RECORD_HEADER.unpack(
                raw[cursor : cursor + ORSQ_RECORD_HEADER.size]
            )
            cursor += ORSQ_RECORD_HEADER.size
            ids_bytes_len = token_count * 4
            ids = list(struct.unpack(f"<{token_count}I", raw[cursor : cursor + ids_bytes_len]))
            cursor += ids_bytes_len
            mask_bytes = raw[cursor : cursor + mask_bytes_len]
            cursor += mask_bytes_len
            masks = [
                bool(mask_bytes[index // 8] & (1 << (index % 8)))
                for index in range(token_count)
            ]
            sequences.append((ids, masks))
            counted_tokens += token_count
        if cursor != len(raw) or counted_tokens != total_tokens:
            raise AssertionError("ORSQ record boundaries or token count mismatch")
        return {
            "magic": magic,
            "version": version,
            "flags": flags,
            "header_len": header_len,
            "vocab_size": vocab_size,
            "sequence_count": count,
        }, sequences

    def test_prepares_orsq_with_assistant_only_sft_mask_and_sealed_test(self) -> None:
        report = self._prepare()
        self.assertEqual(report["format"], "ORSQ v1")
        self.assertFalse(report["test_opened"])
        self.assertFalse(report["test_included"])
        self.assertTrue((self.output_dir / "train.orsq").is_file())
        self.assertTrue((self.output_dir / "validation.orsq").is_file())
        self.assertFalse((self.output_dir / "test.orsq").exists())

        header, train_sequences = self._read_orsq(self.output_dir / "train.orsq")
        self.assertEqual(header["magic"], b"ORSQ")
        self.assertEqual(header["version"], 1)
        self.assertEqual(header["vocab_size"], 300)
        self.assertGreater(len(train_sequences), 1)

        special_ids = self.tokenizer_report["special_token_ids"]
        first_ids, first_mask = train_sequences[0]
        user_sequence = next(
            (ids, masks)
            for ids, masks in train_sequences
            if special_ids["<|user|>"] in ids
        )
        assistant_sequence = next(
            (
                ids,
                masks,
                ids.index(special_ids["<|assistant|>"]),
            )
            for ids, masks in train_sequences
            if special_ids["<|assistant|>"] in ids
            and ids.index(special_ids["<|assistant|>"]) + 6 <= len(ids)
        )
        user_ids, user_mask = user_sequence
        user_role = user_ids.index(special_ids["<|user|>"])
        user_content_start = user_role + 2  # role token, then im_sep
        assistant_ids, assistant_mask, assistant_role = assistant_sequence
        assistant_content_start = assistant_role + 2
        self.assertFalse(any(user_mask[user_content_start : user_content_start + 4]))
        self.assertTrue(all(assistant_mask[assistant_content_start : assistant_content_start + 4]))
        self.assertFalse(user_mask[user_role])
        self.assertFalse(assistant_mask[assistant_role])
        self.assertFalse(first_mask[0])  # BOS is context, not a prediction target.

        second_ids, second_mask = train_sequences[1]
        self.assertEqual(second_ids[0], first_ids[-1])  # one-token context overlap
        self.assertFalse(second_mask[0])  # overlapped token is not supervised twice.

        validation_header, _ = self._read_orsq(self.output_dir / "validation.orsq")
        self.assertEqual(validation_header["magic"], b"ORSQ")
        self.assertEqual(report["splits"]["train"]["records"], 1)
        self.assertEqual(report["splits"]["validation"]["records"], 1)
        saved = json.loads(
            (self.output_dir / "sequence-manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(saved["tokenizer_bundle_sha256"], self.tokenizer_report["tokenizer_bundle_sha256"])

    def test_rejects_run_manifest_with_unmatched_tokenizer_digest(self) -> None:
        self.run_config["model"]["tokenizer"]["sha256"] = "0" * 64
        self.run_path.write_text(json.dumps(self.run_config), encoding="utf-8")
        with self.assertRaisesRegex(SequenceDataError, "tokenizer.sha256"):
            self._prepare()
        self.assertFalse(self.output_dir.exists())

    def test_rejects_validation_split_changed_after_audit(self) -> None:
        record = json.loads(self.validation_path.read_text(encoding="utf-8"))
        record["messages"][1]["content"] += " cambio posterior a la auditoría"
        self.validation_path.write_text(
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(SequenceDataError, "SHA-256 de validation.jsonl"):
            self._prepare()
        self.assertFalse(self.output_dir.exists())

    def test_skips_context_only_windows_before_assistant_response(self) -> None:
        token_ids = list(range(100))
        loss_mask = [False] * 80 + [True] * 20
        stats = {"context_only_windows_skipped": 0}
        chunks = list(
            _chunk_token_sequence(
                token_ids,
                loss_mask,
                sequence_length=16,
                window_stats=stats,
            )
        )
        self.assertEqual(stats["context_only_windows_skipped"], 5)
        self.assertTrue(chunks)
        self.assertTrue(all(any(mask[1:]) for _ids, mask in chunks))
        self.assertEqual(chunks[0][0][0], 75)
        self.assertFalse(chunks[0][1][0])

    def test_rejects_message_above_memory_guard(self) -> None:
        record = json.loads(self.train_path.read_text(encoding="utf-8"))
        record["messages"][0]["content"] = "x" * (MAX_TEXT_CHARS + 1)
        self.train_path.write_text(
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(SequenceDataError, "supera 131072 caracteres"):
            self._prepare()
        self.assertFalse(self.output_dir.exists())

    def test_refuses_existing_sequence_output_directory(self) -> None:
        self.output_dir.mkdir()
        with self.assertRaisesRegex(SequenceDataError, "ya existe"):
            self._prepare()


if __name__ == "__main__":
    unittest.main()
