from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from orion_training.tokenizer_train import (
    TokenizerTrainingError,
    train_tokenizer,
)


class TokenizerTrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.train_path = self.root / "train.jsonl"
        self.manifest_path = self.root / "corpus-manifest.json"
        self.audit_path = self.root / "audit-report.json"
        self.output_path = self.root / "tokenizer-artifact"
        self.importer = Path(
            os.environ.get("ORION_TOKENIZER_IMPORT", "target/debug/orion-tokenizer-import")
        )
        self.records = self._records()
        self._write_inputs()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @staticmethod
    def _records() -> list[dict[str, object]]:
        body = (
            "¡Hola! La inteligencia artificial necesita datos limpios y seguros. "
            "Aprendizaje, conversación, razonamiento, tecnología, matemáticas, "
            "historia, ciencia y programación forman parte del conocimiento. "
        ) * 80
        return [
            {
                "id": f"fixture-{index}",
                "source_id": "fixture-approved-source",
                "language": "es",
                "split": "train",
                "kind": "sft",
                "messages": [
                    {"role": "user", "content": "¿Qué es ORION?"},
                    {"role": "assistant", "content": body + f" Ejemplo número {index}."},
                ],
            }
            for index in range(4)
        ]

    def _write_inputs(self, *, rights_status: str = "approved") -> None:
        lines = [
            json.dumps(
                record,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
            for record in self.records
        ]
        train_bytes = "".join(lines).encode("utf-8")
        self.train_path.write_bytes(train_bytes)

        manifest = {
            "schema_version": "orion-corpus-manifest-1",
            "corpus_id": "orion-tokenizer-fixture",
            "sources": [
                {
                    "id": "fixture-approved-source",
                    "kind": "public_dataset",
                    "name": "Synthetic unit-test fixture",
                    "uri": "local:test-fixture",
                    "revision": "fixture-v1",
                    "license": "CC0-1.0",
                    "rights_review": {
                        "status": rights_status,
                        "reviewed_by": "unit-test",
                        "reviewed_at": "2026-12-31",
                        "evidence_uri": "local:test-evidence",
                        "notes": "Synthetic data used only by automated tests.",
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
            "accepted_records": 6,
            "records_by_source": {"fixture-approved-source": 6},
            "records_by_split": {"train": 4, "validation": 1, "test": 1},
            "sources": [
                {
                    "id": "fixture-approved-source",
                    "rights_review_status": rights_status,
                }
            ],
            "outputs": {
                "train.jsonl": {
                    "records": 4,
                    "sha256": hashlib.sha256(train_bytes).hexdigest(),
                }
            },
        }
        self.audit_path.write_text(
            json.dumps(audit, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n",
            encoding="utf-8",
        )

    def _train(self) -> dict[str, object]:
        return train_tokenizer(
            train_jsonl=self.train_path,
            corpus_manifest_path=self.manifest_path,
            audit_report_path=self.audit_path,
            output_dir=self.output_path,
            importer_path=self.importer,
            vocab_size=300,
            min_frequency=1,
        )

    def test_trains_and_imports_exact_orion_otk_otv_artifacts(self) -> None:
        if not self.importer.is_file():
            self.skipTest("orion-tokenizer-import binary is unavailable")
        report = self._train()
        self.assertEqual(report["runtime_format"], "OTK/OTV v2")
        self.assertEqual(report["vocabulary_size"], 300)
        self.assertEqual(report["merge_count"], 31)
        self.assertEqual(len(report["special_token_ids"]), 13)
        self.assertEqual(min(report["special_token_ids"].values()), 287)
        self.assertEqual(max(report["special_token_ids"].values()), 299)
        self.assertTrue((self.output_path / "tokenizer.json").is_file())
        self.assertTrue((self.output_path / "tokenizer.otk").is_file())
        self.assertTrue((self.output_path / "token_vocab.otv").is_file())
        self.assertTrue((self.output_path / "tokenizer-manifest.json").is_file())
        tokenizer_json = json.loads(
            (self.output_path / "tokenizer.json").read_text(encoding="utf-8")
        )
        self.assertEqual(tokenizer_json["model"]["continuing_subword_prefix"], "")
        self.assertEqual(tokenizer_json["model"]["end_of_word_suffix"], "")
        bytelevel_nodes = (
            tokenizer_json["pre_tokenizer"]["pretokenizers"][1],
            tokenizer_json["post_processor"],
            tokenizer_json["decoder"],
        )
        for node in bytelevel_nodes:
            self.assertEqual(node["type"], "ByteLevel")
            self.assertFalse(node["add_prefix_space"])
            self.assertFalse(node["trim_offsets"])
            self.assertFalse(node["use_regex"])
        saved = json.loads(
            (self.output_path / "tokenizer-manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(saved["train_split_sha256"], report["train_split_sha256"])
        self.assertEqual(
            saved["artifacts"]["tokenizer.otk"]["sha256"],
            hashlib.sha256((self.output_path / "tokenizer.otk").read_bytes()).hexdigest(),
        )
        bundle_identity = json.dumps(
            {
                "tokenizer.otk": saved["artifacts"]["tokenizer.otk"]["sha256"],
                "token_vocab.otv": saved["artifacts"]["token_vocab.otv"]["sha256"],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        self.assertEqual(
            saved["tokenizer_bundle_sha256"],
            hashlib.sha256(bundle_identity).hexdigest(),
        )

    def test_rejects_source_without_human_rights_approval(self) -> None:
        self._write_inputs(rights_status="pending")
        with self.assertRaisesRegex(TokenizerTrainingError, "aprobación humana"):
            self._train()
        self.assertFalse(self.output_path.exists())

    def test_rejects_train_file_changed_after_audit(self) -> None:
        lines = self.train_path.read_text(encoding="utf-8").splitlines()
        changed = json.loads(lines[0])
        changed["messages"][1]["content"] += " modificación"
        lines[0] = json.dumps(
            changed, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        self.train_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(TokenizerTrainingError, "SHA-256 de train.jsonl"):
            self._train()
        self.assertFalse(self.output_path.exists())

    def test_rejects_validation_record_inside_train_file(self) -> None:
        self.records[0]["split"] = "validation"
        self._write_inputs()
        with self.assertRaisesRegex(TokenizerTrainingError, "split debe ser train"):
            self._train()
        self.assertFalse(self.output_path.exists())

    def test_rejects_literal_control_token_in_training_text(self) -> None:
        self.records[0]["messages"][1]["content"] = "Texto con <|assistant|> literal."
        self._write_inputs()
        with self.assertRaisesRegex(TokenizerTrainingError, "token de control literal"):
            self._train()
        self.assertFalse(self.output_path.exists())


if __name__ == "__main__":
    unittest.main()
