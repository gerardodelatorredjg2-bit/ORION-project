from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from orion_corpus.audit import audit_corpus
from orion_training.preflight import PreflightError, run_preflight, write_report_exclusive


class TrainingPreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.corpus_manifest = self.root / "corpus-manifest.json"
        self.input_path = self.root / "input.jsonl"
        self.data_dir = self.root / "audited"
        self.audit_report = self.data_dir / "audit-report.json"
        self.run_manifest = self.root / "run.json"
        self.preflight_report = self.root / "preflight-report.json"

        self.source = {
            "id": "approved-curated-es",
            "kind": "curated",
            "name": "Fixture curated Spanish data",
            "uri": "https://example.invalid/orion-training-fixture",
            "revision": "abcdef0123456789abcdef0123456789abcdef01",
            "license": "CC0-1.0",
            "rights_review": {
                "status": "approved",
                "reviewed_by": "fixture-reviewer",
                "reviewed_at": "2026-12-29",
                "evidence_uri": "https://example.invalid/rights-review",
                "notes": "Unit test fixture only; no real source is approved.",
            },
        }
        self.run_config = {
            "schema_version": "orion-training-run-1",
            "status": "approved",
            "run_id": "orion-core-pilot-test-001",
            "purpose": "sft",
            "approval": {
                "reviewed_by": "fixture-run-reviewer",
                "reviewed_at": "2026-12-29",
                "evidence_uri": "https://example.invalid/experiment-review",
                "notes": "Unit test fixture only.",
            },
            "model": {
                "model_id": "ORION-Core-Test",
                "family": "ORION-Core",
                "parameter_target": 1000000,
                "architecture_id": "ORION_TEST_DECODER_V1",
                "tokenizer": {
                    "id": "orion-test-tokenizer",
                    "sha256": "a" * 64,
                    "vocabulary_size": 1024,
                },
            },
            "recipe": {
                "seed": 1234,
                "sequence_length": 128,
                "micro_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "epochs": 1.0,
                "learning_rate": 0.0001,
                "weight_decay": 0.01,
                "precision": "fp32",
            },
            "data": {
                "expected_corpus_id": "orion-core-preflight-fixture",
                "training_splits": ["train"],
                "validation_split": "validation",
                "sealed_test_split": "test",
                "include_test_in_training": False,
            },
        }
        self.write_corpus()
        self.write_run_manifest()
        self.audit()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_corpus(self, *, rights_status: str = "approved") -> None:
        manifest = {
            "schema_version": "orion-corpus-manifest-1",
            "corpus_id": "orion-core-preflight-fixture",
            "sources": [
                {
                    **self.source,
                    "rights_review": {
                        **self.source["rights_review"],
                        "status": rights_status,
                    },
                }
            ],
        }
        self.corpus_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False),
            encoding="utf-8",
        )
        rows = [
            {
                "id": "train-1",
                "source_id": self.source["id"],
                "language": "es",
                "split": "train",
                "kind": "text",
                "text": "Texto de entrenamiento.",
            },
            {
                "id": "validation-1",
                "source_id": self.source["id"],
                "language": "es",
                "split": "validation",
                "kind": "text",
                "text": "Texto de validación independiente.",
            },
            {
                "id": "test-1",
                "source_id": self.source["id"],
                "language": "es",
                "split": "test",
                "kind": "text",
                "text": "Texto reservado de evaluación.",
            },
        ]
        self.input_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def write_run_manifest(self) -> None:
        self.run_manifest.write_text(
            json.dumps(self.run_config, ensure_ascii=False),
            encoding="utf-8",
        )

    def audit(self) -> dict:
        return audit_corpus(
            manifest_path=self.corpus_manifest,
            input_path=self.input_path,
            output_dir=self.data_dir,
            force=True,
        )

    def preflight(self) -> dict:
        return run_preflight(
            run_manifest_path=self.run_manifest,
            audit_report_path=self.audit_report,
            corpus_manifest_path=self.corpus_manifest,
            data_dir=self.data_dir,
        )

    def test_accepts_matching_approved_corpus_and_seals_test_split(self) -> None:
        report = self.preflight()
        self.assertEqual(report["status"], "ready_to_start")
        self.assertFalse(report["training_started"])
        self.assertTrue(report["test_sealed"])
        self.assertEqual(report["checked_splits"]["train"]["use"], "training")
        self.assertEqual(report["checked_splits"]["validation"]["use"], "validation_only")
        self.assertEqual(
            report["checked_splits"]["test"]["use"],
            "sealed_evaluation_only",
        )
        self.assertEqual(report["accepted_records"], 3)
        write_report_exclusive(self.preflight_report, report)
        stored = json.loads(self.preflight_report.read_text(encoding="utf-8"))
        self.assertEqual(stored["status"], "ready_to_start")

    def test_blocks_when_any_split_changes_after_audit(self) -> None:
        with (self.data_dir / "train.jsonl").open("ab") as output:
            output.write(b'{"tampered":true}\n')
        with self.assertRaisesRegex(PreflightError, "SHA-256 de train.jsonl cambió"):
            self.preflight()

    def test_blocks_a_corpus_manifest_changed_after_audit(self) -> None:
        manifest = json.loads(self.corpus_manifest.read_text(encoding="utf-8"))
        manifest["sources"][0]["rights_review"]["notes"] = "Changed after audit."
        self.corpus_manifest.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(PreflightError, "SHA-256 del corpus manifest"):
            self.preflight()

    def test_blocks_audit_report_with_pending_rights(self) -> None:
        self.write_corpus(rights_status="pending")
        report = self.audit()
        self.assertEqual(report["status"], "blocked_unapproved_source")
        with self.assertRaisesRegex(PreflightError, "corpus audit no está ready"):
            self.preflight()

    def test_blocks_attempt_to_include_test_in_training(self) -> None:
        self.run_config["data"]["training_splits"] = ["train", "test"]
        self.write_run_manifest()
        with self.assertRaisesRegex(PreflightError, "training_splits"):
            self.preflight()

    def test_blocks_unreviewed_run_configuration_or_placeholders(self) -> None:
        self.run_config["status"] = "draft"
        self.write_run_manifest()
        with self.assertRaisesRegex(PreflightError, "run.status"):
            self.preflight()

        self.run_config["status"] = "approved"
        self.run_config["model"]["architecture_id"] = "pending"
        self.write_run_manifest()
        with self.assertRaisesRegex(PreflightError, "architecture_id"):
            self.preflight()

    def test_requires_nonempty_train_validation_and_test_splits(self) -> None:
        records = [
            {
                "id": "train-only",
                "source_id": self.source["id"],
                "language": "es",
                "split": "train",
                "kind": "text",
                "text": "Solo train.",
            }
        ]
        self.input_path.write_text(
            json.dumps(records[0], ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        report = self.audit()
        self.assertEqual(report["status"], "ready")
        with self.assertRaisesRegex(PreflightError, "el split validation debe contener registros"):
            self.preflight()

    def configure_orion_v1(self) -> None:
        self.run_config["model"]["model_id"] = "ORION-Core-UnitTest"
        self.run_config["model"]["architecture_id"] = "ORION_DECODER_V1"
        self.run_config["model"]["parameter_target"] = 139840
        self.run_config["model"]["architecture_config"] = {
            "schema_version": "orion-decoder-config-1",
            "vocabulary_size": 1024,
            "hidden_size": 64,
            "layer_count": 2,
            "query_heads": 4,
            "kv_heads": 2,
            "intermediate_size": 128,
            "max_context": 128,
            "rms_epsilon": 1e-5,
            "rope_theta": 10000.0,
            "rope_layout": "interleaved",
            "tied_embeddings": True,
            "attention_bias": False,
        }
        self.run_config["model"]["tokenizer"]["vocabulary_size"] = 1024
        self.write_run_manifest()

    def test_preflight_validates_orion_v1_config_and_exact_parameter_count(self) -> None:
        self.configure_orion_v1()
        report = self.preflight()
        self.assertEqual(report["model"]["architecture_id"], "ORION_DECODER_V1")
        self.assertEqual(report["model"]["parameter_target"], 139840)
        self.assertEqual(report["architecture_summary"]["parameter_count"], 139840)
        self.assertEqual(report["architecture_summary"]["head_dim"], 16)
        self.assertEqual(report["architecture_summary"]["kv_width"], 32)

    def test_preflight_rejects_wrong_orion_v1_parameter_target(self) -> None:
        self.configure_orion_v1()
        self.run_config["model"]["parameter_target"] += 1
        self.write_run_manifest()
        with self.assertRaisesRegex(PreflightError, "parameter_target no coincide"):
            self.preflight()

    def test_refuses_to_overwrite_preflight_report(self) -> None:
        report = self.preflight()
        write_report_exclusive(self.preflight_report, report)
        with self.assertRaisesRegex(PreflightError, "no se sobrescribe"):
            write_report_exclusive(self.preflight_report, report)


if __name__ == "__main__":
    unittest.main()
