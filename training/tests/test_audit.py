from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from orion_corpus.audit import AuditError, audit_corpus, load_manifest


def source(
    source_id: str = "dataset-a",
    *,
    status: str = "approved",
    kind: str = "public_dataset",
) -> dict:
    item = {
        "id": source_id,
        "kind": kind,
        "name": "Fixture dataset",
        "uri": "https://example.invalid/dataset",
        "revision": "0123456789abcdef",
        "license": "CC-BY-4.0",
        "rights_review": {
            "status": status,
            "reviewed_by": "test-reviewer",
            "reviewed_at": "2026-12-29",
            "evidence_uri": "https://example.invalid/rights",
            "notes": "Fixture only; no external data is included.",
        },
    }
    if kind == "teacher_synthetic":
        item.update(
            {
                "teacher": {
                    "model_id": "example/teacher",
                    "revision": "abcdef0123456789",
                    "license": "Apache-2.0",
                    "terms_uri": "https://example.invalid/terms",
                },
                "prompt_template_version": "orion-sft-v1",
                "generation_config": {"temperature": 0.2, "max_new_tokens": 256},
            }
        )
    return item


def text_record(
    record_id: str,
    text: str,
    *,
    split: str = "train",
    source_id: str = "dataset-a",
    language: str = "es",
) -> dict:
    return {
        "id": record_id,
        "source_id": source_id,
        "language": language,
        "split": split,
        "kind": "text",
        "text": text,
    }


class CorpusAuditTests(unittest.TestCase):
    def test_pilot_source_registry_is_pinned_and_not_preapproved(self) -> None:
        corpus_dir = Path(__file__).resolve().parents[1] / "corpus"
        registry_path = corpus_dir / "source-registry.json"
        pilot_manifest_path = corpus_dir / "pilot-manifest.template.json"

        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        self.assertEqual(registry["schema_version"], "orion-core-source-registry-1")
        self.assertFalse(registry["policy"]["download_or_ingestion_authorized"])
        self.assertTrue(registry["policy"]["no_source_is_approved"])

        source_ids = [item["id"] for item in registry["sources"]]
        self.assertEqual(len(source_ids), len(set(source_ids)))
        self.assertTrue(registry["sources"])
        for item in registry["sources"]:
            self.assertRegex(item["revision"], r"^[0-9a-f]{40}$")
            self.assertEqual(item["rights_review"]["status"], "pending")

        _, sources, digest = load_manifest(pilot_manifest_path)
        self.assertEqual(len(digest), 64)
        self.assertEqual(
            set(sources),
            {"oasst1-human-conversations", "fineweb2-spanish-pretraining"},
        )
        self.assertTrue(all(not item["_approved"] for item in sources.values()))

    def test_pilot_manifest_blocks_pending_sources_and_writes_no_splits(self) -> None:
        corpus_dir = Path(__file__).resolve().parents[1] / "corpus"
        pilot_manifest_path = corpus_dir / "pilot-manifest.template.json"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "candidate.jsonl"
            output_dir = root / "audited"
            record = text_record(
                "pending-oasst-record",
                "Este texto no debe admitirse antes de revisar los derechos.",
                source_id="oasst1-human-conversations",
            )
            input_path.write_text(
                json.dumps(record, ensure_ascii=False) + "\\n",
                encoding="utf-8",
            )

            report = audit_corpus(
                manifest_path=pilot_manifest_path,
                input_path=input_path,
                output_dir=output_dir,
            )

            self.assertEqual(report["status"], "blocked_unapproved_source")
            self.assertEqual(report["accepted_records"], 0)
            self.assertEqual(
                report["rejected_by_reason"],
                {"source_not_approved": 1},
            )
            self.assertFalse((output_dir / "train.jsonl").exists())
            self.assertFalse((output_dir / "validation.jsonl").exists())
            self.assertFalse((output_dir / "test.jsonl").exists())
            self.assertTrue((output_dir / "audit-report.json").exists())


class CorpusAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.manifest = self.root / "manifest.json"
        self.input = self.root / "corpus.jsonl"
        self.output = self.root / "audited"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_manifest(self, *sources: dict) -> None:
        self.manifest.write_text(
            json.dumps(
                {
                    "schema_version": "orion-corpus-manifest-1",
                    "corpus_id": "orion-core-fixture",
                    "sources": list(sources),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def write_records(self, records: list[dict] | list[str]) -> None:
        self.input.write_text(
            "".join(
                item if isinstance(item, str) else json.dumps(item, ensure_ascii=False) + "\n"
                for item in records
            ),
            encoding="utf-8",
        )

    def run_audit(self, **kwargs):
        return audit_corpus(
            manifest_path=self.manifest,
            input_path=self.input,
            output_dir=self.output,
            **kwargs,
        )

    def test_accepts_approved_text_and_instruction_records(self) -> None:
        self.write_manifest(source())
        records = [
            text_record("text-1", "Español: información útil."),
            {
                "id": "sft-1",
                "source_id": "dataset-a",
                "language": "es-MX",
                "split": "train",
                "kind": "sft",
                "messages": [
                    {"role": "user", "content": "¿Cuánto es 2 + 2?"},
                    {"role": "assistant", "content": "4."},
                ],
            },
        ]
        self.write_records(records)

        report = self.run_audit()
        self.assertEqual(report["status"], "ready")
        self.assertEqual(report["accepted_records"], 2)
        self.assertEqual(report["records_by_split"]["train"], 2)
        output = [json.loads(line) for line in (self.output / "train.jsonl").read_text().splitlines()]
        self.assertEqual([item["id"] for item in output], ["text-1", "sft-1"])

    def test_deduplication_keeps_evaluation_copy_over_training_copy(self) -> None:
        self.write_manifest(source())
        self.write_records(
            [
                text_record("train-copy", "La misma oración.", split="train"),
                text_record("test-copy", "La misma oración.", split="test"),
                text_record("other", "Una oración distinta."),
            ]
        )

        report = self.run_audit()
        self.assertEqual(report["accepted_records"], 2)
        self.assertEqual(report["records_by_split"], {"train": 1, "validation": 0, "test": 1})
        self.assertEqual(report["duplicate_content_replacements"], 1)
        self.assertEqual(report["deduplicated_records"], 1)
        self.assertEqual(report["rejected_records"], 0)
        test_output = (self.output / "test.jsonl").read_text()
        self.assertIn("test-copy", test_output)
        self.assertNotIn("train-copy", test_output)

    def test_same_content_in_validation_and_test_is_kept_only_in_test(self) -> None:
        self.write_manifest(source())
        self.write_records(
            [
                text_record("validation-copy", "Ejemplo reservado.", split="validation"),
                text_record("test-copy", "Ejemplo reservado.", split="test"),
            ]
        )
        report = self.run_audit()
        self.assertEqual(report["records_by_split"]["validation"], 0)
        self.assertEqual(report["records_by_split"]["test"], 1)

    def test_deduplicates_across_language_labels_to_prevent_split_leakage(self) -> None:
        self.write_manifest(source())
        self.write_records(
            [
                text_record("spanish", "Same exact sentence.", split="train", language="es"),
                text_record("english-label", "Same exact sentence.", split="test", language="en"),
            ]
        )
        report = self.run_audit()
        self.assertEqual(report["accepted_records"], 1)
        self.assertEqual(report["records_by_split"]["train"], 0)
        self.assertEqual(report["records_by_split"]["test"], 1)

    def test_unapproved_source_blocks_all_split_outputs_even_when_allowed(self) -> None:
        self.write_manifest(source(status="pending"))
        self.write_records([text_record("pending-1", "No usar todavía.")])

        report = self.run_audit(allow_rejected=True)
        self.assertEqual(report["status"], "blocked_unapproved_source")
        self.assertFalse((self.output / "train.jsonl").exists())
        self.assertTrue((self.output / "audit-report.json").exists())

    def test_invalid_json_is_reported_and_strict_mode_does_not_emit_splits(self) -> None:
        self.write_manifest(source())
        self.write_records(
            [
                text_record("valid-1", "Registro válido."),
                '{"id":"bad","id":"duplicate-key"}\n',
            ]
        )
        report = self.run_audit()
        self.assertEqual(report["status"], "blocked_rejections")
        self.assertEqual(report["rejected_by_reason"]["invalid_json"], 1)
        self.assertFalse((self.output / "train.jsonl").exists())

    def test_allow_rejected_is_explicit_and_keeps_auditable_subset(self) -> None:
        self.write_manifest(source())
        self.write_records(
            [
                text_record("valid-1", "Registro válido."),
                '{"invalid": true}\n',
            ]
        )
        report = self.run_audit(allow_rejected=True)
        self.assertEqual(report["status"], "ready")
        self.assertEqual(report["accepted_records"], 1)
        self.assertEqual(report["rejected_records"], 1)
        self.assertTrue((self.output / "audit-report.json").exists())

    def test_nfc_normalisation_deduplicates_equivalent_unicode(self) -> None:
        self.write_manifest(source())
        self.write_records(
            [
                text_record("decomposed", "cafe\u0301", split="train"),
                text_record("composed", "café", split="test"),
            ]
        )
        report = self.run_audit()
        self.assertEqual(report["accepted_records"], 1)
        stored = json.loads((self.output / "test.jsonl").read_text())
        self.assertEqual(stored["text"], "café")

    def test_rejects_unknown_language_roles_and_extra_fields(self) -> None:
        self.write_manifest(source())
        invalid = [
            {**text_record("bad-language", "Texto"), "language": "not a language"},
            {
                "id": "bad-role",
                "source_id": "dataset-a",
                "language": "es",
                "split": "train",
                "kind": "sft",
                "messages": [
                    {"role": "user", "content": "Hola"},
                    {"role": "tool", "content": "No permitido"},
                    {"role": "assistant", "content": "Respuesta"},
                ],
            },
            {**text_record("extra", "Texto extra"), "untracked_field": True},
        ]
        self.write_records(invalid)
        report = self.run_audit(allow_rejected=True)
        self.assertEqual(report["accepted_records"], 0)
        self.assertEqual(report["rejected_by_reason"]["invalid_record"], 3)

    def test_teacher_synthetic_source_requires_pinned_teacher_and_provenance(self) -> None:
        self.write_manifest(source(kind="teacher_synthetic"))
        self.write_records([text_record("synthetic-1", "Ejemplo generado por maestro.")])
        report = self.run_audit()
        self.assertEqual(report["status"], "ready")
        teacher = report["sources"][0]["teacher"]
        self.assertEqual(teacher["model_id"], "example/teacher")
        self.assertEqual(teacher["revision"], "abcdef0123456789")

    def test_blocks_empty_corpus_even_when_partial_output_is_allowed(self) -> None:
        self.write_manifest(source())
        self.write_records([])
        report = self.run_audit(allow_rejected=True)
        self.assertEqual(report["status"], "blocked_empty_corpus")
        self.assertFalse((self.output / "train.jsonl").exists())

    def test_rejects_nonstandard_json_constants(self) -> None:
        self.write_manifest(source())
        self.write_records(
            [
                '{"id":"nan","source_id":"dataset-a","language":"es","split":"train","kind":"text","text":NaN}\n',
                text_record("valid", "Contenido válido."),
            ]
        )
        report = self.run_audit(allow_rejected=True)
        self.assertEqual(report["rejected_by_reason"]["invalid_json"], 1)
        self.assertEqual(report["accepted_records"], 1)

    def test_records_deduplication_even_when_it_does_not_block_strict_mode(self) -> None:
        self.write_manifest(source())
        self.write_records(
            [
                text_record("first", "Duplicado esperado."),
                text_record("second", "Duplicado esperado."),
            ]
        )
        report = self.run_audit()
        self.assertEqual(report["status"], "ready")
        self.assertEqual(report["deduplicated_records"], 1)
        self.assertEqual(report["rejected_records"], 0)

    def test_refuses_output_overwrite_without_force(self) -> None:
        self.write_manifest(source())
        self.write_records([text_record("one", "Contenido.")])
        self.run_audit()
        with self.assertRaises(AuditError):
            self.run_audit()
        changed = self.run_audit(force=True)
        self.assertEqual(changed["status"], "ready")

    def test_report_is_deterministic_for_identical_inputs(self) -> None:
        self.write_manifest(source())
        self.write_records([text_record("one", "Contenido estable.")])
        first = self.run_audit()
        first_report = (self.output / "audit-report.json").read_bytes()
        second = self.run_audit(force=True)
        second_report = (self.output / "audit-report.json").read_bytes()
        self.assertEqual(first, second)
        self.assertEqual(first_report, second_report)

    def test_rejects_invalid_rights_review_date(self) -> None:
        invalid_source = source()
        invalid_source["rights_review"]["reviewed_at"] = "yesterday"
        self.write_manifest(invalid_source)
        self.write_records([text_record("one", "Contenido.")])
        with self.assertRaises(AuditError):
            self.run_audit()

    def test_rejects_manifest_duplicate_keys_and_unpinned_revisions(self) -> None:
        self.manifest.write_text(
            '{"schema_version":"orion-corpus-manifest-1","schema_version":"bad"}',
            encoding="utf-8",
        )
        with self.assertRaises(AuditError):
            self.run_audit()

        self.write_manifest({**source(), "revision": "main"})
        self.write_records([text_record("one", "Contenido.")])
        with self.assertRaises(AuditError):
            self.run_audit()


if __name__ == "__main__":
    unittest.main()
