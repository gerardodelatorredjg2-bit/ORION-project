from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from orion_corpus.audit import audit_corpus
from orion_corpus.oasst import (
    OasstImportError,
    PINNED_REVISION,
    convert_oasst_messages,
)


class OasstAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.registry = self.root / "source-registry.json"
        self.input = self.root / "oasst-es-train.jsonl.gz"
        self.output = self.root / "oasst-es-train.sft.jsonl"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @staticmethod
    def source_registry() -> dict:
        repo_root = Path(__file__).resolve().parents[1]
        path = repo_root / "corpus" / "source-registry.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def write_registry(self, *, approved: bool) -> None:
        registry = self.source_registry()
        source = next(
            item for item in registry["sources"]
            if item["id"] == "oasst1-human-conversations"
        )
        if approved:
            source["rights_review"] = {
                "status": "approved",
                "reviewed_by": "fixture-reviewer",
                "reviewed_at": "2026-12-29",
                "evidence_uri": "https://example.invalid/rights-review-fixture",
                "notes": "Unit-test fixture only; no real source is approved.",
            }
        self.registry.write_text(
            json.dumps(registry, ensure_ascii=False),
            encoding="utf-8",
        )

    @staticmethod
    def row(
        message_id: str,
        parent_id: str | None,
        role: str,
        text: str,
        *,
        rank: int | None = None,
        language: str = "es",
        synthetic: bool = False,
        deleted: bool = False,
        review_result: bool = True,
        tree_id: str = "tree-1",
        pii_value: float = 0.0,
        pii_count: int = 3,
        include_pii_label: bool = True,
    ) -> dict:
        row = {
            "message_id": message_id,
            "parent_id": parent_id,
            "message_tree_id": tree_id,
            "role": role,
            "text": text,
            "lang": language,
            "rank": rank,
            "synthetic": synthetic,
            "deleted": deleted,
            "review_result": review_result,
            "tree_state": "ready_for_export",
        }
        if include_pii_label:
            row["labels"] = {"pii": {"value": pii_value, "count": pii_count}}
        return row

    def write_input(self, rows: list[dict]) -> None:
        with gzip.open(self.input, "wt", encoding="utf-8", newline="\n") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")

    def convert(self) -> dict:
        return convert_oasst_messages(
            registry_path=self.registry,
            input_path=self.input,
            output_path=self.output,
            confirmed_revision=PINNED_REVISION,
            source_split="train",
            language="es",
        )

    def test_refuses_pending_source_before_reading_or_writing_any_data(self) -> None:
        self.write_registry(approved=False)
        with self.assertRaisesRegex(OasstImportError, "sin revisión de derechos aprobada"):
            self.convert()
        self.assertFalse(self.output.exists())

    def test_refuses_a_different_dataset_revision(self) -> None:
        self.write_registry(approved=True)
        with self.assertRaisesRegex(OasstImportError, "no coincide"):
            convert_oasst_messages(
                registry_path=self.registry,
                input_path=self.input,
                output_path=self.output,
                confirmed_revision="main",
                source_split="train",
                language="es",
            )
        self.assertFalse(self.output.exists())

    def test_reconstructs_only_rank_zero_human_es_paths_and_audits_as_sft(self) -> None:
        self.write_registry(approved=True)
        self.write_input(
            [
                self.row("p0", None, "prompter", "¿Qué es la fotosíntesis?"),
                self.row("a0", "p0", "assistant", "Es el proceso por el que las plantas convierten luz en energía.", rank=0),
                self.row("a1", "p0", "assistant", "Es una forma de respiración.", rank=1),
                self.row("p1", "a0", "prompter", "¿Qué elementos necesita?"),
                self.row("a2", "p1", "assistant", "Necesita luz, agua y dióxido de carbono.", rank=0),
                self.row("a3", "p1", "assistant", "Solo necesita agua.", rank=1),
                self.row("p4", None, "prompter", "¿Qué necesita una planta?"),
                self.row("a4", "p4", "assistant", "Agua, luz y nutrientes."),  # rank omitted for a singleton reply
                self.row("p5", None, "prompter", "Pregunta con una respuesta preferida sintética."),
                self.row("a5-best", "p5", "assistant", "Respuesta preferida sintética.", rank=0, synthetic=True),
                self.row("a5-second", "p5", "assistant", "Alternativa inferior.", rank=1),
                self.row("en-user", None, "prompter", "What is photosynthesis?", language="en"),
                self.row("synthetic", None, "prompter", "Texto sintético excluido.", synthetic=True),
                self.row("unreviewed", None, "prompter", "Texto sin revisión.", review_result=False),
                self.row("deleted", None, "prompter", "Texto eliminado.", deleted=True),
            ]
        )

        report = self.convert()
        records = [
            json.loads(line)
            for line in self.output.read_text(encoding="utf-8").splitlines()
        ]

        self.assertEqual(report["output_records"], 3)
        self.assertEqual(report["rights_review_status"], "approved")
        self.assertEqual(report["source_counts"]["accepted_source_messages"], 10)
        self.assertEqual(report["source_counts"]["other_language"], 1)
        self.assertEqual(report["source_counts"]["synthetic_or_unknown"], 2)
        self.assertEqual(report["source_counts"]["unreviewed_or_rejected"], 1)
        self.assertEqual(report["source_counts"]["deleted_or_unknown"], 1)
        self.assertEqual(
            [item["id"] for item in records],
            ["oasst1-a0", "oasst1-a2", "oasst1-a4"],
        )
        self.assertEqual(
            records[0]["messages"],
            [
                {"role": "user", "content": "¿Qué es la fotosíntesis?"},
                {
                    "role": "assistant",
                    "content": "Es el proceso por el que las plantas convierten luz en energía.",
                },
            ],
        )
        self.assertEqual(
            [message["role"] for message in records[1]["messages"]],
            ["user", "assistant", "user", "assistant"],
        )
        self.assertEqual(
            records[1]["metadata"]["message_ids"],
            ["p0", "a0", "p1", "a2"],
        )
        self.assertEqual(records[1]["metadata"]["assistant_rank"], 0)
        self.assertIsNone(records[2]["metadata"]["assistant_rank"])
        self.assertNotIn("a1", json.dumps(records, ensure_ascii=False))
        self.assertNotIn("a3", json.dumps(records, ensure_ascii=False))
        self.assertNotIn("a5-second", json.dumps(records, ensure_ascii=False))
        self.assertEqual(report["source_counts"]["ranked_alternative_messages"], 3)

        registry = self.source_registry()
        source = next(
            item for item in registry["sources"]
            if item["id"] == "oasst1-human-conversations"
        )
        audit_manifest = {
            "schema_version": "orion-corpus-manifest-1",
            "corpus_id": "oasst-adapter-unit-test",
            "sources": [
                {
                    "id": source["id"],
                    "kind": "public_dataset",
                    "name": "OpenAssistant Conversations Dataset OASST1",
                    "uri": source["uri"],
                    "revision": source["revision"],
                    "license": source["declared_license"],
                    "rights_review": {
                        "status": "approved",
                        "reviewed_by": "fixture-reviewer",
                        "reviewed_at": "2026-12-29",
                        "evidence_uri": "https://example.invalid/rights-review-fixture",
                        "notes": "Unit-test fixture only.",
                    },
                }
            ],
        }
        manifest_path = self.root / "audit-manifest.json"
        manifest_path.write_text(json.dumps(audit_manifest), encoding="utf-8")
        audit_report = audit_corpus(
            manifest_path=manifest_path,
            input_path=self.output,
            output_dir=self.root / "audited",
        )
        self.assertEqual(audit_report["status"], "ready")
        self.assertEqual(audit_report["accepted_records"], 3)

    def test_filters_positive_or_unavailable_pii_without_promoting_lower_rank(self) -> None:
        self.write_registry(approved=True)
        self.write_input(
            [
                self.row("clean-user", None, "prompter", "¿Qué es una estrella?"),
                self.row("clean-assistant", "clean-user", "assistant", "Una esfera de plasma.", rank=0),
                self.row("pii-user", None, "prompter", "Pregunta con respuesta marcada PII."),
                self.row(
                    "pii-best",
                    "pii-user",
                    "assistant",
                    "Respuesta preferida con PII.",
                    rank=0,
                    pii_value=0.25,
                ),
                self.row(
                    "pii-lower",
                    "pii-user",
                    "assistant",
                    "Respuesta alternativa sin marca PII.",
                    rank=1,
                ),
                self.row(
                    "unknown-user",
                    None,
                    "prompter",
                    "Pregunta sin etiqueta PII verificable.",
                    include_pii_label=False,
                ),
                self.row("unknown-assistant", "unknown-user", "assistant", "Respuesta.", rank=0),
            ]
        )

        report = self.convert()
        records = [
            json.loads(line)
            for line in self.output.read_text(encoding="utf-8").splitlines()
        ]

        self.assertEqual([item["id"] for item in records], ["oasst1-clean-assistant"])
        self.assertEqual(report["source_counts"]["pii_flagged"], 1)
        self.assertEqual(report["source_counts"]["pii_signal_unavailable"], 1)
        self.assertEqual(
            report["rejected_conversations"]["filtered_ancestor:pii_signal_unavailable"],
            1,
        )
        serialized = json.dumps(records, ensure_ascii=False)
        for excluded in ("pii-best", "pii-lower", "unknown-user", "unknown-assistant"):
            self.assertNotIn(excluded, serialized)

    def test_rejects_invalid_pii_counts_or_duplicate_pii_labels(self) -> None:
        self.write_registry(approved=True)
        invalid_rows = [
            self.row("p0", None, "prompter", "Pregunta."),
            self.row(
                "a0",
                "p0",
                "assistant",
                "Respuesta.",
                rank=0,
                pii_count=0,
            ),
        ]
        self.write_input(invalid_rows)
        with self.assertRaisesRegex(OasstImportError, "no se generaron conversaciones"):
            self.convert()
        self.assertFalse(self.output.exists())

        self.output.unlink(missing_ok=True)
        duplicate = self.row(
            "a1",
            "p0",
            "assistant",
            "Respuesta duplicada.",
            rank=0,
        )
        duplicate["labels"] = [
            {"name": "pii", "value": 0.0, "count": 2},
            {"name": "pii", "value": 0.0, "count": 2},
        ]
        self.write_input([invalid_rows[0], duplicate])
        with self.assertRaisesRegex(OasstImportError, "no se generaron conversaciones"):
            self.convert()
        self.assertFalse(self.output.exists())

    def test_aborts_on_malformed_json_instead_of_omitting_a_possible_sibling(self) -> None:
        self.write_registry(approved=True)
        self.write_input(
            [
                self.row("p0", None, "prompter", "Pregunta"),
                self.row("a0", "p0", "assistant", "Respuesta.", rank=0),
            ]
        )
        with gzip.open(self.input, "at", encoding="utf-8") as output:
            output.write("{malformed json}\n")

        with self.assertRaisesRegex(OasstImportError, "JSON inválido"):
            self.convert()
        self.assertFalse(self.output.exists())

    def test_rejects_ambiguous_rank_zero_children_and_does_not_publish(self) -> None:
        self.write_registry(approved=True)
        self.write_input(
            [
                self.row("p0", None, "prompter", "Pregunta"),
                self.row("a0", "p0", "assistant", "Respuesta primera.", rank=0),
                self.row("a1", "p0", "assistant", "Respuesta segunda.", rank=0),
            ]
        )
        with self.assertRaisesRegex(OasstImportError, "no se generaron conversaciones"):
            self.convert()
        self.assertFalse(self.output.exists())

    def test_does_not_overwrite_an_existing_output(self) -> None:
        self.write_registry(approved=True)
        self.write_input(
            [
                self.row("p0", None, "prompter", "Pregunta"),
                self.row("a0", "p0", "assistant", "Respuesta.", rank=0),
            ]
        )
        self.output.write_text("preservar", encoding="utf-8")
        with self.assertRaisesRegex(OasstImportError, "no se sobrescribe"):
            self.convert()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "preservar")


if __name__ == "__main__":
    unittest.main()
