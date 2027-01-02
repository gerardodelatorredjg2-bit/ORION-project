from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

try:
    import torch
    from safetensors.torch import load_file
except ImportError:
    torch = None
    load_file = None

from orion_training.architecture import CONFIG_SCHEMA, DecoderArchitecture
from orion_training.orsq import (
    ORSQ_HEADER,
    ORSQ_HEADER_BYTES,
    ORSQ_MAGIC,
    ORSQ_RECORD_HEADER,
    ORSQ_VERSION,
)
from orion_training.train_decoder import TrainingError, train_decoder


def tiny_config() -> DecoderArchitecture:
    return DecoderArchitecture(
        schema_version=CONFIG_SCHEMA,
        vocabulary_size=300,
        hidden_size=64,
        layer_count=2,
        query_heads=4,
        kv_heads=2,
        intermediate_size=128,
        max_context=64,
        rms_epsilon=1e-5,
        rope_theta=10_000.0,
        rope_layout="interleaved",
        tied_embeddings=True,
        attention_bias=False,
    )


def write_orsq(path: Path, count: int, *, vocab_size: int = 300) -> dict[str, object]:
    body = bytearray()
    total_tokens = 0
    target_tokens = 0
    for index in range(count):
        tokens = [((index * 11 + offset + 1) % (vocab_size - 1)) + 1 for offset in range(6)]
        masks = [False, True, True, True, True, True]
        packed = bytearray((len(tokens) + 7) // 8)
        for mask_index, enabled in enumerate(masks):
            if enabled:
                packed[mask_index // 8] |= 1 << (mask_index % 8)
        body.extend(ORSQ_RECORD_HEADER.pack(len(tokens), len(packed)))
        body.extend(struct.pack(f"<{len(tokens)}I", *tokens))
        body.extend(packed)
        total_tokens += len(tokens)
        target_tokens += sum(masks)
    body_sha = hashlib.sha256(body).digest()
    header = ORSQ_HEADER.pack(
        ORSQ_MAGIC,
        ORSQ_VERSION,
        0,
        ORSQ_HEADER_BYTES,
        vocab_size,
        count,
        total_tokens,
        body_sha,
    )
    raw = header + body
    path.write_bytes(raw)
    return {
        "file": path.name,
        "sequences": count,
        "tokens": total_tokens,
        "target_tokens": target_tokens,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "body_sha256": body_sha.hex(),
    }


def load_checkpoint_tensors(directory: Path) -> dict[str, object]:
    index = json.loads(
        (directory / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    tensors: dict[str, object] = {}
    for shard_name in sorted(set(index["weight_map"].values())):
        tensors.update(load_file(str(directory / shard_name), device="cpu"))
    return tensors


@unittest.skipIf(torch is None, "PyTorch y Safetensors se prueban en el job CPU dedicado")
class TrainerTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.sequence_dir = self.root / "sequence-data"
        self.sequence_dir.mkdir()
        self.output_dir = self.root / "checkpoint"
        self.run_path = self.root / "run.json"
        self.preflight_path = self.root / "preflight.json"
        self.sequence_manifest_path = self.sequence_dir / "sequence-manifest.json"
        self.architecture = tiny_config()
        self.run_config = {
            "schema_version": "orion-training-run-1",
            "status": "approved",
            "run_id": "orion-trainer-fixture-run",
            "purpose": "sft",
            "approval": {
                "reviewed_by": "synthetic-test-reviewer",
                "reviewed_at": "2026-12-31",
                "evidence_uri": "local:synthetic-run-fixture",
                "notes": "Solo fixture sintético; no representa una aprobación real de datos.",
            },
            "model": {
                "model_id": "ORION-Core-Synthetic-Test",
                "family": "ORION-Core",
                "parameter_target": self.architecture.parameter_count,
                "architecture_id": "ORION_DECODER_V1",
                "architecture_config": {
                    "schema_version": CONFIG_SCHEMA,
                    "vocabulary_size": 300,
                    "hidden_size": 64,
                    "layer_count": 2,
                    "query_heads": 4,
                    "kv_heads": 2,
                    "intermediate_size": 128,
                    "max_context": 64,
                    "rms_epsilon": 1e-5,
                    "rope_theta": 10_000.0,
                    "rope_layout": "interleaved",
                    "tied_embeddings": True,
                    "attention_bias": False,
                },
                "tokenizer": {
                    "id": "orion-synthetic-tokenizer",
                    "sha256": "b" * 64,
                    "vocabulary_size": 300,
                },
            },
            "recipe": {
                "seed": 7,
                "sequence_length": 16,
                "micro_batch_size": 2,
                "gradient_accumulation_steps": 2,
                "epochs": 1.0,
                "learning_rate": 0.0001,
                "weight_decay": 0.01,
                "precision": "fp32",
            },
            "data": {
                "expected_corpus_id": "orion-synthetic-corpus",
                "training_splits": ["train"],
                "validation_split": "validation",
                "sealed_test_split": "test",
                "include_test_in_training": False,
            },
        }
        self.run_bytes = (
            json.dumps(self.run_config, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        ).encode("utf-8")
        self.run_path.write_bytes(self.run_bytes)
        self.train_info = write_orsq(self.sequence_dir / "train.orsq", 4)
        self.validation_info = write_orsq(self.sequence_dir / "validation.orsq", 2)
        # Deliberately malformed. A passing training run proves the trainer
        # does not open or parse this sealed test artifact.
        (self.sequence_dir / "test.orsq").write_bytes(b"sealed-test-must-not-be-opened")
        corpus_sha = "c" * 64
        audit_sha = "d" * 64
        source_train_sha = "e" * 64
        source_validation_sha = "f" * 64
        preflight = {
            "schema_version": "orion-training-preflight-1",
            "status": "ready_to_start",
            "run_id": self.run_config["run_id"],
            "model": {
                "model_id": self.run_config["model"]["model_id"],
                "family": "ORION-Core",
                "parameter_target": self.architecture.parameter_count,
                "architecture_id": "ORION_DECODER_V1",
                "tokenizer_id": "orion-synthetic-tokenizer",
                "tokenizer_sha256": "b" * 64,
                "vocabulary_size": 300,
            },
            "recipe": self.run_config["recipe"],
            "corpus_id": "orion-synthetic-corpus",
            "run_manifest_sha256": hashlib.sha256(self.run_bytes).hexdigest(),
            "corpus_manifest_sha256": corpus_sha,
            "audit_report_sha256": audit_sha,
            "checked_splits": {
                "train": {
                    "file": "train.jsonl",
                    "records": 4,
                    "sha256": source_train_sha,
                    "use": "training",
                },
                "validation": {
                    "file": "validation.jsonl",
                    "records": 2,
                    "sha256": source_validation_sha,
                    "use": "validation_only",
                },
            },
            "test_sealed": True,
            "training_started": False,
        }
        self.preflight_path.write_text(
            json.dumps(preflight, ensure_ascii=False, sort_keys=True, indent=2),
            encoding="utf-8",
        )
        self.sequence_manifest = {
            "schema_version": "orion-sequence-dataset-1",
            "tool_version": "0.1.0",
            "format": "ORSQ v1",
            "run_id": self.run_config["run_id"],
            "model_id": self.run_config["model"]["model_id"],
            "architecture_id": "ORION_DECODER_V1",
            "corpus_id": "orion-synthetic-corpus",
            "corpus_manifest_sha256": corpus_sha,
            "audit_report_sha256": audit_sha,
            "tokenizer_id": "orion-synthetic-tokenizer",
            "tokenizer_bundle_sha256": "b" * 64,
            "vocabulary_size": 300,
            "sequence_length": 16,
            "loss_mask_semantics": "bit i marks token[i] as a supervised target",
            "splits": {
                "train": {
                    **self.train_info,
                    "records": 4,
                    "source_file": "train.jsonl",
                    "source_sha256": source_train_sha,
                    "source_records": 4,
                },
                "validation": {
                    **self.validation_info,
                    "records": 2,
                    "source_file": "validation.jsonl",
                    "source_sha256": source_validation_sha,
                    "source_records": 2,
                },
            },
            "test_opened": False,
            "test_included": False,
        }
        self.sequence_manifest_path.write_text(
            json.dumps(self.sequence_manifest, ensure_ascii=False, sort_keys=True, indent=2),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _train(self, **overrides: object) -> dict[str, object]:
        options: dict[str, object] = {
            "run_manifest_path": self.run_path,
            "preflight_report_path": self.preflight_path,
            "sequence_manifest_path": self.sequence_manifest_path,
            "sequence_dir": self.sequence_dir,
            "output_dir": self.output_dir,
            "device_name": "cpu",
            "shuffle_buffer": 3,
        }
        options.update(overrides)
        return train_decoder(**options)

    def test_trains_one_step_evaluates_and_writes_safetensors_shards(self) -> None:
        report = self._train()
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["optimizer"], "AdamW")
        self.assertEqual(report["optimizer_steps"], 1)
        self.assertEqual(
            report["initializer"],
            "normal_std_0.02_residual_projections_scaled_1_sqrt_2_layers",
        )
        optimizer_groups = report["optimizer_parameter_groups"]
        self.assertEqual(
            optimizer_groups["decay_parameter_count"]
            + optimizer_groups["no_decay_parameter_count"],
            self.architecture.parameter_count,
        )
        self.assertEqual(optimizer_groups["no_decay_parameter_count"], 320)
        self.assertTrue(math.isfinite(report["train_loss"]))
        self.assertTrue(math.isfinite(report["validation_loss"]))
        self.assertFalse(report["test_opened"])
        self.assertFalse(report["test_included"])
        self.assertEqual(
            (self.sequence_dir / "test.orsq").read_bytes(),
            b"sealed-test-must-not-be-opened",
        )

        index = json.loads(
            (self.output_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(index["weight_map"]), 20)
        self.assertGreater(index["metadata"]["total_size"], 0)
        all_tensors = {}
        for shard_name in sorted(set(index["weight_map"].values())):
            all_tensors.update(load_file(str(self.output_dir / shard_name), device="cpu"))
        self.assertEqual(set(all_tensors), set(index["weight_map"]))
        self.assertIn("token_embeddings.weight", all_tensors)
        self.assertIn("final_norm.weight", all_tensors)
        self.assertNotIn("lm_head.weight", all_tensors)
        self.assertEqual(tuple(all_tensors["token_embeddings.weight"].shape), (300, 64))
        self.assertLess(float(all_tensors["token_embeddings.weight"].std()), 0.1)
        self.assertEqual(
            sum(tensor.numel() for tensor in all_tensors.values()),
            self.architecture.parameter_count,
        )
        saved_report = json.loads(
            (self.output_dir / "training-report.json").read_text(encoding="utf-8")
        )
        self.assertEqual(saved_report["provenance"]["train_orsq_sha256"], self.train_info["sha256"])

    def test_rejects_changed_run_manifest_before_creating_checkpoint(self) -> None:
        preflight = json.loads(self.preflight_path.read_text(encoding="utf-8"))
        preflight["run_manifest_sha256"] = "0" * 64
        self.preflight_path.write_text(json.dumps(preflight), encoding="utf-8")
        with self.assertRaisesRegex(TrainingError, "run manifest cambió"):
            self._train()
        self.assertFalse(self.output_dir.exists())

    def test_rejects_symlinked_sequence_directory(self) -> None:
        original = self.sequence_dir
        moved = self.root / "real-sequences"
        original.rename(moved)
        original.symlink_to(moved, target_is_directory=True)
        with self.assertRaisesRegex(TrainingError, "sequence_dir debe ser una carpeta"):
            self._train()
        self.assertFalse(self.output_dir.exists())

    def test_rejects_checkpoint_inside_sequence_directory(self) -> None:
        self.output_dir = self.sequence_dir / "checkpoint"
        with self.assertRaisesRegex(TrainingError, "no puede ubicarse dentro"):
            self._train()
        self.assertFalse(self.output_dir.exists())

    def test_rejects_changed_orsq_bytes_before_training(self) -> None:
        with (self.sequence_dir / "train.orsq").open("ab") as handle:
            handle.write(b"post-manifest mutation")
        with self.assertRaisesRegex(TrainingError, "tamaño de train.orsq cambió"):
            self._train()
        self.assertFalse(self.output_dir.exists())

    def test_refuses_to_overwrite_checkpoint_directory(self) -> None:
        self.output_dir.mkdir()
        with self.assertRaisesRegex(TrainingError, "ya existe"):
            self._train()


    def test_same_seed_reproduces_checkpoint_shards_and_restores_backend_settings(self) -> None:
        algorithms_before = torch.are_deterministic_algorithms_enabled()
        threads_before = torch.get_num_threads()
        first = self._train()
        first_hashes = first["checkpoint"]["shards"]
        first_losses = (first["train_loss"], first["validation_loss"])

        self.assertTrue(first["determinism"]["torch_deterministic_algorithms"])
        self.assertTrue(first["determinism"]["cudnn_deterministic"])
        self.assertFalse(first["determinism"]["cudnn_benchmark"])
        self.assertFalse(first["determinism"]["cudnn_allow_tf32"])
        self.assertFalse(first["determinism"]["cuda_matmul_allow_tf32"])
        self.assertEqual(first["determinism"]["torch_num_threads"], 1)
        self.assertEqual(first["determinism"]["cublas_workspace_config"], ":4096:8")
        self.assertEqual(torch.are_deterministic_algorithms_enabled(), algorithms_before)
        self.assertEqual(torch.get_num_threads(), threads_before)

        self.output_dir = self.root / "checkpoint-repeat"
        second = self._train()
        self.assertEqual(first_losses, (second["train_loss"], second["validation_loss"]))
        first_tensors = load_checkpoint_tensors(self.root / "checkpoint")
        second_tensors = load_checkpoint_tensors(self.output_dir)
        self.assertEqual(set(first_tensors), set(second_tensors))
        for name in sorted(first_tensors):
            self.assertTrue(
                torch.equal(first_tensors[name], second_tensors[name]),
                f"los pesos no son idénticos para {name}",
            )
        self.assertEqual(first["optimizer_steps"], second["optimizer_steps"])
        self.assertEqual(torch.are_deterministic_algorithms_enabled(), algorithms_before)
        self.assertEqual(torch.get_num_threads(), threads_before)


    def test_resume_restores_optimizer_scheduler_rng_and_exact_sampler_position(self) -> None:
        # Two optimizer steps per epoch: pause after the first, then resume.
        self.train_info = write_orsq(self.sequence_dir / "train.orsq", 8)
        preflight = json.loads(self.preflight_path.read_text(encoding="utf-8"))
        preflight["checked_splits"]["train"]["records"] = 8
        self.preflight_path.write_text(
            json.dumps(preflight, ensure_ascii=False, sort_keys=True, indent=2),
            encoding="utf-8",
        )
        self.sequence_manifest["splits"]["train"].update(
            {
                **self.train_info,
                "records": 8,
                "source_file": "train.jsonl",
                "source_sha256": "e" * 64,
                "source_records": 8,
            }
        )
        self.sequence_manifest_path.write_text(
            json.dumps(self.sequence_manifest, ensure_ascii=False, sort_keys=True, indent=2),
            encoding="utf-8",
        )

        resume_path = self.root / "orion-resume-state.pt"
        paused = self._train(resume_state_path=resume_path, max_steps=1)
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(paused["optimizer_steps"], 1)
        self.assertTrue(resume_path.is_file())

        # Tampered inputs are rejected before the checkpoint can be resumed.
        train_path = self.sequence_dir / "train.orsq"
        original_train_bytes = train_path.read_bytes()
        with train_path.open("ab") as handle:
            handle.write(b"tamper")
        self.output_dir = self.root / "must-not-exist"
        with self.assertRaisesRegex(TrainingError, "tamaño de train.orsq cambió"):
            self._train(resume_state_path=resume_path)
        self.assertFalse(self.output_dir.exists())
        train_path.write_bytes(original_train_bytes)

        self.output_dir = self.root / "resumed-checkpoint"
        resumed = self._train(resume_state_path=resume_path)
        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(resumed["optimizer_steps"], 2)
        self.assertEqual(resumed["resume_count"], 1)

        self.output_dir = self.root / "uninterrupted-checkpoint"
        uninterrupted = self._train()
        self.assertEqual(resumed["train_loss"], uninterrupted["train_loss"])
        self.assertEqual(resumed["validation_loss"], uninterrupted["validation_loss"])
        resumed_tensors = load_checkpoint_tensors(self.output_dir)
        uninterrupted_tensors = load_checkpoint_tensors(self.root / "uninterrupted-checkpoint")
        self.assertEqual(set(resumed_tensors), set(uninterrupted_tensors))
        for name in sorted(resumed_tensors):
            self.assertTrue(
                torch.equal(resumed_tensors[name], uninterrupted_tensors[name]),
                f"la reanudación cambió los pesos de {name}",
            )


if __name__ == "__main__":
    unittest.main()
