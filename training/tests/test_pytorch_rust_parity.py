from __future__ import annotations

import json
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch = None

from orion_training.architecture import CONFIG_SCHEMA, DecoderArchitecture
from orion_training.reference_decoder import build_reference_decoder


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = ROOT / "fixtures" / "orion-decoder-v1-parity.json"


def load_fixture() -> dict[str, object]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def parity_config() -> DecoderArchitecture:
    return DecoderArchitecture(
        schema_version=CONFIG_SCHEMA,
        vocabulary_size=270,
        hidden_size=4,
        layer_count=1,
        query_heads=2,
        kv_heads=1,
        intermediate_size=8,
        max_context=8,
        rms_epsilon=1e-5,
        rope_theta=10_000.0,
        rope_layout="interleaved",
        tied_embeddings=True,
        attention_bias=False,
    )


@unittest.skipIf(torch is None, "PyTorch is installed in the dedicated reference-trainer CI job")
class PyTorchRustParityFixtureTests(unittest.TestCase):
    def test_pytorch_reference_matches_committed_golden_logits(self) -> None:
        fixture = load_fixture()
        self.assertEqual(fixture["schema_version"], "orion-decoder-parity-1")
        config = parity_config()
        self.assertEqual(config.parameter_count, 1236)
        model = build_reference_decoder(config)
        model.eval()

        tensor_ids = fixture["tensor_ids"]
        assert isinstance(tensor_ids, dict)
        norm_names = {
            "final_norm.weight",
            "layers.0.attention_norm.weight",
            "layers.0.ffn_norm.weight",
        }
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                self.assertIn(name, tensor_ids, f"tensor sin ID en fixture: {name}")
                tensor_id = int(tensor_ids[name])
                if name in norm_names:
                    parameter.fill_(1.0)
                    continue
                indices = torch.arange(parameter.numel(), dtype=torch.int64)
                values = (
                    torch.remainder(tensor_id * 13 + indices * 7, 29) - 14
                ).to(torch.float32) * 0.01
                parameter.copy_(values.reshape(parameter.shape))

            prompt = torch.tensor([fixture["prompt"]], dtype=torch.long)
            logits = model(prompt)[0, -1].float()

        indices = torch.tensor(fixture["sampled_logit_indices"], dtype=torch.long)
        expected = torch.tensor(fixture["sampled_logits"], dtype=torch.float32)
        actual = logits.index_select(0, indices)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        self.assertEqual(int(torch.argmax(logits).item()), fixture["expected_greedy_token"])
        self.assertTrue(bool(torch.all(torch.isfinite(logits))))

        prefill_variants = fixture["prefill_variants"]
        self.assertEqual([item["context_len"] for item in prefill_variants], [1, 2, 3])
        for variant in prefill_variants:
            sequence = variant["sequence"]
            self.assertEqual(sequence, fixture["prompt"][: len(sequence)])
            self.assertEqual(variant["context_len"], len(sequence))
            with torch.no_grad():
                variant_logits = model(torch.tensor([sequence], dtype=torch.long))[0, -1].float()
            variant_expected = torch.tensor(variant["sampled_logits"], dtype=torch.float32)
            torch.testing.assert_close(
                variant_logits.index_select(0, indices),
                variant_expected,
                rtol=2e-5,
                atol=2e-6,
            )
            self.assertEqual(
                int(torch.argmax(variant_logits).item()),
                variant["expected_greedy_token"],
            )
            self.assertTrue(bool(torch.all(torch.isfinite(variant_logits))))

        incremental_steps = fixture["incremental_steps"]
        self.assertEqual(len(incremental_steps), 4)
        next_token = int(torch.argmax(logits).item())
        for step_index, step in enumerate(incremental_steps, start=1):
            sequence = step["sequence"]
            self.assertEqual(sequence[: len(fixture["prompt"])], fixture["prompt"])
            self.assertEqual(len(sequence), len(fixture["prompt"]) + step_index)
            self.assertEqual(step["context_len"], len(sequence))
            self.assertEqual(step["token_id"], next_token)
            self.assertEqual(sequence[-1], next_token)

            with torch.no_grad():
                step_logits = model(torch.tensor([sequence], dtype=torch.long))[0, -1].float()
            step_expected = torch.tensor(step["sampled_logits"], dtype=torch.float32)
            step_actual = step_logits.index_select(0, indices)
            torch.testing.assert_close(step_actual, step_expected, rtol=2e-5, atol=2e-6)
            next_token = int(torch.argmax(step_logits).item())
            self.assertEqual(next_token, step["expected_greedy_token"])
            self.assertTrue(bool(torch.all(torch.isfinite(step_logits))))

        self.assertEqual(len(fixture["prompt"]) + len(incremental_steps), config.max_context)

