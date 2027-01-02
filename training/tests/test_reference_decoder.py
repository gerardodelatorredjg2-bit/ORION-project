from __future__ import annotations

import unittest

try:
    import torch
except ImportError:  # The minimal corpus/tokenizer CI job does not install PyTorch.
    torch = None

from orion_training.architecture import CONFIG_SCHEMA, DecoderArchitecture
from orion_training.reference_decoder import (
    ReferenceDecoderError,
    build_reference_decoder,
)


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


@unittest.skipIf(torch is None, "PyTorch is installed in the dedicated reference-trainer CI job")
class ReferenceDecoderTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261231)
        self.config = tiny_config()
        self.model = build_reference_decoder(self.config)
        self.model.eval()

    def test_parameter_count_and_logical_tensor_shapes_match_orion_config(self) -> None:
        self.assertEqual(
            self.model.trainable_parameter_count(),
            self.config.parameter_count,
        )
        shapes = self.model.orion_tensor_shapes()
        self.assertEqual(shapes["token_embeddings"], (300, 64))
        self.assertEqual(shapes["layers.0.query_projection"], (64, 64))
        self.assertEqual(shapes["layers.0.key_projection"], (32, 64))
        self.assertEqual(shapes["layers.0.value_projection"], (32, 64))
        self.assertEqual(shapes["layers.0.gate_projection"], (128, 64))
        self.assertEqual(shapes["layers.0.down_projection"], (64, 128))
        self.assertEqual(shapes["final_norm"], (64,))

        state = self.model.state_dict()
        self.assertIn("token_embeddings.weight", state)
        self.assertNotIn("lm_head.weight", state)
        self.assertFalse(any(name.endswith(".bias") for name in state))

    def test_forward_has_expected_shape_and_finite_logits(self) -> None:
        input_ids = torch.randint(0, self.config.vocabulary_size, (2, 12))
        logits = self.model(input_ids)
        self.assertEqual(tuple(logits.shape), (2, 12, self.config.vocabulary_size))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_multiple_seeds_and_context_lengths_have_finite_distinct_outputs(self) -> None:
        seeds = (7, 101, 20261231)
        context_lengths = (1, 2, 8, 32, 64)
        fingerprints = []

        for seed in seeds:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                model = build_reference_decoder(self.config)
            model.eval()
            seed_logits = None
            with torch.no_grad():
                for context_length in context_lengths:
                    input_ids = (
                        torch.arange(context_length, dtype=torch.long) + seed
                    ).remainder(self.config.vocabulary_size).unsqueeze(0)
                    logits = model(input_ids)
                    self.assertEqual(
                        tuple(logits.shape),
                        (1, context_length, self.config.vocabulary_size),
                    )
                    self.assertTrue(
                        bool(torch.all(torch.isfinite(logits))),
                        f"non-finite logits for seed={seed}, context={context_length}",
                    )
                    if context_length == self.config.max_context:
                        seed_logits = logits[0, -1].clone()
            self.assertIsNotNone(seed_logits)
            fingerprints.append(seed_logits)

        self.assertFalse(torch.allclose(fingerprints[0], fingerprints[1]))
        self.assertFalse(torch.allclose(fingerprints[1], fingerprints[2]))
        self.assertFalse(torch.allclose(fingerprints[0], fingerprints[2]))

    def test_causal_mask_prevents_future_tokens_from_affecting_past_logits(self) -> None:
        first = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]], dtype=torch.long)
        second = first.clone()
        second[0, 5:] = torch.tensor([101, 102, 103])
        with torch.no_grad():
            first_logits = self.model(first)
            second_logits = self.model(second)
        self.assertTrue(
            torch.allclose(
                first_logits[:, :5, :],
                second_logits[:, :5, :],
                atol=1e-6,
                rtol=1e-6,
            )
        )

    def test_padding_mask_prevents_pad_keys_from_affecting_valid_logits(self) -> None:
        short = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
        padded = torch.tensor([[10, 11, 12, 13, 0, 0, 0]], dtype=torch.long)
        valid = torch.tensor([[True, True, True, True, False, False, False]])
        with torch.no_grad():
            short_logits = self.model(short)
            padded_logits = self.model(padded, valid_mask=valid)
        max_difference = (short_logits - padded_logits[:, :4, :]).abs().max().item()
        self.assertLessEqual(
            max_difference,
            2e-5,
            f"padding changed valid logits; max absolute difference={max_difference}",
        )

    def test_rejects_left_or_noncontiguous_padding_masks(self) -> None:
        input_ids = torch.tensor([[0, 10, 11, 12]], dtype=torch.long)
        with self.assertRaisesRegex(ReferenceDecoderError, "padding a la derecha"):
            self.model(
                input_ids,
                valid_mask=torch.tensor([[False, True, True, True]]),
            )
        with self.assertRaisesRegex(ReferenceDecoderError, "contiguo"):
            self.model(
                input_ids,
                valid_mask=torch.tensor([[True, False, True, True]]),
            )

    def test_gradient_flows_through_all_decoder_blocks(self) -> None:
        self.model.train()
        input_ids = torch.randint(0, self.config.vocabulary_size, (1, 8))
        logits = self.model(input_ids)
        loss = logits.square().mean()
        loss.backward()
        missing = [
            name
            for name, parameter in self.model.named_parameters()
            if parameter.grad is None
        ]
        self.assertEqual(missing, [])

    def test_rejects_context_longer_than_model_configuration(self) -> None:
        input_ids = torch.ones((1, self.config.max_context + 1), dtype=torch.long)
        with self.assertRaisesRegex(ReferenceDecoderError, "contexto"):
            self.model(input_ids)


if __name__ == "__main__":
    unittest.main()
