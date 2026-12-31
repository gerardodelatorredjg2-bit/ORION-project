from __future__ import annotations

import unittest

from orion_training.architecture import (
    ArchitectureError,
    CONFIG_SCHEMA,
    DecoderArchitecture,
    ORION_CORE_0_5B_V1,
)


class DecoderArchitectureTests(unittest.TestCase):
    def test_orion_core_05b_configuration_has_exact_parameter_count(self) -> None:
        config = ORION_CORE_0_5B_V1
        config.validate()
        self.assertEqual(config.head_dim, 64)
        self.assertEqual(config.kv_width, 256)
        self.assertEqual(config.parameter_count, 489_747_456)
        self.assertEqual(config.matrix_parameter_count, 489_684_992)
        self.assertEqual(config.norm_parameter_count, 62_464)

    def test_memory_estimates_keep_norms_and_kv_cache_in_f32(self) -> None:
        memory = ORION_CORE_0_5B_V1.memory_estimates()
        self.assertEqual(memory["weight_bytes_bf16"], 979_619_840)
        self.assertEqual(memory["weight_bytes_ternary5"], 99_731_125)
        self.assertEqual(memory["kv_cache_bytes_f32"], 125_829_120)
        self.assertEqual(memory["scratch_bytes"], 75_776)
        self.assertEqual(memory["logits_bytes_f32"], 131_072)
        self.assertAlmostEqual(memory["total_mib_bf16"], 1054.435546875)
        self.assertAlmostEqual(memory["total_mib_ternary5"], 215.30827808380127)

    def test_rejects_query_kv_head_mismatch(self) -> None:
        value = ORION_CORE_0_5B_V1.to_mapping()
        value["kv_heads"] = 3
        with self.assertRaisesRegex(ArchitectureError, "múltiplo de kv_heads"):
            DecoderArchitecture.from_mapping(value)

    def test_rejects_unsupported_rope_layout_or_attention_bias(self) -> None:
        value = ORION_CORE_0_5B_V1.to_mapping()
        value["rope_layout"] = "split_half"
        with self.assertRaisesRegex(ArchitectureError, "interleaved"):
            DecoderArchitecture.from_mapping(value)

        value = ORION_CORE_0_5B_V1.to_mapping()
        value["attention_bias"] = True
        with self.assertRaisesRegex(ArchitectureError, "no admite bias"):
            DecoderArchitecture.from_mapping(value)

    def test_rejects_missing_or_unknown_configuration_fields(self) -> None:
        value = ORION_CORE_0_5B_V1.to_mapping()
        value.pop("rope_theta")
        with self.assertRaisesRegex(ArchitectureError, "faltan campos"):
            DecoderArchitecture.from_mapping(value)

        value = ORION_CORE_0_5B_V1.to_mapping()
        value["some_future_field"] = True
        with self.assertRaisesRegex(ArchitectureError, "campos desconocidos"):
            DecoderArchitecture.from_mapping(value)

    def test_schema_is_versioned(self) -> None:
        value = ORION_CORE_0_5B_V1.to_mapping()
        value["schema_version"] = "future-schema"
        with self.assertRaisesRegex(ArchitectureError, CONFIG_SCHEMA):
            DecoderArchitecture.from_mapping(value)

    def test_parameter_count_includes_embedding_tying_only_once(self) -> None:
        config = DecoderArchitecture(
            schema_version=CONFIG_SCHEMA,
            vocabulary_size=1024,
            hidden_size=64,
            layer_count=2,
            query_heads=4,
            kv_heads=2,
            intermediate_size=128,
            max_context=128,
            rms_epsilon=1e-5,
            rope_theta=10_000.0,
            rope_layout="interleaved",
            tied_embeddings=True,
            attention_bias=False,
        )
        self.assertEqual(config.parameter_count, 139_584)


if __name__ == "__main__":
    unittest.main()
