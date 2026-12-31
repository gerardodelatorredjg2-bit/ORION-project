"""Configuración verificable y presupuestos de memoria del decoder ORION v1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any, Mapping

CONFIG_SCHEMA = "orion-decoder-config-1"
MAX_U32 = (1 << 32) - 1
MAX_U64 = (1 << 64) - 1


class ArchitectureError(ValueError):
    """Configuración incompatible con el contrato ORION_DECODER_V1."""


@dataclass(frozen=True)
class DecoderArchitecture:
    """Dimensiones de ORION_DECODER_V1.

    RoPE intercalado, GQA, SwiGLU, RMSNorm pre-norm, embeddings atados y
    proyecciones sin bias. Las dimensiones de vocabulario/contexto duplican
    intencionalmente el manifiesto ORMF para validar que ambos coincidan.
    """

    schema_version: str
    vocabulary_size: int
    hidden_size: int
    layer_count: int
    query_heads: int
    kv_heads: int
    intermediate_size: int
    max_context: int
    rms_epsilon: float
    rope_theta: float
    rope_layout: str
    tied_embeddings: bool
    attention_bias: bool

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "DecoderArchitecture":
        if not isinstance(value, Mapping):
            raise ArchitectureError("architecture_config debe ser un objeto")
        required = set(cls.__dataclass_fields__)
        supplied = set(value)
        missing = sorted(required - supplied)
        extra = sorted(supplied - required)
        if missing or extra:
            details = []
            if missing:
                details.append("faltan campos: " + ", ".join(missing))
            if extra:
                details.append("campos desconocidos: " + ", ".join(extra))
            raise ArchitectureError("architecture_config: " + "; ".join(details))
        config = cls(**{key: value[key] for key in cls.__dataclass_fields__})
        config.validate()
        return config

    def validate(self) -> None:
        if self.schema_version != CONFIG_SCHEMA:
            raise ArchitectureError(f"schema_version debe ser {CONFIG_SCHEMA!r}")

        dimensions = {
            "vocabulary_size": self.vocabulary_size,
            "hidden_size": self.hidden_size,
            "layer_count": self.layer_count,
            "query_heads": self.query_heads,
            "kv_heads": self.kv_heads,
            "intermediate_size": self.intermediate_size,
            "max_context": self.max_context,
        }
        for name, value in dimensions.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ArchitectureError(f"{name} debe ser un entero positivo")
            if value > MAX_U32:
                raise ArchitectureError(f"{name} supera el límite u32 de ORMF")

        if self.hidden_size % self.query_heads != 0:
            raise ArchitectureError("hidden_size debe ser divisible por query_heads")
        head_dim = self.hidden_size // self.query_heads
        if head_dim % 2 != 0:
            raise ArchitectureError("head_dim debe ser par para RoPE")
        if self.query_heads % self.kv_heads != 0:
            raise ArchitectureError("query_heads debe ser múltiplo de kv_heads")

        for name, value in (
            ("rms_epsilon", self.rms_epsilon),
            ("rope_theta", self.rope_theta),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ArchitectureError(f"{name} debe ser numérico")
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ArchitectureError(f"{name} debe ser finito y positivo")

        if self.rope_layout != "interleaved":
            raise ArchitectureError("ORION_DECODER_V1 requiere rope_layout='interleaved'")
        if self.tied_embeddings is not True:
            raise ArchitectureError("ORION_DECODER_V1 requiere embeddings atados")
        if self.attention_bias is not False:
            raise ArchitectureError("ORION_DECODER_V1 no admite bias de atención")

        head_dim = self.hidden_size // self.query_heads
        kv_width = self.kv_heads * head_dim
        matrix_count = self.vocabulary_size * self.hidden_size + self.layer_count * (
            2 * self.hidden_size * self.hidden_size
            + 2 * kv_width * self.hidden_size
            + 3 * self.intermediate_size * self.hidden_size
        )
        norm_count = (2 * self.layer_count + 1) * self.hidden_size
        if matrix_count + norm_count > MAX_U64:
            raise ArchitectureError("parameter_count supera el límite u64")

    @property
    def head_dim(self) -> int:
        self.validate()
        return self.hidden_size // self.query_heads

    @property
    def kv_width(self) -> int:
        self.validate()
        return self.kv_heads * self.head_dim

    @property
    def matrix_shapes(self) -> tuple[tuple[str, int, int], ...]:
        """Matrices que guarda ORION; cada tupla es (nombre, filas, columnas)."""
        self.validate()
        shapes: list[tuple[str, int, int]] = [
            ("token_embeddings", self.vocabulary_size, self.hidden_size)
        ]
        for layer in range(self.layer_count):
            prefix = f"layers.{layer}."
            shapes.extend(
                (
                    (prefix + "query_projection", self.hidden_size, self.hidden_size),
                    (prefix + "key_projection", self.kv_width, self.hidden_size),
                    (prefix + "value_projection", self.kv_width, self.hidden_size),
                    (prefix + "attention_output", self.hidden_size, self.hidden_size),
                    (prefix + "gate_projection", self.intermediate_size, self.hidden_size),
                    (prefix + "up_projection", self.intermediate_size, self.hidden_size),
                    (prefix + "down_projection", self.hidden_size, self.intermediate_size),
                )
            )
        return tuple(shapes)

    @property
    def matrix_parameter_count(self) -> int:
        return sum(rows * columns for _, rows, columns in self.matrix_shapes)

    @property
    def norm_parameter_count(self) -> int:
        self.validate()
        # attention_norm + ffn_norm per layer, plus final_norm.
        return (2 * self.layer_count + 1) * self.hidden_size

    @property
    def parameter_count(self) -> int:
        count = self.matrix_parameter_count + self.norm_parameter_count
        if count > MAX_U64:
            raise ArchitectureError("parameter_count supera el límite u64")
        return count

    def memory_estimates(self) -> dict[str, int | float]:
        """Estimación de payload y buffers conocidos; no es una medición RSS."""
        self.validate()
        matrix_params = self.matrix_parameter_count
        norm_params = self.norm_parameter_count
        weight_f32 = (matrix_params + norm_params) * 4
        # El runtime conserva RMSNorm en F32 y lee matrices BF16 directamente.
        weight_bf16 = matrix_params * 2 + norm_params * 4

        packed_matrix_bytes = sum(
            (rows * columns + 4) // 5 for _, rows, columns in self.matrix_shapes
        )
        scale_rows = sum(rows for _, rows, _ in self.matrix_shapes)
        weight_ternary5 = packed_matrix_bytes + scale_rows * 4 + norm_params * 4

        kv_cache = (
            2 * self.layer_count * self.max_context * self.kv_width * 4
        )
        # Fórmula de DecoderModelScratch documentada en DECODER-MODEL.md.
        scratch = (
            4 * (6 * self.hidden_size + 2 * self.kv_width + 2 * self.intermediate_size)
            + 8 * self.max_context
        )
        logits = self.vocabulary_size * 4
        shared_buffers = kv_cache + scratch + logits

        return {
            "parameter_count": self.parameter_count,
            "matrix_parameter_count": matrix_params,
            "norm_parameter_count": norm_params,
            "matrix_count": len(self.matrix_shapes),
            "ternary5_scale_rows": scale_rows,
            "weight_bytes_f32": weight_f32,
            "weight_bytes_bf16": weight_bf16,
            "weight_bytes_ternary5": weight_ternary5,
            "kv_cache_bytes_f32": kv_cache,
            "scratch_bytes": scratch,
            "logits_bytes_f32": logits,
            "total_bytes_f32": weight_f32 + shared_buffers,
            "total_bytes_bf16": weight_bf16 + shared_buffers,
            "total_bytes_ternary5": weight_ternary5 + shared_buffers,
            "total_mib_f32": (weight_f32 + shared_buffers) / (1024 * 1024),
            "total_mib_bf16": (weight_bf16 + shared_buffers) / (1024 * 1024),
            "total_mib_ternary5": (weight_ternary5 + shared_buffers) / (1024 * 1024),
        }

    def to_mapping(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


ORION_CORE_0_5B_V1 = DecoderArchitecture(
    schema_version=CONFIG_SCHEMA,
    vocabulary_size=32_768,
    hidden_size=1_024,
    layer_count=30,
    query_heads=16,
    kv_heads=4,
    intermediate_size=4_096,
    max_context=2_048,
    rms_epsilon=1e-5,
    rope_theta=10_000.0,
    rope_layout="interleaved",
    tied_embeddings=True,
    attention_bias=False,
)


def main() -> int:
    ORION_CORE_0_5B_V1.validate()
    payload = {
        "model_id": "ORION-Core-0.5B-Base",
        "architecture_id": "ORION_DECODER_V1",
        "configuration": ORION_CORE_0_5B_V1.to_mapping(),
        "memory": ORION_CORE_0_5B_V1.memory_estimates(),
        "warning": (
            "Estimaciones de tensores/buffers conocidos; no incluyen runtime, "
            "allocator, tokenizer, SO ni otras aplicaciones. No equivalen a RSS."
        ),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
