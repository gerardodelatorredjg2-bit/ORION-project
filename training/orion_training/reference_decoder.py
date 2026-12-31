"""PyTorch reference implementation of ORION_DECODER_V1.

PyTorch is an optional training dependency. This module imports it lazily so
corpus auditing, tokenizer export and ORSQ preparation stay standard-library
tools and do not require PyTorch.
"""

from __future__ import annotations

import math
from typing import Any

from .architecture import ArchitectureError, DecoderArchitecture


class ReferenceDecoderError(ValueError):
    """Configuration or input shape is incompatible with ORION_DECODER_V1."""


def build_reference_decoder(config: DecoderArchitecture) -> Any:
    """Create a PyTorch decoder whose tensor shapes match the Rust ORION V1 loader.

    Weights are F32 master parameters. Linear layers have no bias. The LM head
    is tied to token_embeddings.weight; no independent output matrix exists.
    """
    if not isinstance(config, DecoderArchitecture):
        raise ReferenceDecoderError("config debe ser DecoderArchitecture")
    try:
        config.validate()
    except ArchitectureError as exc:
        raise ReferenceDecoderError(str(exc)) from exc

    try:
        import torch
        from torch import nn
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError(
            "falta PyTorch; instala training/requirements-trainer.txt"
        ) from exc

    class RMSNorm(nn.Module):
        def __init__(self, width: int, epsilon: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(width, dtype=torch.float32))
            self.epsilon = float(epsilon)

        def forward(self, hidden: Any) -> Any:
            original_dtype = hidden.dtype
            values = hidden.float()
            variance = torch.mean(values * values, dim=-1, keepdim=True)
            normalized = values * torch.rsqrt(variance + self.epsilon)
            return (normalized * self.weight).to(dtype=original_dtype)

    class DecoderLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            hidden = config.hidden_size
            head_dim = config.head_dim
            kv_width = config.kv_width
            intermediate = config.intermediate_size
            self.query_heads = config.query_heads
            self.kv_heads = config.kv_heads
            self.head_dim = head_dim
            self.group_size = config.query_heads // config.kv_heads

            self.attention_norm = RMSNorm(hidden, config.rms_epsilon)
            self.query_projection = nn.Linear(hidden, hidden, bias=False)
            self.key_projection = nn.Linear(hidden, kv_width, bias=False)
            self.value_projection = nn.Linear(hidden, kv_width, bias=False)
            self.attention_output = nn.Linear(hidden, hidden, bias=False)

            self.ffn_norm = RMSNorm(hidden, config.rms_epsilon)
            self.gate_projection = nn.Linear(hidden, intermediate, bias=False)
            self.up_projection = nn.Linear(hidden, intermediate, bias=False)
            self.down_projection = nn.Linear(intermediate, hidden, bias=False)

        def forward(self, hidden: Any, cos: Any, sin: Any, valid_mask: Any) -> Any:
            batch, sequence_length, _ = hidden.shape
            normalized = self.attention_norm(hidden)

            query = self.query_projection(normalized).view(
                batch, sequence_length, self.query_heads, self.head_dim
            ).transpose(1, 2)
            key = self.key_projection(normalized).view(
                batch, sequence_length, self.kv_heads, self.head_dim
            ).transpose(1, 2)
            value = self.value_projection(normalized).view(
                batch, sequence_length, self.kv_heads, self.head_dim
            ).transpose(1, 2)

            query = self._apply_interleaved_rope(query, cos, sin)
            key = self._apply_interleaved_rope(key, cos, sin)

            # Each KV head serves a consecutive group of query heads:
            # kv_head = query_head // (query_heads / kv_heads).
            key = key.repeat_interleave(self.group_size, dim=1)
            value = value.repeat_interleave(self.group_size, dim=1)

            scores = torch.matmul(query.float(), key.float().transpose(-2, -1))
            scores = scores * (1.0 / math.sqrt(self.head_dim))

            causal = torch.triu(
                torch.ones(
                    (sequence_length, sequence_length),
                    device=hidden.device,
                    dtype=torch.bool,
                ),
                diagonal=1,
            )
            scores = scores.masked_fill(causal[None, None, :, :], float("-inf"))
            if valid_mask is not None:
                scores = scores.masked_fill(
                    ~valid_mask[:, None, None, :],
                    float("-inf"),
                )

            probabilities = functional.softmax(scores, dim=-1)
            attended = torch.matmul(probabilities, value.float())
            attended = attended.transpose(1, 2).contiguous().view(
                batch, sequence_length, config.hidden_size
            )
            hidden = hidden + self.attention_output(attended.to(hidden.dtype))

            normalized = self.ffn_norm(hidden)
            gate = self.gate_projection(normalized)
            up = self.up_projection(normalized)
            feed_forward = self.down_projection(functional.silu(gate) * up)
            return hidden + feed_forward

        def _apply_interleaved_rope(self, values: Any, cos: Any, sin: Any) -> Any:
            original_dtype = values.dtype
            values = values.float()
            even = values[..., 0::2]
            odd = values[..., 1::2]
            rotated_even = even * cos - odd * sin
            rotated_odd = even * sin + odd * cos
            return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2).to(
                dtype=original_dtype
            )

    class OrionReferenceDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vocabulary_size = config.vocabulary_size
            self.hidden_size = config.hidden_size
            self.max_context = config.max_context
            self.query_heads = config.query_heads
            self.kv_heads = config.kv_heads
            self.head_dim = config.head_dim
            self.rope_theta = float(config.rope_theta)
            self.token_embeddings = nn.Embedding(
                config.vocabulary_size,
                config.hidden_size,
            )
            self.layers = nn.ModuleList(
                [DecoderLayer() for _ in range(config.layer_count)]
            )
            self.final_norm = RMSNorm(config.hidden_size, config.rms_epsilon)
            rope_indices = torch.arange(
                0,
                config.head_dim,
                2,
                dtype=torch.float32,
            )
            inverse_frequency = torch.pow(
                torch.tensor(self.rope_theta, dtype=torch.float32),
                -rope_indices / float(config.head_dim),
            )
            self.register_buffer(
                "rope_inverse_frequency",
                inverse_frequency,
                persistent=False,
            )

        def forward(self, input_ids: Any, valid_mask: Any = None) -> Any:
            if input_ids.ndim != 2:
                raise ReferenceDecoderError("input_ids debe tener forma [batch, sequence]")
            batch, sequence_length = input_ids.shape
            if batch < 1 or sequence_length < 1 or sequence_length > self.max_context:
                raise ReferenceDecoderError("longitud de entrada fuera del contexto configurado")
            if valid_mask is not None:
                if tuple(valid_mask.shape) != tuple(input_ids.shape):
                    raise ReferenceDecoderError("valid_mask debe tener la misma forma que input_ids")
                valid_mask = valid_mask.to(device=input_ids.device, dtype=torch.bool)
                if not bool(torch.all(valid_mask[:, 0])):
                    raise ReferenceDecoderError("valid_mask debe usar padding a la derecha")
                if sequence_length > 1:
                    left_padding_transition = (~valid_mask[:, :-1]) & valid_mask[:, 1:]
                    if bool(torch.any(left_padding_transition)):
                        raise ReferenceDecoderError("valid_mask debe usar padding contiguo a la derecha")

            positions = torch.arange(
                sequence_length,
                device=input_ids.device,
                dtype=torch.float32,
            )
            angles = torch.outer(positions, self.rope_inverse_frequency)
            cos = torch.cos(angles)[None, None, :, :]
            sin = torch.sin(angles)[None, None, :, :]

            hidden = self.token_embeddings(input_ids)
            for layer in self.layers:
                hidden = layer(hidden, cos, sin, valid_mask)
            hidden = self.final_norm(hidden)

            # Tied output head: the embedding table is also the LM projection.
            logits = functional.linear(hidden, self.token_embeddings.weight)
            return logits.float()

        def trainable_parameter_count(self) -> int:
            return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

        def orion_tensor_shapes(self) -> dict[str, tuple[int, ...]]:
            """Return the exact logical tensor names/shapes expected by ORION V1."""
            shapes: dict[str, tuple[int, ...]] = {
                "token_embeddings": (config.vocabulary_size, config.hidden_size),
                "final_norm": (config.hidden_size,),
            }
            for layer_index in range(config.layer_count):
                prefix = f"layers.{layer_index}."
                shapes.update(
                    {
                        prefix + "attention_norm": (config.hidden_size,),
                        prefix + "query_projection": (config.hidden_size, config.hidden_size),
                        prefix + "key_projection": (config.kv_width, config.hidden_size),
                        prefix + "value_projection": (config.kv_width, config.hidden_size),
                        prefix + "attention_output": (config.hidden_size, config.hidden_size),
                        prefix + "ffn_norm": (config.hidden_size,),
                        prefix + "gate_projection": (config.intermediate_size, config.hidden_size),
                        prefix + "up_projection": (config.intermediate_size, config.hidden_size),
                        prefix + "down_projection": (config.hidden_size, config.intermediate_size),
                    }
                )
            return shapes

    return OrionReferenceDecoder()
