"""Transformer configurations used in the study (baseline spec, Section 2.1).

Values are taken from each model's Hugging Face config.json; parameter counts
are from the model cards.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    n_params: float

    @property
    def kv_elems_per_token(self) -> int:
        """Key and value elements stored per token across all layers: 2 * L * H_kv * D_h."""
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim

    @property
    def attn_width(self) -> int:
        """Query width H_Q * D_h, the D in the attention FLOP count 4 * B * L * D * C."""
        return self.n_heads * self.head_dim

    def weight_bytes(self, bytes_per_weight: float = 2.0) -> float:
        return self.n_params * bytes_per_weight


LLAMA3_8B = ModelConfig(
    name="Llama-3-8B",
    n_layers=32,
    d_model=4096,
    n_heads=32,
    n_kv_heads=8,
    head_dim=128,
    n_params=8.03e9,
)

LLAMA3_70B = ModelConfig(
    name="Llama-3-70B",
    n_layers=80,
    d_model=8192,
    n_heads=64,
    n_kv_heads=8,
    head_dim=128,
    n_params=70.6e9,
)

MODELS = {m.name: m for m in (LLAMA3_8B, LLAMA3_70B)}
