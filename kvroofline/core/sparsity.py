"""Query-aware KV sparsity (baseline spec, Section 6).

Sparsity reduces the KV bytes read per step but not the KV footprint, so it
changes traffic and not the SRAM-resident fraction.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class QuestSparsity:
    """Quest (Tang et al., 2024): per-page min/max keys, then the Top-K pages."""

    token_budget: int
    page_size: int = 16
    dense_layers: int = 2  # Quest leaves the first two layers dense

    def layer_fraction(self, context: int) -> float:
        """Fraction of one sparse layer's KV cache read: 1/S + K_tok / C, capped at 1."""
        return min(1.0, 1.0 / self.page_size + self.token_budget / context)

    def read_fraction(self, n_layers: int, context: int) -> float:
        """Fraction of the whole KV cache read per step, averaged over dense and sparse layers."""
        dense = min(self.dense_layers, n_layers)
        sparse = n_layers - dense
        return (dense + sparse * self.layer_fraction(context)) / n_layers
