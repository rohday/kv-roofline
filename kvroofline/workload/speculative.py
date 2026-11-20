"""Speculative decoding (Phase 2 plan, Sections 4, item 7, and 5.7).

A drafter proposes `n_draft` tokens per request; one step of the target model
verifies the last accepted token and the drafted tokens, n_draft + 1 positions per
request. Weights and the KV cache are read once per step, so the FLOPs grow by
n_draft + 1 at the same bytes. With a per-token acceptance probability a, the
expected tokens accepted per step are (1 - a^(n+1)) / (1 - a) (Leviathan et al.,
2023), which equals n + 1 at a = 1 and 1 at n = 0.

The drafter is self-drafting (extra decoding heads or multi-token prediction, as in
DeepSeek-V3): `draft_params` parameters, run once per drafted token, so their bytes
are read n_draft times per step and they add 2 B n_draft draft_params FLOPs. The
default of 0 neglects the drafter.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SpeculativeDecoding:
    n_draft: int
    acceptance: float
    draft_params: float = 0.0

    def __post_init__(self):
        if self.n_draft < 0:
            raise ValueError("n_draft must be at least 0")
        if not 0.0 <= self.acceptance <= 1.0:
            raise ValueError("acceptance must be between 0 and 1")
        if self.draft_params < 0:
            raise ValueError("draft_params must be at least 0")

    @property
    def verified_positions(self) -> int:
        """Positions per request verified by one step of the target model: n_draft + 1."""
        return self.n_draft + 1

    @property
    def tokens_per_step(self) -> float:
        """Expected tokens accepted per request per step: (1 - a^(n+1)) / (1 - a)."""
        a, n = self.acceptance, self.n_draft
        return float(n + 1) if a == 1.0 else (1 - a ** (n + 1)) / (1 - a)
