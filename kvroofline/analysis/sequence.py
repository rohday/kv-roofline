"""Bottleneck sequence: the order of C1, C2 and C3 for a model, batch size and KV format (phase 1 plan, Section 4.5)."""

import math
from dataclasses import dataclass

from kvroofline.analysis.boundaries import accuracy_context, capacity_context, crossover_context
from kvroofline.memory.hardware import BASELINE, HardwareConfig
from kvroofline.workload.kv_formats import KVFormat
from kvroofline.workload.model_params import ModelConfig
from kvroofline.workload.sparsity import QuestSparsity


@dataclass(frozen=True)
class BottleneckSequence:
    model: str
    batch: int
    kv_format: str
    token_budget: int  # 0 for dense reads
    c1: float | None  # None: the traffic ratio never reaches 1
    c2: float | None  # None: the weights alone do not fit
    c3_score_kept_098: float | None  # None: no published method reaches the score kept; inf: uncompressed
    c3_score_kept_095: float | None

    def order(self, score_kept: float = 0.98) -> tuple[str, ...]:
        """Boundaries sorted by context length. C3 is omitted when uncompressed; no evidence counts as 0."""
        c3 = {0.98: self.c3_score_kept_098, 0.95: self.c3_score_kept_095}[score_kept]
        values = {"C1": self.c1, "C2": self.c2, "C3": 0.0 if c3 is None else c3}
        present = {k: v for k, v in values.items() if v is not None and not math.isinf(v)}
        return tuple(sorted(present, key=present.get))


def bottleneck_sequence(
    model: ModelConfig,
    batch: int,
    kv_format: KVFormat,
    sparsity: QuestSparsity | None = None,
    hw: HardwareConfig = BASELINE,
    n_chips: int = 1,
) -> BottleneckSequence:
    """C1, C2 (on `n_chips` chips) and C3 (at a score kept of 0.98 and 0.95) of one model, batch size and KV format."""
    return BottleneckSequence(
        model=model.name,
        batch=batch,
        kv_format=kv_format.name,
        token_budget=0 if sparsity is None else sparsity.token_budget,
        c1=crossover_context(model, batch, kv_format, sparsity),
        c2=capacity_context(model, batch, kv_format, hw, n_chips),
        c3_score_kept_098=accuracy_context(kv_format, sparsity, score_kept=0.98),
        c3_score_kept_095=accuracy_context(kv_format, sparsity, score_kept=0.95),
    )
