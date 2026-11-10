"""How a target HBM bandwidth is realized (baseline spec, Section 7.2, decision D4).

Stacks are limited by die-edge length to `MAX_STACKS`. A target bandwidth uses
the oldest generation that reaches it within that limit, so bandwidth is
bought first with more stacks and then with a faster generation.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class HBMGeneration:
    name: str
    stack_bandwidth: float  # B/s per stack
    read_pj_per_bit: float


# Ordered oldest to newest.
HBM_GENERATIONS = (
    HBMGeneration("HBM3", 3.35e12 / 5, 3.9),  # H100: 5 stacks give 3.35 TB/s; energy from HiKV's setup
    HBMGeneration("HBM3E", 1.0e12, 3.0),  # MemExplorer Table II
    HBMGeneration("HBM4", 2.0e12, 2.2),  # MemExplorer Table II
)

MAX_STACKS = 6  # die-edge limit for a reticle-sized die (MemExplorer, Eq. 1)
BASELINE_STACKS = 5  # H100


@dataclass(frozen=True)
class HBMConfig:
    generation: HBMGeneration
    stacks: int

    @property
    def added_stacks(self) -> int:
        return self.stacks - BASELINE_STACKS


def hbm_config(bandwidth: float) -> HBMConfig:
    """Oldest generation and fewest stacks that reach `bandwidth` within `MAX_STACKS`."""
    for gen in HBM_GENERATIONS:
        # The tolerance keeps 3.35 TB/s at exactly 5 HBM3 stacks despite floating-point rounding.
        stacks = max(1, math.ceil(bandwidth / gen.stack_bandwidth - 1e-9))
        if stacks <= MAX_STACKS:
            return HBMConfig(gen, stacks)
    raise ValueError(f"{bandwidth / 1e12:.2f} TB/s needs more than {MAX_STACKS} stacks of any generation")
