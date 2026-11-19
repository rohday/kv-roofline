"""HBM configurations: a generation and a stack count (baseline spec, Section 7.2, decision D4).

Stacks are limited by die-edge length to `MAX_STACKS`. The bandwidth of a configuration is the stack count times the
bandwidth per stack of its generation (`HBMConfig.bandwidth`). `hbm_configurations` lists every configuration; the
extended grid sweeps all of them. The original grid names target bandwidths instead, and `hbm_config` realizes a
target with the oldest allowed generation that reaches it within the stack limit, so that bandwidth is bought first
with more stacks and then with a faster generation.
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
    def bandwidth(self) -> float:
        """B/s of all stacks."""
        return self.stacks * self.generation.stack_bandwidth

    @property
    def added_stacks(self) -> int:
        return self.stacks - BASELINE_STACKS


BASELINE_HBM = HBMConfig(HBM_GENERATIONS[0], BASELINE_STACKS)  # five HBM3 stacks, 3.35 TB/s


def hbm_configurations(
    generations: tuple[HBMGeneration, ...] = HBM_GENERATIONS, max_stacks: int = MAX_STACKS
) -> tuple[HBMConfig, ...]:
    """Every configuration of 1 to `max_stacks` stacks of each of `generations`, oldest generation first."""
    return tuple(HBMConfig(g, n) for g in sorted(generations, key=HBM_GENERATIONS.index) for n in range(1, max_stacks + 1))


def hbm_config(
    bandwidth: float,
    generations: tuple[HBMGeneration, ...] = HBM_GENERATIONS,
    max_stacks: int = MAX_STACKS,
) -> HBMConfig:
    """Oldest of `generations` and fewest stacks that reach `bandwidth` within `max_stacks`, whatever the order of `generations`."""
    for gen in sorted(generations, key=HBM_GENERATIONS.index):
        # The tolerance keeps 3.35 TB/s at exactly 5 HBM3 stacks despite floating-point rounding.
        stacks = max(1, math.ceil(bandwidth / gen.stack_bandwidth - 1e-9))
        if stacks <= max_stacks:
            return HBMConfig(gen, stacks)
    raise ValueError(f"{bandwidth / 1e12:.2f} TB/s needs more than {max_stacks} stacks of any allowed generation")


def can_realize(
    bandwidth: float,
    generations: tuple[HBMGeneration, ...] = HBM_GENERATIONS,
    max_stacks: int = MAX_STACKS,
) -> bool:
    """Whether `hbm_config` can reach `bandwidth` with these generations and stack limit."""
    try:
        hbm_config(bandwidth, generations, max_stacks)
    except ValueError:
        return False
    return True
