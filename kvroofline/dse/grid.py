"""Design-space grid and area budgets (baseline spec, Sections 3 and 8.3).

Workload axes (model, context, batch) and the SRAM-bandwidth scenario are
held fixed while designs are compared; the remaining axes are the
interventions being compared.
"""

from dataclasses import dataclass, replace

from kvroofline.memory.efficiency import EfficiencyCase
from kvroofline.cost.hbm import HBM_GENERATIONS, MAX_STACKS, HBMConfig, HBMGeneration, can_realize, hbm_config, hbm_configurations
from kvroofline.workload.kv_formats import BF16, INT2_KIVI, INT4, INT8, KVFormat
from kvroofline.workload.model_params import LLAMA3_8B, LLAMA3_70B, ModelConfig
from kvroofline.workload.speculative import SpeculativeDecoding


# Powers of two, because tensor parallelism splits the attention heads evenly across chips.
CHIP_COUNTS = (1, 2, 4, 8)


def check_chip_count(n_chips: int) -> None:
    if n_chips not in CHIP_COUNTS:
        raise ValueError(f"n_chips must be one of {CHIP_COUNTS}; got {n_chips!r}")


@dataclass(frozen=True)
class SweepGrid:
    # Workload
    models: tuple[ModelConfig, ...] = (LLAMA3_8B, LLAMA3_70B)
    contexts: tuple[int, ...] = tuple(2048 * 2**k for k in range(8))  # 2K to 256K
    batches: tuple[int, ...] = (1, 4, 16, 64, 256)

    # Scenario (D3): SRAM bandwidth costs no area in the model, so designs are compared at a fixed value
    sram_bandwidths: tuple[float, ...] = (3.8e12, 5.5e12, 8e12, 16e12)

    # Interventions
    kv_formats: tuple[KVFormat, ...] = (BF16, INT8, INT4, INT2_KIVI)
    sparsity_budgets: tuple[int | None, ...] = (None, 1024, 2048, 4096)  # D6; None = dense
    sram_mib: tuple[float, ...] = (32, 37.5, 64, 128, 256, 512, 1024)  # 37.5 = baseline
    hbm_bandwidths: tuple[float, ...] = (1.5e12, 2.5e12, 3.35e12, 4.8e12, 6.0e12)

    # HBM: `hbm_bandwidths` name target bandwidths, each realized with the oldest of `hbm_generations` that reaches it
    # within `max_stacks` stacks (see `kvroofline.cost.hbm`). If `hbm_configs` is set it replaces them: every
    # configuration (generation and stack count) is one HBM point of the grid, with the bandwidth of its stacks.
    hbm_generations: tuple[HBMGeneration, ...] = HBM_GENERATIONS
    max_stacks: int = MAX_STACKS
    hbm_configs: tuple[HBMConfig, ...] | None = None

    # Chip: peak compute per chip (FLOP/s; default is the baseline's) and the number of chips every design is
    # evaluated on (a fixed system size, 1, 2, 4 or 8).
    peak_flops: tuple[float, ...] = (989e12,)
    n_chips: int = 1

    # Workload settings held fixed in one sweep (Phase 2 plan, Section 7, item 3): bytes per weight (2 for BF16, 1 for
    # FP8 weights) and speculative decoding (None: plain decoding). They are not sweep columns, so a sweep holds one setting.
    bytes_per_weight: float = 2.0
    speculative: SpeculativeDecoding | None = None
    # Accuracy evidence: True counts all evidence of the model's family (default); False only evidence measured on the
    # model itself (sensitivity case; `published_range_label_for_model`).
    evidence_transfer: bool = True
    # Efficiency of the traffic classes of every design (`kvroofline.memory.efficiency`); None: the efficiency of the baseline
    # hardware (1, the roofline bound).
    efficiency: EfficiencyCase | None = None

    def __post_init__(self):
        check_chip_count(self.n_chips)

    def hbm_options(self) -> tuple[tuple[float, HBMConfig], ...]:
        """The HBM points of the grid: bandwidth (B/s) and realization."""
        if self.hbm_configs is not None:
            return tuple((c.bandwidth, c) for c in self.hbm_configs)
        return tuple((bw, hbm_config(bw, self.hbm_generations, self.max_stacks)) for bw in self.hbm_bandwidths)

    def restricted(self, generations: tuple[str, ...], max_stacks: int) -> "SweepGrid":
        """The grid with the HBM points that the named generations reach within `max_stacks` stacks.

        With `hbm_configs` these are the configurations of those generations with at most `max_stacks` stacks. With
        target bandwidths they are the bandwidths that the allowed generations reach, each realized with the oldest.
        """
        allowed = tuple(g for g in HBM_GENERATIONS if g.name in generations)
        if self.hbm_configs is not None:
            return replace(self, hbm_configs=tuple(c for c in self.hbm_configs if c.generation in allowed and c.stacks <= max_stacks))
        reachable = tuple(bw for bw in self.hbm_bandwidths if can_realize(bw, allowed, max_stacks))
        return replace(self, hbm_bandwidths=reachable, hbm_generations=allowed, max_stacks=max_stacks)

    @property
    def designs_per_workload(self) -> int:
        return (
            len(self.sram_bandwidths)
            * len(self.peak_flops)
            * len(self.kv_formats)
            * len(self.sparsity_budgets)
            * len(self.sram_mib)
            * len(self.hbm_options())
        )

    @property
    def size(self) -> int:
        return len(self.models) * len(self.contexts) * len(self.batches) * self.designs_per_workload


# The grid of the first sweep: five target bandwidths up to 6 TB/s, one chip, baseline peak compute.
DEFAULT_GRID = SweepGrid()

# Every HBM configuration: HBM3, HBM3E and HBM4 with 1 to 6 stacks (0.67 to 12 TB/s; 2, 4 and 6 TB/s occur in two
# generations), one chip unless `n_chips` is set.
EXTENDED_GRID = replace(DEFAULT_GRID, hbm_bandwidths=(), hbm_configs=hbm_configurations())

AREA_BUDGETS_MM2 = (50.0, 100.0, 200.0, 400.0)  # D5
