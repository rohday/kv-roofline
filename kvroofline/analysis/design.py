"""A design and its metrics from the closed forms: the counterpart of one row of the sweep."""

from dataclasses import dataclass

from kvroofline.analysis.energy import EnergyTerms, energy_per_token
from kvroofline.analysis.ratios import Ratios, ratios
from kvroofline.analysis.step import limiter, step_time, throughput
from kvroofline.cost.area import added_area
from kvroofline.cost.hbm import HBMConfig
from kvroofline.cost.params import NOMINAL, CostParams
from kvroofline.memory.hardware import BASELINE, HardwareConfig
from kvroofline.workload.kv_formats import BF16, KVFormat
from kvroofline.workload.model_params import ModelConfig
from kvroofline.workload.sparsity import QuestSparsity


@dataclass(frozen=True)
class Design:
    """A memory configuration (`hw`, with its chip count) and a KV format.

    `hbm` is the generation and stack count of the HBM; by default it is the realization of `hw.hbm_bandwidth`
    (`hbm_config`), which sets the energy per byte and the area of the stacks.
    """

    kv_format: KVFormat = BF16
    sparsity: QuestSparsity | None = None
    hw: HardwareConfig = BASELINE
    hbm: HBMConfig | None = None


@dataclass(frozen=True)
class Metrics:
    ratios: Ratios
    step_time: float  # s
    throughput: float  # tokens/s, whole batch
    energy: EnergyTerms  # J per token
    power_w: float  # total over all chips
    added_area_mm2: float  # per chip
    feasible: bool
    limiter: str

    @property
    def energy_per_token(self) -> float:
        return self.energy.total


def metrics(
    model: ModelConfig,
    context: int,
    batch: int,
    design: Design,
    params: CostParams = NOMINAL,
    baseline: HardwareConfig = BASELINE,
) -> Metrics:
    """Throughput, energy per token, average power, added area and feasibility of `design` from the closed forms."""
    r = ratios(model, context, batch, design.kv_format, design.sparsity, design.hw)
    t = step_time(r)
    energy = energy_per_token(r, params, design.hbm)
    area = added_area(design.hw, design.kv_format, params, baseline, design.hbm)
    return Metrics(
        ratios=r,
        step_time=t,
        throughput=throughput(r),
        energy=energy,
        power_w=energy.total * batch / t,
        added_area_mm2=area.added_mm2,
        feasible=r.fits and area.fits_reticle,
        limiter=limiter(r),
    )
