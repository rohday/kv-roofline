"""Added silicon area of a design relative to the baseline (baseline spec, Sections 8.2 and 9)."""

from dataclasses import dataclass

from kvroofline.memory.hardware import BASELINE, HardwareConfig
from kvroofline.workload.kv_formats import KVFormat
from kvroofline.cost.hbm import hbm_config
from kvroofline.cost.params import NOMINAL, CostParams

MiB = 2**20


@dataclass(frozen=True)
class AreaBreakdown:
    sram_mm2: float
    hbm_mm2: float
    dequant_mm2: float
    compute_die_mm2: float  # base die plus everything placed on it
    fits_reticle: bool

    @property
    def added_mm2(self) -> float:
        """Delta A: all added silicon, on the compute die or stacked on it."""
        return self.sram_mm2 + self.hbm_mm2 + self.dequant_mm2


def added_area(
    hw: HardwareConfig,
    kv_format: KVFormat,
    params: CostParams = NOMINAL,
    baseline: HardwareConfig = BASELINE,
) -> AreaBreakdown:
    """Area added to `baseline` to build `hw` and support `kv_format`.

    Negative values mean the design has less than the baseline (e.g. fewer HBM stacks).
    """
    sram = (hw.sram_capacity - baseline.sram_capacity) / MiB * params.sram_area_mm2_per_mib
    hbm = (
        hbm_config(hw.hbm_bandwidth).stacks - hbm_config(baseline.hbm_bandwidth).stacks
    ) * params.hbm_stack_area_mm2
    dequant = params.dequant_area_mm2 if kv_format.is_quantized else 0.0
    on_die = params.base_die_mm2 + hbm + dequant
    if not params.sram_stacked:
        on_die += max(0.0, sram)
    return AreaBreakdown(
        sram_mm2=sram,
        hbm_mm2=hbm,
        dequant_mm2=dequant,
        compute_die_mm2=on_die,
        fits_reticle=on_die <= params.reticle_mm2,
    )
