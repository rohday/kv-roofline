"""Improvement per added mm2 and per added watt (phase 1 plan, Section 4.6). Reported only; not used for selection.

The common scale is the step intensity relative to the ridge point, iota = I_hbm / R, with I_hbm
the FLOP per HBM byte (KV bytes served by SRAM excluded) and R = P / BW of the design. While the
step is memory-bound the ratio of iota of a design to that of the baseline equals the speedup, up
to two effects of the KV format on the FLOP count: sparse reads remove attention FLOPs and
quantization adds dequantization FLOPs. Both quantities are reported.
"""

from dataclasses import dataclass

from kvroofline.analysis.design import Design, Metrics, metrics
from kvroofline.analysis.step import hbm_intensity
from kvroofline.cost.params import NOMINAL, CostParams
from kvroofline.workload.model_params import ModelConfig

def hbm_intensity_over_ridge(m: Metrics) -> float:
    """iota = I_hbm / R of a design, with I_hbm counting only the KV bytes that miss SRAM (`Ratios.intensity_over_ridge` counts all)."""
    return hbm_intensity(m.ratios) / m.ratios.ridge_point


def per_unit(delta: float, cost: float, tolerance: float = 1e-9) -> float | None:
    """delta / cost for an added cost, or None when the design adds no area (or power) or removes some.

    "Per added mm2" has no meaning for a design that removes area (fewer HBM stacks than the baseline), and the
    quotient of two negative numbers would read as a gain; the added area or power is reported next to it.
    """
    return None if cost <= tolerance else delta / cost


@dataclass(frozen=True)
class Improvement:
    speedup: float  # throughput of the design over the baseline
    iota_base: float
    iota_design: float
    energy_change_mj: float  # energy per token, design minus baseline
    added_area_mm2: float
    added_power_w: float  # average power, design minus baseline

    @property
    def intensity_gain(self) -> float:
        """iota of the design over iota of the baseline (equals the speedup up to FLOP changes, while memory-bound)."""
        return self.iota_design / self.iota_base

    @property
    def d_iota(self) -> float:
        return self.iota_design - self.iota_base

    @property
    def d_iota_per_mm2(self) -> float | None:
        return per_unit(self.d_iota, self.added_area_mm2)

    @property
    def speedup_gain_per_mm2(self) -> float | None:
        """(S - 1) per added mm2."""
        return per_unit(self.speedup - 1, self.added_area_mm2)

    @property
    def d_energy_per_mm2(self) -> float | None:
        """Change in energy per token (mJ) per added mm2."""
        return per_unit(self.energy_change_mj, self.added_area_mm2)

    @property
    def d_iota_per_w(self) -> float | None:
        return per_unit(self.d_iota, self.added_power_w)


def improvement(
    model: ModelConfig,
    context: int,
    batch: int,
    base: Design,
    design: Design,
    params: CostParams = NOMINAL,
) -> Improvement:
    """Improvement of `design` over `base` in one workload, from the closed forms. Area is `design` relative to `base`."""
    mb = metrics(model, context, batch, base, params, base.hw)
    md = metrics(model, context, batch, design, params, base.hw)
    return Improvement(
        speedup=md.throughput / mb.throughput,
        iota_base=hbm_intensity_over_ridge(mb),
        iota_design=hbm_intensity_over_ridge(md),
        energy_change_mj=(md.energy_per_token - mb.energy_per_token) * 1e3,
        added_area_mm2=md.added_area_mm2 - mb.added_area_mm2,
        added_power_w=md.power_w - mb.power_w,
    )


def sram_speedup_derivative(rho: float, h: float, q: float, footprint_bytes: float, tau_0: float) -> float:
    """dS / d(S_SRAM) per byte of SRAM for dense reads, summed bound, below saturation (h < 1): tau_0 rho (1 - 1/q) / (tau^2 F)."""
    tau = 1 + rho - rho * h * (1 - 1 / q)
    return tau_0 * rho * (1 - 1 / q) / (tau * tau * footprint_bytes)
