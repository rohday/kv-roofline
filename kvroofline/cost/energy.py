"""Energy per generated token (baseline spec, Section 8.2)."""

import math
from dataclasses import dataclass

from kvroofline.core.hardware import HardwareConfig
from kvroofline.core.hierarchical_roofline import RooflineResult
from kvroofline.cost.hbm import hbm_config
from kvroofline.cost.params import NOMINAL, CostParams

MiB = 2**20
GiB = 2**30
PJ = 1e-12


def sram_read_pj_per_bit(capacity_bytes: float, params: CostParams = NOMINAL) -> float:
    """SRAM read energy at a given capacity: power law through the two reference points.

    Larger SRAMs have longer wires, so energy per bit grows with capacity. The
    fit is extrapolated outside the reference range.
    """
    if capacity_bytes <= 0:
        return 0.0
    (s0, e0), (s1, e1) = params.sram_read_ref_pj_per_bit
    exponent = math.log(e1 / e0) / math.log(s1 / s0)
    return e0 * (capacity_bytes / MiB / s0) ** exponent


@dataclass(frozen=True)
class EnergyBreakdown:
    """Energy of one decode step for the whole batch, in joules."""

    batch: int
    step_time: float  # s
    compute: float
    dequant: float
    sram_read: float
    hbm_read: float
    sram_leakage: float
    hbm_background: float

    @property
    def total(self) -> float:
        return (
            self.compute
            + self.dequant
            + self.sram_read
            + self.hbm_read
            + self.sram_leakage
            + self.hbm_background
        )

    @property
    def per_token(self) -> float:
        """E_tok in joules per generated token."""
        return self.total / self.batch

    @property
    def power(self) -> float:
        """Average power in watts over the step."""
        return self.total / self.step_time


def step_energy(
    result: RooflineResult, hw: HardwareConfig, params: CostParams = NOMINAL
) -> EnergyBreakdown:
    """Energy of the decode step in `result`, run on `hw`, using the summed time bound."""
    step = result.step
    t = result.t_summed
    hbm = hbm_config(hw.hbm_bandwidth)
    return EnergyBreakdown(
        batch=step.batch,
        step_time=t,
        compute=(step.flops_dense + step.flops_attn) * params.op_pj * PJ,
        dequant=step.ops_dequant * params.deq_op_pj * PJ,
        sram_read=8 * result.sram_kv_bytes * sram_read_pj_per_bit(hw.sram_capacity, params) * PJ,
        hbm_read=8 * result.hbm_bytes * hbm.generation.read_pj_per_bit * PJ,
        # Leakage covers the KV-available SRAM only; the reserved share is the same in every design.
        sram_leakage=(
            params.sram_leak_w_per_gib * hw.sram_capacity / GiB * t if params.include_sram_leakage else 0.0
        ),
        hbm_background=(
            params.hbm_bg_w_per_gib * hw.hbm_capacity / GiB * t if params.include_hbm_background else 0.0
        ),
    )
