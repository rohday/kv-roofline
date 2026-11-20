"""Energy per generated token (baseline spec, Section 8.2)."""

import math
from dataclasses import dataclass

from kvroofline.memory.hardware import HardwareConfig
from kvroofline.memory.hierarchical_roofline import RooflineResult
from kvroofline.cost.hbm import HBMConfig, hbm_config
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

    batch: float  # tokens generated in the step: the batch size, or more with speculative decoding
    step_time: float  # s
    compute: float
    dequant: float
    sram_read: float
    hbm_read_weights: float
    hbm_read_kv: float
    sram_leakage: float
    hbm_background: float

    @property
    def hbm_read(self) -> float:
        return self.hbm_read_weights + self.hbm_read_kv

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

    def terms_per_token(self) -> dict[str, float]:
        """Energy per token in joules, grouped by what sets each term.

        'weights' is shared by the batch and falls as 1/B. 'kv' and 'compute'
        are paid by every request and do not fall with batch. 'static' is
        proportional to step time, so only its share from weight reads falls
        as 1/B; its share from KV reads and compute does not.
        """
        return {
            "weights": self.hbm_read_weights / self.batch,
            "kv": (self.hbm_read_kv + self.sram_read + self.dequant) / self.batch,
            "compute": self.compute / self.batch,
            "static": (self.sram_leakage + self.hbm_background) / self.batch,
        }

    @property
    def dominant_term(self) -> str:
        """Largest group in `terms_per_token`."""
        terms = self.terms_per_token()
        return max(terms, key=terms.get)

    @property
    def per_token(self) -> float:
        """E_tok in joules per generated token."""
        return self.total / self.batch

    @property
    def power(self) -> float:
        """Average power in watts over the step, summed over all chips."""
        return self.total / self.step_time


def step_energy(
    result: RooflineResult, hw: HardwareConfig, params: CostParams = NOMINAL, hbm: HBMConfig | None = None
) -> EnergyBreakdown:
    """Energy of the decode step in `result`, run on `hw`, using the summed time bound.

    `hw` is one chip. Per-byte and per-FLOP energies are those of one chip; the
    static terms (SRAM leakage and HBM background) are paid by all `hw.n_chips`
    chips for the whole step time. `hbm` is the realization of `hw`'s HBM bandwidth
    (default: `hbm_config(hw.hbm_bandwidth)`); its generation sets the energy per byte.
    """
    step = result.step
    t = result.t_summed
    hbm_j_per_byte = 8 * (hbm or hbm_config(hw.hbm_bandwidth)).generation.read_pj_per_bit * params.hbm_read_energy_scale * PJ
    return EnergyBreakdown(
        batch=step.tokens,  # energy per token divides by the tokens generated
        step_time=t,
        compute=(step.flops_dense + step.flops_attn + step.flops_state) * params.op_pj * PJ,
        dequant=step.ops_dequant * params.deq_op_pj * PJ,
        sram_read=8 * result.sram_kv_bytes * sram_read_pj_per_bit(hw.sram_capacity, params) * PJ,
        hbm_read_weights=step.weight_bytes * hbm_j_per_byte,
        # Recurrent state is per-request data like the KV cache; its reads and writes are charged at the HBM read energy.
        hbm_read_kv=(result.hbm_kv_bytes + step.state_traffic_bytes) * hbm_j_per_byte,
        # Leakage covers the KV-available SRAM only; the reserved share is the same in every design.
        sram_leakage=(
            params.sram_leak_w_per_gib * hw.sram_capacity * hw.n_chips / GiB * t if params.include_sram_leakage else 0.0
        ),
        hbm_background=(
            params.hbm_bg_w_per_gib * hw.hbm_capacity * hw.n_chips / GiB * t if params.include_hbm_background else 0.0
        ),
    )
