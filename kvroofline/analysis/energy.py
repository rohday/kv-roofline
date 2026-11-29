"""Energy per token in closed form (phase 1 plan, Section 4.4).

With k = K / B = C b s f the KV bytes read per request and step, e_h and e_s the HBM and
SRAM read energy per byte, e_c and e_d the energy per FLOP and per dequantization
operation, and P_static the leakage plus background power of all chips:

    E_tok = e_h W / B                                         weights, falls as 1/B
          + k [e_h (1 - h) + e_s h + e_d I_dq]                KV, independent of B
          + e_c (W + I_attn k)                                compute, independent of B
          + P_static t / B                                    static, proportional to t

The groups are those of `EnergyBreakdown.terms_per_token`. The step time t includes the
efficiency factor eta (t = tau W / (n BW eta)), so the static term scales as 1 / eta; with one efficiency per traffic class
(`step.scaled_times`) the weight-read time of the static term scales by 1 / eta_w and the KV-side time by 1 / eta_kv. As B grows
at fixed C the hit share h falls to 0 and the step time per request tends to
`max((W + I_kv k) / (P eta_c), k / (BW eta_kv)) / n`, so E_tok tends to `energy_floor`.
"""

from dataclasses import dataclass

from kvroofline.analysis.ratios import Ratios
from kvroofline.analysis.step import hit_share, step_time, uniform_efficiency
from kvroofline.cost.energy import GiB, PJ, sram_read_pj_per_bit
from kvroofline.cost.hbm import HBMConfig, hbm_config
from kvroofline.cost.params import NOMINAL, CostParams


@dataclass(frozen=True)
class EnergyTerms:
    """Energy per token in joules, grouped as in `EnergyBreakdown.terms_per_token`."""

    weights: float
    kv: float
    compute: float
    static: float

    @property
    def total(self) -> float:
        return self.weights + self.kv + self.compute + self.static


def hbm_energy_per_byte(r: Ratios, params: CostParams = NOMINAL, hbm: HBMConfig | None = None) -> float:
    """e_h in joules per byte, from the generation of `hbm` (default: the realization of the per-chip bandwidth)."""
    return 8 * (hbm or hbm_config(r.hw.hbm_bandwidth)).generation.read_pj_per_bit * params.hbm_read_energy_scale * PJ


def sram_energy_per_byte(r: Ratios, params: CostParams = NOMINAL) -> float:
    """e_s in joules per byte, at the per-chip SRAM capacity."""
    return 8 * sram_read_pj_per_bit(r.hw.sram_capacity, params) * PJ


def static_power(r: Ratios, params: CostParams = NOMINAL) -> float:
    """P_static: SRAM leakage plus HBM background power of all chips, in watts."""
    leak = params.sram_leak_w_per_gib * r.hw.sram_capacity * r.hw.n_chips / GiB if params.include_sram_leakage else 0.0
    background = params.hbm_bg_w_per_gib * r.hw.hbm_capacity * r.hw.n_chips / GiB if params.include_hbm_background else 0.0
    return leak + background


def energy_per_token(r: Ratios, params: CostParams = NOMINAL, hbm: HBMConfig | None = None) -> EnergyTerms:
    """Energy per token of the model's summed step time, with the HBM configuration `hbm` (see `hbm_energy_per_byte`)."""
    batch, w, k_step = r.batch, r.weight_bytes, r.kv_traffic_bytes
    h = hit_share(r)
    e_h, e_s = hbm_energy_per_byte(r, params, hbm), sram_energy_per_byte(r, params)
    return EnergyTerms(
        weights=e_h * w / batch,
        kv=(k_step * ((1 - h) * e_h + h * e_s) + r.dequant_intensity * k_step * params.deq_op_pj * PJ) / batch,
        compute=(batch * w + r.attn_intensity * k_step) * params.op_pj * PJ / batch,
        static=static_power(r, params) * step_time(r) / batch,
    )


def kv_bytes_per_request(r: Ratios) -> float:
    """k = K / B = C b s f."""
    return r.kv_traffic_bytes / r.batch


def energy_floor(r: Ratios, params: CostParams = NOMINAL) -> EnergyTerms:
    """Limit of the energy per token as B tends to infinity at the context, format and chip of `r`.

    The weight term vanishes and so does the SRAM hit share (F grows with B, S_SRAM does not).
    The remaining terms depend on s and f (through k) and on e_h, which is the statement that
    only compression or a lower energy per bit of the memory lowers the floor. The static term
    is P_static times the larger of the compute and HBM time per request, divided by the efficiency
    factor eta; n cancels.
    """
    k = kv_bytes_per_request(r)
    w = r.weight_bytes
    per_chip_static = static_power(r, params) / r.hw.n_chips
    if uniform_efficiency(r):
        time_per_request = max((w + r.kv_intensity * k) / r.hw.peak_flops, k / r.hw.hbm_bandwidth) / r.hw.efficiency
    else:
        time_per_request = max((w + r.kv_intensity * k) / (r.hw.peak_flops * r.hw.eta_compute), k / (r.hw.hbm_bandwidth * r.hw.eta_kv))
    return EnergyTerms(
        weights=0.0,
        kv=k * (hbm_energy_per_byte(r, params) + r.dequant_intensity * params.deq_op_pj * PJ),
        compute=(w + r.attn_intensity * k) * params.op_pj * PJ,
        static=per_chip_static * time_per_request,
    )


def energy_weights(r: Ratios, params: CostParams = NOMINAL) -> tuple[float, float]:
    """(w, kappa): joules per step on the weight side and on the KV side, valid while the step is memory-bound.

    The weight side is the weight reads, the weight FLOPs and the static energy of the
    weight-read time. The KV side is everything that scales with the KV bytes. Then
    E_step = w + kappa, and compression changes kappa only (see `compression_energy_reduction`).
    The static energy is P_static times the step time, which includes the efficiency factors (eta_w on the weight side, eta_kv on the KV side).
    """
    n = r.hw.n_chips
    bw_w, bw_kv = r.hw.hbm_bandwidth * r.hw.efficiency, r.hw.hbm_bandwidth * r.hw.eta_kv  # effective bandwidths, so that W / (n bw_w) is the weight-read time
    h, q = hit_share(r), r.hw.sram_bandwidth / r.hw.hbm_bandwidth
    e_h, e_s = hbm_energy_per_byte(r, params), sram_energy_per_byte(r, params)
    p_static = static_power(r, params)
    w_bytes, k = r.weight_bytes, r.kv_traffic_bytes
    weight_side = w_bytes * (e_h + r.batch * params.op_pj * PJ + p_static / (n * bw_w))
    kv_side = k * (
        (1 - h) * e_h
        + h * e_s
        + r.attn_intensity * params.op_pj * PJ
        + r.dequant_intensity * params.deq_op_pj * PJ
        + p_static * (1 - h + h / q) / (n * bw_kv)
    )
    return weight_side, kv_side


def compression_energy_reduction(base: Ratios, design: Ratios, params: CostParams = NOMINAL) -> float:
    """E_base / E_design = (w + kappa_base) / (w + kappa_design): the Amdahl form of the speedup with energy weights.

    Exact while both steps are memory-bound. Unlike the speedup, the KV-side energy of the
    design is not the baseline's divided by the byte reduction r: attention FLOPs scale with f
    but not with s, and dequantization adds FLOPs.
    """
    w, kappa_base = energy_weights(base, params)
    _, kappa_design = energy_weights(design, params)
    return (w + kappa_base) / (w + kappa_design)

