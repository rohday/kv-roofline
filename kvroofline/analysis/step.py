"""Step time and throughput in closed form (phase 1 plan, Section 4.3).

Time is expressed in units of the weight-read time W / (n BW), so the model reduces to
the dimensionless ratios of `ratios.py`:

    tau_hbm = 1 + rho (1 - h)          HBM time: weights plus the KV bytes that miss SRAM
    tau_sram = rho h / q               SRAM time: the KV bytes that hit
    tau_c = (B + I_kv rho) / R         compute time
    tau = max(tau_c, tau_hbm + tau_sram)          summed bound (the model's throughput)
    tau = max(tau_c, tau_hbm, tau_sram)           overlapped bound

with the hit share h = min(1, n S_SRAM / F) of uniform access (the model without an
attention shape) and q = BW_SRAM / BW. The step time is t = tau W / (n BW eta).

With one efficiency per traffic class (`kvroofline.memory.efficiency`) the times are those of `scaled_times`: tau_hbm = 1 / eta_w +
rho (1 - h) / eta_kv, tau_sram = rho h / (q eta_kv), tau_c / eta_c, and t = tau W / (n BW). At equal efficiencies this is the
form above, and the step time keeps its expression (the rounding of a quotient is unchanged).
"""

from kvroofline.analysis.ratios import Ratios


def hit_share(r: Ratios) -> float:
    """h: share of KV bytes served from SRAM, min(1, n S_SRAM / F)."""
    if r.kv_footprint_bytes == 0:
        return 1.0
    return min(1.0, r.hw.sram_capacity * r.hw.n_chips / r.kv_footprint_bytes)


def bandwidth_ratio(r: Ratios) -> float:
    """q = BW_SRAM / BW_HBM."""
    return r.hw.sram_bandwidth / r.hw.hbm_bandwidth


def normalized_times(rho: float, h: float, q: float, compute: float) -> tuple[float, float, float]:
    """(tau_hbm, tau_sram, tau_c) from the traffic ratio, hit share, bandwidth ratio and tau_c."""
    return 1 + rho * (1 - h), rho * h / q, compute


def normalized_step_time(rho: float, h: float, q: float, compute: float, overlapped: bool = False) -> float:
    """tau: step time in units of W / (n BW), for the summed or the overlapped bound."""
    hbm, sram, comp = normalized_times(rho, h, q, compute)
    return max(comp, hbm, sram) if overlapped else max(comp, hbm + sram)


def uniform_efficiency(r: Ratios) -> bool:
    """The three class efficiencies of the chip are equal (every time scales by 1 / eta)."""
    return r.hw.eta_kv == r.hw.efficiency == r.hw.eta_compute


def scaled_times(r: Ratios) -> tuple[float, float, float]:
    """(tau_hbm, tau_sram, tau_c) at the class efficiencies, in units of W / (n BW): the weight read over eta_w, the KV bytes
    (HBM and SRAM) over eta_kv, compute over eta_c."""
    rho, h, q = r.traffic_ratio, hit_share(r), bandwidth_ratio(r)
    hw = r.hw
    return 1 / hw.efficiency + rho * (1 - h) / hw.eta_kv, rho * h / q / hw.eta_kv, compute_time_units(r) / hw.eta_compute


def compute_time_units(r: Ratios) -> float:
    """tau_c = (B + I_kv rho) / R."""
    return (r.batch + r.kv_intensity * r.traffic_ratio) / r.ridge_point


def step_time(r: Ratios, overlapped: bool = False) -> float:
    """Step time in seconds of the model's summed (or overlapped) bound, including the efficiency factor."""
    if not uniform_efficiency(r):
        hbm, sram, comp = scaled_times(r)
        tau = max(comp, hbm, sram) if overlapped else max(comp, hbm + sram)
        return tau * r.weight_bytes / (r.hw.n_chips * r.hw.hbm_bandwidth)
    tau = normalized_step_time(
        r.traffic_ratio, hit_share(r), bandwidth_ratio(r), compute_time_units(r), overlapped
    )
    return tau * r.weight_bytes / (r.hw.n_chips * r.hw.hbm_bandwidth) / r.hw.efficiency


def throughput(r: Ratios, overlapped: bool = False) -> float:
    """Tokens per second for the whole batch."""
    return r.batch / step_time(r, overlapped)


def limiter(r: Ratios) -> str:
    """Resource that sets the summed bound: 'compute', 'hbm' or 'sram' (as `RooflineResult.limiter`)."""
    if uniform_efficiency(r):
        hbm, sram, comp = normalized_times(r.traffic_ratio, hit_share(r), bandwidth_ratio(r), compute_time_units(r))
    else:
        hbm, sram, comp = scaled_times(r)
    if comp >= hbm + sram:
        return "compute"
    return "hbm" if hbm >= sram else "sram"


def hbm_intensity(r: Ratios) -> float:
    """FLOP per HBM byte, counting only the KV bytes that miss SRAM (as `RooflineResult.arithmetic_intensity`)."""
    rho, h = r.traffic_ratio, hit_share(r)
    return (r.batch + r.kv_intensity * rho) / (1 + rho * (1 - h))
