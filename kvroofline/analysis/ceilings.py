"""Speedup ceilings of the three interventions and of their combination (phase 1 plan, Section 4.3).

All speedups are ratios of step times (`step.py`) of the same workload. The baseline has
rho = K / W, hit share h0 and bandwidth ratio q = BW_SRAM / BW. The scalar functions are
the closed forms; `speedup` compares two designs through the exact step time, which is the
substitution of the changed terms into one step-time expression.

    higher HBM bandwidth (factor k)   S = k while memory-bound, at most the compute bound tau_0 / tau_c
    KV compression (reduction r)      S = (1 + rho) / (1 + rho / r), ceiling 1 + rho as r grows
    larger SRAM (hit share h)         S = tau_0 / (1 + rho - rho h (1 - 1/q))   (summed bound)

Here rho is the traffic ratio of the baseline (BF16, dense reads), and r = 1 / (s f) is
the byte reduction of the design relative to it.
"""

from kvroofline.analysis.design import Design, metrics
from kvroofline.analysis.ratios import Ratios
from kvroofline.analysis.step import bandwidth_ratio, compute_time_units, hit_share, normalized_step_time
from kvroofline.workload.model_params import ModelConfig


def byte_reduction(stored_size: float, read_fraction: float) -> float:
    """r = 1 / (s f): KV bytes read by the baseline divided by those read by the design."""
    return 1 / (stored_size * read_fraction)


def compression_speedup(rho: float, r: float) -> float:
    """S = (1 + rho) / (1 + rho / r), with both traffic terms memory-bound and the same SRAM hit share."""
    return (1 + rho) / (1 + rho / r)


def compression_ceiling(rho: float) -> float:
    """Limit of the compression speedup as r tends to infinity: 1 + rho. Weight traffic is not removed."""
    return 1 + rho


def baseline_time_units(r: Ratios, overlapped: bool = False) -> float:
    """tau_0 of the baseline, in units of W / (n BW)."""
    return normalized_step_time(
        r.traffic_ratio, hit_share(r), bandwidth_ratio(r), compute_time_units(r), overlapped
    )


def hbm_speedup(r: Ratios, k: float) -> float:
    """Speedup of multiplying the HBM bandwidth by k with SRAM unchanged (SRAM bandwidth does not scale).

    tau_mem(k) = (1 + rho (1 - h)) / k + rho h / q and tau_c does not change in absolute time.
    """
    rho, h, q = r.traffic_ratio, hit_share(r), bandwidth_ratio(r)
    tau_c = compute_time_units(r)
    before = max(tau_c, 1 + rho * (1 - h) + rho * h / q)
    after = max(tau_c, (1 + rho * (1 - h)) / k + rho * h / q)
    return before / after


def hbm_ceiling(r: Ratios, k: float) -> float:
    """min(k, tau_0 / tau_c): k while memory-bound, the compute bound beyond it. R / I when h = 0."""
    return min(k, baseline_time_units(r) / compute_time_units(r))


def sram_speedup(rho: float, h: float, q: float, h0: float = 0.0, overlapped: bool = False) -> float:
    """Speedup of raising the SRAM hit share from h0 to h at bandwidth ratio q, memory-bound."""
    tau = lambda hit: normalized_step_time(rho, hit, q, 0.0, overlapped)  # noqa: E731
    return tau(h0) / tau(h)


def sram_ceiling(rho: float, q: float, h0: float = 0.0, overlapped: bool = False) -> float:
    """Speedup at h = 1 (the whole KV cache in SRAM): (1 + rho - rho h0 (1 - 1/q)) / (1 + rho / q), summed bound.

    For h0 = 0 this is (1 + rho) / (1 + rho / q), at most q and approaching it as rho grows.
    """
    return sram_speedup(rho, 1.0, q, h0, overlapped)


def sram_gain_from_capacity(rho: float, sram_over_weights: float, baseline_sram_over_weights: float, q: float) -> float:
    """Summed-bound gain of S_SRAM = x W instead of x0 W: (1 + rho - x0 (1 - 1/q)) / (1 + rho - x (1 - 1/q)).

    Dense reads only (f = 1): the SRAM-served KV bytes are h K = min(F, S_SRAM), so h rho = min(rho, x). With
    sparse reads h K = f min(F, S_SRAM), and x and x0 would be replaced by f x and f x0. The gain depends
    on the SRAM size only through x = S_SRAM / W, and for a given x it falls as rho grows: its
    maximum over workloads is at F = S_SRAM (rho = x), where it equals (1 + x - x0 (1 - 1/q)) / (1 + x / q).
    """
    x, x0 = min(rho, sram_over_weights), min(rho, baseline_sram_over_weights)
    return (1 + rho - x0 * (1 - 1 / q)) / (1 + rho - x * (1 - 1 / q))


def sram_hit_share_for_gain(rho: float, q: float, gain: float, baseline_sram_over_weights: float = 0.0) -> float | None:
    """Hit share h needed for the summed-bound `gain`, or None if even h = 1 does not reach it.

    h rho (1 - 1/q) = (1 + rho) (1 - 1/G) + x0 (1 - 1/q) / G. For x0 = 0 this is
    h (1 - 1/q) = (1 + 1/rho) (1 - 1/G), at least 1 - 1/G. The baseline SRAM x0 = S_SRAM,0 / W is a dense-read
    quantity (with sparse reads it would be f x0); the h-forms with x0 = 0 hold for any reads.
    """
    h = ((1 + rho) * (1 - 1 / gain) + baseline_sram_over_weights * (1 - 1 / q) / gain) / (rho * (1 - 1 / q))
    return h if h <= 1 else None


def sram_bandwidth_ratio_for_gain(rho: float, gain: float, h: float = 1.0) -> float | None:
    """Smallest q giving the summed-bound `gain` at hit share h (x0 = 0), or None if no q does."""
    need = (1 + 1 / rho) * (1 - 1 / gain) / h  # required value of 1 - 1/q
    return 1 / (1 - need) if need < 1 else None


def combined_ceiling(r: Ratios, k: float) -> float:
    """Upper bound on the speedup of any design at HBM bandwidth factor k: KV traffic free, weights read at k BW.

    S <= min(k tau_0, tau_0 R / B): the weight read time is at least 1 / k and the weight FLOP time at least B / R.
    """
    tau_0 = baseline_time_units(r)
    return min(k * tau_0, tau_0 * r.ridge_point / r.batch)


def speedup(model: ModelConfig, context: int, batch: int, base: Design, design: Design) -> float:
    """Throughput of `design` over `base` for one workload, from the closed forms (combinations included)."""
    return metrics(model, context, batch, design).throughput / metrics(model, context, batch, base).throughput
