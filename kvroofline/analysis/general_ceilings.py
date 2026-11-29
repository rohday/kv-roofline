"""Speedups, ceilings and switch points of each intervention for any model (Phase 2 plan, Sections 5.2, 5.3, 5.7 to 5.9).

Generalizes `ceilings.py` and the switch point of `boundaries.py` (both unchanged) to the ratios of
`general.py`. The traffic ratio splits into the KV part and the recurrent-state part,

    rho = rho_kv + rho_rec,   rho_kv = K / W_r,   rho_rec = 2 S / W_r,

because KV compression and SRAM act on the KV cache only: weights and recurrent state are neither
compressed nor held in SRAM. With M the HBM bytes of the step and F the FLOPs, the flat roofline
time is t = M max(I / P, 1 / BW), which gives the forms below. Each reduces to its Phase 1 form for
rho_rec = 0.

    KV compression (byte reduction r)  S = (1 + rho) / (1 + rho_kv / r + rho_rec)       memory-bound
                                       ceiling (r -> inf): (1 + rho) / (1 + rho_rec)
    HBM bandwidth factor k             S = max(I, R) / max(I, R / k)                   exact
                                       ceiling (k -> inf): max(1, R / I)
    switch point (compression = HBM)   rho_kv* = (k - 1)(1 + rho_rec) / (1 - k / r),  r > k
    speculative decoding               S = tau max(I_0, R) / max(I_1, R)               exact (bytes unchanged)
    SRAM, best case over context       G = (1 + rho_rec + x - x0 (1 - 1/q)) / (1 + rho_rec + x / q)
                                       x = S_SRAM / W_r, dense reads, memory-bound

The HBM ceiling is the cap of plan Section 5.3: when attention is close to the ridge (latent
attention, I_kv = 241.8 FLOP/B for DeepSeek-V3) and KV traffic dominates (I is a weighted mean of
the weight side and I_kv, so this needs rho well above 1), I approaches R and faster HBM gains little. The
speculative form answers plan Section 5.7: while both steps are memory-bound the speedup is tau, the
expected tokens accepted per step; once n_v I passes R it falls to tau R / I_1. The SRAM form
answers plan Section 5.9: x grows as the weights shrink (small models, FP8 weights).

Efficiency. With eta_w for the weight bytes and eta_kv for the KV and state bytes (`kvroofline.memory.efficiency`) the memory time of
the step is (W_r / eta_w)(1 + kappa rho) / (n BW) with kappa = eta_w / eta_kv: the forms above hold on the effective ratios kappa rho_kv
and kappa rho_rec. The switch point is then crossed at rho_kv* / kappa, so the context at which it is crossed scales by about
eta_kv / eta_w (exactly so when rho_rec = 0 and rho_kv is proportional to the context). The HBM forms use the effective ridge point
(`GeneralRatios.effective_ridge_point`). Everything is unchanged at kappa = 1.
"""

from kvroofline.analysis.general import GeneralRatios


def traffic_split(r: GeneralRatios) -> tuple[float, float]:
    """(rho_kv, rho_rec): KV traffic and recurrent-state traffic over the weight bytes read."""
    return r.kv_traffic / r.weight_read, r.state_traffic / r.weight_read


def compression_speedup(r: GeneralRatios, byte_reduction: float) -> float:
    """Memory-bound speedup of reading the KV cache with `byte_reduction` times fewer bytes."""
    rho_kv, rho_rec = traffic_split(r)
    return (1 + rho_kv + rho_rec) / (1 + rho_kv / byte_reduction + rho_rec)


def compression_ceiling(r: GeneralRatios) -> float:
    """Limit of the compression speedup as the byte reduction grows: (1 + rho) / (1 + rho_rec)."""
    rho_kv, rho_rec = traffic_split(r)
    return (1 + rho_kv + rho_rec) / (1 + rho_rec)


def hbm_speedup(r: GeneralRatios, k: float) -> float:
    """Speedup of k times the HBM bandwidth at the flat roofline: max(I, R) / max(I, R / k), with the effective ridge point."""
    i, ridge = r.intensity, r.effective_ridge_point
    return max(i, ridge) / max(i, ridge / k)


def hbm_ceiling(r: GeneralRatios) -> float:
    """Limit of the HBM speedup as k grows: max(1, R / I). Small when I is close to R."""
    return max(1.0, r.effective_ridge_point / r.intensity)


def switch_point(k: float, byte_reduction: float, rho_rec: float = 0.0, kappa: float = 1.0) -> float | None:
    """rho_kv above which KV compression beats an HBM bandwidth factor k, both memory-bound:
    (k - 1)(1 + kappa rho_rec) / (kappa (1 - k / r)), for r > k (None otherwise). Recurrent state raises it.
    kappa = eta_w / eta_kv: the form holds on kappa rho_kv, so the threshold on rho_kv is the kappa = 1 value over kappa."""
    if byte_reduction <= k:
        return None
    return (k - 1) * (1 + kappa * rho_rec) / (kappa * (1 - k / byte_reduction))


def speculative_speedup(plain: GeneralRatios, speculative: GeneralRatios) -> float:
    """Throughput of speculative decoding over plain decoding of the same workload:
    tau H_0 max(I_0, R) / (H_1 max(I_1, R)), with H the bytes read per step (W_r + K + K_rec).

    Exact at the flat roofline. For a dense model speculation verifies more positions at the same bytes
    (H_1 = H_0), so the speedup is tau max(I_0, R) / max(I_1, R). For a mixture of experts every verified
    position is routed, so more distinct experts are read (H_1 > H_0) and the memory-bound speedup is
    tau H_0 / H_1 < tau.
    """
    if speculative.ridge_point != plain.ridge_point:
        raise ValueError("compare on the same hardware")
    ridge = plain.ridge_point
    h0 = plain.weight_read + plain.kv_traffic + plain.state_traffic
    h1 = speculative.weight_read + speculative.kv_traffic + speculative.state_traffic
    return speculative.tokens_per_request * h0 * max(plain.intensity, ridge) / (h1 * max(speculative.intensity, ridge))


def sram_gain_ceiling(r: GeneralRatios, sram_bytes: float, baseline_sram_bytes: float, q: float) -> float:
    """Largest SRAM gain over contexts, dense reads, memory-bound, for the weights and state of `r`'s model and batch:
    (1 + rho_rec + x - x0 (1 - 1/q)) / (1 + rho_rec + x / q), x = S_SRAM / W_r, reached where the KV footprint equals S_SRAM.

    SRAM holds part of the KV cache only; `q` is the SRAM-to-HBM bandwidth ratio. Uses the weights read
    (W_r, which depends on the batch for MoE) and the recurrent state of `r`, which do not depend on the context.
    """
    n = r.hw.n_chips
    x, x0 = n * sram_bytes / r.weight_read, n * baseline_sram_bytes / r.weight_read
    rho_rec = r.state_traffic / r.weight_read
    return (1 + rho_rec + x - x0 * (1 - 1 / q)) / (1 + rho_rec + x / q)
