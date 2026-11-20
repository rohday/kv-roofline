"""Regime boundaries in closed form (phase 1 plan, Sections 4.2 and 4.5).

C1  traffic crossover, rho = 1: KV traffic equals weight traffic.
C2  capacity wall, phi = 1: weights and KV cache just fit (per chip count).
C3  largest context inside the published accuracy range of the KV format.
    The compute boundary I = R is a boundary in batch and traffic ratio, and in context.

Contexts are real numbers; the sweep grid is 2K * 2^k. With the stored-size factor s(C) and
the read fraction f(C) of `ratios.py`, the KV bytes per request are piecewise rational in C:

    F / (B e) = G + beta C                     C above the residual window R (else 2 C)
    K / (B e) = (a + c k / C) (G + beta C)     Quest, C above 'k / (1 - 1/page)' (else K = F)

with e the KV elements per token, beta = b_eff / 8 bytes, G = R (2 - beta), a = (d + (L - d) / page) / L,
c = (L - d) / L and k the token budget. Setting K = rho W gives a quadratic in C per piece, solved in
`context_at_traffic_ratio`. For dense reads it is linear (the crossover of Singh, 2026).
"""

import math

from kvroofline.analysis.ratios import Ratios, ratios
from kvroofline.evidence.compression_range import (
    DEFAULT_FAMILY,
    DEFAULT_MIN_RETENTION,
    EVIDENCE,
    FAMILIES,
    MIN_RETENTIONS,
    published_range_label,
)
from kvroofline.memory.hardware import BASELINE, HardwareConfig
from kvroofline.workload.kv_formats import BF16, FULL_PRECISION_BYTES, KVFormat
from kvroofline.workload.model_params import ModelConfig
from kvroofline.workload.sparsity import QuestSparsity


def _stored_bytes_per_element(kv_format: KVFormat) -> float:
    """beta: stored bytes per KV element, including group metadata."""
    return (kv_format.effective_bits if kv_format.is_quantized else kv_format.bits) / 8


def _pieces(model: ModelConfig, kv_format: KVFormat, sparsity: QuestSparsity | None):
    """Pieces (lo, hi, G, beta, a, ck) of K / (B e) as a function of C, in bytes per KV element."""
    model.require_uniform("the closed-form boundaries")
    window = float(kv_format.residual_tokens) if kv_format.is_quantized else 0.0
    cap = sparsity.token_budget / (1 - 1 / sparsity.page_size) if sparsity is not None else 0.0
    cuts = sorted({0.0, window, cap}) + [math.inf]
    beta = _stored_bytes_per_element(kv_format)
    out = []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if kv_format.is_quantized and lo < window:
            g, b = 0.0, float(FULL_PRECISION_BYTES)  # inside the window every token is BF16
        else:
            g, b = window * (FULL_PRECISION_BYTES - beta), beta
        if sparsity is not None and lo >= cap:
            dense = min(sparsity.dense_layers, model.n_layers)
            a = (dense + (model.n_layers - dense) / sparsity.page_size) / model.n_layers
            ck = (model.n_layers - dense) / model.n_layers * sparsity.token_budget
        else:
            a, ck = 1.0, 0.0
        out.append((lo, hi, g, b, a, ck))
    return out


def context_at_traffic_ratio(
    model: ModelConfig,
    batch: int,
    kv_format: KVFormat = BF16,
    sparsity: QuestSparsity | None = None,
    traffic_ratio: float = 1.0,
) -> float | None:
    """Smallest context at which the traffic ratio reaches `traffic_ratio`, or None if it never does.

    traffic_ratio = 1 is C1. The context where the traffic ratio of a design is rho* is found the same way.
    """
    target = traffic_ratio * model.weight_bytes() / (batch * model.kv_elems_per_token)  # T = rho W / (B e)
    for lo, hi, g, beta, a, ck in _pieces(model, kv_format, sparsity):
        # (a + ck / C) (G + beta C) = T  <=>  a beta C^2 + (a G + ck beta - T) C + ck G = 0
        qa, qb, qc = a * beta, a * g + ck * beta - target, ck * g
        disc = qb * qb - 4 * qa * qc
        if disc < 0:
            continue
        roots = sorted(((-qb - math.sqrt(disc)) / (2 * qa), (-qb + math.sqrt(disc)) / (2 * qa)))
        for c in roots:
            if c > 0 and lo <= c < hi:
                return c
    return None


def crossover_context(
    model: ModelConfig, batch: int, kv_format: KVFormat = BF16, sparsity: QuestSparsity | None = None
) -> float | None:
    """C1: context at which KV traffic equals weight traffic (rho = 1). About W / (B b s f) when s and f are constant."""
    return context_at_traffic_ratio(model, batch, kv_format, sparsity, 1.0)


def capacity_context(
    model: ModelConfig,
    batch: int,
    kv_format: KVFormat = BF16,
    hw: HardwareConfig = BASELINE,
    n_chips: int = 1,
) -> float | None:
    """C2: context at which phi = 1 on `n_chips` chips, or None if the weights alone do not fit.

    Sparse reads do not change the footprint, so the wall does not depend on f. Compression moves it by about 1 / s.
    """
    free = n_chips * hw.hbm_capacity - model.weight_bytes()
    if free <= 0:
        return None
    target = free / (batch * model.kv_elems_per_token)  # bytes per KV element
    beta = _stored_bytes_per_element(kv_format)
    if kv_format.is_quantized:
        window = kv_format.residual_tokens
        if target <= window * FULL_PRECISION_BYTES:
            return target / FULL_PRECISION_BYTES
        return window + (target - window * FULL_PRECISION_BYTES) / beta
    return target / beta


def traffic_ratio_at_wall(model: ModelConfig, hw: HardwareConfig = BASELINE, n_chips: int = 1) -> float:
    """rho of a dense-read workload at the capacity wall: (n Cap - W) / W. Independent of s and of the batch size.

    On one chip Llama-3-70B has rho = 0.36 at the wall, below 1: its baseline is never KV-traffic-bound while it fits.
    """
    model.require_uniform("traffic_ratio_at_wall")
    return (n_chips * hw.hbm_capacity - model.weight_bytes()) / model.weight_bytes()


def compute_boundary_traffic_ratio(batch: int, kv_intensity: float, ridge: float) -> tuple[float, float] | None:
    """Interval (rho_low, rho_high) of traffic ratios at which I >= R, or None if it is empty.

    I >= R  <=>  B - R >= rho (R - I_kv). Because I_kv < R for every format studied, the interval
    is (0, (B - R) / (R - I_kv)) and it is not empty only if B > R. At a fixed context, rho grows with B,
    so some batch size is compute-bound only below the context `compute_context_limit`; beyond it
    no batch size is. If I_kv > R, the step is compute-bound at large rho as well.
    """
    if kv_intensity < ridge:
        return (0.0, (batch - ridge) / (ridge - kv_intensity)) if batch > ridge else None
    if batch >= ridge:
        return (0.0, math.inf)
    return ((ridge - batch) / (kv_intensity - ridge), math.inf) if kv_intensity > ridge else None


def compute_boundary_batch(r: Ratios) -> float | None:
    """Smallest batch size at which the step is compute-bound at the context of `r`, or None.

    Context and format are fixed, so rho = B rho_1 with rho_1 the traffic ratio of one request:
    B >= R / (1 - rho_1 (R - I_kv)), which exists only if rho_1 (R - I_kv) < 1 (C b s f (R - I_kv) < W).
    """
    rho_1 = r.traffic_ratio / r.batch
    denominator = 1 - rho_1 * (r.ridge_point - r.kv_intensity)
    return r.ridge_point / denominator if denominator > 0 else None


def compute_context_limit(
    model: ModelConfig,
    ridge: float,
    kv_format: KVFormat = BF16,
    sparsity: QuestSparsity | None = None,
    iterations: int = 4,
) -> float | None:
    """C_inf: the context above which no batch size is compute-bound, or None if I_kv >= R (no limit).

    As B grows at a fixed context, rho = B rho_1 and I tends to 1 / rho_1 + I_kv, which reaches R only if
    rho_1 (R - I_kv) < 1, that is C b s f (R - I_kv) < W. This is `context_at_traffic_ratio` at B = 1 for
    rho = 1 / (R - I_kv); I_kv depends on C through the residual window, so it is iterated. Compression
    (small s and f) raises C_inf, which is why compressed designs are compute-bound at long context.
    """
    context = 1e6
    for _ in range(iterations):
        i_kv = ratios(model, max(1, round(context)), 1, kv_format, sparsity).kv_intensity
        if i_kv >= ridge:
            return None
        context = context_at_traffic_ratio(model, 1, kv_format, sparsity, 1 / (ridge - i_kv))
        if context is None:
            return None
    return context


def compute_context_limit_fitting(
    model: ModelConfig,
    hw: HardwareConfig,
    kv_format: KVFormat = BF16,
    sparsity: QuestSparsity | None = None,
) -> float | None:
    """C_inf restricted to workloads that fit in the HBM of `hw.n_chips` chips, or None if there is none.

    The smallest compute-bound batch `compute_boundary_batch` grows with the context while the largest batch
    that fits, (n Cap - W) / F_1 with F_1 the footprint of one request, falls, so the largest context at which
    the first does not exceed the second is found by bisection. It is at most `compute_context_limit`.
    """
    def fits(context: int) -> bool:
        one = ratios(model, context, 1, kv_format, sparsity, hw)
        smallest = compute_boundary_batch(one)
        return smallest is not None and smallest <= (hw.n_chips * hw.hbm_capacity - one.weight_bytes) / one.kv_footprint_bytes

    upper = compute_context_limit(model, hw.peak_flops / hw.hbm_bandwidth, kv_format, sparsity)
    if upper is None or not fits(1):
        return None
    low, high = 1, math.ceil(upper)
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if fits(mid) else (low, mid)
    return float(low)


def compute_boundary_context(
    model: ModelConfig,
    batch: int,
    ridge: float,
    kv_format: KVFormat = BF16,
    sparsity: QuestSparsity | None = None,
    iterations: int = 4,
) -> float | None:
    """Largest context at which a step at batch `batch` is still compute-bound, or None.

    I >= R holds for rho <= (B - R) / (R - I_kv), so the boundary is `context_at_traffic_ratio` at that
    rho. I_kv depends on C through the residual window, so the boundary is iterated.
    """
    context = float("inf")
    for _ in range(iterations):
        probe = 1e6 if math.isinf(context) else max(1, round(context))
        interval = compute_boundary_traffic_ratio(batch, ratios(model, probe, batch, kv_format, sparsity).kv_intensity, ridge)
        if interval is None:
            return None
        context = context_at_traffic_ratio(model, batch, kv_format, sparsity, interval[1])
        if context is None:
            return None
    return context


def kv_over_hbm_switch_ratio(k: float, r: float) -> float | None:
    """Switch point rho*: traffic ratio above which KV compression (byte reduction r) beats a bandwidth factor k.

    (1 + rho) / (1 + rho / r) = k  gives  rho* = (k - 1) / (1 - k / r), for r > k (None otherwise) and
    both steps memory-bound with the same SRAM hit share. It tends to k - 1 as r grows, so it is
    1 only when k = 2.
    """
    return (k - 1) / (1 - k / r) if r > k else None


def best_byte_reduction(
    model: ModelConfig,
    context: int,
    kv_formats: tuple[KVFormat, ...],
    budgets: tuple[int, ...],
    score_kept: float | None = None,
) -> float:
    """Largest r = 1 / (s f) over the KV formats and Quest token budgets (and dense reads) at `context`.

    With `score_kept` only designs inside the published accuracy range at that score kept count; dense BF16 (r = 1)
    always does.
    """
    best = 1.0
    for kv_format in kv_formats:
        for sparsity in (None, *(QuestSparsity(b) for b in budgets)):
            if score_kept is not None and published_range_label(kv_format, sparsity, context, min_retention=score_kept) not in (
                "uncompressed",
                "within",
            ):
                continue
            r = ratios(model, context, 1, kv_format, sparsity)
            best = max(best, 1 / (r.stored_size * r.read_fraction))
    return best


def accuracy_context(
    kv_format: KVFormat,
    sparsity: QuestSparsity | None = None,
    family: str = DEFAULT_FAMILY,
    score_kept: float = DEFAULT_MIN_RETENTION,
) -> float | None:
    """C3: largest evidence context (tokens) of a published method at this setting or a more aggressive one.

    Returns infinity for an uncompressed design and None if no published method reaches `score_kept`.
    Quantization with sparse reads is covered only by the published combined result. As in
    `published_range_label`, the extent is the maximum over methods that are at least as aggressive.
    The extent is a bucket of the evidence grid (2048 * 2^k), not a continuous value.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
    if score_kept not in MIN_RETENTIONS:
        raise ValueError(f"score_kept must be one of {MIN_RETENTIONS}; got {score_kept!r}")
    quantized = kv_format.is_quantized
    if not quantized and sparsity is None:
        return math.inf
    bits = kv_format.effective_bits
    pool = [p for p in EVIDENCE if p.family == family]
    if quantized and sparsity is not None:
        pool = [p for p in pool if p.kind == "combined" and p.bits_effective <= bits and p.token_budget <= sparsity.token_budget]
    elif quantized:
        pool = [p for p in pool if p.kind == "quant" and p.bits_effective <= bits]
    else:
        pool = [p for p in pool if p.kind == "sparse" and p.token_budget <= sparsity.token_budget]
    extents = [p.extent(score_kept).max_context for p in pool]
    extents = [c for c in extents if c is not None]
    return float(max(extents)) if extents else None
