"""Governing ratios and regime boundaries for any model (Phase 2 plan, Sections 5.1 to 5.6).

The Phase 1 closed forms (`ratios.py`, `boundaries.py`) cover uniform dense models with BF16
weights and are unchanged. This module generalizes them to layer groups (windows, latent
attention, recurrent layers), mixtures of experts, FP8 weights and speculative decoding:

    rho = (K + K_rec) / W_r                 traffic ratio
    phi = (W_s + F + S) / (n Cap)           capacity ratio
    I   = (n_v B nu + I_kv rho) / (1 + rho) FLOP per HBM byte of the whole step

with W_r and W_s the weight bytes read and stored (they differ for MoE), K and F the KV
traffic and footprint, K_rec = 2 S the recurrent-state traffic (read and written) and S its
footprint, n_v the verified positions per request (speculative decoding), nu the weight FLOP
per weight byte read per request and position (1 for a dense BF16 model, 2 for FP8 weights,
below 1 for MoE at large batch), and I_kv the FLOP per KV or state byte. Each quantity is built
per layer group from the model's parameters, with the stored-size factor s and read fraction
f of `ratios.py`:

    attention group:  b_g = 2 L_g H_kv D_h * 2 bytes,  FLOP per KV byte = (H_q / H_kv) / s
    latent group:     b_g = L_g (d_c + d_r) * 2 bytes, FLOP per KV byte = H (4 d_c + 2 d_r) / ((d_c + d_r) * 2 s)
    windowed group:   holds min(C, window) tokens; Quest applies to global groups only

The functions here do not call the decode model; agreement with it is a transcription check
(tests/test_general_ratios.py), and the boundaries are checked independently by bisection on
the decode model's own output.

Boundaries. rho and phi are nondecreasing in C, so C1 (rho = 1) and C2 (phi = 1) are single
crossings, found by bisection on the closed form (a closed form in C exists for uniform
attention, `boundaries.py`, and for the special cases of `crossover_closed_form`). Either may
not exist: windowed and recurrent layers stop growing, so rho and phi then approach a finite
limit (`traffic_ratio_limit`). The step is compute-bound where I >= R; because I is a weighted
mean of n_v B nu and I_kv, the compute-bound contexts are short ones when the weight side
exceeds R and long ones when attention itself does (I_kv > R, as for latent attention at high
HBM bandwidth), so `compute_bound_intervals` returns intervals rather than one boundary.

Efficiency. With one efficiency per traffic class (`kvroofline.memory.efficiency`; weights at eta_w, KV and recurrent state at eta_kv,
compute at eta_c) the memory time of the step is H / (n BW eta_eff) with H = W_r + K + K_rec and
eta_eff = (W_r + K + K_rec) / (W_r / eta_w + (K + K_rec) / eta_kv), and the compute time is divided by eta_c. The step is then
compute-bound where I >= R eta_c / eta_eff (`effective_ridge_point`). Everything is unchanged at eta = 1.
"""

import math
from dataclasses import dataclass

from kvroofline.analysis.ratios import dequant_intensity, stored_size_factor
from kvroofline.memory.efficiency import effective_memory_efficiency
from kvroofline.memory.hardware import BASELINE, HardwareConfig
from kvroofline.workload.kv_formats import BF16, FULL_PRECISION_BYTES, KVFormat
from kvroofline.workload.model_params import ATTENTION, ModelConfig
from kvroofline.workload.sparsity import QuestSparsity
from kvroofline.workload.speculative import SpeculativeDecoding

C_MIN, C_MAX = 1.0, 1e9  # context range searched by the boundary solvers, tokens


@dataclass(frozen=True)
class GeneralRatios:
    """Governing ratios of one decode step of any model (per chip quantities scale by hw.n_chips)."""

    model: str
    context: float
    batch: int
    hw: HardwareConfig
    weight_read: float  # W_r
    weight_stored: float  # W_s
    kv_traffic: float  # K
    kv_footprint: float  # F
    state_footprint: float  # S; its traffic K_rec = 2 S
    positions: int  # n_v
    weight_flop_rate: float  # nu
    kv_intensity: float  # I_kv: FLOP per KV or state byte read or written
    tokens_per_request: float  # expected tokens per request per step (1 without speculative decoding)

    @property
    def state_traffic(self) -> float:
        return 2 * self.state_footprint

    @property
    def traffic_ratio(self) -> float:
        """rho = (K + K_rec) / W_r."""
        return (self.kv_traffic + self.state_traffic) / self.weight_read

    @property
    def capacity_ratio(self) -> float:
        """phi = (W_s + F + S) / (n Cap)."""
        return (self.weight_stored + self.kv_footprint + self.state_footprint) / (self.hw.hbm_capacity * self.hw.n_chips)

    @property
    def intensity(self) -> float:
        """I = (n_v B nu + I_kv rho) / (1 + rho)."""
        rho = self.traffic_ratio
        return (self.positions * self.batch * self.weight_flop_rate + self.kv_intensity * rho) / (1 + rho)

    @property
    def ridge_point(self) -> float:
        return self.hw.peak_flops / self.hw.hbm_bandwidth

    @property
    def memory_efficiency(self) -> float:
        """eta_eff of the step: the efficiency of its weight bytes and its KV and state bytes together."""
        return effective_memory_efficiency(self.weight_read, self.kv_traffic + self.state_traffic, self.hw.efficiency, self.hw.eta_kv)

    @property
    def effective_ridge_point(self) -> float:
        """R eta_c / eta_eff: the intensity at which the compute and memory times are equal at the class efficiencies."""
        return self.ridge_point * self.hw.eta_compute / self.memory_efficiency

    @property
    def compute_bound(self) -> bool:
        return self.intensity >= self.effective_ridge_point

    @property
    def fits(self) -> bool:
        return self.capacity_ratio <= 1

    @property
    def throughput(self) -> float:
        """Tokens per second at the flat roofline bound (no SRAM tier) at the efficiencies of `hw` (1 unless set)."""
        n = self.hw.n_chips
        hbm = self.weight_read + self.kv_traffic + self.state_traffic
        t = max(self.intensity * hbm / (self.hw.peak_flops * n * self.hw.eta_compute), hbm / (self.hw.hbm_bandwidth * n * self.memory_efficiency))
        return self.batch * self.tokens_per_request / t


def _attention_flops_per_kv_byte(g, s: float) -> float:
    if g.kind == ATTENTION:
        return (g.n_heads / g.n_kv_heads) / s
    return g.latent_flops_per_token / (g.kv_elems_per_layer * FULL_PRECISION_BYTES * s)


def general_ratios(
    model: ModelConfig,
    context: float,
    batch: int,
    kv_format: KVFormat = BF16,
    sparsity: QuestSparsity | None = None,
    hw: HardwareConfig = BASELINE,
    bytes_per_weight: float = 2.0,
    speculative: SpeculativeDecoding | None = None,
) -> GeneralRatios:
    """Governing ratios of a decode step of `model`, built per layer group from its parameters."""
    positions = 1 if speculative is None else speculative.verified_positions
    kv_traffic = kv_footprint = state = flop_kv = 0.0
    for g in model.layer_groups:
        if not g.caches_tokens:
            state += batch * g.n_layers * g.state_elems * g.state_bytes_per_elem
            flop_kv += positions * batch * g.n_layers * g.state_flops_per_token
            continue
        c = g.cached_tokens(context)
        s = stored_size_factor(kv_format, c)
        f = 1.0 if sparsity is None or not g.is_global else sparsity.read_fraction(g.n_layers, c)
        b = g.kv_elems_per_token * FULL_PRECISION_BYTES  # BF16 bytes per token of the group
        footprint = batch * c * b * s
        traffic = footprint * f
        kv_footprint += footprint
        kv_traffic += traffic
        flop_kv += traffic * (positions * _attention_flops_per_kv_byte(g, s) + dequant_intensity(kv_format, c, s))
    draft_params = 0.0 if speculative is None else speculative.draft_params
    n_draft = 0 if speculative is None else speculative.n_draft
    # every verified position is routed through the experts (MoE only)
    weight_read = model.weight_bytes_read(batch * positions, bytes_per_weight) + n_draft * draft_params * bytes_per_weight
    weight_stored = model.weight_bytes(bytes_per_weight) + draft_params * bytes_per_weight
    dense_flops = positions * 2 * batch * model.n_params_active + 2 * batch * n_draft * draft_params
    kv_state_bytes = kv_traffic + 2 * state
    return GeneralRatios(
        model=model.name,
        context=context,
        batch=batch,
        hw=hw,
        weight_read=weight_read,
        weight_stored=weight_stored,
        kv_traffic=kv_traffic,
        kv_footprint=kv_footprint,
        state_footprint=state,
        positions=positions,
        weight_flop_rate=dense_flops / (positions * batch * weight_read),
        kv_intensity=flop_kv / kv_state_bytes if kv_state_bytes else 0.0,
        tokens_per_request=1.0 if speculative is None else speculative.tokens_per_step,
    )


# --- boundaries ---------------------------------------------------------------------------------


def _first_context(predicate, lo: float = C_MIN, hi: float = C_MAX, rel: float = 1e-10) -> float | None:
    """Smallest context in [lo, hi] at which a predicate that is monotone in C (false, then true) holds."""
    if predicate(lo):
        return lo
    if not predicate(hi):
        return None
    while hi - lo > rel * hi:
        mid = math.sqrt(lo * hi) if hi > 2 * lo else (lo + hi) / 2
        if predicate(mid):
            hi = mid
        else:
            lo = mid
    return hi


def crossover_context(model: ModelConfig, batch: int, kv_format: KVFormat = BF16, sparsity: QuestSparsity | None = None,
                      bytes_per_weight: float = 2.0, speculative: SpeculativeDecoding | None = None) -> float | None:
    """C1: the context at which rho = 1 (KV and state traffic equal weight traffic); None if rho stays below 1."""
    return _first_context(lambda c: general_ratios(model, c, batch, kv_format, sparsity, BASELINE, bytes_per_weight, speculative).traffic_ratio >= 1)


def capacity_context(model: ModelConfig, batch: int, kv_format: KVFormat = BF16, hw: HardwareConfig = BASELINE,
                     bytes_per_weight: float = 2.0, speculative: SpeculativeDecoding | None = None) -> float | None:
    """C2: the largest context that fits (phi = 1); 0 if the weights do not fit, None if every context fits.

    Sparse reads do not change the footprint, so C2 takes no sparsity.
    """
    over = _first_context(lambda c: general_ratios(model, c, batch, kv_format, None, hw, bytes_per_weight, speculative).capacity_ratio > 1)
    if over is None:
        return None
    return 0.0 if over == C_MIN else over


def traffic_ratio_limit(model: ModelConfig, batch: int, kv_format: KVFormat = BF16, sparsity: QuestSparsity | None = None,
                        bytes_per_weight: float = 2.0) -> float:
    """Limit of rho as C grows: infinite with a global attention or latent group, finite when every
    growing layer is windowed (then the cache stops at the windows) and only recurrent state is added."""
    if any(g.is_global for g in model.layer_groups):
        return math.inf
    return general_ratios(model, C_MAX, batch, kv_format, sparsity, BASELINE, bytes_per_weight).traffic_ratio


def crossover_closed_form(model: ModelConfig, batch: int, kv_format: KVFormat = BF16, bytes_per_weight: float = 2.0) -> float | None:
    """C1 in closed form for dense reads, for models whose cache-holding layers are all global and whose
    format has no full-precision window: C1 = (W_r(B) - 2 S) / (B b s), with b the BF16 KV bytes per token.

    Covers uniform models (BF16 or FP8 KV), MoE (W_r depends on B; plan Section 5.4), latent attention
    and hybrids (the state traffic 2 S shifts C1; plan Section 5.6). None if C1 does not exist or the
    model has windows.
    """
    if any(g.caches_tokens and not g.is_global for g in model.layer_groups) or kv_format.residual_tokens:
        raise ValueError("closed form needs global layers only and a format without a full-precision window")
    r = general_ratios(model, 1.0, batch, kv_format, None, BASELINE, bytes_per_weight)
    b = sum(g.kv_elems_per_token for g in model.layer_groups if g.caches_tokens) * FULL_PRECISION_BYTES
    s = stored_size_factor(kv_format, 1)
    remaining = r.weight_read - r.state_traffic
    return remaining / (batch * b * s) if remaining > 0 else None


def window_traffic_cap(model: ModelConfig, batch: int, kv_format: KVFormat = BF16, bytes_per_weight: float = 2.0) -> float:
    """Plan Section 5.5: rho of a model whose attention layers are all windowed is bounded by
    B * sum_g C_w,g b_g s / W_r (plus the recurrent-state term), whatever the context."""
    if any(g.is_global for g in model.layer_groups):
        raise ValueError("the model has global layers; rho is unbounded")
    cached = sum(
        g.window * g.kv_elems_per_token * FULL_PRECISION_BYTES * stored_size_factor(kv_format, g.window)
        for g in model.layer_groups if g.caches_tokens
    )
    r = general_ratios(model, 1.0, batch, kv_format, None, BASELINE, bytes_per_weight)
    return (batch * cached + r.state_traffic) / r.weight_read


def compute_bound_intervals(model: ModelConfig, batch: int, kv_format: KVFormat = BF16, sparsity: QuestSparsity | None = None,
                            hw: HardwareConfig = BASELINE, bytes_per_weight: float = 2.0,
                            speculative: SpeculativeDecoding | None = None, points: int = 121) -> list[tuple[float, float]]:
    """Context intervals [lo, hi] within [C_MIN, C_MAX] in which the step is compute-bound (I >= R).

    Located on a logarithmic grid of `points` contexts and refined by bisection at each change.
    A short-context interval means the weight side n_v B nu exceeds R; a long-context interval means
    the KV side does (I_kv > R).
    """
    def bound(c: float) -> bool:
        return general_ratios(model, c, batch, kv_format, sparsity, hw, bytes_per_weight, speculative).compute_bound

    grid = [C_MIN * (C_MAX / C_MIN) ** (i / (points - 1)) for i in range(points)]
    states = [bound(c) for c in grid]
    intervals, start = [], (grid[0] if states[0] else None)
    for (c0, s0), (c1, s1) in zip(zip(grid, states), zip(grid[1:], states[1:])):
        if s0 == s1:
            continue
        edge = _first_context((lambda c: bound(c)) if s1 else (lambda c: not bound(c)), c0, c1)
        if s1:
            start = edge
        else:
            intervals.append((start, edge))
            start = None
    if start is not None:
        intervals.append((start, grid[-1]))
    return intervals
