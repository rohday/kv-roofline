"""Closed forms of the three-tier model (Phase 3 plan, Section 5).

Every form is a function of the step's byte and FLOP totals, built per layer group from the model's parameters by
`traffic` (with `general_ratios` of Phase 2), and of the tiers' capacities and bandwidths. They are stated at each tier's
peak bandwidth (no row-locality efficiency, no Little's law limit) and with the read accounting of Phases 0 to 2
(`writes=False` in `kvroofline/memory/three_tier.py`); `kvroofline/dse/verify_phase3.py` checks them against the model
and reports how much the KV writes, the row-locality efficiency and the latency change them. Bandwidths and capacities
are those of all chips together.

Notation (bytes per decode step, all requests): W_r weights read (the experts the batch selects for MoE), W_s weights
stored, K = K_g + K_w KV read (global and latent; windowed), F = F_g + F_w KV stored, S recurrent state (read and
written, so 2 S of traffic), rho_kv = K / W_r, rho_rec = 2 S / W_r, rho = rho_kv + rho_rec. Tier i has bandwidth BW_i and
capacity Cap_i; q = BW_0 / BW_1.

5.1 Requirements. At speed target T and tau tokens accepted per step, the step rate is T / tau, the read bandwidth
(W_r + K + S) T / tau, the write bandwidth (S + w) T / tau with w the KV of the new tokens, and the capacity
W_s + F + S. Dense unquantized global KV is written N_w = Y T / (tau C) times per cell over Y years, recurrent state
N_w = Y T / tau times.

5.2 On-chip tier. With the baseline placement (uniform share a = min(1, Cap_0 / F) of the KV reads on chip), the
memory time is t = (W_r + 2 S + K - a K (1 - 1/q)) / BW_1. Over a baseline tier 0 (share a_0, ratio q_0) the gain is

    G = (1 + rho - a_0 rho_kv (1 - 1/q_0)) / (1 + rho - a rho_kv (1 - 1/q))                       memory-bound

and its largest value over context, with dense reads, where the KV just fits on chip (F = Cap_0, a = 1):

    G_max = (1 + rho_rec + x - x_0 (1 - 1/q_0)) / (1 + rho_rec + x / q),  x = Cap_0 / W_r,  x_0 = Cap_0,base / W_r

(the Phase 2 SRAM ceiling with a different q for the technology and for the baseline SRAM). Solving G_max = g:

    x(g) = ((g - 1)(1 + rho_rec) + x_0 (1 - 1/q_0)) / (1 - g / q),   g < q

so the on-chip data capacity for a gain g is x(g) W_r, and the area x(g) W_r (1 + e) / d with d the raw density and e
the ECC overhead. No size reaches g >= q. With the hot-KV placement, tier 0 serves a share h of the KV reads
(h = the held share with dense reads; the attention concentration in general) and, over no tier 0,

    G_hot = (1 + rho) / (1 + rho - h rho_kv (1 - 1/q)),   ceiling (h = 1) (1 + rho) / (1 + rho_rec + rho_kv / q)
    h(g)  = (1 + rho)(1 - 1/g) / (rho_kv (1 - 1/q))

With Quest the KV reads split into the dense layers D, the page metadata M and the selected pages P (K = K_w + D + M + P,
with K_w the windowed KV). A tier 0 that keeps the previous step's selected pages (a read-set cache) is filled in the
order K_w, D, M, and only the selected pages are reused, at the overlap o = |S_t and S_(t-1)| / |S_t| of consecutive
selections: the bytes served are K_w + D + M + min(o P, room left). Every byte served is held, so h <= min(1, Cap_0 / K), and
G is G_hot at the resulting h. The bound is an upper bound: the fills of the pages that are not reused, and the writes
they take, are not counted, and the tier keeps exactly the pages that are selected again.

5.3 Capacity tier. Cold KV: tier 2 holds the share s = max(0, F_g - (Cap_1 - W_s - S - F_w)) / F_g of the global KV
and serves the same share of its reads, K_2 = s K_g; tier 1 serves M_1 = W_r + 2 S + K - K_2. Expert offload: tier 1
keeps the R = floor((Cap_1 - W_shared - S - F) / E) most popular experts of E bytes each, and tier 2 serves
K_2 = E sum_{i > R} p_i, with p_i the probability that the step reads expert i (M_1 = W_r + 2 S + K - K_2). Then

    prefetch bound (tier 2 concurrent):  tier 2 adds no time iff  BW_2 >= BW_1 K_2 / M_1           (memory-bound)
                                         slowdown <= eps over t_ref iff  BW_2 >= BW_1 K_2 / ((1 + eps)(M_1 + K_2))
    serial bound (the convention):       slowdown K_2 (1/BW_2 - 1/BW_1) / t_ref <= eps  iff
                                         BW_2 >= BW_1 K_2 / (K_2 + eps (M_1 + K_2))

with t_ref = (M_1 + K_2) / BW_1 the time with an unlimited main tier. Offloading under the serial bound is free only for
BW_2 >= BW_1. With a tier 0 as well (serving the uniform share a = min(1, Cap_0 / (F - s F_g)) of the KV left in tier 1),
the prefetch condition is K_2 / BW_2 <= t_0 + t_1. The capacity wall moves from C_2 (phi = 1 with Cap_1) to the context at which W_s + F + S = Cap_1 + Cap_2.

5.4 Effective bandwidth. A tier with row-miss cost k_0, stripe S_t, latency L, N requests in flight and peak P reaches
a share s of P with requests of g bytes iff eta(g) >= s and N g / (L + g / P) >= s P, that is

    g >= max(s k_0 S_t / (1 - s)  [if s > 1 / (1 + k_0)],  s P L / (N - s))

rounded up to the tier's access size.

5.5 Retention. A gain-cell tier skips refresh when every class it holds lives no longer than its retention: for the KV
of a request of L_out output tokens, L_out t / tau <= retention (t the step time), which at speed target T is
L_out / T <= retention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from kvroofline.analysis.general import capacity_context, general_ratios
from kvroofline.analysis.ratios import stored_size_factor
from kvroofline.memory.hardware import BASELINE, HardwareConfig
from kvroofline.memory.technologies import YEAR_S
from kvroofline.workload.kv_formats import BF16, FULL_PRECISION_BYTES, KVFormat
from kvroofline.workload.model_params import ModelConfig
from kvroofline.workload.sparsity import QuestSparsity
from kvroofline.workload.speculative import SpeculativeDecoding


@dataclass(frozen=True)
class Traffic:
    """Byte and FLOP totals of one decode step (all requests), split as the three-tier placements need them."""

    weights_read: float  # W_r
    weights_stored: float  # W_s
    kv_global_read: float  # K_g: global attention and latent groups
    kv_global_stored: float  # F_g
    kv_window_read: float  # K_w: windowed groups
    kv_window_stored: float  # F_w
    state: float  # S
    kv_written: float  # w: KV of the new tokens
    flops: float
    tokens_per_request: float  # tau
    weights_shared_stored: float  # W_s minus the routed experts (MoE); W_s otherwise
    expert_bytes: float = 0.0  # E: one routed expert over all layers (MoE)
    expert_read_probabilities: tuple[float, ...] = ()  # p_i: the step reads expert i, most popular first (MoE)

    @property
    def kv_read(self) -> float:
        return self.kv_global_read + self.kv_window_read

    @property
    def kv_stored(self) -> float:
        return self.kv_global_stored + self.kv_window_stored

    @property
    def memory_bytes(self) -> float:
        """W_r + K + 2 S: the bytes of the step in the read accounting of Phases 0 to 2."""
        return self.weights_read + self.kv_read + 2 * self.state

    @property
    def rho_kv(self) -> float:
        return self.kv_read / self.weights_read

    @property
    def rho_rec(self) -> float:
        return 2 * self.state / self.weights_read

    @property
    def capacity_bytes(self) -> float:
        """W_s + F + S."""
        return self.weights_stored + self.kv_stored + self.state


def traffic(
    model: ModelConfig,
    context: float,
    batch: int,
    kv_format: KVFormat = BF16,
    sparsity: QuestSparsity | None = None,
    bytes_per_weight: float = 2.0,
    speculative: SpeculativeDecoding | None = None,
) -> Traffic:
    """The totals of `general_ratios`, with the KV split into global (and latent) and windowed groups."""
    r = general_ratios(model, context, batch, kv_format, sparsity, BASELINE, bytes_per_weight, speculative)
    kg = fg = kw = fw = written = 0.0
    tau = r.tokens_per_request
    for g in model.layer_groups:
        if not g.caches_tokens:
            continue
        c = g.cached_tokens(context)
        b = g.kv_elems_per_token * FULL_PRECISION_BYTES
        footprint = batch * c * b * stored_size_factor(kv_format, c)
        f = 1.0 if sparsity is None or not g.is_global else sparsity.read_fraction(g.n_layers, c)
        written += batch * g.kv_elems_per_token * kv_format.bytes_written_per_elem(c) * tau
        if g.is_global:
            kg, fg = kg + footprint * f, fg + footprint
        else:
            kw, fw = kw + footprint * f, fw + footprint
    expert_bytes, probs = 0.0, ()
    shared = r.weight_stored
    if model.moe is not None:
        expert_bytes = model.moe.expert_params * bytes_per_weight
        shared = r.weight_stored - model.moe.n_experts * expert_bytes
        routed = batch * r.positions
        probs = tuple(1 - (1 - q) ** routed for q in model.moe.selection_probabilities())
    return Traffic(
        weights_read=r.weight_read,
        weights_stored=r.weight_stored,
        kv_global_read=kg,
        kv_global_stored=fg,
        kv_window_read=kw,
        kv_window_stored=fw,
        state=r.state_footprint,
        kv_written=written,
        flops=r.kv_intensity * (r.kv_traffic + 2 * r.state_footprint) + r.weight_flop_rate * r.positions * batch * r.weight_read,
        tokens_per_request=tau,
        weights_shared_stored=shared,
        expert_bytes=expert_bytes,
        expert_read_probabilities=probs,
    )


def step_time(memory_time: float, flops: float, peak_flops: float, efficiency: float = 1.0, *, kv_memory_time: float = 0.0,
              efficiency_kv: float | None = None, efficiency_compute: float | None = None) -> float:
    """max(t_compute / eta_c, t_weights / eta_w + t_kv / eta_kv), with `memory_time` the total memory time at eta = 1 and
    `kv_memory_time` its KV-class part (KV cache and recurrent state). With one efficiency, max(t_compute, t_memory) / eta."""
    eta_kv = efficiency if efficiency_kv is None else efficiency_kv
    eta_c = efficiency if efficiency_compute is None else efficiency_compute
    if eta_kv == efficiency == eta_c:
        return max(flops / peak_flops, memory_time) / efficiency
    return max(flops / peak_flops / eta_c, (memory_time - kv_memory_time) / efficiency + kv_memory_time / eta_kv)


# --- 5.1 requirements ------------------------------------------------------------------------------------------------


def requirement_totals(t: Traffic, speed_target: float) -> tuple[float, float, float]:
    """(read bandwidth, write bandwidth, capacity) of the whole step at `speed_target` tokens per second per request."""
    rate = speed_target / t.tokens_per_request
    return (t.weights_read + t.kv_read + t.state) * rate, (t.state + t.kv_written) * rate, t.capacity_bytes


def kv_writes_per_cell(context: float, speed_target: float, years: float, tau: float = 1.0) -> float:
    """N_w = Y T / (tau C): dense, unquantized global KV, one token written per C stored."""
    return years * YEAR_S * speed_target / (tau * context)


def state_writes_per_cell(speed_target: float, years: float, tau: float = 1.0) -> float:
    """N_w = Y T / tau: recurrent state, rewritten every step."""
    return years * YEAR_S * speed_target / tau


# --- 5.2 on-chip tier ------------------------------------------------------------------------------------------------


def baseline_memory_time(t: Traffic, cap0: float, bw0: float, bw1: float) -> tuple[float, float]:
    """(t_0, t_1) of the baseline placement: tier 0 serves the uniform share a = min(1, Cap_0 / F) of the KV reads."""
    a = min(1.0, cap0 / t.kv_stored) if t.kv_stored > 0 and cap0 > 0 else 0.0
    return a * t.kv_read / bw0 if a else 0.0, (t.weights_read + 2 * t.state + (1 - a) * t.kv_read) / bw1


def on_chip_gain(t: Traffic, cap0: float, q: float, cap0_base: float, q0: float) -> float:
    """Memory-bound gain of a tier 0 of capacity `cap0` and bandwidth ratio q over a baseline tier 0 (`cap0_base`, q0),
    both with the baseline placement."""
    f = t.kv_stored
    a = min(1.0, cap0 / f) if f else 0.0
    a0 = min(1.0, cap0_base / f) if f else 0.0
    rho = t.rho_kv + t.rho_rec
    loss0 = a0 * t.rho_kv * (1 - 1 / q0) if a0 else 0.0
    loss = a * t.rho_kv * (1 - 1 / q) if a else 0.0
    return (1 + rho - loss0) / (1 + rho - loss)


def on_chip_gain_ceiling(x: float, q: float, x0: float, q0: float, rho_rec: float = 0.0) -> float:
    """G_max = (1 + rho_rec + x - x0 (1 - 1/q0)) / (1 + rho_rec + x / q), x = Cap_0 / W_r, x0 for the baseline tier 0."""
    return (1 + rho_rec + x - x0 * (1 - 1 / q0)) / (1 + rho_rec + x / q)


def on_chip_x_for_gain(g: float, q: float, x0: float, q0: float, rho_rec: float = 0.0) -> float | None:
    """x = Cap_0 / W_r at which G_max = g; None if no size reaches g (g >= q)."""
    if g >= q:
        return None
    return max(0.0, ((g - 1) * (1 + rho_rec) + x0 * (1 - 1 / q0)) / (1 - g / q))


def hot_kv_gain(h: float, rho_kv: float, rho_rec: float, q: float) -> float:
    """Gain of serving a share h of the KV reads from tier 0 over no tier 0: (1 + rho) / (1 + rho - h rho_kv (1 - 1/q))."""
    rho = rho_kv + rho_rec
    return (1 + rho) / (1 + rho - h * rho_kv * (1 - 1 / q))


def hot_kv_share_for_gain(g: float, rho_kv: float, rho_rec: float, q: float) -> float | None:
    """Share h of the KV reads tier 0 must serve for a gain g; None above the ceiling (h > 1) or for q <= 1."""
    if q <= 1 or rho_kv <= 0:
        return None
    h = (1 + rho_kv + rho_rec) * (1 - 1 / g) / (rho_kv * (1 - 1 / q))
    return h if h <= 1 else None


def hot_kv_held(t: Traffic, cap0: float) -> tuple[float, float]:
    """(held share of the windowed KV, held share of the global KV): windowed KV first, then the most recent global."""
    held_w = min(1.0, cap0 / t.kv_window_stored) if t.kv_window_stored else 0.0
    rest = cap0 - held_w * t.kv_window_stored
    held_g = min(1.0, rest / t.kv_global_stored) if t.kv_global_stored else 0.0
    return held_w, held_g


def hot_kv_memory_time(t: Traffic, cap0: float, bw0: float, bw1: float) -> tuple[float, float]:
    """(t_0, t_1) of the hot-KV placement with dense reads (each held share serves the same share of its reads)."""
    held_w, held_g = hot_kv_held(t, cap0)
    on = held_w * t.kv_window_read + held_g * t.kv_global_read
    return on / bw0, (t.weights_read + 2 * t.state + t.kv_read - on) / bw1


@dataclass(frozen=True)
class QuestReads:
    """KV bytes of a decode step (all requests) by the order in which a read-set cache fills tier 0: the windowed KV, the
    dense layers (and sparse layers whose selection covers the whole cache), the page metadata and the selected pages."""

    window: float
    dense: float
    metadata: float
    selected: float

    @property
    def total(self) -> float:
        return self.window + self.dense + self.metadata + self.selected


def quest_reads(model: ModelConfig, context: float, batch: int, kv_format: KVFormat = BF16, sparsity: QuestSparsity | None = None) -> QuestReads:
    """Split of the KV reads of `traffic` (same arguments) into windowed, dense-layer, metadata and selected-page bytes: of a
    global group the dense layers are read in full, and of the others one page-size share (the min/max keys of the pages)
    and the token budget; without `sparsity` all global KV is dense."""
    window = dense = metadata = selected = 0.0
    for g in model.layer_groups:
        if not g.caches_tokens:
            continue
        c = g.cached_tokens(context)
        footprint = batch * c * g.kv_elems_per_token * FULL_PRECISION_BYTES * stored_size_factor(kv_format, c)
        if not g.is_global:
            window += footprint
        elif sparsity is None or sparsity.layer_fraction(c) >= 1.0:
            dense += footprint
        else:
            share_dense = min(sparsity.dense_layers, g.n_layers) / g.n_layers
            sparse = footprint * (1 - share_dense)
            dense += footprint * share_dense
            metadata += sparse / sparsity.page_size
            selected += sparse * sparsity.token_budget / c
    return QuestReads(window, dense, metadata, selected)


@dataclass(frozen=True)
class ReadSetBound:
    """Result of `read_set_cache_bound`: the bytes tier 0 serves per class, the share h of the KV reads, the gain G."""

    hits: QuestReads
    share: float
    gain: float


def read_set_cache_bound(reads: QuestReads, o: float, cap0: float, q: float, rho_kv: float, rho_rec: float = 0.0) -> ReadSetBound:
    """Upper bound on a tier 0 of capacity `cap0` (all chips) that keeps the pages selected at the previous step. It is filled
    with the windowed KV, the dense layers and the page metadata in this order (all read at every step), and the room that is
    left holds the selected pages, of which the share `o` is selected again: bytes served = min(o P, room left). The share
    h = served / K is at most min(1, cap0 / K), and the gain over no tier 0 is `hot_kv_gain` at h. Selected pages count only
    once the dense layers and the metadata fit, so at a capacity below D + M the result does not depend on o."""
    left = cap0
    served = []
    for held in (reads.window, reads.dense, reads.metadata):
        x = min(held, left)
        served.append(x)
        left -= x
    served.append(min(o * reads.selected, left))
    hits = QuestReads(*served)
    h = hits.total / reads.total if reads.total else 0.0
    return ReadSetBound(hits, h, hot_kv_gain(h, rho_kv, rho_rec, q))


def read_set_cache_overlap_for_gain(g: float, reads: QuestReads, cap0: float, q: float, rho_kv: float, rho_rec: float = 0.0) -> float | None:
    """Smallest overlap o of `read_set_cache_bound` that reaches the gain g; 0 if the windowed KV, the dense layers and the
    metadata that fit already do, None if no o does (g above the ceiling of the tier, or the capacity below h(g) K)."""
    h = hot_kv_share_for_gain(g, rho_kv, rho_rec, q)
    if h is None:
        return None
    need = h * reads.total
    if need > min(cap0, reads.total):
        return None
    fixed = reads.window + reads.dense + reads.metadata
    return 0.0 if need <= fixed else (need - fixed) / reads.selected


# --- 5.3 capacity tier -----------------------------------------------------------------------------------------------


def cold_kv_share(t: Traffic, cap1: float) -> float:
    """s: the share of the global KV held in tier 2 (the part that does not fit in tier 1)."""
    if t.kv_global_stored <= 0:
        return 0.0
    free = cap1 - t.weights_stored - t.state - t.kv_window_stored
    return min(1.0, max(0.0, t.kv_global_stored - max(free, 0.0)) / t.kv_global_stored)


def cold_kv_bytes(t: Traffic, cap1: float) -> tuple[float, float]:
    """(M_1, K_2): bytes read from tier 1 and tier 2 per step under cold-KV offload."""
    k2 = cold_kv_share(t, cap1) * t.kv_global_read
    return t.memory_bytes - k2, k2


def cold_kv_memory_time(t: Traffic, cap0: float, cap1: float, bw0: float, bw1: float, bw2: float) -> tuple[float, float, float]:
    """(t_0, t_1, t_2) under cold-KV offload with a tier 0 of capacity `cap0` (0 for none): tier 0 serves the uniform
    share a = min(1, Cap_0 / (F - s F_g)) of the KV left in tier 1, whose reads are K - K_2."""
    m1, k2 = cold_kv_bytes(t, cap1)
    in_t1 = t.kv_stored - cold_kv_share(t, cap1) * t.kv_global_stored
    a = min(1.0, cap0 / in_t1) if in_t1 > 0 and cap0 > 0 else 0.0
    on = a * (t.kv_read - k2)
    return (on / bw0 if on else 0.0), (m1 - on) / bw1, (k2 / bw2 if k2 else 0.0)


def experts_resident(t: Traffic, cap1: float) -> int:
    """R: routed experts held in tier 1, the most popular first."""
    n = len(t.expert_read_probabilities)
    free = cap1 - t.weights_shared_stored - t.state - t.kv_stored
    return min(n, max(0, math.floor(free / t.expert_bytes + 1e-9)))


def expert_offload_bytes(t: Traffic, cap1: float) -> tuple[float, float]:
    """(M_1, K_2) under expert offload: K_2 = E sum over the experts not resident of p_i (at most the active bytes)."""
    if not t.expert_bytes:
        return t.memory_bytes, 0.0
    r = experts_resident(t, cap1)
    active = t.expert_bytes * sum(t.expert_read_probabilities)
    k2 = min(active, t.expert_bytes * sum(t.expert_read_probabilities[r:]))
    return t.memory_bytes - k2, k2


def expert_offload_memory_time(t: Traffic, cap0: float, cap1: float, bw0: float, bw1: float, bw2: float) -> tuple[float, float, float]:
    """(t_0, t_1, t_2) under expert offload with a tier 0 of capacity `cap0` (uniform share of the KV reads on chip)."""
    m1, k2 = expert_offload_bytes(t, cap1)
    a = min(1.0, cap0 / t.kv_stored) if t.kv_stored > 0 and cap0 > 0 else 0.0
    on = a * t.kv_read
    return (on / bw0 if on else 0.0), (m1 - on) / bw1, (k2 / bw2 if k2 else 0.0)


def capacity_bandwidth_prefetch(m1: float, k2: float, bw1: float) -> float:
    """Smallest tier-2 bandwidth that adds no time under the prefetch bound (memory-bound): BW_1 K_2 / M_1."""
    return bw1 * k2 / m1 if k2 else 0.0


def capacity_bandwidth_prefetch_budget(m1: float, k2: float, bw1: float, eps: float) -> float:
    """Smallest tier-2 bandwidth that keeps the prefetch-bound memory time at most (1 + eps) times that of an unlimited
    main tier: BW_1 K_2 / ((1 + eps)(M_1 + K_2)). Tier 1 alone (M_1 / BW_1) is always below the limit."""
    return bw1 * k2 / ((1 + eps) * (m1 + k2)) if k2 else 0.0


def capacity_bandwidth_budget(m1: float, k2: float, bw1: float, eps: float) -> float:
    """Smallest tier-2 bandwidth that keeps the serial-bound slowdown, over an unlimited main tier, at most `eps`:
    BW_1 K_2 / (K_2 + eps (M_1 + K_2))."""
    return bw1 * k2 / (k2 + eps * (m1 + k2)) if k2 else 0.0


def serial_slowdown(m1: float, k2: float, bw1: float, bw2: float) -> float:
    """Serial-bound memory time over that of an unlimited main tier, minus 1: K_2 (1/BW_2 - 1/BW_1) / t_ref."""
    return k2 * (1 / bw2 - 1 / bw1) / ((m1 + k2) / bw1)


def capacity_wall(model: ModelConfig, batch: int, capacity_per_chip: float, n_chips: int = 1,
                  kv_format: KVFormat = BF16, bytes_per_weight: float = 2.0,
                  speculative: SpeculativeDecoding | None = None) -> float | None:
    """Largest context with W_s + F + S <= n * `capacity_per_chip` (C_2 for Cap_1, the new wall for Cap_1 + Cap_2);
    0 if the weights do not fit, None if every context fits."""
    hw: HardwareConfig = replace(BASELINE, hbm_capacity=capacity_per_chip, n_chips=n_chips)
    return capacity_context(model, batch, kv_format, hw, bytes_per_weight, speculative)


# --- 5.4 effective bandwidth -----------------------------------------------------------------------------------------


def request_bytes_for_share(share: float, k0: float, stripe: float, peak: float, latency: float, outstanding: float,
                            access_bytes: float = 0.0) -> float | None:
    """Smallest request (bytes moved) reaching `share` of the peak: max(s k0 S / (1 - s), s P L / (N - s)), rounded up
    to the access size. Peak and outstanding requests are per chip; the result does not depend on the chip count.
    None if the share is out of reach (s >= 1, or N <= s)."""
    if not 0 < share < 1:
        return None
    g_eta = share * k0 * stripe / (1 - share) if k0 and stripe and share > 1 / (1 + k0) else 0.0
    if latency and not math.isinf(outstanding):
        if outstanding <= share:
            return None
        g_lat = share * peak * latency / (outstanding - share)
    else:
        g_lat = 0.0
    g = max(g_eta, g_lat)
    if access_bytes:
        g = max(1.0, math.ceil(g / access_bytes - 1e-9)) * access_bytes
    return g


# --- 5.5 retention ---------------------------------------------------------------------------------------------------


def refresh_skipped(lifetime_steps: float | None, step_time_s: float, retention_s: float) -> bool:
    """A gain-cell tier skips refresh for data living `lifetime_steps` steps if lifetime x step time <= retention."""
    return lifetime_steps is not None and lifetime_steps * step_time_s <= retention_s


def longest_output_without_refresh(retention_s: float, speed_target: float) -> float:
    """Largest output length whose KV a gain-cell tier holds without refresh: L_out <= retention x T."""
    return retention_s * speed_target
