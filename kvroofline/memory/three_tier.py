"""Three-tier roofline with placements, effective bandwidth, ECC and energy (Phase 3 plan, Section 4, items 3-7).

Tiers: 0 on chip (optional), 1 main memory, 2 capacity tier (optional). Each tier is a `Tier`: per-chip data
capacity, peak data bandwidths, energy per data bit, static power, latency, requests in flight and access size.
`design_from_hardware` builds the two tiers of Phases 0 to 2 from a `HardwareConfig`; `on_chip_tier`, `main_tier` and
`capacity_tier` build tiers from the technologies of `kvroofline/memory/technologies.py`.

Step time keeps the convention of the two-tier model: memory tiers serialized, compute overlapped,
t = max(t_compute, t0 + t1 + t2) / eta, with t_i the bytes tier i moves over its effective bandwidth. Two other
bounds are reported (plan, Section 11, item 1): `t_prefetch`, with tier 2 concurrent with tiers 0 and 1 (transfers
over the capacity tier's own link prefetched), and `t_overlapped`, with every tier concurrent.

Conventions:

- **Inclusion.** Tier 0 holds a copy of data that tier 1 also holds, as the SRAM of the two-tier model does, so it
  adds no capacity. Tier 2 is exclusive: data offloaded to it is not in tier 1.
- **Placements** (plan, Section 4, item 4). Weights, active experts and recurrent state are in tier 1.
  - BASELINE: tier 0 holds a uniform share of the KV cache (alpha = S0 / F_KV, or the attention-shape share of
    the two-tier model for sparse reads when `attention` is given).
  - HOT_KV: tier 0 holds the windowed KV first (read in full every step), then the most recent tokens of the global
    KV and latent with the attention sinks. With dense reads every held byte is read, as under BASELINE. With Quest
    sparse reads the held tokens are assumed to be among the selected ones (the recent window and the sinks receive
    high attention), up to the token budget; this needs no attention statistics. With `attention`, the sensitivity
    case, the share follows the attention model of Phase 0 instead (uniform models only).
  - COLD_KV: the global KV and latent that do not fit in tier 1 beside the weights, the recurrent state and the
    windowed KV are offloaded to tier 2. Pages are selected uniformly, so tier 2 serves the offloaded share of the
    reads. New tokens are written to tier 1; while there is an offloaded share, the oldest token moves to tier 2
    every step (read from tier 1, written to tier 2).
  - EXPERT_OFFLOAD: tier 1 holds the shared weights, the recurrent state, the KV cache and as many routed experts
    as fit, the most popular first (routing of `MoESpec`); the other experts stay in tier 2 and are read from it
    when the batch selects them.
- **Effective bandwidth** (item 5, calibrated against Ramulator 2.1 in step 4; plan, Section 11, item 2). A read of
  g bytes moves g' = ceil(g / a) a bytes from a tier with access size a. BW_eff = min(eta(g') BW_peak,
  N_out g' / (L + g' / BW_peak)): Little's law for N_out requests in flight (channels x `QUEUE_DEPTH`, or the
  technology's own requests in flight per unit where it gives them, as for the NAND SSD), each taking
  the latency plus its own transfer time, under the plateau eta(g') BW_peak that requests of g' bytes reach. The
  row-locality efficiency eta(g') = k / (k + k0), k = max(1, g' / S) with S the stripe (the bytes a request spans to
  place one transaction in every channel of the tier), is fitted to the simulator for the DRAM technologies
  (`ROW_LOCALITY`, k0 and the simulated stripe per unit); other tiers have eta = 1. A tier without a latency or channel
  count is not
  limited by Little's law. The plan's form min(BW_peak, N_out g / L) is the limit g' << BW_peak L, eta = 1. Writes use
  the class's access size too: new tokens are appended to the current page and written in page-sized units, as
  offloading systems coalesce them, so a token's KV is not rounded up to a flash page on its own.
- **ECC** (item 7). On-chip macro figures (density, macro bandwidth, energy) are raw: with ECC overhead e the data
  capacity and bandwidth are the raw values over 1 + e and the energy per data bit is (1 + e) times the raw value.
  Product figures (HBM, LPDDR5X, DDR5, flash) are data figures with side-band ECC: capacity and bandwidth are kept
  and energy and static power are (1 + e) times the published values. `ecc=False` drops the overhead (the "KV without
  ECC" sensitivity case for the on-chip tier).
- **Energy** (item 6). Per tier: read and write energy per bit times the bytes moved, and static power (leakage,
  refresh, background) times the step time. A tier whose static power is refresh (gain cells) does not refresh when
  every class it holds lives no longer than its retention. With `writes=False` the accounting of Phases 0 to 2 is
  used: the KV of the new token is not written, and the recurrent state is read and written at the read bandwidth
  and read energy.

- **Efficiency** (`kvroofline.memory.efficiency`). The times above are the bound at eta = 1. The step times scale the weight-class
  time of each tier (weights and active experts) by 1 / eta_w, its KV-class time (KV cache, recurrent state) by 1 / eta_kv, and
  compute by 1 / eta_c, then take the bounds. Dequantization moves no bytes: its operations are in the FLOPs, under eta_c. With the
  three equal every time is divided by eta; with all three 1 the results of the earlier phases are unchanged.

Multi-chip designs scale every per-chip capacity, bandwidth, in-flight count, static power and peak compute by
`n_chips`, as the two-tier model does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from kvroofline.cost.energy import GiB, MiB, PJ, sram_read_pj_per_bit
from kvroofline.cost.hbm import HBMConfig, hbm_config
from kvroofline.cost.params import NOMINAL, CostParams
from kvroofline.memory.efficiency import class_time
from kvroofline.memory.hardware import HardwareConfig
from kvroofline.memory.hierarchical_roofline import _sparse_sram_share
from kvroofline.memory.technologies import BY_KEY, Value
from kvroofline.workload.analytical_decode import (
    EXPERTS_ACTIVE,
    EXPERTS_INACTIVE,
    KV_GLOBAL,
    KV_LATENT,
    KV_WINDOW,
    RECURRENT_STATE,
    WEIGHTS,
    DecodeStep,
)
from kvroofline.workload.attention import AttentionMix, AttentionShape
from kvroofline.workload.model_params import MoESpec

# Placements (plan, Section 4, item 4)
BASELINE = "baseline"
HOT_KV = "hot_kv"
COLD_KV = "cold_kv"
EXPERT_OFFLOAD = "expert_offload"
PLACEMENTS = (BASELINE, HOT_KV, COLD_KV, EXPERT_OFFLOAD)

# Requests in flight per independent channel (an HBM pseudo-channel, a DDR5 subchannel, an LPDDR5 channel): the read
# queue of the controllers simulated in Ramulator 2.1 (64 per independent channel, 128 per HBM channel; plan, Section
# 11, item 2; docs/phase3-ramulator.md). Ramulator's default of 32 per HBM channel caps a stack at about half its pins.
QUEUE_DEPTH = 64

# Row locality per unit, fitted to Ramulator 2.1 (kvroofline/memory/ramulator_check.py; a test checks these against the
# fit): (k0, the row-miss cost in transaction times; the stripe in bytes, channels x transaction bytes of one simulated
# unit). HBM3 for HBM3 and HBM3E, HBM4 for HBM4, DDR5 for DDR5 behind CXL, LPDDR5 for LPDDR5X.
ROW_LOCALITY = {
    "hbm3": (1.85, 512.0),
    "hbm3e": (1.85, 512.0),
    "hbm4": (1.64, 1024.0),
    "cxl-ddr5": (0.03, 128.0),
    "lpddr5x": (1.42, 128.0),
}
# Channels per unit where the technology gives none, for the requests in flight. ASSUMPTION: a x64 LPDDR5X package has
# four x16 channels; a DDR5 DIMM behind a CXL expander two 32-bit subchannels (the simulated units).
ASSUMED_CHANNELS = {"lpddr5x": 4, "cxl-ddr5": 2}

# Capacity-tier technologies whose link is shared by all units (one NVLink-C2C to a Grace-like memory); for the
# others each unit has its own link (a PCIe or CXL x16 per expander or drive). High-bandwidth flash sits on the
# package like HBM and has no link.
SHARED_LINK = frozenset({"lpddr5x"})
# On-chip technologies whose static power is refresh (skipped when data lives shorter than the retention)
REFRESH_ONLY = frozenset({"edram-si", "edram-os"})
# Capacity at which on-chip read energies are quoted (the 128 MiB reference of the SRAM energy fit)
ON_CHIP_REFERENCE_MIB = 128.0

KV_CLASSES = (KV_GLOBAL, KV_WINDOW, KV_LATENT)
GLOBAL_KV = (KV_GLOBAL, KV_LATENT)  # classes that grow with the context and may be offloaded


@dataclass(frozen=True)
class Tier:
    """One memory tier of one chip. Capacities, bandwidths and energies are per data byte or bit."""

    name: str
    capacity: float  # data bytes; for tier 0 the KV-available capacity
    read_bandwidth: float  # peak data B/s
    write_bandwidth: float  # peak data B/s
    read_pj_per_bit: float  # per data bit moved, including ECC and the link
    write_pj_per_bit: float
    static_w: float  # W of the whole tier: leakage, refresh or background power
    refresh_only: bool = False  # the static power is refresh, not needed if data lives shorter than the retention
    retention_s: float = math.inf
    latency_s: float = 0.0  # 0: not limited by Little's law
    outstanding: float = math.inf  # requests in flight
    access_bytes: float = 0.0  # 0: no rounding of reads to an access size
    stripe_bytes: float = 0.0  # per chip: bytes a request spans to place one transaction in every channel
    row_miss_k0: float = 0.0  # row-miss cost in transaction times; 0: no row-locality efficiency
    area_mm2: float = 0.0  # on-chip area (tier 0 built from a technology)

    def bytes_moved(self, nbytes: float, granularity: float | None) -> float:
        """Bytes moved to read or write `nbytes` in accesses of `granularity` bytes (rounded up to the access size)."""
        if not self.access_bytes or not granularity or nbytes == 0:
            return nbytes
        moved = math.ceil(granularity / self.access_bytes - 1e-9) * self.access_bytes
        return nbytes * max(1.0, moved / granularity)

    def efficiency(self, granularity: float | None) -> float:
        """Row-locality efficiency eta(g) = k / (k + k0), k = max(1, g' / stripe); 1 without k0."""
        if not self.row_miss_k0 or not self.stripe_bytes or not granularity:
            return 1.0
        k = max(1.0, self.bytes_moved(granularity, granularity) / self.stripe_bytes)
        return k / (k + self.row_miss_k0)

    def effective_bandwidth(self, peak: float, granularity: float | None, n_chips: int = 1) -> float:
        """min(eta(g) peak, N_out g' / (L + g' / peak)) per chip, times `n_chips` (g' the bytes moved per request):
        Little's law for N_out requests that each take the latency plus their own transfer time, under the plateau
        that requests of g bytes reach (formula C of docs/phase3-ramulator.md)."""
        bw = self.efficiency(granularity) * peak * n_chips
        if not self.latency_s or math.isinf(self.outstanding) or not granularity:
            return bw
        moved = self.bytes_moved(granularity, granularity)
        return min(bw, self.outstanding * n_chips * moved / (self.latency_s + moved / peak))


@dataclass(frozen=True)
class Design:
    """A three-tier system of `n_chips` identical chips."""

    name: str
    main: Tier
    peak_flops: float
    on_chip: Tier | None = None
    capacity: Tier | None = None
    efficiency: float = 1.0  # eta of the weight class (weights, active experts)
    n_chips: int = 1
    efficiency_kv: float | None = None  # eta of the KV class (KV cache, recurrent state); None: equal to `efficiency`
    efficiency_compute: float | None = None  # eta of compute; None: equal to `efficiency`

    @property
    def eta_kv(self) -> float:
        return self.efficiency if self.efficiency_kv is None else self.efficiency_kv

    @property
    def eta_compute(self) -> float:
        return self.efficiency if self.efficiency_compute is None else self.efficiency_compute

    def tier(self, i: int) -> Tier | None:
        return (self.on_chip, self.main, self.capacity)[i]


@dataclass(frozen=True)
class Load:
    """Bytes a data class reads and writes in one tier during one step."""

    tier: int
    data_class: str
    read: float
    written: float
    granularity: float | None
    lifetime_steps: float | None
    legacy_read: bool = False  # Phases 0-2 accounting: the write is counted as a read (recurrent state)


@dataclass(frozen=True)
class TierUse:
    read_bytes: float  # bytes moved by reads (after rounding to the access size)
    write_bytes: float
    stored_bytes: float
    time: float  # s, at efficiency 1
    weight_time: float = 0.0  # s, the part of `time` spent on weights and active experts (the weight class)


@dataclass(frozen=True)
class ThreeTierResult:
    step: DecodeStep
    design: str
    placement: str
    loads: tuple[Load, ...]
    tiers: tuple[TierUse, TierUse, TierUse]
    t_compute: float  # s, before efficiency scaling
    efficiency: float  # eta of the weight class
    feasible: bool  # tiers 1 and 2 hold their data
    kv_offloaded_share: float = 0.0  # COLD_KV: share of the global KV in tier 2
    experts_resident: float | None = None  # EXPERT_OFFLOAD: routed experts held in tier 1
    writes: bool = True
    efficiency_kv: float | None = None  # eta of the KV class; None: equal to `efficiency`
    efficiency_compute: float | None = None  # eta of compute; None: equal to `efficiency`

    @property
    def eta_kv(self) -> float:
        return self.efficiency if self.efficiency_kv is None else self.efficiency_kv

    @property
    def eta_compute(self) -> float:
        return self.efficiency if self.efficiency_compute is None else self.efficiency_compute

    @property
    def _uniform(self) -> bool:
        return self.eta_kv == self.efficiency == self.eta_compute

    @property
    def t_memory(self) -> float:
        """Sum of the tier times at efficiency 1."""
        return sum(u.time for u in self.tiers)

    @property
    def t_compute_scaled(self) -> float:
        """Compute time at its efficiency."""
        return self.t_compute / self.eta_compute

    @property
    def tier_times(self) -> tuple[float, float, float]:
        """Time of each tier at the class efficiencies (the tier's weight-class time over eta_w plus its KV-class time over eta_kv)."""
        e, k = self.efficiency, self.eta_kv
        return tuple(class_time(u.weight_time, u.time, e, k) for u in self.tiers)

    @property
    def t_memory_scaled(self) -> float:
        return sum(self.tier_times)

    @property
    def t_summed(self) -> float:
        """Step time with the memory tiers serialized and compute overlapped (the model's convention)."""
        if self._uniform:
            return max(self.t_compute, self.t_memory) / self.efficiency
        return max(self.t_compute_scaled, self.t_memory_scaled)

    @property
    def t_overlapped(self) -> float:
        """Step time with every tier and compute fully concurrent."""
        if self._uniform:
            return max(self.t_compute, *(u.time for u in self.tiers)) / self.efficiency
        return max(self.t_compute_scaled, *self.tier_times)

    @property
    def t_prefetch(self) -> float:
        """Step time with tiers 0 and 1 serialized (they share the chip's load path) and tier 2 concurrent with them:
        max(t_compute, t0 + t1, t2) / eta. Tier 2 sits behind its own link and copy engines, so its transfers can be
        prefetched while the chip reads tiers 0 and 1; this holds when what to fetch is known a step or layer ahead
        (expert routing, layer-ahead or speculative page selection). Without tier 2 it equals `t_summed`."""
        if self._uniform:
            t = self.tiers
            return max(self.t_compute, t[0].time + t[1].time, t[2].time) / self.efficiency
        t = self.tier_times
        return max(self.t_compute_scaled, t[0] + t[1], t[2])

    @property
    def throughput(self) -> float:
        """Tokens per second for the whole batch, from the summed bound."""
        return self.step.tokens / self.t_summed

    @property
    def limiter(self) -> str:
        """'compute' or the tier ('tier0', 'tier1', 'tier2') with the largest time (compared at the class efficiencies)."""
        if self._uniform:
            c, times = self.t_compute, [u.time for u in self.tiers]
        else:
            c, times = self.t_compute_scaled, self.tier_times
        if c >= sum(times):
            return "compute"
        return f"tier{max(range(3), key=lambda i: times[i])}"


# Tier builders


def _pick(value: Value | None, corner: str, default: float = 0.0) -> float:
    if value is None:
        return default
    return {"nominal": value.nominal, "low": value.low, "high": value.high}[corner]


def design_from_hardware(hw: HardwareConfig, params: CostParams = NOMINAL, hbm: HBMConfig | None = None) -> Design:
    """The two tiers of Phases 0 to 2: SRAM and HBM with the parameters of `kvroofline/cost/`, no ECC, no latency."""
    gen = (hbm or hbm_config(hw.hbm_bandwidth)).generation
    sram_pj = sram_read_pj_per_bit(hw.sram_capacity, params)
    hbm_pj = gen.read_pj_per_bit * params.hbm_read_energy_scale
    sram = Tier(
        name="SRAM",
        capacity=hw.sram_capacity,
        read_bandwidth=hw.sram_bandwidth,
        write_bandwidth=hw.sram_bandwidth,
        read_pj_per_bit=sram_pj,
        write_pj_per_bit=sram_pj,
        static_w=params.sram_leak_w_per_gib * hw.sram_capacity / GiB if params.include_sram_leakage else 0.0,
    )
    main = Tier(
        name=gen.name,
        capacity=hw.hbm_capacity,
        read_bandwidth=hw.hbm_bandwidth,
        write_bandwidth=hw.hbm_bandwidth,
        read_pj_per_bit=hbm_pj,
        write_pj_per_bit=hbm_pj,
        static_w=params.hbm_bg_w_per_gib * hw.hbm_capacity / GiB if params.include_hbm_background else 0.0,
    )
    return Design(hw.name, main, hw.peak_flops, sram, None, hw.efficiency, hw.n_chips, hw.efficiency_kv, hw.efficiency_compute)


def on_chip_tier(
    key: str,
    capacity: float | None = None,
    area_mm2: float | None = None,
    ecc: bool = True,
    corner: str = "nominal",
    params: CostParams = NOMINAL,
) -> Tier:
    """Tier 0 of technology `key`, sized by data `capacity` (bytes) or by `area_mm2`.

    Bandwidth is the technology's per-die value, independent of the size, as for the SRAM of Phases 0 to 2. Read and
    write energies scale with capacity as the SRAM energy fit (`sram_read_pj_per_bit`), relative to the 128 MiB at
    which they are quoted, so planar SRAM gives the energy of the two-tier model.
    """
    t = BY_KEY[key]
    if t.tier != "on-chip":
        raise ValueError(f"{key} is not an on-chip technology")
    if (capacity is None) == (area_mm2 is None):
        raise ValueError("give exactly one of capacity and area_mm2")
    e = _pick(t.ecc_overhead, corner) if ecc else 0.0
    density = _pick(t.density_mib_per_mm2, corner) * MiB  # raw bytes per mm²
    if capacity is None:
        capacity = area_mm2 * density / (1 + e)
    area = capacity * (1 + e) / density
    scale = sram_read_pj_per_bit(capacity, params) / sram_read_pj_per_bit(ON_CHIP_REFERENCE_MIB * MiB, params)
    read_bw = _pick(t.read_bandwidth_gb_s, corner) * 1e9 / (1 + e)
    write_bw = _pick(t.write_bandwidth_gb_s, corner, read_bw * (1 + e) / 1e9) * 1e9 / (1 + e)
    read_pj = _pick(t.read_energy_pj_per_bit, corner)
    write_pj = _pick(t.write_energy_pj_per_bit, corner, read_pj)
    return Tier(
        name=key,
        capacity=capacity,
        read_bandwidth=read_bw,
        write_bandwidth=write_bw,
        read_pj_per_bit=read_pj * scale * (1 + e),
        write_pj_per_bit=write_pj * scale * (1 + e),
        static_w=_pick(t.static_w_per_gib, corner) * capacity * (1 + e) / GiB,
        refresh_only=key in REFRESH_ONLY,
        retention_s=_pick(t.retention_s, corner, math.inf),
        area_mm2=area,
    )


def main_tier(hbm: HBMConfig, capacity: float = 192e9, ecc: bool = True, corner: str = "nominal") -> Tier:
    """Tier 1: `hbm.stacks` stacks of its generation, holding `capacity` bytes (192 GB per chip, as in Phases 0 to 2).

    The read energy is the generation's value of `kvroofline/cost/hbm.py` (the technology nominal); bandwidth the
    stack count times the bandwidth per stack.
    """
    t = BY_KEY[hbm.generation.name.lower()]
    e = _pick(t.ecc_overhead, corner) if ecc else 0.0
    read_pj = hbm.generation.read_pj_per_bit if corner == "nominal" else _pick(t.read_energy_pj_per_bit, corner)
    return Tier(
        name=f"{hbm.stacks}x {hbm.generation.name}",
        capacity=capacity,
        read_bandwidth=hbm.bandwidth,
        write_bandwidth=hbm.stacks * _pick(t.write_bandwidth_gb_s, corner) * 1e9,
        read_pj_per_bit=read_pj * (1 + e),
        write_pj_per_bit=_pick(t.write_energy_pj_per_bit, corner) * (1 + e),
        static_w=_pick(t.static_w_per_gib, corner) * capacity / GiB * (1 + e),
        retention_s=_pick(t.retention_s, corner, math.inf),
        latency_s=_pick(t.read_latency_ns, corner) * 1e-9,
        outstanding=_pick(t.channels, corner, math.inf) * hbm.stacks * QUEUE_DEPTH,
        access_bytes=_pick(t.access_bytes, corner),
        stripe_bytes=ROW_LOCALITY.get(t.key, (0.0, 0.0))[1] * hbm.stacks,
        row_miss_k0=ROW_LOCALITY.get(t.key, (0.0, 0.0))[0],
    )


def capacity_tier(key: str, units: int, ecc: bool = True, corner: str = "nominal") -> Tier:
    """Tier 2: `units` units (packages, expanders, stacks or drives) of technology `key`.

    Bandwidth is the units' bandwidth, limited by the link (shared for `SHARED_LINK`, one per unit otherwise);
    energy per bit includes the link.
    """
    t = BY_KEY[key]
    if t.tier not in ("capacity", "reference"):
        raise ValueError(f"{key} is not a capacity-tier technology")
    if units <= 0:
        raise ValueError("units must be positive")
    e = _pick(t.ecc_overhead, corner) if ecc else 0.0
    read_bw = units * _pick(t.read_bandwidth_gb_s, corner) * 1e9
    write_bw = units * _pick(t.write_bandwidth_gb_s, corner, read_bw / units / 1e9) * 1e9
    link = _pick(t.link_bandwidth_gb_s, corner, math.inf) * 1e9
    link_total = link if key in SHARED_LINK else link * units
    link_pj = _pick(t.link_energy_pj_per_bit, corner)
    read_pj = _pick(t.read_energy_pj_per_bit, corner)
    channels = _pick(t.channels, corner, ASSUMED_CHANNELS.get(key, math.inf))
    # requests in flight: given per unit (a drive's own concurrency), or channels x the controller queue
    outstanding = _pick(t.queue_depth, corner) * units if t.queue_depth else channels * units * QUEUE_DEPTH
    return Tier(
        name=f"{units}x {key}",
        capacity=units * _pick(t.capacity_gb, corner) * 1e9,
        read_bandwidth=min(read_bw, link_total),
        write_bandwidth=min(write_bw, link_total),
        read_pj_per_bit=read_pj * (1 + e) + link_pj,
        write_pj_per_bit=_pick(t.write_energy_pj_per_bit, corner, read_pj) * (1 + e) + link_pj,
        static_w=_pick(t.static_w_per_gib, corner) * units * _pick(t.capacity_gb, corner) * 1e9 / GiB * (1 + e),
        retention_s=_pick(t.retention_s, corner, math.inf),
        latency_s=_pick(t.read_latency_ns, corner) * 1e-9,
        outstanding=outstanding,
        access_bytes=_pick(t.access_bytes, corner),
        stripe_bytes=ROW_LOCALITY.get(key, (0.0, 0.0))[1] * units,
        row_miss_k0=ROW_LOCALITY.get(key, (0.0, 0.0))[0],
    )


# Placement


def _hot_share(step: DecodeStep, name: str, held: float) -> float:
    """Share of the reads of KV class `name` served by tier 0 when it holds the most recent `held` share of the
    class's tokens and those tokens are among the selected ones (HOT_KV main case)."""
    if held <= 0:
        return 0.0
    r = step.data_class(name)
    sp = step.sparsity
    if sp is None or name == KV_WINDOW or r.bytes_read == 0:
        return held
    f = sp.layer_fraction(step.context)
    if f >= 1.0:
        return held
    rho = r.bytes_read / r.footprint_bytes
    dense = (rho - f) / (1 - f)  # share of the class's layers that Quest leaves dense
    on_chip = dense * held + (1 - dense) * (held / sp.page_size + min(held, sp.token_budget / step.context))
    return on_chip / rho


def _routing(moe: MoESpec, step: DecodeStep) -> list[float]:
    """Probability that the step reads each routed expert, most popular first."""
    routed = step.batch * (1 if step.speculative is None else step.speculative.verified_positions)
    return [1 - (1 - q) ** routed for q in moe.selection_probabilities()]


def evaluate_three_tier(
    step: DecodeStep,
    design: Design,
    placement: str = BASELINE,
    moe: MoESpec | None = None,
    attention: AttentionShape | AttentionMix | None = None,
    writes: bool = True,
) -> ThreeTierResult:
    """Step time and per-tier traffic of `step` on `design` under `placement`.

    `moe` (the model's routed experts) is needed for EXPERT_OFFLOAD. `attention` selects the attention-shape share
    of the two-tier model (BASELINE) or the attention-model sensitivity case (HOT_KV); uniform models with Quest only.
    `writes=False` uses the accounting of Phases 0 to 2 (module docstring).
    """
    if placement not in PLACEMENTS:
        raise ValueError(f"unknown placement {placement!r}; expected one of {PLACEMENTS}")
    n = design.n_chips
    t0, t1, t2 = design.on_chip, design.main, design.capacity
    cap0 = t0.capacity * n if t0 is not None else 0.0
    cap1 = t1.capacity * n
    cap2 = t2.capacity * n if t2 is not None else 0.0
    rec = {r.name: r for r in step.data_classes}
    kv = {c: rec[c] for c in KV_CLASSES if c in rec}
    f_kv = step.kv_footprint_bytes
    f_window = kv[KV_WINDOW].footprint_bytes if KV_WINDOW in kv else 0.0
    f_global = sum(kv[c].footprint_bytes for c in GLOBAL_KV if c in kv)
    loads: list[Load] = []

    def add(tier: int, name: str, read: float, written: float, legacy: bool = False) -> None:
        if read or written:
            r = rec[name]
            loads.append(Load(tier, name, read, written, r.granularity_bytes, r.lifetime_steps, legacy))

    # Weights and experts
    stored2 = 0.0
    resident = None
    add(1, WEIGHTS, rec[WEIGHTS].bytes_read, 0.0)
    if EXPERTS_ACTIVE in rec:
        active = rec[EXPERTS_ACTIVE].bytes_read
        if placement == EXPERT_OFFLOAD:
            if moe is None:
                raise ValueError("EXPERT_OFFLOAD needs the model's MoESpec")
            expert_bytes = (rec[EXPERTS_ACTIVE].footprint_bytes + rec[EXPERTS_INACTIVE].footprint_bytes) / moe.n_experts
            shared = rec[WEIGHTS].footprint_bytes
            free = cap1 - shared - step.state_footprint_bytes - f_kv
            resident = min(moe.n_experts, max(0, math.floor(free / expert_bytes + 1e-9)))
            p = _routing(moe, step)
            from_t2 = min(active, expert_bytes * sum(p[resident:]))  # sum(p) expert_bytes is the step's active bytes
            stored2 += (moe.n_experts - resident) * expert_bytes
            add(1, EXPERTS_ACTIVE, active - from_t2, 0.0)
            add(2, EXPERTS_ACTIVE, from_t2, 0.0)
        else:
            add(1, EXPERTS_ACTIVE, active, 0.0)

    # Recurrent state
    if RECURRENT_STATE in rec:
        s = rec[RECURRENT_STATE]
        if writes:
            add(1, RECURRENT_STATE, s.bytes_read, s.bytes_written)
        else:
            add(1, RECURRENT_STATE, s.bytes_read + s.bytes_written, 0.0, legacy=True)

    # KV cache: offloaded share (COLD_KV) and tier-0 shares
    offloaded = 0.0
    if placement == COLD_KV and f_global > 0:
        free = cap1 - step.weight_capacity_bytes - step.state_footprint_bytes - f_window
        offloaded = min(1.0, max(0.0, f_global - max(free, 0.0)) / f_global)
        stored2 += offloaded * f_global
    share0: dict[str, float] = {}  # share of the class's reads served by tier 0
    held0: dict[str, float] = {}  # share of the class's footprint copied in tier 0
    if placement == HOT_KV:
        held_w = min(1.0, cap0 / f_window) if f_window else 0.0
        rest = cap0 - held_w * f_window
        held_g = min(1.0, rest / f_global) if f_global else 0.0
        for c in kv:
            held0[c] = held_w if c == KV_WINDOW else held_g
            if c == KV_WINDOW:
                share0[c] = held_w
            elif attention is not None and step.sparsity is not None:
                share0[c] = _sparse_sram_share(step, attention, held_g)
            else:
                share0[c] = _hot_share(step, c, held_g)
    else:
        in_t1 = f_kv - offloaded * f_global
        a = min(1.0, cap0 / in_t1) if in_t1 > 0 else 0.0
        if attention is not None and step.sparsity is not None and offloaded == 0:
            a = _sparse_sram_share(step, attention, a)
        held = min(1.0, cap0 / in_t1) if in_t1 > 0 else 0.0
        for c in kv:
            share0[c] = a * (1 - offloaded) if c in GLOBAL_KV else a
            held0[c] = held * (1 - offloaded) if c in GLOBAL_KV else held

    for c, r in kv.items():
        s2 = offloaded if c in GLOBAL_KV else 0.0
        s0 = share0[c]
        w = r.bytes_written if writes else 0.0
        if placement == HOT_KV:
            w0 = w if s0 > 0 else 0.0
        else:
            w0 = w * s0
        add(0, c, s0 * r.bytes_read, w0)
        moved = w if s2 > 0 else 0.0  # the oldest token moves from tier 1 to tier 2
        add(1, c, (1 - s0 - s2) * r.bytes_read + moved, w)
        add(2, c, s2 * r.bytes_read, moved)

    # Per-tier use
    uses = []
    for i in range(3):
        tier = design.tier(i)
        mine = [ld for ld in loads if ld.tier == i]
        if tier is None:
            if any(ld.read or ld.written for ld in mine):
                raise ValueError(f"placement {placement} puts data in tier {i}, which the design does not have")
            uses.append(TierUse(0.0, 0.0, 0.0, 0.0))
            continue
        rd = wr = time = weight_time = 0.0
        for ld in mine:
            r_moved = tier.bytes_moved(ld.read, ld.granularity)
            w_moved = tier.bytes_moved(ld.written, ld.granularity)
            rd += r_moved
            wr += w_moved
            before = time
            if r_moved:
                time += r_moved / tier.effective_bandwidth(tier.read_bandwidth, ld.granularity, n)
            if w_moved:
                time += w_moved / tier.effective_bandwidth(tier.write_bandwidth, ld.granularity, n)
            if ld.data_class in (WEIGHTS, EXPERTS_ACTIVE):
                weight_time += time - before
        stored = {
            0: sum(held0[c] * kv[c].footprint_bytes for c in kv),
            1: step.weight_capacity_bytes + step.state_footprint_bytes + f_kv - stored2,
            2: stored2,
        }[i]
        uses.append(TierUse(rd, wr, stored, time, weight_time))

    feasible = uses[1].stored_bytes <= cap1 and uses[2].stored_bytes <= cap2
    return ThreeTierResult(
        step=step,
        design=design.name,
        placement=placement,
        loads=tuple(loads),
        tiers=tuple(uses),
        t_compute=step.flops / (design.peak_flops * n),
        efficiency=design.efficiency,
        feasible=feasible,
        kv_offloaded_share=offloaded,
        experts_resident=resident,
        writes=writes,
        efficiency_kv=design.efficiency_kv,
        efficiency_compute=design.efficiency_compute,
    )


# Energy


@dataclass(frozen=True)
class ThreeTierEnergy:
    """Energy of one decode step for the whole batch, in joules; per-tier tuples are (tier 0, tier 1, tier 2)."""

    tokens: float
    step_time: float
    compute: float
    dequant: float
    read: tuple[float, float, float]
    write: tuple[float, float, float]
    static: tuple[float, float, float]
    refreshed: tuple[bool, bool, bool] = field(default=(True, True, True))  # static power charged

    @property
    def total(self) -> float:
        return self.compute + self.dequant + sum(self.read) + sum(self.write) + sum(self.static)

    @property
    def per_token(self) -> float:
        return self.total / self.tokens

    @property
    def power(self) -> float:
        return self.total / self.step_time


def three_tier_energy(result: ThreeTierResult, design: Design, params: CostParams = NOMINAL) -> ThreeTierEnergy:
    """Energy of `result` on `design`, using the summed time bound.

    Static power is paid by every chip for the whole step, except the refresh of a `refresh_only` tier whose data
    all lives no longer than its retention (lifetime in steps times the step time).
    """
    step = result.step
    t = result.t_summed
    read, write, static, charged = [], [], [], []
    for i in range(3):
        tier = design.tier(i)
        if tier is None:
            read.append(0.0), write.append(0.0), static.append(0.0), charged.append(False)
            continue
        mine = [ld for ld in result.loads if ld.tier == i]
        r = w = 0.0
        for ld in mine:
            r += tier.bytes_moved(ld.read, ld.granularity) * 8 * tier.read_pj_per_bit * PJ
            w += tier.bytes_moved(ld.written, ld.granularity) * 8 * tier.write_pj_per_bit * PJ
        lifetimes = [ld.lifetime_steps for ld in mine]
        skip = (
            tier.refresh_only
            and bool(mine)
            and all(life is not None and life * t <= tier.retention_s for life in lifetimes)
        )
        read.append(r)
        write.append(w)
        static.append(0.0 if skip else tier.static_w * design.n_chips * t)
        charged.append(not skip)
    return ThreeTierEnergy(
        tokens=step.tokens,
        step_time=t,
        compute=(step.flops_dense + step.flops_attn + step.flops_state) * params.op_pj * PJ,
        dequant=step.ops_dequant * params.deq_op_pj * PJ,
        read=tuple(read),
        write=tuple(write),
        static=tuple(static),
        refreshed=tuple(charged),
    )
