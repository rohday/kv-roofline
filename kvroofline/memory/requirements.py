"""What each data class of a decode step requires from a memory, and which technologies meet the requirements on
endurance and retention (Phase 3 plan, Sections 2.2, 4 item 2 and 5.5).

For a speed target T (tokens per second per request) and tau tokens accepted per request per step, the step rate is
T / tau. Per class c, from the per-class record of `decode_step`:

- read bandwidth R_c T / tau and write bandwidth W_c T / tau;
- capacity F_c, access granularity g_c;
- retention: the data lifetime in seconds, lambda_c tau / T, at most the device lifetime Y (data held for the
  deployment, such as weights, must survive the device lifetime);
- writes per cell over the device lifetime, with uniform wear levelling over the class's footprint:
  N_w = W_c (T / tau) Y / F_c;
- tolerated bit-error rate: an input range until Phase 4 measures it (`TOLERATED_BER`).

Fit (Section 5.5). A technology holds a class if its retention is at least the class's retention requirement.
Otherwise it must refresh: technologies in `REFRESHED` refresh in place (the cost is static power, counted in the
energy model); the others refresh by rewriting the data once per retention interval, which adds Y / retention
writes per cell. A technology survives a class if its endurance is at least the decode writes plus those refresh
writes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from kvroofline.memory.technologies import YEAR_S, Technology
from kvroofline.workload.analytical_decode import DecodeStep

# Decisions of the plan (Section 10)
SPEED_TARGETS = (10.0, 20.0, 50.0, 100.0)  # tokens per second per request
OUTPUT_LENGTHS = (256, 1024, 4096, 16384)  # tokens per request
DEVICE_LIFETIME_YEARS = 5.0
DEVICE_LIFETIMES_YEARS = (3.0, 5.0, 7.0)  # nominal and sensitivity
TOLERATED_BER = (1e-15, 1e-6)  # per bit, after ECC; measured in Phase 4

# Technologies that refresh in place without wear: DRAM and gain cells (their refresh is in their static power)
REFRESHED = frozenset({"edram-si", "edram-os", "hbm3", "hbm3e", "hbm4", "lpddr5x", "cxl-ddr5"})


@dataclass(frozen=True)
class ClassRequirement:
    """Requirements of one data class at a speed target, all requests of the batch together."""

    name: str
    read_bandwidth: float  # bytes per second
    write_bandwidth: float  # bytes per second
    capacity_bytes: float
    granularity_bytes: float | None
    lifetime_steps: float | None  # from the per-class record; inf for the deployment
    retention_s: float | None  # seconds an entry must be held, at most the device lifetime; None if unknown
    writes_per_cell: float  # over the device lifetime, with uniform wear levelling
    tolerated_ber: tuple[float, float] = TOLERATED_BER


def step_rate(step: DecodeStep, speed_target: float) -> float:
    """Decode steps per second at `speed_target` tokens per second per request: T / tau."""
    if speed_target <= 0:
        raise ValueError("speed_target must be positive")
    return speed_target * step.batch / step.tokens


def requirements(
    step: DecodeStep, speed_target: float, device_lifetime_years: float = DEVICE_LIFETIME_YEARS
) -> tuple[ClassRequirement, ...]:
    """The requirements of every data class of `step` (plan, Section 2.2), in the order of the per-class record.

    The step should be built with `output_tokens`, so that the retention of the global KV and the latent is known;
    otherwise their `retention_s` is None.
    """
    if device_lifetime_years <= 0:
        raise ValueError("device_lifetime_years must be positive")
    rate = step_rate(step, speed_target)
    life_s = device_lifetime_years * YEAR_S
    out = []
    for r in step.data_classes:
        retention = None if r.lifetime_steps is None else min(r.lifetime_steps / rate, life_s)
        writes = r.bytes_written * rate * life_s / r.footprint_bytes if r.bytes_written else 0.0
        out.append(
            ClassRequirement(
                name=r.name,
                read_bandwidth=r.bytes_read * rate,
                write_bandwidth=r.bytes_written * rate,
                capacity_bytes=r.footprint_bytes,
                granularity_bytes=r.granularity_bytes,
                lifetime_steps=r.lifetime_steps,
                retention_s=retention,
                writes_per_cell=writes,
            )
        )
    return tuple(out)


# Retention outcomes
HOLDS = "holds"  # retention at least the requirement
REFRESH = "refresh"  # refreshed in place (DRAM, gain cells): costs static power, no wear
REWRITE = "rewrite"  # non-volatile with shorter retention: rewritten once per retention interval, which wears


@dataclass(frozen=True)
class Fit:
    """Endurance and retention of one technology against one class requirement (plan, Section 5.5)."""

    technology: str
    data_class: str
    retention: str  # HOLDS, REFRESH or REWRITE; an unknown retention requirement is taken as the device lifetime
    retention_margin: float  # technology retention over required retention (inf for a technology without loss)
    refresh_writes_per_cell: float  # added by REWRITE over the device lifetime
    endurance_margin: float  # endurance over (decode writes + refresh writes); inf if no writes or no wear-out
    endurance_margin_low: float  # the same with the technology's low endurance

    @property
    def survives(self) -> bool:
        """The nominal endurance covers the writes."""
        return self.endurance_margin >= 1.0


def kv_min_context(
    endurance: float, speed_target: float, device_lifetime_years: float = DEVICE_LIFETIME_YEARS, tau: float = 1.0
) -> float:
    """Smallest context at which dense, unquantized global KV survives `endurance` writes per cell.

    For such KV W_c / F_c = 1/C (one token written per C stored), so N_w = Y T / (tau C), and N_w <= E gives
    C >= Y T / (tau E). Zero for a technology without wear-out.
    """
    return device_lifetime_years * YEAR_S * speed_target / (tau * endurance)


def _margin(capacity: float, need: float) -> float:
    if need == 0 or math.isinf(capacity):
        return math.inf
    return capacity / need


def fit(tech: Technology, req: ClassRequirement, device_lifetime_years: float = DEVICE_LIFETIME_YEARS) -> Fit:
    """Endurance and retention fit of `tech` for `req` at the nominal values (low endurance as a second margin)."""
    retention = tech.retention_s.nominal if tech.retention_s is not None else math.inf
    need = req.retention_s if req.retention_s is not None else device_lifetime_years * YEAR_S
    retention_margin = _margin(retention, need)
    refresh_writes = 0.0
    if retention_margin >= 1.0:
        outcome = HOLDS
    elif tech.key in REFRESHED:
        outcome = REFRESH
    else:
        outcome = REWRITE
        refresh_writes = device_lifetime_years * YEAR_S / retention
    writes = req.writes_per_cell + refresh_writes
    endurance = tech.endurance_cycles
    nominal = endurance.nominal if endurance is not None else math.inf
    low = endurance.low if endurance is not None else math.inf
    return Fit(
        technology=tech.key,
        data_class=req.name,
        retention=outcome,
        retention_margin=retention_margin,
        refresh_writes_per_cell=refresh_writes,
        endurance_margin=_margin(nominal, writes),
        endurance_margin_low=_margin(low, writes),
    )
