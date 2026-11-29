"""Efficiency per traffic class: the continuous form of "one eta per regime" (Phase 4 plan, Sections 4.1 and 5).

Every speed of Phases 0 to 3 is a roofline bound, a step time at the efficiency eta = 1. Published decode measurements reach
a different share of the bound for weight reads and for KV reads (`CALIBRATED_EFFICIENCY`). The step time takes one efficiency per
traffic class:

    memory time   t_mem = W / (eta_w BW) + K / (eta_kv BW)      per tier, with W the weight-class bytes and K the KV-class bytes
    compute time  t_c = F / (eta_c P)
    step time     the summed or overlapped bound of these, as before

The weight class covers the weights and the active experts. The KV class covers the KV cache (every KV class of the step), the
recurrent state and the SRAM-served share of the KV. Dequantization moves no bytes (its operations are in the FLOPs), so it falls under
eta_c. With W and K the bytes of a step this is one effective memory efficiency per step,

    eta_eff = (W + K) / (W / eta_w + K / eta_kv),

continuous in rho = K / W: it equals eta_w in the weight-bound limit (rho -> 0), eta_kv in the KV-bound limit (rho -> infinity) and
eta when eta_w = eta_kv = eta. This is the continuous form of one eta per regime: the regime of a workload picks the weight of each
class, instead of a switch at rho = 1.

The weight-class efficiency is `HardwareConfig.efficiency` (and `Design.efficiency`), which keeps its meaning when the other two are
`None`: `None` means equal to `efficiency`. With all three equal to eta every time scales by 1 / eta, and with all three 1 nothing
changes (the results of Phases 0 to 3).

A step is memory-bound while t_mem >= t_c, so the switch point between two interventions that act on the memory time holds on the
effective traffic ratio rho eta_w / eta_kv, and the context at which it is crossed scales by about eta_kv / eta_w
(`kvroofline.analysis.general_ceilings.switch_point`).
"""

from dataclasses import dataclass

SOURCE = "published decode measurements (Chen 2026; SLIM; FlashDecoding++; Recasens 2025), arXiv 2605.30571, 2607.29575, 2311.01282, 2503.08311"


@dataclass(frozen=True)
class EfficiencyCase:
    """Efficiencies of the three traffic classes of one case: weights, KV (and recurrent state), compute."""

    name: str
    weights: float
    kv: float
    compute: float

    def fields(self) -> dict[str, float]:
        """The `HardwareConfig` / `Design` fields that set this case."""
        return {"efficiency": self.weights, "efficiency_kv": self.kv, "efficiency_compute": self.compute}

    @property
    def kv_penalty(self) -> float:
        """kappa = eta_w / eta_kv: the factor by which a KV byte counts against a weight byte in the step time."""
        return self.weights / self.kv


NOMINAL_EFFICIENCY = EfficiencyCase("nominal", 1.0, 1.0, 1.0)

# Production decode kernels (vLLM, TensorRT-LLM, FlashDecoding++), from 381 published step-time measurements converted to
# eta = predicted roofline time / measured time. The compute efficiency has no published compute-bound decode point behind it:
# it is set equal to the weight efficiency, as an assumption, in the low and high cases too. Low and high bound the range of the
# production-kernel points of each class.
CALIBRATED_EFFICIENCY = EfficiencyCase("calibrated", 0.70, 0.65, 0.70)
CALIBRATED_EFFICIENCY_LOW = EfficiencyCase("low", 0.55, 0.48, 0.55)
CALIBRATED_EFFICIENCY_HIGH = EfficiencyCase("high", 0.84, 0.90, 0.84)

EFFICIENCY_CASES = {c.name: c for c in (CALIBRATED_EFFICIENCY, CALIBRATED_EFFICIENCY_LOW, CALIBRATED_EFFICIENCY_HIGH)}


def case_fields(case: EfficiencyCase | None) -> dict[str, float]:
    """Fields that apply `case` to a `HardwareConfig` or `Design`; none for `None` (the object keeps its own efficiency)."""
    return {} if case is None else case.fields()


def etas(case: EfficiencyCase | None) -> tuple[float, float, float]:
    """(eta_w, eta_kv, eta_c) of `case`; (1, 1, 1) for `None`."""
    return (1.0, 1.0, 1.0) if case is None else (case.weights, case.kv, case.compute)


def effective_memory_efficiency(weight_bytes: float, kv_bytes: float, eta_w: float, eta_kv: float) -> float:
    """eta_eff = (W + K) / (W / eta_w + K / eta_kv): the efficiency of a step that moves W weight-class and K KV-class bytes."""
    if eta_w == eta_kv:
        return eta_w
    return (weight_bytes + kv_bytes) / (weight_bytes / eta_w + kv_bytes / eta_kv)


def class_time(weight_time: float, total_time: float, eta_w: float, eta_kv: float) -> float:
    """Time of a memory tier at its class efficiencies, from its time at eta = 1 (`total_time`) and the weight-class part of that
    time (`weight_time`): weight_time / eta_w + (total_time - weight_time) / eta_kv. With equal efficiencies it is `total_time / eta`."""
    if eta_w == eta_kv:
        return total_time / eta_w
    return weight_time / eta_w + (total_time - weight_time) / eta_kv
