"""Two-tier (SRAM + HBM) roofline bound on decode step time (review, Section 7).

The SRAM-resident fraction alpha is computed from the KV footprint, not the
traffic: sparsity changes how much of the cache is read, not how much of it
fits on chip. KV accesses are assumed uniform over the cache, so a fraction
alpha of KV reads is served from SRAM. Weights are always streamed from HBM.
"""

from dataclasses import dataclass

from kvroofline.core.analytical_decode import DecodeStep, decode_step
from kvroofline.core.hardware import HardwareConfig
from kvroofline.core.kv_formats import BF16, KVFormat
from kvroofline.core.model_params import ModelConfig
from kvroofline.core.sparsity import QuestSparsity


@dataclass(frozen=True)
class RooflineResult:
    step: DecodeStep
    hardware: str
    sram_resident_fraction: float  # alpha
    sram_kv_bytes: float
    hbm_kv_bytes: float
    t_compute: float  # s, before efficiency scaling
    t_sram: float
    t_hbm: float
    efficiency: float
    feasible: bool  # weights and KV cache fit in HBM

    @property
    def hbm_bytes(self) -> float:
        return self.step.weight_bytes + self.hbm_kv_bytes

    @property
    def arithmetic_intensity(self) -> float:
        """FLOPs per HBM byte, counting only KV reads that miss SRAM (spec, Section 8.1)."""
        return self.step.flops / self.hbm_bytes

    @property
    def t_summed(self) -> float:
        """Step time with SRAM and HBM transfers serialized."""
        return max(self.t_compute, self.t_sram + self.t_hbm) / self.efficiency

    @property
    def t_overlapped(self) -> float:
        """Step time with SRAM and HBM transfers fully concurrent."""
        return max(self.t_compute, self.t_sram, self.t_hbm) / self.efficiency

    @property
    def throughput(self) -> float:
        """Tokens per second for the whole batch, from the summed bound."""
        return self.step.batch / self.t_summed

    @property
    def limiter(self) -> str:
        """Resource that sets the summed bound: 'compute', 'hbm' or 'sram'."""
        if self.t_compute >= self.t_sram + self.t_hbm:
            return "compute"
        return "hbm" if self.t_hbm >= self.t_sram else "sram"


def evaluate(step: DecodeStep, hw: HardwareConfig) -> RooflineResult:
    footprint = step.kv_footprint_bytes
    alpha = 1.0 if footprint == 0 else min(1.0, hw.sram_capacity / footprint)
    sram_kv = alpha * step.kv_traffic_bytes
    hbm_kv = step.kv_traffic_bytes - sram_kv
    return RooflineResult(
        step=step,
        hardware=hw.name,
        sram_resident_fraction=alpha,
        sram_kv_bytes=sram_kv,
        hbm_kv_bytes=hbm_kv,
        t_compute=step.flops / hw.peak_flops,
        t_sram=sram_kv / hw.sram_bandwidth,
        t_hbm=(step.weight_bytes + hbm_kv) / hw.hbm_bandwidth,
        efficiency=hw.efficiency,
        # The SRAM holds a copy of part of the cache, so HBM must still hold all of it.
        feasible=step.weight_bytes + footprint <= hw.hbm_capacity,
    )


def evaluate_decode(
    model: ModelConfig,
    context: int,
    batch: int,
    hw: HardwareConfig,
    kv_format: KVFormat = BF16,
    sparsity: QuestSparsity | None = None,
    bytes_per_weight: float = 2.0,
) -> RooflineResult:
    """Build the decode step for a workload and evaluate it on `hw`."""
    step = decode_step(model, context, batch, kv_format, sparsity, bytes_per_weight)
    return evaluate(step, hw)
