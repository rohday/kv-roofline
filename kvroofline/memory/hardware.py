"""Accelerator configurations (baseline spec, Section 4)."""

from dataclasses import dataclass, replace

MiB = 2**20

# Share of the H100's 50 MiB L2 reserved for activations and other non-KV data (spec, D2).
L2_NON_KV_SHARE = 0.25


@dataclass(frozen=True)
class HardwareConfig:
    """One chip, used `n_chips` times.

    All capacities, bandwidths and the peak compute are per chip. `evaluate`
    scales them by `n_chips` (ideal scaling: communication between chips is not
    modelled), while the cost model reads the per-chip values.
    """

    name: str
    peak_flops: float  # FLOP/s
    hbm_bandwidth: float  # B/s
    hbm_capacity: float  # B
    sram_capacity: float  # B available to the KV cache
    sram_bandwidth: float  # B/s
    efficiency: float = 1.0  # eta: achieved fraction of the roofline bound; calibrated in validation (the weight class when the others are set)
    n_chips: int = 1
    # eta of the KV class (KV cache, recurrent state) and of compute; None: equal to `efficiency` (kvroofline.memory.efficiency)
    efficiency_kv: float | None = None
    efficiency_compute: float | None = None

    @property
    def eta_kv(self) -> float:
        return self.efficiency if self.efficiency_kv is None else self.efficiency_kv

    @property
    def eta_compute(self) -> float:
        return self.efficiency if self.efficiency_compute is None else self.efficiency_compute


# Real H100 SXM (80 GB), used for validation with Llama-3-8B.
H100_SXM = HardwareConfig(
    name="H100-SXM",
    peak_flops=989e12,
    hbm_bandwidth=3.35e12,
    hbm_capacity=80e9,
    sram_capacity=50 * MiB * (1 - L2_NON_KV_SHARE),
    sram_bandwidth=5.5e12,
)

# Abstract baseline: H100 compute and SRAM with 192 GB of HBM, so Llama-3-70B in BF16 fits (spec, D1).
BASELINE = replace(H100_SXM, name="Baseline (H100-like, 192 GB HBM)", hbm_capacity=192e9)
