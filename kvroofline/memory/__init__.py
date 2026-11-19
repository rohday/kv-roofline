"""Memory side of the decode model: accelerator configurations and the two-tier SRAM and HBM roofline."""

from kvroofline.memory.hardware import BASELINE, H100_SXM, HardwareConfig
from kvroofline.memory.hierarchical_roofline import RooflineResult, chips_needed, evaluate, evaluate_decode, fits_in_hbm

__all__ = [
    "BASELINE",
    "H100_SXM",
    "HardwareConfig",
    "RooflineResult",
    "chips_needed",
    "evaluate",
    "evaluate_decode",
    "fits_in_hbm",
]
