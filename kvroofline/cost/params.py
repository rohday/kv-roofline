"""Area and energy parameters (baseline spec, Section 7).

`NOMINAL` holds the values used by default. `SENSITIVITY_RANGES` gives the
low and high value of each uncertain parameter; the sensitivity analysis
builds variants with `dataclasses.replace(NOMINAL, field=value)`.
"""

from dataclasses import dataclass

GiB = 2**30


@dataclass(frozen=True)
class CostParams:
    # SRAM
    sram_area_mm2_per_mib: float = 0.36  # PRESERVE (7 nm L2), no node scaling
    sram_stacked: bool = True  # D8: added SRAM is a 3D-stacked die, exempt from the reticle limit
    sram_read_ref_pj_per_bit: tuple[tuple[float, float], ...] = (
        (128.0, 0.917),  # (capacity in MiB, pJ/bit); LLMET Table 2, 3 nm planar SRAM
        (1024.0, 2.42),
    )
    sram_leak_w_per_gib: float = 30.0  # MemExplorer Table II (10-50 W/GB), midpoint

    # HBM (per-generation bandwidth and energy are in hbm.py)
    hbm_stack_area_mm2: float = 16.2  # LLMCompass Table II: PHY 10.45 + controller 5.74 mm²
    hbm_bg_w_per_gib: float = 0.075  # MemExplorer Table II (50-100 mW/GB), midpoint
    # Multiplies the per-generation read energy in hbm.py. The range (spec, Section 7.1)
    # is 3.0-5.74 pJ/bit around the 3.9 pJ/bit nominal; it is applied to every generation.
    hbm_read_energy_scale: float = 1.0

    # Compute and dequantization
    op_pj: float = 0.71  # upper bound: H100 TDP / peak BF16 FLOP/s
    deq_op_pj: float = 0.71  # ASSUMPTION: same as a compute op
    dequant_area_mm2: float = 3.0  # ASSUMPTION, sized from Titanus's DQU (spec, Section 7.3)

    # Die
    base_die_mm2: float = 814.0  # H100
    reticle_mm2: float = 858.0  # 26 mm x 33 mm (MemExplorer)

    # Static power terms included in energy per token (D7)
    include_sram_leakage: bool = True
    include_hbm_background: bool = True


NOMINAL = CostParams()

SENSITIVITY_RANGES: dict[str, tuple[object, object]] = {
    "sram_area_mm2_per_mib": (0.25, 1.0),
    "sram_read_ref_pj_per_bit": (
        ((128.0, 0.1), (1024.0, 0.1)),  # MemExplorer SRAM die
        ((128.0, 0.917), (1024.0, 2.78)),  # LLMET 7 nm at 1 GB
    ),
    "sram_leak_w_per_gib": (10.0, 50.0),
    "hbm_bg_w_per_gib": (0.050, 0.100),
    "hbm_read_energy_scale": (3.0 / 3.9, 5.74 / 3.9),  # MemExplorer HBM3E; LLMET HBM3E with I/O
    "op_pj": (0.2, 0.71),
    "dequant_area_mm2": (1.0, 10.0),
}
