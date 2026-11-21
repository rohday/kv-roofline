"""Memory technologies for the three-tier model (Phase 3 plan, Section 3).

Every technology is described on the seven measures of MAIN.md (latency, bandwidth, density, energy per bit,
retention, endurance, error rate) plus the quantities the model needs around them (static power, ECC overhead,
access size, channels, the link to the accelerator). Each quantity is a `Value`: a nominal value with a low and a
high value for the sensitivity analysis, the source and the place in it, the kind of value, and whether the value
was re-read in the source when this file was written (`checked`).

Values are kept at their published node or product generation (no node scaling). Quantities a source does not give
are `None`, or an `assumption` with the reason in `note`. The reference document docs/phase3-technologies.md is
generated from this file by scripts/technologies/report.py.

Units are fixed per field (`UNITS`). Capacity in GB is 1e9 bytes; on-chip density is in MiB per mm² and static
power in W per GiB, as in kvroofline/cost/params.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

YEAR_S = 365.25 * 86400.0
INF = math.inf

KINDS = ("published", "derived", "secondary", "assumption", "property")
TIERS = ("on-chip", "main", "capacity", "reference")


@dataclass(frozen=True)
class Value:
    """One quantity with its range and provenance.

    kind:
      published  - stated in the source;
      derived    - computed from published values (arithmetic in `note`);
      secondary  - from a source that restates another (press, vendor article, simulator source, paper title only);
      assumption - not published; chosen as stated in `note`;
      property   - follows from the device class (for example, no wear-out in SRAM or DRAM).
    """

    nominal: float
    low: float
    high: float
    source: str = ""  # key into SOURCES; may be empty for an assumption or a property
    location: str = ""
    kind: str = "published"
    checked: bool = False  # re-read in the source when this file was written
    note: str = ""


def v(nominal, low=None, high=None, source="", location="", kind="published", checked=False, note=""):
    """A `Value` whose low and high default to the nominal value (no published range)."""
    return Value(
        float(nominal),
        float(nominal if low is None else low),
        float(nominal if high is None else high),
        source,
        location,
        kind,
        checked,
        note,
    )


UNITS = {
    "read_latency_ns": "ns",
    "write_latency_ns": "ns",
    "read_bandwidth_gb_s": "GB/s per unit",
    "write_bandwidth_gb_s": "GB/s per unit",
    "density_mib_per_mm2": "MiB/mm²",
    "capacity_gb": "GB per unit",
    "read_energy_pj_per_bit": "pJ/bit",
    "write_energy_pj_per_bit": "pJ/bit",
    "static_w_per_gib": "W/GiB",
    "retention_s": "s",
    "endurance_cycles": "writes per cell",
    "bit_error_rate": "per bit",
    "ecc_overhead": "check bits per data bit",
    "access_bytes": "B",
    "channels": "per unit",
    "queue_depth": "requests per unit",
    "link_bandwidth_gb_s": "GB/s per direction",
    "link_energy_pj_per_bit": "pJ/bit",
}

LABELS = {
    "read_latency_ns": "Read latency",
    "write_latency_ns": "Write latency",
    "read_bandwidth_gb_s": "Read bandwidth",
    "write_bandwidth_gb_s": "Write bandwidth",
    "density_mib_per_mm2": "Density",
    "capacity_gb": "Capacity",
    "read_energy_pj_per_bit": "Read energy",
    "write_energy_pj_per_bit": "Write energy",
    "static_w_per_gib": "Static power",
    "retention_s": "Retention",
    "endurance_cycles": "Endurance",
    "bit_error_rate": "Bit-error rate",
    "ecc_overhead": "ECC overhead",
    "access_bytes": "Access size",
    "channels": "Channels",
    "queue_depth": "Requests in flight",
    "link_bandwidth_gb_s": "Link bandwidth",
    "link_energy_pj_per_bit": "Link energy",
}

# The seven measures of MAIN.md and the fields that describe each.
MEASURES = {
    "Latency": ("read_latency_ns", "write_latency_ns"),
    "Bandwidth": ("read_bandwidth_gb_s", "write_bandwidth_gb_s", "channels", "queue_depth", "access_bytes", "link_bandwidth_gb_s"),
    "Density": ("density_mib_per_mm2", "capacity_gb"),
    "Energy per bit": ("read_energy_pj_per_bit", "write_energy_pj_per_bit", "static_w_per_gib", "link_energy_pj_per_bit"),
    "Retention": ("retention_s",),
    "Endurance": ("endurance_cycles",),
    "Error rate": ("bit_error_rate", "ecc_overhead"),
}


@dataclass(frozen=True)
class Technology:
    key: str
    name: str
    tier: str
    unit: str  # what one unit is: the bandwidth and capacity are per unit
    basis: str  # node or product generation of the values
    read_latency_ns: Value | None = None
    write_latency_ns: Value | None = None  # None: as the read latency
    read_bandwidth_gb_s: Value | None = None
    write_bandwidth_gb_s: Value | None = None
    density_mib_per_mm2: Value | None = None  # on-chip technologies
    capacity_gb: Value | None = None  # off-chip technologies
    read_energy_pj_per_bit: Value | None = None
    write_energy_pj_per_bit: Value | None = None
    static_w_per_gib: Value | None = None  # leakage, refresh or background power
    retention_s: Value | None = None
    endurance_cycles: Value | None = None
    bit_error_rate: Value | None = None
    ecc_overhead: Value | None = None
    access_bytes: Value | None = None
    channels: Value | None = None
    queue_depth: Value | None = None  # requests in flight per unit, for a technology whose concurrency no channel count gives
    link_bandwidth_gb_s: Value | None = None  # path to the accelerator, where it is not the memory itself
    link_energy_pj_per_bit: Value | None = None
    note: str = ""

    def values(self) -> dict[str, Value]:
        """The quantities that are given, in field order."""
        return {f.name: getattr(self, f.name) for f in fields(self) if isinstance(getattr(self, f.name), Value)}


# --------------------------------------------------------------------------------------------------------------------
# Sources. Key -> citation; the location of each value is in Value.location.

SOURCES = {
    # Already used in Phases 0 to 2 (full entries in docs/references.md)
    "memexplorer": "MemExplorer (Wu et al., 2026), Table II, p. 4: latency, capacity, bandwidth, background power and "
    "read/write energy per memory; * = experiment, † = scaled",
    "llmet": "LLMET (Lee et al., 2026), Table 2 (planar SRAM and HBM3E energy) and Fig. 4",
    "preserve": "PRESERVE (Yüzügüler et al., 2025), table of DSE parameters: 7 nm L2 SRAM area",
    "baseline_spec": "docs/baseline_spec.md, Section 4: measured H100 L2 bandwidth (3.8 and 5.5 TB/s), from Chips and "
    "Cheese and Luo et al. (arXiv 2402.13499)",
    "hikv": "C. Fang, J. Yin, M. Shi and M. Verhelst, 'HiKV: Hierarchical Importance-Aware KV Cache with Hardware "
    "Acceleration for LLM Decoding', arXiv 2607.22389, 2026",
    "h100": "NVIDIA H100 Tensor Core GPU datasheet: H100 SXM, 80 GB HBM3, 3.35 TB/s",
    # On-chip
    "jouppi21": "N. P. Jouppi et al., 'Ten Lessons From Three Generations Shaped Google's TPUv4i', ISCA 2021",
    "sram_vlsi20": "'A 29.2 Mb/mm² Ultra High Density SRAM Macro using 7nm FinFET Technology ...', Symp. VLSI Circuits "
    "2020, doi:10.1109/VLSICircuits18222.2020.9162985 (title only)",
    "sram_isscc25_n2": "T.-Y. J. Chang et al. (TSMC), 'A 38.1Mb/mm² SRAM in a 2nm-CMOS-Nanosheet Technology for "
    "High-Density and Energy-Efficient Compute', ISSCC 2025, paper 29.1, doi:10.1109/ISSCC49661.2025.10904759",
    "vcache_isscc22": "J. Wuu et al. (AMD), '3D V-Cache: the Implementation of a Hybrid-Bonded 64MB Stacked Cache for a "
    "7nm x86-64 CPU', ISSCC 2022, paper 26.4, doi:10.1109/ISSCC42614.2022.9731565 (slides)",
    "wikichip_vcache": "WikiChip, AMD 3D V-Cache die size (36 mm²)",
    "gc_esserc25": "A. Yigit, A. Avcioglu, R. Giterman et al. (RAAAM), 'A 512 kb 0.069 µm² Logic 3T GCRAM with 27 µs "
    "Retention Time at 85°C in 16 nm FinFET', ESSERC 2025, doi:10.1109/ESSERC66193.2025.11214105",
    "igzo_belmonte20": "A. Belmonte et al. (imec), 'Capacitor-less, Long-Retention (>400s) DRAM Cell Paving the Way "
    "towards Low-Power and High-Density Monolithic 3D DRAM', IEDM 2020, doi:10.1109/IEDM13553.2020.9371900",
    "igzo_imec": "imec IEDM 2021 and Hu et al. IEDM 2022 results, as summarized on imec's pages on capacitor-less IGZO DRAM",
    "os_liu25": "S. Liu et al. (Stanford, with NVIDIA), hybrid oxide-semiconductor/Si gain cell, IEDM 2025, paper 29-5, "
    "slides 7-8",
    "stt_samsung_vlsi23": "G. Kang et al. (Samsung), 'A 14nm 128Mb Embedded MRAM Macro achieved the Best Figure-Of-Merit "
    "with 80MHz Read operation and 18.1Mb/mm² implementation at 0.64V', Symp. VLSI 2023, "
    "doi:10.23919/VLSITechnologyandCir57934.2023.10185352",
    "stt_tsmc_isscc23": "P.-H. Lee et al. (TSMC), 'A 16nm 32Mb Embedded STT-MRAM with a 6ns Read-Access Time, a 1M-Cycle "
    "Write Endurance, 20-Year Retention at 150°C and MTJ-OTP Solutions for Magnetic Immunity', ISSCC 2023, paper 33.1, "
    "doi:10.1109/ISSCC42615.2023.10067837",
    "stt_intel_isscc19": "Intel 22FFL STT-MRAM, ISSCC 2019, doi:10.1109/ISSCC.2019.8662444 (title only)",
    "stt_isscc24": "K.-F. Lin, H. Noguchi et al. (TSMC), 'A 16nm 16Mb Embedded STT-MRAM with a 20ns Write Time, a 10^12 "
    "Write Endurance and Integrated Margin-Expansion Schemes', ISSCC 2024, paper 15.9, doi:10.1109/ISSCC49657.2024.10454339",
    "stt_gf22": "GlobalFoundries 22FDX eMRAM, 32 Mb code-storage macro (as reported by the on-chip search)",
    "synopsys_emram": "Synopsys, 'eMRAM for Low-Power SoCs in Advanced Process Nodes' (vendor article), Table 1",
    "sot_imec": "imec, SOT-MRAM device results (articles 'bringing SOT-MRAM ...' and 'novel SOT-MRAM architecture ...'; "
    "IEDM 2023)",
    "sot_nguyen24": "V. D. Nguyen et al. (imec), 'Achieving 1ppm Write-Error Rate in SOT-MRAM with Synthetic "
    "Antiferromagnetic Free Layer', IEDM 2024, doi:10.1109/IEDM50854.2024.10873509",
    "sot_date26": "40 nm 4 Kb SOT-MRAM macro, <3 ns read, DATE 2026 (search snippet only)",
    "hsiao70": "M. Y. Hsiao, 'A Class of Optimal Minimum Odd-weight-column SEC-DED Codes', IBM J. Res. Dev. 14(4), 1970: "
    "(72,64) SEC-DED",
    # Main memory
    "jedec_hbm3": "JEDEC press release, JESD238 HBM3, 27 Jan 2022",
    "jedec_hbm4": "JEDEC press release, JESD270-4 HBM4, 16 Apr 2025",
    "skhynix_hbm3e": "SK hynix newsroom, 12-layer HBM3E volume production, Sep 2024 (9.6 Gb/s per pin)",
    "skhynix_hbm4": "SK hynix newsroom, HBM4 development complete, Sep 2025 (>10 Gb/s per pin)",
    "oconnor17": "M. O'Connor et al., 'Fine-Grained DRAM: Energy-Efficient DRAM for Extreme Bandwidth Systems', MICRO 2017, "
    "Section 2",
    "olgun26": "A. Olgun et al., 'Understanding the Power Consumption of Modern High Bandwidth Memory: Experimental "
    "Analysis and Modeling Using Real HBM2 DRAM Chips', arXiv 2610.14244, 2026",
    "fusco24": "L. Fusco et al., 'Understanding Data Movement in Tightly Coupled Heterogeneous Systems: A Case Study with "
    "the Grace Hopper Superchip', arXiv 2408.11556, 2024",
    "cui25": "S. Cui et al., 'Story of Two GPUs: Characterizing the Resilience of Hopper H100 and Ampere A100 GPUs', "
    "arXiv 2503.11901, 2025",
    "synopsys_hbm3": "Synopsys, 'What Designers Need to Know About HBM3' (IP vendor article)",
    "ramulator2": "Ramulator 2 source (github.com/CMU-SAFARI/ramulator2), HBM3, HBM4 and LPDDR5 presets, citing "
    "JESD238 Table 93, JESD270-4A Table 108 and JESD209-5C Table 240",
    # Capacity tier
    "samsung_lp5x": "Samsung newsroom, 10.7 Gb/s LPDDR5X, 17 Apr 2024 (up to 32 GB per package)",
    "nvidia_grace": "NVIDIA, 'Grace Hopper Superchip Architecture In-Depth' (developer blog) and Grace Performance "
    "Tuning Guide",
    "liu24_cxl": "J. Liu et al., 'Dissecting CXL Memory Performance at Scale: Analysis, Modeling, and Optimization', "
    "arXiv 2409.14317, 2024",
    "sun23_cxl": "Y. Sun et al., 'Demystifying CXL Memory with Genuine CXL-Ready Systems and Devices', MICRO 2023, "
    "arXiv 2303.15375",
    "sandisk_hbf": "Sandisk, 'HBF Fact Sheet' (tech brief), July 2025",
    "ma_patterson26": "X. Ma and D. Patterson, 'Challenges and Research Directions for Large Language Model Inference "
    "Hardware', arXiv 2601.05047, 2026, Table 3",
    "son26_hbf": "D. Son et al., 'Exploring High-Bandwidth Flash for Modern LLM Inference: Opportunities and "
    "Challenges', arXiv 2608.13868, 2026",
    "cai17": "Y. Cai et al., 'Error Characterization, Mitigation, and Recovery in Flash-Memory-Based Solid-State "
    "Drives', Proc. IEEE 105(9), 2017, arXiv 1706.08642",
    "pm1743": "Samsung PM1743 (PCIe 5.0 NVMe), Lenovo Press LP1712 specification table",
    "micron9550": "Micron 9550 NVMe SSD product brief (2024)",
    "solidigm_p5336": "Solidigm D5-P5336 product brief (61.44 TB QLC)",
    "jesd218_oracle": "JEDEC JESD218 SSD endurance classes, as restated in Oracle's 1.6 TB NVMe SSD guide (specifications)",
    "pcie": "PCIe 5.0 x16 at 32 GT/s gives 64 GB/s (Sun et al., Section 2); PCIe 4.0 link energy about 6 pJ/bit "
    "(Sun et al., Section 1, citing others)",
    # Reference only
    "weebit": "Weebit Nano, ReRAM in SkyWater 130 nm (256 Kb) product brief, Oct 2025, p. 2",
    "reram_intel_isscc19": "P. Jain et al. (Intel), 'A 3.6Mb 10.1Mb/mm² Embedded Non-Volatile ReRAM Macro in 22nm FinFET "
    "Technology with Adaptive Forming/Set/Reset Schemes Yielding Down to 0.5V with Sensing Time of 5ns at 0.7V', "
    "ISSCC 2019, paper 13.2, doi:10.1109/ISSCC.2019.8662393",
    "nvmexplorer": "L. Pentecost et al., 'NVMExplorer: A Framework for Cross-Stack Comparisons of Embedded Non-Volatile "
    "Memories', HPCA 2022, arXiv 2109.01188, Table I (cell-level survey ranges)",
    "pmem200": "Intel Optane Persistent Memory 200 series product brief (cdrdv2 754277), specification table",
    "izraelevitz19": "J. Izraelevitz et al., 'Basic Performance Measurements of the Intel Optane DC Persistent Memory "
    "Module', arXiv 1903.05714, 2019",
    "lee09_pcm": "B. C. Lee et al., 'Architecting Phase Change Memory as a Scalable DRAM Alternative', ISCA 2009, Table 2",
    "pcm_arnaud18": "F. Arnaud et al. (STMicroelectronics), 'Truly Innovative 28nm FDSOI Technology for Automotive "
    "Micro-Controller Applications embedding 16MB Phase Change Memory', IEDM 2018, doi:10.1109/IEDM.2018.8614595",
}

# Sources kept as PDFs in the project's papers/ folder (outside the repository).
PAPER_FILES = {
    "memexplorer": "MemExplorer.pdf",
    "llmet": "LLMET.pdf",
    "hikv": "2607.22389v1.pdf",
    "sram_isscc25_n2": "A_38.1Mb_mm2_SRAM_in_a_2nm-CMOS-Nanosheet_Technology_for_High-Density_and_Energy-Efficient_Compute.pdf",
    "vcache_isscc22": "3D V-Cache _ PPTX(was a presentation only paper, no actual paper available).pdf",
    "gc_esserc25": "A_512_kb_0.069_m2_Logic_3T_GCRAM_with_27_s_Retention_Time_at_85C_in_16_nm_FinFET.pdf",
    "igzo_belmonte20": "Capacitor-less_Long-Retention_gt400s_DRAM_Cell_Paving_the_Way_towards_Low-Power_and_High-Density_Monolithic_3D_DRAM.pdf",
    "stt_samsung_vlsi23": "A_14nm_128Mb_Embedded_MRAM_Macro_achieved_the_Best_Figure-Of-Merit_with_80MHz_Read_operation_and_18.1Mb_mm_implementation_at_0.64V.pdf",
    "stt_tsmc_isscc23": "33.1_A_16nm_32Mb_Embedded_STT-MRAM_with_a_6ns_Read-Access_Time_a_1M-Cycle_Write_Endurance_20-Year_Retention_at_150C_and_MTJ-OTP_Soluti.pdf",
    "stt_isscc24": "15.9_A_16nm_16Mb_Embedded_STT-MRAM_with_a_20ns_Write_Time_a_1012_Write_Endurance_and_Integrated_Margin-Expansion_Schemes.pdf",
    "sot_nguyen24": "Achieving_1ppm_Write-Error_Rate_in_SOT-MRAM_with_Synthetic_Antiferromagnetic_Free_Layer.pdf",
    "reram_intel_isscc19": "13.2_A_3.6Mb_10.1Mb_mm2_Embedded_Non-Volatile_ReRAM_Macro_in_22nm_FinFET_Technology_with_Adaptive_Forming_Set_Reset_Schemes_Yielding_D.pdf",
    "pcm_arnaud18": "Truly_Innovative_28nm_FDSOI_Technology_for_Automotive_Micro-Controller_Applications_embedding_16MB_Phase_Change_Memory.pdf",
}

# --------------------------------------------------------------------------------------------------------------------
# Shared values

_SRAM_AREA = 0.36  # mm² per MiB, kvroofline/cost/params.py
_SRAM_READ = v(
    0.917, 0.1, 2.78, "llmet", "Table 2 (3 nm planar SRAM at 128 MiB; high: 7 nm at 1 GB)", checked=True,
    note="As in kvroofline/cost/params.py (capacity-dependent there: 2.42 pJ/bit at 1 GiB). Low: MemExplorer SRAM die "
    "(0.1, Table II). TPUv4i (jouppi21, Table 2, 7 nm, checked) gives 7.5, 8.5 and 14 pJ per 64-bit access for 8 KB, 32 KB "
    "and 1 MB arrays, i.e. 0.117-0.219 pJ/bit, inside this range.",
)
_SRAM_LEAK = v(30.0, 10.0, 50.0, "memexplorer", "Table II, SRAM (10k-50k mW/GB)", checked=True,
               note="As in kvroofline/cost/params.py: the midpoint, read as W per GiB.")
_SECDED = v(0.125, source="hsiao70", kind="secondary",
            note="(72,64) SEC-DED: 8 check bits per 64 data bits. Standard code; no on-chip ECC figure was published "
            "for these macros.")
_NO_WEAR = v(INF, kind="property", note="No wear-out mechanism (CMOS or DRAM storage).")
_VOLATILE = v(INF, kind="property", note="Holds data while powered; no refresh.")

# DRAM refresh window: 8192 refresh commands at tREFI = 3.9 us.
_DRAM_RETENTION = v(
    0.032, source="ramulator2", location="hbm3.py: nREFI, JESD238 Table 93 (3.9 us)", kind="secondary", checked=True,
    note="Refresh window = 8192 x tREFI (3.9 us) = 32 ms, derived. Refresh power is inside the background power.",
)
_HBM_LATENCY = v(
    344.2, 100.0, 344.2, "fusco24", "Fig. 11 (GPU to HBM3, pointer chase)", checked=True,
    note="Idle load-to-use latency on GH200, including the GPU caches and TLB. Low: MemExplorer Table II (100 ns, "
    "HBM3E and HBM4).",
)
_HBM_BG = v(0.075, 0.050, 0.100, "memexplorer", "Table II, HBM3E (50-100 mW/GB)", checked=True,
            note="As in kvroofline/cost/params.py: the midpoint, read as W per GiB; includes refresh.")
_HBM_ECC = v(
    0.0625, source="synopsys_hbm3", kind="secondary",
    note="Host-side ECC: 2 B of check bits per 32 B, on 2 extra pins per pseudo-channel, so the published bandwidth "
    "and capacity are data only. On-die ECC (272 data + 32 check bits) is also outside the published capacity.",
)
_HBM_BER = None  # raw bit-error rate not published; field data in the note of each HBM technology
_HBM_ACCESS = v(32, source="ramulator2", location="hbm3.py: BL8 (internal_prefetch_size = 8)", kind="secondary",
                checked=True, note="32-bit pseudo-channel x BL8 = 32 B per access (Synopsys HBM3 article).")
_HBM_FIELD = ("Raw bit-error rate not published. Field data (cui25, Section 1, checked): per-GB mean time between "
              "uncorrectable errors 8.5 M hours on H100 HBM3, against 11.3 M hours on A100 HBM2e.")

YEAR10 = 10 * YEAR_S

# --------------------------------------------------------------------------------------------------------------------
# On-chip (tier 0)

PLANAR_SRAM = Technology(
    key="sram",
    name="Planar SRAM",
    tier="on-chip",
    unit="die (the accelerator's on-chip SRAM)",
    basis="7 nm (PRESERVE area); 3 nm energy (LLMET)",
    read_latency_ns=v(1.5, source="memexplorer", location="Table II, SRAM 1 die", checked=True),
    read_bandwidth_gb_s=v(5500, 3800, 5500, "baseline_spec", "Section 4 (measured H100 L2)", checked=True,
                          note="As kvroofline/memory/hardware.py (5.5 TB/s). MemExplorer gives 4 TB/s for a 256 MB SRAM die."),
    write_bandwidth_gb_s=v(5500, 3800, 5500, kind="assumption", note="Equal to the read bandwidth."),
    density_mib_per_mm2=v(
        1 / _SRAM_AREA, 1.0, 38.1 / 8, "preserve", "7 nm L2: 0.36 mm²/MiB", checked=True,
        note="As kvroofline/cost/params.py. Low: LLMET Fig. 4 (1 mm²/MiB with routing). High: 38.1 Mb/mm² N2 macro "
        "(sram_isscc25_n2, checked; Mb as 2^20 bits), at 4.2 GHz and 1.05 V. A 7 nm macro reaches 29.2 Mb/mm² = "
        "3.65 MiB/mm² (sram_vlsi20, title).",
    ),
    read_energy_pj_per_bit=_SRAM_READ,
    write_energy_pj_per_bit=v(0.917, 0.1, 2.78, "memexplorer", "Table II, SRAM (read = write = 0.1)", kind="assumption",
                              checked=True, note="Equal to the read energy, as MemExplorer gives for SRAM."),
    static_w_per_gib=_SRAM_LEAK,
    retention_s=_VOLATILE,
    endurance_cycles=_NO_WEAR,
    ecc_overhead=_SECDED,
    note="The existing on-chip memory of Phases 0 to 2.",
)

STACKED_SRAM = Technology(
    key="sram-3d",
    name="3D-stacked SRAM",
    tier="on-chip",
    unit="stacked die",
    basis="TSMC N7 hybrid-bonded cache die (AMD 3D V-Cache); MemExplorer 3D-stacked SRAM layer",
    read_latency_ns=v(5.0, source="memexplorer", location="Table II, 3D-stacked SRAM 1 layer", checked=True,
                      note="V-Cache adds 4 cycles (about 1 ns at 4 GHz) over the planar L3 (vcache_isscc22, slides, checked)."),
    read_bandwidth_gb_s=v(8000, 2000, 8000, "memexplorer", "Table II, 3D-stacked SRAM 1 layer (8 TB/s)", checked=True,
                          note="Low: V-Cache, >2 TB/s L3 bandwidth, 32 B/cycle to each core (vcache_isscc22, slides, "
                          "checked), limited by its interface."),
    write_bandwidth_gb_s=v(8000, 2000, 8000, kind="assumption", note="Equal to the read bandwidth."),
    density_mib_per_mm2=v(64 / 41, 64 / 41, 64 / 36, "vcache_isscc22", "slides: 64 MB extension on 41 mm²", kind="derived",
                          checked=True,
                          note="64 MiB / 41 mm², including tags (1088 x 6 KB), TSVs and periphery. High: 36 mm² die "
                          "(wikichip_vcache, secondary)."),
    read_energy_pj_per_bit=v(0.917, 0.1, 2.78, "memexplorer", "Table II (same value for the SRAM die and the stacked layer)",
                             kind="assumption", checked=True,
                             note="No V-Cache energy is published; set equal to planar SRAM, as MemExplorer does."),
    write_energy_pj_per_bit=v(0.917, 0.1, 2.78, kind="assumption", note="Equal to the read energy."),
    static_w_per_gib=v(30.0, 10.0, 50.0, "memexplorer", "Table II, 3D-stacked SRAM (10k-50k mW/GB)", checked=True),
    retention_s=_VOLATILE,
    endurance_cycles=_NO_WEAR,
    ecc_overhead=v(15 / 64, 17 / 128, 15 / 64, "vcache_isscc22", "slides: 'DECTED ECC for enhanced data reliability'",
                   kind="derived", checked=True,
                   note="DEC-TED; the word size is not given: 15 check bits per 64 data bits, low 17 per 128."),
)

# Gain-cell macro (gc_esserc25, 512 kb = 2^19 bits, 0.8 V): 11 uA at 25 °C with no accesses (refresh and leakage,
# Fig. 8); per GiB x 2^14. At 85 °C, refresh scales with 1/retention (147 us -> 27 us).
_GC_STANDBY_25C = 11e-6 * 0.8 * 2**14  # W per GiB
_GC_STANDBY_85C = _GC_STANDBY_25C * 147 / 27
# Upper bound: one read and one write of every bit per retention period, at the measured 26 + 16 fC per bit access.
_GC_REFRESH_BOUND = (16 + 26) * 1e-15 * 0.8 * 2**33 / 27e-6

GAIN_CELL_SI = Technology(
    key="edram-si",
    name="Gain-cell eDRAM (Si, 3T)",
    tier="on-chip",
    unit="die",
    basis="16 nm FinFET, 512 kb macro, 0.8 V, 10-800 MHz, 1024-bit I/O (ESSERC 2025)",
    read_latency_ns=v(1.25, 1.25, 5.0, "gc_esserc25", "chip summary (10-800 MHz)", kind="derived", checked=True,
                      note="One cycle at the macro's 800 MHz maximum. High: 3D-stacked SRAM (assumption)."),
    read_bandwidth_gb_s=v(5500, 3800, 5500, kind="assumption",
                          note="Equal to planar SRAM (interface-limited). The arrays are not the limit: one macro gives "
                          "1024 bits x 800 MHz = 102 GB/s per 0.044 mm² (gc_esserc25, checked)."),
    write_bandwidth_gb_s=v(5500, 3800, 5500, kind="assumption", note="Equal to the read bandwidth."),
    density_mib_per_mm2=v(1e6 / 0.084 / 8 / 2**20, None, 1e6 / 0.069 / 8 / 2**20, "gc_esserc25",
                          "Table 1 (macro area 0.084 µm²/bit; 106 µm x 416 µm for 512 kb)", checked=True,
                          note="11.9 Mb/mm². High: the 0.069 µm² bitcell alone. 16 nm: no node scaling."),
    read_energy_pj_per_bit=v(0.917, 21.3e-6 / 1e6 / 1024 * 1e12, 2.78, "gc_esserc25", "Section III (21.3 µW/MHz read)",
                             kind="assumption", checked=True,
                             note="Nominal equal to planar SRAM, since wires dominate at MiB scale. Low: the measured macro, "
                             "21.3 µW/MHz per 1024-bit access at 0.8 V = 0.021 pJ/bit."),
    write_energy_pj_per_bit=v(0.917, 13.1e-6 / 1e6 / 1024 * 1e12, 2.78, "gc_esserc25", "Section III (13.1 µW/MHz write)",
                              kind="assumption", checked=True,
                              note="As the read energy. Low: the measured macro, 13.1 µW/MHz per 1024 bits = 0.013 pJ/bit."),
    static_w_per_gib=v(_GC_STANDBY_85C, _GC_STANDBY_25C, _GC_REFRESH_BOUND, "gc_esserc25",
                       "Fig. 8 (11 µA with no accesses, 25 °C, 0.8 V)", kind="derived", checked=True,
                       note="Refresh and leakage: 11 µA x 0.8 V per 512 kb = 0.144 W/GiB at 25 °C (low); x 147/27 for the "
                       "shorter retention at 85 °C (nominal). High: every bit read and written once per 27 µs at the "
                       "measured 26 + 16 fC (an upper bound). The same-size 6T SRAM draws 3.40 mA (44.6 W/GiB), "
                       "consistent with the SRAM leakage range."),
    retention_s=v(27e-6, 27e-6, 147e-6, "gc_esserc25", "Section III (27 µs at 85 °C; 147 µs minimum at 25 °C over 40 Mbit)",
                  checked=True, note="Strongly temperature dependent: 327 µs at 0 °C."),
    endurance_cycles=_NO_WEAR,
    ecc_overhead=v(0.125, source="hsiao70", kind="assumption", note="No ECC in the macro; SEC-DED assumed, as SRAM."),
)

_OS_DENSITY = 3 * (1 / _SRAM_AREA)
GAIN_CELL_OS = Technology(
    key="edram-os",
    name="Gain-cell eDRAM (oxide semiconductor, IGZO)",
    tier="on-chip",
    unit="die",
    basis="IGZO TFT 2T0C devices on 300 mm wafers (imec); hybrid OS-Si cell (Stanford); no product macro",
    read_latency_ns=v(5.0, 1.5, 10.0, kind="assumption",
                      note="Not published; OS read is slow (low mobility). 3D-stacked SRAM, from planar SRAM to 10 ns."),
    write_latency_ns=v(10.0, source="igzo_belmonte20", location="Section III (1 V into 1 fF in 10 ns)", checked=True),
    read_bandwidth_gb_s=v(5500 * 1.5 / 5, 5500 * 1.5 / 10, 5500, kind="assumption",
                          note="Planar SRAM bandwidth scaled by the read time (1.5 ns / read latency)."),
    write_bandwidth_gb_s=v(5500 * 1.5 / 10, 5500 * 1.5 / 10, 5500, kind="assumption",
                           note="Planar SRAM bandwidth scaled by the write time (1.5 ns / 10 ns)."),
    density_mib_per_mm2=v(_OS_DENSITY, (1 / _SRAM_AREA) * 0.021 / 0.14, 0.8 / 0.007 / 8 / 2**20 * 1e6, "os_liu25",
                          "slides 7-8", kind="derived",
                          note="Hybrid OS-Si cell 0.007 µm², 3x denser than the 0.021 µm² HD SRAM cell: 3 x the planar SRAM "
                          "nominal. Low: a 0.14 µm² 2T ITO cell. High: the 0.007 µm² cell at 80% array efficiency "
                          "(the N2 SRAM macro/bitcell ratio)."),
    read_energy_pj_per_bit=v(0.917, 0.1, 2.78, kind="assumption", note="Not published; equal to planar SRAM."),
    write_energy_pj_per_bit=v(0.917, 0.1, 2.78, kind="assumption", note="Not published; equal to planar SRAM."),
    static_w_per_gib=v(0.0, 0.0, _GC_STANDBY_25C * 147e-6 / 100, "gc_esserc25", "Fig. 8 (scaled by retention)",
                       kind="derived",
                       note="The Si gain-cell standby power scaled from 147 µs to a 100 s retention: negligible (high bound "
                       "shown). Periphery leakage not published, not included."),
    retention_s=v(100, 100, 7000, "igzo_belmonte20", "Section IV (most devices >100 s; >25% reach the 400 s test limit)",
                  checked=True,
                  note="High: 7 ks at 85 °C (Hu et al. IEDM 2022, via igzo_imec, secondary)."),
    endurance_cycles=v(1e11, source="igzo_imec", location="imec IEDM 2021", kind="secondary", note=">10^11 cycles."),
    ecc_overhead=v(0.125, source="hsiao70", kind="assumption", note="SEC-DED assumed, as SRAM."),
)

_STT_BW = 5500 * 1.5 / 6
STT_MRAM = Technology(
    key="stt-mram",
    name="STT-MRAM",
    tier="on-chip",
    unit="die",
    basis="TSMC 16 nm (NVM-grade, ISSCC 2023; working-memory, ISSCC 2024), Samsung 14 nm (VLSI 2023)",
    read_latency_ns=v(6.0, 4.0, 12.5, "stt_tsmc_isscc23", "text (<6 ns read at 0.7 V, -40 to 150 °C)", checked=True,
                      note="Low: 4 ns sense time (stt_intel_isscc19, title). High: 80 MHz read, Samsung 14 nm "
                      "(stt_samsung_vlsi23, Table I, checked). The 2024 working-memory macro reads in 7.5 ns (stt_isscc24)."),
    write_latency_ns=v(100.0, 20.0, 100.0, "stt_tsmc_isscc23", "text (100 ns write pulse)", checked=True,
                       note="Low: 20 ns write pulse of the relaxed-retention macro (stt_isscc24, checked)."),
    read_bandwidth_gb_s=v(_STT_BW, 5500 * 1.5 / 12.5, 5500 * 1.5 / 4, kind="assumption",
                          note="Planar SRAM bandwidth scaled by the read time (1.5 ns / read latency)."),
    write_bandwidth_gb_s=v(_STT_BW * 6 / 100, _STT_BW * 6 / 100, _STT_BW * 6 / 20, kind="assumption",
                           note="Read bandwidth scaled by read time / write time. The NVM-grade macro's controller writes "
                           ">69 Mb/s including verify (stt_tsmc_isscc23)."),
    density_mib_per_mm2=v(18.1 / 8, 16.5 / 8, 18.1 / 8, "stt_samsung_vlsi23", "Table I (128 Mb, 14 nm)", checked=True,
                          note="18.1 Mb/mm², Mb as 2^20 bits. Low: 16.5 Mb/mm², the 16 nm working-memory macro (stt_isscc24)."),
    read_energy_pj_per_bit=v(0.917, 0.1, 2.78, kind="assumption", note="Not published from silicon; equal to planar SRAM."),
    write_energy_pj_per_bit=v(5.0, source="synopsys_emram", location="Table 1", kind="secondary",
                              note="Generic eMRAM value from an IP vendor; none of the macro papers gives an energy."),
    static_w_per_gib=v(0.0, kind="property",
                       note="Non-volatile array, power-gated when idle. Periphery leakage not published, not included."),
    retention_s=v(20 * YEAR_S, 60.0, 20 * YEAR_S, "stt_tsmc_isscc23", "title (20 years at 150 °C)", checked=True,
                  note="Low: 1 minute at 125 °C, the relaxed retention that gives >10^12 cycles (stt_isscc24, checked)."),
    endurance_cycles=v(1e6, 1e5, 1e12, "stt_tsmc_isscc23", "title, text (>1M cycles)", checked=True,
                       note="NVM-grade. Low: GF 22FDX code macro (stt_gf22, secondary). High: relaxed retention "
                       "(stt_isscc24, checked). Endurance and retention trade off: 10^12 cycles only with 1 minute retention."),
    bit_error_rate=v(1e-8, 1e-8, 1.9e-7, "stt_tsmc_isscc23", "text (write-error rate 0.19 -> 0.01 ppm with trimming)",
                     checked=True,
                     note="Write-error rate. High: without write-segment trimming. Synopsys gives <0.1 ppm bitcell "
                     "defects without ECC (synopsys_emram)."),
    ecc_overhead=v(15 / 64, 0.125, 15 / 64, "stt_tsmc_isscc23", "text (DECTED ECC in the controller)", kind="derived",
                   checked=True,
                   note="DEC-TED; the word size is not given: 15 check bits per 64 data bits. Low: SEC-DED (hsiao70)."),
)

SOT_MRAM = Technology(
    key="sot-mram",
    name="SOT-MRAM",
    tier="on-chip",
    unit="die",
    basis="imec 300 mm devices (70 nm MTJ); no product macro",
    read_latency_ns=v(3.0, 1.5, 6.0, "sot_date26", "search snippet", kind="secondary",
                      note="<3 ns read in a 40 nm 4 Kb macro. Range: planar SRAM to STT-MRAM."),
    write_latency_ns=v(0.8, 0.3, 4.0, "sot_nguyen24", "Section E (800 ps pulses); pulses 400 ps to 4 ns", checked=True,
                       note="Low: 300 ps switching (sot_imec, secondary)."),
    read_bandwidth_gb_s=v(5500 * 1.5 / 3, 5500 * 1.5 / 6, 5500, kind="assumption",
                          note="Planar SRAM bandwidth scaled by the read time (1.5 ns / read latency)."),
    write_bandwidth_gb_s=v(5500 * 1.5 / 3, 5500 * 1.5 / 6, 5500, kind="assumption", note="Equal to the read bandwidth."),
    density_mib_per_mm2=v(18.1 / 16, 18.1 / 16, 18.1 / 8, kind="assumption",
                          note="No macro density published. Half of STT-MRAM (two transistors per cell); high: equal to "
                          "STT-MRAM, an upper bound (a 1T-1R SOT cell is 32% smaller than 2T-1R, ESSERC 2025 title)."),
    read_energy_pj_per_bit=v(0.917, 0.1, 2.78, kind="assumption", note="Not published; equal to planar SRAM."),
    write_energy_pj_per_bit=v(0.917 + 0.06, 0.1 + 0.06, 2.78 + 0.06, "sot_imec", "article text (60 fJ/bit)", kind="derived",
                              note="Device switching energy (60 fJ/bit) plus planar-SRAM periphery energy (assumption)."),
    static_w_per_gib=v(0.0, kind="property",
                       note="Non-volatile array, power-gated when idle. Periphery leakage not published, not included."),
    retention_s=v(YEAR10, kind="assumption",
                  note="Not published as a time; thermal stability improved to about 90 (imec), taken as 10 years."),
    endurance_cycles=v(1e12, 1e12, 1e15, "sot_imec", "article text; IEDM 2023", kind="secondary",
                       note="sot_nguyen24 shows 10^6 deterministic switching cycles (Fig. 7c), not an endurance limit."),
    bit_error_rate=v(1e-6, source="sot_nguyen24", location="abstract, Section E", checked=True,
                     note="Write-error rate of the SAF3 stack before back-hopping; a 10^-6 target for applications."),
    ecc_overhead=v(15 / 64, 0.125, 15 / 64, "stt_tsmc_isscc23", kind="assumption", note="As STT-MRAM (DEC-TED)."),
)

# --------------------------------------------------------------------------------------------------------------------
# Main memory (tier 1)

HBM3 = Technology(
    key="hbm3",
    name="HBM3",
    tier="main",
    unit="stack",
    basis="H100 SXM (5 stacks, 80 GB, 3.35 TB/s)",
    read_latency_ns=_HBM_LATENCY,
    read_bandwidth_gb_s=v(670, 670, 819.2, "h100", "spec table: 3.35 TB/s / 5 stacks", checked=True,
                          note="As kvroofline/cost/hbm.py. High: 1024 pins x 6.4 Gb/s (jedec_hbm3, secondary)."),
    write_bandwidth_gb_s=v(670, 670, 819.2, kind="assumption", note="Equal to the read bandwidth (shared bus)."),
    capacity_gb=v(16, 4, 64, "h100", "80 GB / 5 stacks", kind="derived",
                  note="Range: 8-32 Gb dies, 4- to 16-high (jedec_hbm3, secondary)."),
    read_energy_pj_per_bit=v(
        3.9, 3.0, 6.9, "hikv", "Section V, system simulation ('HBM2 as the external memory ... 3.9 pJ/bit')", checked=True,
        note="As kvroofline/cost/hbm.py. HiKV states this is an HBM2 value; it matches O'Connor et al.'s HBM2 figure "
        "(oconnor17, 3.97 pJ/bit, Section 2, checked). Kept as the HBM3 nominal so that earlier results do not move. Low: MemExplorer HBM3E (3.0). High: 248 W measured "
        "on H200 at 4.52 TB/s (olgun26, Sections 1 and 6.2, checked), about 6.9 pJ/bit for the whole memory rail "
        "including idle power, so an upper bound.",
    ),
    write_energy_pj_per_bit=v(3.9 * 3.6 / 3.0, 3.6, 6.9 * 3.6 / 3.0, "memexplorer", "Table II, HBM3E write/read = 3.6/3.0",
                              kind="derived", checked=True, note="Read energy x the MemExplorer HBM3E write/read ratio."),
    static_w_per_gib=_HBM_BG,
    retention_s=_DRAM_RETENTION,
    endurance_cycles=_NO_WEAR,
    ecc_overhead=_HBM_ECC,
    access_bytes=_HBM_ACCESS,
    channels=v(32, source="jedec_hbm3", kind="secondary", note="16 channels x 2 pseudo-channels."),
    note=_HBM_FIELD,
)

HBM3E = Technology(
    key="hbm3e",
    name="HBM3E",
    tier="main",
    unit="stack",
    basis="8-high, 24 GB (MemExplorer); 12-high, 9.6 Gb/s (SK hynix)",
    read_latency_ns=_HBM_LATENCY,
    read_bandwidth_gb_s=v(1000, 1000, 1228.8, "memexplorer", "Table II, HBM3E 8H", checked=True,
                          note="As kvroofline/cost/hbm.py. High: 1024 pins x 9.6 Gb/s (skhynix_hbm3e, secondary)."),
    write_bandwidth_gb_s=v(1000, 1000, 1228.8, kind="assumption", note="Equal to the read bandwidth (shared bus)."),
    capacity_gb=v(24, 24, 36, "memexplorer", "Table II, HBM3E 8H", checked=True, note="High: 12-high (skhynix_hbm3e)."),
    read_energy_pj_per_bit=v(3.0, 3.0, 6.9, "memexplorer", "Table II, HBM3E (experiment)", checked=True,
                             note="As kvroofline/cost/hbm.py. High: H200 measured memory rail (olgun26), an upper bound."),
    write_energy_pj_per_bit=v(3.6, 3.6, 6.9 * 3.6 / 3.0, "memexplorer", "Table II, HBM3E (experiment)", checked=True),
    static_w_per_gib=_HBM_BG,
    retention_s=_DRAM_RETENTION,
    endurance_cycles=_NO_WEAR,
    ecc_overhead=_HBM_ECC,
    access_bytes=_HBM_ACCESS,
    channels=v(32, source="jedec_hbm3", kind="secondary", note="As HBM3: 16 channels x 2 pseudo-channels."),
    note=_HBM_FIELD,
)

HBM4 = Technology(
    key="hbm4",
    name="HBM4",
    tier="main",
    unit="stack",
    basis="12-high, 36 GB, 2048-bit interface (MemExplorer; JESD270-4)",
    read_latency_ns=_HBM_LATENCY,
    read_bandwidth_gb_s=v(2000, 2000, 2560, "memexplorer", "Table II, HBM4 12H", checked=True,
                          note="As kvroofline/cost/hbm.py; 2048 pins x 8 Gb/s (jedec_hbm4). High: >10 Gb/s per pin "
                          "(skhynix_hbm4, secondary)."),
    write_bandwidth_gb_s=v(2000, 2000, 2560, kind="assumption", note="Equal to the read bandwidth (shared bus)."),
    capacity_gb=v(36, 12, 64, "memexplorer", "Table II, HBM4 12H", checked=True,
                  note="Range: 24 or 32 Gb dies, 4- to 16-high (jedec_hbm4, secondary)."),
    read_energy_pj_per_bit=v(2.2, 2.2, 6.73, "memexplorer", "Table II, HBM4 (scaled, †)", checked=True,
                             note="As kvroofline/cost/hbm.py; MemExplorer scales it from HBM3E. High: modelled HBM4 at "
                             "4.8-8 Gb/s, 6.24-6.73 pJ/bit (olgun26, Section 6.3, checked)."),
    write_energy_pj_per_bit=v(2.4, 2.4, 6.73 * 3.6 / 3.0, "memexplorer", "Table II, HBM4 (scaled, †)", checked=True),
    static_w_per_gib=_HBM_BG,
    retention_s=_DRAM_RETENTION,
    endurance_cycles=_NO_WEAR,
    ecc_overhead=_HBM_ECC,
    access_bytes=v(32, kind="assumption", note="As HBM3 (32-bit pseudo-channel, BL8)."),
    channels=v(64, source="jedec_hbm4", kind="secondary", note="32 channels x 2 pseudo-channels."),
    note=_HBM_FIELD,
)

# --------------------------------------------------------------------------------------------------------------------
# Capacity tier (tier 2)

LPDDR5X = Technology(
    key="lpddr5x",
    name="LPDDR5X (on package, Grace-like)",
    tier="capacity",
    unit="package",
    basis="LPDDR5X package (MemExplorer); Grace in GH200 (480 GB, about 500 GB/s, NVLink-C2C to the GPU)",
    read_latency_ns=v(170.0, 50.0, 817.8, "fusco24", "Fig. 11 (Grace to its LPDDR5X)", checked=True,
                      note="Low: MemExplorer Table II (50 ns). High: Hopper GPU to Grace LPDDR5X over NVLink-C2C "
                      "(817.8 ns, Fig. 11), the path when the accelerator reads it."),
    read_bandwidth_gb_s=v(76.8, 68.3, 85.6, "memexplorer", "Table II, LPDDR5X package", checked=True,
                          note="Low: x64 at 8533 Mb/s; high: x64 at 10.7 Gb/s (samsung_lp5x, secondary)."),
    write_bandwidth_gb_s=v(76.8, 68.3, 85.6, kind="assumption", note="Equal to the read bandwidth (shared bus)."),
    capacity_gb=v(16, 16, 32, "memexplorer", "Table II, LPDDR5X package", checked=True,
                  note="High: 32 GB package (samsung_lp5x, secondary). Grace holds up to 480 GB (fusco24, checked)."),
    read_energy_pj_per_bit=v(5.0, 4.0, 5.0, "memexplorer", "Table II, LPDDR5X (experiment)", checked=True,
                             note="Low: Grace memory subsystem, 16 W / (500 GB/s x 8) (nvidia_grace, secondary)."),
    write_energy_pj_per_bit=v(6.5, source="memexplorer", location="Table II, LPDDR5X (experiment)", checked=True),
    static_w_per_gib=v(7.65e-3, source="memexplorer", location="Table II, LPDDR5X (7.65 mW/GB)", checked=True,
                       note="Read as W per GiB, as for HBM."),
    retention_s=v(0.032, source="ramulator2", location="lpddr5.py: tREFI 3.906 us (JESD209-5C Table 240)", kind="secondary", checked=True,
                  note="8192 x tREFI = 32 ms, derived."),
    endurance_cycles=_NO_WEAR,
    ecc_overhead=v(0.125, kind="assumption", note="Grace uses LPDDR5X 'with ECC' (nvidia_grace); scheme not published. SEC-DED assumed."),
    access_bytes=v(32, kind="assumption", note="x16 channel x BL16."),
    link_bandwidth_gb_s=v(450, source="nvidia_grace", location="NVLink-C2C", kind="secondary",
                          note="900 GB/s total, 450 GB/s per direction (also fusco24, Fig. 3)."),
    link_energy_pj_per_bit=v(1.3, source="nvidia_grace", location="NVLink-C2C", kind="secondary"),
)

CXL_DDR5 = Technology(
    key="cxl-ddr5",
    name="CXL-attached DDR5",
    tier="capacity",
    unit="expander (CXL 1.1 type 3)",
    basis="CXL 1.1 ASIC expanders with DDR5 (Liu et al., Table 1)",
    read_latency_ns=v(239, 214, 394, "liu24_cxl", "Table 1 (CXL-D, x16, 4 DDR5 DIMMs)", checked=True,
                      note="Range over the four devices; local DDR5 is 114 ns on the same host. Tails exceed 600 ns."),
    read_bandwidth_gb_s=v(52, 18, 52, "liu24_cxl", "Table 1 (CXL-D)", checked=True,
                          note="Low: x8 devices with 2 DIMMs (18-24 GB/s)."),
    write_bandwidth_gb_s=v(52, 18, 52, kind="assumption", note="Equal to the read bandwidth."),
    capacity_gb=v(128, 16, 768, "liu24_cxl", "Table 1", checked=True),
    read_energy_pj_per_bit=v(22, 5, 22, "sun23_cxl", "Section 1 (DDR4: 22 pJ/bit, citing others)", kind="secondary",
                             checked=True, note="No measured CXL device energy is published. Low: LPDDR5X (MemExplorer). "
                             "The link energy is separate."),
    write_energy_pj_per_bit=v(22, 5, 22, kind="assumption", note="Equal to the read energy."),
    static_w_per_gib=v(0.075, 0.050, 0.100, "memexplorer", "Table II, HBM3E background", kind="assumption", checked=True,
                       note="DDR5 background power not found; HBM background used. Controller power not included."),
    retention_s=v(0.032, kind="assumption", note="DRAM refresh window, as HBM3 and LPDDR5X."),
    endurance_cycles=_NO_WEAR,
    ecc_overhead=v(0.25, kind="assumption",
                   note="DDR5 ECC RDIMM: 8 check bits per 32-bit subchannel (not opened in a source)."),
    access_bytes=v(64, kind="property", note="CXL.mem moves 64-byte cache lines."),
    link_bandwidth_gb_s=v(64, 32, 64, "pcie", "Sun et al., Section 2", checked=True,
                          note="PCIe 5.0 x16 raw; x8 gives 32 GB/s."),
    link_energy_pj_per_bit=v(6.0, source="pcie", location="Sun et al., Section 1", kind="secondary", checked=True,
                             note="PCIe 4.0 figure cited by Sun et al."),
)

HBF = Technology(
    key="hbf",
    name="High-bandwidth flash (HBF)",
    tier="capacity",
    unit="stack (16 dies)",
    basis="Sandisk HBF Gen 1 (announced, samples 2026-27); MemExplorer HBF stack",
    read_latency_ns=v(1000, 1000, 3000, "memexplorer", "Table II, HBF (1 µs, scaled)", checked=True,
                      note="Ma and Patterson: '1,000s ns' per 4096-byte read (Table 3). High: low-latency NAND tR, "
                      "Z-NAND 3 µs (son26_hbf, citing ISSCC 2018)."),
    read_bandwidth_gb_s=v(1638, 1000, 2000, "ma_patterson26", "Table 3", checked=True,
                          note="Sandisk Gen 1: 1.6 TB/s (sandisk_hbf, p. 2, checked). Low: MemExplorer (1 TB/s). "
                          "High: Sandisk Gen 2 (>2 TB/s). Announced targets, not measured."),
    write_bandwidth_gb_s=v(16, source="son26_hbf", location="Table I (8 stacks: 0.128 TB/s)", kind="assumption", checked=True,
                           note="Son et al.'s assumption from a 100 µs page program; no vendor figure."),
    capacity_gb=v(512, 384, 1000, "sandisk_hbf", "p. 2 (16 x 256 Gb)", checked=True,
                  note="Low: MemExplorer (384 GB). High: Sandisk Gen 2 (up to 1 TB)."),
    read_energy_pj_per_bit=v(6.0, 6.0, 6.1, "memexplorer", "Table II, HBF (scaled: 2x HBM3E)", checked=True,
                             note="High: <80 W at 1638 GB/s (ma_patterson26, Table 3), derived, an upper bound."),
    write_energy_pj_per_bit=v(10.0, source="memexplorer", location="Table II, HBF (scaled)", checked=True),
    static_w_per_gib=v(0.3, source="memexplorer", location="Table II, HBF (300 mW/GB, scaled: 4x HBM3E)", checked=True,
                       note="Sandisk: non-volatile, no refresh power (p. 2); the value is controller and I/O."),
    retention_s=v(0.25 * YEAR_S, kind="assumption", note="Not published; enterprise NAND class (3 months at 40 °C, as the SSD)."),
    endurance_cycles=v(1e5, 1e3, 1.5e5, "son26_hbf", "Fig. 7, Takeaway 5 (SLC limit 10^5)", checked=True,
                       note="Ma and Patterson: endurance 'low' (Table 3). Low: TLC about 10^3; high: older SLC 150,000 "
                       "(cai17, checked). Son et al. find KV writes need >10^5 P/E per block over 3 years in most scenarios."),
    bit_error_rate=v(1e-3, 1e-3, 1e-2, "cai17", "Section 2 (raw bit-error rates between 10^-3 and 10^-2)", kind="secondary", checked=True,
                     note="NAND raw bit-error rate; not published for HBF."),
    ecc_overhead=v(0.0, kind="property", note="ECC is inside the device: the published capacity and bandwidth are data."),
    access_bytes=v(4096, source="ma_patterson26", location="Table 3 (bytes per read)", checked=True),
    channels=v(16, source="sandisk_hbf", location="p. 2 (16-die stack)", checked=True, note="Dies per stack."),
    note="On the package beside the accelerator, like HBM (same footprint as HBM4, sandisk_hbf p. 2): no separate link.",
)

NAND_SSD = Technology(
    key="ssd",
    name="NAND SSD (PCIe 5.0, TLC)",
    tier="capacity",
    unit="drive",
    basis="Samsung PM1743 15.36 TB (PCIe 5.0 x4)",
    read_latency_ns=v(90e3, 60e3, 90e3, "pm1743", "random read latency (15.36 TB; 60 µs for smaller drives)", checked=True),
    write_latency_ns=v(20e3, source="pm1743", location="random write latency", checked=True),
    read_bandwidth_gb_s=v(14.0, 10.24, 14.0, "pm1743", "sequential read 14,000 MB/s", checked=True,
                          note="Low: 2,500K 4 KB random-read IOPS x 4096 B."),
    write_bandwidth_gb_s=v(7.1, source="pm1743", location="sequential write 7,100 MB/s", checked=True),
    capacity_gb=v(15360, 3840, 61440, "pm1743", "15.36 TB", checked=True,
                  note="Low: 3.84 TB (micron9550). High: 61.44 TB QLC (solidigm_p5336, secondary)."),
    read_energy_pj_per_bit=v(24.6 / (14e9 * 8) * 1e12, None, 24.6 / (10.24e9 * 8) * 1e12, "pm1743",
                             "typical read power 24.6 W", kind="derived", checked=True,
                             note="24.6 W / (14 GB/s x 8); high at random 4 KB reads (10.24 GB/s). Whole drive, controller included."),
    write_energy_pj_per_bit=v(25 / (7.1e9 * 8) * 1e12, source="pm1743", location="typical write power 25 W", kind="derived",
                              checked=True, note="25 W / (7.1 GB/s x 8)."),
    retention_s=v(0.25 * YEAR_S, source="jesd218_oracle", location="specifications", kind="secondary",
                  note="Enterprise class: 3 months power-off at 40 °C at rated endurance."),
    endurance_cycles=v(1825, 1825, 5475, "pm1743", "1 DWPD for 5 years (28,032 TBW)", kind="derived", checked=True,
                       note="Full-drive writes (1 x 365 x 5), with the controller's write amplification already inside the "
                       "rating. High: 3 DWPD (micron9550, checked)."),
    bit_error_rate=v(1e-3, 1e-3, 1e-2, "cai17", "Section 2 (raw bit-error rates between 10^-3 and 10^-2)", kind="secondary",
                     checked=True,
                     note="Raw NAND bit-error rate. After ECC: UBER <1 sector per 10^17 bits read (pm1743, checked)."),
    ecc_overhead=v(0.0, kind="property", note="ECC is inside the drive: the published capacity and bandwidth are data."),
    access_bytes=v(4096, source="pm1743", location="4 KB IOPS", checked=True),
    queue_depth=v(2.5e6 * 90e-6, 2.5e6 * 60e-6, 2.5e6 * 90e-6, "pm1743",
                  "4 KB random-read IOPS (2,500K) x random read latency (90 µs; 60 µs for smaller drives)", kind="derived",
                  checked=True,
                  note="Little's law on the datasheet: the reads in flight at which reads of the rated latency give the rated "
                  "random-read IOPS. With it, 4 KB reads reach 10.2 GB/s (the rated random-read bandwidth) and large reads "
                  "the 14 GB/s sequential peak. The NVMe queues (up to 64K entries) are far deeper and do not limit."),
    link_bandwidth_gb_s=v(16, source="pcie", location="Sun et al., Section 2 (x16: 64 GB/s)", kind="derived", checked=True,
                          note="PCIe 5.0 x4 = 64 / 4 GB/s raw."),
    link_energy_pj_per_bit=v(6.0, source="pcie", location="Sun et al., Section 1", kind="secondary", checked=True),
)

# --------------------------------------------------------------------------------------------------------------------
# Reference only: checked against the requirements, not evaluated as tier designs.

RERAM = Technology(
    key="reram",
    name="ReRAM",
    tier="reference",
    unit="embedded macro",
    basis="Weebit 130 nm (256 Kb); Intel 22FFL (3.6 Mb)",
    read_latency_ns=v(20, 5, 20, "weebit", "spec table p. 2 (<20 ns)", checked=True,
                      note="Low: 5 ns sensing time at 0.7 V (reram_intel_isscc19, title, checked)."),
    density_mib_per_mm2=v(10.1 / 8, source="reram_intel_isscc19", location="title (10.1 Mb/mm² subarray, 22FFL)", checked=True),
    write_energy_pj_per_bit=v(0.68, source="nvmexplorer", location="Table I", kind="secondary",
                              note="Cell-level survey value; the table's column alignment is uncertain."),
    retention_s=v(YEAR10, source="weebit", location="spec table p. 2 (10 years at 125 °C)", checked=True),
    endurance_cycles=v(1e5, 1e4, 1e5, "weebit", "spec table p. 2 (AEC-Q100: 100K cycles at 150 °C)", checked=True,
                       note="Low: JEDEC qualification, 10K cycles (same table)."),
    ecc_overhead=v(2 / 16, source="reram_intel_isscc19", location="text (16 + 2 ECC global columns per subarray)", checked=True),
)

PCM = Technology(
    key="pcm",
    name="PCM (Optane-class)",
    tier="reference",
    unit="DIMM",
    basis="Intel Optane PMem 200, 512 GB (spec); PMem 100 (measured)",
    read_latency_ns=v(305, 169, 305, "izraelevitz19", "Observation 1 (random load)", checked=True,
                      note="Low: sequential load (169 ns). Local DRAM on the same platform: 81 ns."),
    write_latency_ns=v(94, source="izraelevitz19", location="Section 2 (to the ADR domain; DRAM 86 ns)", checked=True),
    read_bandwidth_gb_s=v(7.45, 6.6, 7.45, "pmem200", "100% read, 256 B (512 GB)", checked=True,
                          note="Low: measured on PMem 100 (izraelevitz19, checked)."),
    write_bandwidth_gb_s=v(2.60, 2.3, 2.60, "pmem200", "100% write, 256 B (512 GB)", checked=True,
                           note="Low: measured on PMem 100 (izraelevitz19, checked)."),
    capacity_gb=v(512, 128, 512, "pmem200", "128/256/512 GB modules", checked=True),
    read_energy_pj_per_bit=v(15 / (7.45e9 * 8) * 1e12, 2.47, 15 / (7.45e9 * 8) * 1e12, "pmem200", "15 W max TDP",
                             kind="derived", checked=True,
                             note="15 W / (7.45 GB/s x 8), a device upper bound. Low: array read energy (lee09_pcm, Table 2, checked)."),
    write_energy_pj_per_bit=v(15 / (2.60e9 * 8) * 1e12, 16.82, 15 / (2.60e9 * 8) * 1e12, "pmem200", "15 W max TDP",
                              kind="derived", checked=True,
                              note="15 W / (2.60 GB/s x 8). Low: array write energy (lee09_pcm, Table 2, checked)."),
    retention_s=v(YEAR10, 1e8, 1e10, "pcm_arnaud18", "text (window compatible with 10 years at 150 °C)", checked=True,
                  note="Embedded PCM (ST 28 nm), not the Optane media. Range: cell-level survey, 10^8-10^10 s (nvmexplorer)."),
    endurance_cycles=v(410e15 / 512e9, 103e15 / 512e9, 410e15 / 512e9, "pmem200", "410 PBW at 100% writes, 256 B, 5 years",
                       kind="derived", checked=True,
                       note="Full-module writes: 410 PB / 512 GB. Low: 64 B writes (103 PBW). Cell survey: 10^5-10^11; ST ePCM keeps "
                       "a 2-decade window after 10^6 cycles (pcm_arnaud18, checked)."),
    bit_error_rate=v(1e-8, source="pcm_arnaud18", location="abstract (BER < 10^-8)", checked=True,
                     note="ST 28 nm ePCM, 16 MB macro, after several 150 °C bakes and 10k cycles."),
    access_bytes=v(256, source="izraelevitz19", location="Fig. 2 and text (internal block size)", checked=True),
    note="Optane products are discontinued; a reference point, not a part.",
)

TECHNOLOGIES: tuple[Technology, ...] = (
    PLANAR_SRAM,
    STACKED_SRAM,
    GAIN_CELL_SI,
    GAIN_CELL_OS,
    STT_MRAM,
    SOT_MRAM,
    HBM3,
    HBM3E,
    HBM4,
    LPDDR5X,
    CXL_DDR5,
    HBF,
    NAND_SSD,
    RERAM,
    PCM,
)

BY_KEY = {t.key: t for t in TECHNOLOGIES}


def by_tier(tier: str) -> tuple[Technology, ...]:
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {TIERS}")
    return tuple(t for t in TECHNOLOGIES if t.tier == tier)
