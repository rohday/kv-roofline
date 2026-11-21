# Phase 3 memory technologies

**Generated** by `scripts/technologies/report.py` from `kvroofline/memory/technologies.py`. Edit the parameter file and regenerate; do not edit this document.

This is the technology reference of the Phase 3 plan (`docs/phase3-plan.md`, Section 3). Every technology is described on the seven measures of `MAIN.md` (latency, bandwidth, density, energy per bit, retention, endurance, error rate), with the quantities the three-tier model needs: static power, ECC overhead, access size, channels (or requests in flight) and the link to the accelerator.

## How to read the tables

- **Nominal, low, high.** The nominal value is used by default; the low and high values bound the sensitivity analysis. A dash means no range was found, so low = nominal = high.
- **Node.** Values are kept at their published node or product generation, without node scaling (decision of the plan, Section 10). The node or product is given for each technology.
- **Units.** Bandwidth and capacity are per unit (the unit is named for each technology); capacity in GB of 10⁹ bytes. On-chip density is in MiB per mm² and static power in W per GiB, as in `kvroofline/cost/params.py`; sources that give Mb/mm² are converted with Mb = 2²⁰ bits.
- **Kind.** *published*: stated in the source; *derived*: computed from published values (the arithmetic is in the note); *secondary*: from a source that restates another, or from a paper's title or abstract only; *assumption*: not published, chosen as the note states; *property*: follows from the device class.
- **Checked.** *yes* where the value was re-read in the source text when the parameter file was written. Other values come from paper titles and abstracts, vendor pages or secondary sources that the source search read but that were not re-opened.
- **Static power.** Leakage (SRAM), refresh (gain cells) or background power (DRAM, flash). For the gain-cell and MRAM technologies only refresh is counted: their periphery leakage is not published, which favours them against SRAM.
- **Energy.** Per bit at the memory, without the link. For the capacity tier the link to the accelerator is listed separately. SSD and Optane energies are whole-device power over bandwidth, so they include the controller and are upper bounds.

**Totals.** 15 technologies, 172 values: 74 published, 18 derived, 26 secondary, 39 assumption, 15 property; 105 re-read in their source.

## Summary (nominal values)

### On-chip (tier 0)

| Technology | Unit | Read latency (ns) | Read bandwidth (GB/s per unit) | Density (MiB/mm²) | Read energy (pJ/bit) | Write energy (pJ/bit) | Static power (W/GiB) | Retention | Endurance (writes per cell) |
|---|---|---|---|---|---|---|---|---|---|
| Planar SRAM | die (the accelerator's on-chip SRAM) | 1.5 | 5,500 | 2.778 | 0.917 | 0.917 | 30 | ∞ | ∞ |
| 3D-stacked SRAM | stacked die | 5 | 8,000 | 1.561 | 0.917 | 0.917 | 30 | ∞ | ∞ |
| Gain-cell eDRAM (Si, 3T) | die | 1.25 | 5,500 | 1.419 | 0.917 | 0.917 | 0.785 | 27 µs | ∞ |
| Gain-cell eDRAM (oxide semiconductor, IGZO) | die | 5 | 1,650 | 8.333 | 0.917 | 0.917 | 0 | 100 s | 1e11 |
| STT-MRAM | die | 6 | 1,375 | 2.263 | 0.917 | 5 | 0 | 20 yr | 1e6 |
| SOT-MRAM | die | 3 | 2,750 | 1.131 | 0.917 | 0.977 | 0 | 10 yr | 1e12 |

### Main memory (tier 1)

| Technology | Unit | Read latency (ns) | Read bandwidth (GB/s per unit) | Capacity (GB per unit) | Read energy (pJ/bit) | Write energy (pJ/bit) | Static power (W/GiB) | Retention | Endurance (writes per cell) |
|---|---|---|---|---|---|---|---|---|---|
| HBM3 | stack | 344.2 | 670 | 16 | 3.9 | 4.68 | 0.075 | 32 ms | ∞ |
| HBM3E | stack | 344.2 | 1,000 | 24 | 3 | 3.6 | 0.075 | 32 ms | ∞ |
| HBM4 | stack | 344.2 | 2,000 | 36 | 2.2 | 2.4 | 0.075 | 32 ms | ∞ |

### Capacity tier (tier 2)

| Technology | Unit | Read latency (ns) | Read bandwidth (GB/s per unit) | Capacity (GB per unit) | Read energy (pJ/bit) | Write energy (pJ/bit) | Static power (W/GiB) | Retention | Endurance (writes per cell) |
|---|---|---|---|---|---|---|---|---|---|
| LPDDR5X (on package, Grace-like) | package | 170 | 76.8 | 16 | 5 | 6.5 | 0.00765 | 32 ms | ∞ |
| CXL-attached DDR5 | expander (CXL 1.1 type 3) | 239 | 52 | 128 | 22 | 22 | 0.075 | 32 ms | ∞ |
| High-bandwidth flash (HBF) | stack (16 dies) | 1,000 | 1,638 | 512 | 6 | 10 | 0.3 | 91.3 d | 1e5 |
| NAND SSD (PCIe 5.0, TLC) | drive | 90,000 | 14 | 15,360 | 219.6 | 440.1 | — | 91.3 d | 1,825 |

### Reference only (checked against the requirements, not evaluated as tier designs)

| Technology | Unit | Read latency (ns) | Read bandwidth (GB/s per unit) | Density (MiB/mm²) | Capacity (GB per unit) | Read energy (pJ/bit) | Write energy (pJ/bit) | Retention | Endurance (writes per cell) |
|---|---|---|---|---|---|---|---|---|---|
| ReRAM | embedded macro | 20 | — | 1.262 | — | — | 0.68 | 10 yr | 1e5 |
| PCM (Optane-class) | DIMM | 305 | 7.45 | — | 512 | 251.7 | 721.2 | 10 yr | 8.01e5 |

## Agreement with the parameters of Phases 0 to 2

The nominal values of the existing technologies are the values the model already uses, so the results of Phases 0 to 2 are unchanged (tested in `tests/test_technologies.py`):

- planar SRAM: 0.36 mm² per MiB, 30 W/GiB leakage, 5.5 TB/s, 0.917 pJ/bit at 128 MiB (`kvroofline/cost/params.py`, `kvroofline/memory/hardware.py`);
- HBM3, HBM3E, HBM4: 0.67, 1.0 and 2.0 TB/s per stack and 3.9, 3.0 and 2.2 pJ/bit (`kvroofline/cost/hbm.py`); 75 mW/GiB background.

**HBM read energy.** HBM3E (3.0 pJ/bit, experiment) and HBM4 (2.2 pJ/bit, scaled from HBM3E) are MemExplorer Table II values. The HBM3 value (3.9 pJ/bit, from HiKV's setup) is close to O'Connor et al.'s HBM2 figure of 3.97 pJ/bit, so it is likely an HBM2-era number; it is kept so that earlier results do not move, with a range up to the 6.9 pJ/bit of the measured H200 memory rail (Olgun et al.), which includes idle power and is an upper bound. The cost model's own sensitivity range (3.0–5.74 pJ/bit, `kvroofline/cost/params.py`) is unchanged.

## Technologies

### On-chip (tier 0)

#### Planar SRAM (`sram`)

Unit: die (the accelerator's on-chip SRAM). Basis: 7 nm (PRESERVE area); 3 nm energy (LLMET).

The existing on-chip memory of Phases 0 to 2.

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 1.5 | — | ns | published | yes | `memexplorer` | Table II, SRAM 1 die |  |
| Bandwidth | Read bandwidth | 5,500 | 3,800 – 5,500 | GB/s per unit | published | yes | `baseline_spec` | Section 4 (measured H100 L2) | As kvroofline/memory/hardware.py (5.5 TB/s). MemExplorer gives 4 TB/s for a 256 MB SRAM die. |
| Bandwidth | Write bandwidth | 5,500 | 3,800 – 5,500 | GB/s per unit | assumption |  |  |  | Equal to the read bandwidth. |
| Density | Density | 2.778 | 1 – 4.763 | MiB/mm² | published | yes | `preserve` | 7 nm L2: 0.36 mm²/MiB | As kvroofline/cost/params.py. Low: LLMET Fig. 4 (1 mm²/MiB with routing). High: 38.1 Mb/mm² N2 macro (sram_isscc25_n2, checked; Mb as 2^20 bits), at 4.2 GHz and 1.05 V. A 7 nm macro reaches 29.2 Mb/mm² = 3.65 MiB/mm² (sram_vlsi20, title). |
| Energy per bit | Read energy | 0.917 | 0.1 – 2.78 | pJ/bit | published | yes | `llmet` | Table 2 (3 nm planar SRAM at 128 MiB; high: 7 nm at 1 GB) | As in kvroofline/cost/params.py (capacity-dependent there: 2.42 pJ/bit at 1 GiB). Low: MemExplorer SRAM die (0.1, Table II). TPUv4i (jouppi21, Table 2, 7 nm, checked) gives 7.5, 8.5 and 14 pJ per 64-bit access for 8 KB, 32 KB and 1 MB arrays, i.e. 0.117-0.219 pJ/bit, inside this range. |
| Energy per bit | Write energy | 0.917 | 0.1 – 2.78 | pJ/bit | assumption | yes | `memexplorer` | Table II, SRAM (read = write = 0.1) | Equal to the read energy, as MemExplorer gives for SRAM. |
| Energy per bit | Static power | 30 | 10 – 50 | W/GiB | published | yes | `memexplorer` | Table II, SRAM (10k-50k mW/GB) | As in kvroofline/cost/params.py: the midpoint, read as W per GiB. |
| Retention | Retention | ∞ | — |  | property |  |  |  | Holds data while powered; no refresh. |
| Endurance | Endurance | ∞ | — | writes per cell | property |  |  |  | No wear-out mechanism (CMOS or DRAM storage). |
| Error rate | ECC overhead | 0.125 | — | check bits per data bit | secondary |  | `hsiao70` |  | (72,64) SEC-DED: 8 check bits per 64 data bits. Standard code; no on-chip ECC figure was published for these macros. |

Not given: Bit-error rate.

#### 3D-stacked SRAM (`sram-3d`)

Unit: stacked die. Basis: TSMC N7 hybrid-bonded cache die (AMD 3D V-Cache); MemExplorer 3D-stacked SRAM layer.

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 5 | — | ns | published | yes | `memexplorer` | Table II, 3D-stacked SRAM 1 layer | V-Cache adds 4 cycles (about 1 ns at 4 GHz) over the planar L3 (vcache_isscc22, slides, checked). |
| Bandwidth | Read bandwidth | 8,000 | 2,000 – 8,000 | GB/s per unit | published | yes | `memexplorer` | Table II, 3D-stacked SRAM 1 layer (8 TB/s) | Low: V-Cache, >2 TB/s L3 bandwidth, 32 B/cycle to each core (vcache_isscc22, slides, checked), limited by its interface. |
| Bandwidth | Write bandwidth | 8,000 | 2,000 – 8,000 | GB/s per unit | assumption |  |  |  | Equal to the read bandwidth. |
| Density | Density | 1.561 | 1.561 – 1.778 | MiB/mm² | derived | yes | `vcache_isscc22` | slides: 64 MB extension on 41 mm² | 64 MiB / 41 mm², including tags (1088 x 6 KB), TSVs and periphery. High: 36 mm² die (wikichip_vcache, secondary). |
| Energy per bit | Read energy | 0.917 | 0.1 – 2.78 | pJ/bit | assumption | yes | `memexplorer` | Table II (same value for the SRAM die and the stacked layer) | No V-Cache energy is published; set equal to planar SRAM, as MemExplorer does. |
| Energy per bit | Write energy | 0.917 | 0.1 – 2.78 | pJ/bit | assumption |  |  |  | Equal to the read energy. |
| Energy per bit | Static power | 30 | 10 – 50 | W/GiB | published | yes | `memexplorer` | Table II, 3D-stacked SRAM (10k-50k mW/GB) |  |
| Retention | Retention | ∞ | — |  | property |  |  |  | Holds data while powered; no refresh. |
| Endurance | Endurance | ∞ | — | writes per cell | property |  |  |  | No wear-out mechanism (CMOS or DRAM storage). |
| Error rate | ECC overhead | 0.2344 | 0.1328 – 0.2344 | check bits per data bit | derived | yes | `vcache_isscc22` | slides: 'DECTED ECC for enhanced data reliability' | DEC-TED; the word size is not given: 15 check bits per 64 data bits, low 17 per 128. |

Not given: Bit-error rate.

#### Gain-cell eDRAM (Si, 3T) (`edram-si`)

Unit: die. Basis: 16 nm FinFET, 512 kb macro, 0.8 V, 10-800 MHz, 1024-bit I/O (ESSERC 2025).

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 1.25 | 1.25 – 5 | ns | derived | yes | `gc_esserc25` | chip summary (10-800 MHz) | One cycle at the macro's 800 MHz maximum. High: 3D-stacked SRAM (assumption). |
| Bandwidth | Read bandwidth | 5,500 | 3,800 – 5,500 | GB/s per unit | assumption |  |  |  | Equal to planar SRAM (interface-limited). The arrays are not the limit: one macro gives 1024 bits x 800 MHz = 102 GB/s per 0.044 mm² (gc_esserc25, checked). |
| Bandwidth | Write bandwidth | 5,500 | 3,800 – 5,500 | GB/s per unit | assumption |  |  |  | Equal to the read bandwidth. |
| Density | Density | 1.419 | 1.419 – 1.728 | MiB/mm² | published | yes | `gc_esserc25` | Table 1 (macro area 0.084 µm²/bit; 106 µm x 416 µm for 512 kb) | 11.9 Mb/mm². High: the 0.069 µm² bitcell alone. 16 nm: no node scaling. |
| Energy per bit | Read energy | 0.917 | 0.0208 – 2.78 | pJ/bit | assumption | yes | `gc_esserc25` | Section III (21.3 µW/MHz read) | Nominal equal to planar SRAM, since wires dominate at MiB scale. Low: the measured macro, 21.3 µW/MHz per 1024-bit access at 0.8 V = 0.021 pJ/bit. |
| Energy per bit | Write energy | 0.917 | 0.01279 – 2.78 | pJ/bit | assumption | yes | `gc_esserc25` | Section III (13.1 µW/MHz write) | As the read energy. Low: the measured macro, 13.1 µW/MHz per 1024 bits = 0.013 pJ/bit. |
| Energy per bit | Static power | 0.785 | 0.1442 – 10.69 | W/GiB | derived | yes | `gc_esserc25` | Fig. 8 (11 µA with no accesses, 25 °C, 0.8 V) | Refresh and leakage: 11 µA x 0.8 V per 512 kb = 0.144 W/GiB at 25 °C (low); x 147/27 for the shorter retention at 85 °C (nominal). High: every bit read and written once per 27 µs at the measured 26 + 16 fC (an upper bound). The same-size 6T SRAM draws 3.40 mA (44.6 W/GiB), consistent with the SRAM leakage range. |
| Retention | Retention | 27 µs | 27 µs – 147 µs |  | published | yes | `gc_esserc25` | Section III (27 µs at 85 °C; 147 µs minimum at 25 °C over 40 Mbit) | Strongly temperature dependent: 327 µs at 0 °C. |
| Endurance | Endurance | ∞ | — | writes per cell | property |  |  |  | No wear-out mechanism (CMOS or DRAM storage). |
| Error rate | ECC overhead | 0.125 | — | check bits per data bit | assumption |  | `hsiao70` |  | No ECC in the macro; SEC-DED assumed, as SRAM. |

Not given: Bit-error rate.

#### Gain-cell eDRAM (oxide semiconductor, IGZO) (`edram-os`)

Unit: die. Basis: IGZO TFT 2T0C devices on 300 mm wafers (imec); hybrid OS-Si cell (Stanford); no product macro.

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 5 | 1.5 – 10 | ns | assumption |  |  |  | Not published; OS read is slow (low mobility). 3D-stacked SRAM, from planar SRAM to 10 ns. |
| Latency | Write latency | 10 | — | ns | published | yes | `igzo_belmonte20` | Section III (1 V into 1 fF in 10 ns) |  |
| Bandwidth | Read bandwidth | 1,650 | 825 – 5,500 | GB/s per unit | assumption |  |  |  | Planar SRAM bandwidth scaled by the read time (1.5 ns / read latency). |
| Bandwidth | Write bandwidth | 825 | 825 – 5,500 | GB/s per unit | assumption |  |  |  | Planar SRAM bandwidth scaled by the write time (1.5 ns / 10 ns). |
| Density | Density | 8.333 | 0.4167 – 13.62 | MiB/mm² | derived |  | `os_liu25` | slides 7-8 | Hybrid OS-Si cell 0.007 µm², 3x denser than the 0.021 µm² HD SRAM cell: 3 x the planar SRAM nominal. Low: a 0.14 µm² 2T ITO cell. High: the 0.007 µm² cell at 80% array efficiency (the N2 SRAM macro/bitcell ratio). |
| Energy per bit | Read energy | 0.917 | 0.1 – 2.78 | pJ/bit | assumption |  |  |  | Not published; equal to planar SRAM. |
| Energy per bit | Write energy | 0.917 | 0.1 – 2.78 | pJ/bit | assumption |  |  |  | Not published; equal to planar SRAM. |
| Energy per bit | Static power | 0 | 0 – 2.12e-7 | W/GiB | derived |  | `gc_esserc25` | Fig. 8 (scaled by retention) | The Si gain-cell standby power scaled from 147 µs to a 100 s retention: negligible (high bound shown). Periphery leakage not published, not included. |
| Retention | Retention | 100 s | 100 s – 7e+03 s |  | published | yes | `igzo_belmonte20` | Section IV (most devices >100 s; >25% reach the 400 s test limit) | High: 7 ks at 85 °C (Hu et al. IEDM 2022, via igzo_imec, secondary). |
| Endurance | Endurance | 1e11 | — | writes per cell | secondary |  | `igzo_imec` | imec IEDM 2021 | >10^11 cycles. |
| Error rate | ECC overhead | 0.125 | — | check bits per data bit | assumption |  | `hsiao70` |  | SEC-DED assumed, as SRAM. |

Not given: Bit-error rate.

#### STT-MRAM (`stt-mram`)

Unit: die. Basis: TSMC 16 nm (NVM-grade, ISSCC 2023; working-memory, ISSCC 2024), Samsung 14 nm (VLSI 2023).

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 6 | 4 – 12.5 | ns | published | yes | `stt_tsmc_isscc23` | text (<6 ns read at 0.7 V, -40 to 150 °C) | Low: 4 ns sense time (stt_intel_isscc19, title). High: 80 MHz read, Samsung 14 nm (stt_samsung_vlsi23, Table I, checked). The 2024 working-memory macro reads in 7.5 ns (stt_isscc24). |
| Latency | Write latency | 100 | 20 – 100 | ns | published | yes | `stt_tsmc_isscc23` | text (100 ns write pulse) | Low: 20 ns write pulse of the relaxed-retention macro (stt_isscc24, checked). |
| Bandwidth | Read bandwidth | 1,375 | 660 – 2,062.5 | GB/s per unit | assumption |  |  |  | Planar SRAM bandwidth scaled by the read time (1.5 ns / read latency). |
| Bandwidth | Write bandwidth | 82.5 | 82.5 – 412.5 | GB/s per unit | assumption |  |  |  | Read bandwidth scaled by read time / write time. The NVM-grade macro's controller writes >69 Mb/s including verify (stt_tsmc_isscc23). |
| Density | Density | 2.263 | 2.062 – 2.263 | MiB/mm² | published | yes | `stt_samsung_vlsi23` | Table I (128 Mb, 14 nm) | 18.1 Mb/mm², Mb as 2^20 bits. Low: 16.5 Mb/mm², the 16 nm working-memory macro (stt_isscc24). |
| Energy per bit | Read energy | 0.917 | 0.1 – 2.78 | pJ/bit | assumption |  |  |  | Not published from silicon; equal to planar SRAM. |
| Energy per bit | Write energy | 5 | — | pJ/bit | secondary |  | `synopsys_emram` | Table 1 | Generic eMRAM value from an IP vendor; none of the macro papers gives an energy. |
| Energy per bit | Static power | 0 | — | W/GiB | property |  |  |  | Non-volatile array, power-gated when idle. Periphery leakage not published, not included. |
| Retention | Retention | 20 yr | 60 s – 20 yr |  | published | yes | `stt_tsmc_isscc23` | title (20 years at 150 °C) | Low: 1 minute at 125 °C, the relaxed retention that gives >10^12 cycles (stt_isscc24, checked). |
| Endurance | Endurance | 1e6 | 1e5 – 1e12 | writes per cell | published | yes | `stt_tsmc_isscc23` | title, text (>1M cycles) | NVM-grade. Low: GF 22FDX code macro (stt_gf22, secondary). High: relaxed retention (stt_isscc24, checked). Endurance and retention trade off: 10^12 cycles only with 1 minute retention. |
| Error rate | Bit-error rate | 1e-8 | 1e-8 – 1.9e-7 | per bit | published | yes | `stt_tsmc_isscc23` | text (write-error rate 0.19 -> 0.01 ppm with trimming) | Write-error rate. High: without write-segment trimming. Synopsys gives <0.1 ppm bitcell defects without ECC (synopsys_emram). |
| Error rate | ECC overhead | 0.2344 | 0.125 – 0.2344 | check bits per data bit | derived | yes | `stt_tsmc_isscc23` | text (DECTED ECC in the controller) | DEC-TED; the word size is not given: 15 check bits per 64 data bits. Low: SEC-DED (hsiao70). |

#### SOT-MRAM (`sot-mram`)

Unit: die. Basis: imec 300 mm devices (70 nm MTJ); no product macro.

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 3 | 1.5 – 6 | ns | secondary |  | `sot_date26` | search snippet | <3 ns read in a 40 nm 4 Kb macro. Range: planar SRAM to STT-MRAM. |
| Latency | Write latency | 0.8 | 0.3 – 4 | ns | published | yes | `sot_nguyen24` | Section E (800 ps pulses); pulses 400 ps to 4 ns | Low: 300 ps switching (sot_imec, secondary). |
| Bandwidth | Read bandwidth | 2,750 | 1,375 – 5,500 | GB/s per unit | assumption |  |  |  | Planar SRAM bandwidth scaled by the read time (1.5 ns / read latency). |
| Bandwidth | Write bandwidth | 2,750 | 1,375 – 5,500 | GB/s per unit | assumption |  |  |  | Equal to the read bandwidth. |
| Density | Density | 1.131 | 1.131 – 2.263 | MiB/mm² | assumption |  |  |  | No macro density published. Half of STT-MRAM (two transistors per cell); high: equal to STT-MRAM, an upper bound (a 1T-1R SOT cell is 32% smaller than 2T-1R, ESSERC 2025 title). |
| Energy per bit | Read energy | 0.917 | 0.1 – 2.78 | pJ/bit | assumption |  |  |  | Not published; equal to planar SRAM. |
| Energy per bit | Write energy | 0.977 | 0.16 – 2.84 | pJ/bit | derived |  | `sot_imec` | article text (60 fJ/bit) | Device switching energy (60 fJ/bit) plus planar-SRAM periphery energy (assumption). |
| Energy per bit | Static power | 0 | — | W/GiB | property |  |  |  | Non-volatile array, power-gated when idle. Periphery leakage not published, not included. |
| Retention | Retention | 10 yr | — |  | assumption |  |  |  | Not published as a time; thermal stability improved to about 90 (imec), taken as 10 years. |
| Endurance | Endurance | 1e12 | 1e12 – 1e15 | writes per cell | secondary |  | `sot_imec` | article text; IEDM 2023 | sot_nguyen24 shows 10^6 deterministic switching cycles (Fig. 7c), not an endurance limit. |
| Error rate | Bit-error rate | 1e-6 | — | per bit | published | yes | `sot_nguyen24` | abstract, Section E | Write-error rate of the SAF3 stack before back-hopping; a 10^-6 target for applications. |
| Error rate | ECC overhead | 0.2344 | 0.125 – 0.2344 | check bits per data bit | assumption |  | `stt_tsmc_isscc23` |  | As STT-MRAM (DEC-TED). |

### Main memory (tier 1)

#### HBM3 (`hbm3`)

Unit: stack. Basis: H100 SXM (5 stacks, 80 GB, 3.35 TB/s).

Raw bit-error rate not published. Field data (cui25, Section 1, checked): per-GB mean time between uncorrectable errors 8.5 M hours on H100 HBM3, against 11.3 M hours on A100 HBM2e.

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 344.2 | 100 – 344.2 | ns | published | yes | `fusco24` | Fig. 11 (GPU to HBM3, pointer chase) | Idle load-to-use latency on GH200, including the GPU caches and TLB. Low: MemExplorer Table II (100 ns, HBM3E and HBM4). |
| Bandwidth | Read bandwidth | 670 | 670 – 819.2 | GB/s per unit | published | yes | `h100` | spec table: 3.35 TB/s / 5 stacks | As kvroofline/cost/hbm.py. High: 1024 pins x 6.4 Gb/s (jedec_hbm3, secondary). |
| Bandwidth | Write bandwidth | 670 | 670 – 819.2 | GB/s per unit | assumption |  |  |  | Equal to the read bandwidth (shared bus). |
| Bandwidth | Channels | 32 | — | per unit | secondary |  | `jedec_hbm3` |  | 16 channels x 2 pseudo-channels. |
| Bandwidth | Access size | 32 | — | B | secondary | yes | `ramulator2` | hbm3.py: BL8 (internal_prefetch_size = 8) | 32-bit pseudo-channel x BL8 = 32 B per access (Synopsys HBM3 article). |
| Density | Capacity | 16 | 4 – 64 | GB per unit | derived |  | `h100` | 80 GB / 5 stacks | Range: 8-32 Gb dies, 4- to 16-high (jedec_hbm3, secondary). |
| Energy per bit | Read energy | 3.9 | 3 – 6.9 | pJ/bit | published | yes | `hikv` | Section V, system simulation ('HBM2 as the external memory ... 3.9 pJ/bit') | As kvroofline/cost/hbm.py. HiKV states this is an HBM2 value; it matches O'Connor et al.'s HBM2 figure (oconnor17, 3.97 pJ/bit, Section 2, checked). Kept as the HBM3 nominal so that earlier results do not move. Low: MemExplorer HBM3E (3.0). High: 248 W measured on H200 at 4.52 TB/s (olgun26, Sections 1 and 6.2, checked), about 6.9 pJ/bit for the whole memory rail including idle power, so an upper bound. |
| Energy per bit | Write energy | 4.68 | 3.6 – 8.28 | pJ/bit | derived | yes | `memexplorer` | Table II, HBM3E write/read = 3.6/3.0 | Read energy x the MemExplorer HBM3E write/read ratio. |
| Energy per bit | Static power | 0.075 | 0.05 – 0.1 | W/GiB | published | yes | `memexplorer` | Table II, HBM3E (50-100 mW/GB) | As in kvroofline/cost/params.py: the midpoint, read as W per GiB; includes refresh. |
| Retention | Retention | 32 ms | — |  | secondary | yes | `ramulator2` | hbm3.py: nREFI, JESD238 Table 93 (3.9 us) | Refresh window = 8192 x tREFI (3.9 us) = 32 ms, derived. Refresh power is inside the background power. |
| Endurance | Endurance | ∞ | — | writes per cell | property |  |  |  | No wear-out mechanism (CMOS or DRAM storage). |
| Error rate | ECC overhead | 0.0625 | — | check bits per data bit | secondary |  | `synopsys_hbm3` |  | Host-side ECC: 2 B of check bits per 32 B, on 2 extra pins per pseudo-channel, so the published bandwidth and capacity are data only. On-die ECC (272 data + 32 check bits) is also outside the published capacity. |

Not given: Bit-error rate.

#### HBM3E (`hbm3e`)

Unit: stack. Basis: 8-high, 24 GB (MemExplorer); 12-high, 9.6 Gb/s (SK hynix).

Raw bit-error rate not published. Field data (cui25, Section 1, checked): per-GB mean time between uncorrectable errors 8.5 M hours on H100 HBM3, against 11.3 M hours on A100 HBM2e.

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 344.2 | 100 – 344.2 | ns | published | yes | `fusco24` | Fig. 11 (GPU to HBM3, pointer chase) | Idle load-to-use latency on GH200, including the GPU caches and TLB. Low: MemExplorer Table II (100 ns, HBM3E and HBM4). |
| Bandwidth | Read bandwidth | 1,000 | 1,000 – 1,228.8 | GB/s per unit | published | yes | `memexplorer` | Table II, HBM3E 8H | As kvroofline/cost/hbm.py. High: 1024 pins x 9.6 Gb/s (skhynix_hbm3e, secondary). |
| Bandwidth | Write bandwidth | 1,000 | 1,000 – 1,228.8 | GB/s per unit | assumption |  |  |  | Equal to the read bandwidth (shared bus). |
| Bandwidth | Channels | 32 | — | per unit | secondary |  | `jedec_hbm3` |  | As HBM3: 16 channels x 2 pseudo-channels. |
| Bandwidth | Access size | 32 | — | B | secondary | yes | `ramulator2` | hbm3.py: BL8 (internal_prefetch_size = 8) | 32-bit pseudo-channel x BL8 = 32 B per access (Synopsys HBM3 article). |
| Density | Capacity | 24 | 24 – 36 | GB per unit | published | yes | `memexplorer` | Table II, HBM3E 8H | High: 12-high (skhynix_hbm3e). |
| Energy per bit | Read energy | 3 | 3 – 6.9 | pJ/bit | published | yes | `memexplorer` | Table II, HBM3E (experiment) | As kvroofline/cost/hbm.py. High: H200 measured memory rail (olgun26), an upper bound. |
| Energy per bit | Write energy | 3.6 | 3.6 – 8.28 | pJ/bit | published | yes | `memexplorer` | Table II, HBM3E (experiment) |  |
| Energy per bit | Static power | 0.075 | 0.05 – 0.1 | W/GiB | published | yes | `memexplorer` | Table II, HBM3E (50-100 mW/GB) | As in kvroofline/cost/params.py: the midpoint, read as W per GiB; includes refresh. |
| Retention | Retention | 32 ms | — |  | secondary | yes | `ramulator2` | hbm3.py: nREFI, JESD238 Table 93 (3.9 us) | Refresh window = 8192 x tREFI (3.9 us) = 32 ms, derived. Refresh power is inside the background power. |
| Endurance | Endurance | ∞ | — | writes per cell | property |  |  |  | No wear-out mechanism (CMOS or DRAM storage). |
| Error rate | ECC overhead | 0.0625 | — | check bits per data bit | secondary |  | `synopsys_hbm3` |  | Host-side ECC: 2 B of check bits per 32 B, on 2 extra pins per pseudo-channel, so the published bandwidth and capacity are data only. On-die ECC (272 data + 32 check bits) is also outside the published capacity. |

Not given: Bit-error rate.

#### HBM4 (`hbm4`)

Unit: stack. Basis: 12-high, 36 GB, 2048-bit interface (MemExplorer; JESD270-4).

Raw bit-error rate not published. Field data (cui25, Section 1, checked): per-GB mean time between uncorrectable errors 8.5 M hours on H100 HBM3, against 11.3 M hours on A100 HBM2e.

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 344.2 | 100 – 344.2 | ns | published | yes | `fusco24` | Fig. 11 (GPU to HBM3, pointer chase) | Idle load-to-use latency on GH200, including the GPU caches and TLB. Low: MemExplorer Table II (100 ns, HBM3E and HBM4). |
| Bandwidth | Read bandwidth | 2,000 | 2,000 – 2,560 | GB/s per unit | published | yes | `memexplorer` | Table II, HBM4 12H | As kvroofline/cost/hbm.py; 2048 pins x 8 Gb/s (jedec_hbm4). High: >10 Gb/s per pin (skhynix_hbm4, secondary). |
| Bandwidth | Write bandwidth | 2,000 | 2,000 – 2,560 | GB/s per unit | assumption |  |  |  | Equal to the read bandwidth (shared bus). |
| Bandwidth | Channels | 64 | — | per unit | secondary |  | `jedec_hbm4` |  | 32 channels x 2 pseudo-channels. |
| Bandwidth | Access size | 32 | — | B | assumption |  |  |  | As HBM3 (32-bit pseudo-channel, BL8). |
| Density | Capacity | 36 | 12 – 64 | GB per unit | published | yes | `memexplorer` | Table II, HBM4 12H | Range: 24 or 32 Gb dies, 4- to 16-high (jedec_hbm4, secondary). |
| Energy per bit | Read energy | 2.2 | 2.2 – 6.73 | pJ/bit | published | yes | `memexplorer` | Table II, HBM4 (scaled, †) | As kvroofline/cost/hbm.py; MemExplorer scales it from HBM3E. High: modelled HBM4 at 4.8-8 Gb/s, 6.24-6.73 pJ/bit (olgun26, Section 6.3, checked). |
| Energy per bit | Write energy | 2.4 | 2.4 – 8.076 | pJ/bit | published | yes | `memexplorer` | Table II, HBM4 (scaled, †) |  |
| Energy per bit | Static power | 0.075 | 0.05 – 0.1 | W/GiB | published | yes | `memexplorer` | Table II, HBM3E (50-100 mW/GB) | As in kvroofline/cost/params.py: the midpoint, read as W per GiB; includes refresh. |
| Retention | Retention | 32 ms | — |  | secondary | yes | `ramulator2` | hbm3.py: nREFI, JESD238 Table 93 (3.9 us) | Refresh window = 8192 x tREFI (3.9 us) = 32 ms, derived. Refresh power is inside the background power. |
| Endurance | Endurance | ∞ | — | writes per cell | property |  |  |  | No wear-out mechanism (CMOS or DRAM storage). |
| Error rate | ECC overhead | 0.0625 | — | check bits per data bit | secondary |  | `synopsys_hbm3` |  | Host-side ECC: 2 B of check bits per 32 B, on 2 extra pins per pseudo-channel, so the published bandwidth and capacity are data only. On-die ECC (272 data + 32 check bits) is also outside the published capacity. |

Not given: Bit-error rate.

### Capacity tier (tier 2)

#### LPDDR5X (on package, Grace-like) (`lpddr5x`)

Unit: package. Basis: LPDDR5X package (MemExplorer); Grace in GH200 (480 GB, about 500 GB/s, NVLink-C2C to the GPU).

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 170 | 50 – 817.8 | ns | published | yes | `fusco24` | Fig. 11 (Grace to its LPDDR5X) | Low: MemExplorer Table II (50 ns). High: Hopper GPU to Grace LPDDR5X over NVLink-C2C (817.8 ns, Fig. 11), the path when the accelerator reads it. |
| Bandwidth | Read bandwidth | 76.8 | 68.3 – 85.6 | GB/s per unit | published | yes | `memexplorer` | Table II, LPDDR5X package | Low: x64 at 8533 Mb/s; high: x64 at 10.7 Gb/s (samsung_lp5x, secondary). |
| Bandwidth | Write bandwidth | 76.8 | 68.3 – 85.6 | GB/s per unit | assumption |  |  |  | Equal to the read bandwidth (shared bus). |
| Bandwidth | Access size | 32 | — | B | assumption |  |  |  | x16 channel x BL16. |
| Bandwidth | Link bandwidth | 450 | — | GB/s per direction | secondary |  | `nvidia_grace` | NVLink-C2C | 900 GB/s total, 450 GB/s per direction (also fusco24, Fig. 3). |
| Density | Capacity | 16 | 16 – 32 | GB per unit | published | yes | `memexplorer` | Table II, LPDDR5X package | High: 32 GB package (samsung_lp5x, secondary). Grace holds up to 480 GB (fusco24, checked). |
| Energy per bit | Read energy | 5 | 4 – 5 | pJ/bit | published | yes | `memexplorer` | Table II, LPDDR5X (experiment) | Low: Grace memory subsystem, 16 W / (500 GB/s x 8) (nvidia_grace, secondary). |
| Energy per bit | Write energy | 6.5 | — | pJ/bit | published | yes | `memexplorer` | Table II, LPDDR5X (experiment) |  |
| Energy per bit | Static power | 0.00765 | — | W/GiB | published | yes | `memexplorer` | Table II, LPDDR5X (7.65 mW/GB) | Read as W per GiB, as for HBM. |
| Energy per bit | Link energy | 1.3 | — | pJ/bit | secondary |  | `nvidia_grace` | NVLink-C2C |  |
| Retention | Retention | 32 ms | — |  | secondary | yes | `ramulator2` | lpddr5.py: tREFI 3.906 us (JESD209-5C Table 240) | 8192 x tREFI = 32 ms, derived. |
| Endurance | Endurance | ∞ | — | writes per cell | property |  |  |  | No wear-out mechanism (CMOS or DRAM storage). |
| Error rate | ECC overhead | 0.125 | — | check bits per data bit | assumption |  |  |  | Grace uses LPDDR5X 'with ECC' (nvidia_grace); scheme not published. SEC-DED assumed. |

Not given: Channels, Bit-error rate.

#### CXL-attached DDR5 (`cxl-ddr5`)

Unit: expander (CXL 1.1 type 3). Basis: CXL 1.1 ASIC expanders with DDR5 (Liu et al., Table 1).

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 239 | 214 – 394 | ns | published | yes | `liu24_cxl` | Table 1 (CXL-D, x16, 4 DDR5 DIMMs) | Range over the four devices; local DDR5 is 114 ns on the same host. Tails exceed 600 ns. |
| Bandwidth | Read bandwidth | 52 | 18 – 52 | GB/s per unit | published | yes | `liu24_cxl` | Table 1 (CXL-D) | Low: x8 devices with 2 DIMMs (18-24 GB/s). |
| Bandwidth | Write bandwidth | 52 | 18 – 52 | GB/s per unit | assumption |  |  |  | Equal to the read bandwidth. |
| Bandwidth | Access size | 64 | — | B | property |  |  |  | CXL.mem moves 64-byte cache lines. |
| Bandwidth | Link bandwidth | 64 | 32 – 64 | GB/s per direction | published | yes | `pcie` | Sun et al., Section 2 | PCIe 5.0 x16 raw; x8 gives 32 GB/s. |
| Density | Capacity | 128 | 16 – 768 | GB per unit | published | yes | `liu24_cxl` | Table 1 |  |
| Energy per bit | Read energy | 22 | 5 – 22 | pJ/bit | secondary | yes | `sun23_cxl` | Section 1 (DDR4: 22 pJ/bit, citing others) | No measured CXL device energy is published. Low: LPDDR5X (MemExplorer). The link energy is separate. |
| Energy per bit | Write energy | 22 | 5 – 22 | pJ/bit | assumption |  |  |  | Equal to the read energy. |
| Energy per bit | Static power | 0.075 | 0.05 – 0.1 | W/GiB | assumption | yes | `memexplorer` | Table II, HBM3E background | DDR5 background power not found; HBM background used. Controller power not included. |
| Energy per bit | Link energy | 6 | — | pJ/bit | secondary | yes | `pcie` | Sun et al., Section 1 | PCIe 4.0 figure cited by Sun et al. |
| Retention | Retention | 32 ms | — |  | assumption |  |  |  | DRAM refresh window, as HBM3 and LPDDR5X. |
| Endurance | Endurance | ∞ | — | writes per cell | property |  |  |  | No wear-out mechanism (CMOS or DRAM storage). |
| Error rate | ECC overhead | 0.25 | — | check bits per data bit | assumption |  |  |  | DDR5 ECC RDIMM: 8 check bits per 32-bit subchannel (not opened in a source). |

Not given: Channels, Bit-error rate.

#### High-bandwidth flash (HBF) (`hbf`)

Unit: stack (16 dies). Basis: Sandisk HBF Gen 1 (announced, samples 2026-27); MemExplorer HBF stack.

On the package beside the accelerator, like HBM (same footprint as HBM4, sandisk_hbf p. 2): no separate link.

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 1,000 | 1,000 – 3,000 | ns | published | yes | `memexplorer` | Table II, HBF (1 µs, scaled) | Ma and Patterson: '1,000s ns' per 4096-byte read (Table 3). High: low-latency NAND tR, Z-NAND 3 µs (son26_hbf, citing ISSCC 2018). |
| Bandwidth | Read bandwidth | 1,638 | 1,000 – 2,000 | GB/s per unit | published | yes | `ma_patterson26` | Table 3 | Sandisk Gen 1: 1.6 TB/s (sandisk_hbf, p. 2, checked). Low: MemExplorer (1 TB/s). High: Sandisk Gen 2 (>2 TB/s). Announced targets, not measured. |
| Bandwidth | Write bandwidth | 16 | — | GB/s per unit | assumption | yes | `son26_hbf` | Table I (8 stacks: 0.128 TB/s) | Son et al.'s assumption from a 100 µs page program; no vendor figure. |
| Bandwidth | Channels | 16 | — | per unit | published | yes | `sandisk_hbf` | p. 2 (16-die stack) | Dies per stack. |
| Bandwidth | Access size | 4,096 | — | B | published | yes | `ma_patterson26` | Table 3 (bytes per read) |  |
| Density | Capacity | 512 | 384 – 1,000 | GB per unit | published | yes | `sandisk_hbf` | p. 2 (16 x 256 Gb) | Low: MemExplorer (384 GB). High: Sandisk Gen 2 (up to 1 TB). |
| Energy per bit | Read energy | 6 | 6 – 6.1 | pJ/bit | published | yes | `memexplorer` | Table II, HBF (scaled: 2x HBM3E) | High: <80 W at 1638 GB/s (ma_patterson26, Table 3), derived, an upper bound. |
| Energy per bit | Write energy | 10 | — | pJ/bit | published | yes | `memexplorer` | Table II, HBF (scaled) |  |
| Energy per bit | Static power | 0.3 | — | W/GiB | published | yes | `memexplorer` | Table II, HBF (300 mW/GB, scaled: 4x HBM3E) | Sandisk: non-volatile, no refresh power (p. 2); the value is controller and I/O. |
| Retention | Retention | 91.3 d | — |  | assumption |  |  |  | Not published; enterprise NAND class (3 months at 40 °C, as the SSD). |
| Endurance | Endurance | 1e5 | 1,000 – 1.5e5 | writes per cell | published | yes | `son26_hbf` | Fig. 7, Takeaway 5 (SLC limit 10^5) | Ma and Patterson: endurance 'low' (Table 3). Low: TLC about 10^3; high: older SLC 150,000 (cai17, checked). Son et al. find KV writes need >10^5 P/E per block over 3 years in most scenarios. |
| Error rate | Bit-error rate | 0.001 | 0.001 – 0.01 | per bit | secondary | yes | `cai17` | Section 2 (raw bit-error rates between 10^-3 and 10^-2) | NAND raw bit-error rate; not published for HBF. |
| Error rate | ECC overhead | 0 | — | check bits per data bit | property |  |  |  | ECC is inside the device: the published capacity and bandwidth are data. |

Not given: Link bandwidth, Link energy.

#### NAND SSD (PCIe 5.0, TLC) (`ssd`)

Unit: drive. Basis: Samsung PM1743 15.36 TB (PCIe 5.0 x4).

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 90,000 | 60,000 – 90,000 | ns | published | yes | `pm1743` | random read latency (15.36 TB; 60 µs for smaller drives) |  |
| Latency | Write latency | 20,000 | — | ns | published | yes | `pm1743` | random write latency |  |
| Bandwidth | Read bandwidth | 14 | 10.24 – 14 | GB/s per unit | published | yes | `pm1743` | sequential read 14,000 MB/s | Low: 2,500K 4 KB random-read IOPS x 4096 B. |
| Bandwidth | Write bandwidth | 7.1 | — | GB/s per unit | published | yes | `pm1743` | sequential write 7,100 MB/s |  |
| Bandwidth | Requests in flight | 225 | 150 – 225 | requests per unit | derived | yes | `pm1743` | 4 KB random-read IOPS (2,500K) x random read latency (90 µs; 60 µs for smaller drives) | Little's law on the datasheet: the reads in flight at which reads of the rated latency give the rated random-read IOPS. With it, 4 KB reads reach 10.2 GB/s (the rated random-read bandwidth) and large reads the 14 GB/s sequential peak. The NVMe queues (up to 64K entries) are far deeper and do not limit. |
| Bandwidth | Access size | 4,096 | — | B | published | yes | `pm1743` | 4 KB IOPS |  |
| Bandwidth | Link bandwidth | 16 | — | GB/s per direction | derived | yes | `pcie` | Sun et al., Section 2 (x16: 64 GB/s) | PCIe 5.0 x4 = 64 / 4 GB/s raw. |
| Density | Capacity | 15,360 | 3,840 – 61,440 | GB per unit | published | yes | `pm1743` | 15.36 TB | Low: 3.84 TB (micron9550). High: 61.44 TB QLC (solidigm_p5336, secondary). |
| Energy per bit | Read energy | 219.6 | 219.6 – 300.3 | pJ/bit | derived | yes | `pm1743` | typical read power 24.6 W | 24.6 W / (14 GB/s x 8); high at random 4 KB reads (10.24 GB/s). Whole drive, controller included. |
| Energy per bit | Write energy | 440.1 | — | pJ/bit | derived | yes | `pm1743` | typical write power 25 W | 25 W / (7.1 GB/s x 8). |
| Energy per bit | Link energy | 6 | — | pJ/bit | secondary | yes | `pcie` | Sun et al., Section 1 |  |
| Retention | Retention | 91.3 d | — |  | secondary |  | `jesd218_oracle` | specifications | Enterprise class: 3 months power-off at 40 °C at rated endurance. |
| Endurance | Endurance | 1,825 | 1,825 – 5,475 | writes per cell | derived | yes | `pm1743` | 1 DWPD for 5 years (28,032 TBW) | Full-drive writes (1 x 365 x 5), with the controller's write amplification already inside the rating. High: 3 DWPD (micron9550, checked). |
| Error rate | Bit-error rate | 0.001 | 0.001 – 0.01 | per bit | secondary | yes | `cai17` | Section 2 (raw bit-error rates between 10^-3 and 10^-2) | Raw NAND bit-error rate. After ECC: UBER <1 sector per 10^17 bits read (pm1743, checked). |
| Error rate | ECC overhead | 0 | — | check bits per data bit | property |  |  |  | ECC is inside the drive: the published capacity and bandwidth are data. |

Not given: Static power.

### Reference only (checked against the requirements, not evaluated as tier designs)

#### ReRAM (`reram`)

Unit: embedded macro. Basis: Weebit 130 nm (256 Kb); Intel 22FFL (3.6 Mb).

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 20 | 5 – 20 | ns | published | yes | `weebit` | spec table p. 2 (<20 ns) | Low: 5 ns sensing time at 0.7 V (reram_intel_isscc19, title, checked). |
| Density | Density | 1.262 | — | MiB/mm² | published | yes | `reram_intel_isscc19` | title (10.1 Mb/mm² subarray, 22FFL) |  |
| Energy per bit | Write energy | 0.68 | — | pJ/bit | secondary |  | `nvmexplorer` | Table I | Cell-level survey value; the table's column alignment is uncertain. |
| Retention | Retention | 10 yr | — |  | published | yes | `weebit` | spec table p. 2 (10 years at 125 °C) |  |
| Endurance | Endurance | 1e5 | 10,000 – 1e5 | writes per cell | published | yes | `weebit` | spec table p. 2 (AEC-Q100: 100K cycles at 150 °C) | Low: JEDEC qualification, 10K cycles (same table). |
| Error rate | ECC overhead | 0.125 | — | check bits per data bit | published | yes | `reram_intel_isscc19` | text (16 + 2 ECC global columns per subarray) |  |

Not given: Read bandwidth, Write bandwidth, Access size, Capacity, Read energy, Static power, Bit-error rate.

#### PCM (Optane-class) (`pcm`)

Unit: DIMM. Basis: Intel Optane PMem 200, 512 GB (spec); PMem 100 (measured).

Optane products are discontinued; a reference point, not a part.

| Measure | Quantity | Nominal | Low – high | Unit | Kind | Checked | Source | Location | Note |
|---|---|---|---|---|---|---|---|---|---|
| Latency | Read latency | 305 | 169 – 305 | ns | published | yes | `izraelevitz19` | Observation 1 (random load) | Low: sequential load (169 ns). Local DRAM on the same platform: 81 ns. |
| Latency | Write latency | 94 | — | ns | published | yes | `izraelevitz19` | Section 2 (to the ADR domain; DRAM 86 ns) |  |
| Bandwidth | Read bandwidth | 7.45 | 6.6 – 7.45 | GB/s per unit | published | yes | `pmem200` | 100% read, 256 B (512 GB) | Low: measured on PMem 100 (izraelevitz19, checked). |
| Bandwidth | Write bandwidth | 2.6 | 2.3 – 2.6 | GB/s per unit | published | yes | `pmem200` | 100% write, 256 B (512 GB) | Low: measured on PMem 100 (izraelevitz19, checked). |
| Bandwidth | Access size | 256 | — | B | published | yes | `izraelevitz19` | Fig. 2 and text (internal block size) |  |
| Density | Capacity | 512 | 128 – 512 | GB per unit | published | yes | `pmem200` | 128/256/512 GB modules |  |
| Energy per bit | Read energy | 251.7 | 2.47 – 251.7 | pJ/bit | derived | yes | `pmem200` | 15 W max TDP | 15 W / (7.45 GB/s x 8), a device upper bound. Low: array read energy (lee09_pcm, Table 2, checked). |
| Energy per bit | Write energy | 721.2 | 16.82 – 721.2 | pJ/bit | derived | yes | `pmem200` | 15 W max TDP | 15 W / (2.60 GB/s x 8). Low: array write energy (lee09_pcm, Table 2, checked). |
| Retention | Retention | 10 yr | 3.17 yr – 317 yr |  | published | yes | `pcm_arnaud18` | text (window compatible with 10 years at 150 °C) | Embedded PCM (ST 28 nm), not the Optane media. Range: cell-level survey, 10^8-10^10 s (nvmexplorer). |
| Endurance | Endurance | 8.01e5 | 2.01e5 – 8.01e5 | writes per cell | derived | yes | `pmem200` | 410 PBW at 100% writes, 256 B, 5 years | Full-module writes: 410 PB / 512 GB. Low: 64 B writes (103 PBW). Cell survey: 10^5-10^11; ST ePCM keeps a 2-decade window after 10^6 cycles (pcm_arnaud18, checked). |
| Error rate | Bit-error rate | 1e-8 | — | per bit | published | yes | `pcm_arnaud18` | abstract (BER < 10^-8) | ST 28 nm ePCM, 16 MB macro, after several 150 °C bakes and 10k cycles. |

Not given: Density, Static power, ECC overhead.

## Sources

Keys as used in the tables and notes above. Full entries for citation are in `docs/references.md`, Section 3.

- `baseline_spec`: docs/baseline_spec.md, Section 4: measured H100 L2 bandwidth (3.8 and 5.5 TB/s), from Chips and Cheese and Luo et al. (arXiv 2402.13499)
- `cai17`: Y. Cai et al., 'Error Characterization, Mitigation, and Recovery in Flash-Memory-Based Solid-State Drives', Proc. IEEE 105(9), 2017, arXiv 1706.08642
- `cui25`: S. Cui et al., 'Story of Two GPUs: Characterizing the Resilience of Hopper H100 and Ampere A100 GPUs', arXiv 2503.11901, 2025
- `fusco24`: L. Fusco et al., 'Understanding Data Movement in Tightly Coupled Heterogeneous Systems: A Case Study with the Grace Hopper Superchip', arXiv 2408.11556, 2024
- `gc_esserc25`: A. Yigit, A. Avcioglu, R. Giterman et al. (RAAAM), 'A 512 kb 0.069 µm² Logic 3T GCRAM with 27 µs Retention Time at 85°C in 16 nm FinFET', ESSERC 2025, doi:10.1109/ESSERC66193.2025.11214105
- `h100`: NVIDIA H100 Tensor Core GPU datasheet: H100 SXM, 80 GB HBM3, 3.35 TB/s
- `hikv`: C. Fang, J. Yin, M. Shi and M. Verhelst, 'HiKV: Hierarchical Importance-Aware KV Cache with Hardware Acceleration for LLM Decoding', arXiv 2607.22389, 2026
- `hsiao70`: M. Y. Hsiao, 'A Class of Optimal Minimum Odd-weight-column SEC-DED Codes', IBM J. Res. Dev. 14(4), 1970: (72,64) SEC-DED
- `igzo_belmonte20`: A. Belmonte et al. (imec), 'Capacitor-less, Long-Retention (>400s) DRAM Cell Paving the Way towards Low-Power and High-Density Monolithic 3D DRAM', IEDM 2020, doi:10.1109/IEDM13553.2020.9371900
- `igzo_imec`: imec IEDM 2021 and Hu et al. IEDM 2022 results, as summarized on imec's pages on capacitor-less IGZO DRAM
- `izraelevitz19`: J. Izraelevitz et al., 'Basic Performance Measurements of the Intel Optane DC Persistent Memory Module', arXiv 1903.05714, 2019
- `jedec_hbm3`: JEDEC press release, JESD238 HBM3, 27 Jan 2022
- `jedec_hbm4`: JEDEC press release, JESD270-4 HBM4, 16 Apr 2025
- `jesd218_oracle`: JEDEC JESD218 SSD endurance classes, as restated in Oracle's 1.6 TB NVMe SSD guide (specifications)
- `jouppi21`: N. P. Jouppi et al., 'Ten Lessons From Three Generations Shaped Google's TPUv4i', ISCA 2021
- `lee09_pcm`: B. C. Lee et al., 'Architecting Phase Change Memory as a Scalable DRAM Alternative', ISCA 2009, Table 2
- `liu24_cxl`: J. Liu et al., 'Dissecting CXL Memory Performance at Scale: Analysis, Modeling, and Optimization', arXiv 2409.14317, 2024
- `llmet`: LLMET (Lee et al., 2026), Table 2 (planar SRAM and HBM3E energy) and Fig. 4
- `ma_patterson26`: X. Ma and D. Patterson, 'Challenges and Research Directions for Large Language Model Inference Hardware', arXiv 2601.05047, 2026, Table 3
- `memexplorer`: MemExplorer (Wu et al., 2026), Table II, p. 4: latency, capacity, bandwidth, background power and read/write energy per memory; * = experiment, † = scaled
- `micron9550`: Micron 9550 NVMe SSD product brief (2024)
- `nvidia_grace`: NVIDIA, 'Grace Hopper Superchip Architecture In-Depth' (developer blog) and Grace Performance Tuning Guide
- `nvmexplorer`: L. Pentecost et al., 'NVMExplorer: A Framework for Cross-Stack Comparisons of Embedded Non-Volatile Memories', HPCA 2022, arXiv 2109.01188, Table I (cell-level survey ranges)
- `oconnor17`: M. O'Connor et al., 'Fine-Grained DRAM: Energy-Efficient DRAM for Extreme Bandwidth Systems', MICRO 2017, Section 2
- `olgun26`: A. Olgun et al., 'Understanding the Power Consumption of Modern High Bandwidth Memory: Experimental Analysis and Modeling Using Real HBM2 DRAM Chips', arXiv 2610.14244, 2026
- `os_liu25`: S. Liu et al. (Stanford, with NVIDIA), hybrid oxide-semiconductor/Si gain cell, IEDM 2025, paper 29-5, slides 7-8
- `pcie`: PCIe 5.0 x16 at 32 GT/s gives 64 GB/s (Sun et al., Section 2); PCIe 4.0 link energy about 6 pJ/bit (Sun et al., Section 1, citing others)
- `pcm_arnaud18`: F. Arnaud et al. (STMicroelectronics), 'Truly Innovative 28nm FDSOI Technology for Automotive Micro-Controller Applications embedding 16MB Phase Change Memory', IEDM 2018, doi:10.1109/IEDM.2018.8614595
- `pm1743`: Samsung PM1743 (PCIe 5.0 NVMe), Lenovo Press LP1712 specification table
- `pmem200`: Intel Optane Persistent Memory 200 series product brief (cdrdv2 754277), specification table
- `preserve`: PRESERVE (Yüzügüler et al., 2025), table of DSE parameters: 7 nm L2 SRAM area
- `ramulator2`: Ramulator 2 source (github.com/CMU-SAFARI/ramulator2), HBM3, HBM4 and LPDDR5 presets, citing JESD238 Table 93, JESD270-4A Table 108 and JESD209-5C Table 240
- `reram_intel_isscc19`: P. Jain et al. (Intel), 'A 3.6Mb 10.1Mb/mm² Embedded Non-Volatile ReRAM Macro in 22nm FinFET Technology with Adaptive Forming/Set/Reset Schemes Yielding Down to 0.5V with Sensing Time of 5ns at 0.7V', ISSCC 2019, paper 13.2, doi:10.1109/ISSCC.2019.8662393
- `samsung_lp5x`: Samsung newsroom, 10.7 Gb/s LPDDR5X, 17 Apr 2024 (up to 32 GB per package)
- `sandisk_hbf`: Sandisk, 'HBF Fact Sheet' (tech brief), July 2025
- `skhynix_hbm3e`: SK hynix newsroom, 12-layer HBM3E volume production, Sep 2024 (9.6 Gb/s per pin)
- `skhynix_hbm4`: SK hynix newsroom, HBM4 development complete, Sep 2025 (>10 Gb/s per pin)
- `solidigm_p5336`: Solidigm D5-P5336 product brief (61.44 TB QLC)
- `son26_hbf`: D. Son et al., 'Exploring High-Bandwidth Flash for Modern LLM Inference: Opportunities and Challenges', arXiv 2608.13868, 2026
- `sot_date26`: 40 nm 4 Kb SOT-MRAM macro, <3 ns read, DATE 2026 (search snippet only)
- `sot_imec`: imec, SOT-MRAM device results (articles 'bringing SOT-MRAM ...' and 'novel SOT-MRAM architecture ...'; IEDM 2023)
- `sot_nguyen24`: V. D. Nguyen et al. (imec), 'Achieving 1ppm Write-Error Rate in SOT-MRAM with Synthetic Antiferromagnetic Free Layer', IEDM 2024, doi:10.1109/IEDM50854.2024.10873509
- `sram_isscc25_n2`: T.-Y. J. Chang et al. (TSMC), 'A 38.1Mb/mm² SRAM in a 2nm-CMOS-Nanosheet Technology for High-Density and Energy-Efficient Compute', ISSCC 2025, paper 29.1, doi:10.1109/ISSCC49661.2025.10904759
- `sram_vlsi20`: 'A 29.2 Mb/mm² Ultra High Density SRAM Macro using 7nm FinFET Technology ...', Symp. VLSI Circuits 2020, doi:10.1109/VLSICircuits18222.2020.9162985 (title only)
- `stt_gf22`: GlobalFoundries 22FDX eMRAM, 32 Mb code-storage macro (as reported by the on-chip search)
- `stt_intel_isscc19`: Intel 22FFL STT-MRAM, ISSCC 2019, doi:10.1109/ISSCC.2019.8662444 (title only)
- `stt_isscc24`: K.-F. Lin, H. Noguchi et al. (TSMC), 'A 16nm 16Mb Embedded STT-MRAM with a 20ns Write Time, a 10^12 Write Endurance and Integrated Margin-Expansion Schemes', ISSCC 2024, paper 15.9, doi:10.1109/ISSCC49657.2024.10454339
- `stt_samsung_vlsi23`: G. Kang et al. (Samsung), 'A 14nm 128Mb Embedded MRAM Macro achieved the Best Figure-Of-Merit with 80MHz Read operation and 18.1Mb/mm² implementation at 0.64V', Symp. VLSI 2023, doi:10.23919/VLSITechnologyandCir57934.2023.10185352
- `stt_tsmc_isscc23`: P.-H. Lee et al. (TSMC), 'A 16nm 32Mb Embedded STT-MRAM with a 6ns Read-Access Time, a 1M-Cycle Write Endurance, 20-Year Retention at 150°C and MTJ-OTP Solutions for Magnetic Immunity', ISSCC 2023, paper 33.1, doi:10.1109/ISSCC42615.2023.10067837
- `sun23_cxl`: Y. Sun et al., 'Demystifying CXL Memory with Genuine CXL-Ready Systems and Devices', MICRO 2023, arXiv 2303.15375
- `synopsys_emram`: Synopsys, 'eMRAM for Low-Power SoCs in Advanced Process Nodes' (vendor article), Table 1
- `synopsys_hbm3`: Synopsys, 'What Designers Need to Know About HBM3' (IP vendor article)
- `vcache_isscc22`: J. Wuu et al. (AMD), '3D V-Cache: the Implementation of a Hybrid-Bonded 64MB Stacked Cache for a 7nm x86-64 CPU', ISSCC 2022, paper 26.4, doi:10.1109/ISSCC42614.2022.9731565 (slides)
- `weebit`: Weebit Nano, ReRAM in SkyWater 130 nm (256 Kb) product brief, Oct 2025, p. 2
- `wikichip_vcache`: WikiChip, AMD 3D V-Cache die size (36 mm²)
