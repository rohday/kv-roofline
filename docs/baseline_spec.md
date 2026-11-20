# Baseline System, Workload, and Metric Specification

Status: **Draft v0.2** (2026-11-11). v0.1 left the parameter values as TODO; v0.2 fills them from the papers in `slr/papers/` (branch `slr/setup`) and from public hardware measurements. Values marked **PROPOSED** are team decisions awaiting agreement. Values marked **ASSUMPTION** are our own estimates, used where no source in our set gives a number; each is varied in the sensitivity analysis. Remaining **TODO** items are listed in Section 12.

This document fixes every input of the analytical model and defines how design points are compared. The model equations are those of the literature review (`submission-1-lit-survey/`, Section 7); this document supplies their parameters.

---

## 1. Scope

- **Phase:** autoregressive decode only. Prefill is excluded except where needed to explain a result.
- **System:** n identical accelerator chips (n = 1, 2, 4 or 8, a fixed system size; default 1), each with one on-chip SRAM tier and one off-chip HBM tier, with ideal scaling of capacity, bandwidth and compute and no interconnect model.
- **Interventions studied:** (i) on-chip SRAM capacity available to the KV cache, (ii) HBM bandwidth, (iii) KV-cache precision and sparsity.
- **Out of scope:** interconnect and communication between chips, prefill, mixture-of-experts models, cycle-level effects.

---

## 2. Workload

### 2.1 Models

Source: Hugging Face model configurations, [Meta-Llama-3-8B `config.json`](https://huggingface.co/meta-llama/Meta-Llama-3-8B/blob/main/config.json) and [Meta-Llama-3-70B `config.json`](https://huggingface.co/meta-llama/Meta-Llama-3-70B/blob/main/config.json); parameter counts from the model cards.

| Symbol | Meaning | Llama-3-8B | Llama-3-70B |
|---|---|---|---|
| $L$ | Layers | 32 | 80 |
| $D$ | Hidden size | 4096 | 8192 |
| $H_Q$ | Query heads | 32 | 64 |
| $H_{KV}$ | KV heads (GQA) | 8 | 8 |
| $D_h$ | Head dimension | 128 | 128 |
| $N_{\text{params}}$ | Parameters | 8.03 B | 70.6 B |

Derived quantities (weights at BF16, $s_w = 2$ bytes):

| Quantity | Formula | Llama-3-8B | Llama-3-70B |
|---|---|---|---|
| Weight footprint | $N_{\text{params}} s_w$ | 16.1 GB | 141.2 GB |
| KV bytes per token, BF16 | $2 L H_{KV} D_h s_{kv}$ | 128 KiB | 320 KiB |

### 2.2 KV-cache footprint examples (batch 1)

| Context | 8B, BF16 | 8B, 2-bit* | 70B, BF16 | 70B, 2-bit* |
|---|---|---|---|---|
| 8K | 1 GiB | 128 MiB | 2.5 GiB | 320 MiB |
| 32K | 4 GiB | 512 MiB | 10 GiB | 1.25 GiB |
| 128K | 16 GiB | 2 GiB | 40 GiB | 5 GiB |

\*Before quantization metadata; with KIVI's group size the effective width is 3 bits, not 2 (Section 5).

Tokens that fit in 1 GiB of SRAM: 8B: 8,192 (BF16) to 65,536 (2-bit); 70B: 3,277 (BF16) to 26,214 (2-bit). This range is why precision and SRAM capacity must be evaluated jointly (gap G1).

### 2.3 Workload conventions

1. $C$ is the context length at the decode step being evaluated (prompt plus tokens generated so far).
2. All $B$ requests in a batch have the same $C$.
3. Weights are always streamed from HBM; SRAM holds only KV cache. This keeps the study KV-focused and distinct from LLMET's weight-residency results.
4. KV accesses are uniform over the cache, so the SRAM hit fraction equals the resident fraction $\alpha$.
5. Weight precision is fixed at BF16 for all sweeps (weight quantization is out of scope).

---

## 3. Design space

| Parameter | Values |
|---|---|
| Context $C$ | 2K, 4K, 8K, 16K, 32K, 64K, 128K, 256K |
| Batch $B$ | 1, 4, 16, 64, 256 |
| KV precision | 16, 8, 4, 2 bits |
| Sparsity | dense, or Quest-style token budget $K_{\text{tok}} \in$ {1024, 2048, 4096} (Section 6) |
| SRAM for KV, $S_{\text{SRAM}}$ | 32, 64, 128, 256, 512, 1024 MiB |
| HBM bandwidth $BW_{\text{HBM}}$ | 1.5, 2.5, 3.35, 4.8, 6.0 TB/s (how each is realized: Section 7.2) |
| SRAM bandwidth $BW_{\text{SRAM}}$ (sensitivity) | 3.8, 5.5, 8, 16 TB/s (Section 4.3) |

Units: SRAM capacities in binary units (1 MiB = $2^{20}$ B); bandwidths in decimal units (1 TB/s = $10^{12}$ B/s).

---

## 4. Baseline accelerator

### 4.1 Choice

**PROPOSED:** an abstract single-chip accelerator with H100-SXM compute and on-chip memory, and HBM capacity raised to 192 GB so that Llama-3-70B at BF16 fits on one chip. The real H100 (80 GB) cannot hold 70B BF16 weights (141 GB), so it is used only for **validation with Llama-3-8B**.

Alternatives considered: FP8 weights on an 80 GB H100 (leaves ~10 GB for KV, too little for long context); multi-chip tensor parallelism (needs a communication model, which is not modelled; Section 4.6 of `results.md` evaluates n chips with ideal scaling as an upper bound).

### 4.2 Parameters

| Symbol | Meaning | Baseline value | Source |
|---|---|---|---|
| $P_{\max}$ | Peak dense BF16 compute | 989 TFLOP/s | NVIDIA H100 datasheet [H1] |
| $BW_{\text{HBM}}$ | HBM bandwidth | 3.35 TB/s (5 active HBM3 stacks, ≈0.67 TB/s each) | NVIDIA H100 datasheet [H1] |
| $Cap_{\text{HBM}}$ | HBM capacity | 192 GB | PROPOSED (abstract) |
| $S_{\text{SRAM,base}}$ | On-chip SRAM (L2) | 50 MB enabled (60 MB on full die) | [H1]; Chips and Cheese [H2] |
| $BW_{\text{SRAM}}$ | On-chip SRAM bandwidth | 5.5 TB/s nominal (Section 4.3) | Chips and Cheese [H2] |
| $\eta$ | Achieved fraction of the roofline bound | **TODO** (calibrate in validation) | Chen 2026; SLIM |
| $A_{\text{base}}$ | Die area | 814 mm² | [H2] |
| $A_{\text{reticle}}$ | Reticle limit | 858 mm² (26 mm × 33 mm) | MemExplorer, Section II-A |
| — | Process | TSMC 4N (5 nm class) | [H2] |
| $P_{\text{TDP}}$ | Board power | 700 W | [H1] |
| — | Ridge point $P_{\max}/BW_{\text{HBM}}$ | ≈ 295 FLOP/B | Derived |

### 4.3 SRAM bandwidth

Measured H100 L2 bandwidth is close to HBM bandwidth:

| Measurement | Value | Source |
|---|---|---|
| H100 PCIe, L2 read, near partition | > 5.5 TB/s | Chips and Cheese [H2] |
| H100 PCIe, L2 read, whole 50 MB (both partitions) | 3.8 TB/s | Chips and Cheese [H2] |
| H800 PCIe, L2 throughput / global-memory throughput | 4.23× | Luo et al. 2024, Table V [H3] |
| Dedicated SRAM die (256 MB) | 4 TB/s | MemExplorer, Table II |
| 3D-stacked SRAM layer (1 GB) | 8 TB/s | MemExplorer, Table II |

With the H100's own L2, $BW_{\text{SRAM}}/BW_{\text{HBM}}$ is only 1.1–1.6, so moving KV into that L2 can at most remove 10–40% of the KV term's time. Because this ratio caps the SRAM intervention's benefit, $BW_{\text{SRAM}}$ is a sweep parameter (Section 3): 3.8 and 5.5 TB/s (measured H100 L2), 8 TB/s (3D-stacked, MemExplorer), and 16 TB/s (**ASSUMPTION**, an optimistic bound). The nominal value is 5.5 TB/s.

### 4.4 Where the added SRAM goes (important)

The H100 die (814 mm²) is already 44 mm² below the reticle limit (858 mm²). At 0.36 mm²/MB (Section 7.1), that headroom holds only about 120 MB of extra planar SRAM, so most of the 32 MiB–1 GiB sweep cannot be added to the same die.

**PROPOSED:** model added SRAM as a 3D-stacked memory die bonded on the compute die, as MemExplorer, LLMET (M3D), and Lee et al. 2025 do for GB-scale on-chip memory. Its area is counted as added silicon in the cost metric, but it is not subject to the reticle limit. Planar on-die SRAM up to the reticle headroom is reported as a separate, feasibility-limited case.

**Note on the baseline SRAM:** not all of the 50 MB L2 is available to KV cache. **PROPOSED:** reserve 25% (12.5 MB, **ASSUMPTION**) for activations and other data, so the baseline offers 37.5 MB to KV and $S_{\text{SRAM}}$ in Section 3 is the KV-available capacity.

---

## 5. KV precision and quantization overhead

Group-wise quantization (as in KIVI) stores a scale and a zero-point per group of $G$ elements. With 16-bit metadata, effective bits per element are

$$b_{\text{eff}} = b + \frac{32}{G}.$$

KIVI uses $G = 32$ and a full-precision residual window of $R = 128$ tokens per request for keys and values (Liu et al., 2024, Section 4.1). We apply the same $G$ to all integer formats (**ASSUMPTION** for INT8, which KIVI does not evaluate).

| KV format | Stored bits $b$ | Group size $G$ | $b_{\text{eff}}$ | Dequant ops per element | Source |
|---|---|---|---|---|---|
| BF16 | 16 | — | 16 | 0 | — |
| INT8 | 8 | 32 | 9 | 2 | ASSUMPTION (same scheme as KIVI) |
| INT4 | 4 | 32 | 5 | 2 | KIVI (4-bit variant) |
| INT2 (KIVI) | 2 | 32 | 3 | 2 | KIVI |

Dequantization reconstructs $x = q \cdot s + z$: one multiply and one add per element (bit unpacking is not counted separately; **ASSUMPTION**).

KV footprint per request at reduced precision is therefore

$$S_{KV,\text{req}} = 2 L H_{KV} D_h \left[ (C - R)\,\frac{b_{\text{eff}}}{8} + R \cdot 2 \right] \text{ bytes, for } C > R.$$

Dequantization hardware area: Titanus's dequantization unit, 16 lanes in 14 nm, is 0.0042 mm² (0.005% of the chip) and its quantize, dequantize, and pruning modules together are 1.42% of area (Chen and Yang, 2025, Table 2). HiKV's added logic is 8.64% of a 2.06 mm² accelerator in 16 nm, about 0.18 mm² (Fang et al., 2026). Sizing for the H100 case is in Section 7.3.

---

## 6. Sparsity

Sparsity reduces KV **traffic** but does **not** reduce KV **footprint** (Quest; OasisKV), so it changes $M_{KV}$ but not $\alpha$.

Quest loads the per-page minimum and maximum key vectors for criticality estimation, then the Top-$K$ pages. With page size $S_p$ and token budget $K_{\text{tok}}$, the fraction of the KV cache read is (Tang et al., 2024, Section 3.4)

$$\rho = \frac{1}{S_p} + \frac{K_{\text{tok}}}{C}, \qquad \rho \le 1.$$

| Setting | Value | Source |
|---|---|---|
| Page size $S_p$ | 16 tokens | Quest |
| Token budget $K_{\text{tok}}$ | 1024, 2048, 4096 | Quest: accuracy near the full cache at 1K on most LongBench tasks; 2048 used for the 7.03× speed result at 32K; 4096 (≈1/8 of context) for perplexity |
| Dense layers | First 2 layers kept dense | Quest (low sparsity in early layers) |

Example: at $C = 32\text{K}$, $K_{\text{tok}} = 4096$: $\rho = 0.0625 + 0.125 = 0.19$. The $1/S_p$ term sets a floor of 6.25% of the cache read regardless of context.

---

## 7. Cost parameters

### 7.1 Memory and compute energy and area

| Symbol | Meaning | Nominal | Low | High | Source |
|---|---|---|---|---|---|
| $a_{\text{SRAM}}$ | SRAM area per MB | 0.36 mm²/MB | 0.25 | 1.0 | Nominal: PRESERVE (7 nm L2, Table of DSE parameters), used without node scaling. Low: **ASSUMPTION** (~30% 7→5 nm SRAM shrink). High: LLMET Fig. 4, 2D 1 GB L2 on A100 adds ~1,000 mm² including H-tree routing (read from chart) |
| $e_{\text{SRAM}}(S)$ | SRAM read energy per bit, by capacity | 3 nm: 0.917 pJ/bit at 128 MB, 2.42 pJ/bit at 1 GB; log-interpolated between | 0.1 pJ/bit | 2.78 pJ/bit | LLMET Table 2 (3 nm and 7 nm planar SRAM); low: MemExplorer Table II (SRAM die, experiment) |
| $p_{\text{leak}}$ | SRAM background (leakage) power | 30 W/GB | 10 W/GB | 50 W/GB | MemExplorer Table II (10k–50k mW/GB); nominal is the midpoint |
| $e_{\text{HBM}}$ | HBM read energy per bit | 3.9 pJ/bit | 3.0 pJ/bit | 5.74 pJ/bit | Nominal: HiKV system setup (an HBM2 value, Section V; it matches O'Connor et al.'s 3.97 pJ/bit for HBM2, see `docs/phase3-technologies.md`); low: MemExplorer HBM3E (experiment); high: LLMET Table 2 HBM3E including I/O |
| $p_{\text{bg,HBM}}$ | HBM background power | 75 mW/GB | 50 | 100 | MemExplorer Table II |
| $a_{\text{stack}}$ | HBM PHY + controller area per 1024-bit stack interface | 16.2 mm² | — | — | LLMCompass Table II (7 nm: PHY 10.45 mm², controller 5.74 mm²; PHY does not scale with node) |
| $L_{\text{PHY}}$ | Die-edge length per HBM stack | ~11 mm (HBM3E) | — | ~15 mm (HBM4) | MemExplorer Table II |
| $e_{\text{op}}$ | Energy per BF16 FLOP | 0.71 pJ/FLOP | 0.2 | 0.71 | Upper bound from H100 TDP / peak (700 W ÷ 989 TFLOP/s), which includes all chip power. Low: **ASSUMPTION** |
| $e_{\text{deq}}$ | Energy per dequantization op | $= e_{\text{op}}$ | — | — | **ASSUMPTION** |

**Sensitivity of $e_{\text{op}}$ is low for decode.** Llama-3-70B at $B = 1$ performs about 141 GFLOP per step (≈0.1 J at 0.71 pJ/FLOP) but reads about 141 GB of weights from HBM (≈4.4 J at 3.9 pJ/bit). Compute is about 2% of step energy, so a rough $e_{\text{op}}$ is acceptable.

**SRAM energy advantage shrinks with capacity.** Planar SRAM at 1 GB (2.4–2.8 pJ/bit) approaches HBM3E (3.0 pJ/bit device energy). Large planar SRAM therefore saves time (if $BW_{\text{SRAM}} > BW_{\text{HBM}}$) but little energy per byte. M3D gain-cell memory keeps 1 GB at 0.77–1.08 pJ/bit (LLMET Table 2) and is a sensitivity case.

### 7.2 How HBM bandwidth is increased

The number of HBM stacks is bounded by die-edge length (MemExplorer, Eq. 1): at most about 2 × 33 mm of edge is available for memory, and each HBM3E stack needs ~11 mm plus margin, so a reticle-sized die supports about **6 stacks**. The H100 has 5 active stacks.

**PROPOSED (revises v0.1, which proposed adding stacks without limit):** bandwidth is increased by (a) enabling a 6th stack, then (b) moving to a faster HBM generation at 6 stacks.

| $BW_{\text{HBM}}$ | Realization | Added area vs. baseline | $e_{\text{HBM}}$ |
|---|---|---|---|
| 1.5 TB/s | ~2–3 HBM3 stacks (reference point below baseline) | negative (−2 to −3 $a_{\text{stack}}$) | HBM3 nominal |
| 2.5 TB/s | ~4 HBM3 stacks | −1 $a_{\text{stack}}$ | HBM3 nominal |
| 3.35 TB/s | 5 HBM3 stacks (baseline) | 0 | 3.9 pJ/bit |
| 4.8 TB/s | 5 HBM3E-class stacks (~1 TB/s each) | 0 | 3.0 pJ/bit |
| 6.0 TB/s | 6 HBM3E stacks | +1 $a_{\text{stack}}$ = 16.2 mm² | 3.0 pJ/bit |

HBM4 (2 TB/s per stack, 2.2 pJ/bit, ~15 mm edge; MemExplorer Table II) is outside the first sweep and enters the extended grid (Section 4.6 of `results.md`), which holds every generation (HBM3 at 0.67 TB/s per stack, HBM3E at 1 TB/s, HBM4 at 2 TB/s) with 1 to 6 stacks; the first sweep keeps the realizations of the table above. Because faster generations also lower energy per bit, the HBM intervention costs little area; its real cost is monetary, which is outside this study. This should be stated as a limitation.

### 7.3 Dequantization hardware sizing

To dequantize KV at full HBM rate, the units must produce up to $BW_{\text{HBM}} \cdot 8 / b_{\text{eff}}$ elements/s: at 6 TB/s and $b_{\text{eff}} = 3$, 16 × 10¹² elements/s. At 1.5 GHz (**ASSUMPTION**) that needs ~10,700 lanes, about 670 copies of Titanus's 16-lane DQU, i.e. **≈2.8 mm²** at 14 nm before node scaling. **Nominal $\Delta A_{\text{dequant}} = 3$ mm²**, range 1–10 mm² (**ASSUMPTION**, derived from Titanus). This is small compared with SRAM, which is the expected result and is consistent with HiKV and Titanus.

---

## 8. Model outputs and metrics

Per-step quantities follow the review: dense FLOPs $2BN_{\text{params}}$; attention FLOPs $4BLDC$; dequantization operations $N_{\text{deq}}$ (2 per KV element read, Section 5); weight traffic $M_w$; KV footprint $S_{KV}$ (Section 5); KV traffic $M_{KV} = \rho S_{KV}$; resident fraction $\alpha = \min(1, S_{\text{SRAM}}/S_{KV})$; step time $T$ from the hierarchical roofline (summed bound, with the overlapped bound reported alongside), scaled by the efficiency factor $\eta$.

### 8.1 Diagnostic

$$AI_{\text{HBM}} = \frac{\text{FLOPs}}{M_w + (1-\alpha)M_{KV}}$$

Arithmetic intensity relative to HBM bytes. It is plotted on the roofline to show where each design point operates, and answers the problem statement's wording. It is **not** used to rank interventions: increasing HBM bandwidth raises the bandwidth ceiling without changing $AI_{\text{HBM}}$, so an AI-based ranking would score that intervention as zero.

### 8.2 Primary quantities

| Quantity | Definition |
|---|---|
| Throughput | $\Theta = B / T$ tokens/s |
| Step latency | $T$ (time per output token per request) |
| Energy per token | $E_{\text{tok}} = \dfrac{\text{FLOPs}\,e_{\text{op}} + N_{\text{deq}}\,e_{\text{deq}} + 8\alpha M_{KV}\,e_{\text{SRAM}} + 8(M_w + (1-\alpha)M_{KV})\,e_{\text{HBM}} + (P_{\text{leak}} + P_{\text{bg,HBM}})\,T}{B}$ (memory energies per bit, hence the factor 8) |
| Added area | $\Delta A = \Delta A_{\text{SRAM}} + \Delta A_{\text{HBM}} + \Delta A_{\text{dequant}}$ |

### 8.3 Comparison method

1. **Iso-area comparison (primary).** For added-area budgets $\Delta A \in$ {50, 100, 200, 400} mm² (**PROPOSED**, revised from v0.1's 25/50/100 so that the budgets can reach the top of the SRAM sweep: 1 GiB at 0.36 mm²/MB ≈ 369 mm²), find the configuration of each intervention, and of combinations, that maximizes $\Theta$ within the budget at each $(C, B)$. Report $E_{\text{tok}}$ beside it. The winning intervention per $(C, B)$ cell forms the regime map (gap G3).
2. **Marginal efficiency (secondary).** For each step along one intervention axis, report $\Delta\Theta/\Delta A$ and $\Delta E_{\text{tok}}$. This shows where each intervention saturates, e.g. SRAM once $\alpha$ is small.
3. **Pareto fronts.** $\Theta$ against $A$ and $\Theta$ against $E_{\text{tok}}$, per regime.

Iso-area comparison is preferred over a ratio such as $\Delta\Theta/\Delta A$ as the primary metric because compression and faster HBM generations add almost no area, which makes the ratio unbounded.

---

## 9. Feasibility constraints

A design point is discarded, not scored, if any of these fails:

1. **HBM capacity:** $M_w + S_{KV} \le Cap_{\text{HBM}}$. Example: 70B at BF16 with 192 GB leaves ~51 GB for KV, i.e. about 155K tokens in total across the batch at BF16.
2. **Die area:** planar additions must satisfy $A_{\text{base}} + \Delta A_{\text{SRAM,planar}} + \Delta A_{\text{dequant}} + \Delta A_{\text{HBM}} \le 858$ mm². 3D-stacked SRAM (Section 4.4) is exempt but its area is still counted in $\Delta A$.
3. **HBM stacks:** at most 6 (Section 7.2).
4. **Precision:** only KV precisions with published acceptable accuracy for the model and context range are allowed. KIVI reports at most ~2% accuracy drop at 2 bits on Llama and Mistral (LM-Eval tasks).

---

## 10. Assumptions and limitations

1. Model accuracy loss from quantization and sparsity is not modeled; it is handled only through constraint 9.4.
2. Uniform KV access is assumed; real attention may reuse recent tokens more, which would favor SRAM.
3. Idealized roofline bounds are scaled by a single calibrated factor $\eta$; launch overhead and kernel effects are not modeled separately (cf. Chen 2026).
4. Static power other than SRAM leakage and HBM background power is excluded from $E_{\text{tok}}$.
5. Results for the abstract 192 GB baseline are not directly comparable with measured H100 results; validation uses Llama-3-8B on the real H100 configuration.
6. Monetary cost (HBM price, 3D-stacking cost, yield) is not modeled, so the HBM intervention looks cheaper in area than it is in money.
7. Cost parameters come from different nodes (3 nm, 7 nm, 14 nm, 16 nm) and are not rescaled to 4N except where stated; the low/high ranges are intended to cover this.

---

## 11. Open decisions

| # | Decision | Proposed | Changed in v0.2 |
|---|---|---|---|
| D1 | Baseline for Llama-3-70B | Abstract chip, 192 GB HBM | — |
| D2 | SRAM reserved for non-KV data | 25% of baseline L2 | Filled |
| D3 | $BW_{\text{SRAM}}$ sensitivity values | 3.8, 5.5, 8, 16 TB/s | Was a ratio {2, 4, 8}; replaced by measured and published values |
| D4 | How HBM bandwidth is increased | 6th stack, then faster generation (Section 7.2) | Was "add stacks"; stack count is limited to ~6 |
| D5 | Iso-area budgets | 50 / 100 / 200 / 400 mm² | Was 25 / 50 / 100 |
| D6 | Sparsity model | Quest formula, $K_{\text{tok}} \in$ {1024, 2048, 4096} | Filled |
| D7 | Static power in $E_{\text{tok}}$ | SRAM leakage + HBM background | Added HBM background |
| D8 | Where added SRAM goes | 3D-stacked die; planar only up to reticle headroom | **New** |

---

## 12. Remaining TODO

1. Calibrate $\eta$ during validation (Chen 2026; SLIM; FlashDecoding++).
2. Confirm the H100 figures against NVIDIA's own datasheet PDF (the values above are consistent across secondary sources).
3. Replace the **ASSUMPTION** values if better sources are found: $a_{\text{SRAM}}$ low end, $e_{\text{op}}$ low end, $e_{\text{deq}}$, dequantization clock and area, INT8 group size, 25% L2 reservation.

---

## Sources

Papers (all in `slr/papers/` on branch `slr/setup`): MemExplorer (Wu et al., 2026), Table II and Section II-A; LLMET (Lee et al., 2026), Table 2 and Fig. 4; LLMCompass (Zhang et al., 2024), Table II; PRESERVE (Yüzügüler et al., 2025), DSE parameter table; KIVI (Liu et al., 2024), Section 4.1 and Table 3; Quest (Tang et al., 2024), Sections 3.4 and 4; Titanus (Chen and Yang, 2025), Table 2; HiKV (Fang et al., 2026), Sections IV-A and IV-B.

Hardware references:

- [H1] NVIDIA H100 Tensor Core GPU datasheet (figures cross-checked via spec aggregators, e.g. [flopper.io H100 SXM5 spec sheet](https://flopper.io/gpu/nvidia-h100-sxm5-80gb/spec-sheet)).
- [H2] Chips and Cheese, ["Nvidia's H100: Funny L2, and Tons of Bandwidth"](https://chipsandcheese.com/p/nvidias-h100-funny-l2-and-tons-of-bandwidth) (H100 PCIe measurements; die area, process, L2 size).
- [H3] Luo, W., et al. (2024). Benchmarking and Dissecting the Nvidia Hopper GPU Architecture. [arXiv:2402.13499](https://arxiv.org/abs/2402.13499), Table V.
