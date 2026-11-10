# Baseline System, Workload, and Metric Specification

Status: **Draft v0.1** (2026-10-29). Values marked **TODO** must be filled from a cited source before the model is run. Values marked **PROPOSED** are team decisions awaiting agreement.

This document fixes every input of the analytical model and defines how design points are compared. The model equations are those of the literature review (`submission-1-lit-survey/`, Section 7); this document does not change them, it supplies their parameters.

---

## 1. Scope

- **Phase:** autoregressive decode only. Prefill is excluded except where needed to explain a result.
- **System:** a single accelerator chip with one on-chip SRAM tier and one off-chip HBM tier.
- **Interventions studied:** (i) on-chip SRAM capacity available to the KV cache, (ii) HBM bandwidth, (iii) KV-cache precision and sparsity.
- **Out of scope:** multi-chip parallelism, interconnect, prefill, mixture-of-experts models, cycle-level effects.

---

## 2. Workload

### 2.1 Models

Source: each model's `config.json` on Hugging Face (**TODO:** add exact URLs and access date).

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

\*Before quantization metadata (Section 5).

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
| Sparsity retained fraction $\rho$ | 1 (dense), plus the values in Section 6 |
| SRAM for KV, $S_{\text{SRAM}}$ | 32, 64, 128, 256, 512, 1024 MiB |
| HBM bandwidth $BW_{\text{HBM}}$ | 1.5, 2.5, 3.35, 4.8, 6.0 TB/s |

Units: SRAM capacities in binary units (1 MiB = $2^{20}$ B); bandwidths in decimal units (1 TB/s = $10^{12}$ B/s).

---

## 4. Baseline accelerator

### 4.1 Choice

**PROPOSED:** an abstract single-chip accelerator with H100-SXM compute and on-chip memory, and HBM capacity raised to 192 GB so that Llama-3-70B at BF16 fits on one chip. The real H100 (80 GB) cannot hold 70B BF16 weights (141 GB), so it is used only for **validation with Llama-3-8B**.

Alternatives considered: FP8 weights on an 80 GB H100 (leaves ~10 GB for KV, too little for long context); multi-chip tensor parallelism (adds interconnect, out of scope).

### 4.2 Parameters

| Symbol | Meaning | Baseline value | Source |
|---|---|---|---|
| $P_{\max}$ | Peak dense BF16 compute | 989 TFLOP/s | NVIDIA H100 datasheet (**TODO:** cite) |
| $BW_{\text{HBM}}$ | HBM bandwidth | 3.35 TB/s | NVIDIA H100 datasheet |
| $Cap_{\text{HBM}}$ | HBM capacity | 192 GB | PROPOSED (abstract) |
| $S_{\text{SRAM,base}}$ | On-chip SRAM (L2) | 50 MB | NVIDIA H100 datasheet |
| $BW_{\text{SRAM}}$ | On-chip SRAM bandwidth | **TODO** | Hopper microbenchmark study |
| $\eta$ | Achieved fraction of the roofline bound | **TODO** (calibrate) | Chen 2026; SLIM |
| $A_{\text{base}}$ | Die area | 814 mm² | Public H100 die figure (**TODO:** cite) |
| — | Process | TSMC 4N (5 nm class) | Public |
| $P_{\text{TDP}}$ | Board power | 700 W | NVIDIA H100 datasheet |
| — | Ridge point $P_{\max}/BW_{\text{HBM}}$ | ≈ 295 FLOP/B | Derived |

**Note on $BW_{\text{SRAM}}$:** the ratio $BW_{\text{SRAM}}/BW_{\text{HBM}}$ caps the speedup any amount of SRAM can give the KV term. It is therefore also swept as a sensitivity parameter: ratio ∈ {2, 4, 8} (**PROPOSED**).

**Note on the baseline SRAM:** not all of the 50 MB L2 is available to KV cache. **PROPOSED:** reserve a fixed share for activations and other data (**TODO:** value), so $S_{\text{SRAM}}$ in Section 3 is the KV-available capacity.

---

## 5. KV precision and quantization overhead

Group-wise quantization (as in KIVI) stores a scale and a zero-point per group of $G$ elements. With 16-bit metadata, effective bits per element are

$$b_{\text{eff}} = b + \frac{32}{G}.$$

| KV format | Stored bits $b$ | Group size $G$ | $b_{\text{eff}}$ | Dequant ops per element | Reference |
|---|---|---|---|---|---|
| BF16 | 16 | — | 16 | 0 | — |
| INT8 | 8 | **TODO** | **TODO** | **TODO** (~2–3) | **TODO** |
| INT4 | 4 | **TODO** | **TODO** | **TODO** (~2–3) | **TODO** |
| INT2 (KIVI-style) | 2 | **TODO** (KIVI default) | **TODO** | **TODO** (~2–3) | Liu et al., 2024 |

Additional items:

- **Full-precision residual window.** KIVI keeps the most recent tokens in full precision. **TODO:** record the window size and include it in the footprint.
- **Dequantization operations** are added to the FLOP count in the compute term of the roofline.
- **Dequantization hardware area** $\Delta A_{\text{dequant}}$: **TODO**, bounded by HiKV (~8% of accelerator area) and Titanus (1.42%). State which accelerator the percentage applies to.

---

## 6. Sparsity

Sparsity reduces KV **traffic** by the retained fraction $\rho$ but does **not** reduce KV **footprint** (Quest; OasisKV), so it changes $M_{KV}$ but not $\alpha$.

| Setting | $\rho$ | Basis |
|---|---|---|
| Dense | 1 | — |
| Quest-style Top-K | **TODO** (e.g. fixed token budget $K$, so $\rho = K/C$) | Tang et al., 2024 |

**PROPOSED:** model sparsity as a fixed token budget $K$ (e.g. 4,096 tokens, **TODO** from Quest's evaluated budgets) plus the metadata read cost Quest reports, rather than a fixed fraction.

---

## 7. Cost parameters

Every value needs a citation and a low/high range for sensitivity analysis.

| Symbol | Meaning | Nominal | Low | High | Source |
|---|---|---|---|---|---|
| $a_{\text{SRAM}}$ | SRAM area per MiB at 5 nm class, including periphery | **TODO** | **TODO** | **TODO** | LLMET / MemExplorer / TSMC publications |
| $e_{\text{SRAM}}(S)$ | SRAM read energy per byte as a function of capacity | **TODO** | **TODO** | **TODO** | Atmer et al., 2025 (OpenRAM); LLMET |
| $p_{\text{leak}}$ | SRAM leakage power per MiB | **TODO** | **TODO** | **TODO** | Atmer et al., 2025 |
| $e_{\text{HBM}}$ | HBM3 transfer energy per bit (commonly quoted ~3–4 pJ/bit; verify) | **TODO** | **TODO** | **TODO** | MemExplorer; vendor data |
| $a_{\text{PHY}}$ | HBM PHY and controller area per stack | **TODO** | **TODO** | **TODO** | MemExplorer; LLMCompass |
| $BW_{\text{stack}}$ | Bandwidth per HBM stack | **TODO** | — | — | JEDEC HBM3 / vendor data |
| $e_{\text{op}}$ | Energy per BF16 operation | **TODO** | **TODO** | **TODO** | LLMET / MemExplorer device models |
| $e_{\text{deq}}$ | Energy per dequantization operation | **TODO** | **TODO** | **TODO** | HiKV / Titanus |

**PROPOSED: how HBM bandwidth is increased.** Bandwidth is increased by adding HBM stacks, so the cost is $\Delta A_{\text{HBM}} = n_{\text{added}} \cdot a_{\text{PHY}}$, with $n_{\text{added}} = \lceil \Delta BW_{\text{HBM}} / BW_{\text{stack}} \rceil$. A second case, faster pins at constant stack count (no added area, higher $e_{\text{HBM}}$), is reported as a sensitivity case.

---

## 8. Model outputs and metrics

Per-step quantities follow the review: dense FLOPs $2BN_{\text{params}}$; attention FLOPs $4BLDC$; weight traffic $M_w$; KV footprint $S_{KV}$; KV traffic $M_{KV} = \rho S_{KV}$; resident fraction $\alpha = \min(1, S_{\text{SRAM}}/S_{KV})$; step time $T$ from the hierarchical roofline (summed bound, with the overlapped bound reported alongside), scaled by the efficiency factor $\eta$.

### 8.1 Diagnostic

$$AI_{\text{HBM}} = \frac{\text{FLOPs}}{M_w + (1-\alpha)M_{KV}}$$

Arithmetic intensity relative to HBM bytes. It is plotted on the roofline to show where each design point operates, and answers the problem statement's wording. It is **not** used to rank interventions: increasing HBM bandwidth raises the bandwidth ceiling without changing $AI_{\text{HBM}}$, so an AI-based ranking would score that intervention as zero.

### 8.2 Primary quantities

| Quantity | Definition |
|---|---|
| Throughput | $\Theta = B / T$ tokens/s |
| Step latency | $T$ (time per output token per request) |
| Energy per token | $E_{\text{tok}} = \dfrac{\text{FLOPs}\,e_{\text{op}} + N_{\text{deq}}\,e_{\text{deq}} + \alpha M_{KV}\,e_{\text{SRAM}} + (M_w + (1-\alpha)M_{KV})\,e_{\text{HBM}} + P_{\text{leak}}\,T}{B}$ |
| Added area | $\Delta A = \Delta A_{\text{SRAM}} + \Delta A_{\text{HBM}} + \Delta A_{\text{dequant}}$ |

### 8.3 Comparison method

1. **Iso-area comparison (primary).** For added-area budgets $\Delta A \in$ {25, 50, 100} mm² (**PROPOSED**), find the configuration of each intervention, and of combinations, that maximizes $\Theta$ within the budget at each $(C, B)$. Report $E_{\text{tok}}$ beside it. The winning intervention per $(C, B)$ cell forms the regime map (gap G3).
2. **Marginal efficiency (secondary).** For each step along one intervention axis, report $\Delta\Theta/\Delta A$ and $\Delta E_{\text{tok}}$. This shows where each intervention saturates, e.g. SRAM once $\alpha$ is small.
3. **Pareto fronts.** $\Theta$ against $A$ and $\Theta$ against $E_{\text{tok}}$, per regime.

Iso-area comparison is preferred over a ratio such as $\Delta\Theta/\Delta A$ as the primary metric because compression adds almost no area, which makes the ratio unbounded.

---

## 9. Feasibility constraints

A design point is discarded, not scored, if any of these fails:

1. **HBM capacity:** $M_w + S_{KV} \le Cap_{\text{HBM}}$. Example: 70B at BF16 with 192 GB leaves ~51 GB for KV, i.e. about 155K tokens in total across the batch at BF16.
2. **Die area:** $A_{\text{base}} + \Delta A_{\text{SRAM}} + \Delta A_{\text{dequant}} \le$ reticle limit (~858 mm², **TODO:** cite).
3. **Precision:** only KV precisions with published acceptable accuracy for the model and context range are allowed.

---

## 10. Assumptions and limitations

1. Model accuracy loss from quantization and sparsity is not modeled; it is handled only through constraint 9.3.
2. Uniform KV access is assumed; real attention may reuse recent tokens more, which would favor SRAM.
3. Idealized roofline bounds are scaled by a single calibrated factor $\eta$; launch overhead and kernel effects are not modeled separately (cf. Chen 2026).
4. Static power other than SRAM leakage is excluded from $E_{\text{tok}}$ (**PROPOSED**).
5. Results for the abstract 192 GB baseline are not directly comparable with measured H100 results; validation uses Llama-3-8B on the real H100 configuration.

---

## 11. Open decisions

| # | Decision | Proposed | Owner |
|---|---|---|---|
| D1 | Baseline for Llama-3-70B | Abstract chip, 192 GB HBM | Team |
| D2 | SRAM reserved for non-KV data | **TODO** | Team |
| D3 | $BW_{\text{SRAM}}/BW_{\text{HBM}}$ sensitivity values | {2, 4, 8} | Team |
| D4 | How HBM bandwidth is bought | Added stacks; faster pins as sensitivity | Team |
| D5 | Iso-area budgets | 25 / 50 / 100 mm² | Team |
| D6 | Sparsity model | Fixed token budget $K$ | Team |
| D7 | Static power in $E_{\text{tok}}$ | SRAM leakage only | Team |
