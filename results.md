# Results

Running record of model checks and design-space results. Update this file when new results come in; keep older sections and note what changed in the log at the end.

Last updated: 2026-11-17 (sweep extension).

All numbers use the nominal parameters in [`docs/baseline_spec.md`](docs/baseline_spec.md), an efficiency factor $\eta = 1$ (ideal hardware, not yet calibrated), and the assumption that every KV token is equally likely to be read. They are model predictions, not measurements.

## How to reproduce

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest                          # 231 tests
python -m kvroofline.dse        # extended sweep (Section 4.6); writes results/sweep.csv and results/best_by_budget.csv
python -m kvroofline.dse --grid original   # the grid of Sections 4.1 to 4.5 (HBM bandwidth to 6 TB/s, one chip)
python -m kvroofline.dse.sensitivity   # writes results/sensitivity.csv
python -m kvroofline.dse.attention_report   # prints the tables of Section 4.5
```

`results/` is not committed. The original sweep takes about 5 seconds, the extended sweep about 8 seconds and the sensitivity analysis about 40 seconds. The sensitivity analysis uses the original grid.

---

## 1. Tests

231 tests, all passing.

| File | Tests | What they check |
|---|---|---|
| `tests/test_model_and_formats.py` | 15 | KV bytes per token (128 KiB for 8B, 320 KiB for 70B); KV footprint against the spec table (e.g. 70B at 128K = 40 GiB); effective bits with KIVI metadata (INT8 = 9, INT4 = 5, INT2 = 3); full-precision residual window; Quest read fraction |
| `tests/test_analytical_decode.py` | 21 | Singh (2026) Table 4 crossovers (10 values) and Eq. 13 capacity limits; FLOP counts; batch-1 arithmetic intensity ≈ 1; dequantization operation counts; sparsity cuts traffic but not footprint |
| `tests/test_hierarchical_roofline.py` | 53 | With no SRAM the two-tier model equals the flat roofline; hand-computed worked examples; SRAM-resident fraction falls with context and rises with lower precision; overlapped bound ≤ summed bound; efficiency scaling; HBM feasibility; limiting resource; attention mixes; with n chips every resource scales by n, a two-chip step equals one chip with halved bytes and FLOPs, and the smallest power-of-two chip count that fits is chosen |
| `tests/test_cost.py` | 36 | HBM generation and stack choice per bandwidth; 1 GiB SRAM ≈ 369 mm²; reticle check for planar SRAM; SRAM energy through the LLMET reference points; compute ≈ 2% of decode energy at batch 1; each energy term moves in the expected direction; energy terms sum to the total, and only the weight and static terms fall with batch; dominant term in three regimes; with n chips only the static terms scale, and area stays per chip |
| `tests/test_attention.py` | 59 | Attention masses sum to 1 and match explicitly constructed weights; uniform shape gives top-k mass k/C and N_eff = C; hand-checked top-k, N_eff and sparse SRAM hit values; missed mass falls with budget and with concentration; the alpha threshold for a target missed mass reproduces the target, falls with budget, rises with context and falls with the sink and recent-window shares; the SRAM-gain threshold reproduces its target and the gain rises with alpha; dense SRAM hits equal capacity over footprint; `evaluate` without an attention shape is unchanged; quantization noise scaling; report tables |
| `tests/test_dse.py` | 30 | Grid size; baseline row matches a direct evaluation; intervention labels; selection respects budget and feasibility; selection by energy picks the lowest energy per token; Pareto front is non-dominated; infeasible workloads; CSV output; sensitivity comparison; HBM generation and stack count at 6 to 12 TB/s through the sweep; peak-compute axis; selection ignores designs that need more than one chip |
| `tests/test_compression_range.py` | 17 | Sweep descriptors (effective bits, read fraction); published-range labels for quantization, sparse reads, their combination, context and model family; a looser score-kept threshold never removes coverage; evidence points are well formed |

---

## 2. Model validation against Singh (2026)

With the SRAM tier removed, the model reproduces the published analytical results. Singh uses a nominal 70B parameters for Llama-3-70B; the comparison uses the same value.

**KV–weight traffic crossover** (context length, in tokens, above which KV traffic exceeds weight traffic; BF16):

| Model | B=1 | B=8 | B=32 | B=128 | B=256 |
|---|---|---|---|---|---|
| Llama-3-8B, ours | 122,528 | 15,316 | 3,829 | 957 | 479 |
| Llama-3-8B, Singh | 122.5K | 15.3K | 3.8K | 957 | 479 |
| Llama-3-70B, ours | 427,246 | 53,406 | 13,351 | 3,338 | 1,669 |
| Llama-3-70B, Singh | 427.2K | 53.4K | 13.4K | 3.3K | 1.7K |

**HBM capacity limit** (longest context that fits beside the weights, batch 1, BF16):

| Case | Ours | Singh |
|---|---|---|
| Llama-3-8B, 80 GB | 487,823 | 488K |
| Llama-3-70B, 192 GB | 158,691 | 159K |
| Llama-3-70B, 80 GB | does not fit | does not fit |

With the model card's 70.6B parameters (used everywhere else), crossovers are about 1% longer (13,466 at B=32).

**Effect of quantization on the crossover:** 2-bit KIVI moves the Llama-3-70B crossover at B=32 from 13.5K to 71K tokens.

---

## 3. Single-intervention examples

Llama-3-8B, 32K context, batch 16, baseline accelerator (H100-like, 192 GB HBM, 37.5 MiB of L2 for KV).

| Design | Throughput | Speedup | Energy per token | Added area |
|---|---|---|---|---|
| Baseline (BF16) | 632 tok/s | 1.00× | 212 mJ | 0 |
| 2-bit KIVI | 1,839 tok/s | 2.91× | 91 mJ | 3 mm² |
| HBM 6 TB/s (6 HBM3E stacks) | 1,132 tok/s | 1.79× | 164 mJ | 16 mm² |
| +1 GiB SRAM (BF16) | 635 tok/s | 1.005× | 256 mJ | 355 mm² |

Why SRAM barely helps here: the KV cache is 64 GiB, so 1 GiB of SRAM holds 1.6% of it. Its leakage adds 18% to the step energy.

Energy breakdown, Llama-3-70B, 2K context, batch 1: HBM reads 86%, HBM background power 11%, compute 2%, SRAM leakage 1%.

---

## 4. Design-space sweep

**Grid:** 2 models × 8 contexts (2K–256K) × 5 batch sizes (1–256) × 4 KV formats × 4 sparsity settings (dense, Quest 1K/2K/4K) × 7 SRAM sizes (32 MiB–1 GiB) × 5 HBM bandwidths (1.5–6 TB/s) × 4 SRAM bandwidths (3.8–16 TB/s) = **179,200 designs**. Sections 4.1 to 4.5 use this original grid; Section 4.6 extends it.

### 4.1 Regime maps

The intervention class (KV compression, SRAM, or HBM bandwidth, used alone) that gives the highest throughput, with its speedup over the baseline. SRAM bandwidth 5.5 TB/s, area budget 100 mm².

- **KV (needed to fit):** the baseline BF16 KV cache does not fit in 192 GB of HBM; only compression makes the workload run.
- **does not fit:** no design in the grid fits.

**Llama-3-8B**

| Context | B=1 | B=4 | B=16 | B=64 | B=256 |
|---|---|---|---|---|---|
| 2K | HBM (1.8×) | HBM (1.8×) | HBM (1.8×) | KV (1.8×) | KV (3.3×) |
| 4K | HBM (1.8×) | HBM (1.8×) | HBM (1.8×) | KV (2.7×) | KV (5.8×) |
| 8K | HBM (1.8×) | HBM (1.8×) | KV (2.0×) | KV (4.4×) | KV (needed to fit) |
| 16K | HBM (1.8×) | HBM (1.8×) | KV (2.9×) | KV (7.4×) | KV (needed to fit) |
| 32K | HBM (1.8×) | KV (2.0×) | KV (4.7×) | KV (needed to fit) | does not fit |
| 64K | HBM (1.8×) | KV (3.0×) | KV (7.8×) | KV (needed to fit) | does not fit |
| 128K | KV (2.0×) | KV (4.8×) | KV (needed to fit) | does not fit | does not fit |
| 256K | KV (3.0×) | KV (8.0×) | KV (needed to fit) | does not fit | does not fit |

**Llama-3-70B**

| Context | B=1 | B=4 | B=16 | B=64 | B=256 |
|---|---|---|---|---|---|
| 2K | HBM (1.8×) | HBM (1.8×) | HBM (1.8×) | HBM (1.8×) | KV (needed to fit) |
| 4K | HBM (1.8×) | HBM (1.8×) | HBM (1.8×) | KV (needed to fit) | does not fit |
| 8K | HBM (1.8×) | HBM (1.8×) | HBM (1.8×) | KV (needed to fit) | does not fit |
| 16K | HBM (1.8×) | HBM (1.8×) | KV (needed to fit) | does not fit | does not fit |
| 32K | HBM (1.8×) | HBM (1.8×) | KV (needed to fit) | does not fit | does not fit |
| 64K | HBM (1.8×) | KV (needed to fit) | does not fit | does not fit | does not fit |
| 128K | HBM (1.8×) | KV (needed to fit) | does not fit | does not fit | does not fit |
| 256K | KV (needed to fit) | does not fit | does not fit | does not fit | does not fit |

The maps are identical at area budgets of 50, 100, 200, and 400 mm², and at SRAM bandwidths of 3.8, 5.5, 8, and 16 TB/s.

### 4.2 Findings

1. **Three regimes, split at the KV–weight crossover.**
   - *Weight-bound* (short context, small batch): faster HBM wins, 1.8× at 6 TB/s. KV compression gains little because weights dominate traffic.
   - *KV-bandwidth-bound* (above the crossover): KV compression wins, 2–8× for 8B where the baseline fits.
   - *Capacity-bound*: 36 of the 80 workloads do not fit at baseline; compression is the only intervention that makes them run.
   
   The boundary between the first two follows Singh's crossover (8B: compression wins from 128K at B=1, 32K at B=4, 8K at B=16, 2K at B=64).
2. **SRAM never wins** in any workload, scenario, or budget. When the KV cache is small enough to fit in SRAM, weight traffic dominates; when the KV cache dominates, it is far larger than 1 GiB.
3. **Combined best design is almost the same everywhere:** 2-bit KIVI + Quest with a 1K-token budget + 6 TB/s HBM, with SRAM left at baseline. It adds at most 19 mm². This holds in 228 of the 232 selections at SRAM bandwidths of 3.8 and 5.5 TB/s (the other 4 choose 4.8 TB/s HBM). At 8 and 16 TB/s, selection by throughput adds SRAM in 224 of 232 selections, for a gain of at most 2.2% (Section 4.3).
4. **Area budgets never bind.** Compression and HBM upgrades each cost under 20 mm², so every budget selects the same design.
5. **Energy:** compression and faster HBM both lower energy per token (faster HBM generations also have lower energy per bit); extra SRAM raises it through leakage.

### 4.3 Energy per token

**Decomposition.** The energy of one decode step, divided by the batch size $B$, separates into four terms:

$$E_{\text{tok}} = \underbrace{\frac{8 M_w e_{\text{HBM}}}{B}}_{\text{weights}} + \underbrace{\frac{(P_{\text{leak}} + P_{\text{bg,HBM}})\,T}{B}}_{\text{static}} + \underbrace{e_{KV}}_{\text{KV}} + \underbrace{\text{FLOPs}_{\text{tok}}\, e_{\text{op}}}_{\text{compute}}$$

The weight term is shared by all requests in a batch and therefore falls as $1/B$. The KV term (HBM and SRAM reads of the request's own KV cache, plus dequantization) and the compute term are paid by every request and do not change with batch size. The static term is proportional to the step time $T$. The part of $T$ spent reading weights is shared by the batch, but the part spent on KV reads and compute grows with $B$, so the static term falls with batch only until it reaches a floor (for 8B in BF16 at 128K context, it falls from 143.9 mJ at $B = 1$ to 74.7 mJ at $B = 256$). For large $B$, energy per token therefore approaches a floor set by the KV bytes and the FLOPs of one request and the static power spent while they are processed. The sweep rows report the four terms as `e_weights_mj`, `e_kv_mj`, `e_compute_mj` and `e_static_mj`, and the largest of them as `energy_dominant`.

Energy per token in mJ on the baseline accelerator, without compression unless stated:

| Workload | Total | Weights | KV | Compute | Static | Dominant |
|---|---|---|---|---|---|---|
| 8B, 2K, B=1 | 591.2 | 501.1 | 7.3 | 12.2 | 70.7 | weights |
| 8B, 2K, B=256 | 23.9 | 2.0 | 8.4 | 12.2 | 1.4 | compute |
| 8B, 16K, B=16 | 129.4 | 31.3 | 66.9 | 17.5 | 13.6 | KV |
| 8B, 128K, B=4 | 813.0 | 125.3 | 535.7 | 60.2 | 91.8 | KV |
| 8B, 128K, B=4, 2-bit KIVI | 329.7 | 125.3 | 112.8 | 60.2 | 31.4 | weights |
| 70B, 2K, B=64 | 206.3 | 68.8 | 20.9 | 104.1 | 12.5 | compute |

**Findings.**

1. **Three energy regimes.** Weight reads dominate at small batch. KV reads dominate at long context once the batch is large enough to share the weight reads. Compute dominates at short context and large batch, and also at longer contexts once the KV cache is compressed. 2-bit KIVI reduces the KV term by a factor of about 4.7 (535.7 to 112.8 mJ at 8B, 128K), which moves workloads from the KV regime to the weight or compute regime.
2. **The compute term is a floor that memory design cannot lower.** It is about 12 mJ per token for Llama-3-8B and about 104 mJ for Llama-3-70B at 2K context, and it grows with context because attention FLOPs grow with it. The statement in the spec (Section 7.1) that compute is about 2% of decode energy holds at batch 1 only; at batch 256 and 2K context, compute is 51% of the energy for 8B in BF16.
3. **The nominal compute energy is likely too high.** The value of 0.71 pJ/FLOP is H100 TDP divided by peak FLOP/s. TDP covers the whole board, including HBM power, so in compute-dominated workloads the model probably counts part of the HBM energy twice (an inference from the definition of TDP, not a measurement). At the low end of the range, 0.2 pJ/FLOP, the dominant term changes in 144 of 928 selections (Section 4.4). Conclusions about the compute regime therefore depend on this parameter.
4. **Selecting by energy and selecting by throughput choose the same combined design except for SRAM.** At SRAM bandwidths of 3.8 and 5.5 TB/s, the two objectives choose the same combined design in all 464 selections. The cause is that decode is memory-bound: both step time and energy are approximately proportional to the bytes read from HBM, so the design that reads the fewest bytes is best by both measures. At 8 and 16 TB/s they disagree in 448 of 464 selections. Selection by throughput adds 64 MiB to 1 GiB of SRAM for a gain of at most 2.2%, and this raises energy per token by up to 17.7% through SRAM leakage. Selection by energy keeps SRAM at the baseline size in every selection.
5. **Selecting by energy moves 5 workloads in the regime map from HBM to KV.** The workloads are Llama-3-8B at 4K/B=16, 16K/B=4 and 64K/B=1, and Llama-3-70B at 32K/B=4 and 128K/B=1; the change occurs at every area budget and SRAM bandwidth. In these workloads, 6 TB/s HBM gives the larger speedup (1.79×, against 1.30–1.51× for compression), but compression gives the larger energy reduction (energy per token 0.65–0.76× of baseline, against 0.75–0.79× for faster HBM). Faster HBM reads the same bytes; it lowers energy only through the lower energy per bit of the HBM3E generation (3.0 against 3.9 pJ/bit) and the shorter step time. Compression reads fewer bytes. For Llama-3-70B the margin is small (0.75 against 0.76), so these two entries depend on the assumed energy per bit of each HBM generation.

### 4.4 Sensitivity analysis

Each parameter in `SENSITIVITY_RANGES` (`kvroofline/cost/params.py`) was set to its low and its high value, with all other parameters at nominal, and every selection was repeated. There are 928 selections per objective (58 workloads that fit, 4 SRAM-bandwidth scenarios, 4 area budgets). The HBM read energy range of the spec (3.0 to 5.74 pJ/bit around the nominal 3.9 pJ/bit) was added as a scale factor on every HBM generation. The table lists only the variants that change any selection; all others change none.

| Parameter | Value | Objective | Winning class changed | Combined design changed | Dominant energy term changed |
|---|---|---|---|---|---|
| SRAM area | 0.25 mm²/MiB | throughput | 0 | 110 | 0 |
| SRAM area | 1.0 mm²/MiB | throughput | 0 | 319 | 0 |
| Dequantization area | 1 mm² | throughput | 0 | 110 | 0 |
| Dequantization area | 10 mm² | throughput | 0 | 108 | 0 |
| HBM background power | 0.05 W/GiB | energy | 16 | 0 | 0 |
| HBM background power | 0.10 W/GiB | energy | 32 | 0 | 0 |
| HBM read energy | 3.0 pJ/bit | both | 0 | 0 | 16 |
| Compute energy | 0.2 pJ/FLOP | throughput | 0 | 0 | 144 |
| Compute energy | 0.2 pJ/FLOP | energy | 32 | 0 | 144 |

**Findings.**

1. **The combined design chosen by energy does not change under any parameter variant.** The combined design chosen by throughput changes only in the SRAM size it adds at 8 and 16 TB/s, because the area parameters change how much SRAM fits within each budget. The kind of design chosen (compression together with faster HBM) does not change.
2. **The winning single intervention class is robust under throughput.** Under energy it changes in at most 32 of 928 selections, when HBM background power or compute energy is varied. These are workloads in which the best single-class designs have nearly equal energy.
3. **The dominant energy term is the least robust result.** It depends mainly on the compute energy per FLOP (144 of 928 selections change), for the reason given in Section 4.3, finding 3.
4. The SRAM read energy and SRAM leakage ranges change no selection, because SRAM is not selected by the energy objective and adds at most 2.2% under the throughput objective.

### 4.5 Attention concentration (analytical)

This section replaces the uniform-access assumption with a parametric model of how one head distributes attention over the $C$ past tokens (`kvroofline/workload/attention.py`). It contains no measurements. The concentration $\alpha$ and the sink and recent-window shares are unknown inputs, treated here as free parameters. Each result is stated as a condition on them: it holds only if the attention concentration is at least a threshold $\alpha^*$. No value of $\alpha$ or of the shares is claimed to describe any real model. The measured concentration will be added when attention has been measured.

**Model.** The first $n_{\text{sink}}$ tokens share a fixed mass $s_{\text{sink}}$ and the last $n_{\text{recent}}$ tokens share a fixed mass $s_{\text{recent}}$, each uniformly. The remaining $M = C - n_{\text{sink}} - n_{\text{recent}}$ middle tokens share the rest, with the weight of the token of rank $r$ (by weight) given by a power law:

$$a(r) = \left(1 - s_{\text{sink}} - s_{\text{recent}}\right)\frac{r^{-\alpha}}{H_M(\alpha)}, \qquad H_M(\alpha) = \sum_{r=1}^{M} r^{-\alpha}.$$

The exponent $\alpha$ is the concentration: $\alpha = 0$ is uniform over the middle, and larger $\alpha$ concentrates the mass on fewer tokens. Three settings of the shares are used throughout: none ($n_{\text{sink}} = n_{\text{recent}} = 0$), 10% / 20% ($n_{\text{sink}} = 4$, $s_{\text{sink}} = 0.10$, $n_{\text{recent}} = 64$, $s_{\text{recent}} = 0.20$) and 30% / 30% (same token counts, $s_{\text{sink}} = s_{\text{recent}} = 0.30$). They are settings of a knob, not estimates. The exact uniform baseline ($C$ tokens of equal weight) is also used.

The quantities derived from the shape are:

- **Top-$k$ mass** $T(k)$: the sum of the $k$ largest weights over all three groups. The groups are merged by weight, because a concentrated middle can outweigh the per-token weight of the recent window. $H_M(\alpha)$ is evaluated by the Euler–Maclaurin approximation (relative error below $10^{-8}$), so every quantity costs constant time and the model can be called inside the sweep (about 5 µs per `evaluate` call with a shape).
- **Missed mass** (sparsity error) $m(k, C) = 1 - T(k)$.
- **Effective tokens** $N_{\text{eff}} = 1 / \sum_i a_i^2$.
- **Quantization noise.** A $b$-bit uniform quantizer over a group of range $R$ has step $\Delta = R/(2^b - 1)$ and noise variance $\Delta^2/12$. With the expected range of $G$ Gaussian elements ($R = 4.13$ RMS magnitudes at $G = 32$) scaled by an outlier ratio $\rho$, the relative noise of one element is $\varepsilon = \rho R / ((2^b - 1)\sqrt{12})$. The relative key-score noise is $\varepsilon_K$ and is not averaged over tokens. The relative value-output noise is $\varepsilon_V / \sqrt{N_{\text{eff}}}$, because independent value errors average over the attended tokens. The two add in quadrature. The sparsity term (missed mass) and the quantization terms are reported separately and are not summed.
- **Page view.** For pages of 16 tokens, the sink and recent-window pages are taken first, and each hot middle token is assumed to lie in its own page, surrounded by tokens of average weight (no spatial locality). At 128K context with the 10% / 20% shares, 64 pages (1,024 tokens) capture 56.7% of the attention at $\alpha = 1$ against 72.1% for the top 1,024 tokens, and 99.3% against 99.96% at $\alpha = 2$.
- **SRAM hit fraction.** With dense attention every token is read once per step whatever its weight, so an SRAM holding $S$ of $C$ tokens serves $\min(1, S/C)$ of the reads for every shape. The shape matters only for sparse reads. Static placement cannot follow the selected set as it changes between steps, so a token of weight $a_i$ is assumed to be selected with probability $\pi_i = \min(1, \lambda a_i)$, with $\lambda$ chosen so that $\sum_i \pi_i = k$ (a stationary hotness profile, **ASSUMPTION**). The SRAM holds the $S$ tokens with the highest $\pi_i$ and serves the fraction $\sum_{i \in \text{SRAM}} \pi_i / k$ of the reads. This equals $S/C$ for the uniform shape and for $k = C$, and it equals $S/k$ while the SRAM holds no more tokens than the always-selected set (those with $\pi_i = 1$). A separate reuse parameter is therefore not needed. A real hot set that changes between steps would lower the hit fraction. Selection is at token granularity, whereas Quest reads pages; with hot tokens scattered one per page, the token-level hit fraction is an upper bound on what a page-granular SRAM would serve, so the thresholds below for SRAM gain are lower bounds on the required $\alpha$.
- **SRAM mode in the roofline.** `evaluate(step, hw, attention=shape)` changes the SRAM-served share of KV traffic only for steps that use Quest sparsity. The first two (dense) layers and the per-page metadata ($1/16$ of each sparse layer) are read in full and are served at the resident fraction $\alpha_{\text{res}} = S_{\text{SRAM}}/S_{KV}$. The selected tokens of a sparse layer, $K/C$ of its bytes, are served at the hit fraction above for an SRAM holding $\alpha_{\text{res}} C$ tokens per request. Without a shape the model is unchanged and the sweep output is identical.

**Threshold for the sparsity error.** The missed mass falls as $\alpha$ rises. For a token budget $k$ and context $C$, the threshold $\alpha^*$ is the smallest $\alpha$ at which $m(k, C) \le 1\%$ (respectively $5\%$), found by bisection on $\alpha$ (tolerance $10^{-6}$). A budget of $k$ tokens misses at most 1% (5%) of the attention only if $\alpha \ge \alpha^*$ in the table, for the stated sink and recent-window shares.

Smallest $\alpha$ with missed mass at most 1%:

| Sink / recent share | $k$ | 8K | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|---|---|
| none | 1024 | 1.57 | 1.59 | 1.60 | 1.61 | 1.61 | 1.61 |
| none | 2048 | 1.48 | 1.51 | 1.53 | 1.54 | 1.55 | 1.56 |
| none | 4096 | 1.35 | 1.43 | 1.47 | 1.49 | 1.50 | 1.51 |
| 10% / 20% | 1024 | 1.52 | 1.54 | 1.55 | 1.56 | 1.57 | 1.57 |
| 10% / 20% | 2048 | 1.43 | 1.47 | 1.49 | 1.50 | 1.51 | 1.51 |
| 10% / 20% | 4096 | 1.30 | 1.38 | 1.42 | 1.44 | 1.46 | 1.46 |
| 30% / 30% | 1024 | 1.43 | 1.46 | 1.47 | 1.48 | 1.49 | 1.49 |
| 30% / 30% | 2048 | 1.34 | 1.38 | 1.41 | 1.42 | 1.43 | 1.44 |
| 30% / 30% | 4096 | 1.21 | 1.30 | 1.34 | 1.37 | 1.38 | 1.39 |

Smallest $\alpha$ with missed mass at most 5%:

| Sink / recent share | $k$ | 8K | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|---|---|
| none | 1024 | 1.31 | 1.34 | 1.36 | 1.37 | 1.38 | 1.38 |
| none | 2048 | 1.22 | 1.27 | 1.30 | 1.32 | 1.33 | 1.34 |
| none | 4096 | 1.08 | 1.19 | 1.24 | 1.27 | 1.29 | 1.30 |
| 10% / 20% | 1024 | 1.25 | 1.28 | 1.30 | 1.32 | 1.33 | 1.34 |
| 10% / 20% | 2048 | 1.16 | 1.21 | 1.25 | 1.27 | 1.28 | 1.29 |
| 10% / 20% | 4096 | 1.01 | 1.13 | 1.19 | 1.22 | 1.24 | 1.25 |
| 30% / 30% | 1024 | 1.14 | 1.18 | 1.21 | 1.22 | 1.24 | 1.25 |
| 30% / 30% | 2048 | 1.04 | 1.11 | 1.15 | 1.18 | 1.20 | 1.21 |
| 30% / 30% | 4096 | 0.86 | 1.02 | 1.09 | 1.13 | 1.15 | 1.17 |

**Dependence on $\alpha$.** Missed mass (%) at $k = 1{,}024$, with the 30% / 30% shares:

| $\alpha$ | 8K | 32K | 128K | 256K |
|---|---|---|---|---|
| 0 | 35.29 | 38.83 | 39.71 | 39.85 |
| 0.5 | 26.49 | 33.29 | 36.66 | 37.64 |
| 1 | 8.93 | 12.88 | 15.92 | 17.20 |
| 1.5 | 0.66 | 0.82 | 0.91 | 0.93 |
| 2 | 0.02 | 0.02 | 0.03 | 0.03 |

**Effective tokens** $N_{\text{eff}}$, with the 10% / 20% shares:

| Concentration | 8K | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|---|
| uniform | 8,192 | 16,384 | 32,768 | 65,536 | 131,072 | 262,144 |
| alpha = 0.5 | 306 | 312 | 316 | 318 | 319 | 319 |
| alpha = 1 | 84 | 93 | 102 | 111 | 119 | 127 |
| alpha = 1.5 | 11 | 11 | 11 | 11 | 11 | 11 |
| alpha = 2 | 5 | 5 | 5 | 5 | 5 | 5 |

**Quantization noise** at 128K context, $G = 32$, in percent of the RMS element magnitude (value-output noise with the 10% / 20% shares):

| Format | Key score, $\rho = 1$ | Key score, $\rho = 3$ | Value output, uniform | Value output, $\alpha = 1$ | Value output, $\alpha = 2$ |
|---|---|---|---|---|---|
| INT8 | 0.5 | 1.4 | 0.00 | 0.04 | 0.21 |
| INT4 | 8.0 | 23.9 | 0.02 | 0.73 | 3.55 |
| INT2-KIVI | 39.8 | 119.3 | 0.11 | 3.65 | 17.75 |

**Threshold for the SRAM gain.** Llama-3-8B, BF16, Quest with a 1K-token budget, 1 GiB of SRAM. The gain is the step time of the baseline accelerator with uniform access divided by the step time of the design with the SRAM and the shape (summed bound). The table gives the smallest $\alpha$ in $[0, 4]$ at which the gain reaches 2% and 5%, found by bisection (the gain rises with $\alpha$, checked on a grid in the tests), and the gain at $\alpha = 4$ where a threshold is not reached.

| Context, batch | SRAM bandwidth (TB/s) | Sink / recent share | $\alpha^*$ for gain ≥ 2% | $\alpha^*$ for gain ≥ 5% | Gain at $\alpha = 4$ (%) |
|---|---|---|---|---|---|
| 32K, 16 | 5.5 | none | >4 | >4 | 1.70 |
| 32K, 16 | 5.5 | 10% / 20% | >4 | >4 | 1.70 |
| 32K, 16 | 5.5 | 30% / 30% | >4 | >4 | 1.70 |
| 32K, 16 | 16 | none | 0.81 | >4 | 3.52 |
| 32K, 16 | 16 | 10% / 20% | 0.72 | >4 | 3.52 |
| 32K, 16 | 16 | 30% / 30% | 0.72 | >4 | 3.52 |
| 128K, 8 | 5.5 | none | >4 | >4 | 1.20 |
| 128K, 8 | 5.5 | 10% / 20% | >4 | >4 | 1.21 |
| 128K, 8 | 5.5 | 30% / 30% | >4 | >4 | 1.21 |
| 128K, 8 | 16 | none | 1.76 | >4 | 2.47 |
| 128K, 8 | 16 | 10% / 20% | 1.68 | >4 | 2.49 |
| 128K, 8 | 16 | 30% / 30% | 1.68 | >4 | 2.49 |

**Findings.** Each is a condition on the unmeasured concentration.

1. **A 1K to 4K token budget keeps the missed mass at or below 1% only if $\alpha$ is at least 1.21 to 1.61, and at or below 5% only if $\alpha$ is at least 0.86 to 1.38.** The range over the tested shares, budgets and contexts of 8K to 256K is given by the two threshold tables. All thresholds exceed 1 except one: the 5% threshold at 8K context with a 4K budget and the 30% / 30% shares is 0.86. Thresholds rise with context and fall with budget: from 8K to 256K context the 1% threshold rises by 0.04 to 0.18 and the 5% threshold by 0.07 to 0.31, and quadrupling the budget from 1,024 to 4,096 lowers the 1% threshold by 0.10 to 0.11 at 256K and by 0.22 at 8K. Larger sink and recent-window shares lower the thresholds: 30% / 30% against none lowers the 1% threshold by 0.12 to 0.14 and the 5% threshold by 0.13 to 0.22.
2. **The growth of the sparsity error with context depends on $\alpha$, which is analytical.** For the uniform shape the missed mass is $1 - k/C$ and rises toward 1 as tokens are added. With sinks and a recent window, the missed mass is capped by the middle mass $1 - s_{\text{sink}} - s_{\text{recent}}$, and its growth with $C$ depends on the tail of the power law. For $\alpha < 1$ the missed mass tends to this cap, and it is already close to it at 8K when the middle is diffuse. At $\alpha = 1$ it grows like $\log C$. For $\alpha > 1$ it converges to a value that does not depend on $C$ and is set by $k$. In the dependence table, the absolute growth from 8K to 256K is 4.6, 11.2, 8.3, 0.27 and 0.01 percentage points for $\alpha = 0$, 0.5, 1, 1.5 and 2. Ratios are misleading here because of the cap (the ratio is 1.13 at $\alpha = 0$ and 1.42 at both 0.5 and 1.5). A loss that is flat in context is therefore ambiguous: it fits a saturated diffuse middle (high level, near the cap) and a fixed mass held by a fixed set of tokens (low level, $\alpha > 1$). The level of the missed mass, not its slope, separates a loss that rises with context from one that is constant. The thresholds above lie in the $\alpha > 1$ regime, where the context dependence is weak, which is why they change by at most 0.31 over a 32-fold change of context.
3. **Effective tokens grow with context only for uniform attention.** For $\alpha = 0.5$, 1.5 and 2, $N_{\text{eff}}$ is nearly independent of $C$ (319, 11 and 5 tokens at 256K); at $\alpha = 1$ it grows slowly (84 to 127 over 8K to 256K); only the uniform shape grows linearly. Value noise falls as $1/\sqrt{N_{\text{eff}}}$, so a larger $\alpha$ raises it: for INT4 at 128K it is 0.02% (uniform), 0.73% ($\alpha = 1$) and 3.55% ($\alpha = 2$).
4. **Under this model, key-score noise dominates the quantization error.** At 128K, INT4 gives 8.0% key-score noise against 0.02% to 3.55% value-output noise over the shapes in the table. The key term is unaveraged by assumption and is therefore an upper bound; its dependence on the unmeasured outlier ratio is linear (23.9% at $\rho = 3$). At 2 bits the noise approaches the signal magnitude and the $\Delta^2/12$ approximation no longer holds. The sparsity term is below the INT4 key-score noise of 8.0% ($\rho = 1$) only if $\alpha$ is at least a threshold that is no larger than the 5% threshold; the two terms are not combined.
5. **1 GiB of SRAM gives at least a 2% step-time gain at 16 TB/s only if $\alpha \ge 0.72$ (32K context, batch 16) or $\alpha \ge 1.68$ (128K, batch 8) with sinks and a recent window, and 0.81 and 1.76 without them.** At 5.5 TB/s no $\alpha$ up to 4 reaches 2%: the gain at $\alpha = 4$ is 1.70% (32K, batch 16) and 1.2% (128K, batch 8). A 5% gain is not reached for any $\alpha$ up to 4 at either bandwidth: the gain at $\alpha = 4$ is 3.52% at 32K and 2.47% to 2.49% at 128K (16 TB/s). The sink and recent-window shares change the thresholds by less than 0.1. With a 4K-token budget, the 10% / 20% thresholds for a 2% gain at 16 TB/s fall to 0.40 (32K, batch 16) and 0.82 (128K, batch 8), the 5% gain is still not reached (maximum gain 2.84% and 2.50% at $\alpha = 4$), and 2% is not reached at 5.5 TB/s (maximum 1.38% and 1.22%). Over all sweep workloads that fit at baseline (Llama-3-8B, Quest-1K), the largest gain of 1 GiB at 16 TB/s is 1.030 for uniform access and 1.052 to 1.053 at $\alpha = 4$, all at 2K context.
6. **The gain is bounded by traffic composition, not by $\alpha$.** At 1 GiB, 32K context and batch 16, the SRAM-served share of KV traffic is 1.6% for uniform access and, with the 10% / 20% shares, 2.8%, 8.5% and 11.0% at $\alpha = 0$, 1 and $\geq 2$; at 128K and batch 8 it is 0.8% (uniform) and 1.2%, 3.2%, 5.1% and 5.9% at $\alpha = 0$, 1, 2 and 4. Three causes limit the gain. First, weight traffic (16 GB for Llama-3-8B) is a large part of the HBM time. Second, under Quest the first two layers and the page metadata account for most of the KV traffic, and the model reads them uniformly: the selected tokens of the sparse layers are 19.5% of the KV traffic at 32K context and 5.7% at 128K, and the rest is served only at the resident fraction (1.6% and 0.8% at 1 GiB). The share therefore saturates at 11.0% at 32K once $\alpha \ge 2$, after which a larger $\alpha$ changes nothing. Third, 1 GiB holds 1.6% of a 64 GiB cache. A larger budget raises the ceiling at moderate $\alpha$ (with a 4K-token budget at 32K context the share saturates at 6.9% and the gain at 16 TB/s at 1.028), but the gain stays below 5% at both tested workloads with the 4K-token budget as well. A larger SRAM share would require the dense layers and the page metadata to be served from SRAM as well, which the model does not assume.

**Dependence on unmeasured inputs.** Every threshold above depends on the assumed power-law form and on the sink and recent-window shares, and none is a statement about measured attention. The SRAM thresholds also assume that the hot set is stationary across steps, layers and heads; changes in the hot set raise the required $\alpha$. They need to be checked against measured attention and the measured overlap of the selected set between steps. The finding that the SRAM gain stays below 5% for every $\alpha$ up to 4 holds at the tested workloads with a 1K or 4K budget and over the sweep workloads with a 1K budget; traffic composition and weight traffic limit it, not the concentration.

### 4.6 Extended sweep: HBM bandwidth to the stack limit, peak compute and more than one chip

**Extended axes.** The sweep of Sections 4.1 to 4.5 stops at 6 TB/s of HBM bandwidth. The extended grid (`EXTENDED_GRID` in `kvroofline/dse/grid.py`, swept by `python -m kvroofline.dse`) adds 8, 10 and 12 TB/s, giving 8 HBM bandwidths and 286,720 designs. The cost model realizes them within the existing limit of six stacks per chip, always with HBM4, the oldest generation that reaches them:

| HBM bandwidth | Generation | Stacks | Added area (mm²) |
|---|---|---|---|
| 6 TB/s (original maximum) | HBM3E | 6 | 16.2 |
| 8 TB/s | HBM4 | 4 | -16.2 |
| 10 TB/s | HBM4 | 5 | 0 |
| 12 TB/s | HBM4 | 6 | 16.2 |

HBM capacity stays at 192 GB per chip at every bandwidth, so it is not tied to the stack count. The 8 TB/s design has fewer stacks than the baseline (four against five), so the area model reports a negative added area. HBM background power is unchanged because it follows the fixed capacity, and the capacity per stack that four stacks would need (48 GB) is not checked against any stack specification. The energy per byte read follows the generation (2.2 pJ/bit for HBM4 against 3.9 pJ/bit for HBM3).

Two further inputs were added. Peak compute is a grid field (`peak_flops`, in FLOP/s per chip) whose only value in both grids is the baseline 989 TFLOP/s; designs at different peak compute are selected separately. A design that does not fit on one chip uses the smallest power-of-two chip count (1, 2, 4 or 8) that fits, up to the grid field `max_chips` (1 in the original grid and 8 in the extended grid). With $n$ chips, HBM capacity, HBM bandwidth, SRAM capacity, SRAM bandwidth and peak compute are $n$ times the per-chip values (ideal scaling, with the weights and the KV cache spread evenly over the chips). Communication between chips is not modelled, so multi-chip speeds are upper bounds. Energy per byte and per FLOP are unchanged, while SRAM leakage and HBM background power are paid by all $n$ chips for the whole step. Area is reported per chip and is not summed over chips, and `power_w` is the total over all chips. Three columns are appended to `sweep.csv` and `best_by_budget.csv`: `peak_tflops`, `n_chips` and `fits_one_chip`. A design that does not fit even at `max_chips` is evaluated on one chip, has `n_chips` equal to 1 and `fits_one_chip` false, and is infeasible. The selection functions (best design per budget, winning class, Pareto fronts and the sensitivity analysis) consider only designs with `fits_one_chip` true, so a winner is never chosen across different chip counts and speedups are always taken against the single-chip baseline.

**Reproduction.** Every check below was run on the branch with the commands shown.

1. `python -m kvroofline.dse --grid original` gives 179,200 designs and 6,528 selections. In both `sweep.csv` and `best_by_budget.csv` the header of main is a prefix of the new header, and in every row (179,200 and 6,528 rows) the text of every original column equals that of main. The files are not byte-identical only because of the three appended columns.
2. `python -m kvroofline.dse.sensitivity` writes a `sensitivity.csv` that is byte-identical to that of main, and its printed table and the output of `python -m kvroofline.dse.attention_report` are identical, apart from the output path in the last line.
3. The original grid with `max_chips = 8` writes a `best_by_budget.csv` byte-identical to the one-chip run, because selection ignores multi-chip designs.
4. In the extended sweep, 130,480 rows at the original bandwidths have `n_chips` equal to 1 (115,920 feasible and 14,560 infeasible), and all 30 original columns of every one equal the original row. All 115,920 feasible original rows appear with `n_chips` equal to 1. Of the 63,280 original rows that were infeasible, 48,720 are feasible on 2, 4 or 8 chips and 14,560 remain infeasible. No row with more than one chip was feasible in the original sweep.
5. The tests number 231, of which the 208 existing tests are unchanged and pass.

**Higher HBM bandwidth.** At 12 TB/s the gain of higher HBM bandwidth over the baseline is 3.58× at most (12 / 3.35 = 3.58), against 1.79× at 6 TB/s. It is 3.56× to 3.58× in all 44 workloads that fit on the baseline (28 for Llama-3-8B and 16 for Llama-3-70B), at every area budget and SRAM bandwidth, and the best HBM-only design is the 12 TB/s one in all of them. The gain stays at the 12 / 3.35 ratio because the HBM remains the limiter of every one of these workloads at 12 TB/s (the ridge point is then 82 FLOP/B). The cost is 16.2 mm² of added area for six HBM4 stacks.

**Regime map.** The map below is the throughput-ranked map of Section 4.1 (SRAM bandwidth 5.5 TB/s, area budget 100 mm²) for the extended grid and single-chip designs. The maps are again identical at area budgets of 50, 100, 200 and 400 mm² and at SRAM bandwidths of 3.8, 5.5, 8 and 16 TB/s. The original map, regenerated from the sweep of main, equals the tables of Section 4.1 in every line.

**Llama-3-8B**

| Context | B=1 | B=4 | B=16 | B=64 | B=256 |
|---|---|---|---|---|---|
| 2K | HBM (3.6×) | HBM (3.6×) | HBM (3.6×) | HBM (3.6×) | HBM (3.6×) |
| 4K | HBM (3.6×) | HBM (3.6×) | HBM (3.6×) | HBM (3.6×) | KV (5.8×) |
| 8K | HBM (3.6×) | HBM (3.6×) | HBM (3.6×) | KV (4.4×) | KV (needed to fit) |
| 16K | HBM (3.6×) | HBM (3.6×) | HBM (3.6×) | KV (7.4×) | KV (needed to fit) |
| 32K | HBM (3.6×) | HBM (3.6×) | KV (4.7×) | KV (needed to fit) | does not fit |
| 64K | HBM (3.6×) | HBM (3.6×) | KV (7.8×) | KV (needed to fit) | does not fit |
| 128K | HBM (3.6×) | KV (4.8×) | KV (needed to fit) | does not fit | does not fit |
| 256K | HBM (3.6×) | KV (8.0×) | KV (needed to fit) | does not fit | does not fit |

**Llama-3-70B**

| Context | B=1 | B=4 | B=16 | B=64 | B=256 |
|---|---|---|---|---|---|
| 2K | HBM (3.6×) | HBM (3.6×) | HBM (3.6×) | HBM (3.6×) | KV (needed to fit) |
| 4K | HBM (3.6×) | HBM (3.6×) | HBM (3.6×) | KV (needed to fit) | does not fit |
| 8K | HBM (3.6×) | HBM (3.6×) | HBM (3.6×) | KV (needed to fit) | does not fit |
| 16K | HBM (3.6×) | HBM (3.6×) | KV (needed to fit) | does not fit | does not fit |
| 32K | HBM (3.6×) | HBM (3.6×) | KV (needed to fit) | does not fit | does not fit |
| 64K | HBM (3.6×) | KV (needed to fit) | does not fit | does not fit | does not fit |
| 128K | HBM (3.6×) | KV (needed to fit) | does not fit | does not fit | does not fit |
| 256K | KV (needed to fit) | does not fit | does not fit | does not fit | does not fit |

Of the 34 Llama-3-8B cells with at least one single-chip design, 9 change winner, all from KV compression to higher HBM bandwidth (2K at B=64 and B=256, 4K at B=64, 8K and 16K at B=16, 32K and 64K at B=4, and 128K and 256K at B=1). In these cells the gain of KV compression was between 1.8× and 3.3×, below the 3.58× of higher HBM bandwidth. None of the 24 Llama-3-70B cells with a single-chip design changes winner: where the baseline fits, higher HBM bandwidth already won, and elsewhere only compression fits on one chip. The cells that do not fit on one chip (6 for Llama-3-8B and 16 for Llama-3-70B) are unchanged. The speedups of KV compression in the cells it still wins are those of Section 4.1, because the KV-compression class keeps the baseline HBM. In workloads that fit on the baseline, KV compression now wins only where it gains more than 3.58×, instead of more than 1.79×.

**Chip count.** The table gives the number of the 40 workloads per model (8 contexts and 5 batch sizes) by the chip count that the weights and KV cache need, for BF16 KV with dense reads and for 2-bit KIVI, the format with the smallest footprint. Sparse reads do not change the footprint.

| Model | KV format | One chip | 2, 4 or 8 chips | More than 8 chips |
|---|---|---|---|---|
| Llama-3-8B | BF16 | 28 | 8 | 4 |
| Llama-3-8B | 2-bit KIVI | 34 | 5 | 1 |
| Llama-3-70B | BF16 | 16 | 18 | 6 |
| Llama-3-70B | 2-bit KIVI | 24 | 14 | 2 |

At BF16, 8 Llama-3-8B and 18 Llama-3-70B workloads therefore need more than one chip and fit within 8. With the best compression, 5 and 14 workloads still need more than one chip. These workloads are shown as "does not fit" or "needed to fit" in the single-chip map, and a comparison of KV compression with adding chips is left to a side-by-side statement, not a ranking.

---

## 5. Caveats

1. $\eta = 1$: absolute throughput is idealized, and static energy, which scales with step time, is understated. Relative comparisons are less affected. Calibration is pending (validation step).
2. Uniform KV access: SRAM holds a fraction of the cache proportional to its size. A placement policy that keeps the KV pages actually read (e.g. Quest's selected pages) in SRAM could change finding 2; Section 4.5 evaluates this case analytically as conditions on the attention concentration.
3. Weights are always streamed from HBM, never kept in SRAM (spec convention 3). This keeps the study KV-focused but contributes to finding 2.
4. Accuracy is not modeled. KIVI and Quest are each reported accurate on their own; the combination in finding 3 is not validated by either paper.
5. HBM upgrades cost little area but significant money, which the model does not include.
6. Several cost values are marked ASSUMPTION in the spec. The sensitivity analysis (Section 4.4) varies one parameter at a time; it does not test combinations of low and high values.
7. The nominal compute energy (0.71 pJ/FLOP) is an upper bound that probably includes HBM power, so compute-dominated energy results are uncertain (Section 4.3, finding 3).

## 6. Open questions

1. Agree on proposed decisions D1–D8 (spec, Section 11).
2. Fit the attention shape of Section 4.5 (concentration, sink and recent-window shares) to measured attention, and measure the step-to-step overlap of Quest's selected set (caveat 2)?
3. Replace or supplement the area budget with a budget that binds (power, or monetary cost of HBM)?
4. Allow combined KIVI + Quest, or restrict to one compression method at a time (caveat 4)?
5. Add weight residency in SRAM as a sensitivity case (caveat 3)?
6. Present the capacity-bound regime as one of the recommended regimes?

## 7. Next steps

1. `analysis/regimes`: plots (roofline with operating points, regime heatmaps, Pareto fronts) and regime boundaries.
2. `validation`: calibrate $\eta$ against measured decode (Chen 2026, SLIM, FlashDecoding++); find a compute energy per FLOP that excludes HBM power.
3. Final report with one recommended configuration per regime.

## Log

- 2026-11-11: First version. Model validation, cost examples, and the first full sweep (PRs #1–#6).
- 2026-11-14: Added energy per token by term (Section 4.3), selection by energy, and the sensitivity analysis (Section 4.4). Corrected finding 3 in Section 4.2, which held only at SRAM bandwidths of 3.8 and 5.5 TB/s.
- 2026-11-16: Added the analytical attention model and an optional SRAM mode in `evaluate` (Section 4.5), reported as thresholds on the attention concentration (minimum alpha for a missed mass of 1% and 5%, and for an SRAM gain of 2% and 5%) Sweep output is unchanged when no attention shape is given. 181 tests.
- 2026-11-17: Extended the sweep (Section 4.6): HBM bandwidth to 12 TB/s (HBM capacity fixed at 192 GB per chip), peak compute as an input, and designs on 1, 2, 4 or 8 chips with ideal scaling. Selection considers single-chip designs only, and the original grid (`--grid original`) reproduces the earlier results. 231 tests.
