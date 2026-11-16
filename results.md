# Results

Running record of model checks and design-space results. Update this file when new results come in; keep older sections and note what changed in the log at the end.

Last updated: 2026-11-14 (energy per token and sensitivity analysis).

All numbers use the nominal parameters in [`docs/baseline_spec.md`](docs/baseline_spec.md), an efficiency factor $\eta = 1$ (ideal hardware, not yet calibrated), and the assumption that every KV token is equally likely to be read. They are model predictions, not measurements.

## How to reproduce

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest                          # 132 tests
python -m kvroofline.dse        # full sweep; writes results/sweep.csv and results/best_by_budget.csv
python -m kvroofline.dse.sensitivity   # writes results/sensitivity.csv
```

`results/` is not committed. The sweep takes about 5 seconds and the sensitivity analysis about 40 seconds.

---

## 1. Tests

132 tests, all passing.

| File | Tests | What they check |
|---|---|---|
| `tests/test_model_and_formats.py` | 15 | KV bytes per token (128 KiB for 8B, 320 KiB for 70B); KV footprint against the spec table (e.g. 70B at 128K = 40 GiB); effective bits with KIVI metadata (INT8 = 9, INT4 = 5, INT2 = 3); full-precision residual window; Quest read fraction |
| `tests/test_analytical_decode.py` | 21 | Singh (2026) Table 4 crossovers (10 values) and Eq. 13 capacity limits; FLOP counts; batch-1 arithmetic intensity ≈ 1; dequantization operation counts; sparsity cuts traffic but not footprint |
| `tests/test_hierarchical_roofline.py` | 43 | With no SRAM the two-tier model equals the flat roofline; hand-computed worked examples; SRAM-resident fraction falls with context and rises with lower precision; overlapped bound ≤ summed bound; efficiency scaling; HBM feasibility; limiting resource |
| `tests/test_cost.py` | 34 | HBM generation and stack choice per bandwidth; 1 GiB SRAM ≈ 369 mm²; reticle check for planar SRAM; SRAM energy through the LLMET reference points; compute ≈ 2% of decode energy at batch 1; each energy term moves in the expected direction; energy terms sum to the total, and only the weight and static terms fall with batch; dominant term in three regimes |
| `tests/test_dse.py` | 19 | Grid size; baseline row matches a direct evaluation; intervention labels; selection respects budget and feasibility; selection by energy picks the lowest energy per token; Pareto front is non-dominated; infeasible workloads; CSV output; sensitivity comparison |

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

**Grid:** 2 models × 8 contexts (2K–256K) × 5 batch sizes (1–256) × 4 KV formats × 4 sparsity settings (dense, Quest 1K/2K/4K) × 7 SRAM sizes (32 MiB–1 GiB) × 5 HBM bandwidths (1.5–6 TB/s) × 4 SRAM bandwidths (3.8–16 TB/s) = **179,200 designs**.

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

---

## 5. Caveats

1. $\eta = 1$: absolute throughput is idealized, and static energy, which scales with step time, is understated. Relative comparisons are less affected. Calibration is pending (validation step).
2. Uniform KV access: SRAM holds a fraction of the cache proportional to its size. A placement policy that keeps the KV pages actually read (e.g. Quest's selected pages) in SRAM could change finding 2.
3. Weights are always streamed from HBM, never kept in SRAM (spec convention 3). This keeps the study KV-focused but contributes to finding 2.
4. Accuracy is not modeled. KIVI and Quest are each reported accurate on their own; the combination in finding 3 is not validated by either paper.
5. HBM upgrades cost little area but significant money, which the model does not include.
6. Several cost values are marked ASSUMPTION in the spec. The sensitivity analysis (Section 4.4) varies one parameter at a time; it does not test combinations of low and high values.
7. The nominal compute energy (0.71 pJ/FLOP) is an upper bound that probably includes HBM power, so compute-dominated energy results are uncertain (Section 4.3, finding 3).

## 6. Open questions

1. Agree on proposed decisions D1–D8 (spec, Section 11).
2. Add an SRAM mode where the sparse working set is placed in SRAM (caveat 2)?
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
