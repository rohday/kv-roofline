# Results

Running record of model checks and design-space results. Update this file when new results come in; keep older sections and note what changed in the log at the end.

Last updated: 2026-11-11 (after PR #6).

All numbers use the nominal parameters in [`docs/baseline_spec.md`](docs/baseline_spec.md), an efficiency factor $\eta = 1$ (ideal hardware, not yet calibrated), and the assumption that every KV token is equally likely to be read. They are model predictions, not measurements.

## How to reproduce

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest                          # 123 tests
python -m kvroofline.dse        # full sweep; writes results/sweep.csv and results/best_by_budget.csv
```

`results/` is not committed. The sweep takes about 5 seconds.

---

## 1. Tests

123 tests, all passing.

| File | Tests | What they check |
|---|---|---|
| `tests/test_model_and_formats.py` | 15 | KV bytes per token (128 KiB for 8B, 320 KiB for 70B); KV footprint against the spec table (e.g. 70B at 128K = 40 GiB); effective bits with KIVI metadata (INT8 = 9, INT4 = 5, INT2 = 3); full-precision residual window; Quest read fraction |
| `tests/test_analytical_decode.py` | 21 | Singh (2026) Table 4 crossovers (10 values) and Eq. 13 capacity limits; FLOP counts; batch-1 arithmetic intensity ≈ 1; dequantization operation counts; sparsity cuts traffic but not footprint |
| `tests/test_hierarchical_roofline.py` | 43 | With no SRAM the two-tier model equals the flat roofline; hand-computed worked examples; SRAM-resident fraction falls with context and rises with lower precision; overlapped bound ≤ summed bound; efficiency scaling; HBM feasibility; limiting resource |
| `tests/test_cost.py` | 30 | HBM generation and stack choice per bandwidth; 1 GiB SRAM ≈ 369 mm²; reticle check for planar SRAM; SRAM energy through the LLMET reference points; compute ≈ 2% of decode energy; each energy term moves in the expected direction |
| `tests/test_dse.py` | 14 | Grid size; baseline row matches a direct evaluation; intervention labels; selection respects budget and feasibility; Pareto front is non-dominated; infeasible workloads; CSV output |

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
3. **Combined best design is the same everywhere:** 2-bit KIVI + Quest with a 1K-token budget + 6 TB/s HBM, with SRAM left at baseline. It adds at most 19 mm².
4. **Area budgets never bind.** Compression and HBM upgrades each cost under 20 mm², so every budget selects the same design.
5. **Energy:** compression and faster HBM both lower energy per token (faster HBM generations also have lower energy per bit); extra SRAM raises it through leakage.

---

## 5. Caveats

1. $\eta = 1$: absolute throughput is idealized. Relative comparisons are less affected. Calibration is pending (validation step).
2. Uniform KV access: SRAM holds a fraction of the cache proportional to its size. A placement policy that keeps the KV pages actually read (e.g. Quest's selected pages) in SRAM could change finding 2.
3. Weights are always streamed from HBM, never kept in SRAM (spec convention 3). This keeps the study KV-focused but contributes to finding 2.
4. Accuracy is not modeled. KIVI and Quest are each reported accurate on their own; the combination in finding 3 is not validated by either paper.
5. HBM upgrades cost little area but significant money, which the model does not include.
6. Several cost values are marked ASSUMPTION in the spec; sensitivity ranges exist in `kvroofline/cost/params.py` but the sensitivity analysis has not been run yet.

## 6. Open questions

1. Agree on proposed decisions D1–D8 (spec, Section 11).
2. Add an SRAM mode where the sparse working set is placed in SRAM (caveat 2)?
3. Replace or supplement the area budget with a budget that binds (power, or monetary cost of HBM)?
4. Allow combined KIVI + Quest, or restrict to one compression method at a time (caveat 4)?
5. Add weight residency in SRAM as a sensitivity case (caveat 3)?
6. Present the capacity-bound regime as one of the recommended regimes?

## 7. Next steps

1. `analysis/regimes`: plots (roofline with operating points, regime heatmaps, Pareto fronts) and regime boundaries.
2. `validation`: calibrate $\eta$ against measured decode (Chen 2026, SLIM, FlashDecoding++); run the sensitivity analysis over the cost ranges.
3. Final report with one recommended configuration per regime.

## Log

- 2026-11-11: First version. Model validation, cost examples, and the first full sweep (PRs #1–#6).
