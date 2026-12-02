# Results

Running record of model checks and design-space results. Update this file when new results come in; keep older sections and note what changed in the log at the end.

Last updated: 2026-11-27 (test table, regression statement and chip-count wording; latest results: Phase 3, KV requirements and technology fit, Section 4.10).

All numbers use the nominal parameters in [`docs/baseline_spec.md`](docs/baseline_spec.md), an efficiency factor $\eta = 1$ (ideal hardware, not yet calibrated), and the assumption that every KV token is equally likely to be read. They are model predictions, not measurements.

## How to reproduce

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest                          # 1327 tests
python -m kvroofline.dse        # extended sweep (Section 4.6), one chip; writes results/sweep.csv and results/best_by_budget.csv
python -m kvroofline.dse --chips 2   # the same designs on exactly 2 chips (1, 2, 4 or 8)
python -m kvroofline.dse --grid original   # the grid of Sections 4.1 to 4.5 (HBM bandwidth to 6 TB/s, one chip)
python -m kvroofline.dse.sensitivity   # writes results/sensitivity.csv
python -m kvroofline.dse.attention_report   # prints the tables of Section 4.5
python -m kvroofline.analysis   # closed-form tables of Section 4.7 (bottleneck sequence, ceilings, switch points, compute boundary, energy floor, improvement per mm² and per W)
python -m kvroofline.dse.verify_analysis   # checks the closed forms against the model and the extended sweep (Section 4.7), about 50 seconds; --check exits with status 1 on a failed check
python -m kvroofline.dse.maps --ranking all --range both   # regime maps under constraints (Section 4.8); writes results/maps.csv; options set the constraints and the speed target
python -m kvroofline.dse.maps --summary   # prints the counts quoted in Section 4.8
python -m kvroofline.analysis.phase2      # closed-form tables of every Phase 2 model (Section 4.9); writes results/phase2_tables/
python -m kvroofline.dse.phase2           # regime maps of every Phase 2 model (Section 4.9); writes results/phase2/
python -m kvroofline.dse.phase2_sensitivity   # FP8 weights, speculative decoding, MoE routing skew, all rankings (Section 4.9); writes results/phase2_sensitivity/
python -m kvroofline.dse.verify_phase2    # verification of Section 4.9; --check exits with status 1 on a failed check
python scripts/technologies/report.py     # Phase 3 memory technologies: writes docs/phase3-technologies.md from kvroofline/memory/technologies.py
python scripts/requirements/report.py     # Phase 3 requirements and endurance and retention fit: writes docs/phase3-requirements.md
python scripts/ramulator/report.py        # Phase 3 effective bandwidth against Ramulator 2.1: writes docs/phase3-ramulator.md (sweep: scripts/ramulator/, Linux)
python scripts/closed_forms/report.py     # Phase 3 closed forms for the reference models: writes docs/phase3-closed-forms.md
python -m kvroofline.dse.verify_phase3    # Phase 3 closed forms against the three-tier model, map driver against the Phase 2 maps (about 2 minutes)
python -m kvroofline.dse.phase3 --ranking all --jobs 14   # Phase 3 three-tier maps of the reference models (about 3 minutes); writes results/phase3/
python -m kvroofline.dse.phase3_sensitivity --jobs 14   # Phase 3 sensitivity cases (about 40 minutes; resumable); writes results/phase3_sensitivity/
python scripts/phase3_maps/report.py      # writes docs/phase3-maps.md from results/phase3/ and results/phase3_sensitivity/
```

`results/` is not committed. The Phase 2 tables take about a second, the Phase 2 maps about 2 minutes, the sensitivity cases about 15 minutes and their verification about 6 minutes. The original sweep takes about 5 seconds, the extended sweep about 16 seconds, the sensitivity analysis about 50 seconds, the verification of Section 4.7 about 50 seconds, the maps of Section 4.8 about 3 seconds for all six ranking combinations of one constraint set and the summary of Section 4.8 about 30 seconds. The sensitivity analysis uses the original grid.

---

## 1. Tests

1,423 tests: 1,422 pass and 1 is skipped (`tests/test_technologies.py::test_paper_files`, which needs the `papers/` folder of PDFs that is not committed).

| File | Tests | What they check |
|---|---|---|
| `tests/test_model_and_formats.py` | 15 | KV bytes per token (128 KiB for 8B, 320 KiB for 70B); KV footprint against the spec table (e.g. 70B at 128K = 40 GiB); effective bits with KIVI metadata (INT8 = 9, INT4 = 5, INT2 = 3); full-precision residual window; Quest read fraction |
| `tests/test_analytical_decode.py` | 21 | Singh (2026) Table 4 crossovers (10 values) and Eq. 13 capacity limits; FLOP counts; batch-1 arithmetic intensity ≈ 1; dequantization operation counts; sparsity cuts traffic but not footprint |
| `tests/test_hierarchical_roofline.py` | 53 | With no SRAM the two-tier model equals the flat roofline; hand-computed worked examples; SRAM-resident fraction falls with context and rises with lower precision; overlapped bound ≤ summed bound; efficiency scaling; HBM feasibility; limiting resource; attention mixes; with n chips every resource scales by n, a two-chip step equals one chip with halved bytes and FLOPs, and the smallest power-of-two chip count that fits is chosen |
| `tests/test_cost.py` | 42 | HBM generation and stack choice per bandwidth, independent of the order of the generations; 1 GiB SRAM ≈ 369 mm²; reticle check for planar SRAM; SRAM energy through the LLMET reference points; compute ≈ 2% of decode energy at batch 1; each energy term moves in the expected direction; energy terms sum to the total, and only the weight and static terms fall with batch; dominant term in three regimes; with n chips only the static terms scale, and area stays per chip; HBM generation and stack count under allowed generations and a stack limit, and the area and energy of a given realization; the area charged to a budget gives no credit for fewer HBM stacks or less SRAM |
| `tests/test_attention.py` | 59 | Attention masses sum to 1 and match explicitly constructed weights; uniform shape gives top-k mass k/C and N_eff = C; hand-checked top-k, N_eff and sparse SRAM hit values; missed mass falls with budget and with concentration; the alpha threshold for a target missed mass reproduces the target, falls with budget, rises with context and falls with the sink and recent-window shares; the SRAM-gain threshold reproduces its target and the gain rises with alpha; dense SRAM hits equal capacity over footprint; `evaluate` without an attention shape is unchanged; quantization noise scaling; report tables |
| `tests/test_dse.py` | 53 | Grid sizes (179,200 original, 645,120 extended) and the 18 HBM configurations of the extended grid with their exact bandwidths (2, 4 and 6 TB/s in two generations); classification of explicit configurations (every configuration but five HBM3 stacks is higher HBM bandwidth; downgrade below 3.35 TB/s), signed added area and area charged; restricted grids yield identical rows; baseline row matches a direct evaluation; intervention labels; selection respects budget and feasibility; selection by energy picks the lowest energy per token; Pareto front is non-dominated; infeasible workloads; CSV output; sensitivity comparison; HBM generation and stack count at 6 to 12 TB/s through the sweep; peak-compute axis; every design of a sweep is evaluated on exactly the grid's chip count (1, 2, 4 or 8, others rejected) and is infeasible if it does not fit; selection considers only the designs that fit; rankings by throughput, energy per token and energy-delay product, their tie-breaks (throughput ranking: energy per token; energy and energy-delay rankings: throughput; then charged area) and the published-range restriction; HBM realization under allowed generations and a stack limit |
| `tests/test_analysis.py` | 88 | Closed forms against `decode_step`, `evaluate_decode` and `step_energy` for 5 workloads, 4 KV formats, Quest and 5 hardware configurations including multi-chip and $\eta \ne 1$; the limits r to infinity, h = 0, k = 1 and n-chip scaling; C1 against the existing crossover function and, for Quest, against the traffic ratio of the model in each piece of K(C); C2 against the capacity function and the traffic ratio at the wall; compute boundaries against the model's limiter; C3 against the published-range label; bottleneck sequence order; the best byte reduction inside and outside the published accuracy range; SRAM gain and ceiling, and the h and q needed for 1.2× and 2×; combination of interventions against the model; energy floor and Amdahl energy form at $\eta = 1$ and $0.5$; improvement per mm² and per W with undefined quotients; model-side relations; the independent checks of `verify_analysis` (energy floor, $C_{\text{comp}}$, $C_\infty$, fitting $C_\infty$, $\rho^*$, collapse without SRAM); every design of two swept workloads, on 1 and on 4 chips, and of a workload swept on explicit HBM configurations, with the generation and stack count of each design |
| `tests/test_maps.py` | 103 | Default constraints reproduce the map of Section 4.1 (15 entries on the original grid), and up to HBM3E on the extended grid has its winning class and speedup; every cell, under all six ranking combinations and under power caps, equals a brute-force argmax over all designs that may compete (written independently of the selection code); each constraint (area budget, stack limit, allowed generations, power cap per chip, peak compute) excludes what it should and is reported as the binding limit where lifting it helps; a zero area budget is allowed, a negative one is rejected, and fewer HBM stacks give no area credit; designs with less HBM bandwidth than the baseline compete only under a power cap or where the baseline's HBM is not allowed, a design below it only in SRAM never competes, and a cell won by a design below the baseline is marked in label and CSV; relaxing the allowed generations or the stack limit never worsens the best design over all classes, with and without a power cap (and, while the baseline HBM is allowed, the class winner), and the case in which the class winner can fall; a map holds one chip count, its speedups are against the baseline on the same chip count, and more chips make more workloads fit; speed target excludes slower designs, names the limiter of the fastest design (not capacity) for an unreachable workload, says whether lifting a constraint reaches the target, and is met by a combination where no single class meets it; the precedence of constraints that exclude every design over the published range, and constraints that exclude every design only together; all six ranking combinations exist; energy and energy-delay labels show the ranked ratio and an energy-term limit; the energy, energy-delay and combined columns of the CSV; the best combined design in labels and CSV and the contest counts with and without forced cells; published-range restriction and "none within range"; labels, tables and CSV; the command line (output, case-insensitive generation names, rejected values); the summary of Section 4.8 |
| `tests/test_compression_range.py` | 17 | Sweep descriptors (effective bits, read fraction); published-range labels for quantization, sparse reads, their combination, context and model family; a looser score-kept threshold never removes coverage; evidence points are well formed |
| `tests/test_data_classes.py` | 27 | Per-class record of a decode step (Phase 2): the classes sum to the step totals; classes present per architecture; KV bytes written for the new token; windowed KV stops growing but is still written; experts split into read and stored only; recurrent state read and written in full every step; latent cache quantized and sparsely read |
| `tests/test_model_groups.py` | 36 | Layer groups and MoE against the uniform model and values computed by hand: one explicit group equals the uniform model; a window at least the context equals global attention; MHA is GQA with as many KV heads as query heads; MoE with one expert is the dense model; distinct experts read by a batch; windowed layers stop growing; local-global mixes with Quest on global layers only; latent cache; recurrent state; Phase 1 closed forms refuse non-uniform models |
| `tests/test_model_zoo.py` | 126 | The 20 Phase 2 models built from their `config.json`: parameter counts, cache and state per token and attention intensity against the independent count of `scripts/model_configs/count_params.py`; layer layouts; the Llama models agree with their configurations; every model evaluates for every KV format; capacity needs of the largest models |
| `tests/test_general_ratios.py` | 133 | Generalized governing ratios and boundaries: reduction to Phase 1 for uniform dense models; ratios equal to those of the decode model for every Phase 2 model; $C_1$, $C_2$ and the compute-bound intervals against bisection on the decode model; closed forms for MoE, FP8 weights, windowed-only, hybrid, latent and speculative cases |
| `tests/test_general_ceilings.py` | 119 | Speedups, ceilings and switch points for any model against throughput ratios of `evaluate`: reduction to the Phase 1 forms; exact HBM speedup at the flat roofline; compression speedup while memory-bound; recurrent state lowers the compression ceiling; switch point with recurrent state; speculative speedup, including MoE; SRAM ceiling against the best gain over contexts |
| `tests/test_precision_and_speculation.py` | 36 | FP8 KV format (one byte per element, doubled attention intensity, published-range label, dequantization unit); FP8 weights halve weight bytes and keep FLOPs; accepted tokens per step; no drafted tokens equals plain decoding; verification multiplies FLOPs, not bytes; memory-bound speedup equals $\tau$; drafter weights; energy per generated token; invalid speculation is rejected |
| `tests/test_phase2_evidence.py` | 12 | Accuracy evidence of the Phase 2 families: every family has evidence; FP8 points are eight stored bits; evidence of the latent, MoE, local-global and hybrid families; combinations need combined evidence; every point names its models; transfer within a family is the default and direct evidence counts only the model itself; Phase 1 labels change only where FP8 evidence adds coverage |
| `tests/test_phase2_maps.py` | 10 | Phase 2 maps: published-range labels of the existing models; families of the Phase 2 models; models without a family have no compressed design in range; earlier grids unchanged; the sweep uses the grid's weight precision and speculation; chip counts hold the weights; each map holds one chip count; summary counts add up |
| `tests/test_phase2_sensitivity.py` | 16 | MoE routing skew (zero skew is uniform routing; probabilities sum to $k$; skew changes only the expert bytes read), the sensitivity cases and the skewed maps, and the closed-form tables of Phase 2 (Llama-3-8B reproduces the Phase 1 values; speculative and configuration tables) |
| `tests/test_technologies.py` | 185 | The 15 memory technologies of Phase 3: selection matches the plan; every value is ordered (low, nominal, high) and sourced; every technology covers the seven measures; every source is used; the existing SRAM and HBM values are unchanged; derived values; `docs/phase3-technologies.md` and the value listing are current |
| `tests/test_requirements.py` | 52 | Granularity and lifetime in the per-class record (KV layout, other classes, lifetimes, output length and page change nothing else); requirements sum to the step totals; step rate divides by the accepted tokens; writes per cell; retention requirement; weights have no decode writes; endurance and retention fit; minimum context at an endurance margin of one; `docs/phase3-requirements.md` is current |
| `tests/test_three_tier.py` | 74 | The three-tier roofline: reproduces the two-tier model (with and without attention shapes, and the energy for every cost-parameter variant); a single tier is the flat roofline; an SRAM-technology tier is the SRAM tier; infinite concurrency gives the plateau; effective-bandwidth formula, row-miss constants and access-size rounding; on-chip ECC and area; main and capacity tiers; the four placements (reads sum to the step totals); KV writes; gain-cell refresh; capacity-tier link energy; prefetch bound between the serialized and overlapped bounds; SSD concurrency |
| `tests/test_ramulator_check.py` | 7 | Effective bandwidth against the Ramulator 2.1 sweep: coverage of request sizes and concurrency; transfer time and row locality fit the sweep; the plateau rises with request size; the controller configuration reaches more of the pins; fitted parameters are physical; `docs/phase3-ramulator.md` is current |
| `tests/test_three_tier_forms.py` | 11 | Closed forms of the three-tier model against the model: traffic by class; writes per cell; on-chip ceiling equals the Phase 2 SRAM ceiling at equal $q$; inverse forms; capacity-tier forms and capacity wall; request size for a share of peak; refresh condition; `verify_phase3` passes; `docs/phase3-closed-forms.md` is current |
| `tests/test_phase3_maps.py` | 9 | Three-tier maps: the legacy driver reproduces the Phase 2 maps; baseline row; rows, classes and area; offloading designs only where the main tier is full; capacity tier fits workloads beyond the wall; the selector equals the reference selection; sensitivity cases and their aggregate counts |
| `tests/test_fit_matrix.py` | 5 | Fit matrix: chip counts follow the weights; the weight-read requirement is that of the largest model per chip; granularity is the effective-bandwidth share; endurance and error outcomes; ReRAM has no bandwidth values |
| `tests/test_request_trace.py` | 8 | The Azure traces load (8,819 code and 19,366 conversation requests); quantiles and shares of the generated lengths; the Mooncake loader; the step-weighted mean context on a hand-computed trace; the sampler and the batch-mean quantiles against a closed continuous-batching simulation |
| `tests/test_references.py` | 2 | Every arXiv paper cited in the code and documents is in `docs/references.md`; bibliography keys are unique |
| `tests/test_verify_phase2.py` | 3 | The Phase 2 verification script on a small subset: limiting cases and parameter counts, transcription, independent checks and collapse, and the exit status of `--check`; the full run is `python -m kvroofline.dse.verify_phase2` |
| `tests/test_regime_config.py` | 11 | Phase 5 regime intervals and direction check: the KV-traffic-bound regime exists exactly where ρ at the capacity wall exceeds 1 (windowed Mistral-7B excepted) and the models without it; C* of Llama-3-8B below C₁; one workload per regime in the Phase 2 and Phase 3 maps; the switch-point rule equals the existing check; combined winners with a capacity tier; the energy closed form equals the model's energy and time; ρ*_E reduces to the time form; pinned C*_E, C*_EDP and agreement counts |
| `tests/test_worked_config.py` | 12 | Phase 5 worked configuration on a small slice: the best configuration of every workload, constraint set and selection equals the best combined design of the Phase 3 map; the dense baseline design gives the map's ratios to the baseline; shared losses are at least the own losses (within the 2 % margin); the chosen configuration's metric equals the matching sweep row; the capacity tier's static energy equals that of the three-tier energy model; the staged near-tie rule; the capacity-tier frontier contains the fit-first choice and the configurations without a capacity tier |
| `tests/test_figure_data.py` | 21 | Phase 5 figure data: the roofline points' attainable FLOP/s equals throughput times FLOPs per token; swept grid designs equal the memory-bound closed form k(1 + ρ)/(1 + ρ/r); regime-map cells equal the map driver's speedups; recommendation intervals equal the boundary tables; the efficiency figure's data equal the measurement file; the real-traffic lines of the regime map |
| `tests/test_efficiency.py` | 28 | Phase 4 decode efficiency per traffic class: η = 1 reproduces the earlier step times; a uniform η scales every time by 1/η; the effective memory efficiency reduces to η_w and η_kv in the limits; the three-tier path agrees with the two-tier path; static energy scales with step time; the closed-form switch point moves by η_kv/η_w |
| `tests/test_real_traffic.py` | 13 | Real traffic against the decision boundary: the class flips at the crossing batch B* and becomes the capacity wall beyond the batch that fits; B* agrees with the decision context; the published scope gives HBM bandwidth beyond C₃; pinned B* of Llama-3-8B on the Azure traces |
| `tests/test_page_reuse.py` | 16 | Cache of the pages selected at the previous step: zero capacity gives no gain; the whole footprint with full reuse equals the hot-KV three-tier evaluation; the gain grows with capacity and reuse and never exceeds the capacity bound min(1, Cap/K); the Llama-3-8B case (1.079 at 4 GiB); the measured data parse and lie in range |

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
2. **SRAM never wins** in any workload, SRAM bandwidth or area budget. When the KV cache is small enough to fit in SRAM, weight traffic dominates; when the KV cache dominates, it is far larger than 1 GiB.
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

Each parameter in `SENSITIVITY_RANGES` (`kvroofline/cost/params.py`) was set to its low and its high value, with all other parameters at nominal, and every selection was repeated. There are 928 selections per objective (58 workloads that fit, 4 SRAM bandwidths, 4 area budgets). The HBM read energy range of the spec (3.0 to 5.74 pJ/bit around the nominal 3.9 pJ/bit) was added as a scale factor on every HBM generation. The table lists only the variants that change any selection; all others change none.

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

**Dependence on unmeasured inputs.** Every threshold above depends on the assumed power-law form and on the sink and recent-window shares, and none is a statement about measured attention. The SRAM thresholds also assume that the hot set is stationary across steps, layers and heads; changes in the hot set raise the required $\alpha$. They need to be checked against measured attention and the measured overlap of the selected set between steps. Measured since (Phase 4, two 3B and 4B models, 16 decode steps of one needle prompt): the median head misses 0.7 to 3.6 % of the mass with a 1K-token oracle budget (median implied α 0.94 to 1.34), and 66 to 79 % of the selected pages recur at the next step. The finding that the SRAM gain stays below 5% for every $\alpha$ up to 4 holds at the tested workloads with a 1K or 4K budget and over the sweep workloads with a 1K budget; traffic composition and weight traffic limit it, not the concentration.

### 4.6 Extended sweep: HBM configurations to the stack limit, peak compute and more than one chip

**Extended axes.** The sweep of Sections 4.1 to 4.5 stops at 6 TB/s of HBM bandwidth. It names five target bandwidths (1.5, 2.5, 3.35, 4.8 and 6 TB/s) and gives each the oldest HBM generation that reaches it within six stacks. The extended grid (`EXTENDED_GRID` in `kvroofline/dse/grid.py`, swept by `python -m kvroofline.dse`) replaces that axis by every HBM configuration, that is, every generation (HBM3, HBM3E, HBM4) with 1 to 6 stacks: 18 configurations and 8,064 designs per workload, 645,120 designs in all. The bandwidth of a configuration is the stack count times the bandwidth per stack of its generation (`HBMConfig.bandwidth`: 0.67 TB/s for HBM3, 1 TB/s for HBM3E and 2 TB/s for HBM4, so that five HBM3 stacks are the 3.35 TB/s of the baseline), and its energy per bit is that of the generation (3.9, 3.0 and 2.2 pJ/bit):

| Stacks | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| HBM3 (TB/s) | 0.67 | 1.34 | 2.01 | 2.68 | 3.35 (baseline) | 4.02 |
| HBM3E (TB/s) | 1 | 2 | 3 | 4 | 5 | 6 |
| HBM4 (TB/s) | 2 | 4 | 6 | 8 | 10 | 12 |
| Added area (mm²) | -64.8 | -48.6 | -32.4 | -16.2 | 0 | 16.2 |

**What moved against the earlier extended grid.** The earlier extended grid had nine target bandwidths (1.5, 2.5, 3.35, 4.02, 4.8, 6, 8, 10 and 12 TB/s), each realized with the oldest generation that reaches it. Of these, 1.5, 2.5 and 4.8 TB/s are not multiples of a stack bandwidth and are no longer in the grid; the configurations at 3.35, 4.02, 6, 8, 10 and 12 TB/s are unchanged (five HBM3 stacks, six HBM3 stacks, six HBM3E stacks, and four, five and six HBM4 stacks). The grid gains the bandwidths 0.67, 1, 1.34, 2, 2.01, 2.68, 3, 4 and 5 TB/s, of which 2, 4 and 6 TB/s are reached by two generations (HBM3E and HBM4, with different energy per byte and stack count); a design is therefore identified by its generation and stack count and not by its bandwidth. The original grid is unchanged and keeps its five bandwidths and their realization (`--grid original`). Three further rules differ from the earlier grid. First, on the extended grid every configuration other than the baseline's five HBM3 stacks is higher HBM bandwidth, including one with less bandwidth, and a design is below the baseline (`downgrade`) if its bandwidth is below 3.35 TB/s; on the original grid higher HBM bandwidth is a bandwidth above 3.35 TB/s, and a lower bandwidth is only a downgrade, as before. Second, the area budget is charged `area_charged_mm2`, the added area with no credit for less SRAM (the 32 MiB size against the baseline's 37.5 MiB) or fewer HBM stacks than the baseline's five; the column `added_area_mm2` keeps its signed value (negative for fewer than five stacks or less SRAM). Third, ties of the energy-per-token and energy-delay rankings are broken by throughput and then by the charged area (main used throughput for the energy ranking), and those of the throughput ranking by energy per token and then by the charged area.

HBM capacity stays at 192 GB per chip at every configuration, so it is not tied to the stack count. HBM background power is unchanged because it follows the fixed capacity, and the capacity per stack that fewer stacks would need (for example 48 GB with four) is not checked against any stack specification. The energy per byte read follows the generation (2.2 pJ/bit for HBM4 against 3.9 pJ/bit for HBM3).

Two further inputs were added. Peak compute is a grid field (`peak_flops`, in FLOP/s per chip) whose only value in both grids is the baseline 989 TFLOP/s; designs at different peak compute are selected separately. The chip count is a grid field (`n_chips`, 1, 2, 4 or 8, default 1): every design of a sweep is evaluated on exactly that many chips, so the chip count is a fixed system size and not a maximum, and a design whose weights and KV cache do not fit in the HBM of those chips is infeasible. With $n$ chips, HBM capacity, HBM bandwidth, SRAM capacity, SRAM bandwidth and peak compute are $n$ times the per-chip values (ideal scaling, with the weights and the KV cache spread evenly over the chips). Communication between chips is not modelled, so multi-chip speeds are upper bounds. Energy per byte and per FLOP are unchanged, while SRAM leakage and HBM background power are paid by all $n$ chips for the whole step. Area is reported per chip and is not summed over chips, and `power_w` is the total over all chips. Three columns are appended to `sweep.csv` and `best_by_budget.csv`: `peak_tflops`, `n_chips` and `area_charged_mm2`. The selection functions (best design per budget, winning class, Pareto fronts and the sensitivity analysis) consider the feasible designs of one sweep, hence of one chip count. Sweeps of different chip counts are never combined, so a winner is never chosen across different chip counts, and a speedup is always taken against the baseline design on the same number of chips. `python -m kvroofline.dse --chips 2` writes the sweep on two chips.

**Reproduction.** Every check below was run on the branch with the commands shown.

1. `python -m kvroofline.dse --grid original` gives 179,200 designs and 6,528 selections. In both `sweep.csv` and `best_by_budget.csv` the header of main is a prefix of the new header (the three appended columns are `peak_tflops`, `n_chips` and `area_charged_mm2`), and in every row (179,200 and 6,528 rows) the text of every original column equals that of main. The files are not byte-identical only because of the appended columns.
2. `python -m kvroofline.dse.sensitivity` writes a `sensitivity.csv` that is byte-identical to that of main, and its printed table and the output of `python -m kvroofline.dse.attention_report` are identical, apart from the output path in the last line.
3. The default sweep (extended grid, one chip) writes 645,120 designs, of which 417,312 are feasible, and 6,528 selections. `python -m kvroofline.dse --chips 2` writes 645,120 designs, of which 506,016 are feasible, and 7,808 selections. Compared with the extended sweep before this change (322,560 designs, nine target bandwidths), the 215,040 rows of the six configurations that both grids contain (3.35, 4.02, 6, 8, 10 and 12 TB/s) are identical in all 32 columns of the earlier file, and `best_by_budget.csv` has the same 6,528 selection keys. In 64 of the selections the chosen design differs: all are Llama-3-8B at 2K and batch 256 (compute-bound), the class of all designs together (not a single class), for the throughput and energy objectives, and in all 64 the design has the same throughput and energy per token as before. The new configuration of three HBM4 stacks (6 TB/s) ties with four HBM4 stacks (8 TB/s) on both and on the charged area (3.0 mm², the dequantization hardware), and comes first in the order of the grid. The single-class winner is the same in all 6,528 selections. Removing the area credit for the 32 MiB SRAM (below the baseline's 37.5 MiB) changes only the column `area_charged_mm2` of 92,160 rows of `sweep.csv` (those with 32 MiB), and leaves the extended `best_by_budget.csv` byte-identical; the original grid still reproduces main (item 1).
4. The map of the original grid with the default constraints equals the map of Section 4.1 in all 80 cells (winning class, speedup and whether the baseline fits), computed from the `sweep.csv` and `best_by_budget.csv` of main. The map of the extended grid with the generations HBM3 and HBM3E equals it in the same three respects, and the default map of the extended grid (all generations) equals the default map of the extended grid before this change in the winning class, speedup and binding limit of all 80 cells (Section 4.8).
5. The tests number 451 (Section 1). Those that exercised the smallest-chip-count rule and the `fits_one_chip` column were rewritten for the fixed chip count, and those that exercised target bandwidths on the extended grid for its configurations.

**Higher HBM bandwidth.** At 12 TB/s the gain of higher HBM bandwidth over the baseline is 3.58× at most (12 / 3.35 = 3.58), against 1.79× at 6 TB/s. It is 3.56× to 3.58× in all 44 workloads that fit on the baseline (28 for Llama-3-8B and 16 for Llama-3-70B), at every area budget and SRAM bandwidth, and the best HBM-only design is the 12 TB/s one (six HBM4 stacks) in all of them, computed from the `sweep.csv` and `best_by_budget.csv` of the default sweep. The gain stays at the 12 / 3.35 ratio because the HBM remains the limiter of every one of these workloads at 12 TB/s (the ridge point is then 82 FLOP/B). The cost is 16.2 mm² of added area for six HBM4 stacks.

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

At BF16, 8 Llama-3-8B and 18 Llama-3-70B workloads therefore need more than one chip and fit within 8. With the best compression, 5 and 14 workloads still need more than one chip. These workloads are shown as "does not fit" or "needed to fit" in the single-chip map. Section 4.8 shows the maps for one and for two chips side by side, as a statement about each chip count and not as a ranking across them.

### 4.7 Governing ratios, boundaries and ceilings

The closed forms of Section 4 of `docs/phase1-plan.md` are implemented in `kvroofline/analysis/` and compared with the model and with every design of the extended sweep (645,120 designs, each on the smallest chip count that holds it; this is a convention of the verification, since a sweep uses one fixed chip count; the energy and area of a design are transcribed with its HBM generation and stack count). In addition, every design at the SRAM bandwidth of 5.5 TB/s is transcribed on 2, 4 and 8 chips (161,280 designs each; largest relative error of throughput and energy per token 6.5e-16, 6.5e-16 and 6.7e-16). Assumptions as in the model: BF16 weights ($W = 2N$), $\eta = 1$ unless stated, uniform KV access, the summed two-tier bound, ideal scaling over $n$ chips, nominal cost parameters. All numbers are model predictions.

```
python -m kvroofline.analysis              # tables of this section (closed forms only)
python -m kvroofline.analysis --full       # bottleneck sequence of all formats and sparse-read budgets, as CSV
python -m kvroofline.dse.verify_analysis   # verification, about 50 s; --check exits with status 1 on a failed check
```

Figures come from the first command unless a verification section is cited in parentheses.

#### Expressions

$b$ is the KV bytes per token in BF16, $g = H_Q/H_{KV}$, $s(C)$ the stored-size factor and $f(C)$ the read fraction of the KV format. $s$ includes group metadata and the 128-token full-precision residual window; $f$ includes the dense layers and page metadata of Quest, so it has a floor (0.121 for Llama-3-8B, 0.086 for Llama-3-70B, from `ratios` at $C = 10^9$). Their definitions are in the docstring of `analysis/ratios.py`. Then $F = B\,C\,b\,s$ and $K = F f$ equal the model's values, and

$$\rho = \frac{K}{W}, \qquad \varphi = \frac{W + F}{n\,\text{Cap}}, \qquad I = \frac{B + I_{kv}\rho}{1 + \rho}, \qquad R = \frac{P}{BW}, \qquad I_{kv} = \frac{g}{s} + I_{dq},$$

with $R$ the ridge point and $I_{dq}$ the dequantization FLOP per KV byte (5.3 FLOP/B for 2-bit KIVI at 128K; the plan's $I_{kv} = g/s$ omits it, the model counts it). A workload enters through $\rho$, $\varphi$ and $B/R$; a design through the byte reduction $r = 1/(sf)$, the HBM bandwidth factor $k$, the SRAM hit share $h$ and speed ratio $q$, and $I_{kv}$. In units of $W/(n\,BW)$ the step time is $\tau = \max(\tau_c,\ 1 + \rho(1-h) + \rho h/q)$ with $\tau_c = (B + I_{kv}\rho)/R$, and $t = \tau W/(n\,BW\,\eta)$.

| Boundary | Closed form | Note |
|---|---|---|
| $C_1$ ($\rho = 1$) | $W/(B\,b\,s\,f)$ | Linear in $C$ for dense reads (Singh's crossover), piecewise quadratic for Quest |
| $C_2$ ($\varphi = 1$) | $(n\,\text{Cap} - W)/(B\,b\,s)$ | Sparse reads do not move it. Dense reads: $\rho = (n\,\text{Cap} - W)/W$ at the wall, 0.360 for Llama-3-70B on one chip, 10.96 for Llama-3-8B |
| $C_3$ | Largest published-range context | At a score kept of 0.98 or 0.95; a grid value $2048 \cdot 2^j$ |
| Compute | $\rho \le (B - R)/(R - I_{kv})$ | Needs $B > R$, as $I_{kv} \le 47.9$ FLOP/B (2-bit KIVI, Llama-3-70B, 256K) $< R$. $C_{\text{comp}}$: largest context at a given $B$. $C_\infty = W/(b\,s\,f\,(R - I_{kv}))$: above it no batch size is compute-bound. $C_\infty^{\text{fit}}$: the same for batch sizes that fit in HBM on $n$ chips |
| Switch point $\rho^*$ | $(k-1)/(1 - k/r)$, $r > k$ | Traffic ratio above which KV compression beats higher HBM bandwidth. Tends to $k - 1$ as $r$ grows; 1 only for $k = 2$ |

| Intervention | Speedup | Ceiling |
|---|---|---|
| Higher HBM bandwidth (factor $k$) | $\max(\tau_c, \tau_0)/\max(\tau_c, (1+\rho(1-h))/k + \rho h/q)$ | $\min(k, \tau_0/\tau_c)$ |
| KV compression | $(1 + \rho)/(1 + \rho/r)$ | $1 + \rho$ as $r \to \infty$ |
| Larger SRAM | $\tau_0/(1 + \rho - \rho h(1 - 1/q))$ | $h = 1$: $(1 + \rho)/(1 + \rho/q)$, at most $q$ |
| Any design at factor $k$ | One step-time expression with the changed terms substituted | $\min(k\tau_0,\ \tau_0 R/B)$ |

While the step is memory-bound, higher HBM bandwidth and KV compression multiply, $S = k(1+\rho)/(1+\rho/r)$; they interact only through the SRAM tier and the compute bound.

**Larger SRAM (dense reads only).** The SRAM serves $hK = \min(F, S_{\text{SRAM}})$ bytes, so with $x = S_{\text{SRAM}}/W$ the gain is $G = (1 + \rho - x_0(1 - 1/q))/(1 + \rho - x(1 - 1/q))$, largest at $F = S_{\text{SRAM}}$: $G_{\max} = (1 + x - x_0(1 - 1/q))/(1 + x/q)$. With sparse reads $hK = f\min(F, S_{\text{SRAM}})$, so $x$ becomes $fx$; the SRAM formulas in the code are labelled dense-only. $q$ is stated against the 3.35 TB/s baseline; against 12 TB/s HBM, three of the four SRAM bandwidths of the sweep (3.8, 5.5, 8 and 16 TB/s) have $q < 1$ (0.32, 0.46, 0.67, 1.33).

**Energy per token.** $E_{\text{tok}} = e_h W/B + k_{\text{req}}[e_h(1-h) + e_s h + e_d I_{dq}] + e_c(W + I_{\text{attn}}k_{\text{req}}) + P_{\text{static}}\,t/B$ with $k_{\text{req}} = C\,b\,s\,f$. As $B \to \infty$ the weight term and $h$ vanish and $t/B \to \max((W + I_{kv}k_{\text{req}})/P,\ k_{\text{req}}/BW)/(n\eta)$: the floor consists of KV reads, compute and a static part, which the plan's description omits and which scales with $1/\eta$. The energy reduction of compression has the Amdahl form $(w + \kappa_{\text{base}})/(w + \kappa_{\text{design}})$. Improvement per mm² and per W uses $\iota = I_{\text{HBM}}/R$, with $I_{\text{HBM}}$ counting only the KV bytes that miss SRAM (`Ratios.intensity_over_ridge` counts all); a quotient per added unit is "none" for a design that adds none or removes some. Model-side moves are in the docstring of `analysis/model_moves.py`.

#### Verification

`verify_analysis` separates three kinds of check. A **transcription check** recomputes a quantity from the same inputs and expressions as the model; agreement to rounding shows a correct transcription and does not test the model. An **independent check** reaches the quantity through the model by another route. An identity cannot fail and is not evidence.

| Quantity | Kind | Result (verification section) |
|---|---|---|
| Throughput, step times, energy terms, hit share, FLOP per HBM byte; 645,120 designs | Transcription | Largest relative error 7.8e-16 (1) |
| Energy floor against `step_energy` of `evaluate_decode` at $B = 10^9$ | Independent | 5 workloads, including $\eta = 0.5$ (745.0 mJ for Llama-3-8B, 128K), 4 chips and a compute-bound floor: at most 2.3e-8 (6) |
| $C_{\text{comp}}$ (10 values), $C_\infty$ (16) by bisection on the limiter of `evaluate_decode`, SRAM removed | Independent | Within 1 token; the baseline SRAM shifts $C_{\text{comp}}$ by 1 token (6) |
| $C_\infty^{\text{fit}}$ (32) by bisection on the smallest compute-bound batch and the model's capacity check | Independent | Fits 5% below the limit, not 5% above it, in all 32 (6) |
| $\rho^*$ by bisection on the winner of `evaluate_decode` at continuous context | Independent | $\rho/\rho^* - 1$ at the switch at most 8.8e-4 ($k = 1.79$) and 9.0e-5 ($k = 3.58$); in all grid contexts to 32K inside the published accuracy range the model winner agrees with $\rho > \rho^*$ (6) |
| KV compression speedup without SRAM, through `evaluate_decode` | Independent | 560 designs, deviation $\pm 4.4$e-16 (6) |
| Regime map against $\rho^*$ | Independent (the winner is the sweep's selection) | 0 of 80 workloads differ, for $k = 1.79$ and $3.58$ (5) |
| Improvement, finite differences | Identity, except the SRAM derivative | Derivative against the finite difference of adjacent sizes: 3.4e-5 (9) |

The remaining items are measurements. Each simplification of the closed forms changes the step time of feasible designs by at most: $s = b_{\text{eff}}/16$ (no window) 11.1%; $s = \text{bits}/16$ 33.3%; $f = k_{\text{tok}}/C$ (sparse-read budget over context) 87.9%; no attention FLOP 25.5%; no dequantization FLOP 4.5%; SRAM ignored 11.9%; overlapped instead of summed bound 17.4%; compute ignored 63.4%; $n$ chips against $n$ times one chip 1.9% (2).

**Collapse.** For the 2,640 designs that use KV compression alone, the sweep speedup lies −0.14% to +0.08% from $(1+\rho)/(1+\rho/r)$ with the exact $r$ (the definition of $r$). The spread is the SRAM tier: through `evaluate_decode` it is zero without SRAM and −0.07% to +0.04% with the baseline SRAM at 5.5 TB/s. The informative result is that the nominal $r$ (bits/16, $k_{\text{tok}}/C$) does not collapse the points: up to 50% (BF16 with Quest 1K), 37% (INT8 with Quest), 27% (2-bit KIVI), 11% (INT8) (3). The largest speedups are 7.96 (Llama-3-8B, $\rho = 8.56$, ceiling 9.56) and 1.297 (Llama-3-70B, $\rho = 0.304$, ceiling 1.304).

**Ceilings** follow from the definitions ($S \le \tau_0 \le 1 + \rho$), so only the closest approach is informative: higher HBM bandwidth 0.99999 of its ceiling (smallest 0.9945, as the SRAM bandwidth does not scale); KV compression 0.9993 of $1 + \rho$ and 0.978 of the attainable gain; larger SRAM 1.0 (reached where $F = S_{\text{SRAM}}$; 1.05022 at 1 GiB and 16 TB/s); any design 0.99986 (4).

**Regime map.** The prediction (capacity wall, then $\rho$ against $\rho^*$ with $r$ the best byte reduction of the grid) equals the map in all 80 workloads for the generations HBM3 and HBM3E (bandwidth to 6 TB/s, $k = 1.79$) and for all three generations (to 12 TB/s, $k = 3.58$). Only 28 Llama-3-8B workloads with a fitting baseline are informative; for Llama-3-70B $\rho \le 0.36$ lies below every $\rho^*$. The map confirms $\rho^*$ to within 1.2% at $k = 1.79$ (B=64, 2K) and within about 22% at $k = 3.58$ (B=256, 2K): the closest workloads have $\rho$ and $\rho^*$ differing by factors of 1.012 and 1.22. At B=256, $C_1 = 479$ lies below the grid. For Llama-3-8B, with unrestricted $r$ as the map ranks (5):

| Batch | $C_1$ | First grid context won by KV compression ($k = 1.79$) | Switch context | First grid context ($k = 3.58$) | Switch context |
|---|---|---|---|---|---|
| 1 | 122,528 | 131,072 | 101,396 | none (to 256K) | beyond the grid |
| 4 | 30,632 | 32,768 | 25,626 | 131,072 | 86,853 |
| 16 | 7,658 | 8,192 | 6,702 | 32,768 | 22,293 |
| 64 | 1,915 | 2,048 | 2,031 | 8,192 | 6,195 |
| 256 | 479 | 2,048 | 851 (below the grid) | 4,096 | 2,268 |

#### Tables

Bottleneck sequence, dense reads: $C_1$ / $C_2$ on one chip / $C_3$ at a score kept of 0.98, in tokens, and the order of the three. "-": no accuracy limit. Other formats and Quest budgets: `--full`.

| Model, batch | BF16 | INT2-KIVI |
|---|---|---|
| Llama-3-8B, 1 | 122,528 / 1,342,316 / - : C1<C2 | 652,928 / 7,158,462 / 16,384 : C3<C1<C2 |
| Llama-3-8B, 16 | 7,658 / 83,895 / - : C1<C2 | 40,288 / 446,884 / 16,384 : C3<C1<C2 |
| Llama-3-8B, 256 | 479 / 5,243 / - : C1<C2 | 1,998 / 27,410 / 16,384 : C1<C3<C2 |
| Llama-3-70B, 1 | 430,908 / 155,029 / - : C2<C1 | 2,297,622 / 826,268 / 16,384 : C3<C2<C1 |
| Llama-3-70B, 16 | 26,932 / 9,689 / - : C2<C1 | 143,081 / 51,122 / 16,384 : C3<C2<C1 |
| Llama-3-70B, 256 | 1,683 / 606 / - : C2<C1 | 8,423 / 2,675 / 16,384 : C2<C1<C3 |

Baseline ratios and ceilings (BF16, dense reads), $k = 12/3.35$:

| Workload | $\rho$ | $\varphi$ | $I/R$ | KV compression | Higher HBM bandwidth | Larger SRAM ($h = 1$) |
|---|---|---|---|---|---|---|
| Llama-3-8B, 8K, B=1 | 0.067 | 0.089 | 0.0040 | 1.067 | 3.582 | 1.0242 |
| Llama-3-8B, 32K, B=16 | 4.279 | 0.442 | 0.0212 | 5.279 | 3.582 | 1.4636 |
| Llama-3-70B, 32K, B=4 | 0.304 | 0.959 | 0.0167 | 1.304 | 3.582 | 1.1002 |

Switch point $\rho^*$ as a function of $r$, and for Llama-3-8B the best $r$ of the grid at a context inside the published accuracy range (score kept 0.98) and without the restriction. $r = 1$: no design inside the range, no switch point.

| $r$ | 4 | 6 | 8 | 16 | 40 | $\infty$ |
|---|---|---|---|---|---|---|
| $\rho^*$, $k = 1.79$ | 1.43 | 1.13 | 1.02 | 0.89 | 0.83 | 0.79 |
| $\rho^*$, $k = 3.58$ | 24.71 | 6.41 | 4.68 | 3.33 | 2.84 | 2.58 |

| Context | $r$ in range | $\rho^*$ ($k = 1.79$ / $3.58$) | $r$ unrestricted | $\rho^*$ ($k = 1.79$ / $3.58$) |
|---|---|---|---|---|
| 2,048 | 4.20 | 1.38 / 17.63 | 7.11 | 1.06 / 5.20 |
| 8,192 | 8.47 | 1.00 / 4.47 | 20.96 | 0.86 / 3.11 |
| 32,768 | 22.01 | 0.86 / 3.08 | 34.87 | 0.83 / 2.88 |
| 131,072 | 1.00 | none / none | 41.36 | 0.83 / 2.83 |

$C_\infty$ at 12 TB/s ($R = 82.4$) and the largest context at which the smallest compute-bound batch fits in HBM on 8 chips and on 1 chip, in tokens (continuous batch size; integer batch sizes lower the limit slightly):

| Model | KV format | $C_\infty$ | 8 chips | 1 chip |
|---|---|---|---|---|
| Llama-3-8B | BF16 | 1,563 | 1,545 | 1,425 |
| Llama-3-8B | 2-bit KIVI + Quest 1K | 87,963 | 77,841 | 41,270 |
| Llama-3-70B | BF16 | 5,790 | 5,206 | 1,419 |
| Llama-3-70B | 2-bit KIVI + Quest 1K | 764,033 | 199,537 | 9,169 |

Capacity wall $C_2$ by chip count (batch 16, 192 GB per chip), in tokens:

| Model | KV format | 1 chip | 2 chips | 4 chips | 8 chips |
|---|---|---|---|---|---|
| Llama-3-8B | BF16 | 83,895 | 175,447 | 358,553 | 724,764 |
| Llama-3-8B | INT2-KIVI | 446,884 | 935,165 | 1,911,728 | 3,864,853 |
| Llama-3-70B | BF16 | 9,689 | 46,310 | 119,553 | 266,037 |
| Llama-3-70B | INT2-KIVI | 51,122 | 246,434 | 637,059 | 1,418,309 |

Larger SRAM: hit share $h$ needed for a gain $G$ over a baseline without SRAM, and the SRAM size at $q = 4.78$ (16 TB/s). "none": not reachable even at $h = 1$.

| Workload | $\rho$ | $G$ | $h$ at $q = 1.64$ | $h$ at $q = 4.78$ | $q$ needed at $h = 1$ | SRAM size at $q = 4.78$ |
|---|---|---|---|---|---|---|
| Llama-3-8B, 32K, B=16 | 4.28 | 1.2 | 0.53 | 0.26 | 1.26 | 16.6 GiB |
| Llama-3-8B, 32K, B=16 | 4.28 | 2.0 | none | 0.78 | 2.61 | 49.9 GiB |
| Llama-3-70B, 32K, B=4 | 0.30 | 1.2 | none | 0.90 | 3.50 | 36.2 GiB |
| Llama-3-70B, 32K, B=4 | 0.30 | 2.0 | none | none | none | none |

Improvement per added mm² and per added W over the baseline, Llama-3-8B, 32K, B=16, SRAM bandwidth 5.5 TB/s (closed-form designs; 4.8 TB/s is a bandwidth of the original grid, realized with five HBM3E stacks). $S$ is the speedup, $\iota$ gain the ratio of $I_{\text{HBM}}/R$ of the design to that of the baseline, $dA$ the added area, $dP$ the change in average power, $dE$ the change in energy per token (mJ). "none": no area or power added, or some removed.

| Design | $S$ | $\iota$ gain | $dA$ (mm²) | $dP$ (W) | $(S-1)$ per mm² | $dE$ per mm² | $d\iota$ per W |
|---|---|---|---|---|---|---|---|
| HBM 4.8 TB/s (5 HBM3E) | 1.433 | 1.433 | 0.0 | 17.1 | none | none | 0.000537 |
| HBM 8 TB/s (4 HBM4) | 2.387 | 2.388 | -16.2 | 56.9 | none | none | 0.000518 |
| HBM 12 TB/s (6 HBM4) | 3.579 | 3.582 | 16.2 | 145.0 | 0.159 | -5.47 | 0.000379 |
| INT4 | 2.248 | 2.538 | 3.0 | 22.9 | 0.416 | -33.8 | 0.00143 |
| Quest 1K | 3.212 | 1.801 | 0.0 | 12.0 | none | none | 0.00142 |
| 2-bit KIVI + Quest 1K | 4.702 | 2.728 | 3.0 | 25.8 | 1.23 | -52.7 | 0.00142 |
| SRAM +1 GiB | 1.005 | 1.012 | 355.1 | 29.0 | 1.35e-05 | 0.126 | 9.06e-06 |

The $\iota$ gain equals $S$ for higher HBM bandwidth. For quantization it exceeds $S$ because dequantization adds FLOPs and so inflates $I/R$ (2.54 against 2.25 for INT4); for sparse reads it is below $S$ because attention FLOPs are removed (1.80 against 3.21).

#### Answers to the questions of the plan

1. **Why does higher HBM bandwidth win at short context and small batch, and why is its gain 1.8×?** While the step is memory-bound $S = k$, whereas compression gains at most $1 + \rho$: 1.067 for Llama-3-8B at 8K and B=1. The 1.8× is $k = 6/3.35 = 1.79$, the top of the original grid. At the stack limit $k = 3.58$; in the sweep $S$ divided by its ceiling lies between 0.9945 and 1.0.
2. **Why does KV compression win at long context or large batch, and where is the boundary?** The regimes are limit-based ($C_1$, $C_2$). Compression beats higher HBM bandwidth above $\rho^*$ and is needed where $C > C_2$. Inside the published accuracy range, $\rho^*$ for Llama-3-8B at 2K to 32K is 0.86 to 1.38 at $k = 1.79$ and 3.1 to 17.6 at $k = 3.58$; above 32K there is none. Unrestricted: 0.83 to 1.06 and 2.8 to 5.2.
3. **Why does Llama-3-70B gain less from compression than Llama-3-8B?** At equal $C \cdot B$ the traffic ratio of Llama-3-70B is 0.284 times that of Llama-3-8B ($b$ is 2.50 times and $W$ 8.79 times larger), and the ceiling is $1 + \rho$. The sweep maxima are 1.297 (at $\rho = 0.304$) and 7.96 (at $\rho = 8.56$).
4. **Why is the SRAM gain at most 1.05×, and what would raise it?** For 1 GiB and Llama-3-8B, $x = 0.067$ and $G_{\max} = 1.0502$ at $q = 4.78$, the sweep maximum. The 1.65 ceiling is $G_{\max}$ at $x = 1$, $q = 4.78$: $S_{\text{SRAM}} = W = 16.1$ GB, about 5,500 mm² at 0.36 mm² per MiB. With the whole cache in SRAM the gain is $(1+\rho)/(1+\rho/q)$: 2.78 for Llama-3-8B, 32K, B=16, and at most $q$.
5. **Why does energy per token reach a floor as batch grows?** The weight term falls as $1/B$; KV reads, compute and their static energy are paid per request. For Llama-3-8B at 128K in BF16 the floor is 670.6 mJ (KV 536.0, compute 60.2, static 74.4). It is approached within 1.3% at B=64 on 8 chips (679.4 mJ); 672.8 mJ at B=256 is not feasible (cache 4.00 TiB, 8 chips hold 1.40 TiB).
6. **Why does area not separate designs, and which limit does?** In this cost model an HBM stack adds 16.2 mm² (PHY and controller; 8 TB/s has one stack fewer than the baseline), dequantization 3 mm² and sparse reads none; only larger SRAM costs area (355 mm² per GiB). No area budget of 50 to 400 mm² separates designs: a property of the cost model. $C_2$, the stack limit (which sets $k$) and $C_3$ do.
7. **In which order do the limits bind as context grows?** It depends on model, KV format and batch size (table). Llama-3-8B in BF16: $C_1 < C_2$. Llama-3-70B in BF16: $C_2 < C_1$ at every batch size, so on one chip it has no KV-traffic-bound regime ($\rho = 0.360$ at the wall). With 2-bit KIVI, $C_3$ binds first at small batch size (B=1 and 16) and $C_1$ first at B=256 for Llama-3-8B.
8. **Where does the premise of the problem statement hold?** A step is compute-bound only if $B > R$ and $\rho$ is small; the shift to KV-traffic-bound occurs at $C_{\text{comp}}$ (144 to 3,926 tokens at B=256, for the HBM bandwidths of 5 to 12 TB/s at which designs of the sweep are compute-bound). On the baseline ($R = 295$) it never occurs in the grid. Of 9,829 compute-bound designs, 2,383 are feasible on one chip, 6,522 on 2 to 8 (upper bounds, no communication), 924 on none; capacity cuts $C_\infty$ (table).
9. **Which design wins in each workload under constraints, and which limit binds it?** Answered by the regime maps of Section 4.8.

**Differences from the plan and from `MAIN.md`.** The plan was corrected in the same change; the items record what the results contradicted.

- An earlier version of plan Section 4.3 stated that speedups do not multiply. Higher HBM bandwidth and KV compression multiply while memory-bound: Llama-3-8B, 32K, B=16, 2-bit KIVI with Quest 1K at 12 TB/s gives 16.833 against a product of 16.830. At 2K and B=256 the compressed step is compute-bound: 5.804 against 11.802.
- An earlier version of plan Section 4.2 stated that long context is never compute-bound. The statement was imprecise: it requires $B > R$, and $C_\infty$ ranges from 1,563 tokens (Llama-3-8B, BF16, 12 TB/s) to 764,033, limited by capacity as above.
- Plan check 5 expected the winner to change at $C_1$. This holds for the original grid; in the extended grid the switch is at $\rho^*$: 3.1 to 17.6 inside the published accuracy range (Llama-3-8B, 2K to 32K), 2.84 to 4.74 unrestricted (B=4 to 256).
- The plan's factor of about 17 between attention and weight FLOPs for Llama-3-8B at 128K is 4.28 (BF16, dense reads, `ratios`).
- `MAIN.md` stated that decode is memory-bound at every batch size; this holds for the baseline chip, while the 9,829 compute-bound designs have HBM bandwidth of 5 TB/s or more.
- `MAIN.md` stated at most 1.05× for larger SRAM (the grid's largest SRAM and SRAM bandwidth; ceiling 1.65 at $x = 1$) and 673 mJ at B=256 (not feasible; floor 670.6 mJ).

### 4.8 Regime maps under constraints

A regime map gives, for every workload, the winning design under a set of constraints and the limit that binds it (`kvroofline/dse/maps.py`, command `python -m kvroofline.dse.maps`). The SRAM bandwidth is 5.5 TB/s as in Section 4.1, and all speeds are model predictions at $\eta = 1$. A constraint set is a choice of values of the constraints, named by what it allows (HBM3 only, up to HBM3E, up to HBM4), not by a hardware roadmap. Every count quoted here is printed by `python -m kvroofline.dse.maps --summary` (about 30 seconds; S1 to S9 below are the sections of its output); further definitions are in the docstring of `maps.py`.

**Constraints.** All are optional.

| Constraint | Default | Effect |
|---|---|---|
| Area budget | 100 mm² | Excludes designs charged more added area per chip. Less SRAM or fewer HBM stacks than the baseline give no credit in the budget, and the reported `added_area_mm2` keeps its sign. A negative budget is rejected |
| Maximum HBM stacks | 6 | Configurations with more stacks are not available |
| Allowed HBM generations | HBM3, HBM3E, HBM4 | On the extended grid every configuration (generation and stack count) of an allowed generation within the stack limit is available. On the original grid (`--grid original`) a bandwidth is realized with the oldest allowed generation that reaches it |
| Chip count | 1 | Every design is evaluated on exactly 1, 2, 4 or 8 chips; one map never mixes chip counts |
| Power cap per chip | none | Excludes designs whose average power (step energy over step time and chip count) exceeds it |
| Peak compute per chip | 989 TFLOP/s | Sets the ridge point; the energy per FLOP stays the H100 value |

An optional speed target (minimum decode tokens per second per request) excludes slower designs. The rankings are throughput, energy per token and energy-delay product, each with or without the restriction to the published accuracy range (score kept 0.98). Ties are broken by energy per token (throughput ranking) or throughput (the others), then by the charged area.

**Cell content.** A cell shows the winning class (the single class among KV compression, larger SRAM and higher HBM bandwidth whose best design ranks highest, or "combo"), the ranked metric relative to the baseline on the same chips (speedup, or the energy or energy-delay ratio for the other rankings), the binding limit of the winner and, where it ranks higher, the best combined design, that is, the best design over all classes. The binding limit is found by lifting in turn each limit in force (published range, area budget, stack limit, generation set, power cap); the one whose lifting improves the winner most is binding. If none does, it is capacity when BF16 with dense reads does not fit, and otherwise the resource that sets the step time (HBM bandwidth, SRAM, compute) or, for the energy rankings, the largest energy term. An empty cell says why (does not fit, no design allowed, none within range, target not reachable, the last with the limit of the fastest design).

**Designs below the baseline.** On the extended grid every HBM configuration other than the baseline's five HBM3 stacks is higher HBM bandwidth, so a compressed design on fewer stacks is a combination of classes. A design with less HBM bandwidth than the baseline (below 3.35 TB/s) competes only when a power cap is set or the allowed generations and the stack limit exclude the baseline's HBM; otherwise it is excluded, and a cell won by such a design is marked "below base". A design that is below the baseline only in SRAM (32 MiB against 37.5 MiB) never competes (limitations). The maps below contain no below-baseline cell.

**Constraint sets and maps.** One chip, 100 mm² and six stacks, with the generations HBM3 (bandwidths up to 4.02 TB/s), HBM3 and HBM3E (6 TB/s), and all three (12 TB/s), and the second set on two chips. The commands are `python -m kvroofline.dse.maps --range both` with `--generations HBM3`, with `--generations HBM3,HBM3E`, with neither, and with `--generations HBM3,HBM3E --chips 2`. Each table cell is the winning class (H higher HBM bandwidth, K KV compression), its speedup, and after a slash the speedup of the best combined design where it is higher; `K*` means compression is needed to fit (no ratio), `-` does not fit, `n` no design within the published range.

**HBM3 only, no accuracy restriction**

| Context | 8B B=1 | 8B B=4 | 8B B=16 | 8B B=64 | 8B B=256 | 70B B=1 | 70B B=4 | 70B B=16 | 70B B=64 | 70B B=256 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2K | H1.2/1.2 | H1.2/1.3 | K1.2/1.5 | K1.8/2.2 | K3.3/4.0 | H1.2/1.2 | H1.2/1.2 | H1.2/1.3 | K1.3/1.5 | K* |
| 4K | H1.2/1.2 | H1.2/1.3 | K1.5/1.8 | K2.7/3.2 | K5.8/7.0 | H1.2/1.2 | H1.2/1.2 | H1.2/1.4 | K* | - |
| 8K | H1.2/1.3 | K1.3/1.5 | K2.0/2.4 | K4.4/5.3 | K* | H1.2/1.2 | H1.2/1.3 | K1.3/1.5 | K* | - |
| 16K | H1.2/1.4 | K1.5/1.8 | K2.9/3.5 | K7.4/8.8 | K* | H1.2/1.2 | H1.2/1.4 | K* | - | - |
| 32K | K1.3/1.5 | K2.0/2.4 | K4.7/5.6 | K* | - | H1.2/1.3 | K1.3/1.6 | K* | - | - |
| 64K | K1.5/1.8 | K3.0/3.6 | K7.8/9.4 | K* | - | H1.2/1.4 | K* | - | - | - |
| 128K | K2.0/2.4 | K4.8/5.7 | K* | - | - | K1.3/1.6 | K* | - | - | - |
| 256K | K3.0/3.6 | K8.0/9.6 | K* | - | - | K* | - | - | - | - |

**HBM3 only, published accuracy range**

| Context | 8B B=1 | 8B B=4 | 8B B=16 | 8B B=64 | 8B B=256 | 70B B=1 | 70B B=4 | 70B B=16 | 70B B=64 | 70B B=256 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2K | H1.2/1.2 | H1.2/1.3 | H1.2/1.4 | K1.6/2.0 | K2.6/3.1 | H1.2/1.2 | H1.2/1.2 | H1.2/1.3 | K1.2/1.5 | K* |
| 4K | H1.2/1.2 | H1.2/1.3 | K1.4/1.7 | K2.2/2.6 | K3.4/4.1 | H1.2/1.2 | H1.2/1.2 | H1.2/1.3 | K* | - |
| 8K | H1.2/1.3 | K1.2/1.5 | K1.8/2.2 | K3.5/4.2 | K* | H1.2/1.2 | H1.2/1.3 | K1.3/1.5 | K* | - |
| 16K | H1.2/1.3 | K1.5/1.8 | K2.7/3.3 | K6.0/7.2 | K* | H1.2/1.2 | H1.2/1.4 | K* | - | - |
| 32K | K1.3/1.5 | K2.0/2.4 | K4.4/5.3 | K* | - | H1.2/1.3 | K1.3/1.5 | K* | - | - |
| 64K | H1.2/1.2 | H1.2/1.2 | H1.2/1.2 | n | - | H1.2/1.2 | n | - | - | - |
| 128K | H1.2/1.2 | H1.2/1.2 | n | - | - | H1.2/1.2 | n | - | - | - |
| 256K | H1.2/1.2 | H1.2/1.2 | n | - | - | n | - | - | - | - |

**Up to HBM3E, no accuracy restriction**

| Context | 8B B=1 | 8B B=4 | 8B B=16 | 8B B=64 | 8B B=256 | 70B B=1 | 70B B=4 | 70B B=16 | 70B B=64 | 70B B=256 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2K | H1.8/1.8 | H1.8/1.9 | H1.8/2.2 | K1.8/3.2 | K3.3/5.8 | H1.8/1.8 | H1.8/1.8 | H1.8/1.9 | H1.8/2.2 | K* |
| 4K | H1.8/1.8 | H1.8/2.0 | H1.8/2.6 | K2.7/4.8 | K5.8/10.4 | H1.8/1.8 | H1.8/1.9 | H1.8/2.0 | K* | - |
| 8K | H1.8/1.9 | H1.8/2.2 | K2.0/3.5 | K4.4/7.9 | K* | H1.8/1.8 | H1.8/1.9 | H1.8/2.3 | K* | - |
| 16K | H1.8/2.0 | H1.8/2.7 | K2.9/5.2 | K7.4/13.2 | K* | H1.8/1.9 | H1.8/2.1 | K* | - | - |
| 32K | H1.8/2.3 | K2.0/3.6 | K4.7/8.4 | K* | - | H1.8/1.9 | H1.8/2.3 | K* | - | - |
| 64K | H1.8/2.7 | K3.0/5.3 | K7.8/14.0 | K* | - | H1.8/2.1 | K* | - | - | - |
| 128K | K2.0/3.6 | K4.8/8.6 | K* | - | - | H1.8/2.3 | K* | - | - | - |
| 256K | K3.0/5.4 | K8.0/14.3 | K* | - | - | K* | - | - | - | - |

**Up to HBM3E, published accuracy range**

| Context | 8B B=1 | 8B B=4 | 8B B=16 | 8B B=64 | 8B B=256 | 70B B=1 | 70B B=4 | 70B B=16 | 70B B=64 | 70B B=256 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2K | H1.8/1.8 | H1.8/1.9 | H1.8/2.1 | H1.8/3.0 | K2.6/4.7 | H1.8/1.8 | H1.8/1.8 | H1.8/1.9 | H1.8/2.2 | K* |
| 4K | H1.8/1.8 | H1.8/2.0 | H1.8/2.5 | K2.2/3.9 | K3.4/6.1 | H1.8/1.8 | H1.8/1.8 | H1.8/2.0 | K* | - |
| 8K | H1.8/1.9 | H1.8/2.2 | K1.8/3.3 | K3.5/6.3 | K* | H1.8/1.8 | H1.8/1.9 | H1.8/2.3 | K* | - |
| 16K | H1.8/2.0 | H1.8/2.6 | K2.7/4.9 | K6.0/10.8 | K* | H1.8/1.9 | H1.8/2.0 | K* | - | - |
| 32K | H1.8/2.2 | K2.0/3.5 | K4.4/7.9 | K* | - | H1.8/1.9 | H1.8/2.3 | K* | - | - |
| 64K | H1.8 | H1.8 | H1.8 | n | - | H1.8 | n | - | - | - |
| 128K | H1.8 | H1.8 | n | - | - | H1.8 | n | - | - | - |
| 256K | H1.8 | H1.8 | n | - | - | n | - | - | - | - |

**Up to HBM4, no accuracy restriction**

| Context | 8B B=1 | 8B B=4 | 8B B=16 | 8B B=64 | 8B B=256 | 70B B=1 | 70B B=4 | 70B B=16 | 70B B=64 | 70B B=256 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2K | H3.6/3.6 | H3.6/3.8 | H3.6/4.4 | H3.6/6.4 | H3.6/5.8 | H3.6/3.6 | H3.6/3.6 | H3.6/3.8 | H3.6/4.5 | K* |
| 4K | H3.6/3.7 | H3.6/4.0 | H3.6/5.3 | H3.6/9.7 | K5.8/10.4 | H3.6/3.6 | H3.6/3.7 | H3.6/4.1 | K* | - |
| 8K | H3.6/3.8 | H3.6/4.5 | H3.6/7.0 | K4.4/15.7 | K* | H3.6/3.6 | H3.6/3.8 | H3.6/4.6 | K* | - |
| 16K | H3.6/4.0 | H3.6/5.4 | H3.6/10.5 | K7.4/26.4 | K* | H3.6/3.7 | H3.6/4.1 | K* | - | - |
| 32K | H3.6/4.5 | H3.6/7.2 | K4.7/16.8 | K* | - | H3.6/3.8 | H3.6/4.6 | K* | - | - |
| 64K | H3.6/5.4 | H3.6/10.7 | K7.8/28.1 | K* | - | H3.6/4.1 | K* | - | - | - |
| 128K | H3.6/7.2 | K4.8/17.1 | K* | - | - | H3.6/4.6 | K* | - | - | - |
| 256K | H3.6/10.7 | K8.0/28.5 | K* | - | - | K* | - | - | - | - |

**Up to HBM4, published accuracy range**

| Context | 8B B=1 | 8B B=4 | 8B B=16 | 8B B=64 | 8B B=256 | 70B B=1 | 70B B=4 | 70B B=16 | 70B B=64 | 70B B=256 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2K | H3.6/3.6 | H3.6/3.7 | H3.6/4.3 | H3.6/5.9 | H3.6/5.6 | H3.6/3.6 | H3.6/3.6 | H3.6/3.8 | H3.6/4.4 | K* |
| 4K | H3.6/3.7 | H3.6/3.9 | H3.6/4.9 | H3.6/7.7 | H3.6/9.5 | H3.6/3.6 | H3.6/3.7 | H3.6/4.0 | K* | - |
| 8K | H3.6/3.8 | H3.6/4.4 | H3.6/6.6 | H3.6/12.5 | K* | H3.6/3.6 | H3.6/3.8 | H3.6/4.5 | K* | - |
| 16K | H3.6/4.0 | H3.6/5.3 | H3.6/9.8 | K6.0/21.5 | K* | H3.6/3.7 | H3.6/4.1 | K* | - | - |
| 32K | H3.6/4.5 | H3.6/7.1 | K4.4/15.8 | K* | - | H3.6/3.8 | H3.6/4.6 | K* | - | - |
| 64K | H3.6 | H3.6 | H3.6 | n | - | H3.6 | n | - | - | - |
| 128K | H3.6 | H3.6 | n | - | - | H3.6 | n | - | - | - |
| 256K | H3.6 | H3.6 | n | - | - | n | - | - | - | - |

**Up to HBM3E on two chips, no accuracy restriction**

| Context | 8B B=1 | 8B B=4 | 8B B=16 | 8B B=64 | 8B B=256 | 70B B=1 | 70B B=4 | 70B B=16 | 70B B=64 | 70B B=256 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2K | H1.8/1.8 | H1.8/1.9 | H1.8/2.2 | K1.8/3.2 | K3.3/5.8 | H1.8/1.8 | H1.8/1.8 | H1.8/1.9 | H1.8/2.2 | K1.9/2.5 |
| 4K | H1.8/1.8 | H1.8/2.0 | H1.8/2.6 | K2.7/4.8 | K5.8/10.4 | H1.8/1.8 | H1.8/1.9 | H1.8/2.0 | H1.8/2.8 | K* |
| 8K | H1.8/1.9 | H1.8/2.2 | K2.0/3.5 | K4.4/7.8 | K10.0/17.9 | H1.8/1.8 | H1.8/1.9 | H1.8/2.3 | K2.1/3.8 | K* |
| 16K | H1.8/2.0 | H1.8/2.7 | K2.9/5.2 | K7.4/13.2 | K* | H1.8/1.9 | H1.8/2.1 | H1.8/2.8 | K* | - |
| 32K | H1.8/2.2 | K2.0/3.6 | K4.7/8.4 | K12.2/21.8 | K* | H1.8/1.9 | H1.8/2.3 | K2.2/3.9 | K* | - |
| 64K | H1.8/2.7 | K3.0/5.3 | K7.8/14.0 | K* | - | H1.8/2.1 | H1.8/2.8 | K* | - | - |
| 128K | K2.0/3.6 | K4.8/8.6 | K12.8/22.9 | K* | - | H1.8/2.3 | K2.2/3.9 | K* | - | - |
| 256K | K3.0/5.4 | K8.0/14.3 | K* | - | - | H1.8/2.9 | K* | - | - | - |

**Up to HBM3E on two chips, published accuracy range**

| Context | 8B B=1 | 8B B=4 | 8B B=16 | 8B B=64 | 8B B=256 | 70B B=1 | 70B B=4 | 70B B=16 | 70B B=64 | 70B B=256 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2K | H1.8/1.8 | H1.8/1.9 | H1.8/2.1 | H1.8/3.0 | K2.6/4.7 | H1.8/1.8 | H1.8/1.8 | H1.8/1.9 | H1.8/2.2 | H1.8/2.5 |
| 4K | H1.8/1.8 | H1.8/2.0 | H1.8/2.5 | K2.2/3.9 | K3.4/6.1 | H1.8/1.8 | H1.8/1.8 | H1.8/2.0 | H1.8/2.5 | K* |
| 8K | H1.8/1.9 | H1.8/2.2 | K1.8/3.3 | K3.5/6.3 | K6.0/10.7 | H1.8/1.8 | H1.8/1.9 | H1.8/2.3 | K1.9/3.5 | K* |
| 16K | H1.8/2.0 | H1.8/2.6 | K2.7/4.9 | K6.0/10.8 | K* | H1.8/1.9 | H1.8/2.0 | H1.8/2.8 | K* | - |
| 32K | H1.8/2.2 | K2.0/3.5 | K4.4/7.9 | K10.2/18.2 | K* | H1.8/1.9 | H1.8/2.3 | K2.1/3.8 | K* | - |
| 64K | H1.8 | H1.8 | H1.8 | n | - | H1.8 | H1.8 | n | - | - |
| 128K | H1.8 | H1.8 | H1.8 | n | - | H1.8 | H1.8 | n | - | - |
| 256K | H1.8 | H1.8 | n | - | - | H1.8 | n | - | - | - |

**Counts** (throughput ranking; S1 to S3). Of 80 workloads, 22 do not fit on one chip (13 on two). Compression is forced by capacity in 14 of the others (12 on two chips), and in 8 within the published range (6 on two chips), so the contest between higher HBM bandwidth and KV compression takes place in 44 workloads (55 on two chips).

| Constraint set | Wins without restriction, all (HBM / KV) | Contested (HBM / KV) | Wins in published range, all (HBM / KV) | Contested (HBM / KV) | Combined faster than winner (all / range) | Median combined speedup |
|---|---|---|---|---|---|---|
| HBM3 only | 18 / 40 | 18 / 26 | 27 / 25 | 27 / 17 | 44 / 44 | 1.53× |
| Up to HBM3E | 28 / 30 | 28 / 16 | 35 / 17 | 35 / 9 | 44 / 35 | 2.28× |
| Up to HBM4 | 37 / 21 | 37 / 7 | 42 / 10 | 42 / 2 | 44 / 35 | 4.56× |
| Up to HBM3E, 2 chips | 32 / 35 | 32 / 23 | 42 / 19 | 42 / 13 | 55 / 42 | 2.70× |

**Findings.**

1. **The generation set decides the winner through the bandwidth it reaches (S1, S2, S4).** Higher HBM bandwidth gains the bandwidth ratio of the top of the set: 1.20× at 4.02 TB/s, 1.79× at 6 TB/s and 3.57× to 3.58× at 12 TB/s. Where KV compression wins a contested workload its median speedup is 2.01×, 3.14× and 5.80×. Moving from HBM3 only to up to HBM3E changes 10 workloads from KV compression to higher HBM bandwidth, and from up to HBM3E to up to HBM4 a further 9 (8 and 7 within the published range). The binding limit of the first two sets is the generation set in 37 workloads, HBM bandwidth in 7 and capacity in 14; for up to HBM4 it is HBM bandwidth in 44 and capacity in 14. The map of up to HBM3E equals Section 4.1 in the winning class, the speedup and whether the baseline fits in all 80 workloads, as does the original grid with the default constraints.
2. **The best combined design is faster than the class winner (S3).** In all 44 contested workloads of each one-chip set the combined design is faster, with a median factor of 1.20, 1.27 and 1.27 (maxima 1.20, 1.79 and 3.58). For up to HBM4 it is KV compression together with higher HBM bandwidth in all 44, with a median speedup of 4.56× (3.60× to 28.5×) against 3.58× for the winner. The map states which single class to prefer, and the combined design what combining classes reaches, at the power of finding 5.
3. **The published accuracy range (S7)** leaves 6 workloads without a design (`n` in the maps) and is the binding limit of 15 more (16 on two chips). Among the workloads with a design in both maps (52), the winning class differs in 9, 7, 5 and 10 (HBM3 only, up to HBM3E, up to HBM4, two chips) and the throughput of the restricted winner relative to the unrestricted one has a median of 0.98, 1.00, 1.00 and 1.00 up to 32K (minimum 0.58 to 0.60) and 0.40, 0.60, 1.00 and 0.83 above 32K (minimum 0.14 to 0.45).
4. **One chip or two (S8).** The winning class differs in 4 of the 58 workloads that have a design on both: Llama-3-70B at 4K with batch 64, at 16K with batch 16, at 64K with batch 4 and at 256K with batch 1. There KV compression wins on one chip and higher HBM bandwidth on two, with 2.25× to 2.32× the throughput and 9.1%, 19.2%, 24.5% and 26.2% more energy per token. These ratios assume ideal scaling, no cost or area for the second chip and BF16 needing no accuracy evidence, whereas the one-chip design may lie outside the published range; they are upper bounds on the benefit of the second chip. Of the 22 workloads that do not fit on one chip, 9 have a KV-compression design on two. Within the published range the class differs in 3 of 52 (throughput 2.08×, 2.52× and 2.31×, energy +5.1%, +2.2% and +15.6%), and 4 workloads without a design on one chip are won by higher HBM bandwidth on two.
5. **Power (S5).** The power figures are statements of the model: the compute energy per FLOP (0.71 pJ, the H100 TDP over its peak rate) is an upper bound that may include HBM power, and the static power of the compute die is not modelled. None of the 458 winners of the throughput maps exceeds 700 W per chip (maximum 669 W). With `--power-cap 700` the up-to-HBM4 set has the same winning design and binding limit in all 58 workloads. In up to HBM4 the best combined designs reach 850 W (901 W within the published range), and 11 of the 58 combined designs exceed 700 W (8 of 52 within the range; 1 and 1 for HBM3 only, 5 and 2 for up to HBM3E), so the cap of 700 W changes the combined design in those 11. Caps of 500, 300 and 200 W make the power cap the binding limit of 5, 14 and 47 workloads. With a cap, designs with less HBM bandwidth than the baseline compete, and 1, 1 and 6 workloads are won by one (at 200 W, two of them at 0.90× the baseline throughput).
6. **Other rankings (S6).** Energy per token changes the winning class of the throughput ranking in 13, 5, 8 and 9 workloads (13, 3, 6 and 6 within the range) and the energy-delay product in 5, 0, 4 and 3 (3, 1, 3 and 2), for HBM3 only, up to HBM3E, up to HBM4 and two chips, always from higher HBM bandwidth to KV compression. For up to HBM4 by energy per token the winners use six HBM4 stacks (29 workloads, whose shorter step lowers the static energy) or the baseline's five HBM3 stacks (29, KV compression).
7. **Area budget and SRAM bandwidth (S9).** The maps of up to HBM4 are identical in winning class and design at area budgets of 50, 200 and 400 mm² and at SRAM bandwidths of 3.8, 8 and 16 TB/s.

**Limitations.** Each speedup is against the baseline on the same chip count: n chips with five HBM3 stacks, whichever generations are allowed. HBM capacity is fixed at 192 GB per chip whatever the stack count (the capacity per stack that fewer stacks would need is not checked), and added area is relative to the baseline's five stacks. The SRAM bandwidth of the maps (5.5 TB/s) is below the HBM bandwidth at 6 TB/s and above; the winning classes are the same at 3.8, 8 and 16 TB/s. The energy per FLOP does not change with peak compute, and the power cap applies to average power. The binding limit lifts one limit at a time, so two limits that bind only together are reported as "constraints together". The 32 MiB SRAM, the only size below the baseline's 37.5 MiB, never competes: at 12 TB/s of HBM it is marginally faster than the baseline SRAM (less SRAM leaves more KV traffic to the faster HBM), so admitting it would turn winners under a non-binding power cap into "below base" cells and would make the best design fall slightly when the baseline's HBM becomes allowed. The class winner is the best single-class design and can fall when a constraint is relaxed: with at most 4 stacks no single class has a design in Llama-3-8B at 32K with batch 64 and a combination wins at 21,382 tokens/s, whereas with 5 stacks KV compression wins at 8,956 tokens/s while the combined design rises from 21,382 to 26,726 tokens/s (`tests/test_maps.py`). Relaxing the generations or the stack limit never worsens the best combined design in any workload, for any ranking, with or without a power cap (`tests/test_maps.py`).

### 4.9 Model breadth (Phase 2)

Phase 2 extends the model from two dense GQA models to 20 models from 1B to 671B parameters: dense GQA and MHA, sliding-window and local-global, mixture of experts (MoE), multi-head latent attention (MLA) and hybrid linear attention, with FP8 weights, an FP8 KV format and speculative decoding ([`docs/phase2-plan.md`](docs/phase2-plan.md); configurations and their sources in [`docs/phase2-model-configs.md`](docs/phase2-model-configs.md)). The models of Phases 0 and 1 reproduce every earlier output exactly. All speeds are model predictions at $\eta = 1$.

```
python -m kvroofline.analysis.phase2           # closed-form tables of every model (results/phase2_tables/)
python -m kvroofline.dse.phase2                # regime maps of every model and the cross-model summary (about 2 minutes)
python -m kvroofline.dse.phase2_sensitivity    # FP8 weights, speculative decoding, MoE routing skew, all rankings (about 15 minutes)
python -m kvroofline.dse.phase2 --direct-evidence --out results/phase2_direct   # accuracy evidence of each model only
python -m kvroofline.dse.verify_phase2         # verification of this section (about 6 minutes); --check exits with status 1 on a failed check
```

#### Expressions

A model is a list of layer groups (attention with an optional window, latent, recurrent) and an optional MoE. Per step, $W_r(B)$ is the weight bytes read and $W_s$ the weight bytes stored; $K$ the KV bytes read and $F$ the KV footprint; $S$ the recurrent state of the batch, read and written once ($K_{\text{rec}} = 2S$); $n_v = n + 1$ the positions verified per request under speculative decoding; $\nu = 2N_{\text{act}}/W_r$ the dense FLOP per weight byte read per token (1 for dense BF16 models, 2 with FP8 weights, below 1 for MoE). The Phase 1 ratios become

$$\rho = \frac{K + K_{\text{rec}}}{W_r(B)}, \qquad \varphi = \frac{W_s + F + S}{n\,\text{Cap}}, \qquad I = \frac{n_v B \nu + I_{kv}\rho}{1 + \rho},$$

and reduce to Phase 1 for a uniform dense model ($W_r = W_s = W$, $S = 0$, $n_v = \nu = 1$). Model features enter only through these terms:

| Feature | Term it changes | Expression |
|---|---|---|
| GQA and MHA | $b$, $I_{kv}$ | $b = 4 L H_{KV} D_h$ bytes per token in BF16, $I_{kv} = (H_Q/H_{KV})/s$; MHA has $I_{kv} = 1/s$ |
| MLA (with weight absorption) | $b$, $I_{kv}$ | $b = 2L(d_c + d_r)$, $I_{kv} = H(4d_c + 2d_r)/(2(d_c + d_r)s)$: 241.8 FLOP/B for DeepSeek-V3 in BF16 |
| MoE | $W_r(B)$, $\nu$ | $W_r = p_w(N_{sh} + N_e \sum_i [1 - (1 - q_i)^B])$, $q_i = k/E$ for uniform routing; $W_s = p_w N_{\text{tot}}$ |
| Sliding window | $K$, $F$ | A windowed layer holds $\min(C, C_w)$ tokens; $\rho$ is bounded when every layer is windowed |
| Hybrid | $K_{\text{rec}}$, $S$ | A constant $2BL_{\text{rec}}S_{\text{rec}}$ added to the traffic, independent of $C$ |
| FP8 weights | $W_r$, $W_s$, $\nu$ | $p_w = 1$: $\rho$ doubles at fixed $C \cdot B$, $C_1$ halves, $\nu$ doubles |
| FP8 KV | $s$ | $s = 1/2$, no metadata or full-precision window |
| Speculative decoding | $n_v$, $W_r$, tokens | FLOPs $\times n_v$ at the same KV bytes; $\tau = (1 - a^{n+1})/(1 - a)$ tokens per step; an MoE routes all $B n_v$ positions |

The interventions keep their Phase 1 form with the recurrent term separated, $\rho = \rho_{kv} + \rho_{\text{rec}}$ (`kvroofline/analysis/general_ceilings.py`):

| Quantity | Expression |
|---|---|
| KV compression (memory-bound) | $S = (1 + \rho)/(1 + \rho_{kv}/r + \rho_{\text{rec}})$, ceiling $(1 + \rho)/(1 + \rho_{\text{rec}})$ |
| Higher HBM bandwidth | $S = \max(I, R)/\max(I, R/k)$, ceiling $\max(1, R/I)$ |
| Switch point | $\rho_{kv}^* = (k - 1)(1 + \rho_{\text{rec}})/(1 - k/r)$ for $r > k$ |
| Speculative decoding | $S = \tau\, H_0 \max(I_0, R)/(H_1 \max(I_1, R))$, $H = W_r + K + K_{\text{rec}}$; $H_1 = H_0$ for dense models |
| Larger SRAM | $G_{\max} = (1 + \rho_{\text{rec}} + x - x_0(1 - 1/q))/(1 + \rho_{\text{rec}} + x/q)$, $x = S_{\text{SRAM}}/W_r$ |

$C_1$ ($\rho = 1$), $C_2$ ($\varphi = 1$) and the compute-bound contexts are solved per model by bisection on these ratios (`kvroofline/analysis/general.py`); $C_1 = (W_r(B) - 2S)/(Bbs)$ in closed form when every cache-holding layer is global. $C_3$ is the largest grid context inside the published range of the model's evidence family (Section 6 of the plan; `kvroofline/evidence/compression_range.py`).

#### Verification

`verify_phase2` follows plan Section 8 and separates transcription checks (same inputs and expressions as the model; agreement shows correct transcription, not a correct model) from independent checks (the quantity reached through the model by another route).

| Item (plan Section 8) | Kind | Result |
|---|---|---|
| 1. Regression | Snapshot of every Phase 0 and 1 output (`scripts/regression/`) | Identical after every Phase 2 step, except the deliberate evidence change logged on 2026-11-20 ($C_3$ at 0.95 for INT8) |
| 2. Limiting cases | Independent | MoE with $E = k = 1$ equals the dense model; a window at least as long as the context equals global attention; GQA with $H_{KV} = H_Q$ is MHA ($I_{kv} = 1/s$); a hybrid without recurrent state equals its attention layers; $n = 0$ equals plain decoding; $p_w = 2$ equals BF16. MLA: absorption keeps the same attention and moves the up-projections to the query side; per cached token and layer DeepSeek-V3 needs 278,528 FLOPs absorbed against 81,920 + 33,554,432 unabsorbed (121×) |
| 3. Parameter counts | Independent (checkpoint totals) | 18 of 22 configurations equal the checkpoint total; DeepSeek-V3 −1.97%, Gemma-3-27B −1.54%, Gemma-3-4B −9.76% and Qwen3-Next-80B-A3B −2.03% are checkpoint parts outside the language model (multi-token prediction, vision encoder; `docs/phase2-model-configs.md`) |
| 4. Ratios on every design | Transcription | 960,000 designs (20 models, 8 contexts, 5 batch sizes, 5 KV formats, dense and 3 Quest budgets, BF16 and FP8 weights, plain and speculative decoding, 15 HBM bandwidths): $\rho$ and $\varphi$ exact, $I$ 4.8e-16, throughput 5.3e-16, fits never disagrees |
| 4. $C_1$, $C_2$, compute boundary | Independent | $C_1$ against bisection on `decode_step` bytes and $C_2$ against the model's capacity check: 360 cases each, 0 disagree; compute-bound contexts against the model's limiter at 3.35 and 12 TB/s: 1,680 contexts off the grid, 0 disagree |
| 5. Collapse | Independent (`evaluate`) | Every memory-bound speedup of KV compression equals $(1 + \rho)/(1 + \rho_{kv}/r + \rho_{\text{rec}})$ with the exact $r$ (largest difference 4.4e-16), for all 20 models. Against the Phase 1 curve with the nominal $r$ the departure is 2.3% (DeepSeek-V3) to 33.0% (Llama-3.2-3B, Gemma-3-4B): the nominal $r$ omits group metadata, the full-precision window and the windowed layers, and for the hybrids the recurrent term (up to 7.1% for Jamba and 10.5% for Qwen3-Next) |
| 6. Switch point | Independent (the winner is the selection of the maps) | In the throughput maps of every model and constraint set, $\rho_{kv} > \rho^*$ (with $k$ the largest HBM factor allowed and $r$ the best KV design) predicts the winner in 1,676 of 1,677 contested cells; the other is a near tie (closed-form speedups within 2%, decided by the SRAM tier) |
| 7. Per-class record | Transcription | Bytes read ($W_r + K + S$) and footprints of the data classes equal the step totals for every workload of item 4 (difference 0) |

The collapse that the plan expected to break does not: MoE ($\nu$), windows and MLA enter only through $W_r(B)$, $K$ and $I_{kv}$, so the Phase 1 forms hold with $\rho$, the exact $r$ and the recurrent term. The compute bound breaks it only where a step is compute-bound, which no grid workload is at the baseline bandwidth.

#### Answers to the questions of the plan

Figures come from `results/phase2_tables/` (closed forms), `results/phase2/summary.csv` (maps) and `results/phase2_sensitivity/summary.csv` (sensitivity cases); contexts in tokens; ratios at 32K and B=16 are on the chips that hold the BF16 weights.

1. **Size.** The conclusions hold from 1B to 671B: the same regimes, and the switch point predicts the winner for every size (Verification, item 6). $C_1$ grows with size because $W$ grows faster than $b$; at B=16 it is 4,714 (Llama-3.2-1B), 7,658 (8B), 26,932 (70B) and 98,299 (405B). The capacity wall at B=16, with each model on the chips that hold its BF16 weights, is 361,497 (Llama-3.2-1B, 1 chip), 83,895 (8B, 1 chip), 9,689 (70B, 1 chip) and 87,713 (405B, 8 chips). No model is compute-bound at the baseline ($R = 295$); at 12 TB/s ($R = 82$) dense models are compute-bound only at B=256 and short context, up to 652 (1B) to 16,057 tokens (405B). Chips that hold the BF16 weights: 1 up to 70B, 2 for gpt-oss-120b, 4 for Qwen3-235B-A22B, 8 for Llama-3.1-405B and DeepSeek-V3.
2. **Collapse.** Yes, through $\rho = \rho_{kv} + \rho_{\text{rec}}$, $\varphi$, $n_v B\nu/R$ and $I_{kv}$: every memory-bound speedup of KV compression equals the general form to 4.4e-16, and $\rho^*$ predicts the winner in 1,676 of 1,677 contested cells. What breaks the Phase 1 curve is the nominal $r$ (metadata, residual and windowed layers) and, for hybrids, $\rho_{\text{rec}}$.
3. **Moves.** At 32K and B=16, $\rho$ is 4.28 for Llama-3-8B; MHA raises it to 20.4 (Llama-2-7B) and 27.0 (Phi-3-mini); MLA lowers it to 0.64 (DeepSeek-V2-Lite) and 0.066 (DeepSeek-V3); MoE gives 1.28 (Qwen3-30B-A3B, $W_r$ 6.7 GB at B=1 against 61 GB stored) to 0.20 (gpt-oss-120b); sliding windows 0.59 (Mistral-7B, every layer windowed) and 0.92 to 5.49 for the local-global models (Gemma-3-27B, Gemma-3-4B 1.63, Gemma-2-9B with half its layers global 5.49); hybrids 0.096 (Jamba) and 0.30 (Qwen3-Next). MHA moves workloads into the KV-traffic-bound and capacity-bound regimes ($\varphi = 1.50$ for Llama-2-7B); MLA, the larger MoE models, all-windowed models and hybrids move them back into the weight-traffic-bound regime, and local-global models by their share of windowed layers. FP8 weights double $\rho$.
4. **MHA.** Llama-2-7B against Llama-3-8B (13.5 against 16.1 GB of weights): $b$ is 4 times larger (524,288 against 131,072 bytes per token) and $I_{kv}$ is 1 against 4. $C_1$ comes 4.8 times earlier (1,607 against 7,658 at B=16) and $C_2$ 3.9 times earlier (21,282 against 83,895). With HBM3 only, KV compression wins 18 of 20 contested workloads of Llama-2-7B against 22 of 28 for Llama-3-8B, with a median speedup of 3.12 against 1.99.
5. **MLA.** $I_{kv}$ = 241.8 FLOP/B for DeepSeek-V3 (128 heads) and 30.2 for DeepSeek-V2-Lite (16). At 12 TB/s ($R = 82$) DeepSeek-V3 becomes compute-bound at long context: above 546,028 tokens at B=1, 248,635 at B=16 and 31,864 at B=256; at the baseline ($R = 295 > 241.8$) never. KV compression pays little: $\rho$ is small (0.066 at 32K, B=16, on 8 chips), so the ceiling $1 + \rho$ is close to 1. DeepSeek-V3 on 8 chips: KV compression wins 3 workloads with HBM3 only and none with HBM3E or HBM4; DeepSeek-V2-Lite: 21, 12 and 3.
6. **MoE.** $W_r(B)$ rises from the active to the total parameters as the batch grows (Qwen3-30B-A3B: 6.7 GB at B=1, 61.1 GB at B=256), while capacity holds every expert. For the large MoE models capacity binds before traffic from B=16: $C_2 < C_1$ for Qwen3-235B-A22B (96,686 against 100,143 at B=16 on 4 chips) and DeepSeek-V3 (172,497 against 493,729 on 8 chips), and for gpt-oss-120b at B=256 (15,803 against 24,624 on 2 chips); Mixtral reaches both almost together (47,013 and 44,108 at B=16). No MoE step is compute-bound in the grid, even at 12 TB/s and B=256 ($\nu$ = 0.12 to 0.28), except DeepSeek-V3 at long context through attention. Zipf-skewed routing ($s = 1$) reduces $W_r$ at B=16 to 64 by up to 35% and moves at most 3 workloads per map.
7. **Sliding window.** A model whose layers are all windowed has a bounded $\rho$: Mistral-7B-v0.1 (window 4,096) never crosses $C_1$ at B=1 and 16 and never reaches the capacity wall on one chip at any batch size of the grid; at B=256 $C_1$ is 432. One global layer removes the bound: the local-global Gemma models keep both regimes, with $b$ falling to the global layers' share at $C \gg C_w$ (Gemma-3-27B, five local layers per global layer: $C_1$ = 35,888 and $C_2$ = 99,947 at B=16). The share of global layers sets the limit.
8. **Hybrid linear attention.** The recurrent state is a constant term: 8.7 MB per request for Jamba-v0.1 (4 attention layers of 32) and 39.5 MB for Qwen3-Next-80B-A3B (12 of 48). Hybrids stay weight-traffic-bound to long context: $C_1$ = 351,764 and 115,234 at B=16, and capacity binds first ($C_2$ = 338,440 and 81,428). $\rho_{\text{rec}}$ is 0.003 and 0.027 at 32K and B=16, small, but it raises $\rho^*$ by the factor $1 + \rho_{\text{rec}}$ and accounts for the hybrids' departure from the Phase 1 curve. KV compression wins 7 and 8 workloads with HBM3 only and 0 to 1 with HBM3E or HBM4.
9. **Speculative decoding.** For a dense memory-bound step the speedup is $\tau$; it beats 12 TB/s HBM (3.58×) only at $\tau(4, a) \ge 3.58$, an acceptance of at least 0.832 with 4 drafted tokens, for every dense model and batch size of the table (32K), and INT4 KV from an acceptance of 0.014 (Llama-3.1-405B, B=1) to 0.77 (Phi-3-mini, B=256). An MoE routes every verified position and reads more experts: DeepSeek-V3 at B=1 reads 2.5 times the weights with $n = 3$, and speculation never beats 12 TB/s HBM for the MoE models at B=1, nor for DeepSeek-V3 at any batch size. Speculation moves workloads across the compute boundary (DeepSeek-V3, 128K, B=16 at 12 TB/s: $I$ from 52 to 112, above $R$ = 82) and then gains less than $\tau$. In the maps the acceptance rate never changes the winner, since it scales every design equally; $n$ changes it only through the compute bound (Llama-3-8B up to HBM4: KV compression wins 7 workloads in plain decoding, 8 at $n$ = 1 to 3 and 10 at $n = 4$).
10. **Precision.** FP8 weights halve $W$: $C_1$ halves (Llama-3-8B, B=1: 61,264 instead of 122,528), $C_2$ rises (1,403,580 instead of 1,342,316), $\nu$ doubles. The smallest chip count that holds the weights is 4 for Llama-3.1-405B and DeepSeek-V3 with FP8 weights and 8 with BF16, and the maps of each count are separate. KV compression wins more workloads (Llama-3-8B up to HBM4: 12 instead of 7; Llama-3-70B with HBM3 only: 11 instead of 4), and 4 more Llama-3-70B workloads fit. The FP8 KV format has $s = 1/2$ and doubles $I_{kv}$; inside the published range it reaches 32K for llama-like, qwen-like and hybrid models and 8K for MoE and MLA models (score kept 0.98).
11. **SRAM.** No: larger SRAM wins no workload of any model, constraint set, ranking or sensitivity case. The ceiling $G_{\max}$ of 1 GiB at 16 TB/s grows with $x = S_{\text{SRAM}}/W_r$: 1.05 for Llama-3-8B, 1.30 for Llama-3.2-1B and 1.56 with FP8 weights ($x = 0.87$), and at most 1.02 for DeepSeek-V3. Even 1.56 is below the gains of higher HBM bandwidth (up to 3.58) and KV compression in the same workloads.
12. **Evidence.** Published long-context evidence exists for every family; Phi-3-mini has none. At a score kept of 0.98, $C_3$ is 32K for FP8, INT4 and Quest with 2,048 tokens on llama-like models; for qwen-like models 32K for FP8 and 4K for INT4; for MoE models 8K for FP8 and INT4 and 64K for Quest; for MLA models 8K for FP8 and INT4, with no sparse-read evidence; for local-global models 64K for Quest and none for quantization; for hybrids 32K for FP8, none for INT4 and 64K for Quest. Most of it is measured on other members of the family (gpt-oss-20b, Gemma-4-31B, Qwen3.5, Moonlight): counting only evidence measured on the model itself, KV compression wins 64 instead of 244 published-range workloads.

**Differences from the plan.** The plan was updated in the same changes.

- Speculative decoding on an MoE model routes all $B(n + 1)$ positions, so the weights read grow (plan Section 5.7, corrected in the sensitivity step); the memory-bound speedup is $\tau H_0/H_1$, not $\tau$.
- The limiting case "MLA with absorption gives the same attention FLOPs per token as the unabsorbed form, up to the projection terms" holds as: the same attention, with the up-projections (121 times the absorbed FLOPs per cached token for DeepSeek-V3) moved out of the per-token cost.
- The plan expected the collapse to spread through $\nu$, windows, MLA and the recurrent term. With the exact $r$ and $\rho_{\text{rec}}$ separated it is exact; the spread against the Phase 1 curve comes from the nominal $r$ and $\rho_{\text{rec}}$ only.
- Plan Section 5.5 expected the capacity wall of an all-windowed model to move to infinity below a batch bound; for Mistral-7B-v0.1 on one chip this holds at every batch size of the grid.

### 4.10 KV requirements and technology fit (Phase 3)

Phase 3 turns the question around: from the per-class record of Phase 2 it derives what each class of decode data requires from a memory, and asks which technology, in which tier, meets it ([`docs/phase3-plan.md`](docs/phase3-plan.md); decisions taken during implementation in its Section 11). The model gains an optional on-chip tier of any of six technologies, the main tier of Phases 0 to 2 and an optional capacity tier below it, with four placements of the data classes, an effective bandwidth calibrated against Ramulator 2.1, ECC, and energy with writes, refresh and leakage. The analysis covers the reference subset of models: Llama-3-8B, Llama-3-70B, Qwen3-30B-A3B (gpt-oss-120b in the requirement tables), DeepSeek-V3 and Qwen3-Next-80B-A3B.

```
python scripts/technologies/report.py            # docs/phase3-technologies.md: 15 technologies, 172 values with ranges and sources
python scripts/requirements/report.py            # docs/phase3-requirements.md: requirements, endurance and retention, fit matrix, trace check
python scripts/ramulator/report.py               # docs/phase3-ramulator.md: effective bandwidth against Ramulator 2.1 (sweep: Linux)
python scripts/closed_forms/report.py            # docs/phase3-closed-forms.md: closed forms for the reference models
python -m kvroofline.dse.verify_phase3           # verification of this section (about 2 minutes); --check exits with status 1 on a failed check
python -m kvroofline.dse.phase3 --ranking all --jobs 14         # three-tier maps (about 3 minutes); results/phase3/
python -m kvroofline.dse.phase3_sensitivity --jobs 14           # 19 sensitivity cases (about 40 minutes); results/phase3_sensitivity/
python scripts/phase3_maps/report.py             # docs/phase3-maps.md from the two runs above
```

#### Expressions

Per step: $W_r$ weight bytes read, $K$ KV bytes read ($K_g$ global, $K_w$ windowed), $F$ KV stored, $S$ recurrent state (read and written); $\rho_{kv} = K/W_r$, $\rho_{\text{rec}} = 2S/W_r$, $\rho = \rho_{kv} + \rho_{\text{rec}}$. Tier $i$ has bandwidth $BW_i$ and capacity $\text{Cap}_i$; $q = BW_0/BW_1$. Speed target $T$ (tokens per second per request), $\tau$ tokens accepted per step, output length $L_{\text{out}}$, device lifetime $Y$. All forms are in `kvroofline/analysis/three_tier_forms.py` and tabulated in [`docs/phase3-closed-forms.md`](docs/phase3-closed-forms.md).

| Quantity | Expression |
|---|---|
| Read and write bandwidth of class $c$ | $R_c T/\tau$, $W_c T/\tau$; total read $(W_r + K + 2S)\,T/\tau$ |
| Writes per cell | $N_w = W_c (T/\tau) Y / F_c$: $Y T/(\tau C)$ for dense BF16 KV, $Y T/\tau$ for recurrent state |
| Retention of KV | $L_{\text{out}}/T$; a gain-cell tier skips refresh iff $L_{\text{out}}/T \le$ retention |
| Step time (main convention) | $t = \max(t_{\text{comp}},\ t_0 + t_1 + t_2)/\eta$; prefetch bound $\max(t_{\text{comp}},\ t_0 + t_1,\ t_2)/\eta$ |
| Effective bandwidth | $BW_{\text{eff}} = \min\big(\eta(g') P,\ N g'/(L + g'/P)\big)$, $\eta(g') = k/(k + k_0)$, $k = \max(1, g'/\text{stripe})$, $g'$ the request rounded up to the access size |
| On-chip gain over the baseline SRAM | $G_{\max} = (1 + \rho_{\text{rec}} + x - x_0(1 - 1/q_0))/(1 + \rho_{\text{rec}} + x/q)$, $x = \text{Cap}_0/W_r$; for a gain $g$: $x(g) = ((g - 1)(1 + \rho_{\text{rec}}) + x_0(1 - 1/q_0))/(1 - g/q)$, only for $g < q$ |
| Hot KV on chip | $G_{\text{hot}} = (1 + \rho)/(1 + \rho - h\rho_{kv}(1 - 1/q))$; share needed $h(g) = (1 + \rho)(1 - 1/g)/(\rho_{kv}(1 - 1/q))$ |
| Capacity tier, prefetch bound | no added time: $BW_2 \ge BW_1 K_2/M_1$; slowdown $\varepsilon$: $BW_2 \ge BW_1 K_2/((1 + \varepsilon)(M_1 + K_2))$ |
| Capacity tier, serial bound | slowdown $\varepsilon$: $BW_2 \ge BW_1 K_2/(K_2 + \varepsilon(M_1 + K_2))$ (against an unlimited main tier) |
| Capacity wall with a tier 2 | $C_2$ at capacity $\text{Cap}_1 + \text{Cap}_2$ |
| Request size for a share $s$ of peak | $g \ge \max\big(s k_0 \text{stripe}/(1 - s),\ s P L/(N - s)\big)$, rounded up to the access size |

Here $M_1$ is the bytes the main tier still serves and $K_2$ the bytes the capacity tier serves per step. The forms hold at each tier's peak bandwidth with the read accounting of Phases 0 to 2; the KV writes and the real tiers (row locality, latency, access size) are measured against them (Verification).

#### Verification

`verify_phase3` follows plan Section 8, again separating transcription checks from independent ones; 21 of 21 checks pass.

| Item (plan Section 8) | Kind | Result |
|---|---|---|
| 1. Regression | Snapshot of every Phase 0 and 1 output (`scripts/regression/`; it has no command for Phase 2 or Phase 3 outputs) | The Phase 0 and 1 outputs are identical after every Phase 3 step (only the test log differs) |
| 2. Limiting cases | Independent | The two-tier hardware of Phases 0 to 2 reproduces `evaluate` and `step_energy` for every model, KV format and sparsity; a single tier is the flat roofline; infinite concurrency gives the peak; an on-chip technology with the SRAM values is the SRAM tier |
| 3. Requirements | Transcription | Per-class read and write bandwidths and footprints sum to the closed-form totals; bytes stored in tiers 1 and 2 equal $W_s + F + S$ for every placement |
| 4. Transcription | Transcription | The closed forms against the model on 78,336 evaluations (20 models, contexts 2K to 1M, batch 1 to 128, three KV formats, dense and Quest, plain and speculative, two main tiers, three tier-0 and three tier-2 options, every placement): largest difference 4.2·10⁻¹⁶ |
| 4. Corrections | Reported | On the same grid the KV writes add at most 1.8 % (dense) and 4.8 % (Quest) to the step time; the real tiers at most 1.2 % with dense reads, but up to 184 % with Quest's per-head pages on HBM and 1,360 % on NAND SSD, so conclusions on sparse reads rest on the model |
| 4. Independent | Independent (bisection on the model) | Tier-2 bandwidth for each bound and a 10 % slowdown, request size for 50 % and 90 % of each tier, on-chip capacity for a gain of 1.2 and the context of the largest gain, the hot-KV share for 1.2, the capacity wall with a tier 2, the refresh decision of gain cells: all within 3·10⁻⁴ |
| 4. Maps (step 6) | Independent | With the Phase 2 accounting, designs and classes, the three-tier map driver reproduces the Phase 2 maps cell by cell (972 of 972 cells, five models); its selector equals the reference selection of `kvroofline/dse/select.py` on Phase 3 rows with every class |
| 5. Little's law against Ramulator 2.1 | Independent (simulator) | HBM3, HBM4, DDR5 and LPDDR5, request sizes and requests in flight swept (`docs/phase3-ramulator.md`): median error of the effective-bandwidth formula 22 %, 19 %, 4.2 % and 17 %, and 1.4–6.4 % in the bandwidth-bound regime that decode uses; the plan's form $\min(P, Ng/L)$ had 42–50 % on HBM and LPDDR5 |
| 6. Technology values | Source check | 105 of 172 values re-read in their source (`docs/phase3-technologies.md`); the others are marked |

#### Answers to the questions of the plan

Figures come from [`docs/phase3-requirements.md`](docs/phase3-requirements.md) (requirements, fit, traces), [`docs/phase3-closed-forms.md`](docs/phase3-closed-forms.md), [`docs/phase3-ramulator.md`](docs/phase3-ramulator.md) and [`docs/phase3-maps.md`](docs/phase3-maps.md) (maps and sensitivity). Unless stated: 50 tokens per second per request, output 1,024 tokens, 5 years, per chip on the chips that hold the BF16 weights.

1. **Requirements.** Read bandwidth is $(W_r + K + 2S)T/\tau$ split by class, and it is the binding requirement: weights and active experts need up to 7.1 TB/s per chip (Llama-3-70B on one chip), global KV up to 8.6 TB/s, which only six HBM4 stacks provide (1.7× and 1.4× margin). Capacity follows the footprint (up to 172 GB of global KV per chip at the operating points), granularity the layout (16 KiB for a dense 16-token page, 8 MiB for a weight matrix), lifetime the output length (20.5 s for the KV of a 1,024-token request), and writes per cell come from the turnover of requests (answer 2). The output-length grid was checked against the Azure LLM inference traces: all but 2 of 28,185 requests generate at most 1,024 tokens (medians 13 and 129), so 4K and 16K are stress cases for long-output workloads.
2. **Writes and endurance.** KV is written once per token and read every step, so $N_w = YT/(\tau C)$: 1.93·10⁶ writes per cell at 4K tokens; recurrent state is rewritten every step, $YT/\tau$ = 7.89·10⁹. Windowed KV turns over once per window (6.16·10⁷ for gpt-oss-120b). Every class that is written (global and windowed KV, latent, recurrent state) excludes STT-MRAM, high-bandwidth flash, NAND SSD, ReRAM and PCM on endurance; weights and experts are written only when loaded. Global KV on STT-MRAM would need contexts of at least 7,890 tokens at nominal endurance ($C \ge YT/(\tau E)$), on high-bandwidth flash 78,894 and on SSD 4.3 million. The same technologies fail at a device lifetime of 3 and of 7 years; the nearest miss is STT-MRAM for KV, short by 1.16× at 3 years.
3. **Retention.** KV must be held $L_{\text{out}}/T$: 20.5 s at the reference point, 0.02 s for the recurrent state. Planar and 3D SRAM and the MRAMs hold it; DRAM (32 ms) and silicon gain cells (27 µs) refresh, at the cost of static power; IGZO gain cells (100 s) skip refresh for outputs up to $100\,T$ tokens (5,000 at 50 tokens per second), so for every traced request; flash retention is months. Refresh is a small energy term on chip: a 1 GiB silicon gain-cell tier adds 0.7 % of the step energy of Llama-3-8B at 32K and batch 16, against 21 % for the leakage of 1 GiB of SRAM.
4. **On-chip tier.** With the bandwidth ratio $q$ the gain is bounded by $G_{\max}$, and a gain $g$ needs $q > g$. A gain of 1.2 over the baseline SRAM needs 2,700 mm² (3D SRAM) to 120,000 mm² (silicon gain cells) per chip, three reticles or more; a gain of 2 is out of reach ($q \le 1.93$ against five HBM3 stacks, $q \le 0.54$ against six HBM4 stacks). Hot KV on chip needs 37–96 % of the KV reads served by planar or 3D SRAM for 1.2×, against 0.2–2 % held by 1 GiB. In the maps an on-chip technology never wins a contested workload under the throughput ranking, in any of the 19 sensitivity cases; the best design with every option beats the best Phase 2 design by a median of 0.07 % (at most 4.8 % with on-chip technologies at their high corner). The one class an on-chip tier holds within 100 mm² is windowed KV (0.15 GB per chip): planar SRAM and IGZO gain cells pass every measure for it. Caching the pages that a sparse read selected at the previous step does not change this: 66 to 79 % of them recur (measured on two small models, `data/measurements/page_overlap.csv`), but the tier first holds the dense layers and page metadata that every step reads, so for Llama-3-8B at 32K and batch 16 the gain is 1.002 at the 100 mm² budget and 1.079 at 4 GiB (peak bandwidth) at any overlap.
5. **Capacity tier.** Offloading cold KV keeps a slowdown below $\varepsilon$ only if $BW_2 \ge BW_1 K_2/(K_2 + \varepsilon(M_1 + K_2))$: 2.2–3.0 TB/s per chip for 10 % (serial), 0.6–3.0 TB/s with prefetch, against 1.6 TB/s for one high-bandwidth-flash stack and 0.3–0.45 TB/s for LPDDR5X. With real products the memory time grows 1.2–2.0× (high-bandwidth flash), 3–11× (LPDDR5X), 4–16× (CXL DDR5) and 13–60× (SSD) over an unlimited main tier. The wall moves out (Llama-3-8B at batch 16 from 84K tokens to 114K with 64 GB of LPDDR5X and 328K with 512 GB of CXL DDR5 or flash), and in the one-chip maps expert offload gives DeepSeek-V3 designs that fit. In the maps the capacity tier never wins a workload that already fits; it makes 429 cells fit that nothing fitted (throughput ranking, all maps), and in the 492 cells that need it the fastest design runs at 0.0026 to 74 tokens per second per request (median 1.5; 157 at 10 or more, mostly KV compression with flash or CXL DDR5; SSD below 1.5). Only DeepSeek-V3 on one chip at 64K–256K with batch 64–256 still fits no design.
6. **Granularity and latency.** A tier reaches a share $s$ of its peak with requests of $g \ge \max(sk_0\,\text{stripe}/(1 - s),\ sPL/(N - s))$. 90 % needs 41.6 KiB on five HBM3 stacks, 88.6 KiB on six HBM4 stacks, 6.4 KiB on four LPDDR5X packages, 128 B on CXL DDR5 and 8 KiB on SSD. Quest's per-head 4 KiB pages reach 46 % (HBM3) and 38 % (HBM4) of the peak, a dense 16-token page of Llama-3-8B 87 % and 76 %; the shortfall comes from row locality (requests up to one stripe open a new row in every channel), not from latency, since decode keeps thousands of requests in flight. NAND SSD is the exception: 4 KiB reads reach 10.2 GB/s of 14 (its rated random-read figure).
7. **Energy.** Energy per token is per tier: bytes × energy per bit for reads and writes, plus static power × step time. Writes are negligible (under 0.01 % of the step energy for dense KV: one token per request per step against the whole cache read). Placement matters through static power: 1 GiB of SRAM adds 21 % of the step energy in leakage, a silicon gain-cell or IGZO tier almost nothing, which is why the only cells a new on-chip technology wins are energy cells (5 of 780, IGZO 512 MiB, 0.1–0.4 % less energy; up to 16 with HBM at its high corner). Offloading costs energy mainly through the capacity tier: static power is 58 % of the step energy with one high-bandwidth-flash stack (143 W per stack) and 41 % with eight CXL expanders, while SSD energy is dominated by its reads (86 %) (Llama-3-8B at 256K and batch 16).
8. **Errors.** ECC adds 6.25 % (HBM), 12.5 % (planar SRAM, gain cells, LPDDR5X) to 25 % (CXL DDR5) of storage and read energy, 23.4 % for the MRAMs and 3D SRAM; on chip it also reduces data capacity and bandwidth by the same factor. Without ECC the maps barely move (the best design with every option gains at most 3.9 % over the Phase 2 classes instead of 2.4 %). The raw bit-error rates of STT-MRAM and PCM (10⁻⁸) and SOT-MRAM (10⁻⁶) lie inside the tolerated range of 10⁻¹⁵ to 10⁻⁶, so whether their standard ECC suffices for KV is the Phase 4 measurement; NAND flash (10⁻³) relies on its controller's code, which the product figures include.
9. **Regimes.** Weight-traffic-bound: the weights need the highest bandwidth (7.1 TB/s per chip at 50 tokens per second for Llama-3-70B), so the main tier stays HBM, and higher HBM bandwidth wins (631 of 780 contested cells, throughput). KV-traffic-bound: KV compression or HBM wins (149 cells for compression); an on-chip tier cannot hold the global KV (capacity margins 10⁻³), and hot KV needs attention concentration that the analytical model does not give. Capacity-bound: a capacity tier, usually with KV compression, makes the workload fit, at 1.5 tokens per second per request (median). The answer of Phases 1 and 2 does not change: no winner changes under the throughput or energy-delay ranking in any sensitivity case; under the energy ranking 0 to 16 of 780 cells move to an on-chip technology, by under 3 %.
10. **Evidence frontier.** Conclusions that rest on values without measured support: the parameters of the emerging technologies (high-bandwidth flash is announced, with samples in 2026–27; IGZO gain cells and SOT-MRAM are 300 mm device results with no product macro; 67 of 172 technology values are not yet re-read in their source); the effective-bandwidth fit, from one simulator in a configuration chosen here, with LPDDR5X taking the LPDDR5 fit and CXL DDR5 the DIMM fit; the accuracy of sparse reads and of combined compression (published range only); attention concentration, which decides the hot-KV placement (the sensitivity cases with the Phase 0 attention model change no winner); the KV error tolerance (answer 8); and the step-to-step overlap of Quest's selection, needed to place selected pages on chip (deferred to Phase 4). The negative result on denser on-chip memory is robust to all of these: it holds at every technology corner, because it follows from $q$ and density, not from the uncertain values.

**Differences from the plan.** The plan was updated in the same changes (Section 11).

- The capacity-tier condition of plan Section 5.3 is the condition of the prefetch (overlapped) bound; under the serial convention offloading is free only if $BW_2 \ge BW_1$, so a slowdown budget and the prefetch bound were added (item 1).
- The effective-bandwidth form of plan Section 4 item 5 became $\min(\eta(g')P,\ Ng'/(L + g'/P))$, with the transfer time and a row-locality efficiency fitted to Ramulator 2.1; the per-head row of Section 2.2 was replaced by the access size of the memory layout (item 2).
- The retention condition of plan Section 5.5 became the exact condition under which the energy model skips refresh (item 3).
- The NAND SSD is limited by its own concurrency (225 requests in flight, from its rated IOPS and latency), which the technology table did not give (item 3).
- The fit matrix on every measure and the trace check were added after step 6, when the plan was checked before the write-up (item 5).

---

## 5. Caveats

1. $\eta = 1$: absolute throughput is idealized, and static energy, which scales with step time, is understated. Relative comparisons are less affected. Calibration is Phase 4.
2. Uniform KV access: SRAM holds a fraction of the cache proportional to its size. A placement policy that keeps the KV pages actually read (e.g. Quest's selected pages) in SRAM could change finding 2; Section 4.5 evaluates this case analytically as conditions on the attention concentration.
3. Weights are always streamed from HBM, never kept in SRAM (spec convention 3). This keeps the study KV-focused but contributes to finding 2.
4. Accuracy is not modeled. KIVI and Quest are each reported accurate on their own; the combination in finding 3 is not validated by either paper. The rankings restricted to the published accuracy range (Section 4.8) exclude such untested combinations.
5. HBM upgrades cost little area but significant money, which the model does not include.
6. Several cost values are marked ASSUMPTION in the spec. The sensitivity analysis (Section 4.4) varies one parameter at a time; it does not test combinations of low and high values.
7. The nominal compute energy (0.71 pJ/FLOP) is an upper bound that probably includes HBM power, so compute-dominated energy results are uncertain (Section 4.3, finding 3). The power figures of Section 4.8 inherit this, and the static power of the compute die is not modelled.
8. HBM capacity is fixed at 192 GB per chip whatever the number of stacks, and SRAM bandwidth is fixed at 5.5 TB/s in the regime maps (Section 4.8, limitations).
9. Phase 2 models (Section 4.9): weights are counted as W = p_w N, which counts the whole input embedding table as read every step (6.5% too many weight bytes for Llama-3-8B); the recurrence FLOPs of hybrid models are estimates; multi-chip results assume ideal scaling with no communication; MoE routing is uniform and independent unless the skew case is chosen.
10. Accuracy evidence for the Phase 2 families is mostly measured on another member of the family (Section 4.9, answer 12); with evidence of each model only, most published-range wins of KV compression disappear.
11. Phase 3 technology values (Section 4.10) are kept at the node or generation they were published for and are not scaled; 67 of 172 are not yet re-read in their source, and the emerging technologies (high-bandwidth flash, IGZO gain cells, SOT-MRAM) have no product figures.
12. The effective bandwidth of the DRAM tiers is fitted to one simulator (Ramulator 2.1) in a configuration chosen here; LPDDR5X uses the LPDDR5 fit and CXL DDR5 the DIMM fit, and the latency is the unloaded one, so bandwidth near the knee is overestimated (Section 4.10, Verification).
13. The hot-KV placement assumes the recent window and the attention sinks are among the tokens a sparse read selects; the Phase 0 attention model is the only sensitivity case, and measured attention is Phase 4. The bit-error rate after ECC is not modelled; the KV error tolerance is an input range until Phase 4.
14. Capacity tiers off the package cost no die area in the maps, and only two sizes per technology are evaluated; the capacity tier's link and the main tier are assumed independent (prefetch bound) or serialized (main convention), not modelled in between.

## 6. Open questions

Questions raised by the first sweep, with their status after Phase 1:

1. Agree on proposed decisions D1–D8 (spec, Section 11). Resolved: all eight are implemented in the model (`kvroofline/memory/hardware.py`, `kvroofline/dse/grid.py`, `kvroofline/cost/`) and used in every result of this file: 192 GB of HBM (D1), 25% of the L2 reserved for non-KV data (D2), SRAM bandwidths of 3.8, 5.5, 8 and 16 TB/s (D3), a sixth HBM stack and then faster generations (D4), added-area budgets of 50, 100, 200 and 400 mm² (D5), the Quest budgets of 1,024, 2,048 and 4,096 tokens (D6), SRAM leakage and HBM background power as static power (D7), and added SRAM as a 3D-stacked die (D8).
2. Fit the attention shape of Section 4.5 (concentration, sink and recent-window shares) to measured attention, and measure the step-to-step overlap of Quest's selected set (caveat 2). Planned for Phase 4.
3. Replace or supplement the area budget with a budget that binds (power, or monetary cost of HBM). Addressed in Phase 1: the regime maps take a power cap, the HBM stack limit and the allowed HBM generations as constraints (Section 4.8); dollar cost stays out of scope (`MAIN.md`, Section 7).
4. Allow combined KIVI + Quest, or restrict to one compression method at a time (caveat 4). Addressed in Phase 1: combinations stay in the sweep, and the rankings restricted to the published accuracy range exclude untested combinations (Section 4.8).
5. Add weight residency in SRAM as a sensitivity case (caveat 3). Decided for Phase 3: dense-model weights stay in main memory (`MAIN.md`, Section 7).
6. Present the capacity-bound regime as one of the recommended regimes. Addressed in Phase 1: capacity-bound is one of the three regimes (weight-traffic-bound, KV-traffic-bound, capacity-bound; Section 4.7 and `MAIN.md`, Section 3).

## 7. Next steps

The work is organised in phases (`MAIN.md`, Section 5):

1. Phase 2, model breadth: done (Section 4.9; [`docs/phase2-plan.md`](docs/phase2-plan.md)).
2. Phase 3, KV requirements and technology fit: done (Section 4.10; [`docs/phase3-plan.md`](docs/phase3-plan.md)).
3. Phase 4, calibration: measured decode efficiency ($\eta$, against Chen 2026, SLIM and FlashDecoding++), a compute energy per FLOP that excludes HBM power, per-head attention statistics and KV bit-error tolerance.
4. Phase 5, results and visualization: one memory configuration per regime, and figures (roofline with operating points, regime maps, Pareto fronts).

## Log

- 2026-11-11: First version. Model validation, cost examples, and the first full sweep (PRs #1–#6).
- 2026-11-14: Added energy per token by term (Section 4.3), selection by energy, and the sensitivity analysis (Section 4.4). Corrected finding 3 in Section 4.2, which held only at SRAM bandwidths of 3.8 and 5.5 TB/s.
- 2026-11-16: Added the analytical attention model and an optional SRAM mode in `evaluate` (Section 4.5), reported as thresholds on the attention concentration (minimum alpha for a missed mass of 1% and 5%, and for an SRAM gain of 2% and 5%) Sweep output is unchanged when no attention shape is given. 181 tests.
- 2026-11-17: Extended the sweep (Section 4.6): HBM bandwidth to 12 TB/s (HBM capacity fixed at 192 GB per chip), peak compute as an input, and designs on 1, 2, 4 or 8 chips with ideal scaling. Selection considers single-chip designs only, and the original grid (`--grid original`) reproduces the earlier results. 231 tests.
- 2026-11-17: Added Section 4.7: governing ratios, boundaries ($C_1$, $C_2$, $C_3$, compute boundary), ceilings, energy floor, bottleneck sequence and improvement per mm² and per W in closed form (`kvroofline/analysis/`), compared with the model and with every design of the extended sweep (`python -m kvroofline.dse.verify_analysis`, which separates transcription checks from independent checks of the model). Questions 1 to 8 of the plan answered; the switch point rho* between KV compression and higher HBM bandwidth is stated as a function of the byte reduction. 316 tests.
- 2026-11-17: The extended grid gained 4.02 TB/s (six HBM3 stacks; 322,560 designs). Chip count changed from the smallest count that fits to a fixed system size (1, 2, 4 or 8 chips; every design of a sweep is evaluated on exactly that count, and sweeps of different counts are never combined); the `fits_one_chip` column was removed (Section 4.6). Added Section 4.8: regime maps under constraints (area budget, HBM stacks and generations, chip count, power cap per chip, peak compute, optional speed target), with the ranking by throughput, energy per token and energy-delay product, each with and without the published-range restriction, and the binding limit of every winner (`python -m kvroofline.dse.maps`). 385 tests.
- 2026-11-17: Review changes to Sections 4.6 to 4.8. The extended grid now holds every HBM configuration (HBM3, HBM3E and HBM4 with 1 to 6 stacks; 645,120 designs) instead of nine target bandwidths, and the original grid still reproduces main; the area budget gives no credit for fewer HBM stacks or less SRAM than the baseline (`area_charged_mm2`); ties of the energy-per-token ranking are broken by throughput again. Regime maps let designs with less HBM bandwidth than the baseline compete only under a power cap or where the baseline's HBM is not allowed (the 32 MiB SRAM never competes), show the best combined design next to the class winner, show the ranked ratio and an energy term for the energy and energy-delay rankings, name the limiter of the fastest design where a speed target is not reachable, and print their counts with `python -m kvroofline.dse.maps --summary`. Constraint sets are named by what they allow. Section 4.8 was shortened to the definitions, the compact maps, the counts, the findings and the limitations. 451 tests.
- 2026-11-20: Phase 2 accuracy evidence (`kvroofline/evidence/compression_range.py`; Phase 2 plan, Section 6). New evidence families `mla`, `moe`, `local-global` and `hybrid`; every Phase 2 model except Phi-3-mini-128K has a family. Nine evidence points from seven sources: FP8 KV caches on Llama, Qwen and a hybrid model (FlagRot, ShadowKV); 2-bit MLA latent with a BF16 RoPE key (RoLaQ, 4.0 stored bits, to 8K); INT4 on gpt-oss-20b (NOVA-KV, 4.5 bits, 8K); top-k selection of 2,752 tokens on Qwen3-30B-A3B (PQ-HSA, 128K, score kept 0.973); Quest with 1,536 attended tokens on gpt-oss-120b, Gemma-4-31B and Qwen3.5 (BABILong at 64K, admitted as a long-context benchmark for these points). Each was checked against its source; the rows found but not used and the lossy settings are listed in the module. Effect on Phase 1 outputs: only $C_3$ at a score kept of 0.95 for INT8 changes, from 65,536 to 131,072 tokens (Llama-3-8B and 70B, every batch size; the bottleneck order is unchanged), because the FP8 point (8 stored bits) reaches 0.980 at 128K and covers INT8 (9 bits). Every other output, including all results at 0.98, is unchanged. Phase 2 maps: only the rankings restricted to the published range change (23 of 144 summary rows); compression now wins some published-range cells for Gemma, MoE, MLA and hybrid models, mostly with HBM3 only. 944 tests.
- 2026-11-20: Evidence-transfer sensitivity case. Every evidence point records the models it was measured on (fine-tunes count as their base model), and `python -m kvroofline.dse.phase2 --direct-evidence` counts only evidence measured on each model itself (grid setting `evidence_transfer`; default: all evidence of the model's family). Default outputs are unchanged (regression: 26 of 27 identical, only tests.txt; Phase 2 summary identical). With direct evidence, compression wins 64 of the 244 published-range cells it wins with family evidence (throughput ranking, all constraint sets); the unrestricted maps do not change. The wins that remain are on models with their own evidence: Llama-3-8B (HBM3 only 13 of 14), Llama-2-7B, Qwen2.5-14B and gpt-oss-120b. Every other model, including Llama-3-70B, Llama-3.1-405B, Mistral-7B and the Gemma, MoE, MLA and hybrid models, has no compressed design in range, and cells that need compression to fit become "none within range". BABILong at a stated length is admitted as a long-context benchmark for the Phase 2 points (Phase 2 plan, Section 10). 949 tests.
- 2026-11-20: Phase 2 sensitivity step (plan Section 7, item 3). Added Zipf-skewed MoE routing (`MoESpec.routing_skew`, `with_routing_skew`; 0 is uniform and reproduces every earlier value), the sensitivity driver `python -m kvroofline.dse.phase2_sensitivity` (FP8 weights and speculative decoding with n = 1 to 4, a = 0.6 to 0.9 on the reference subset Llama-3-8B, Llama-3-70B, Qwen3-30B-A3B, DeepSeek-V3; skew 0, 0.5 and 1 on every MoE model; all three rankings on every model) and the closed-form tables of every model `python -m kvroofline.analysis.phase2` (configuration; C1, C2, C3 and compute-bound contexts in BF16 and FP8 weights; SRAM ceiling; speculative decoding against 12 TB/s HBM and INT4 KV). Correction: under speculative decoding an MoE model routes every verified position, so the experts read are those of B (n + 1) tokens (`decode_step`, `general_ratios`) and the speculative speedup is tau H_0 max(I_0, R) / (H_1 max(I_1, R)); before, MoE speculation read the experts of B tokens and its speedup was overstated (DeepSeek-V3, B = 1, 128K, 12 TB/s, n = 3, a = 0.8: 1.25 instead of about 2.2). Dense models are unchanged. Regression: 26 of 27 Phase 0 and 1 outputs identical (tests.txt differs), Phase 2 default summary identical. Findings: SRAM wins no workload in any case or ranking (largest ceiling 1.56 for Llama-3.2-1B with FP8 weights at 16 TB/s SRAM); the energy ranking favours KV compression (KV 984 and HBM 693 cells over all models and sets, against KV 559 and HBM 1,118 by throughput); FP8 weights double rho and add KV wins (Llama-3-8B up to HBM4: KV 7 to 12) and make Llama-3-70B and DeepSeek-V3 fit on fewer chips (DeepSeek-V3 on 4); routing skew of 1 moves at most 3 cells per map; in the maps the acceptance rate does not change the winner (it scales every design equally) and n only through the compute bound; against plain decoding, speculation (best n) beats 12 TB/s HBM from a = 0.832 on dense models, which is tau(4, a) = 3.58, but never on MoE models at B = 1 and on DeepSeek-V3 at any batch size. 966 tests.
- 2026-11-20: Phase 2 write-up. Added Section 4.9 (expressions, verification, answers to the twelve questions of the Phase 2 plan, differences from the plan), caveats 9 and 10, and the verification script `python -m kvroofline.dse.verify_phase2` (plan Section 8: limiting cases, parameter counts, transcription on 960,000 designs, independent checks of C1, C2 and the compute boundary, collapse, switch point against the maps, per-class record; 15 of 15 checks pass, about 6 minutes). No model change; regression unchanged. 969 tests.
- 2026-11-20: Phase 3 step 1, memory technologies (Phase 3 plan, Section 3). Added `kvroofline/memory/technologies.py`: 15 technologies (on-chip: planar SRAM, 3D-stacked SRAM, Si and oxide-semiconductor gain-cell eDRAM, STT- and SOT-MRAM; main: HBM3, HBM3E, HBM4; capacity: LPDDR5X, CXL-attached DDR5, high-bandwidth flash, NAND SSD; reference: ReRAM, PCM), each value with a low and a high value, its source and location, its kind (published, derived, secondary, assumption, property) and whether it was re-read in the source. The reference document `docs/phase3-technologies.md` is generated by `scripts/technologies/report.py`. The nominal values of SRAM and HBM are the values the model already uses (tested), so no earlier result changes. Found while checking: the HBM3 read energy (3.9 pJ/bit, HiKV's setup) is close to the HBM2 figure of O'Connor et al. (3.97 pJ/bit); it is kept, and the technology range extends to the measured H200 memory rail (about 6.9 pJ/bit, an upper bound). HBM3E and HBM4 (3.0 and 2.2 pJ/bit) are MemExplorer Table II values. Regression against the Phase 3 baseline: only `tests.txt` differs. The values first taken from paper titles and abstracts were then re-read in the full papers (gain cell, V-Cache, STT- and SOT-MRAM, IGZO, ReRAM, PCM, N2 SRAM, HiKV): 104 of 171 values are now re-read in their source. Changes from that check: gain-cell static power from the measured standby current (0.79 W/GiB at 85 °C, not the 10.7 W/GiB charge-per-bit estimate, now the upper bound); IGZO retention nominal 100 s (most cells; 400 s is the test limit reached by a quarter); STT-MRAM write time 100 ns (NVM-grade; 20 ns for the relaxed-retention macro), write-error rate 10^-8 and DEC-TED ECC; DEC-TED ECC on the V-Cache die; SOT-MRAM write pulse 0.8 ns; PCM retention 10 years. HiKV states that its 3.9 pJ/bit is an HBM2 value; `docs/baseline_spec.md` now says so (no value changes). Added `docs/references.md`, the project bibliography (Section 3 generated from the technology sources; a test checks that every arXiv paper cited in the code and documents is listed).
- 2026-11-21: Phase 3 step 2, requirements (Phase 3 plan, Sections 2.2, 4 items 1-2 and 5.5). `decode_step` takes two optional inputs, `output_tokens` and `page_tokens`, which fill the access granularity and data lifetime of the per-class record (KV: a row of one token, layer and KV head, or a page; Quest's pages for sparse global groups; latent row; recurrent state of one request and layer; weights and experts one matrix. Lifetime: weights and experts the deployment, global KV and latent L_out/τ steps, windowed KV min(C_w, L_out)/τ, recurrent state one step); no other output depends on them (tested for every model). Added `kvroofline/memory/requirements.py`: the requirements of each class at a speed target and device lifetime (read and write bandwidth, capacity, granularity, retention, writes per cell N_w = W_c (T/τ) Y / F_c) and the endurance and retention fit of each technology. The tables are generated into `docs/phase3-requirements.md` by `scripts/requirements/report.py`. Findings: dense KV is written about once per request per cell, N_w = Y T/(τ C) (1.9·10⁶ at C = 4K and 6·10⁴ at 128K, 50 tok/s, 5 years), so STT-MRAM holds KV only from C ≈ 7.9K tokens (79K at its low endurance), PCM from 9.9K, flash and ReRAM from 79K, NAND SSD never; INT2-KIVI KV is written 4.1–6.3× more per cell than BF16; windowed KV (128-token window) 6.2·10⁷ and recurrent state 7.9·10⁹ writes per cell, which only SRAM, DRAM, gain cells and SOT-MRAM survive. KV must be held seconds to minutes (L_out/T). Choices made in implementation: N_w uses the step's context C (Section 5.1 writes the request length; they are equal when C is the request length); a non-volatile technology with retention shorter than the data lifetime is rewritten once per retention interval, adding Y/retention writes per cell; the refresh-energy condition of Section 5.5 is left to the energy model of step 3. Regression against the Phase 3 baseline: only `tests.txt` differs (1207 tests pass).
- 2026-11-21: Phase 3 step 3, three-tier model (Phase 3 plan, Section 4, items 3-7). Added `kvroofline/memory/three_tier.py`: tiers 0 (on chip, optional), 1 (main) and 2 (capacity, optional), each with data capacity, peak read and write bandwidth, energy per bit, static power, latency, requests in flight and access size; builders from the technologies (`on_chip_tier` by capacity or area, `main_tier` from an HBM configuration, `capacity_tier` from a unit count with its link) and `design_from_hardware` for the two tiers of Phases 0 to 2. The four placements of the plan (baseline uniform share; hot KV: windowed KV first, then the most recent global tokens, assumed selected by Quest up to the budget, with the attention model as the sensitivity case; cold KV: the global KV that does not fit in tier 1 offloaded to tier 2, read in proportion and the oldest token moved down each step; expert offload: the most popular experts resident in tier 1, the others read from tier 2 with the routing probabilities). Effective bandwidth from Little's law with requests in flight = channels × 32 (assumed queue depth, checked against Ramulator2 in step 4) and reads rounded up to the access size (a 512-byte KV row costs a 4 KiB flash page). ECC: on-chip macro figures are raw (data capacity and bandwidth divided by 1 + e, energy times 1 + e); product figures are data figures with side-band ECC (energy and static power times 1 + e). Energy per tier: reads, writes (the new token's KV, which Phases 0 to 2 did not count), static power, refresh of gain cells skipped when the data lives shorter than the retention, link energy for tier 2. Conventions: tier 0 holds a copy of tier-1 data, tier 2 is exclusive. Step time keeps the serialized convention; two bounds are reported beside it, fully overlapped and a prefetch bound max(t_compute, t0 + t1, t2) with tier 2 concurrent behind its own link (plan, Section 11, item 1, added in this step: the capacity-tier condition of Section 5.3 holds for the prefetch bound; under the serialized bound offloading is never free, and the requirement becomes a slowdown budget, derived in step 5). Limiting cases tested: `design_from_hardware` with the baseline placement and the accounting of Phases 0 to 2 reproduces `evaluate` and `step_energy` for all 20 models, KV formats, Quest, speculative decoding, chip counts, attention shapes and every cost-parameter variant (relative 1e-12); a single tier gives the flat roofline; the planar-SRAM technology tier without ECC gives the two-tier SRAM; infinite concurrency gives the peak bandwidth. No existing code changed. Regression against the Phase 3 baseline: only `tests.txt` differs (1279 tests pass).
- 2026-11-21: Phase 3 step 4, effective bandwidth against Ramulator 2.1 (Phase 3 plan, Section 8, check 5; Section 11, item 2). Added a closed-loop Ramulator 2.1 frontend (`scripts/ramulator/closed_loop.cpp`: N read requests of g bytes in flight, split into the memory's transactions at consecutive addresses from random aligned bases; measured in steady state, from the warm-up to the issue of the last request), a build script (`setup.sh`, Ramulator 2.1 commit 7bead6c) and a sweep (`sweep.py`: N = 1 to 1024, g = 32 B to 64 KiB up to 8 MiB in flight, standards in parallel) for one HBM3 stack (16 channels, HBM3_6400Mbps), one HBM4 stack (32 channels, HBM4_8000Mbps), one DDR5 DIMM (two subchannels, DDR5_4800AN) and one LPDDR5 package (four x16 channels, LPDDR5_6400, LPDDR5 controller); data in `data/ramulator/closed_loop.csv`, fits and errors in `docs/phase3-ramulator.md` (`kvroofline/memory/ramulator_check.py`). Ramulator 2.0 was tried first and could not simulate LPDDR5. Controller configuration (decided in this step, options in the plan): within a channel MOP4CLXOR (four consecutive transactions in one row, then the next pseudo-channel, bank group and bank, XOR bank hashing) and 64 queued reads per independent channel (128 per HBM channel). Ramulator's default controller (RoBaRaCoCh, 32 reads per controller; `sweep.py --default-controller`, `data/ramulator/closed_loop_default.csv`) reaches only 46% (HBM3) and 39% (HBM4) of the pin bandwidth and gives 64 KiB requests less bandwidth than 4 KiB ones; with the configuration used the peak is 679 GB/s (83% of the pins, HBM3), 1,259 GB/s (61%, HBM4), 36.6 GB/s (95%, DDR5) and 45.5 GB/s (89%, LPDDR5), and the plateau rises with request size. Findings: (1) the plan's formula min(P, N g / L0) misses the transfer time of each request and the lower plateau of small requests (median error over the sweep 47–63% on HBM and LPDDR5); (2) requests up to one stripe (channels × transaction bytes) reach 36% (HBM3), 38% (HBM4) and 48% (LPDDR5) of the peak, DDR5 its peak even at 64 B; a row-locality efficiency η(g) = k/(k + k0), k = max(1, g/stripe), with k0 = 1.85 (HBM3), 1.64 (HBM4), 0.03 (DDR5), 1.42 (LPDDR5), gives min(η(g) P, N g / (L0 + g/P)) a median error of 22%, 19%, 4.2% and 17% over the sweep, 1.4–6.4% in the bandwidth-bound regime; (3) the simulated latency grows with the requests in flight well before the peak (32-byte reads on HBM3: 39 ns at N = 1, 49 ns at N = 64), which every form with the unloaded latency misses (median 22–26% in the latency-bound regime on HBM and LPDDR5, 5.6% on DDR5); not modelled; (4) the knee lies at 12–51 transactions per channel, below the queues; (5) with far more transactions in flight than the queues hold the bandwidth falls below the plateau (not modelled). Model changes: `ROW_LOCALITY` in `three_tier.py` holds the fitted k0 and the simulated stripe per unit (HBM3 for HBM3 and HBM3E, HBM4 for HBM4, DDR5 for CXL DDR5, LPDDR5 for LPDDR5X; a test checks them against the fit), η uses the stripe of the tier (units × stripe per unit), and `QUEUE_DEPTH` is 64 requests per independent channel (was an assumed 32); the product peak of each technology is kept, and the simulated share of the pins is evidence for the global η of Phases 0 to 2. Decisions: formula with transfer time and row locality; KV access size by memory layout (dense reads a page of P tokens for all KV heads of a layer, or the layer's whole cache unpaged; Quest a page of one head; latent tokens × (d_c + d_r) × s); the granularity column of `docs/phase3-requirements.md` changes accordingly, no other requirement changes. Consequence, to be quantified in steps 5 and 6: Quest's per-head 4 KiB pages reach η = 46% on five HBM3 stacks and 38% on six HBM4 stacks, and 90% needs contiguous reads of about 42 KiB and 89 KiB; a dense 16-token page of Llama-3-8B (32 KiB) reaches 87% and 77%; four LPDDR5X packages reach 90% from 6.4 KiB and CXL DDR5 at any size. Caveats: one simulator and a configuration chosen here; LPDDR5X and CXL DDR5 use the LPDDR5 and DDR5 fits; η = 1 stays the optimistic sensitivity case. Regression against the Phase 3 baseline: only `tests.txt` differs (1287 tests pass).
- 2026-11-21: Phase 3 step 5, closed forms and their verification (Phase 3 plan, Sections 5 and 8; Section 11, item 3). Added `kvroofline/analysis/three_tier_forms.py`: the step totals split by class (`traffic`, from `general_ratios` with the KV split into global and windowed groups) and the closed forms of Section 5 — requirement totals and writes per cell (5.1); the on-chip gain over the baseline SRAM, its ceiling G_max = (1 + ρ_rec + x − x₀(1 − 1/q₀))/(1 + ρ_rec + x/q) and its inverse x(g) = ((g − 1)(1 + ρ_rec) + x₀(1 − 1/q₀))/(1 − g/q), and the hot-KV gain (1 + ρ)/(1 + ρ − h ρ_kv(1 − 1/q)) with the share h(g) = (1 + ρ)(1 − 1/g)/(ρ_kv(1 − 1/q)) (5.2); the cold-KV and expert-offload split, the tier-2 bandwidth under the prefetch bound (no added time BW₁K₂/M₁; slowdown ε BW₁K₂/((1 + ε)(M₁ + K₂))) and under the serial bound (BW₁K₂/(K₂ + ε(M₁ + K₂))), and the capacity wall with a tier 2 (5.3); the request size for a share s of a tier's peak, max(s k₀ S/(1 − s), s P L/(N − s)) rounded up to the access size (5.4); and the refresh condition L_out/T ≤ retention (5.5). `python -m kvroofline.dse.verify_phase3` checks them against the three-tier model (19 of 19 pass, about 20 seconds): limiting cases; per-class requirements summed against the totals and the bytes stored in tiers 1 and 2 against W_s + F + S; transcription on 78,336 evaluations (20 models, contexts 2K to 1M, batch 1 to 128, three KV formats, dense and Quest, plain and speculative, two main tiers, three tier-0 and three tier-2 options, every placement) to 4.2·10⁻¹⁶; independent checks by bisection on the model's output (tier-2 bandwidth for the prefetch bound and for a 10 % slowdown under both bounds, request size for 50 % and 90 % of each real tier, on-chip capacity for a gain of 1.2 and the context of the largest gain, the hot-KV share for 1.2, the capacity wall with four LPDDR5X packages, the refresh decision of gain cells), all within 3·10⁻⁴. The forms are stated at peak bandwidth with the read accounting of Phases 0 to 2; on the same grid the KV writes add at most 1.8 % (dense) and 4.8 % (Quest) to the step time, and the real tiers at most 1.2 % with dense reads but up to 184 % with Quest's per-head pages on HBM and 1,360 % on NAND SSD, so conclusions on sparse reads come from the model. Tables for the reference subset (Llama-3-8B, Llama-3-70B, Qwen3-30B-A3B, DeepSeek-V3, Qwen3-Next-80B-A3B) in `docs/phase3-closed-forms.md` (`kvroofline/analysis/phase3.py`, `scripts/closed_forms/report.py`). Findings: (1) on chip, a gain of 1.2 over the baseline SRAM needs 2,700 mm² (3D SRAM, Qwen3-30B-A3B at batch 1) to 120,000 mm² (Si gain cells, Llama-3-70B) per chip, three or more reticles; a gain of 2 is out of reach of every technology (q < 2: 1.93 for 3D SRAM against five HBM3 stacks), and against six HBM4 stacks no on-chip technology is faster than the main tier (q ≤ 0.54); IGZO and both MRAMs are slower than HBM3 as well; (2) hot KV on chip needs 37–96 % of the KV reads served by 3D or planar SRAM for 1.2× on the dense and MoE models, against a uniform share of 0.2–2 % for 1 GiB, and its ceiling is at most 1.84; the MLA and hybrid models stay below 1.33; (3) cold KV beyond the capacity wall needs a capacity tier nearly as fast as HBM: 2.2–3.0 TB/s per chip for a 10 % slowdown under the serial bound and 0.6–3.0 TB/s under the prefetch bound with the same budget, against 307 GB/s for four LPDDR5X packages and 1.6 TB/s for one HBF stack; HBF comes closest (1.2–2.0× the memory time of an unlimited main tier serially, 0.7–2.0× with prefetch), LPDDR5X takes 3–11×, CXL DDR5 4–16× and NAND SSD 13–60×; the capacity wall at batch 16 moves from 84K tokens to 114K (four LPDDR5X packages, 64 GB) or 328K (512 GB of CXL DDR5 or HBF) for Llama-3-8B; (4) expert offload for DeepSeek-V3 on two or four chips takes 1.2–1.8× (HBF, serial; 0.8–1.6× with prefetch) and 3.3–8.6× (LPDDR5X); (5) 90 % of the peak needs requests of 42 KiB on five HBM3 stacks, 89 KiB on six HBM4 stacks, 6.4 KiB on four LPDDR5X packages and 8 KiB on NAND SSD; (6) IGZO gain cells hold KV without refresh for outputs up to 100 T tokens (5,000 at 50 tokens per second); Si gain cells always refresh. Found while tabulating, and fixed (plan, Section 11, item 3): the NAND SSD had no channel count in the technology table, so the model did not limit it by Little's law and gave 14 GB/s even for 4 KiB reads. The technology table now gives a drive's requests in flight (`queue_depth`): 225 for the SSD, from its rated random-read IOPS (2,500K) times its read latency (90 µs) by Little's law (derived; 150 for the 60 µs low corner), and `capacity_tier` uses it in place of channels × `QUEUE_DEPTH`. The model then reproduces both datasheet figures: 4 KiB reads at 10.2 GB/s (the rated random-read bandwidth), large reads at 14 GB/s. The cold-KV results with dense reads do not change; the technology reference has 172 values (105 re-read in their source). No other model code changed. Regression against the Phase 3 baseline: only `tests.txt` differs (1300 tests pass).
- 2026-11-21: Phase 3 step 6a, three-tier sweep and regime maps (Phase 3 plan, Section 7 items 3-4; Section 11, item 4). Added `kvroofline/dse/phase3.py`: the design grid of the reference models (five KV formats × four sparse-read settings; 18 HBM configurations; an on-chip tier of each of six technologies at 64 MiB to 4 GiB under the uniform and hot-KV placements; a capacity tier of LPDDR5X, CXL DDR5, high-bandwidth flash or NAND SSD at two sizes with cold-KV or expert offload), every design on the real tiers of steps 3 and 4 with the KV writes, and the regime maps of `kvroofline.dse.maps` under the three constraint sets of Phase 1 with five classes (KV, SRAM, on-chip technology or hot KV 'T0', HBM, capacity tier 'T2'), plus the winner with only the Phase 2 classes under the same accounting. High-bandwidth flash counts against the six package sites. The selection is a sorted scan with the rules of `kvroofline/dse/select.py`; `python -m kvroofline.dse.phase3 --ranking all --jobs 14` takes about 3 minutes (108 maps, 4,320 cells); `scripts/phase3_maps/report.py` writes `docs/phase3-maps.md`. Verification (`verify_phase3`, new 'maps' section): with the Phase 2 accounting, designs and classes the driver reproduces the Phase 2 maps cell by cell (972 of 972 cells, five models, 9 workloads, 3 constraint sets, 3 rankings, both scopes), and its selector equals the reference selection on Phase 3 rows with every class. Findings: (1) the new classes never win a contested cell under the throughput or EDP ranking (780 contested cells each; HBM wins 631 and 576, KV 149 and 204), and win 5 of 780 under the energy ranking (IGZO gain cells, 512 MiB, at batch 1 in the published range, 0.1–0.4 % less energy than the Phase 2-class winner); (2) the best design over all classes beats the best with the Phase 2 classes by a median of 0.07 % and at most 2.4 % in throughput, and by a median of 0.8 % and at most 2.5 % in energy, mostly from a small Si gain-cell or IGZO tier with less leakage or read energy than SRAM, or the hot-KV placement with Quest; denser on-chip memory does not change the Phase 1 and 2 answer; (3) the capacity tier changes which workloads fit, not how fast the workloads that already fit run: under the throughput ranking 429 cells that no Phase 2-class design fits fit with a capacity tier (DeepSeek-V3 on one chip with expert offload to four SSDs; long contexts at batch 64-256 with cold KV), and in 492 cells that need a design to fit the fastest design has a capacity tier, often together with KV compression (318 of 492); their speed is 0.0026 to 74 tokens per second per request (median 1.5; NAND SSD 0.0026–1.5, CXL DDR5 0.44–74, high-bandwidth flash 3–67); 157 reach 10 tokens per second; the prefetch bound shortens these steps to 0.50–1.00 of the serial bound; (4) only DeepSeek-V3 on one chip at 64K–256K with batch 64–256 still fits no design. Regression against the Phase 3 baseline: only `tests.txt` differs (1307 tests pass).
- 2026-11-21: Phase 3 step 6b, sensitivity of the three-tier maps (Phase 3 plan, Section 7 item 5). Added `kvroofline/dse/phase3_sensitivity.py`: 19 cases, each rerunning the maps (throughput and energy rankings, both scopes) with one change — every on-chip, main or capacity technology at the low or high corner of the technology table, eta(g) = 1, the prefetch bound, no ECC, unpaged dense reads, output length 256 or 16K, the attention model of Phase 0 for the hot-KV share (exponent 1 or 2, uniform models), Zipf routing (0.5 or 1, MoE models), a speed target of 10 or 50 tokens per second; results in `cases.csv` (resumable, about 40 minutes on 14 processes) and in the sensitivity table of `docs/phase3-maps.md`. The device lifetime does not enter the maps. Findings: (1) in no case does an on-chip technology or a capacity tier win a contested cell under the throughput ranking; under the energy ranking on-chip technologies win 0 to 16 of 780 cells (16 with HBM at its high corner, which raises HBM energy), each by under 3 %; (2) the best design over all classes beats the best with the Phase 2 classes by at most 4.8 % in throughput (on-chip technologies at their high corner) and 3.0 % in energy, and by a median of at most 0.2 % and 1.1 %; (3) the capacity-tier results move with the capacity technologies' corners (median speed of the cells that need a capacity tier 1.1 tokens per second at the low corner, 9.4 at the high corner; 131 and 241 cells at 10 tokens per second or more against 157) and with the prefetch bound (205 cells at 10 tokens per second or more, up to 120); with a speed target of 50 tokens per second 14 such cells remain; (4) the attention model and the routing skew change the hot-KV and expert-offload designs but never make them win. Found while checking the cases, and fixed before this entry: the speed of the cells that need a capacity tier was first taken from the single-class winner, which excludes KV compression together with a capacity tier, and understated it (33 instead of 157 cells at 10 tokens per second); the statistics now use the fastest design over all classes. Tests: 1309.
- 2026-11-21: Phase 3, fit matrix and output-length check (plan, Section 7 item 2 and Sections 2.3 and 10; Section 11, item 5), found missing when checking the plan before step 7. `kvroofline/memory/fit_matrix.py` adds a section to `docs/phase3-requirements.md`: per class the most demanding requirement on each measure over the reference models and operating points, per chip, against each technology as one tier per chip in the largest configuration of the step-6 maps, with pass or fail and the margin on read and write bandwidth, capacity, granularity (share of peak at the class's smallest access, 16-token pages for dense KV, 90 % to pass), endurance, retention and the raw bit-error rate. Findings at 50 tokens per second per request: (1) weights and active experts need about 7.1 TB/s per chip (Llama-3-70B on one chip), which only six HBM4 stacks provide (1.7×); every on-chip technology fails on capacity by about three orders of magnitude; (2) global KV needs up to 8.6 TB/s per chip, again only six HBM4 stacks (1.4×), and 16-token pages reach only 62–74 % of an HBM or LPDDR5X peak; CXL DDR5 and flash read such pages at full efficiency but are 2.6× (high-bandwidth flash) to 150× (SSD) too slow; STT-MRAM, flash, ReRAM and PCM fail on endurance; (3) windowed KV (0.15 GB per chip) is the one class an on-chip tier holds within 100 mm²: planar SRAM and IGZO gain cells pass every measure; (4) the recurrent state is rewritten every step, which excludes STT-MRAM, flash, ReRAM and PCM on endurance; (5) inactive experts are never read, so every main or capacity tier holds them; (6) the MRAMs and PCM have raw error rates inside the tolerated range, so their fit for KV waits on the Phase 4 tolerance. `kvroofline/workload/request_trace.py` checks the output-length grid against the Azure LLM inference traces of 2023 (committed under `data/azure_traces/`, CC-BY 4.0, Splitwise, ISCA 2024): 8,819 code and 19,366 conversation requests over one hour, median outputs of 13 and 129 tokens, the longest 1,899; all but 2 requests generate at most 1,024 tokens (the reference output length), 99.1 % and 66.3 % at most 256, so 4K and 16K are stress cases for long-output workloads; contexts are short too (99 % below 7,436 tokens). No earlier conclusion changes. Tests: 1316.
- 2026-11-21: Phase 3 step 7, write-up. Section 4.10: the expressions of Phase 3, the verification against plan Section 8 (21 of 21 checks of `verify_phase3`, the Ramulator comparison, the source check of the technology values) and the answers to the ten questions of the plan, each with its formula and confirming numbers; caveats 11–14; Phase 3 marked done in `MAIN.md`, the plan and Section 7. A final check against the plan added to `docs/phase3-requirements.md` the regime of each operating point of the requirement tables (Section 7 item 1: per model, regime and speed target) and the endurance fit at 3, 5 and 7 years (Section 2.3; no outcome changes), and recorded in plan Section 11 item 4 how the technology sensitivity was run (every technology of a tier at its corner together, not one parameter at a time). No model code changed.
- 2026-11-27: Documentation cleanup, no model or result change. Test count and per-file table (1,316 tests, 1 skipped); the regression statement of Section 4.10 (the snapshot covers Phase 0 and 1 outputs); D1–D8 marked resolved (Section 6); power figures of Section 4.8 stated per scope; statements on FP8 weights and expert offload reworded to give the result of each chip count without comparing counts (Section 4.9, answer 10; Section 4.10, answer 5).
- 2026-11-27: Phase 5 step 1, regime intervals, decision boundaries and direction check (Phase 5 plan, Sections 2.1 to 2.4). Added `kvroofline/dse/regime_config.py` (`python -m kvroofline.dse.regime_config --jobs 14`, about 80 seconds; writes `results/phase5/`); `verify_phase2._best_kv` takes optional `bytes_per_weight` and `in_range` arguments, whose defaults leave its outputs unchanged. Findings: (1) the KV-traffic-bound regime exists exactly where ρ at the capacity wall, (n·Cap − W_stored)/W_read(B), exceeds 1; under the smallest power-of-two chip count no dense model on two or more chips has it, and it is absent (BF16 weights) for 3, 7, 7 and 7 of the 20 models at batch 1, 16, 64 and 256 (Mistral-7B at batch 1 and 16 because its windowed KV is capped, the others because of weights against capacity); (2) a direction keyed by the regime (higher HBM bandwidth below C₁) held in only 63.6 % of weight-traffic-bound throughput cells under HBM3 only, because with k = 1.2 the switch point ρ* is about 0.2; the directions are therefore keyed by decision boundaries, the contexts C*, C*_E and C*_EDP at which ρ reaches the switch point of throughput, energy and energy-delay product; (3) with r from the best design inside the published range in that scope, ρ* predicts the throughput winner in 1,676 and 1,677 of 1,677 contested Phase 2 cells (unrestricted, published range) and 378 and 387 of 390 Phase 3 cells; (4) the energy switch point ρ*_E = [(e_h − e_h′) + p(1 − 1/k)]/(v′ − v_c), with p the static energy per byte (about 4 pJ/B against 31 pJ/B of HBM3 reads), predicts the energy winner in 1,659 and 1,670 of 1,677 contested Phase 2 cells, and the EDP switch point the EDP winner in 1,675 and 1,677; C*_E ≤ C*_EDP ≤ C* in every row where all three exist (730 of 960; Llama-3-8B, batch 16, HBM3 only, unrestricted: 308, 1,245 and 1,878 tokens; C₁ = 7,658); (5) the remaining disagreements are near ties within 2 %, compute-bound steps, and in Phase 3 binding limits (HBM generations, accuracy evidence) and on-chip winners under the energy ranking; capacity-bound cells follow "KV compression, then a capacity tier" in every throughput cell, counting 45 DeepSeek-V3 cells won by a combined design with an SSD capacity tier. Regression: Phase 0 and 1 outputs identical. Tests: 1,327 (1,326 pass, 1 skipped).
- 2026-11-28: Phase 5 step 2, worked configuration (Phase 5 plan, Section 2.5). Added `kvroofline/dse/worked_config.py` (`python -m kvroofline.dse.worked_config --jobs 14`, about 30 seconds; writes `results/phase5/`). A configuration fixes the on-chip tier, the HBM generation and stack count, the capacity tier and the support of quantized KV formats; the KV format, sparse-read budget and placement are chosen per workload. Over the Phase 3 grid and the 5 reference models (396 candidate configurations, 240 workloads), with near ties within 2 % at the worst-loss, median-loss and energy stages: (1) the best configuration of every workload reproduces the best combined design of the Phase 3 map; (2) in the weight- and KV-traffic-bound regimes, one configuration shared across the models (baseline on-chip SRAM, the newest HBM generation allowed, quantized formats supported; the most stacks under throughput and EDP, five under energy with HBM3E or HBM4) loses at most 2.2 % against the best design of any workload, and every on-chip tier of the exact minimax choice gained less than 2.2 %; (3) in the capacity-bound regime only four SSD drives per chip make all 70 workloads fit, at worst losses of 16 to 72 (throughput, energy) and up to 1,113 (EDP), because 4 workloads (16 in the published range) fit only with SSD; two high-bandwidth-flash stacks or eight CXL-DDR5 units fit 66 of 70 at worst losses of 1.50 and 2.25 (up to HBM4, throughput, unrestricted), so the capacity-tier frontier is reported beside the fit-all choice; (4) one configuration for all regimes of a model adds a factor of 1.02 to 1.6 in most groups and up to 5.3. Regression: no existing module changed; Phase 0 and 1 outputs identical. Tests: 1,339 (1,338 pass, 1 skipped).
- 2026-11-30: Phase 4 in reduced scope, decode efficiency from published measurements (Phase 4 plan, Section 10, "Chosen scope"). 381 decode measurements from four papers (Chen 2026; SLIM; FlashDecoding++; Recasens 2025) converted to η on each paper's own GPU (`data/measurements/eta_literature.csv`); no point exceeds 1. Production kernels reach a median η of 0.69 on A100 and H100 (vLLM 0.15.1: 0.81; FlashDecoding++: 0.70; TensorRT-LLM: 0.61 to 0.63), Hugging Face eager 0.27 (kernel-launch overhead). Calibrated case: η_w = 0.70, η_kv = 0.65, η_c = 0.70 (`kvroofline/memory/efficiency.py`; low 0.55, 0.48, 0.55; high 0.84, 0.90, 0.84), applied per traffic class; `--efficiency calibrated` on `regime_config` and `worked_config`. Effects: absolute throughput falls to 0.65 to 0.70 of the bound; C* moves by a median factor of 0.93 (the closed form gives η_kv/η_w = 0.929), C*_E by 1.05 (static energy grows with the longer step, which favours the HBM change) and C*_EDP by 0.98; the direction check keeps its agreement (Phase 2 throughput, published range, 1,775 of 1,776); the winning class changes in 0.61 % of cells under throughput, 1.22 % under energy and 0.19 % under EDP; the worked configuration under throughput changes in 1 of 84 per-model groups, under energy in 45 of 84, by swaps between near-tied levers (a 64 MiB eDRAM tier, five or six HBM stacks). The KV-traffic value rests on four points and is the weakest input. `figure_data.py` moved from `analysis/` to `dse/`, since it reads the regime maps. Regression: with η unset, Phase 0 and 1 outputs and every Phase 5 output identical. Tests: 1,387 (1,386 pass, 1 skipped).
- 2026-11-30: Real traffic and page reuse, folded into trends T1, T4 and T5 (Phase 5 plan, Section 2.2). (1) A mixed batch is placed by its step-weighted mean context, because ρ depends on the batch size times that mean; `kvroofline/dse/real_traffic.py` (`python -m kvroofline.dse.real_traffic`) gives the crossing batch B* at which real traffic passes C*. Traces: Azure 2023 (in `data/azure_traces/`) and Mooncake (FAST'25, `data/mooncake_traces/`, Apache-2.0). Llama-3-8B, throughput, up to HBM3E, B* published range / unrestricted: Azure conversation (step-weighted mean 1,226 tokens) 158 / 146, Azure code (2,130) 81 / 61, Mooncake conversation (13,125) 9 / 8, Mooncake tool-and-agent (12,776) 9 / 9; energy B* is about one third of these; Qwen3-30B-A3B crosses on the Mooncake traces at 69 to 72 / 37 to 38; Llama-3-70B, DeepSeek-V3 and Qwen3-Next-80B-A3B cross on none within capacity; calibrated efficiency lowers B* by up to 11 %. At B* compression wins within the 2 % near tie; the first batch at which it wins by more than 2 % is 3 to 13 % larger. If one replica served a whole trace at 25 ms per token, Little's law gives a mean concurrency of about 29 (Azure conversation), 2 (Azure code) and 29 to 30 (Mooncake), so short-context traffic may not reach its B*. Figure F2 draws the traces on the regime map. (2) Attention captures made earlier on the Spark (Llama-3.2-3B and Qwen3-4B, 8K and 32K tokens, 16 decode steps, one needle prompt; scripts in `measurements/`, summaries in `data/measurements/`): 66 to 79 % of the oracle top-2,048-token pages recur at the next step; with a 1K budget the median head misses 0.7 to 3.6 % of attention mass. `three_tier_forms.read_set_cache_bound` gives the gain of caching the previous step's selected pages: the tier fills first with the dense layers and page metadata (for Llama-3-8B at 32K and batch 16, 7.75 of the 11.5 GiB read per step), so the overlap matters only above 7.75 GiB and the gain stays at the capacity bound (1.002 at 100 mm², 1.079 at 4 GiB, peak bandwidth). Figure F4 shows this. With the row-miss accounting of the Phase 3 maps the 4 GiB gain is 1.20, because every KV read of a sparse design is given the per-head page granularity, at which HBM reaches 35 to 46 % of peak. Checked since: the per-head page is right for the selected pages, but the dense first layers and the page metadata (two thirds of the KV bytes at 32K) are stored in pages across all KV heads, as dense reads are, and are charged too slowly. A prototype with that split changes the winning class of 1 of 4,320 Phase 3 direction-check cells (from HBM to compression, at a near tie) and no direction or worked-configuration choice in the weight- or KV-traffic-bound regimes; Quest step times fall by a median of 10 % (up to 48 %), the 4 GiB gain becomes 1.09, capacity-bound worst losses fall 2 to 4 times and the largest real-tier corrections fall from 1,360 % and 184 % to 284 % and 56 %. The correction is not yet applied; the Quest and capacity-tier numbers of Section 4.10 overstate step times by that much. Tests: 1,423 (1,422 pass, 1 skipped).
