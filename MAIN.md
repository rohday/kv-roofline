# Project Overview

**Roofline-Guided Design-Space Exploration for KV-Cache-Bound Long-Context LLM Inference**

Last updated: 2026-11-27

This document states the problem, the framing of the analysis, the plan of work and the current status. The repository layout and conventions are described in [`README.md`](README.md); terms are defined in [`GLOSSARY.md`](GLOSSARY.md); detailed results are in [`results.md`](results.md); the plans of the completed phases (1 to 3) are in [`docs/phase1-plan.md`](docs/phase1-plan.md), [`docs/phase2-plan.md`](docs/phase2-plan.md) and [`docs/phase3-plan.md`](docs/phase3-plan.md), the plan of the phase not yet started in [`docs/phase4-plan.md`](docs/phase4-plan.md), and the plan of the phase in progress in [`docs/phase5-plan.md`](docs/phase5-plan.md).

## 1. Problem statement

The project problem statement ([`problem_statement.txt`](problem_statement.txt)) reads:

> As context length grows, LLM inference shifts from compute-bound to KV-cache-bandwidth-bound. Build a roofline model parameterized by context length, batch size, and quantization, and use it to explore which memory-hierarchy interventions (bigger on-chip SRAM cache, HBM bandwidth increase, KV-cache compression) yield the best arithmetic-intensity improvement per unit area/energy. Deliverable: Parameterized roofline model/tool, design-space exploration results, recommended memory-hierarchy configuration for 2-3 context-length regimes.

The intended audience is memory and accelerator architects. The aim is an account of what limits long-context decode and what the memory system must provide, rather than a list of results per technique.

## 2. Framing

### 2.1 Governing ratios

In the analytical model, a workload (model, context length, batch size) enters a decode step only through three dimensionless numbers, and a design enters through five quantities of its own:

| Ratio | Definition | What it decides |
|---|---|---|
| ρ (traffic ratio) | KV bytes read per step ÷ weight bytes read per step | Which data dominates memory traffic |
| φ (capacity ratio) | (weights + KV footprint) ÷ memory capacity | Whether the workload fits |
| B ÷ R | Batch size ÷ ridge point (R = 295 FLOP/B on the baseline) | Whether weight reads can become compute-bound |

A design enters through the byte reduction r = 1 / (s f) of its KV format, the HBM bandwidth factor k, the SRAM hit share h and speed ratio q, and the KV intensity I_kv. All workloads can therefore be placed on one map, and model size and type enter only through the weight bytes and the KV bytes per token. This reduction holds by construction in a roofline model; whether measured decode follows it is tested in Phase 4.

### 2.2 Interventions as moves

Each intervention either moves a workload on this map or changes how fast the map is traversed, and each has a closed-form ceiling:

| Intervention | Effect |
|---|---|
| KV compression | Lowers ρ and φ and raises the KV intensity |
| Higher HBM bandwidth | Lowers the ridge point; leaves the workload's position unchanged |
| Larger SRAM | Removes a capacity-bounded share of KV traffic from HBM |

The binding limits are weight traffic, KV traffic, memory capacity and accuracy evidence for compression. The order in which they take over as context grows depends on the model, the KV format and the batch size (the bottleneck sequence, Section 4.7 of [`results.md`](results.md)). For Llama-3-70B in BF16, capacity binds before KV traffic, so on one chip there is no KV-traffic-bound regime. With compressed formats, the accuracy evidence binds first at small batch size.

### 2.3 Metric

The problem statement asks for the arithmetic-intensity improvement per unit area and energy. The common scale is the step intensity relative to the ridge point, I / R:

- compression raises I;
- SRAM raises I measured against HBM bytes;
- higher HBM bandwidth lowers R.

While a step is memory-bound, a change in I / R equals the speedup, with two exceptions for KV compression: sparse reads remove attention FLOPs, and dequantization adds FLOPs. Improvements are reported per added mm² and per added watt.

### 2.4 The premise of the problem statement

The problem statement describes a shift from compute-bound to KV-bandwidth-bound decode. In the model, decode is compute-bound only when the batch exceeds the ridge point and KV traffic is small. Across the studied workloads, the observed shift is from weight-bandwidth-bound to KV-bandwidth-bound. Phase 1 states the exact boundary at which the premise holds.

### 2.5 Technology fit

From the position of a workload on the map, the project derives what a KV memory must provide: bandwidth, capacity, write rate, data lifetime and error tolerance. Memory technologies are then compared against these requirements on the seven standard memory measures:

1. latency
2. bandwidth
3. density
4. energy per bit
5. retention
6. endurance
7. error rate

This part extends the problem statement, which names only bigger SRAM and higher HBM bandwidth. The extension stays anchored to them:

- SRAM variants and on-chip alternatives generalize "bigger on-chip SRAM";
- HBM generations generalize "HBM bandwidth increase";
- a capacity tier below HBM is the one new position.

## 3. Deliverables

| Deliverable | How it is met | Status |
|---|---|---|
| Parameterized roofline model and tool | `kvroofline` package; sweep and selection; interactive explorer | Done; extended in Phases 1 to 3 |
| Design-space exploration results | Sweep of 179,200 designs (645,120 in the extended grid, which holds every HBM generation and stack count); regime maps; energy, sensitivity and accuracy-range analyses | Done; explained by the ratios in Phase 1 |
| Recommended memory-hierarchy configuration for 2 to 3 context-length regimes | Regime maps under user-specified constraints, giving the winning design and binding limit of every workload (Phase 1, Section 4.8 of `results.md`); a direction per context interval, bounded by the context at which KV compression starts to beat higher HBM bandwidth (C*, C*_E, C*_EDP per ranking), checked against the maps, with one worked configuration per constraint set (Phase 5) | Maps done (Phase 1); directions, their check and the worked configuration done (Phase 5) |

A regime is the class of workloads in which the same limit binds:

- **weight-traffic-bound:** ρ < 1;
- **KV-traffic-bound:** ρ ≥ 1 and the workload fits;
- **capacity-bound:** the workload does not fit without KV compression.

For each model and batch size, each regime is an interval of context length bounded by the derived boundaries C₁ and C₂; the KV-traffic-bound interval is empty where C₂ < C₁, as for Llama-3-70B on one chip. These intervals are the context-length regimes of the problem statement.

A single "best configuration" has no meaning without the constraints under which a chip is built: ranked by throughput alone, the answer is always the largest HBM bandwidth available. Recommendations are therefore conditional.

**Constraints the user sets:**

- on-chip area budget;
- maximum HBM stacks per chip;
- allowed HBM generations;
- chip count (a fixed system size of 1, 2, 4 or 8);
- power cap per chip;
- peak chip compute;
- optionally, a speed target per request.

In the maps of Phases 2 and 3 the chip count is not set by the user. For each model, the maps are computed on one chip and on the smallest chip count that holds the model's BF16 weights (the smallest count that holds the FP8 weights in the FP8 sensitivity case). Each map is evaluated on exactly one of these counts, and no winner is chosen across counts.

The regime map then gives the best design and the binding limit for every workload. A per-regime memory configuration is stated separately from the KV formats it should support, because compression is a format choice that the hardware enables.

## 4. Project flow

| Step | Question | Phase |
|---|---|---|
| 1. Problem | What does a decode step read, and how does it scale? | 0 |
| 2. Model and governing ratios | Which few numbers decide behaviour? | 1 |
| 3. Regime map | Where does each workload sit, across model sizes and types? | 1, 2 |
| 4. Interventions as moves, with ceilings | What can each intervention gain at most, and why? | 1 |
| 5. Bottleneck sequence and improvement per mm² and per W | What binds after each move? | 1 |
| 6. Regime maps under constraints, then regime recommendations | Under given constraints, which design wins and which limit binds; then which memory configuration per regime | 1, 5 |
| 7. KV requirements and technology fit | Which technology, in which tier, meets the requirements? | 3 |
| 8. Evidence frontier | Where do the conclusions stop being supported by accuracy evidence? | 0, 3 |
| 9. Calibration and limitations | How closely do predictions match measurement? | 4 |

## 5. Phases

| Phase | Content | Status |
|---|---|---|
| 0. Baseline model and sweep | Decode model, two-tier roofline, cost model, sweep, energy per token, accuracy range, attention model | Done |
| 1. Governing ratios, ceilings and regime maps under constraints | Sweep extended to the physical HBM bandwidth limit and to multiple chips; closed-form ratios, boundaries, ceilings, bottleneck sequence and improvement per mm² and per W, checked against the sweep; regime maps under user-specified constraints | Done; Sections 4.6 to 4.8 of [`results.md`](results.md); plan in [`docs/phase1-plan.md`](docs/phase1-plan.md) |
| 2. Model breadth | Model sizes from 1B to 405B; dense GQA, MHA, MLA, MoE, sliding-window and hybrid linear-attention models as points and moves on the map; FP8 weights and an FP8 KV format; speculative decoding | Done; Section 4.9 of [`results.md`](results.md); plan in [`docs/phase2-plan.md`](docs/phase2-plan.md), model configurations in [`docs/phase2-model-configs.md`](docs/phase2-model-configs.md); extends the problem statement |
| 3. KV requirements and technology fit | Requirement specification; memory-technology layer with three tiers and the seven measures | Done; Section 4.10 of [`results.md`](results.md); plan in [`docs/phase3-plan.md`](docs/phase3-plan.md), technologies in [`docs/phase3-technologies.md`](docs/phase3-technologies.md), maps in [`docs/phase3-maps.md`](docs/phase3-maps.md); extends the problem statement |
| 4. Calibration | Measured decode efficiency, per-head attention statistics, the step-to-step overlap of the pages a Quest read selects, and KV bit-error tolerance on small models; then the placement of Quest-selected pages on chip, evaluated with the three-tier model of Phase 3 | Done in reduced scope: decode efficiency η from published measurements (η_w = 0.70, η_kv = 0.65), fed into the model as a calibrated case; attention concentration and page overlap measured from existing captures on two small models; bit-error tolerance not measured: [`docs/phase4-plan.md`](docs/phase4-plan.md) |
| 5. Results and visualization | Regime recommendations (a direction per context interval, with a worked configuration); figures chosen per result | In progress: directions, their check and the worked configuration done; figures and presentation pending; plan: [`docs/phase5-plan.md`](docs/phase5-plan.md) |

Phase 2 adds points to the map that Phase 1 defines. Each decode step reports, for every data class, the quantities that Phase 3 needs:

- bytes read;
- bytes written;
- access granularity;
- data lifetime;
- footprint.

Phase 2 introduces this per-class record for every model type and fills bytes read, bytes written and footprint ([`docs/phase2-plan.md`](docs/phase2-plan.md), Section 4); Phase 3 fills access granularity and data lifetime.

## 6. Results so far

All speed results assume ideal hardware efficiency (η = 1) and are model predictions. Details and reproduction steps are in [`results.md`](results.md).

- **Decode is memory-bound at every batch size on the baseline chip.** With HBM bandwidth of 5 TB/s or more the ridge point falls below 256, and some designs at batch 256 become compute-bound: 9,829 designs of the extended grid, of which 2,383 are feasible on one chip, 6,522 on 2 to 8 chips (upper bounds, no communication) and 924 on none (Section 4.7 of `results.md`).
  - KV attention has an arithmetic intensity of 4 (Llama-3-8B) or 8 (Llama-3-70B) FLOP/B in BF16, and about 21 or 42 with 2-bit KIVI, against a ridge point of 295.
  - This is established in prior work (AttAcc, NeuPIMs, Lamina) and is the starting point of the project.
- **KV compression wins above the switch point ρ\*, and where the cache does not fit,** with speedups of about 2× to 8×. ρ\* = (k − 1) / (1 − k / r) depends on the HBM bandwidth factor k and the byte reduction r. For Llama-3-8B at 2K to 32K, inside the published accuracy range, it is 0.86 to 1.38 against HBM at 6 TB/s and 3.1 to 17.6 against 12 TB/s (unrestricted compression: 0.83 to 1.06 and 2.8 to 5.2); above 32K no compressed design is inside the range. 36 of 80 workloads do not fit in 192 GB of HBM without compression. Llama-3-70B on one chip has no KV-traffic-bound regime.
- **Higher HBM bandwidth wins below ρ\*,** with 1.8× at 6 TB/s and 3.58× at 12 TB/s, the stack limit (extended sweep). Each equals the HBM bandwidth ratio to the baseline.
- **Larger SRAM gives at most 1.05× in any workload of the sweep** (up to 1 GiB and 16 TB/s of SRAM bandwidth). The closed-form ceiling is 1.65× for an SRAM as large as the weights (16 GB, about 5,500 mm²) at 16 TB/s, and (1 + ρ) / (1 + ρ / q) with the whole cache in SRAM, for example 2.78× for Llama-3-8B at 32K and batch 16. Adding 1 GiB raises energy per token by 21% (Llama-3-8B, 32K, batch 16: 212 to 256 mJ).
- **Energy per token reaches a floor as batch grows,** because weight reads are shared across the batch and KV reads, compute and static power are not. For Llama-3-8B at 128K in BF16 the model gives 1,240 mJ at batch 1 and a closed-form floor of 671 mJ, approached within 1.3% at batch 64 on 8 chips; 672.8 mJ at batch 256 is not feasible. With KV compression the floor is lower (187 mJ with 2-bit KIVI).
- **Area does not separate the designs in this cost model.** Compression and higher HBM bandwidth each add less than 20 mm² (an HBM stack is counted as its PHY and controller, 16.2 mm²).
- **Accuracy is treated as an input range.**
  - Above 64K tokens, the fastest designs lie outside the compression levels that published methods validate.
  - Restricting selection to validated designs keeps a median throughput of 0.98 up to 32K, about 0.50 at 64K and 128K, and about 0.23 at 256K.
- **Regime maps under constraints** (Section 4.8 of `results.md`; 80 workloads, of which 22 do not fit on one chip; the counts are printed by `python -m kvroofline.dse.maps --summary`).
  - The constraint sets are named by the HBM generations they allow: HBM3 only (4.02 TB/s with six stacks, 1.20×), up to HBM3E (6 TB/s, 1.79×) and up to HBM4 (12 TB/s, 3.57× to 3.58×). Higher HBM bandwidth wins 18, 28 and 37 workloads and KV compression 40, 30 and 21 in these sets, of which 14 workloads are forced to compress by capacity (the baseline does not fit). Among the 44 workloads in which the baseline fits, KV compression wins 26, 16 and 7.
  - The best combined design (KV compression together with higher HBM bandwidth) is faster than the class winner in all 44 of these workloads, with a median speedup of 4.56× against 3.58× for the winner in up to HBM4. Power in the model, per chip: in up to HBM4 without the accuracy restriction, the best combined designs reach 850 W and 11 of the 58 exceed 700 W; within the published range they reach 901 W and 8 of the 52 exceed 700 W. No winner exceeds 700 W: the maximum is 666 W in up to HBM4, and 669 W over the winners of all 8 maps (three constraint sets and the two-chip set, each unrestricted and within the published range).
  - The power figures are statements of the model: the compute energy per FLOP (0.71 pJ) is derived from the TDP and may include HBM power, and the static power of the compute die is not modelled.
  - The published accuracy range leaves 6 workloads without a design and is the binding limit of 15 more.
  - On two chips with HBM3 and HBM3E, 4 workloads that need compression to fit on one chip are won by higher HBM bandwidth, with 2.25× to 2.32× the throughput and 9% to 26% more energy per token, assuming ideal scaling, no cost for the second chip and BF16 needing no accuracy evidence.
  - Designs with less HBM bandwidth than the baseline compete only under a power cap or where the baseline's HBM is not allowed; under caps of 500, 300 and 200 W, 1, 1 and 6 workloads are won by one.
- **Model breadth (Phase 2; Section 4.9 of `results.md`).** 20 models from 1B to 671B: dense GQA and MHA, sliding-window and local-global, MoE, MLA and hybrid linear attention.
  - The Phase 1 conclusions hold for every model once ρ, φ and I are taken per layer group: ρ = (K + K_rec) / W_r(B), with the recurrent state as a constant term and the weights read depending on the batch for MoE. With the exact byte reduction, every memory-bound speedup of KV compression equals (1 + ρ) / (1 + ρ_kv / r + ρ_rec), and the switch point ρ\* predicts the winner in 1,676 of 1,677 contested map cells.
  - Architecture moves a workload along ρ. At 32K and batch 16 (on the chips that hold the BF16 weights), ρ is 4.28 for Llama-3-8B, 20.4 for the MHA Llama-2-7B, 0.066 for the MLA DeepSeek-V3, 0.20 to 1.28 for MoE models, 0.59 for the all-windowed Mistral-7B, 0.92 to 5.49 for the local-global Gemma models (set by their share of global layers) and 0.096 to 0.30 for hybrids. At batch 16, the MHA Llama-2-7B reaches the KV-traffic-bound regime (C₁) 4.8 times earlier and the capacity wall (C₂) 3.9 times earlier than the GQA Llama-3-8B; MLA, large MoE, all-windowed and hybrid models stay weight-traffic-bound to long context, so KV compression wins mainly with HBM3 only.
  - Capacity binds before traffic for the large MoE models from batch 16 (Qwen3-235B-A22B, DeepSeek-V3); an all-windowed model (Mistral-7B) never reaches the capacity wall on one chip.
  - MLA is the only attention that becomes compute-bound at long context: DeepSeek-V3 at 12 TB/s (I_kv = 241.8 FLOP/B against R = 82) above 546,028 tokens at B=1, 248,635 at B=16 and 31,864 at B=256.
  - FP8 weights halve W, which halves C₁, doubles ρ and adds KV-compression wins (Llama-3-8B up to HBM4: 12 instead of 7). The smallest chip count that holds the weights is 4 for DeepSeek-V3 and Llama-3.1-405B in FP8 and 8 in BF16; each is a separate map.
  - Speculative decoding gains its accepted tokens per step τ while memory-bound and beats 12 TB/s HBM from an acceptance of 0.832 with 4 drafted tokens on dense models. On MoE models every verified position is routed, so more experts are read and it never beats 12 TB/s HBM at batch 1.
  - Larger SRAM wins no workload of any model, ranking or sensitivity case; its ceiling rises to 1.56× only for a 1B model with FP8 weights.
  - Published accuracy evidence exists for every architecture family, mostly measured on other members of the family; with each model's own evidence only, KV compression wins 64 instead of 244 published-range workloads.
- **KV requirements and technology fit (Phase 3; Section 4.10 of `results.md`).** Reference subset of five models, at 50 tokens per second per request, output 1,024 tokens and a device lifetime of 5 years, per chip on the chips that hold the BF16 weights.
  - Read bandwidth is the binding requirement: weights and active experts need up to 7.1 TB/s per chip (Llama-3-70B on one chip) and global KV up to 8.6 TB/s, which only six HBM4 stacks provide (1.7× and 1.4× margin).
  - Every data class that is written (global and windowed KV, latent, recurrent state) excludes STT-MRAM, high-bandwidth flash, NAND SSD, ReRAM and PCM on endurance. Global KV on STT-MRAM would need contexts of at least 7,890 tokens at nominal endurance.
  - On-chip tier: a gain of 1.2 over the baseline SRAM needs 2,700 mm² (3D SRAM) to 120,000 mm² (silicon gain cells) per chip, and a gain of 2 is out of reach (q ≤ 1.93 against five HBM3 stacks, q ≤ 0.54 against six HBM4 stacks). In the maps an on-chip technology never wins a contested workload under the throughput ranking, in any of the 19 sensitivity cases; the best design with every option beats the best Phase 2 design by a median of 0.07% (at most 4.8%, with on-chip technologies at their high corner).
  - Capacity tier: it never wins a workload that already fits; it makes 429 cells fit that nothing fitted, and in the 492 cells that need it the fastest design runs at 0.0026 to 74 tokens per second per request (median 1.5; throughput ranking, all maps).
  - Granularity: 90% of the peak needs requests of 41.6 KiB on five HBM3 stacks and 88.6 KiB on six HBM4 stacks; Quest's per-head 4 KiB pages reach 46% (HBM3) and 38% (HBM4).
  - The raw bit-error rates of STT-MRAM and PCM (10⁻⁸) and SOT-MRAM (10⁻⁶) lie inside the tolerated range of 10⁻¹⁵ to 10⁻⁶, so whether their standard ECC suffices for KV is the Phase 4 measurement.
  - The answer of Phases 1 and 2 does not change: no winner changes under the throughput or energy-delay ranking in any sensitivity case, and higher HBM bandwidth wins 631 and KV compression 149 of 780 contested cells (throughput ranking).
- **Attention concentration.**
  - A 1K-token sparse-read budget misses at most 1% of attention only if the power-law exponent α is at least 1.43 to 1.61.
  - α and the step-to-step overlap of selected pages were measured on two 3B and 4B models (Phase 4, `data/measurements/`): the median head misses 0.7 to 3.6 % of attention mass with a 1K-token budget, and 66 to 79 % of selected pages recur at the next step; neither changes an on-chip conclusion, which capacity bounds.

## 7. Design decisions

| Decision | Reason |
|---|---|
| Accuracy is an input range from published results, not predicted by the model | Accuracy loss depends on model and task, not only on bytes per token |
| Attention-model results are stated as thresholds on α, not as presets | Measured concentration varies widely between heads and layers |
| Ratios and moves first, technology fit second; figures chosen after results exist | Each result should explain the next question rather than add breadth |
| Recommendations are conditional on user-specified constraints (area budget, HBM stacks and generations, chip count, power cap, peak compute, optional speed target); dollar cost is not modelled | Physical limits can be sourced; prices cannot |
| HBM capacity stays fixed at 192 GB per chip; total capacity varies only through the chip count | Tying capacity to stacks would make the H100 baseline 80 GB and change every existing result |
| The chip count is a fixed system size (1, 2, 4 or 8) chosen by the user, never a maximum; every design is evaluated on exactly that many chips with ideal scaling and no communication model, a design that does not fit is excluded, a winner is never chosen across different chip counts, and speedups are taken against the baseline on the same chip count | Answers whether to compress or add a chip as a side-by-side statement, without comparing unlike systems |
| Phases 2 and 3: for each model, the maps use one chip and the smallest chip count that holds its BF16 weights (FP8 weights in the FP8 sensitivity case); each map is evaluated on exactly one count, and no winner is chosen across counts | Models from 1B to 671B parameters differ in the chips their weights need; one chip is the system of Phases 0 and 1, and the smallest count that holds the weights is the smallest system on which the model runs at all |
| The extended grid holds every HBM configuration (HBM3, HBM3E and HBM4 with 1 to 6 stacks); the allowed generations and the stack limit filter these configurations, and every configuration other than the baseline's five HBM3 stacks is an HBM intervention, with a bandwidth below 3.35 TB/s counted as below the baseline. The original grid keeps its bandwidth list | A bandwidth does not identify a design (2, 4 and 6 TB/s occur in two generations with different energy per byte), and the original grid must still reproduce the first sweep |
| In regime maps, designs with less HBM bandwidth than the baseline compete only when a power cap is set or the baseline's HBM (five HBM3 stacks) is not allowed, and a cell won by one is marked; a design below the baseline only in SRAM (32 MiB against 37.5 MiB) never competes | Below-baseline designs keep cells non-empty where a cap or a stack limit excludes the baseline, and are excluded elsewhere so that default maps are unchanged; the 32 MiB SRAM is marginally faster at high HBM bandwidth and would make the best design depend on whether the baseline's HBM is allowed |
| The area budget gives no credit for fewer HBM stacks or less SRAM than the baseline; the reported added area keeps its sign; a negative budget is rejected | A smaller HBM or SRAM would otherwise pay for added hardware elsewhere, and the budget is a limit on added area |
| Improvement per mm² and per W is reported per intervention but not used to select designs | Without a cost input it would favour arbitrarily small changes |
| Phase 3: three tiers (on-chip, main, optional capacity tier) | Covers offloading of cold KV and inactive experts |
| Phase 3 placement: hot KV may go on chip; cold KV and inactive experts may go to the capacity tier; dense-model weights stay in main memory | Keeps the design space traceable |
| Phase 3 latency: Little's-law effective bandwidth, checked against Ramulator2 | Sparse reads at page granularity may not reach peak bandwidth |
| Phase 3 error rate: ECC overhead modelled; KV error tolerance measured in Phase 4 | Tolerance has no analytical source |
| Model breadth is analytical, calibrated by measured runs on two to three small models | Large models cannot be run locally |
| "Retention" denotes memory retention time; the accuracy measure is called "score kept" | Avoids one term with two meanings |
| Phase 2: accuracy evidence counts for the whole architecture family of the measured model, with evidence of each model only as a sensitivity case; BABILong admitted as a long-context benchmark for the Phase 2 evidence | Most architectures have published evidence on one or two members only; the sensitivity case shows how much the results depend on the transfer |
| Phase 2: weights counted as W = p_w N (including the whole embedding table), BF16 by default with FP8 as a sensitivity case | Keeps every Phase 0 and 1 result unchanged; the overcount is 6.5% for Llama-3-8B and is stated as a caveat |

## 8. Open items

- Phase 4 calibrated only the decode efficiency, from published measurements; per-head attention fits and KV error tolerance remain unmeasured ([`docs/phase4-plan.md`](docs/phase4-plan.md), Section 10).
- The Phase 3 open questions (capacity-tier technologies, lifetime target, output lengths, node scaling, MoE routing statistics) were decided in [`docs/phase3-plan.md`](docs/phase3-plan.md), Section 10: high-bandwidth flash enters the capacity tier, ReRAM and PCM are checked against the requirements only; 5 years with 3 and 7 as sensitivity; output lengths of 256 to 16K tokens checked against the Azure traces; values kept at their published node; the routing of Phase 2.
