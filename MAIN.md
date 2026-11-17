# Project Overview

**Roofline-Guided Design-Space Exploration for KV-Cache-Bound Long-Context LLM Inference**

Last updated: 2026-11-17

This document states the problem, the framing of the analysis, the plan of work and the current status. The repository layout and conventions are described in [`README.md`](README.md); terms are defined in [`GLOSSARY.md`](GLOSSARY.md); detailed results are in [`results.md`](results.md); the plan of the phase in progress is in [`docs/phase1-plan.md`](docs/phase1-plan.md).

## 1. Problem statement

The project problem statement ([`problem_statement.txt`](problem_statement.txt)) reads:

> As context length grows, LLM inference shifts from compute-bound to KV-cache-bandwidth-bound. Build a roofline model parameterized by context length, batch size, and quantization, and use it to explore which memory-hierarchy interventions (bigger on-chip SRAM cache, HBM bandwidth increase, KV-cache compression) yield the best arithmetic-intensity improvement per unit area/energy. Deliverable: Parameterized roofline model/tool, design-space exploration results, recommended memory-hierarchy configuration for 2-3 context-length regimes.

The intended audience is memory and accelerator architects. The aim is an account of what limits long-context decode and what the memory system must provide, rather than a list of results per technique.

## 2. Framing

### 2.1 Governing ratios

In the analytical model, context length, batch size, model size and model type affect a decode step only through three dimensionless numbers:

| Ratio | Definition | What it decides |
|---|---|---|
| ρ (traffic ratio) | KV bytes read per step ÷ weight bytes read per step | Which data dominates memory traffic |
| φ (capacity ratio) | (weights + KV footprint) ÷ memory capacity | Whether the workload fits |
| B ÷ R | Batch size ÷ ridge point (R = 295 FLOP/B on the baseline) | Whether weight reads can become compute-bound |

All workloads can therefore be placed on one map, and model size and type enter only through the weight bytes and the KV bytes per token. This reduction holds by construction in a roofline model; whether measured decode follows it is tested in Phase 4.

### 2.2 Interventions as moves

Each intervention either moves a workload on this map or changes how fast the map is traversed, and each has a closed-form ceiling:

| Intervention | Effect |
|---|---|
| KV compression | Lowers ρ and φ and raises the KV intensity |
| Higher HBM bandwidth | Lowers the ridge point; leaves the workload's position unchanged |
| Larger SRAM | Removes a capacity-bounded share of KV traffic from HBM |

As context grows, the binding limit moves in a fixed order:

1. weight traffic;
2. KV traffic;
3. memory capacity;
4. accuracy evidence for compression.

### 2.3 Metric

The problem statement asks for the arithmetic-intensity improvement per unit area and energy. The common scale is the step intensity relative to the ridge point, I / R:

- compression raises I;
- SRAM raises I measured against HBM bytes;
- higher HBM bandwidth lowers R.

While a step is memory-bound, a change in I / R equals the speedup. Improvements are reported per added mm² and per added watt.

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
| Design-space exploration results | Sweep of 179,200 designs; regime maps; energy, sensitivity and accuracy-range analyses | Done; explained by the ratios in Phase 1 |
| Recommended memory-hierarchy configuration for 2 to 3 context-length regimes | Regime maps under user-specified constraints, giving the winning design and binding limit of every workload (Phase 1); one memory configuration per regime once the constraint set is complete (Phase 5) | Phase 1, Phase 5 |

A regime is the class of workloads in which the same limit binds:

- **weight-traffic-bound:** ρ < 1;
- **KV-traffic-bound:** ρ ≥ 1 and the workload fits;
- **capacity-bound:** the workload does not fit without KV compression.

For each model and batch size, each regime is an interval of context length bounded by the derived boundaries C₁ and C₂. These intervals are the context-length regimes of the problem statement.

A single "best configuration" has no meaning without the constraints under which a chip is built: ranked by throughput alone, the answer is always the largest HBM bandwidth available. Recommendations are therefore conditional.

**Constraints the user sets:**

- on-chip area budget;
- maximum HBM stacks per chip;
- allowed HBM generations;
- maximum chip count;
- power cap per chip;
- peak chip compute;
- optionally, a speed target per request.

The regime map then gives the best design and the binding limit for every workload. A per-regime memory configuration is stated separately from the KV formats it should support, because compression is a format choice that the hardware enables.

## 4. Project flow

| Step | Question | Phase |
|---|---|---|
| 1. Problem | What does a decode step read, and how does it scale? | 0 (done) |
| 2. Model and governing ratios | Which few numbers decide behaviour? | 1 |
| 3. Regime map | Where does each workload sit, across model sizes and types? | 1, 2 |
| 4. Interventions as moves, with ceilings | What can each intervention gain at most, and why? | 1 |
| 5. Bottleneck sequence and improvement per mm² and per W | What binds after each move? | 1 |
| 6. Regime maps under constraints, then regime recommendations | Under given constraints, which design wins and which limit binds; then which memory configuration per regime | 1, 5 |
| 7. KV requirements and technology fit | Which technology, in which tier, meets the requirements? | 3 |
| 8. Evidence frontier | Where do the conclusions stop being supported by accuracy evidence? | 0 (done), 3 |
| 9. Calibration and limitations | How closely do predictions match measurement? | 4 |

## 5. Phases

| Phase | Content | Status |
|---|---|---|
| 0. Baseline model and sweep | Decode model, two-tier roofline, cost model, sweep, energy per token, accuracy range, attention model | Done |
| 1. Governing ratios, ceilings and regime maps under constraints | Sweep extended to the physical HBM bandwidth limit and to multiple chips; closed-form ratios, boundaries, ceilings, bottleneck sequence and improvement per mm² and per W, checked against the sweep; regime maps under user-specified constraints | Next; [`docs/phase1-plan.md`](docs/phase1-plan.md) |
| 2. Model breadth | Model sizes from 1B to 405B; dense GQA, MHA, MLA, MoE and sliding-window models as points and moves on the map | Planned; extends the problem statement |
| 3. KV requirements and technology fit | Requirement specification; memory-technology layer with three tiers and the seven measures | Planned; extends the problem statement |
| 4. Calibration | Measured decode efficiency, per-head attention statistics and KV bit-error tolerance on small models | Planned |
| 5. Results and visualization | Regime recommendations (one memory configuration per regime); figures chosen per result | Planned |

Phase 2 adds points to the map that Phase 1 defines. Phase 3 begins by fixing the quantities each decode step reports for every data class:

- bytes read;
- bytes written;
- access granularity;
- data lifetime;
- footprint.

The Phase 2 model types must then report the same quantities.

## 6. Results so far

All speed results assume ideal hardware efficiency (η = 1) and are model predictions. Details and reproduction steps are in [`results.md`](results.md).

- **Decode is memory-bound at every batch size studied.**
  - KV attention has an arithmetic intensity of 4 (Llama-3-8B) or 8 (Llama-3-70B) FLOP/B in BF16, and about 21 or 42 with 2-bit KIVI, against a ridge point of 295.
  - This is established in prior work (AttAcc, NeuPIMs, Lamina) and is the starting point of the project.
- **KV compression wins where KV traffic dominates or the cache does not fit,** with speedups of about 2× to 8×. 36 of 80 workloads do not fit in 192 GB of HBM without compression.
- **Higher HBM bandwidth wins where weight traffic dominates,** with 1.8× at 6 TB/s. This equals the ratio of the highest swept bandwidth to the baseline; Phase 1 extends the sweep to the physical stack limit.
- **Larger SRAM gives at most 1.05× in any workload.** Adding 1 GiB raises energy per token by 21% (Llama-3-8B, 32K, batch 16: 212 to 256 mJ).
- **Energy per token reaches a floor as batch grows,** because weight reads are shared across the batch and KV reads and compute are not (Llama-3-8B, 128K: 1,240 mJ at batch 1 to 673 mJ at batch 256).
- **Area does not separate the designs.** Compression and higher HBM bandwidth each add less than 20 mm².
- **Accuracy is treated as an input range.**
  - Above 64K tokens, the fastest designs lie outside the compression levels that published methods validate.
  - Restricting selection to validated designs keeps a median throughput of 0.98 up to 32K, about 0.50 at 64K and 128K, and about 0.23 at 256K.
- **Attention concentration.**
  - A 1K-token sparse-read budget misses at most 1% of attention only if the power-law exponent α is at least 1.43 to 1.61.
  - A first measurement on two small models found α ≈ 0.9 to 1.3 and a median missed attention of 0.8 to 3.7%.

## 7. Design decisions

| Decision | Reason |
|---|---|
| Accuracy is an input range from published results, not predicted by the model | Accuracy loss depends on model and task, not only on bytes per token |
| Attention-model results are stated as thresholds on α, not as presets | Measured concentration varies widely between heads and layers |
| Ratios and moves first, technology fit second; figures chosen after results exist | Each result should explain the next question rather than add breadth |
| Recommendations are conditional on user-specified constraints (area budget, HBM stacks and generations, chip count, power cap, peak compute, optional speed target); dollar cost is not modelled | Physical limits can be sourced; prices cannot |
| HBM capacity stays fixed at 192 GB per chip; total capacity varies only through the chip count | Tying capacity to stacks would make the H100 baseline 80 GB and change every existing result |
| A workload that does not fit on one chip uses the smallest power-of-two chip count that fits, with ideal scaling and no communication model; winners are never chosen across different chip counts | Answers whether to compress or add a chip without comparing unlike systems |
| Improvement per mm² and per W is reported per intervention but not used to select designs | Without a cost input it would favour arbitrarily small changes |
| Phase 3: three tiers (on-chip, main, optional capacity tier) | Covers offloading of cold KV and inactive experts |
| Phase 3 placement: hot KV may go on chip; cold KV and inactive experts may go to the capacity tier; dense-model weights stay in main memory | Keeps the design space traceable |
| Phase 3 latency: Little's-law effective bandwidth, checked against Ramulator2 | Sparse reads at page granularity may not reach peak bandwidth |
| Phase 3 error rate: ECC overhead modelled; KV error tolerance measured in Phase 4 | Tolerance has no analytical source |
| Model breadth is analytical, calibrated by measured runs on two to three small models | Large models cannot be run locally |
| "Retention" denotes memory retention time; the accuracy measure is called "score kept" | Avoids one term with two meanings |

## 8. Open items

- Measurements (per-head attention fits, efficiency calibration) wait for access to the GPU host.
- **Phase 3 open questions:**
  - whether high-bandwidth flash, ReRAM and PCM enter the capacity tier;
  - the lifetime target (5 years assumed);
  - the distribution of output lengths;
  - node scaling of simulator values;
  - MoE routing statistics.
