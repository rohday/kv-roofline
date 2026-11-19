# Phase 1: Governing Ratios, Ceilings and Regime Maps under Constraints

Project context and status: [`MAIN.md`](../MAIN.md).

## 1. Purpose

The existing results state which intervention wins in each workload, but not why, and not how much any intervention could gain at most. Phase 1 first extends the sweep to the physical limits of the memory system, and then derives from the analytical model:

- the governing ratios that decide the behaviour of a decode step;
- the regime boundaries in closed form;
- the ceiling of each intervention;
- the bottleneck sequence as context grows;
- the improvement of each intervention per added mm² and per added W;
- regime maps under user-specified constraints, giving the winning design and binding limit of every workload.

Each derived expression is checked against the extended sweep. Where the sweep departs from a formula, the departure and its cause are reported as results.

A single "recommended configuration" is not meaningful without the constraints under which a chip is built. Phase 1 therefore states recommendations conditionally: given a set of constraints, the regime map shows the best design for each workload and the limit that binds it. The summary of one memory configuration per regime is produced in Phase 5, once the constraint set is complete.

Phase 1 should answer the following questions with formulas rather than sweep lookups:

1. Why does higher HBM bandwidth win at short context and small batch, and why is its gain exactly 1.8×?
2. Why does KV compression win at long context or large batch, and where exactly is the boundary?
3. Why does Llama-3-70B gain less from compression than Llama-3-8B?
4. Why is the SRAM gain at most 1.05×, and what would be needed to raise it?
5. Why does energy per token reach a floor as batch grows, and what sets the floor?
6. Why does area not separate designs, and which limit does?
7. In which order do the limits bind as context grows, at a given batch size and model?
8. Where exactly does the premise of the problem statement (a shift from compute-bound to KV-bandwidth-bound decode) hold, and where is the shift instead from weight-bandwidth-bound to KV-bandwidth-bound?
9. Under a given set of constraints, which design wins in each workload, and which limit binds it?

## 2. Notation

| Symbol | Meaning |
|---|---|
| N | Number of model parameters |
| W | Weight bytes read per step (2N in BF16) |
| b | KV bytes per token, all layers (2 · layers · KV heads · head dimension · bytes per value) |
| C, B | Context length (tokens), batch size (requests) |
| K | KV bytes read per step = C · B · b · s · f |
| s | Stored-size factor of the KV format relative to BF16, including metadata (1 for BF16, about 3/16 for 2-bit KIVI) |
| f | Read fraction of sparse reads (1 for dense; about budget ÷ C for Quest, plus dense layers and page metadata) |
| BW, P | HBM bandwidth, peak compute (per chip) |
| n | Number of chips |
| R | Ridge point = P / BW (295 FLOP/B on the baseline) |
| I_kv | Arithmetic intensity of KV attention = (query heads ÷ KV heads) / s, in FLOP per byte (4 for 8B and 8 for 70B in BF16) |
| Cap | HBM capacity per chip (192 GB, fixed) |

Llama-3-8B: b = 2 · 32 · 8 · 128 · 2 B = 128 KiB, W ≈ 16.1 GB.
Llama-3-70B: b = 2 · 80 · 8 · 128 · 2 B = 320 KiB, W ≈ 141 GB.

## 3. Sweep extension

The current sweep stops at 6 TB/s of HBM bandwidth (six HBM3E stacks) and evaluates a single chip. These choices set several existing results, notably the 1.8× gain of higher HBM bandwidth. Before the derivations, the sweep is extended:

1. **HBM bandwidth up to the physical limit.** Up to six stacks per chip (the existing die-edge limit) of HBM3, HBM3E or HBM4, reaching 4.02 TB/s with HBM3, 6 TB/s with HBM3E and 12 TB/s with HBM4. The extended grid holds every configuration, that is, every generation with 1 to 6 stacks (18 configurations); the original grid keeps its five target bandwidths.
2. **HBM capacity stays fixed** at 192 GB per chip, the project baseline. Tying capacity to the stack count would give 80 GB for the five HBM3 stacks of an H100, which no longer holds Llama-3-70B in BF16 and would change every existing result. Total capacity therefore varies only through the number of chips.
3. **Peak compute as an input.** The ridge point then follows the chip chosen.
4. **More than one chip.** The number of chips n is a fixed system size chosen by the user from 1, 2, 4 and 8 (default 1), not a maximum; powers of two match how tensor parallelism splits the attention heads. Every design is evaluated on exactly n chips, and a design whose weights and KV cache do not fit in the HBM of n chips is excluded. Capacity, bandwidth and compute scale by n. Communication between chips is not modelled, so multi-chip speeds are upper bounds and are labelled as such. Sweeps and maps of different chip counts are never combined.

**Check.** All results inside the range of the current sweep must be reproduced exactly, and the existing tests must pass.

## 4. Derivations

### 4.1 Governing ratios

| Ratio | Expression | Meaning |
|---|---|---|
| ρ | K / W = C · B · b · s · f / W | Traffic ratio |
| φ | (W + C · B · b · s) / Cap | Capacity ratio (footprint is not reduced by sparse reads) |
| I | (B · W + I_kv · K) / (W + K) = (B + I_kv · ρ) / (1 + ρ) | Arithmetic intensity of the whole step, weight FLOPs plus attention FLOPs |

Model size and model type enter only through W, b, s, f and I_kv. Context and batch enter only through the product C · B, except in the batch term of I.

### 4.2 Regime boundaries

**Traffic crossover (ρ = 1).** KV traffic equals weight traffic at C · B = W / (b · s · f).

- For BF16 and dense reads this gives about 122,500 token-requests for Llama-3-8B and about 431,000 for Llama-3-70B.
- At batch 16 these are 7,658 and 26,932 tokens. Both match the existing crossover function.

**Capacity wall (φ = 1).** The workload stops fitting at C · B = (Cap − W) / (b · s).

- For BF16 this gives about 1.34 million token-requests for Llama-3-8B and about 155,000 for Llama-3-70B.
- Compression moves the wall by 1/s. Sparse reads do not move it.

**Compute boundary (I = R).** The step becomes compute-bound only if (B + I_kv · ρ) / (1 + ρ) ≥ R.

- Because I_kv < R for every format considered, this requires B > R and ρ < (B − R) / (R − I_kv).
- Compute-bound steps therefore need a batch above the ridge point and a small traffic ratio. Above a context C_∞ = W / (b · s · f · (R − I_kv)) no batch is compute-bound; C_∞ grows with KV compression (Section 4.7 of `results.md`).

### 4.3 Throughput and speedup ceilings

When memory-bound, step time is t = (W + K) / BW = W (1 + ρ) / BW, and throughput is B · BW / (W (1 + ρ)). Each intervention changes one term.

**Higher HBM bandwidth (factor k).**

- Speedup S = k while memory-bound, and at most R / I when the step reaches the compute bound.
- The 1.8× result is k = 6 / 3.35, the ratio at the top of the current sweep, not a property of the workload. The extended sweep replaces it with the ratio at the physical stack limit.

**KV compression (byte reduction r = 1 / (s · f)).**

- S = (1 + ρ) / (1 + ρ / r).
- The ceiling as r → ∞ is 1 + ρ: compression cannot remove weight traffic. This is an Amdahl-type bound.
- For a fixed C · B, ρ is about 3.5 times smaller for Llama-3-70B than for Llama-3-8B (W is 8.8 times larger, b is 2.5 times larger), so its ceiling is lower.
- Separately, compression is the only intervention that lowers φ. Beyond the capacity wall its gain is feasibility, not speed.

**Larger SRAM (hit share h, SRAM-to-HBM bandwidth ratio q = BW_SRAM / BW).**

- h is the share of KV bytes served from SRAM. In the current model h = min(1, C_SRAM / KV footprint).
- Summed bound: S = (1 + ρ) / (1 + ρ (1 − h) + ρ h / q).
- Overlapped bound: S = (1 + ρ) / max(1 + ρ (1 − h), ρ h / q).
- Both are limited by h, which is small whenever the footprint is much larger than the SRAM, and by q, which is 1.1 to 1.6 on H100-class SRAM.
- The ceiling in terms of h and q should reproduce the 1.05× maximum of the sweep and state the h and q needed for a given gain.

**Combinations.** The combined design is evaluated by substituting the changed terms into one expression for t. While the step is memory-bound, higher HBM bandwidth and KV compression multiply exactly, S = k (1 + ρ) / (1 + ρ / r); interactions arise only through the SRAM tier and the compute bound.

### 4.4 Energy per token

E_token = [ e_h · (W + K) + e_c · FLOPs + P_static · t ] / B

where e_h is HBM energy per byte and e_c is compute energy per FLOP. In ratio form:

- the weight term is e_h · W / B and falls as 1/B;
- the KV term is e_h · C · b · s · f and is independent of B;
- the compute term per request is independent of B;
- the static term is proportional to t / B.

As B → ∞ at fixed C, energy per token approaches a floor set by the KV, compute and static terms (the static term tends to P_static times the larger of the compute and HBM time per request). The floor falls only through s, f (compression) or e_h (energy per bit of the memory technology). The derivation should reproduce the 1,240 mJ to 673 mJ values for Llama-3-8B at 128K and state the floor in closed form.

Energy reduction from compression has the same form as the speedup, with energy weights in place of byte counts. This explains why selection by energy and by throughput agree except for SRAM, where leakage adds energy without a matching time reduction.

### 4.5 Bottleneck sequence

For a given model, batch size and KV format, the binding limit changes at three context lengths:

| Boundary | Context length | Limit after the boundary |
|---|---|---|
| C₁ | W / (B · b · s · f) | KV traffic instead of weight traffic |
| C₂ | (Cap − W) / (B · b · s) | Capacity: the workload does not fit |
| C₃ | Largest context at which published results validate the compression level, at a score kept of 0.98 (0.95 as a sensitivity check) | Accuracy evidence |

For each model and batch size, Phase 1 tabulates:

- C₁, C₂ and C₃ for each KV format;
- the order in which they occur.

This order is the bottleneck sequence. It shows which intervention addresses each limit, and where an intervention only moves the workload to the next limit.

### 4.6 Improvement per mm² and per W

The problem statement asks for the arithmetic-intensity improvement per unit area and energy. The common scale is I / R, the step intensity relative to the ridge point:

- compression raises I;
- SRAM raises I measured against HBM bytes;
- higher HBM bandwidth lowers R.

While a step is memory-bound and the FLOPs are unchanged, the change in I / R equals the speedup. Sparse reads remove attention FLOPs and dequantization adds FLOPs, so for KV compression the two differ. For each intervention and workload, Phase 1 computes:

- the change in I / R per added mm²;
- the change in energy per token per added mm²;
- the change in I / R per added watt of average power.

The quantities are evaluated by finite differences between adjacent sweep points. The expected result, to be checked, is:

- compression and higher HBM bandwidth both add little area;
- area therefore does not separate them;
- the binding limits are capacity, the HBM stack count needed for a given bandwidth, and accuracy evidence.

If confirmed, this is reported as a result about the problem statement's choice of cost metric. These figures are reported per intervention as an efficiency measure; they are not used to select designs.

### 4.7 Model-side moves (prepared for Phase 2)

The ratios also state how model architecture moves a workload:

| Model feature | What it changes | Effect on the map |
|---|---|---|
| Grouped-query attention ratio | I_kv | Shifts the compute boundary |
| Multi-head latent attention | b, by roughly an order of magnitude | Lowers ρ and φ |
| Mixture of experts | W, through active experts per step | Raises ρ for a given C · B |
| Sliding-window attention | Caps the context in b for the windowed layers | Bounds ρ and φ |
| Speculative decoding | Multiplies I_kv by the number of verified tokens | Raises intensity |

Phase 1 writes these relations. Phase 2 evaluates them on real model configurations.

### 4.8 Regime maps under constraints

**Regimes.** A regime is the class of workloads in which the same limit binds:

- weight-traffic-bound (ρ < 1);
- KV-traffic-bound (ρ ≥ 1 and the workload fits);
- capacity-bound (the workload does not fit without KV compression).

For each model and batch size, each regime is an interval of context length bounded by C₁ and C₂; the KV-traffic-bound interval is empty where C₂ < C₁ (Llama-3-70B on one chip). These intervals are the context-length regimes of the problem statement.

**Constraints.** The user may set:

- the on-chip area budget (added area per chip; default 100 mm²; less SRAM or fewer HBM stacks than the baseline give no credit, and a negative budget is rejected);
- the maximum number of HBM stacks per chip (default 6, the die-edge limit);
- the allowed HBM generations (default all); on the extended grid every configuration of an allowed generation within the stack limit is available, and on the original grid a bandwidth is realized with the oldest allowed generation that reaches it within the stack limit;
- the number of chips (1, 2, 4 or 8; default 1; a fixed system size, not a maximum);
- a power cap per chip, applied to the average power per chip, that is the energy per step divided by the step time and by the number of chips (default none);
- the peak compute per chip, as a number (default 989 TFLOP/s; the energy per FLOP stays the H100 value).

Capacity per chip is fixed at 192 GB and is not a separate input.

**Speed target.** Optionally, a minimum decode speed per request in tokens per second (1 divided by the step time). Designs below it are excluded. A workload with no remaining design is shown as "target not reachable", with the limit that blocks it, which is the binding limit of the fastest design. The target is off by default.

**Rankings.** Designs are ranked by throughput, energy per token or energy-delay product (energy per token times step time per token). Each ranking is available with and without the restriction to the published accuracy range, which gives six combinations. Ties are broken by the ranking metric, then a second metric (energy per token for the throughput ranking, throughput for the other two), then the charged area.

**Map content.** Each workload shows the winning intervention class (the best single-class design), its ranked metric relative to the baseline design on the same number of chips (the speedup for the throughput ranking), the binding limit of the winning design (HBM bandwidth, SRAM, compute, capacity, a constraint, accuracy evidence, or an energy term for the energy rankings) and, when it ranks higher, the best combined design over all classes. Designs with less HBM bandwidth than the baseline compete only under a power cap or where the baseline's HBM is not allowed (a design below it only in SRAM never competes), and a cell won by one is marked. The full winning design (KV format, sparse-read budget, SRAM size, HBM bandwidth, generation and stacks) is written to a file. An empty cell says why: "does not fit", "none within range" (when the published-range restriction is on), "no design allowed" (the constraints exclude every design; the lifting that would allow one is named) or "target not reachable" with the limit.

**Chip count.** A map is computed for one chip count. Designs with different chip counts are never ranked against each other, and a speedup is never computed across chip counts. Comparing KV compression with adding a chip is a side-by-side statement of the maps for two chip counts.

## 5. Verification against the sweep

1. **Exactness.** For every design in the extended sweep, compute throughput, energy per token and feasibility from the closed-form expressions, and compare with the sweep output. Where the model has no extra terms (single tier, BF16, dense reads), agreement is expected to be exact up to rounding.
2. **Departures.** Where the sweep includes terms that the ratios simplify, quantify the difference and attribute it:
   - the KIVI full-precision residual window and group metadata;
   - the dense layers and page metadata of Quest;
   - the summed two-tier bound;
   - attention FLOPs in the compute term.
3. **Collapse.** Plot speedup against ρ for both models and all formats. Points should lie on the curve (1 + ρ) / (1 + ρ / r) for each r. Report the spread and its causes.
4. **Ceilings.** For each intervention, confirm that no sweep design exceeds its ceiling, and report how close the best design comes to it.
5. **Boundaries.** Confirm that the regime map cells change winner where the closed forms predict: at C₁ and C₂ for the original grid, and at the traffic ratio ρ* = (k − 1) / (1 − k / r) in general.
6. **Extension.** Confirm that the extended sweep reproduces the current results inside the old range.

## 6. Deliverables

1. **Sweep extension.** HBM bandwidth to the physical limit, peak compute as an input, and multi-chip workloads (Section 3).
2. **Derivation note.** The expressions of Section 4 with their assumptions. Once checked, it becomes a section of `results.md` in the repository.
3. **Code.** A new package `kvroofline/analysis/` that computes the ratios, boundaries and ceilings for any model configuration and design, with tests that compare it to the existing model. The selection under constraints (regime maps) is in `kvroofline/dse/maps.py`, because it needs the sweep.
4. **Verification report.** Results of Section 5: exactness, attributed departures, collapse spread, ceiling margins, boundary agreement.
5. **Tables.**
   - Bottleneck sequence (C₁, C₂, C₃ per model, batch size and KV format).
   - Improvement per mm² and per W per intervention.
6. **Answers.** The questions of Section 1, each answered with the formula and the number that confirms it.
7. **Regime maps under constraints.** Winning design and binding limit per workload, for every ranking, with and without the published-range restriction (Section 4.8).

## 7. Acceptance criteria

- Every expression in Section 4 is either confirmed exactly by the sweep or has its departure quantified and attributed.
- No sweep design exceeds a derived ceiling.
- The questions of Section 1 are answered with formulas and confirming numbers.
- The extended sweep reproduces the current results inside the old range.
- Regime maps exist for all six ranking combinations and respond to every constraint.
- No winner is chosen across designs with different chip counts.
- All existing tests still pass.

## 8. Open questions

- How f is defined for Quest in the closed form: the budget fraction alone, or including dense layers and page metadata.
- Whether the improvement per mm² uses finite differences on the sweep grid or analytical derivatives.

Settled during planning:

- attention FLOPs stay in the step intensity, because at long context they exceed weight FLOPs (for Llama-3-8B at 128K in BF16, by a factor of about 4.3);
- the power cap applies to the average power per chip of the existing energy model; a peak estimate is not modelled.

## 9. Outside the scope of Phase 1

- New model configurations: Phase 2.
- Memory technologies and the seven measures: Phase 3.
- Measurements: Phase 4.
- Communication between chips and parallelism schemes.
- Dollar cost.
- Figures and the presentation: Phase 5.
- The per-regime summary of one memory configuration: Phase 5. Its rules are fixed now:
  - the memory configuration is fixed per regime, and the KV format is chosen per workload among the formats it supports;
  - the configuration with the smallest worst-case loss against the best design is chosen, and the median loss is reported alongside;
  - ties are broken by the ranking metric, then energy per token, then added area;
  - it is computed for every ranking, with and without the published-range restriction, consistently with the regime map;
  - workloads with no design in range are listed, not counted;
  - it is given per model and then shared across models, with the added loss of sharing.
