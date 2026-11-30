# Phase 5: Regime Recommendations, Figures and Presentation

Project context and status: [`MAIN.md`](../MAIN.md). Previous phases: [`phase3-plan.md`](phase3-plan.md) (results in Section 4.10 of [`results.md`](../results.md)) and [`phase4-plan.md`](phase4-plan.md) (scope pending).

Status: **Tentative** (2026-11-21; Section 2 rewritten 2026-11-27). Drafted before the scope of Phase 4 is decided; everything here runs on the nominal results of Phases 0 to 3, and Phase 4 results enter only where Section 7 says so. Proposed decisions are in Section 10; questions still open are in Section 11.

## 1. Purpose

The problem statement asks for three deliverables: a parameterized roofline model and tool, design-space exploration results, and a recommended memory-hierarchy configuration for 2–3 context-length regimes. The first two are done. The regime maps of Phases 1 to 3 give the best design of every workload under a constraint set, but not yet a statement, per regime, of which way the memory hierarchy should move and why. A single configuration per regime would not be enough on its own: ranked by throughput it reduces to the most HBM bandwidth the constraints allow, and it does not say why it wins or where it stops winning. The recommendation is therefore stated as a direction per regime (which intervention first, which next), derived from the trends of Phases 1 to 3 and their closed forms, checked against the regime maps, and illustrated by one worked configuration per constraint set. Phase 5 completes the third deliverable and prepares the final presentation (4 December 2026, 15 minutes).

It also answers the mid-evaluation feedback: the figures shown then (the mid-evaluation explorer, `KV Decode Explorer.html`) varied one parameter at a time, and the regime map showed only which option wins. The figures of Phase 5 show the combined effect of several parameters, as value heatmaps and contour maps.

Phase 5 answers:

1. **Trends.** Which trends of Phases 1 to 3 decide the outcome, stated as a direction (what changes when context, batch, model type or chip count changes), the mechanism (which ratio moves, in closed form), the consequence for the memory hierarchy, and the limit where the trend stops?
2. **Context-length regimes.** For each model and batch size, which context lengths fall in each regime (the intervals between the derived boundaries C₁ and C₂), and for which models and batch sizes a regime does not exist, so that the recommendation is stated per context-length regime as the problem statement asks?
3. **Regime directions.** For each context interval (below the decision boundary at which compression starts to pay, from it to the capacity wall, beyond the wall), which intervention should come first and which next, why (the ceiling, switch point or capacity condition that decides it), where the direction stops, and in what share of the regime's workloads the winners of the regime maps follow it?
4. **Worked configuration.** Under each constraint set, which single memory configuration loses least against the best design of every workload in the regime, how large are the worst and median losses, how much is lost when it is shared across models or regimes, and does it agree with the direction?
5. **Robustness.** Do the directions and the worked configuration change with the ranking (throughput, energy per token, energy-delay product), the published-range restriction (family evidence or only evidence measured on the model), the constraint set and the sensitivity cases of Phases 2 and 3?
6. **Combined effects.** How do pairs of parameters act together (context and batch, HBM bandwidth and KV compression, on-chip capacity and attention concentration, capacity tier and context), and where do the closed forms of Phases 1 and 3 predict the contours?

## 2. Regime directions

The recommendation is built in four steps: the regimes and decision boundaries as context intervals (Section 2.1), the trends that decide the outcome (Section 2.2), a direction per context interval derived from them (Section 2.3), and a check of each direction against the regime maps (Section 2.4). One configuration per regime and constraint set is then computed as a worked instance (Section 2.5). Figures, `results.md` and the presentation state the trends and directions first and use the worked configuration as an example.

### 2.1 Regimes as context intervals

- **Regime of a workload:** taken at the baseline design (BF16 KV, five HBM3 stacks, baseline SRAM), as defined in `MAIN.md`, Section 3: weight-traffic-bound if ρ < 1, KV-traffic-bound if ρ ≥ 1 and the workload fits, capacity-bound if it does not fit. A workload keeps its regime when a design moves it (KV compression lowers ρ), so that the direction answers "what to build for workloads of this kind".
- **Intervals:** per model and batch size, weight-traffic-bound below C₁ (where ρ = 1), KV-traffic-bound from C₁ to C₂ (the capacity wall), capacity-bound above C₂. These intervals describe where the traffic is; they do not decide the intervention.
- **Decision boundaries:** per model, batch size, constraint set, ranking and published-range scope, the context at which KV compression starts to beat higher HBM bandwidth: C* for throughput (where ρ = ρ*), C*_E for energy (where ρ = ρ*_E) and C*_EDP for the energy-delay product (Section 2.2, T4 and T7). With k the largest HBM factor the constraint set allows and r the best KV design (inside the published range in that scope), C* can lie below or above C₁. Where all three exist (730 of 960 model, batch, weight, constraint-set and scope rows), C*_E ≤ C*_EDP ≤ C*.
- **Existence of the KV-traffic-bound regime:** the interval is empty where C₂ < C₁, that is where ρ at the capacity wall is below 1. For dense reads of BF16 KV, ρ at the wall is (n·Cap − W_stored)/W_read(B), with W_read(B) the weight bytes read per step at batch B. For a dense model W_read = W_stored, so the regime exists only if W < n·Cap/2. Under the smallest power-of-two chip count that holds the weights (`MAIN.md`, Section 7), every dense model on two or more chips has W > n·Cap/2 (otherwise half the chips would hold it), so it has no KV-traffic-bound regime. For MoE and hybrid models W_read grows with batch, so the regime can exist at batch 1 and disappear at larger batches. Computed for the 20 models (BF16 weights): the regime is absent for 2 models at batch 1 (Llama-3-70B, Llama-3.1-405B), 6 at batch 16 (adding Qwen3-235B-A22B, DeepSeek-V3, Jamba-v0.1, Qwen3-Next-80B-A3B) and 7 at batch 256 (adding gpt-oss-120b). With FP8 weights it is absent for 1, 3 and 4. The windowed Mistral-7B has a capped KV per request and never reaches ρ = 1 at batch 1 or 16. This result follows from the chip-count rule and is stated as conditional on it.

The recommendation table gives, per model at batch 1, 16 and 64 and per constraint set, C₁, C*, C*_E, C*_EDP, C₂ and C₃, and marks the models and batch sizes for which the KV-traffic-bound regime is absent. An absent regime does not mean that compression never pays first: Llama-3-70B at batch 1 on one chip has no KV-traffic-bound regime, yet under HBM3 only C* = 88,122 tokens lies below its capacity wall (155,029) with unrestricted KV designs (none inside the published range, which ends at 32K).

### 2.2 Trends

Each trend is a statement about direction, with its mechanism in closed form, its consequence for the memory hierarchy and the limit where it stops. The values below are from `results.md` (Sections 4.7 to 4.10), the Phase 2 boundary tables (`python -m kvroofline.analysis.phase2`) and the direction check (`python -m kvroofline.dse.regime_config`).

| # | Trend | Mechanism | Consequence | Where it stops |
|---|---|---|---|---|
| T1 | Longer context or larger batch moves the bottleneck from the weights to the KV cache | ρ grows linearly in C·B; for dense reads C₁ = W_read(B)/(B·b_kv), with b_kv the KV bytes per token (Llama-3-8B, batch 16: 7,658 tokens) | C₁ describes where the traffic is, not which intervention wins: below C₁ the ceiling of KV compression, (1+ρ)/(1+ρ/r), is below 2, but when the allowed HBM factor k is small that still exceeds k (T4). A mixed batch is placed by its mean context, weighted by decode steps, since ρ depends on B times that mean; batch and mean context therefore trade one for one | The compute bound (C_∞, large batch); the capacity wall |
| T2 | Model type sets where C₁ lies and how it moves with batch | b_kv: MHA against GQA (Llama-2-7B 1,607 tokens against Llama-3-8B 7,658 at batch 16), MLA (DeepSeek-V2-Lite 51,146); W_read(B): from batch 1 to 256, C₁ falls 256× for dense models, 12.6–70.6× for MoE, MLA-MoE and hybrid models (more experts are read as batch grows), 492–1,711× for local-global models (at large batch C₁ lies inside the window, where every layer holds full KV); windowed KV is capped (Mistral-7B never crosses at batch 1 or 16) | The same chip is in different regimes for different models at the same context and batch | Per model; restated per regime in Section 2.1 |
| T3 | Whether a KV-traffic-bound regime exists is set by weights against capacity, not by attention type | ρ at the wall = (n·Cap − W_stored)/W_read(B) (Section 2.1) | Large dense models, and large MoE, MLA and hybrid models beyond small batch, go from weight-traffic-bound to capacity-bound | Conditional on the chip-count rule; FP8 weights restore the regime for Llama-3-70B, Jamba-v0.1 and Qwen3-Next-80B-A3B |
| T4 | KV compression overtakes higher HBM bandwidth above a switch point set by the HBM headroom the constraints allow | ρ* = (k−1)/(1−k/r), and C* the context where ρ = ρ*; while memory-bound the two multiply, S = k(1+ρ)/(1+ρ/r) | The less headroom, the earlier compression pays: Llama-3-8B at batch 16, published range, C* = 2,137 tokens with HBM3 only (k = 1.2), 7,778 up to HBM3E (k = 1.79) and 24,445 up to HBM4 (k = 3.58), against C₁ = 7,658. ρ > ρ* predicts the winning class in 1,676 of 1,677 contested cells of the Phase 2 throughput maps (1,677 of 1,677 in the published range with r from the range) and 378 and 387 of 390 in Phase 3; the best combined design uses both. Real traffic crosses C* at a batch B*: up to HBM3E, published range, Llama-3-8B crosses at batch 158 for chat (Azure 2023, step-weighted mean 1,226 tokens), 81 for code (2,130) and 9 for long-context chat (Mooncake, 13,125); Llama-3-70B, DeepSeek-V3 and Qwen3-Next-80B-A3B cross on none of these traces within capacity | The published accuracy range (C₃); with only evidence measured on the model itself, compression wins 64 instead of 244 published-range cells; the compute bound after compression |
| T5 | On-chip memory helps only data with a short, bounded lifetime | The gain is bounded by the share of KV read from the on-chip tier; every on-chip technology falls short of the global-KV capacity by about 10³; writes per cell exclude STT-MRAM, flash, ReRAM and PCM for KV and recurrent state | Only windowed KV fits on chip (planar SRAM and IGZO gain cells pass every measure); the new on-chip classes win no contested cell under the throughput or energy-delay ranking. Reusing the pages a sparse read selected at the previous step does not change this: 66 to 79 % of them recur (measured, oracle selection, two 3B and 4B models), but a tier fills first with the dense layers and the page metadata that every step reads, so for Llama-3-8B at 32K and batch 16 the reuse matters only above 7.75 GiB, and the gain stays at the capacity bound min(1, Cap/K) (1.002 at the 100 mm² budget, 1.079 at 4 GiB, peak bandwidth) | Bit-error tolerance (not measured) |
| T6 | Beyond the capacity wall, the question changes from speed to fit | φ > 1 at C₂; a capacity tier keeps the slowdown below ε only if BW₂ ≥ BW₁·K₂/(K₂ + ε(M₁ + K₂)) | A capacity tier, usually with KV compression, makes 429 cells fit that nothing else fits; it never wins a workload that already fits | Speed: median 1.5 tokens per second per request in the cells that need it (0.0026 to 74) |
| T7 | For energy, higher HBM bandwidth is worth almost nothing; only a newer generation's lower energy per bit is | E = W·u + K·v per step; a different HBM configuration saves (e_h − e_h′) per byte on both sides and p(1 − 1/k) of static energy, p = P_static/(n·BW) ≈ 4 pJ/B against e_h = 31 pJ/B for HBM3; compression saves on the KV side only; ρ*_E = [(e_h − e_h′) + p(1 − 1/k)]/(v′ − v_c). For EDP, compression wins where its energy reduction times its speedup exceeds that of the HBM change, ρ*_EDP the root in ρ | Compression pays first at much shorter contexts for energy than for throughput: Llama-3-8B at batch 16, unrestricted, C*_E = 308, C*_EDP = 1,245 and C* = 1,878 tokens with HBM3 only; 6,736, 13,705 and 22,293 up to HBM4. ρ*_E predicts the energy winner in 1,659 and 1,670 of 1,677 contested Phase 2 cells (unrestricted, published range) and ρ*_EDP the EDP winner in 1,675 and 1,677 | Compute-bound steps; in Phase 3, on-chip winners under the energy ranking, which the closed form does not contain |

### 2.3 Directions per context interval

The boundaries are those of the ranking: C* for throughput, C*_E for energy, C*_EDP for the energy-delay product.

| Context interval | First | Then | Reason | Where the direction stops |
|---|---|---|---|---|
| Below the decision boundary | Higher HBM bandwidth (newest generation, most stacks allowed; for energy the newest generation alone, since the stack count changes only static energy, T7) | KV compression near the boundary | T4, T7: below the switch point the HBM change gains more than compression | The compute bound at large batch; a power cap; the generations and stacks allowed |
| From the decision boundary to min(C₂, C₃) | KV compression, inside the published range | Higher HBM bandwidth (they multiply while memory-bound); an on-chip tier only for windowed KV | T4, T5, T7 | C₃ and the evidence scope (T4); the compute bound once compression has removed most KV traffic |
| Beyond C₂ (capacity-bound) | KV compression inside the published range (it moves the wall by about 1/s) | A capacity tier for cold KV or inactive experts | T6: fit comes before speed | The speed of the capacity tier; workloads that fit no design (DeepSeek-V3 on one chip at 64K–256K, batch 64–256) |

Where C₃ < C* (the published range ends before compression would pay, as for Llama-3-8B at batch 1 up to HBM3E), the middle interval is empty and the direction is higher HBM bandwidth up to C₂.

### 2.4 Direction check

For each direction, the share of workloads in which the winning class of the regime map follows it, per ranking, published-range scope, constraint set, regime and side of the decision boundary, with the exceptions listed by cause (near tie within 2%, compute-bound step, binding limit). The switch-point part must reproduce the test of `results.md`, Section 4.9 (1,676 of 1,677 contested cells). The HBM configuration and KV design of each prediction are chosen by the closed forms (largest k; best r, energy or EDP), never taken from the map's winner. A direction that holds in less than most of its interval is restated, not kept with exceptions: a first version keyed by the regime (higher HBM bandwidth below C₁) held in only 63.6% of weight-traffic-bound throughput cells under HBM3 only, and was replaced by the decision boundaries.

### 2.5 Worked configuration

One memory configuration per regime and constraint set, computed by the rules fixed in the Phase 1 plan (Section 12):

- the memory configuration is fixed per regime, and the KV format is chosen per workload among the formats the configuration supports;
- the configuration with the smallest worst-case loss against the best design is chosen, and the median loss is reported alongside;
- ties are broken by the ranking metric, then energy per token, then added area; at each of the first three stages, configurations within 2 % of the best count as tied (the near-tie margin of the direction check, below the resolution of the model), so that hardware gaining less than 2 % is not chosen;
- it is computed for every ranking, with and without the published-range restriction, consistently with the regime map;
- workloads with no design in range are listed, not counted;
- it is given per model and then shared across models, with the added loss of sharing.

Definitions:

- **Memory configuration:** everything fixed in hardware: on-chip tier (technology and size), main tier (HBM generation and stack count), capacity tier (technology and size, or none), and the set of KV formats the hardware supports (which sets the dequantization area). The KV format and sparse-read budget used by each workload are chosen per workload within that set.
- **Loss of a configuration on a workload:** the ranked metric of the best design of the workload over that of the configuration with its best supported format (1 = no loss); a configuration on which the workload does not fit has infinite loss and cannot be chosen for a regime that contains the workload, except in the capacity-bound regime, where the share of workloads that fit is reported.
- **Candidates:** the configurations of the Phase 3 map grid (on-chip technologies and sizes, HBM generations and stacks, capacity options), filtered by the constraint set.

The worked configuration is reported beside the direction of its regime; where they disagree, the binding limit that causes it is named.

In the capacity-bound regime, one tier that makes every workload fit is chosen by the rule above, and a frontier is reported beside it: for each capacity option (technology and size, or none), the best configuration containing it, the share of workloads it makes fit, its worst and median loss, and the workloads it does not fit.

Results (`python -m kvroofline.dse.worked_config --jobs 14`, about 30 seconds; Phase 3 grid, the 5 reference models; 396 candidate configurations within the area budget; 240 workloads, of which 104 weight-traffic-bound, 26 KV-traffic-bound and 70 capacity-bound under the chip-count rule, plus the one-chip units):

- **Best over configurations equals the map.** For every workload, constraint set and selection, the best configuration reproduces the metric of the best combined design of the Phase 3 map to 10⁻⁹, so every loss is at least 1.
- **Weight- and KV-traffic-bound regimes.** Shared across the 5 models, the configuration is the baseline on-chip SRAM, the newest HBM generation allowed and support for quantized KV formats, with the most stacks under the throughput and EDP rankings (worst loss 1.003 to 1.018, median at most 1.010) and five stacks under the energy ranking up to HBM3E and HBM4 (worst loss at most 1.022). Under energy with HBM3E, and with HBM4 in the published range, a 64 MiB eDRAM tier remains, because the configuration without it is more than 2 % worse at one of the stages. Sharing across models adds no loss beyond the 2 % margin. Every chosen configuration contains the first intervention of every workload's context interval (Section 2.3); since one configuration can contain both higher HBM bandwidth and compression, this agreement is expected and is not evidence on its own.
- **Capacity-bound regime.** Only four SSD drives per chip make all 70 workloads fit, at worst losses of 16 to 72 against the best design per workload (throughput and energy) and up to 1,113 (EDP); the median is near 1 without the published-range restriction and 4 to 64 with it. Four workloads fit only with SSD without the restriction (Llama-3-8B and Qwen3-30B-A3B at 256K, Llama-3-70B at 128K and 256K, all at batch 256), and 16 with it. Without them the frontier is much faster: up to HBM4, throughput, unrestricted, two high-bandwidth-flash stacks fit 66 of 70 at worst loss 1.50 and eight CXL-DDR5 units 66 of 70 at 2.25. Sharing one tier across models multiplies the worst loss of the most affected model by 3 to 275. The capacity tier is therefore sized by the largest context and batch that must fit, and the frontier, not the fit-all choice, is the result to present.
- **Shared across regimes.** One configuration for all regimes of a model and chip count adds a factor of 1.02 to 1.6 in most groups (up to 5.3 for DeepSeek-V3 on 8 chips, EDP, published range), from the capacity tier it must carry.

## 3. Figures

Each figure shows at least two parameters at once, with the closed form drawn over the swept values where one exists. Figure data are written as CSV by the model package, so every figure can be regenerated and checked.

| # | Figure | Axes and encoding | Question it answers |
|---|---|---|---|
| F1 | Roofline with operating points | Arithmetic intensity × attainable FLOP/s; weight, KV and step points for several batches, contexts and formats; ridge points of HBM3, HBM3E and HBM4 | Why decode is memory-bound, and how each intervention moves a point or the roof |
| F2 | Regime map with values | Context × batch heatmap of the winner's speedup (colour = value, symbol = winning class), C₁ and C₂ drawn as lines; small multiples across constraint sets | Where each regime lies and how much the winner gains, not only who wins |
| F3 | Interaction of HBM bandwidth and KV compression | Bandwidth factor k × byte reduction r, colour = speedup, iso-speedup contours of the memory-bound form k(1 + ρ)/(1 + ρ/r), the switch point ρ* as a line; one panel per ρ (short, crossover, long context) | The two interventions combine non-additively: compression shrinks the KV share, so bandwidth helps less after it, and the reverse |
| F4 | On-chip capacity × attention concentration | On-chip size × α (or hit share h), colour = speedup, contours of the G_max ceiling; one panel per on-chip technology (q) | Why no on-chip tier wins: the gain is bounded by q and density whatever the concentration |
| F5 | Model breadth | Small multiples of F2 (or ρ at 32K and batch 16) for dense GQA, MHA, MLA, MoE, windowed and hybrid models | How architecture moves a workload along ρ |
| F6 | Pareto fronts | Throughput × added area, colour = energy per token, for representative workloads in each regime | The trade-off among the three interventions, with energy as a third axis |
| F7 | Capacity tier | Context × capacity technology (and size), colour = tokens per second per request; the capacity wall without a capacity tier as a line | How far each capacity tier moves the wall, and at what speed |
| F8 | Requirements and fit | Data class × technology heatmap of the margin on each measure (from the fit matrix), the binding measure marked | Which technology fits which tier, and what rules each out |
| F9 | Robustness | Sensitivity case × regime heatmap of the share of workloads that follow the direction (and of the worked configuration) | Whether the recommendation survives the uncertain inputs |
| F10 | Per-regime recommendation | Context-length regime × model type table-figure: interventions in order, the closed form that decides them, where the direction stops, the share of workloads that follow it; the worked configuration with its formats and worst and median loss beside it; absent regimes marked | The answer to the problem statement |
| F11 | Model against measurement (if Phase 4 provides it) | Predicted × measured step time per regime, the η lines | How close real hardware comes to the bound |

One-parameter line plots appear only as insets or backup slides.

## 4. Interactive explorer

The mid-evaluation explorer (a standalone page with the model ported to JavaScript, checked against the package on 400 designs) is replaced by a page that reads precomputed grids exported by the package: heatmaps with two axes chosen from context, batch, KV format, HBM configuration, on-chip size and α, with a slider for a third parameter and a model selector. Precomputing removes the JavaScript port and its check; the cost is that only exported grid points can be shown.

## 5. Presentation

Fifteen minutes, holistic about the problem statement with the depth of the work behind it. Proposed structure (12–14 slides, with a backup section):

1. Problem and why KV memory matters (2 minutes).
2. Model: roofline, governing ratios, regimes, three tiers (3 minutes).
3. Key results of Phases 1 to 3, shown with F2 to F8 (4–5 minutes).
4. Verification: closed forms against the sweep, the DRAM simulator, tests; model against measurement if available (2 minutes).
5. Per-regime recommendation, F10 (2 minutes).
6. Limitations and next steps, including the parts of Phase 4 not done (1 minute).

The deck comes with speaker notes in the style of the mid-evaluation notes (what is on the slide, what to say, likely questions).

## 6. Code and data

- `kvroofline/dse/regime_config.py` (new): the regime of each workload and the absent regimes (Section 2.1) and the direction check (Section 2.4).
- `kvroofline/dse/worked_config.py` (new): the worked configuration (Section 2.5): candidate configurations, losses, selection, sharing across models and regimes, and the capacity-tier frontier; built from the rows of the Phase 3 sweep, so no new design dimension is needed.
- `kvroofline/dse/figure_data.py` (new): the CSV behind each figure, from the package only.
- `figures/` (new): plotting scripts with their own pinned requirements (matplotlib), outside the package, which keeps no dependencies; generated PNG and SVG files.
- `explorer/` (new): the interactive page and its exported grids.
- `scripts/regime_config/report.py` → `docs/phase5-recommendations.md` (generated).
- Results under `results/phase5/` (direction checks and worked configurations per constraint set, ranking and restriction; sharing losses; robustness).

## 7. Dependence on Phase 4

Everything above runs on the nominal results. If Phase 4 produces a calibrated case (η per regime, from published measurements or own runs), the recommendation and the figures are rerun with it beside the nominal ones, and F11 is added; whether the directions or the worked configuration change is reported. Measured attention statistics, if any, replace α in F4. Without Phase 4, the presentation states that every speed is a roofline bound at η = 1 and lists the calibration as the next step.

## 8. Verification

1. **Regression.** Every output of Phases 0 to 3 is unchanged (byte-identical, `scripts/regression/`).
2. **Directions.** The regime intervals equal C₁ and C₂ of the Phase 2 boundary tables, and the regime is absent exactly where ρ at the wall is below 1 (Section 2.1; checked for the 20 models at batch 1, 16 and 256 with BF16 and FP8 weights, the windowed Mistral-7B excepted). Over all regimes, the switch-point part of the direction check reproduces 1,676 of 1,677 contested cells (`results.md`, Section 4.9).
3. **Limiting cases.** With one configuration allowed per workload the loss is 1 everywhere and the configuration equals the map's best design; restricting the candidates to the baseline gives the baseline's ratios; the shared configuration's loss is at least the per-model loss.
4. **Consistency.** Each worked configuration's per-workload metric equals the value the map driver gives for that design; figure data reproduce the numbers quoted in `results.md` at the points they share.
5. **Closed forms on figures.** Contours drawn from the closed forms match the swept values to the tolerance of the Phase 1 and Phase 3 checks.

## 9. Deliverables

1. Per-regime recommendation: the trends (Section 2.2), the direction of each regime with its check, and the worked configuration per constraint set, ranking and restriction, with losses (`docs/phase5-recommendations.md`, generated).
2. Figures F1 to F10 (F11 with Phase 4), with their data.
3. The interactive explorer.
4. Presentation deck and speaker notes, for 4 December 2026.
5. Answers to the questions of Section 1 in a section of `results.md`, and the final project summary in `MAIN.md`.

## 10. Decisions (proposed in drafting, to confirm)

| Decision | Proposed choice | Alternatives considered |
|---|---|---|
| Form of the recommendation | A direction per context interval, bounded by C₁, the decision boundary of the ranking (C*, C*_E or C*_EDP), C₂ and C₃ (interventions in order, the closed form that decides them, where it stops), checked against the regime maps, with one worked configuration per constraint set as an example | One configuration per regime by minimax loss alone (a point answer without its reason; ranked by throughput it reduces to the most HBM bandwidth allowed) |
| Absent KV-traffic-bound regime | Stated as a consequence of the smallest power-of-two chip count, conditional on that rule | Comparing against twice the chip count (results across chip counts are not compared) |
| Regime of a workload | At the baseline design, kept when a design moves the workload | Regime at the chosen design (circular: the configuration would decide its own regime) |
| Candidates | The Phase 3 map grid, so the recommendation reuses existing map tables | A new sweep (no new design dimension needs one) |
| Capacity-bound regime | Configurations judged on the share of workloads they make fit, then on loss among those, with the frontier of fit share against loss per capacity option reported beside the choice | Infinite loss (no configuration would qualify, since some workloads fit no design); the fit-all choice alone (SSD, dominated by the few largest workloads) |
| Near ties in the worked configuration | 2 % at the worst-loss, median-loss and energy stages, then area | Exact comparison (picks on-chip tiers and extra stacks for gains below 0.3 %) |
| Figures | Two-parameter heatmaps and contours with closed forms overlaid; line plots only as insets | One-parameter plots (the mid-evaluation feedback) |
| Plotting | matplotlib in `figures/` with its own requirements | Adding plotting to the package (breaks its no-dependency rule) |
| Explorer | Precomputed grids exported by the package | Porting the model to JavaScript again (needs a new port check after Phases 1 to 3) |
| Schedule | 22–25 November recommendation and main figures; 27–28 November calibrated case if any, write-up; 29 November to 1 December slides; 2 December rehearsal; 3 December buffer | — |

## 11. Open questions

1. Scope of Phase 4 (literature only, hybrid or full; `phase4-plan.md`, Section 10), which decides whether F11 and the calibrated rerun exist.
2. Slide format or template required by the course.

## 12. Outside the scope of Phase 5

- New design dimensions or sweeps; changes to the results of Phases 0 to 3.
- Dollar cost (recommendations remain conditional on the constraint set).
- Prefill, communication between chips and parallelism schemes (multi-chip results remain upper bounds with ideal scaling).
