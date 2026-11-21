# Phase 5: Regime Recommendations, Figures and Presentation

Project context and status: [`MAIN.md`](../MAIN.md). Previous phases: [`phase3-plan.md`](phase3-plan.md) (results in Section 4.10 of [`results.md`](../results.md)) and [`phase4-plan.md`](phase4-plan.md) (scope pending).

Status: **Tentative** (2026-11-21). Drafted before the scope of Phase 4 is decided; everything here runs on the nominal results of Phases 0 to 3, and Phase 4 results enter only where Section 7 says so. Proposed decisions are in Section 10; questions still open are in Section 11.

## 1. Purpose

The problem statement asks for three deliverables: a parameterized roofline model and tool, design-space exploration results, and a recommended memory-hierarchy configuration for 2–3 context-length regimes. The first two are done. The regime maps of Phases 1 to 3 give the best design of every workload under a constraint set, but not yet one configuration per regime. Phase 5 completes the third deliverable and prepares the final presentation (4 December 2026, 15 minutes).

It also answers the mid-evaluation feedback: the figures shown then (the mid-evaluation explorer, `KV Decode Explorer.html`) varied one parameter at a time, and the regime map showed only which option wins. The figures of Phase 5 show the combined effect of several parameters, as value heatmaps and contour maps.

Phase 5 answers:

1. **Regime configuration.** For each regime (weight-traffic-bound, KV-traffic-bound, capacity-bound), under each constraint set, which single memory configuration loses least against the best design of every workload in the regime, and how large are the worst and median losses?
2. **Context-length regimes.** For each model and batch size, which context lengths fall in each regime (the intervals between the derived boundaries C₁ and C₂), so that the recommendation is stated per context-length regime as the problem statement asks?
3. **Sharing.** How much is lost when one configuration serves all models of a regime instead of one per model, and when it serves all regimes?
4. **Robustness.** Does the recommended configuration change with the ranking (throughput, energy per token, energy-delay product), the published-range restriction, the constraint set and the sensitivity cases of Phases 2 and 3?
5. **Combined effects.** How do pairs of parameters act together (context and batch, HBM bandwidth and KV compression, on-chip capacity and attention concentration, capacity tier and context), and where do the closed forms of Phases 1 and 3 predict the contours?

## 2. Regime configuration

### 2.1 Rules

The rules were fixed in the Phase 1 plan (Section 12) and are kept:

- the memory configuration is fixed per regime, and the KV format is chosen per workload among the formats the configuration supports;
- the configuration with the smallest worst-case loss against the best design is chosen, and the median loss is reported alongside;
- ties are broken by the ranking metric, then energy per token, then added area;
- it is computed for every ranking, with and without the published-range restriction, consistently with the regime map;
- workloads with no design in range are listed, not counted;
- it is given per model and then shared across models, with the added loss of sharing.

### 2.2 Definitions

- **Regime of a workload:** taken at the baseline design (BF16 KV, five HBM3 stacks, baseline SRAM), as defined in `MAIN.md`, Section 3: weight-traffic-bound if ρ < 1, KV-traffic-bound if ρ ≥ 1 and the workload fits, capacity-bound if it does not fit. A workload keeps its regime when a design moves it (KV compression lowers ρ), so that the configuration answers "what to build for workloads of this kind".
- **Memory configuration:** everything fixed in hardware: on-chip tier (technology and size), main tier (HBM generation and stack count), capacity tier (technology and size, or none), and the set of KV formats the hardware supports (which sets the dequantization area). The KV format and sparse-read budget used by each workload are chosen per workload within that set.
- **Loss of a configuration on a workload:** the ranked metric of the best design of the workload over that of the configuration with its best supported format (1 = no loss); a configuration on which the workload does not fit has infinite loss and cannot be chosen for a regime that contains the workload, except in the capacity-bound regime, where the share of workloads that fit is reported.
- **Candidates:** the configurations of the Phase 3 map grid (on-chip technologies and sizes, HBM generations and stacks, capacity options), filtered by the constraint set.

### 2.3 Context-length regimes

Per model and batch size, the regimes are context intervals: weight-traffic-bound below C₁ (where ρ = 1), KV-traffic-bound from C₁ to C₂ (the capacity wall), capacity-bound above C₂; the KV interval is empty where C₂ < C₁. The recommendation table states, for each regime, its context range per model at batch 1, 16 and 64, the configuration, the formats it uses, and the worst and median losses.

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
| F9 | Robustness | Sensitivity case × regime heatmap of the recommended configuration (and of the winner share) | Whether the recommendation survives the uncertain inputs |
| F10 | Per-regime recommendation | Context-length regime × model table-figure: configuration, formats, worst and median loss | The answer to the problem statement |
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

- `kvroofline/dse/regime_config.py` (new): candidate configurations, losses, selection by the rules of Section 2.1, sharing across models and regimes; driven by the Phase 3 map tables, so no new sweep is needed.
- `kvroofline/analysis/figure_data.py` (new): the CSV behind each figure, from the package only.
- `figures/` (new): plotting scripts with their own pinned requirements (matplotlib), outside the package, which keeps no dependencies; generated PNG and SVG files.
- `explorer/` (new): the interactive page and its exported grids.
- `scripts/regime_config/report.py` → `docs/phase5-recommendations.md` (generated).
- Results under `results/phase5/` (recommendations per constraint set, ranking and restriction; sharing losses; robustness).

## 7. Dependence on Phase 4

Everything above runs on the nominal results. If Phase 4 produces a calibrated case (η per regime, from published measurements or own runs), the recommendation and the figures are rerun with it beside the nominal ones, and F11 is added; whether the recommended configuration changes is reported. Measured attention statistics, if any, replace α in F4. Without Phase 4, the presentation states that every speed is a roofline bound at η = 1 and lists the calibration as the next step.

## 8. Verification

1. **Regression.** Every output of Phases 0 to 3 is unchanged (byte-identical, `scripts/regression/`).
2. **Limiting cases.** With one configuration allowed per workload the loss is 1 everywhere and the configuration equals the map's best design; restricting the candidates to the baseline gives the baseline's ratios; the shared configuration's loss is at least the per-model loss.
3. **Consistency.** Each recommended configuration's per-workload metric equals the value the map driver gives for that design; figure data reproduce the numbers quoted in `results.md` at the points they share.
4. **Closed forms on figures.** Contours drawn from the closed forms match the swept values to the tolerance of the Phase 1 and Phase 3 checks.

## 9. Deliverables

1. Per-regime recommendation per constraint set, ranking and restriction, with losses (`docs/phase5-recommendations.md`, generated).
2. Figures F1 to F10 (F11 with Phase 4), with their data.
3. The interactive explorer.
4. Presentation deck and speaker notes, for 4 December 2026.
5. Answers to the questions of Section 1 in a section of `results.md`, and the final project summary in `MAIN.md`.

## 10. Decisions (proposed in drafting, to confirm)

| Decision | Proposed choice | Alternatives considered |
|---|---|---|
| Regime of a workload | At the baseline design, kept when a design moves the workload | Regime at the chosen design (circular: the configuration would decide its own regime) |
| Candidates | The Phase 3 map grid, so the recommendation reuses existing map tables | A new sweep (no new design dimension needs one) |
| Capacity-bound regime | Configurations judged on the share of workloads they make fit, then on loss among those | Infinite loss (no configuration would qualify, since some workloads fit no design) |
| Figures | Two-parameter heatmaps and contours with closed forms overlaid; line plots only as insets | One-parameter plots (the mid-evaluation feedback) |
| Plotting | matplotlib in `figures/` with its own requirements | Adding plotting to the package (breaks its no-dependency rule) |
| Explorer | Precomputed grids exported by the package | Porting the model to JavaScript again (needs a new port check after Phases 1 to 3) |
| Schedule | 22–25 November recommendation and main figures; 27–28 November calibrated case if any, write-up; 29 November to 1 December slides; 2 December rehearsal; 3 December buffer | — |

## 11. Open questions

1. Scope of Phase 4 (literature only, hybrid or full; `phase4-plan.md`, Section 10), which decides whether F11 and the calibrated rerun exist.
2. Slide format or template required by the course, and how the presentation is split between the two team members.

## 12. Outside the scope of Phase 5

- New design dimensions or sweeps; changes to the results of Phases 0 to 3.
- Dollar cost (recommendations remain conditional on the constraint set).
- Prefill, communication between chips and parallelism schemes (multi-chip results remain upper bounds with ideal scaling).
