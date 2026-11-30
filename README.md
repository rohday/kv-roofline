# Roofline-Guided Design-Space Exploration for KV-Cache-Bound Long-Context LLM Inference

An analytical roofline model of LLM decode that compares memory-hierarchy interventions (larger on-chip SRAM, higher HBM bandwidth, KV-cache compression) across context lengths, batch sizes and KV formats, under area and energy costs.

- **Project overview, framing, plan and status:** [`MAIN.md`](MAIN.md)
- **Results and how to reproduce them:** [`results.md`](results.md)
- **Terminology:** [`GLOSSARY.md`](GLOSSARY.md)

## Quick start

The package needs Python 3.10 or later and has no runtime dependencies. The tests use pytest.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                           # full test suite
python -m kvroofline.dse         # extended sweep (645,120 designs, every HBM generation and stack count; under a minute), every design on one chip
python -m kvroofline.dse --chips 2   # the same designs on exactly 2 chips (1, 2, 4 or 8)
python -m kvroofline.dse --grid original   # grid of the first sweep (179,200 designs)
```

The sweep writes `results/sweep.csv` and `results/best_by_budget.csv`. Further analyses:

```
python -m kvroofline.dse.sensitivity        # writes results/sensitivity.csv
python -m kvroofline.dse.attention_report   # attention-model threshold tables
python -m kvroofline.analysis               # closed-form tables: bottleneck sequence, ceilings, switch points, compute boundary, energy floor, improvement per mm² and per W
python -m kvroofline.dse.verify_analysis    # checks the closed forms against the model and the extended sweep (about 50 seconds); --check exits with status 1 on a failed check
python -m kvroofline.dse.maps               # regime maps under constraints; writes results/maps.csv; --help lists the constraints, the speed target, the rankings and the published-range restriction
python -m kvroofline.dse.maps --summary     # prints the counts quoted in Section 4.8 of results.md (about 30 seconds)
```

### Phase 2: model breadth

The Phase 2 models (20 models from 1B to 671B: dense GQA and MHA, sliding-window and local-global, MoE, MLA and hybrid) are built from the Hugging Face configurations in `data/model_configs/` (`kvroofline/workload/model_zoo.py`).

```
python -m kvroofline.dse.phase2                          # regime maps of every Phase 2 model and the cross-model summary (about 2 minutes); writes results/phase2/maps.csv and summary.csv
python -m kvroofline.dse.phase2 --models Llama-3.2-1B DeepSeek-V3 --ranking all   # selected models, all three rankings
python -m kvroofline.dse.phase2 --bytes-per-weight 1 --out results/phase2_fp8      # FP8 weights (sensitivity case)
python -m kvroofline.dse.phase2 --speculative 3 0.8 --out results/phase2_spec      # speculative decoding: 3 drafted tokens, acceptance 0.8
python -m kvroofline.dse.phase2 --direct-evidence --out results/phase2_direct      # accuracy evidence measured on each model itself only, not on its family (sensitivity case)
python -m kvroofline.dse.phase2 --help
python -m kvroofline.dse.phase2_sensitivity      # sensitivity cases (FP8 weights, speculative decoding n 1-4 x a 0.6-0.9, MoE routing skew, all rankings; about 15 minutes); writes results/phase2_sensitivity/summary.csv
python -m kvroofline.analysis.phase2             # closed-form tables of every model (configuration, C1/C2/C3 and compute boundary, SRAM ceiling, speculative decoding); writes results/phase2_tables/
python -m kvroofline.dse.verify_phase2           # verification of the Phase 2 closed forms against the model and the maps (about 6 minutes); --check exits with status 1 on a failed check
```

The Phase 2 results, their verification and the answers to the questions of the Phase 2 plan are in Section 4.9 of `results.md`.

The accuracy evidence of every model family (sources, settings, rows checked and rows not used) is in `kvroofline/evidence/compression_range.py`.

In Python, `kvroofline.workload.model_zoo.ZOO["DeepSeek-V3"]` returns a model, `kvroofline.analysis.general` gives its governing ratios and regime boundaries, and `kvroofline.analysis.general_ceilings` the speedups, ceilings and switch points of each intervention.

The model configurations and their reference document are regenerated with:

```
python scripts/model_configs/fetch.py          # downloads config.json and the checkpoint parameter totals from Hugging Face into data/model_configs/
python scripts/model_configs/count_params.py   # parameter counts, KV bytes per token and recurrent state from each config (data/model_configs/_derived.json)
python scripts/model_configs/report.py         # writes docs/phase2-model-configs.md (generated: edit report.py, not the document)
```

The Phase 3 memory technologies (on-chip, main and capacity tiers: latency, bandwidth, density, energy, retention, endurance and error rate, each with a low and a high value and its source) are in `kvroofline/memory/technologies.py`. Their reference document is regenerated with:

```
python scripts/technologies/report.py          # writes docs/phase3-technologies.md and Section 3 of docs/references.md (generated: edit technologies.py)
```

What each data class of a decode step requires from a memory (bandwidth, capacity, granularity, retention, writes per cell; `kvroofline/memory/requirements.py`) and which technologies meet the requirements on every measure (the fit matrix, `kvroofline/memory/fit_matrix.py`), with the output-length grid checked against the Azure LLM inference traces, are tabulated with:

```
python scripts/requirements/report.py          # writes docs/phase3-requirements.md (generated: edit requirements_report.py)
```

The effective bandwidth of the three-tier model is checked against the Ramulator 2.1 DRAM simulator with a closed-loop frontend (N requests of g bytes in flight). The simulation runs on Linux; its results are kept in `data/ramulator/closed_loop.csv` (and, for comparison, `closed_loop_default.csv` with Ramulator's default controller), so the report and tests do not need the simulator:

```
bash scripts/ramulator/setup.sh                 # Linux: clones Ramulator 2.1 (commit 7bead6c) into ~/ramulator2-main if absent, adds closed_loop.cpp, builds the Python module (g++ >= 12, cmake, Python >= 3.10 with pyyaml)
python3 scripts/ramulator/sweep.py              # Linux: HBM3, HBM4, DDR5 and LPDDR5 in parallel (--jobs 4), under an hour; writes data/ramulator/closed_loop.csv
python3 scripts/ramulator/sweep.py --default-controller   # Linux: the same with Ramulator's default controller (RoBaRaCoCh, 32-entry queues); writes data/ramulator/closed_loop_default.csv
python scripts/ramulator/report.py              # writes docs/phase3-ramulator.md (fits and errors; generated)
```

The closed forms of the three-tier model (`kvroofline/analysis/three_tier_forms.py`: requirements, on-chip area and hot-KV share for a gain, capacity-tier bandwidth under the prefetch and serial bounds, the capacity wall with a tier 2, request size for a share of the peak, refresh condition) are tabulated for the reference models and verified against the model with:

```
python scripts/closed_forms/report.py           # writes docs/phase3-closed-forms.md (generated: edit kvroofline/analysis/phase3.py)
python -m kvroofline.dse.verify_phase3          # checks the Phase 3 closed forms against the three-tier model and the map driver against the Phase 2 maps (about 2 minutes); --check exits with status 1 on a failed check
```

The three-tier sweep and regime maps of the reference models (on-chip technologies, HBM configurations, capacity tiers and placements; plan Section 7, items 3-4) run with:

```
python -m kvroofline.dse.phase3 --ranking all --jobs 14   # about 3 minutes on 14 processes; writes results/phase3/ (maps.csv, summary.csv, tables.md)
python -m kvroofline.dse.phase3_sensitivity --jobs 14    # 19 sensitivity cases (about 40 minutes; resumable); writes results/phase3_sensitivity/
python scripts/phase3_maps/report.py                     # writes docs/phase3-maps.md from results/phase3/ (and the sensitivity table)
python -m kvroofline.dse.phase3 --legacy                 # the same driver with the Phase 2 accounting and classes (equals the Phase 2 maps)
```

### Phase 5: regime recommendation

```
python -m kvroofline.dse.regime_config --jobs 14   # regime intervals, decision boundaries C*, C*_E and C*_EDP, and the check of each direction against the Phase 2 and Phase 3 maps (about 80 seconds); writes results/phase5/
python -m kvroofline.dse.worked_config --jobs 14  # worked configuration per regime, constraint set and selection, shared across models and regimes, and the capacity-tier frontier (about 30 seconds); writes results/phase5/
python -m kvroofline.dse.regime_config --jobs 14 --efficiency calibrated   # the same with the decode efficiency of Phase 4 (also low, high); writes results/phase5/calibrated/
python -m kvroofline.dse.worked_config --jobs 14 --efficiency calibrated
python -m kvroofline.dse.calibration_compare      # nominal against calibrated: decision boundaries, map winners, worked configuration
python -m kvroofline.dse.real_traffic --jobs 14   # crossing batch B* of real traffic (Azure 2023 and Mooncake traces) for the reference models; writes results/phase5/real_traffic.csv
```

### Regression check

A change that is meant to leave results unchanged must reproduce them exactly. `scripts/regression/` runs the Phase 0 and 1 commands above (the sweeps, sensitivity, attention report, analysis tables, `verify_analysis --check` and all regime-map sets) and the tests; it has no command for the Phase 2 or Phase 3 outputs. It keeps the outputs (the large sweep CSVs as checksums) and compares two such snapshots. Keep the snapshots outside the repository. Each takes about 7 minutes. Run from the repository root in Git Bash or another bash shell:

```
bash scripts/regression/snapshot.sh ../snapshots/before      # on main, before the change
bash scripts/regression/snapshot.sh ../snapshots/after       # with the change
bash scripts/regression/compare.sh ../snapshots/before ../snapshots/after   # lists every output that differs; only tests.txt may differ when tests were added
```

## Repository layout

```
.
├── MAIN.md                      Project overview: problem, framing, deliverables, phases, status
├── README.md                    This file: layout, usage, conventions
├── GLOSSARY.md                  Canonical project terms and the synonyms to avoid
├── results.md                   Results, validation and reproduction steps
├── problem_statement.txt        Course problem statement
├── kv_roofline_project_brief.md Project brief: objectives, technical foundation, success criteria
├── docs/
│   ├── baseline_spec.md         Model inputs, parameter values with sources, metrics
│   ├── phase1-plan.md           Plan of Phase 1 (done)
│   ├── phase2-plan.md           Plan of Phase 2, model breadth (done)
│   ├── phase3-plan.md           Plan of Phase 3, KV requirements and technology fit (done)
│   ├── phase4-plan.md           Plan of Phase 4, calibration (done in reduced scope: literature decode efficiency)
│   ├── phase5-plan.md           Plan of Phase 5, results and visualization (in progress)
│   ├── phase2-model-configs.md  Phase 2 model configurations, sources and checks (generated by scripts/model_configs/report.py)
│   ├── phase3-technologies.md   Phase 3 memory technologies, values, ranges and sources (generated by scripts/technologies/report.py)
│   ├── phase3-requirements.md   Phase 3 requirements of each data class, the fit matrix and the Azure trace check (generated by scripts/requirements/report.py)
│   ├── phase3-closed-forms.md   Phase 3 closed forms tabulated for the reference models (generated by scripts/closed_forms/report.py)
│   ├── phase3-ramulator.md      Phase 3 effective bandwidth against Ramulator 2.1: fits and errors (generated by scripts/ramulator/report.py)
│   ├── phase3-maps.md           Phase 3 regime maps with three tiers for the reference models (generated by scripts/phase3_maps/report.py)
│   └── references.md            Bibliography of every source the project uses, for citation (Section 3 generated)
├── data/
│   ├── model_configs/           Hugging Face config.json of every Phase 2 model; _sources.json (repository used), _derived.json (computed values)
│   ├── azure_traces/            Azure LLM inference traces 2023 (code and conversation; CC-BY 4.0, attribution in SOURCE.md)
│   ├── measurements/            eta_literature.csv: published decode measurements converted to the efficiency η; page_overlap.csv and attention_concentration.csv: summaries of decode-step attention captures (Phase 4; SOURCE.md)
│   ├── mooncake_traces/         Mooncake FAST'25 request traces (conversation, tool and agent, synthetic; Apache-2.0, attribution in SOURCE.md)
│   └── ramulator/               closed_loop.csv: Ramulator 2.1 closed-loop sweep (bandwidth and latency by standard, requests in flight, request size); closed_loop_default.csv: the same with Ramulator's default controller
├── scripts/
│   ├── model_configs/           Fetch the configurations, count parameters, write the reference document
│   ├── technologies/            Write the technology reference document
│   ├── closed_forms/            Write the Phase 3 closed-form tables
│   ├── phase3_maps/             Write the Phase 3 maps report from results/phase3/
│   ├── requirements/            Write the requirement tables and the endurance and retention fit
│   ├── ramulator/               Closed-loop Ramulator 2.1 frontend (closed_loop.cpp), build script, sweep, report
│   └── regression/              Snapshot every output and compare two snapshots
├── kvroofline/                  Python package
│   ├── workload/                Workload side: what one decode step needs
│   │   ├── model_params.py        Model configuration: layer groups (attention with optional window, latent, recurrent), mixture of experts with optional routing skew; Llama-3-8B, Llama-3-70B
│   │   ├── hf_config.py           Model configuration from a Hugging Face config.json
│   │   ├── model_zoo.py           The Phase 2 models, built from data/model_configs/
│   │   ├── kv_formats.py          KV formats: BF16, FP8, INT8, INT4, 2-bit KIVI
│   │   ├── sparsity.py            Quest-style sparse reads
│   │   ├── request_trace.py       Request lengths of the Azure and Mooncake traces; step-weighted mean context and batch-mean quantiles
│   │   ├── speculative.py         Speculative decoding: verified positions and accepted tokens per step
│   │   ├── attention.py           Analytical attention-concentration model
│   │   └── analytical_decode.py   FLOPs, weight, KV and recurrent-state traffic, footprint, per-class record (with access granularity and data lifetime), single-tier roofline
│   ├── memory/                  Memory side: how the hardware serves a step
│   │   ├── hardware.py            Accelerator configurations (H100 SXM, 192 GB baseline)
│   │   ├── hierarchical_roofline.py  Two-tier SRAM and HBM bound, capacity check
│   │   ├── technologies.py        Phase 3 memory technologies: values with ranges and sources on the seven measures
│   │   ├── technology_report.py   Renders docs/phase3-technologies.md from technologies.py
│   │   ├── requirements.py        Phase 3 requirements of each data class at a speed target; endurance and retention fit
│   │   ├── fit_matrix.py          Phase 3 fit matrix: data class × technology on every measure, with margins
│   │   ├── efficiency.py          Decode efficiency per traffic class (nominal η = 1; calibrated case from published measurements)
│   │   ├── three_tier.py          Phase 3 three-tier roofline: tiers from technologies, placements, Little's-law bandwidth, ECC, energy
│   │   ├── ramulator_check.py     Effective-bandwidth formulas fitted to the Ramulator 2.1 sweep; renders docs/phase3-ramulator.md
│   │   └── requirements_report.py Renders docs/phase3-requirements.md
│   ├── analysis/                Closed-form analysis of the model
│   │   ├── ratios.py              Traffic and capacity ratio, step intensity, ridge point
│   │   ├── step.py                Step time and throughput from the ratios
│   │   ├── boundaries.py          Traffic crossover, capacity wall, compute boundary, switch point, accuracy range
│   │   ├── ceilings.py            Speedup ceilings of the three interventions and their combination
│   │   ├── energy.py              Energy per token in ratio form and its floor
│   │   ├── sequence.py            Bottleneck sequence per model, batch size and KV format
│   │   ├── efficiency.py          Improvement per added mm² and per added W
│   │   ├── design.py              A design and its metrics from the closed forms
│   │   ├── model_moves.py         Relations for GQA, MLA, MoE, sliding window, speculative decoding
│   │   ├── general.py             Governing ratios and regime boundaries for any model (Phase 2)
│   │   ├── general_ceilings.py    Speedups, ceilings and switch points of each intervention for any model (Phase 2)
│   │   ├── phase2.py              Closed-form tables of every Phase 2 model
│   │   ├── three_tier_forms.py    Closed forms of the Phase 3 three-tier model (on-chip gain, capacity tier, request size, refresh)
│   │   └── phase3.py              Phase 3 closed-form tables for the reference models; renders docs/phase3-closed-forms.md
│   ├── cost/                    Cost model
│   │   ├── params.py              Area and energy parameters with sources and ranges
│   │   ├── hbm.py                 HBM generations, stack counts and configurations; the configuration for a bandwidth under allowed generations and a stack limit
│   │   ├── area.py                Added area, reticle check
│   │   └── energy.py              Energy per token and average power
│   ├── evidence/                Published evidence used as model input
│   │   └── compression_range.py   Accuracy range reached by published KV-compression methods; evidence family of each model
│   └── dse/                     Design-space exploration
│       ├── grid.py                Sweep grid and area budgets
│       ├── sweep.py               Evaluates every design
│       ├── select.py              Best design per budget by throughput, energy or energy-delay product; winners; Pareto fronts
│       ├── maps.py                Regime maps under constraints: winning design, best combined design and binding limit per workload
│       ├── map_summary.py         Counts quoted in the regime-map results (maps --summary)
│       ├── sensitivity.py         One-at-a-time cost-parameter sensitivity
│       ├── attention_report.py    Attention-model threshold tables
│       ├── verify_analysis.py     Checks the closed forms of analysis/ against the model and the sweep
│       ├── phase2.py              Regime maps of every Phase 2 model and the cross-model summary
│       ├── phase2_sensitivity.py  Sensitivity runs of the Phase 2 maps (FP8 weights, speculative decoding, MoE routing skew, rankings)
│       ├── verify_phase2.py       Checks the Phase 2 closed forms against the model and the maps
│       ├── phase3.py              Three-tier sweep and regime maps of the Phase 3 reference models
│       ├── phase3_sensitivity.py  Sensitivity cases of the Phase 3 maps (technology corners, eta = 1, prefetch, ECC, paging, output length, attention model, routing skew, speed target)
│       ├── verify_phase3.py       Checks the Phase 3 closed forms against the three-tier model and the map driver against Phase 2
│       ├── regime_config.py       Phase 5 regime intervals, decision boundaries and direction check
│       ├── worked_config.py       Phase 5 worked configuration (minimax loss per regime) and capacity-tier frontier
│       ├── calibration_compare.py Nominal against calibrated efficiency (Phase 4)
│       ├── real_traffic.py        Crossing batch B* of real request traffic against the decision boundary (Phase 5)
│       └── figure_data.py         CSV behind each Phase 5 figure (plotting scripts in figures/)
├── figures/                     Phase 5 plotting scripts (matplotlib, own requirements.txt); read the CSV of kvroofline/dse/figure_data.py
├── measurements/                Decode-step attention capture and summary scripts for the DGX Spark (torch, transformers; own requirements.txt)
├── tests/                       One test module per package area
├── LitSurvey/                   Key papers referenced by the literature review
└── submission-1-lit-survey/     First course submission (literature review)
```

`results/` holds generated output. It is not committed; rerun the commands above to regenerate it.

### Dependencies between packages

- `workload/` imports nothing outside itself.
- `memory/` imports `workload/`.
- `cost/` imports `workload/` and `memory/`.
- `evidence/` imports `workload/`.
- `analysis/` imports `workload/`, `memory/`, `cost/` and `evidence/`, and is not imported by them. It does not import `dse/`: anything that needs the sweep belongs in `dse/`.
- `dse/` may import every package.
- New code keeps this direction. A module that needs both a workload and a hardware description belongs in `memory/`, `cost/` or `dse/`, not in `workload/`.

## Documentation

| Document | Content | Updated when |
|---|---|---|
| [`MAIN.md`](MAIN.md) | Problem, framing, deliverables, phases, results summary, design decisions, open items | The status of a phase, a headline result or a design decision changes |
| [`docs/phase1-plan.md`](docs/phase1-plan.md), [`docs/phase2-plan.md`](docs/phase2-plan.md), [`docs/phase3-plan.md`](docs/phase3-plan.md) | Detailed plans of Phases 1 to 3 (done); [`docs/phase4-plan.md`](docs/phase4-plan.md) and [`docs/phase5-plan.md`](docs/phase5-plan.md) are the plans of Phases 4 (done in reduced scope) and 5 (in progress) | The phase plan changes; a new plan is added for each phase |
| [`docs/phase2-model-configs.md`](docs/phase2-model-configs.md) | Configurations of the Phase 2 models, their sources and checks | Generated by `scripts/model_configs/report.py`; regenerate when a configuration changes |
| [`docs/phase3-technologies.md`](docs/phase3-technologies.md) | Memory technologies of Phase 3: values, ranges, sources and which values were re-read in their source | Generated by `scripts/technologies/report.py`; regenerate when `kvroofline/memory/technologies.py` changes (a test fails otherwise) |
| [`docs/phase3-ramulator.md`](docs/phase3-ramulator.md) | Effective bandwidth against Ramulator 2.1: the formulas compared, fitted latency, peak and row-locality cost, errors by regime | Generated by `scripts/ramulator/report.py` from `data/ramulator/closed_loop.csv` and `closed_loop_default.csv`; rerun the sweep when the frontend or configurations change (a test fails if the document is stale) |
| [`docs/phase3-closed-forms.md`](docs/phase3-closed-forms.md) | Closed forms of the three-tier model for the reference models: on-chip area and hot-KV share for a gain, capacity-tier bandwidth under the prefetch and serial bounds, the capacity wall with a tier 2, expert offload, request size for 50 % and 90 % of each tier's peak, refresh of gain cells | Generated by `scripts/closed_forms/report.py`; regenerate when the closed forms, the three-tier model or the technologies change (a test fails otherwise) |
| [`docs/phase3-maps.md`](docs/phase3-maps.md) | Regime maps with three tiers for the reference models: winners by class (KV, SRAM, on-chip technology, HBM, capacity tier), what the new classes change against the Phase 2 classes, the workloads a capacity tier makes fit and their speed | Generated by `scripts/phase3_maps/report.py` from `python -m kvroofline.dse.phase3 --ranking all`; regenerate when the three-tier model, the technologies or the grid change |
| [`docs/phase3-requirements.md`](docs/phase3-requirements.md) | Requirements of each decode data class (bandwidth, capacity, granularity, retention, writes per cell) for the reference models; which technologies meet them on endurance and retention and on every measure (fit matrix); the output-length grid against the Azure traces | Generated by `scripts/requirements/report.py`; regenerate when the requirements, the decode model or the technologies change (a test fails otherwise) |
| [`docs/references.md`](docs/references.md) | Bibliography: every paper, datasheet and tool the project uses, with keys for citation and the PDFs kept in `papers/` | A source is first used (Sections 1, 2, 4 by hand; Section 3 is generated). A test fails if an arXiv paper cited in the code or documents is missing |
| [`GLOSSARY.md`](GLOSSARY.md) | One name per concept, with synonyms to avoid | A term is introduced or redefined |
| [`results.md`](results.md) | All results with the commands that produce them, validation checks, caveats, change log | New results are produced; earlier sections are kept and changes are noted in its log |
| [`docs/baseline_spec.md`](docs/baseline_spec.md) | Model inputs, parameter values and their sources | A model input or parameter value changes |

## Conventions

- **Branches and review.**
  - `main` holds reviewed, stable work only.
  - Each change is developed on a short-lived branch named `<area>/<topic>`, for example `model/attention-access` or `docs/project-overview`.
  - Each change is merged through a pull request reviewed by the other team member.
- **Tests.** Every model change comes with tests, and the full suite passes before a pull request is opened. A change that is meant to leave results unchanged must reproduce them exactly, checked with `scripts/regression/` (see "Regression check").
- **Terminology.** Code, results and documents use the terms in `GLOSSARY.md`.
- **Commit messages.** One or two short phrases describing the change.
- **Parameter values.** Every numeric parameter carries its source in the code or in `docs/baseline_spec.md`. Uncertain parameters have low and high values for the sensitivity analysis.
- **Generated output.** Generated output is not committed. `results.md` records the numbers and the commands that produce them.
- **Research records.** Search protocols and screening decisions are committed before the corresponding work begins, so that the history documents the order of decisions.
- **Scope of statements.** All speed results are model predictions at ideal hardware efficiency (η = 1) unless stated otherwise.
