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
python -m kvroofline.dse         # extended sweep (about 290,000 designs, a few seconds)
python -m kvroofline.dse --grid original   # grid of the first sweep (about 180,000 designs)
```

The sweep writes `results/sweep.csv` and `results/best_by_budget.csv`. Further analyses:

```
python -m kvroofline.dse.sensitivity        # writes results/sensitivity.csv
python -m kvroofline.dse.attention_report   # attention-model threshold tables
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
│   └── phase1-plan.md           Plan of the phase in progress
├── kvroofline/                  Python package
│   ├── workload/                Workload side: what one decode step needs
│   │   ├── model_params.py        Model configurations (Llama-3-8B, Llama-3-70B)
│   │   ├── kv_formats.py          KV formats: BF16, INT8, INT4, 2-bit KIVI
│   │   ├── sparsity.py            Quest-style sparse reads
│   │   ├── attention.py           Analytical attention-concentration model
│   │   └── analytical_decode.py   FLOPs, weight and KV traffic, footprint, single-tier roofline
│   ├── memory/                  Memory side: how the hardware serves a step
│   │   ├── hardware.py            Accelerator configurations (H100 SXM, 192 GB baseline)
│   │   └── hierarchical_roofline.py  Two-tier SRAM and HBM bound, capacity check
│   ├── cost/                    Cost model
│   │   ├── params.py              Area and energy parameters with sources and ranges
│   │   ├── hbm.py                 HBM generation and stack count for a bandwidth
│   │   ├── area.py                Added area, reticle check
│   │   └── energy.py              Energy per token and average power
│   ├── evidence/                Published evidence used as model input
│   │   └── compression_range.py   Accuracy range reached by published KV-compression methods
│   └── dse/                     Design-space exploration
│       ├── grid.py                Sweep grid and area budgets
│       ├── sweep.py               Evaluates every design
│       ├── select.py              Best design per budget, winners, Pareto fronts
│       ├── sensitivity.py         One-at-a-time cost-parameter sensitivity
│       └── attention_report.py    Attention-model threshold tables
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
- `dse/` may import every package.
- New code keeps this direction. A module that needs both a workload and a hardware description belongs in `memory/`, `cost/` or `dse/`, not in `workload/`.

## Documentation

| Document | Content | Updated when |
|---|---|---|
| [`MAIN.md`](MAIN.md) | Problem, framing, deliverables, phases, results summary, design decisions, open items | The status of a phase, a headline result or a design decision changes |
| [`docs/phase1-plan.md`](docs/phase1-plan.md) | Detailed plan of the phase in progress | The phase plan changes; replaced by the next phase's plan when the phase ends |
| [`GLOSSARY.md`](GLOSSARY.md) | One name per concept, with synonyms to avoid | A term is introduced or redefined |
| [`results.md`](results.md) | All results with the commands that produce them, validation checks, caveats, change log | New results are produced; earlier sections are kept and changes are noted in its log |
| [`docs/baseline_spec.md`](docs/baseline_spec.md) | Model inputs, parameter values and their sources | A model input or parameter value changes |

## Conventions

- **Branches and review.**
  - `main` holds reviewed, stable work only.
  - Each change is developed on a short-lived branch named `<area>/<topic>`, for example `model/attention-access` or `docs/project-overview`.
  - Each change is merged through a pull request reviewed by the other team member.
- **Tests.** Every model change comes with tests, and the full suite passes before a pull request is opened. A change that is meant to leave results unchanged must reproduce them exactly.
- **Terminology.** Code, results and documents use the terms in `GLOSSARY.md`.
- **Commit messages.** One or two short phrases describing the change.
- **Parameter values.** Every numeric parameter carries its source in the code or in `docs/baseline_spec.md`. Uncertain parameters have low and high values for the sensitivity analysis.
- **Generated output.** Generated output is not committed. `results.md` records the numbers and the commands that produce them.
- **Research records.** Search protocols and screening decisions are committed before the corresponding work begins, so that the history documents the order of decisions.
- **Scope of statements.** All speed results are model predictions at ideal hardware efficiency (η = 1) unless stated otherwise.
