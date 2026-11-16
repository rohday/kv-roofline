# Roofline-Guided Design-Space Exploration for KV-Cache-Bound Long-Context LLM Inference

## Scope

The project examines which memory-system interventions (larger on-chip SRAM, higher HBM bandwidth, and KV-cache compression or quantization) yield the greatest decode-performance benefit for long-context LLM inference across context lengths and batch sizes, subject to area and energy constraints. The problem statement, objectives, phased plan, and success criteria are specified in [`kv_roofline_project_brief.md`](kv_roofline_project_brief.md).

## Analytical model

The model's inputs and metrics are specified in [`docs/baseline_spec.md`](docs/baseline_spec.md). The code is in `kvroofline/`:

- `kvroofline/core/model_params.py`: Llama-3-8B and Llama-3-70B configurations.
- `kvroofline/core/kv_formats.py`: BF16, INT8, INT4, and KIVI-style INT2 KV formats, with group metadata and the full-precision residual window.
- `kvroofline/core/sparsity.py`: Quest-style query-aware sparsity.
- `kvroofline/core/analytical_decode.py`: per-step FLOPs, weight and KV traffic, KV footprint, arithmetic intensity, the single-tier roofline bound, and the KV-weight traffic crossover and HBM capacity limit of Singh (2026).
- `kvroofline/core/hardware.py`: the H100-SXM validation configuration and the 192 GB baseline.
- `kvroofline/core/attention.py`: analytical model of how attention is spread over past tokens (sink, recent window, power-law middle with exponent alpha as a free parameter): missed mass of a token budget and the minimum alpha for a target missed mass, effective tokens, quantization noise, page view, and the SRAM hit fraction for sparse reads. `AttentionMix`, `missed_mass_mix`, `top_k_mass_mix`, `sram_hit_fraction_mix` and `load_attention_mix` average the per-head quantities over a weighted set of shapes (for example fitted per head from a CSV), with dense layers left out; `evaluate(..., attention=mix)` accepts a mix.
- `kvroofline/core/hierarchical_roofline.py`: the two-tier SRAM and HBM bound (summed and overlapped), the SRAM-resident fraction, the limiting resource, and the HBM capacity check.
- `kvroofline/cost/params.py`: area and energy parameters with their sources, and the low and high values used for sensitivity analysis.
- `kvroofline/cost/hbm.py`: the HBM generation and stack count that realize a given bandwidth.
- `kvroofline/cost/area.py`: area added relative to the baseline, and the reticle check.
- `kvroofline/cost/energy.py`: energy per token (compute, dequantization, SRAM and HBM reads, SRAM leakage, HBM background power) and average power.

- `kvroofline/compression_range.py`: the KV compression that published methods reach with a small accuracy loss, as cited evidence points, and the label that places a design inside or outside that range (accuracy is an input range, not a prediction).
- `kvroofline/dse/grid.py`: the sweep grid and area budgets (spec, Sections 3 and 8.3).
- `kvroofline/dse/sweep.py`: evaluates every design and writes the results.
- `kvroofline/dse/select.py`: best design within an area budget, the winning intervention class per workload, and Pareto fronts.
- `kvroofline/dse/attention_report.py`: threshold tables for the attention model, the minimum power-law concentration for a given missed attention mass and for a given SRAM gain (`python -m kvroofline.dse.attention_report`).

To run the full sweep (about 180,000 designs, a few seconds):

```
python -m kvroofline.dse
```

It writes `results/sweep.csv` (one row per design) and `results/best_by_budget.csv` (the best design per workload, SRAM-bandwidth scenario, area budget, and allowed intervention class). `results/` is not committed; rerun the command to regenerate it.

The code has no dependencies beyond Python 3.10 or later. To run the tests:

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Collaboration

- `main` holds reviewed, stable work only. No direct commits to `main` after the initial commit.
- Each task is developed on a short-lived branch named `<phase>/<topic>`, for example `lit-review/search-protocol` or `model/kv-traffic`.
- Changes are merged into `main` through a pull request approved by the other team member.
- Research records (search protocol, search log, screening decisions) are committed before the corresponding work begins, so that the commit history documents the order of decisions.
