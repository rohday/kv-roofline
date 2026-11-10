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
- `kvroofline/core/hierarchical_roofline.py`: the two-tier SRAM and HBM bound (summed and overlapped), the SRAM-resident fraction, the limiting resource, and the HBM capacity check.
- `kvroofline/cost/params.py`: area and energy parameters with their sources, and the low and high values used for sensitivity analysis.
- `kvroofline/cost/hbm.py`: the HBM generation and stack count that realize a given bandwidth.
- `kvroofline/cost/area.py`: area added relative to the baseline, and the reticle check.
- `kvroofline/cost/energy.py`: energy per token (compute, dequantization, SRAM and HBM reads, SRAM leakage, HBM background power) and average power.

The core has no dependencies beyond Python 3.10 or later. To run the tests:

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
