# Roofline-Guided Design-Space Exploration for KV-Cache-Bound Long-Context LLM Inference

Course project for Advanced Memory Circuits and Systems (AMCAS), Monsoon 2026, IIIT Hyderabad.

**Team:** Samyak Soni (2024112004), <teammate name and roll number>

## Scope

The project examines which memory-system interventions (larger on-chip SRAM, higher HBM bandwidth, and KV-cache compression or quantization) yield the greatest decode-performance benefit for long-context LLM inference across context lengths and batch sizes, subject to area and energy constraints. The problem statement, objectives, phased plan, and success criteria are specified in [`kv_roofline_project_brief.md`](kv_roofline_project_brief.md).

## Repository Layout

- [`slr/`](slr/): Phase 1 systematic literature review.

## Collaboration

- `main` holds reviewed, stable work only. No direct commits to `main` after the initial commit.
- Each task is developed on a short-lived branch named `<phase>/<topic>`, for example `slr/search-protocol` or `model/kv-traffic`.
- Changes are merged into `main` through a pull request approved by the other team member.
- Research records (search protocol, search log, screening decisions) are committed before the corresponding work begins, so that the commit history documents the order of decisions.
