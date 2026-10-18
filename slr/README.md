# Phase 1: Literature Review

Informal systematic literature review for [`kv_roofline_project_brief.md`](../kv_roofline_project_brief.md). Searches were run on 2026-10-18; the method and its deviations from a full systematic review are recorded in [`protocol.md`](protocol.md).

## Contents

| File | Description |
|---|---|
| `protocol.md` | Research questions, sources, criteria, procedure, dated amendments |
| `search_log.csv` | The 20 web queries and 1 citation-chaining pass that were run |
| `papers.csv` | 52 records: 39 included (P001 to P039), 13 excluded (X01 to X13), with reasons |
| `extraction_matrix.csv` | Methods, hardware, workloads, metrics, findings and limitations for the included papers |
| `taxonomy.md` | Taxonomy of existing approaches |
| `gap_analysis.md` | Evidence-backed gaps and constraints for the modeling phase |
| `references.bib` | Bibliography of the included papers |
| `13_team1_Roofline-Guided Design-Space Exploration for KV-Cache-Bound Long-Context LLM Inference.md` | Single-document submission (roll numbers pending) |
| `papers/seed/` | PDFs of the 8 seed papers supplied at the start (P001 to P008) |
| `papers/retrieved/` | PDFs of retrieved papers that were read in full text (published or preprint versions) |

## Conventions

- Records are plain text (CSV, Markdown, BibTeX, LaTeX).
- Each paper has one identifier (`P###`; excluded records `X##`) used in all files.
- The `evidence_level` column of `papers.csv` states whether a paper was read in part of its full text or assessed from its abstract only. Seed papers and the closest later papers (listed in `protocol.md`) were read in part of the full text.
