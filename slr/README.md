# Phase 1: Literature Review

Informal systematic literature review for [`kv_roofline_project_brief.md`](../kv_roofline_project_brief.md). The protocol is in [`protocol.md`](protocol.md).

## Contents

| File | Description | Status |
|---|---|---|
| `protocol.md` | Research questions, sources, search strings, criteria, procedure | Drafted |
| `search_log.csv` | One row per executed query | Empty |
| `papers.csv` | Paper database and screening decisions | 8 seed papers |
| `extraction_matrix.csv` | Methods, hardware, workloads, metrics, findings, limitations | 8 seed papers (from abstracts and introductions; to be verified) |
| `taxonomy.md` | Taxonomy of existing approaches | Planned |
| `gap_analysis.md` | Evidence-backed research gaps | Planned |
| `references.bib` | Bibliography | Planned |
| `gap_analysis_draft.md` | Preliminary gap analysis and roadmap (not evidence-backed; input to `gap_analysis.md`) | Draft |
| `papers/` | PDFs, named `<firstauthor><year>_<topic>.pdf` | 8 files |

## Conventions

- Records are plain text (CSV, Markdown, BibTeX).
- Each paper has one identifier (`P###`) in `papers.csv`, used in all other files.
- Every query is logged in `search_log.csv` when it is run.
- Work is done on `slr/` branches and merged to `main` by pull request.
