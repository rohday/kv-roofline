# Phase 1: Systematic Literature Review

This directory contains the systematic literature review (SLR) for the project, corresponding to Phase 1 of [`kv_roofline_project_brief.md`](../kv_roofline_project_brief.md).

## Purpose

The review establishes what existing work has already demonstrated before any modeling or architecture work begins. Specifically, it determines:

- whether existing work already answers the central research question, namely which memory-system interventions (on-chip SRAM capacity, HBM bandwidth, KV-cache compression or quantization) provide the greatest decode-performance benefit across context lengths and batch sizes under area and energy constraints;
- what methods, hardware assumptions, and workloads existing approaches rely on;
- whether the three candidate interventions are the appropriate variables to study;
- which research gaps remain and whether they are supported by primary sources.

The review does not assume that the proposed design-space comparison is novel.

## Topic Areas

- Roofline and analytical performance models
- Autoregressive LLM decoding and inference systems
- KV-cache optimization (compression, quantization, eviction, offloading)
- Memory hierarchies and memory architectures (SRAM, HBM)
- Accelerator architectures for LLM inference
- Hardware design-space exploration

## Process

The stages below follow the order given in Section 8 of the brief. Each stage is completed and committed before the next begins.

1. Write and commit the review protocol before any full screening.
2. Run a pilot search and refine the inclusion and exclusion criteria. Record any protocol amendment as a separate, dated commit.
3. Conduct the full search across the sources named in the protocol.
4. Deduplicate the retrieved records.
5. Screen titles and abstracts, then full texts, against the inclusion and exclusion criteria.
6. Perform backward and forward citation chaining on the included papers.
7. Extract data from each included paper into the extraction matrix.
8. Build the taxonomy and compare the closest existing approaches.
9. Write the evidence-backed gap analysis.

## Deliverables

| Deliverable | Planned location | Status |
|---|---|---|
| Review protocol (research questions, sources, search strings, inclusion and exclusion criteria, screening procedure) | `protocol.md` | Planned |
| Search log (date, source, query string, result count, member) | `search_log.csv` | Planned |
| Raw search exports, one dated file per source and query | `searches/` | Planned |
| Deduplicated paper database with screening decisions | `papers.csv` | Planned |
| Bibliography | `references.bib` | Planned |
| Per-member screening records | `screening/` | Planned |
| Literature extraction matrix | `extraction_matrix.csv` | Planned |
| Taxonomy of existing approaches | `taxonomy.md` | Planned |
| Research-gap analysis | `gap_analysis.md` | Planned |

The extraction matrix records, for each included paper, its methods, hardware assumptions, workloads, metrics, findings, and limitations.

## Team Conventions

- **Plain-text records.** All records are kept as CSV, BibTeX, or Markdown so that pull requests show line-level diffs and merges can be resolved. Spreadsheet files and reference-manager libraries (for example, Zotero) are not the source of truth; references are exported to `references.bib`.
- **Stable identifiers.** Each paper receives a stable identifier when it enters `papers.csv`, and that identifier is used in every other file. The database holds one row per paper.
- **Independent screening.** Each member records screening decisions in a separate file under `screening/` (for example, `screening/<member>.csv`), without consulting the other member's file. The two sets of decisions are then reconciled, disagreements are resolved by discussion, and the final decision is recorded in `papers.csv`. Separate files keep the two screenings independent and prevent concurrent edits to the same file.
- **Reproducible searches.** Every query is logged in `search_log.csv` at the time it is run, and its raw export is committed under `searches/` so that each result count can be traced to its source.
- **Branching.** SLR work is carried out on branches prefixed `slr/` and merged into `main` through a pull request reviewed by the other member.
