# Review Protocol (Informal SLR)

## Purpose

Establish what existing work has shown about memory-system interventions for long-context LLM decode (on-chip SRAM capacity, HBM bandwidth, KV-cache compression or quantization), and verify candidate research gaps against primary sources, before modeling begins (Phase 1 of `../kv_roofline_project_brief.md`).

## Research Questions

1. Which analytical or roofline models of LLM decode exist, and do they model more than one memory tier?
2. Which studies vary on-chip SRAM capacity or HBM bandwidth for LLM inference, and what do they report?
3. Which KV-cache compression, quantization, sparsity, eviction and offloading methods exist, and how is their benefit measured (hardware, workload, metric)?
4. Does any prior work evaluate SRAM capacity, HBM bandwidth and KV precision jointly, normalized by area or energy?
5. Does any prior work give context-length-dependent design rules?

## Sources

arXiv (cs.AR, cs.LG, cs.CL, cs.DC), Google Scholar, ACM Digital Library, IEEE Xplore (ISCA, MICRO, HPCA, ASPLOS, MLSys, DAC, ISSCC proceedings). Seed set: 8 papers supplied by the team (P001 to P008).

## Search Strings

Run each string on arXiv and Google Scholar and record it in `search_log.csv`.

- `roofline model LLM inference decode`
- `KV cache memory bandwidth bottleneck long context decode`
- `KV cache quantization accelerator`
- `KV cache eviction OR sparsity OR offloading long context`
- `on-chip SRAM capacity LLM inference accelerator`
- `HBM bandwidth LLM decode performance analytical model`
- `design space exploration LLM inference accelerator memory hierarchy`
- `LLM inference simulator analytical energy area`

## Inclusion Criteria

- Published 2023 or later, or a foundational earlier paper cited by an included paper.
- Addresses autoregressive decode, KV cache, or memory-system design for LLM inference.
- Reports quantitative results, or an explicit analytical model, with stated hardware and workload.

## Exclusion Criteria

- Training-only or non-transformer work.
- No hardware, workload, or memory-traffic assumptions stated.
- Duplicate or superseded versions of an included paper (keep the latest).

## Procedure

1. Run the search strings and log each query.
2. Screen titles and abstracts against the criteria; record decisions in `papers.csv`.
3. Chain backward (references) and forward (citations) from included papers, with priority on P004 and P005.
4. Extract data for each included paper into `extraction_matrix.csv`.
5. Update `taxonomy.md`.
6. Write `gap_analysis.md`, citing a paper identifier for every claim. A gap stating that no prior work does X is recorded together with the queries that searched for it.

## Amendments

Changes to this protocol are recorded below with a date.

- None.
- 2026-10-18: Searches were run through a general web search tool and direct page fetches, not through separate database interfaces (arXiv, Google Scholar, ACM, IEEE). Queries were compound versions of the planned strings and are logged verbatim in `search_log.csv`. Full texts were read selectively for the seed papers (P001 to P008); other papers were assessed from abstracts and search summaries, as recorded in the `evidence_level` column of `papers.csv`. First authors and venues for P011 and P012 are from prior knowledge and were not confirmed.
- 2026-10-18: Independent dual screening was dropped; screening was performed by one reviewer and recorded in `papers.csv`.
- 2026-10-18 (later): Eight targeted queries (Q13 to Q20) were run to test the negative claims behind G1 to G3. The closest papers were downloaded and read in part: P011, P012, P014, P015, P018, P021 to P023, P031 to P036. The four candidates from Q19 and Q20 were assessed (three included as P037 to P039, one excluded as X13). The published versions of P014 (ISCA 2024), P021 (IEEE TCAS-I 2026) and P022 (GLSVLSI 2025) were supplied by the team and read. Q15, Q16 and Q18 to Q20 included ACM and IEEE site and venue terms, which the search tool did not apply; venue-specific coverage remains incomplete and is left to a manual Google Scholar, ACM Digital Library and IEEE Xplore check.
