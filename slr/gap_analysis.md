# Research-Gap Analysis

Each finding cites paper identifiers from `papers.csv`. A statement that no work does X is limited to the 20 logged web queries, 1 chaining pass and the 39 included papers, and is marked as such. This version supersedes the earlier one after targeted queries Q13 to Q17 and full-text reading of the closest papers (P031 to P036, P018, P021).

## Findings That Revise the Preliminary Gap Analysis

| Preliminary claim (`sota_gap_analysis_and_next_steps.md`) | Evidence | Revised statement |
|---|---|---|
| Existing tools use a flat single-tier roofline (Gap 1) | Holds for the closed-form roofline works P001, P002, P003, P020, P032. Does not hold for simulators: P004 and P035 model how off-chip traffic scales with on-chip capacity; P014 models memory-hierarchy traffic; P005 models multi-level memory tiers; P033 sweeps SRAM size; P036 sweeps L2 size with an analytical hit/miss bandwidth model. | Hierarchical memory modeling exists in simulators (P004, P005, P014, P033, P035). The gap is a lightweight closed-form hierarchical model for decode. |
| No work connects compression to silicon cost (Gap 2) | P021 reports about 8% area overhead and 90% attention energy reduction; P022 reports KV units at 1.42% of area; P031 co-searches KV and activation precision with array parameters and reports latency, perplexity and area Pareto points; P034 co-designs KV quantization with an NVM interface (3.1 to 3.6x lower read energy). | Compression-hardware co-design with area and energy is reported for fixed or co-searched accelerators (P021, P022, P031, P034). SRAM capacity and HBM bandwidth are not swept together with KV precision in any text read. |
| No area- or energy-normalized evaluation (Gap 3) | P004, P005, P014, P031 and P033 model area, energy or both. | Area and energy are modeled in P004, P005, P014, P031 and P033. The gap is a normalized comparison across intervention classes (SRAM, HBM bandwidth, KV precision) on one scale. |
| No context-regime design rules (Gap 4) | P032 derives closed-form arithmetic intensity versus context and batch, crossover context lengths (for Llama-3-70B, 13.4K tokens at batch 32 down to 1.7K at batch 256) and a three-regime structure for H100, B200 and MI300X, with design rules for choosing a KV-compression domain. P019 sweeps 2K to 16K context at batch 1. | Regime structure for weight versus KV traffic on existing GPUs exists (P032). No included paper maps which hardware intervention (SRAM capacity, HBM bandwidth, KV precision) is best per regime under area and energy cost. |

## Supported Gaps

### G1. Joint closed-form evaluation of SRAM capacity, HBM bandwidth and KV precision or sparsity for decode

Evidence: P035 sweeps on-chip capacity (FP16 only); P036 sweeps L2 size for weight and KV prefetching in distributed serving and reports performance per cost; P033 sweeps small SRAM buffers and frequency; P004 sweeps L2 capacity and technology; P005 varies memory technology with KV precision fixed; P031 co-searches KV precision with array parameters under a bandwidth constraint; P006, P007, P028 to P030 vary KV treatment without hardware parameters. None of the text read varies all three memory variables in one model.

Risk to novelty: Moderate to high. P031 (KV precision, area, latency) and P035 (on-chip capacity for long-context decode) each cover part of the space with simulators. The contribution must be stated as a closed-form, decode- and KV-focused model that places SRAM capacity, HBM bandwidth and KV precision on one scale, not as the first hierarchical or area-aware model.

### G2. Normalized comparison across intervention classes

Evidence: Existing comparisons are within one class: cache capacity (P004, P035, P036), memory technology (P005), precision with array parameters (P031), SRAM size and frequency (P033). A metric that compares an SRAM increment, an HBM-bandwidth increment and a KV-precision change on one scale of performance per area and per joule is not reported in the papers read.

### G3. Hardware-intervention regime maps over context length and batch size

Evidence: P032 gives crossover context lengths and a regime map for weight versus KV traffic and chooses among compression domains on fixed GPUs. It does not include on-chip SRAM capacity, area or energy in the text read. No included paper gives the winning hardware intervention per regime.

The negative statements in G1 to G3 are restricted to the logged queries and the included papers.

## Constraints on the Modeling Phase

1. **Sparsity reduces traffic, not footprint.** P023 states that sparse attention lowers KV reads but still requires the full cache to reside in memory. P032 states that paging and prefix sharing address capacity, not bandwidth. The model must separate traffic reduction from capacity reduction, since SRAM hit fraction depends on resident footprint.
2. **Idealized roofline floors overestimate fast-memory GPUs.** P019 measures batch-1 decode at about 27% of the analytic floor on H100 versus about 81% on L4 at 2048 context. Validation in Phase 5 needs an efficiency factor or restriction to regimes where measured data approach the floor.
3. **Capacity limits the memory tiers.** P023, P024 and P032 report that KV caches for long contexts exceed device memory in the studied settings (P032: 42 GB for one 128K-token Llama-3-70B sequence). The model should include a capacity feasibility check.
4. **Prefill results do not transfer to decode.** The 44% and 24% headline savings in P004 are prefill energy; its decode figure is 30% on an edge platform (8 MB to 256 MB).
5. **Large on-chip memories hold few long-context tokens.** At FP16, 512 MB holds about 4K tokens of Llama3.1-8B KV cache (about 128 KB per token), so the decode speedup of P035 depends on the per-request KV footprint. Footprint, not capacity alone, determines the SRAM hit fraction.
6. **Closed-form cross-check.** P032 provides closed-form arithmetic intensity and crossover context lengths for Llama-3 models on H100, B200 and MI300X. The proposed model should reproduce these crossovers in its HBM-only limit before the SRAM tier is added.
7. **Cost parameters need sources.** The area, energy and bandwidth values in the preliminary roadmap are not cited. P004 describes device-calibrated per-bit energy and area, P005 describes technology parameters, and P033 uses OpenRAM for SRAM energy; these are the first sources to check.

## Limitations of This Review

- One reviewer; no independent screening.
- Web-search retrieval, not database-specific queries; the site and venue terms in Q15, Q16 and Q18 to Q20 were not applied by the tool, so ACM and IEEE coverage was not obtained.
- Full text was read in part for P001 to P008, P011, P012, P014, P015, P018, P021 to P023 and P031 to P036 (published versions for P014, P021 and P022); P037 to P039 were assessed from abstracts; the remaining papers were assessed from abstracts and search summaries.
- Several 2026 papers are preprints that have not been peer reviewed.
