# Research-Gap Analysis

Each finding cites paper identifiers from `papers.csv`. A statement that no work does X is limited to the 13 logged queries and the 30 included papers, and is marked as such.

## Findings That Revise the Preliminary Gap Analysis

| Preliminary claim (`sota_gap_analysis_and_next_steps.md`) | Evidence | Revised statement |
|---|---|---|
| Existing tools use a flat single-tier roofline (Gap 1) | Holds for the closed-form roofline works P001, P002, P003, P020. Does not hold for simulators: P004 models cache-aware mapping and how off-chip traffic scales with L2 capacity; P014 models memory-hierarchy traffic; P005 models multi-level memory tiers. | Hierarchical memory modeling exists in simulators (P004, P005, P014). The gap is a lightweight closed-form hierarchical model for decode, not hierarchical modeling in general. |
| No work connects compression to silicon cost (Gap 2) | P021 reports about 8% area overhead for KV compression hardware and 90% attention energy reduction; P022 reports KV units at 1.42% of area and 0.48% of power. P005 fixes KV precision to MX-INT4 in all experiments. P004 sweeps L2 capacity, not KV precision. | Compression hardware cost is reported for fixed accelerators (P021, P022). No included paper sweeps KV precision or sparsity jointly with SRAM capacity and HBM bandwidth (within the logged queries). |
| No area- or energy-normalized evaluation (Gap 3) | P004 reports energy and area; P005 reports Token/J, power and area; P014 reports performance per cost from an area-based cost model. | Area and energy are modeled in P004, P005 and P014. The gap is a normalized metric that compares SRAM, HBM and KV-precision interventions on one scale. |
| No context-regime design rules (Gap 4) | P019 sweeps context 2048 to 16384 at batch 1; P004 spans workloads with different input lengths; P002 varies active context; P013 varies sparsity and request rate. None produces crossover maps between interventions. | No included paper provides crossover maps over context length and batch size for the three interventions (within the logged queries). Closest evidence is P004, P019 and P002. |

## Supported Gaps

### G1. Joint, closed-form evaluation of SRAM capacity, HBM bandwidth and KV precision or sparsity for decode

Evidence: P004 varies cache capacity and technology; P005 varies memory technology and NPU parameters with fixed KV precision; P006, P007, P028 to P030 vary KV treatment without hardware parameters; P021 and P022 add hardware for one compression scheme. No included paper combines the three variables in one model.

Risk to novelty: P004 and P005 are simulators with calibrated energy and area. A contribution that is closed-form, decode-focused and KV-aware is distinct, but the claim must be stated as such and not as the first hierarchical model.

### G2. Area- and energy-normalized comparison of interventions

Evidence: Area and energy models exist (P004, P005, P014), but the reported comparisons are within one intervention class (cache capacity in P004, memory technology in P005, compute and memory type in P014).

### G3. Context-length and batch-size regime maps

Evidence: See Gap 4 row above. This is a negative claim restricted to the 13 logged queries.

## Constraints on the Modeling Phase

1. **Sparsity reduces traffic, not footprint.** P023 states that sparse attention lowers KV reads but still requires the full cache to reside in memory. P007 loads Top-K pages but stores the full cache. The model must separate traffic reduction from capacity reduction, since SRAM hit fraction depends on resident footprint.
2. **Idealized roofline floors overestimate fast-memory GPUs.** P019 measures batch-1 decode at about 27% of the analytic floor on H100 versus about 81% on L4 at 2048 context, attributed to launch overhead. Validation in Phase 5 needs an efficiency factor or restriction to regimes where measured data approach the floor. P002 provides a throughput-plateau reference for larger batches.
3. **Capacity limits the memory tiers.** P023 and P024 report that KV caches for long contexts exceed HBM or PIM capacity in the settings studied. The model should include a capacity feasibility check in addition to a bandwidth bound.
4. **Prefill-dominated results do not transfer to decode.** The 44% and 24% headline savings in P004 are prefill energy; the decode figure is 30% on an edge platform (8 MB to 256 MB). Fig. 1 of P004 also shows energy overheads for some workloads. Decode-specific evidence for SRAM scaling on server platforms is limited in the included papers.
5. **Cost parameters need sources.** The area, energy and bandwidth values used in the preliminary roadmap (for example 0.20 mm² per MB of SRAM, 12 mm² per HBM3 stack, 15 and 65 pJ per byte) are not cited. P004 describes device-calibrated per-bit energy and area, and P005 describes technology parameters in its Table II; these are the first sources to check.

## Limitations of This Review

- One reviewer; no independent screening.
- Web-search retrieval, not database-specific queries; 13 queries.
- Papers other than P001 to P008 were assessed from abstracts and search summaries; their extraction rows are provisional.
- Several 2026 preprints are not peer reviewed.
