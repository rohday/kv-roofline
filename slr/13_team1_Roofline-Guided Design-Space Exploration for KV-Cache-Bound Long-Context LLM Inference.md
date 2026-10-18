# Literature Review: Roofline-Guided Design-Space Exploration for KV-Cache-Bound Long-Context LLM Inference

| Name | Roll number |
|---|---|
| Samyak Soni | [Roll number 1] |
| Allu Joanna Preetika | [Roll number 2] |

Team 1, Problem Statement 13. 18 October 2026.

## Abstract

This review surveys prior work relevant to a roofline-guided design-space exploration of memory-system interventions for long-context LLM decoding: on-chip SRAM capacity, HBM bandwidth, and KV-cache compression. It covers 30 papers retrieved by an informal systematic procedure (13 logged queries, 39 records screened). The papers are organized into six categories: analytical models, hardware evaluation frameworks, KV-cache management methods, KV-aware accelerators, decode kernels, and surveys. Comparison of the closest approaches shows that hierarchical memory modeling, area modeling, and energy modeling each exist in current simulators. The remaining gap is a closed-form, decode-focused model that varies SRAM capacity, HBM bandwidth, and KV precision or sparsity jointly, normalizes the interventions by area and energy, and maps the winning intervention across context length and batch size. Several constraints on the modeling phase follow from the evidence, including the distinction between sparsity-driven traffic reduction and capacity reduction, and the overestimation of idealized roofline floors on fast-memory GPUs. The review concludes with a proposed approach and execution plan that incorporates these constraints.

## 1. Introduction and Scope

Autoregressive decoding reads the model weights and the accumulated key-value (KV) cache from memory for every generated token, while performing few arithmetic operations per byte. Consequently, decode throughput is typically limited by memory bandwidth, and the share of traffic attributable to the KV cache grows with context length and batch size (Pope et al., 2023; Gholami et al., 2024; Yuan et al., 2024). Three classes of intervention address this limit: larger on-chip memory that retains part of the KV cache close to compute, higher off-chip (HBM) bandwidth, and reduction of KV traffic or footprint through quantization and sparsity.

The project asks which of these interventions yields the largest decode-performance benefit across context lengths and batch sizes under area and energy constraints. This review establishes what prior work has already shown, which methods and assumptions it uses, whether the three interventions are appropriate variables, and which candidate gaps are supported by primary sources. It does not assume that the proposed comparison is novel.

## 2. Review Method

The review follows an informal systematic procedure documented in the repository (`slr/protocol.md`). Eight papers supplied by the team formed the seed set. Twelve web-search queries (9 to 10 results each) were then run on 18 October 2026, and one backward citation-chaining pass was made from LLMET (Lee et al., 2026). Inclusion required publication in 2023 or later (or a foundational earlier paper), a focus on decode, the KV cache, or LLM-inference memory systems, and either quantitative results or an explicit analytical model with stated hardware and workload. Training-only work, work without stated hardware or workload assumptions, and superseded versions were excluded.

In total, 39 records were screened: 30 were included (8 seed, 22 retrieved) and 9 were excluded with a recorded reason. The seed papers were read in targeted parts of the full text, including checks of reported figures against the PDFs. The remaining papers were assessed from abstracts and search summaries, and their extraction entries are provisional. Screening was performed by one reviewer, and retrieval relied on a general web-search tool rather than database-specific interfaces. The search log, paper database, and extraction matrix are in the repository (`slr/`); the search log is reproduced in Appendix A.

## 3. Existing Approaches

### 3.1 Analytical and roofline models

LLM-Viewer (Yuan et al., 2024) provides a layer-wise roofline analysis of LLM inference, using an A6000 GPU as the worked example, and relates compression and system techniques to memory access and computation. SLIM (Recasens et al., 2026) combines hardware profiling with a semi-analytical model and reports that the arithmetic intensity of decode attention remains nearly constant as active context length grows, which drives DRAM-bandwidth saturation and the throughput plateau. Pope et al. (2023) construct an analytical model for partitioning on TPU v4 slices and show that KV-cache traffic can dominate at large batch sizes or long contexts, with multiquery attention permitting up to 32 times longer contexts. Erdil (2025) derives Pareto frontiers of serial speed against cost per token at cluster scale; its simplest cases assume short contexts in which KV reads are negligible. Gholami et al. (2024) document that peak server FLOPS grew by 3.0 times per two years against 1.6 times for DRAM bandwidth and 1.4 times for interconnect bandwidth. RooflineBench (Bi et al., 2026) applies roofline analysis to small models on edge hardware, and RoofLang (Yang et al., 2026) couples a roofline-based evaluator with an optimizer agent.

Chen et al. (2026) compare measured batch-1 decode on four GPUs with an analytic HBM-bandwidth floor. At 2048-token context, a Qwen-2.5-7B model reaches about 81% of its floor on an L4 but about 27% on an H100, which the authors attribute to kernel-launch overhead, and CUDA Graphs recover a factor of 1.259 on the H100. This indicates that idealized roofline predictions overestimate achievable speed where memory bandwidth is high.

### 3.2 Hardware evaluation frameworks and memory design-space exploration

LLMCompass (Zhang et al., 2024) couples a performance model and automated mapper with an area-based cost model; it reports 4.1% average error for LLM inference on an A100 and up to 3.41 times performance per cost from reduced compute or conventional DRAM in place of HBM. According to the LLMET authors (Lee et al., 2026), it assumes fixed tiling and reports area and cost but not energy. GenZ (Bambhaniya et al., 2024) is an analytical platform-requirement tool validated to a maximum geometric-mean error of 5.82%; LLMET describes it as treating memory as aggregate capacity and bandwidth. Vidur (Agrawal et al., 2024) simulates serving-level behavior using profiled operators, with under 9% latency error, and does not model chip-level memory.

LLMET (Lee et al., 2026) models cache-aware mapping, attention operator fusion, and device-calibrated per-bit energy and area for emerging monolithic-3D memories. Scaling the L2 cache from 40 MB to 1 GB reduces prefill energy by 44% for Llama3.1-70B at 16K context on two A100 GPUs, and scaling from 128 MB to 4 GB reduces prefill energy by up to 24% on a B200-like platform. The decode result is a 30% energy saving on an edge platform (8 MB to 256 MB). Its Figure 1 also reports energy overheads for some workloads. MemExplorer (Wu et al., 2026) synthesizes heterogeneous memory systems (SRAM, HBM, LPDDR, GDDR, high-bandwidth flash) together with NPU parameters under area, shoreline, and power constraints, reporting up to 2.3 times energy efficiency over a baseline NPU in prefill and up to 1.93 times (baseline NPU) and 2.72 times (H100) in decode at equal performance. In all of its experiments, activations, weights, and KV cache are fixed to 4-bit MX-INT. Theseus (Zhu et al., 2024) and the benchmark of Sharma (2025) address wafer-scale design exploration and cross-chip comparison, respectively.

### 3.3 KV-cache management

*Quantization.* KIVI (Liu et al., 2024) quantizes keys per channel and values per token to 2 bits without tuning, reporting 2.6 times lower peak memory (including weights), up to 4 times larger batch size, and 2.35 to 3.47 times throughput. Later work includes Kitty (Xia et al., 2025), InnerQ (Hosseini et al., 2026), and VecInfer (Yao et al., 2025). These are evaluated on GPUs and do not include area or energy models.

*Sparsity and eviction.* Quest (Tang et al., 2024) selects the Top-K KV pages per query using per-page minimum and maximum keys, reporting up to 7.03 times self-attention and 2.23 times end-to-end speedup. H2O (Zhang et al., 2023) retains recent and heavy-hitter tokens. Eviction can lose information, a point raised by ShadowKV (Sun et al., 2024) and examined empirically by Mamo et al. (2026).

*Paging and offloading.* vLLM (Kwon et al., 2023) removes KV fragmentation through paging and reports 2 to 4 times throughput. ShadowKV keeps low-rank keys on the GPU and offloads values. OasisKV (Xiao et al., 2026) stores the full cache outside HBM and prefetches predicted blocks, with 1.69 times throughput over dense vLLM. Its authors note that sparse attention lowers KV reads without reducing the capacity needed to hold the cache.

### 3.4 KV-aware accelerators and decode kernels

HiKV (Fang et al., 2026) combines two-stage KV compression with a dedicated accelerator, reporting up to 7.95 times attention speedup, 90% attention-energy reduction, and about 8% area increase. Titanus (Chen et al., 2025) integrates pruning and quantization on a digital compute-in-memory accelerator; its KV-processing units account for 1.42% of area. PIMphony (Kwon et al., 2025) targets long-context inference on processing-in-memory systems. FlashDecoding++ (Hong et al., 2024) optimizes decode kernels through asynchronized softmax and flat-GEMM handling and does not vary memory-system parameters. Patel et al. (2026) survey accelerator architectures and conclude that data movement is the main constraint.

## 4. Comparison of the Closest Approaches

| Work | Memory model | Hardware parameters varied | KV treatment | Cost metrics |
|---|---|---|---|---|
| LLM-Viewer (Yuan et al., 2024) | Single-tier roofline | None (fixed GPU) | Analysis only | None |
| SLIM (Recasens et al., 2026) | Single-tier bandwidth | None (fixed GPU) | Context length varied | None |
| LLMCompass (Zhang et al., 2024) | Hierarchical traffic, fixed tiling | Compute, memory type | Not specific | Area, cost |
| LLMET (Lee et al., 2026) | Cache-aware hierarchy | L2 capacity, technology | Model dtype only | Energy, area |
| MemExplorer (Wu et al., 2026) | Tiered technologies | Memory tier, NPU parameters | Fixed MX-INT4 | Token/J, power, area |
| HiKV (Fang et al., 2026) | Accelerator with external memory | Fixed design | Two-stage compression | Energy, area (about 8%) |
| Titanus (Chen et al., 2025) | CIM accelerator | Fixed design | Pruning plus 8- to 2-bit quantization | Energy efficiency, area share |
| KIVI, Quest (Liu et al., 2024; Tang et al., 2024) | GPU kernels | None | Quantization; sparsity | None |

## 5. Research Gaps

### 5.1 Revision of preliminary assumptions

The team's preliminary analysis (`sota_gap_analysis_and_next_steps.md`) stated four gaps. Verification against the primary sources supports revising three of them.

- **Flat roofline models (preliminary Gap 1).** The statement holds for the closed-form roofline works (Yuan et al., 2024; Recasens et al., 2026; Erdil, 2025; Bi et al., 2026). It does not hold for simulators: LLMET models how off-chip traffic scales with L2 capacity, LLMCompass models hierarchical traffic, and MemExplorer models multi-level memory tiers.
- **Absence of silicon-cost modeling (preliminary Gap 3).** Area and energy are modeled by LLMET, MemExplorer, and LLMCompass, and compression hardware cost is reported by HiKV and Titanus.
- **Absence of regime-specific results (preliminary Gap 4).** Context-length sweeps exist (Chen et al., 2026; Lee et al., 2026; Recasens et al., 2026), but none yields crossover maps between interventions.

Preliminary Gap 2 (disconnection between compression and silicon cost) is retained in the narrower form of G1 below.

### 5.2 Supported gaps

**G1: Joint evaluation of the three interventions.** No included paper varies SRAM capacity, HBM bandwidth, and KV precision or sparsity within one model. LLMET varies cache capacity and technology; MemExplorer varies memory technology with KV precision fixed; the algorithmic works vary KV treatment without hardware parameters; the accelerator works add hardware for one compression scheme.

**G2: Normalized comparison across intervention classes.** Existing comparisons are within one class (cache capacity, memory technology, or compute and memory type). A metric that places an SRAM increment, an HBM-bandwidth increment, and a KV-precision change on one scale of performance per area and per joule is not provided.

**G3: Context-length and batch-size regime maps.** No included paper identifies, as a function of context length and batch size, the intervention that yields the largest decode benefit.

The negative statements in G1 and G3 are restricted to the logged queries and the included papers. LLMET and MemExplorer are calibrated simulators, so the contribution should be stated as a closed-form, decode- and KV-focused model with explicit regime analysis, and not as the first hierarchical or area-aware model.

## 6. Implications for the Modeling Phase

1. **Traffic and footprint must be modeled separately.** Sparsity methods reduce KV reads but not the cache that must reside in memory (Xiao et al., 2026; Tang et al., 2024). The SRAM-resident fraction depends on footprint, which quantization reduces and sparsity does not.
2. **Idealized floors require an efficiency term.** Batch-1 decode achieves a smaller fraction of the analytic bandwidth floor on high-bandwidth GPUs (Chen et al., 2026). Validation against measured data (Recasens et al., 2026) should state the regime in which the floor is expected to hold.
3. **A capacity feasibility check is required.** KV caches for long contexts exceed HBM or PIM capacity in the studied settings (Xiao et al., 2026; Kwon et al., 2025).
4. **Prefill results should not be transferred to decode.** The 44% and 24% savings in LLMET are prefill figures, and its decode figure is for an edge platform (Lee et al., 2026).
5. **Cost parameters require sources.** SRAM area density, HBM interface area, and per-byte energies should be taken from calibrated sources such as the device models of LLMET and the technology parameters of MemExplorer, and the sensitivity to them should be reported.

## 7. Proposed Approach and Execution Plan

The approach carries forward the team's preliminary roadmap, revised according to Sections 5 and 6. Quantities marked as assumptions have no cited source at this stage and are to be replaced or bounded in Phase 2.

### 7.1 Model

For batch size $B$, context length $C$, $L$ layers, hidden dimension $D$, $H_{KV}$ key-value heads of dimension $D_h$, weight precision $s_w$ and KV precision $s_{kv}$ (bytes per element), the per-token decode quantities are:

- Dense FLOPs: $2 B N_{\text{params}}$.
- Attention FLOPs: $4 B L D C$.
- Weight traffic: $M_{\text{weights}} = N_{\text{params}} s_w$.
- KV traffic: $M_{\text{KV}} = 2 L H_{KV} D_h C B s_{kv}$, scaled by the retained fraction under sparsity.
- KV footprint: $S_{\text{KV}} = 2 L H_{KV} D_h C B s_{kv}$, unchanged by sparsity.

The preliminary two-level decode time is

$$T_{\text{decode}} = \max\left(\frac{\text{FLOPs}}{P_{\max}},\ \frac{\alpha M_{\text{KV}}}{BW_{\text{SRAM}}} + \frac{M_{\text{weights}} + (1-\alpha) M_{\text{KV}}}{BW_{\text{HBM}}}\right),\qquad \alpha = \min\left(1, \frac{C_{\text{SRAM}}}{S_{\text{KV}}}\right).$$

Four refinements follow from the review. First, $\alpha$ is computed from the footprint $S_{\text{KV}}$ and not from the traffic, which separates sparsity from capacity (Implication 1). Second, the SRAM capacity available to the KV cache should exclude space reserved for activations and any resident weights. Third, summing the SRAM and HBM terms assumes serialized transfers; the alternative in which the tiers are served concurrently (a maximum over tiers) bounds the result from below, and both should be reported. Fourth, an efficiency factor is applied for regimes where measured decode falls below the analytic floor (Implication 2), together with a capacity feasibility check (Implication 3).

### 7.2 Cost model

Area and energy are modeled per intervention: SRAM area and access energy, HBM interface area and transfer energy, compute energy, and dequantization overhead for reduced KV precision. The preliminary roadmap used the following values, which are assumptions pending sources: SRAM density of about 0.20 mm² per MB, HBM3 interface area of about 12 mm² per stack, compute energy of about 0.4 pJ per FLOP, SRAM energy of about 15 pJ per byte, and HBM energy of about 65 pJ per byte. Candidate sources are the device-calibrated models of LLMET and the technology parameters of MemExplorer. The efficiency metric is throughput divided by the product of silicon area and power, reported together with its sensitivity to these parameters. The preliminary analysis also proposed a marginal-efficiency ratio of change in arithmetic intensity to the product of changes in area and energy per token; the two definitions must be reconciled in Phase 2.

### 7.3 Design space and regimes

The proposed sweep covers context lengths from 2K to 256K tokens, batch sizes 1, 4, 16, and 64, KV precision of 16, 8, 4, and 2 bits, SRAM capacity from 32 MB to 1 GB, and HBM bandwidth from 1.5 to 6.0 TB/s. The preliminary regime boundaries (up to 8K, 8K to 64K, 128K and above) are hypotheses to be derived from the model, not inputs, since no included paper provides them.

### 7.4 Phases

| Phase | Content | Deliverable |
|---|---|---|
| 2 | Workload and system specification: model configurations, context and batch ranges, KV formats, baseline accelerator, scope of latency, traffic, area, and energy; sourcing of cost parameters | Baseline specification document |
| 3 | Analytical decode and two-level roofline module with unit tests | Parameterized model |
| 3 | Cost and energy module | Area and energy per token for a configuration |
| 4 | Sweep engine with Pareto-front extraction | Result database |
| 4 | Regime analysis: roofline plots, arithmetic intensity versus context, Pareto fronts, crossover maps; recommended configuration for two to three context regimes | Plots and recommendation table |
| 5 | Validation against published measurements (Recasens et al., 2026; Hong et al., 2024; Chen et al., 2026), sensitivity analysis, final report | Reproducible repository and report |

## 8. Limitations

Screening was performed by one reviewer. Retrieval used a general web-search tool with 13 logged queries, not database-specific searches, so coverage of the literature is incomplete. Only the eight seed papers were read in part of their full text; for the other 22 included papers, extraction relied on abstracts and search summaries, and some figures are as reported in those summaries. Several 2026 papers are preprints that have not been peer reviewed. The first authors and venues of two papers (Zhang et al., 2023; Sun et al., 2024) were taken from prior knowledge and were not confirmed.

## Appendix A. Search Log

| ID | Query (18 October 2026, web search) | Results | Records added |
|---|---|---|---|
| Q1 | roofline model LLM inference decode analytical | 9 | P018, P019, P020 |
| Q2 | KV cache memory bandwidth bottleneck long context decode accelerator | 10 | P021, P023, P027 |
| Q3 | KV cache eviction sparsity offloading long context H2O StreamingLLM FlexGen | 10 | P011, P012, P013 |
| Q4 | on-chip SRAM capacity LLM inference accelerator design space exploration memory hierarchy | 10 | P025, P026 |
| Q5 | LLM inference simulator analytical performance energy area accelerator (LLMCompass OR Vidur OR GenZ) | 9 | P016 |
| Q6 | KV cache quantization hardware accelerator co-design arXiv | 9 | P022, P028, P029, P030 |
| Q7 | LLMCompass hardware evaluation framework large language model inference area cost | 9 | P014 |
| Q8 | GenZ analytical tool LLM inference platform requirements hardware co-design | 9 | P015 |
| Q9 | Efficiently Scaling Transformer Inference Pope KV cache multiquery partitioning | 9 | P009 |
| Q10 | Efficient Memory Management for LLM Serving with PagedAttention vLLM | 9 | P010 |
| Q11 | processing-in-memory attention decode KV cache AttAcc OR NeuPIMs OR PIM long context | 9 | P024 |
| Q12 | AI and memory wall decode HBM bandwidth scaling Gholami LLM inference hardware | 9 | P017 |
| C1 | Backward chaining from LLMET related work | 5 | P014, P015, P016 |

Record identifiers (P001 to P030) refer to `slr/papers.csv`.

## References

- Agrawal, A., et al. (2024). Vidur: A Large-Scale Simulation Framework for LLM Inference. *MLSys*. arXiv:2405.05465.
- Bambhaniya, A., et al. (2024). Demystifying Platform Requirements for Diverse LLM Inference Use Cases (GenZ). *arXiv*. arXiv:2406.01698.
- Bi, Z., et al. (2026). RooflineBench: A Benchmarking Framework for On-Device LLMs via Roofline Analysis. *arXiv*. arXiv:2602.11506.
- Chen, P., et al. (2025). Titanus: Enabling KV Cache Pruning and Quantization On-the-Fly for LLM Acceleration. *arXiv*. arXiv:2505.17787.
- Chen, J., et al. (2026). Memory-Bound but Not Bandwidth-Limited: The Physical AI Inference Gap in Batch-1 LLM Decode. *arXiv*. arXiv:2605.30571.
- Erdil, E. (2025). Inference Economics of Language Models. *arXiv*. arXiv:2506.04645.
- Fang, C., et al. (2026). HiKV: Hierarchical Importance-Aware KV Cache with Hardware Acceleration for LLM Decoding. *arXiv*. arXiv:2607.22389.
- Gholami, A., et al. (2024). AI and Memory Wall. *arXiv*. arXiv:2403.14123.
- Hong, K., et al. (2024). FlashDecoding++: Faster Large Language Model Inference on GPUs. *MLSys*. arXiv:2311.01282.
- Hosseini, S. M. T., et al. (2026). InnerQ: Hardware-Aware Tuning-Free Quantization of KV Cache for Large Language Models. *arXiv*. arXiv:2602.23200.
- Kwon, W., et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. *SOSP*. arXiv:2309.06180.
- Kwon, H., et al. (2025). PIMphony: Overcoming Bandwidth and Capacity Inefficiency in PIM-based Long-Context LLM Inference System. *arXiv*. arXiv:2412.20166.
- Lee, M., et al. (2026). LLMET: Enabling Cross-Layer Evaluation of Emerging M3D Memories for Energy-Efficient LLM Serving. *arXiv*. arXiv:2607.26491.
- Liu, Z., et al. (2024). KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. *ICML*. arXiv:2402.02750.
- Mamo, O., et al. (2026). Comparative Characterization of KV Cache Management Strategies for LLM Inference. *arXiv*. arXiv:2604.05012.
- Patel, S., et al. (2026). AI Hardware Accelerators for Large Language Models: Architectures and the Memory Wall. *arXiv*. arXiv:2608.28048.
- Pope, R., et al. (2023). Efficiently Scaling Transformer Inference. *MLSys*. arXiv:2211.05102.
- Recasens, P. G., et al. (2026). SLIM: Saturation-Aware Lightweight Performance Modeling for LLM Serving. *arXiv*. arXiv:2607.29575.
- Sharma, A., et al. (2025). AI Accelerators for Large Language Model Inference: Architecture Analysis and Scaling Strategies. *arXiv*. arXiv:2506.00008.
- Sun, H., et al. (2024). ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference. *arXiv*. arXiv:2410.21465.
- Tang, J., et al. (2024). Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference. *ICML*. arXiv:2406.10774.
- Wu, H., et al. (2026). MemExplorer: Navigating the Heterogeneous Memory Design Space for Agentic Inference NPUs. *arXiv*. arXiv:2604.16007.
- Xia, H., et al. (2025). Kitty: Accurate and Efficient 2-bit KV Cache Quantization with Dynamic Channel-wise Precision Boost. *arXiv (MLSys 2026 poster)*. arXiv:2511.18643.
- Xiao, C., et al. (2026). OasisKV: Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching. *arXiv*. arXiv:2608.08097.
- Yang, Z., et al. (2026). RoofLang: Enabling AI-Driven Architecting of LLM Inference Systems. *arXiv*. arXiv:2609.12551.
- Yao, D., et al. (2025). VecInfer: Efficient LLM Inference with Low-Bit KV Cache via Outlier-Suppressed Vector Quantization. *arXiv*. arXiv:2510.06175.
- Yuan, Z., et al. (2024). LLM Inference Unveiled: Survey and Roofline Model Insights. *arXiv*. arXiv:2402.16363.
- Zhang, Z., et al. (2023). H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. *NeurIPS*. arXiv:2306.14048.
- Zhang, H., et al. (2024). LLMCompass: Enabling Efficient Hardware Design for Large Language Model Inference. *ISCA*. arXiv:2312.03134.
- Zhu, J., et al. (2024). Theseus: Exploring Efficient Wafer-Scale Chip Design for Large Language Models. *arXiv*. arXiv:2407.02079.
