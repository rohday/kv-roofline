# Literature Review: Roofline-Guided Design-Space Exploration for KV-Cache-Bound Long-Context LLM Inference

| Name | Roll number |
|---|---|
| Samyak Soni | [Roll number 1] |
| Allu Joanna Preetika | [Roll number 2] |

Team 1, Problem Statement 13. October 2026.

## Abstract

This review surveys prior work relevant to a roofline-guided design-space exploration of memory-system interventions for long-context LLM decoding: on-chip SRAM capacity, HBM bandwidth, and KV-cache compression. It covers 39 papers and organizes them into analytical models, hardware evaluation frameworks, KV-cache management methods, KV-aware accelerators, and decode kernels. Hierarchical memory models, area and energy models, a co-design flow that searches KV precision against area and latency, and closed-form crossover analysis of weight and KV traffic each exist in the literature. No reviewed paper places SRAM capacity, HBM bandwidth, and KV precision or sparsity on one scale of performance per area and energy, or identifies the best hardware intervention per context-length and batch-size regime. The review states the resulting novelty risk, derives constraints for the modeling phase, and outlines the proposed approach.

## 1. Introduction

Autoregressive decoding reads the model weights and the accumulated key-value (KV) cache from memory for every generated token while performing few arithmetic operations per byte. Decode throughput is therefore typically limited by memory bandwidth, and the KV-cache share of traffic grows with context length and batch size (Pope et al., 2023; Gholami et al., 2024; Yuan et al., 2024). The dominant limiter therefore changes with the operating point, from weight traffic at short context to KV traffic at long context (Singh, 2026). Three classes of intervention address this limit: larger on-chip memory that keeps part of the KV cache close to compute, higher off-chip (HBM) bandwidth, and reduction of KV traffic or footprint through quantization and sparsity.

The study asks which intervention yields the largest decode benefit across context lengths and batch sizes under area and energy constraints. This review establishes what prior work has shown, which methods and assumptions it uses, whether the three interventions are appropriate variables, and which gaps are supported by primary sources. It does not assume that the proposed comparison is novel.

## 2. Scope and Selection

The review covers work from 2023 onward, together with earlier foundational papers, on three topics: analytical and roofline models of LLM decoding; hardware memory-system evaluation and design-space exploration; and KV-cache compression, quantization, sparsity, and offloading, including accelerators built for them. Sources are conference and journal papers (ISCA, MLSys, ICML, SOSP, NeurIPS, GLSVLSI, IEEE Transactions on Circuits and Systems I) and arXiv preprints.

A paper is included if it addresses decoding, the KV cache, or the memory system of LLM inference, and reports quantitative results or an explicit analytical model with stated hardware and workload. Training-only studies, weight-only compression, and papers without stated hardware or workload assumptions are left out. The included papers are compared on their memory model, the hardware parameters they vary, their treatment of the KV cache, and their cost metrics (Section 4).

## 3. Existing Approaches

The reviewed work falls into five groups, summarized in the taxonomy below and discussed in Sections 3.1 to 3.4.

```
Taxonomy of existing approaches
|-- Analytical and roofline models (3.1)
|   |-- Roofline frameworks: LLM-Viewer, RooflineBench, RoofLang
|   |-- Saturation and traffic models: SLIM, Singh, Pope et al., Erdil
|   `-- Trends and measured validation: Gholami et al., Chen
|-- Hardware evaluation and memory design-space exploration (3.2)
|   |-- Chip and platform simulators: LLMCompass, GenZ, Vidur
|   |-- On-chip memory studies: LLMET, Lee 2025, Atmer, PRESERVE, MemExplorer
|   `-- Accelerator exploration and benchmarks: Zhu, Sharma, Patel
|-- KV-cache management (3.3)
|   |-- Quantization: KIVI, Kitty, InnerQ, VecInfer
|   |-- Sparsity and eviction: Quest, H2O, Mamo
|   `-- Paging and offloading: vLLM, ShadowKV, OasisKV, Li
`-- KV-aware accelerators and kernels (3.4)
    |-- Compression accelerators: HiKV, Titanus, AccLLM, Salca, PLENA, Zheng
    |-- Processing-in-memory: PIMphony
    `-- Decode kernels: FlashDecoding++
```

### 3.1 Analytical and roofline models

LLM-Viewer (Yuan et al., 2024) gives a layer-wise roofline analysis of LLM inference, with an A6000 GPU as the worked example. SLIM (Recasens et al., 2026) combines profiling with a semi-analytical model and reports that the arithmetic intensity of decode attention is nearly constant as context grows, which drives DRAM-bandwidth saturation and the throughput plateau. Pope et al. (2023) model partitioning on TPU v4 slices and show that KV traffic can dominate at large batch or long context, with multiquery attention permitting up to 32 times longer contexts. Erdil (2025) derives cost-per-token against serial-speed Pareto frontiers at cluster scale, assuming short contexts in its simplest cases. Gholami et al. (2024) report that peak server FLOPS grew 3.0 times per two years against 1.6 times for DRAM bandwidth. RooflineBench (Bi et al., 2026) and RoofLang (Yang et al., 2026) apply roofline evaluation to edge models and to architecture search, respectively; RoofLang includes per-model KV precision (FP8, FP4) at 64K context and no area or energy model.

Singh (2026) derives closed-form decode arithmetic intensity against context and batch for H100, B200, and MI300X, and the context length at which KV traffic overtakes weight traffic. For Llama-3-70B the crossover falls from 13.4K tokens at batch 32 to 1.7K at batch 256; below it, KV compression gives negligible end-to-end speedup. The paper offers rules for choosing a compression domain. It evaluates existing GPUs and does not include on-chip SRAM capacity, area, or energy.

Chen (2026) compares measured batch-1 decode on four GPUs with an analytic bandwidth floor. At 2048-token context a 7B model reaches about 81% of the floor on an L4 but about 27% on an H100, attributed to launch overhead. Idealized roofline predictions therefore overestimate achievable speed where bandwidth is high.

### 3.2 Hardware evaluation frameworks and memory design-space exploration

LLMCompass (Zhang et al., 2024) combines a performance model, an automated mapper, and an area-based cost model, with 4.1% average error for LLM inference on an A100; it models area and cost but not energy. GenZ (Bambhaniya et al., 2024) is an analytical platform-requirement tool validated to 5.82% maximum geometric-mean error. Vidur (Agrawal et al., 2024) simulates serving-level behavior from profiled operators and does not model chip memory.

LLMET (Lee et al., 2026) models cache-aware mapping, attention fusion, and device-calibrated energy and area. Scaling L2 from 40 MB to 1 GB reduces prefill energy by 44% (Llama3.1-70B, 16K context, two A100); scaling from 128 MB to 4 GB reduces prefill energy by up to 24% on a B200-like platform; the decode result is a 30% saving on an edge platform (8 MB to 256 MB), and some workloads show energy overheads. Its larger decode savings (75 to 80% at 1 GB) arise from full on-chip residency of the quantized model weights, which the authors describe as an aspirational upper bound, and are not driven by the KV cache. MemExplorer (Wu et al., 2026) synthesizes heterogeneous memory tiers (SRAM, HBM, LPDDR, GDDR, flash) with NPU parameters under area and power constraints, reporting up to 1.93 times (baseline NPU) and 2.72 times (H100) decode energy efficiency at equal performance, with activations, weights, and KV cache fixed to 4-bit MX-INT throughout.

Three studies sweep on-chip memory directly. Lee et al. (2025) add up to 512 MB of monolithic-3D memory to TPU-like accelerators with a packing-prefetch scheduler and report an 8.06 times decode speedup at FP16; at FP16, 512 MB holds only about 4K tokens of Llama3.1-8B KV cache, so the result depends on per-request footprint. Atmer et al. (2025) sweep local SRAM size and frequency and find energy dominated by SRAM leakage, with decode gains capped by external bandwidth. Yüzügüler et al. (2025) prefetch weights and KV cache into L2 during collective communication and, using an analytical hit and miss bandwidth model with 7 nm area figures, report 1.25 times higher performance per cost at the optimal L2 size. Wafer-scale design exploration (Zhu et al., 2024) reports that large SRAM bandwidth sustains utilization once capacity suffices, a cross-chip benchmark (Sharma, 2025) shows up to a 3.7 times performance spread across commercial accelerators, and an accelerator survey (Patel et al., 2026) concludes that data movement, not arithmetic, is the main constraint.

### 3.3 KV-cache management

*Quantization.* KIVI (Liu et al., 2024) quantizes keys per channel and values per token to 2 bits, reporting 2.6 times lower peak memory, up to 4 times larger batch, and 2.35 to 3.47 times throughput. Kitty (Xia et al., 2025), InnerQ (Hosseini et al., 2026), and VecInfer (Yao et al., 2025) refine this on GPUs without area or energy models.

*Sparsity and eviction.* Quest (Tang et al., 2024) loads only the Top-K KV pages per query, with up to 7.03 times self-attention speedup at 32K context and 2.23 times end-to-end speedup with 4-bit weights. H2O (Zhang et al., 2023) retains recent and heavy-hitter tokens. Eviction can lose information (Sun et al., 2025). Mamo et al. (2026) compare vLLM, InfiniGen, and H2O across request rates, model sizes, and sparsity levels.

*Paging and offloading.* vLLM (Kwon et al., 2023) removes KV fragmentation with paging (2 to 4 times throughput). ShadowKV (Sun et al., 2025) keeps low-rank keys on the GPU and offloads values. OasisKV (Xiao et al., 2026) stores the full cache outside HBM and prefetches predicted blocks (1.69 times throughput over dense vLLM), and notes that sparse attention lowers KV reads without reducing the capacity needed to hold the cache. Li et al. (2026) survey more than thirty KV-management systems by memory hierarchy.

### 3.4 KV-aware accelerators and decode kernels

HiKV (Fang et al., 2026) pairs two-stage KV compression with an accelerator (TSMC 16 nm), reporting up to 7.95 times attention speedup, 90% attention-energy reduction, and about 8% area increase. Titanus (Chen and Yang, 2025) integrates pruning and 8- to 2-bit quantization on a digital compute-in-memory accelerator; its KV units are 1.42% of area. AccLLM (Liang et al., 2025) combines pruning with 4-bit KV quantization on an FPGA, and Salca (Fan et al., 2026) is a sparsity-aware accelerator for long-context decoding that notes the KV cache exceeds on-chip SRAM beyond short contexts. Zheng et al. (2026) co-design KV quantization with a dense on-chip NVM interface, with 3.1 to 3.6 times lower KV read energy than KIVI and KVQuant on the same memory. PLENA (Wu et al., 2025) co-designs a systolic array with asymmetric quantization of weights, activations, and KV cache and searches precision and array parameters over perplexity, latency, and area with Bayesian optimization; memory bandwidth is a constraint, and SRAM capacity and HBM bandwidth are not swept variables. PIMphony (Kwon et al., 2024) addresses long-context inference on processing-in-memory systems. FlashDecoding++ (Hong et al., 2024) optimizes decode kernels without varying memory parameters.

## 4. Comparison of the Closest Approaches

| Work | Memory model | Hardware parameters varied | KV treatment | Cost metrics | Workload |
|---|---|---|---|---|---|
| LLM-Viewer (Yuan et al., 2024) | Single-tier roofline | None | Analysis only | None | Llama-2-7B layers |
| SLIM (Recasens et al., 2026) | Single-tier bandwidth | None | Context varied | None | OPT, Llama-2 serving |
| KV memory wall (Singh, 2026) | Closed-form HBM roofline | None (three GPUs compared) | Compression domains compared | Arithmetic intensity, speedup bounds | Llama-3 family, up to 128K |
| LLMCompass (Zhang et al., 2024) | Hierarchical traffic | Compute, memory type | Not specific | Area, cost | GPT-3 175B on four A100 |
| LLMET (Lee et al., 2026) | Cache-aware hierarchy | L2 capacity, technology | Model dtype only | Energy, area | Llama3.1-32B and 70B (FP16), Llama-3.2-1B (INT4) |
| MemExplorer (Wu et al., 2026) | Tiered technologies | Memory tier, NPU parameters | Fixed MX-INT4 | Token/J, power, area | Llama-3.3-70B, Qwen3; agentic traces up to 90K |
| Packing-prefetch (Lee et al., 2025) | On-chip capacity (Timeloop-based) | On-chip capacity | FP16 only | Latency, throughput | Llama3.1-8B and 70B |
| PRESERVE (Yüzügüler et al., 2025) | Analytical L2 hit and miss | L2 size | Not varied | Performance per cost | Open-source LLMs, distributed serving |
| Atmer et al. (2025) | Buffer and external bandwidth | SRAM size, frequency | Not varied | Energy, latency | Prefill and decode workload |
| PLENA (Wu et al., 2025) | Accelerator with HBM simulator | Array tiles, precision formats | Searched (MX formats) | Perplexity, latency, area | LLaMA-3-8B; agentic long context |
| HiKV, Titanus (Fang et al., 2026; Chen and Yang, 2025) | Accelerator with external memory | Fixed design | Compression hardware | Energy, area share | Llama3-8B, Mistral-7B, LongChat-7B; OPT up to 13B |
| Zheng et al. (2026) | On-chip NVM interface | Fixed design | 4-bit codebook quantization | KV read energy, metadata | Models 3B to 14B, up to 32K |
| OasisKV (Xiao et al., 2026) | HBM plus host memory | None | Sparse prefetch from full cache | Throughput, accuracy | Qwen and Llama; reasoning and long-context serving |
| KIVI, Quest (Liu et al., 2024; Tang et al., 2024) | GPU kernels | None | Quantization; sparsity | None | Llama-2, Mistral; LongChat-7B up to 32K |

## 5. Research Gaps

The comparison shows that four capabilities that might appear to be gaps are already covered. Hierarchical memory modeling exists in simulators (LLMET, MemExplorer, LLMCompass, the packing-prefetch study, PRESERVE). Area and energy models exist (LLMET, MemExplorer, LLMCompass, PLENA, Atmer et al.). Joint search of KV precision against area and latency exists (PLENA). Closed-form crossover context lengths and regime structure for weight versus KV traffic exist for current GPUs (Singh, 2026). Flat single-tier roofline treatment holds only for the closed-form works.

Three gaps remain.

**G1: Joint closed-form evaluation of the three interventions.** No reviewed paper varies SRAM capacity, HBM bandwidth, and KV precision or sparsity within one model. Existing work varies on-chip capacity at fixed precision (Lee et al., 2025; Yüzügüler et al., 2025), precision with array parameters (Wu et al., 2025), memory technology at fixed precision (Wu et al., 2026), or KV treatment without hardware parameters. In particular, whether low-bit KV quantization reduces the value of large on-chip SRAM, and at what context length dequantization overhead becomes limiting, is not answered in a single model.

**G2: Normalized comparison across intervention classes.** Comparisons are within one class. A metric that places an SRAM increment, an HBM-bandwidth increment, and a KV-precision change on one scale of performance per area and per joule is not reported.

**G3: Hardware-intervention regime maps.** Singh (2026) maps traffic regimes and selects among software compression domains on fixed GPUs. No reviewed paper gives the best hardware intervention per context-length and batch-size regime under area and energy cost.

These statements hold for the papers examined here. The novelty risk is moderate to high, since PLENA, the packing-prefetch study, and Singh (2026) each cover part of the space. The contribution should be stated as a closed-form, decode- and KV-focused model that compares the three memory interventions on one scale and derives per-regime recommendations, not as the first hierarchical, area-aware, or regime-based model.

## 6. Implications for the Modeling Phase

1. **Traffic and footprint are separate quantities.** Sparsity reduces KV reads but not the cache that must reside in memory (Xiao et al., 2026; Tang et al., 2024). The SRAM-resident fraction depends on footprint, which quantization reduces and sparsity does not.
2. **Idealized floors need an efficiency term.** Measured decode falls well below the analytic floor on high-bandwidth GPUs at batch 1 (Chen, 2026), so validation must state the regime in which the floor is expected to hold.
3. **A capacity feasibility check is needed.** A 128K-token Llama-3-70B sequence needs about 40 GiB of KV cache in BF16 (Li et al., 2026; Singh, 2026), which exceeds on-chip capacity by orders of magnitude.
4. **Prefill results do not transfer to decode.** The 44% and 24% energy savings in LLMET are prefill figures.
5. **Footprint limits on-chip benefit.** Decode speedups from large on-chip memories (Lee et al., 2025) depend on per-request KV footprint and precision.
6. **A closed-form cross-check exists.** The model should reproduce the crossover context lengths of Singh (2026) in its HBM-only limit before the SRAM tier is added.
7. **Cost parameters need sources.** Calibrated sources include the device models of LLMET, the technology parameters of MemExplorer, and the OpenRAM-based SRAM energy modeling of Atmer et al. (2025).

## 7. Proposed Approach

**Model.** For batch size $B$, context length $C$, $L$ layers, hidden size $D$, $H_{KV}$ key-value heads of dimension $D_h$, weight precision $s_w$ and KV precision $s_{kv}$ (bytes per element), the per-decode-step quantities are: dense FLOPs $2BN_{\text{params}}$; attention FLOPs $4BLDC$; weight traffic $M_w = N_{\text{params}}s_w$; KV footprint $S_{KV} = 2LH_{KV}D_hCBs_{kv}$; and KV traffic $M_{KV} = \rho S_{KV}$, where $\rho \le 1$ is the retained fraction under sparsity. Decode time is bounded by

$$T = \max\left(\frac{\text{FLOPs}}{P_{\max}},\ \frac{\alpha M_{KV}}{BW_{\text{SRAM}}} + \frac{M_w + (1-\alpha)M_{KV}}{BW_{\text{HBM}}}\right),\qquad \alpha = \min\left(1, \frac{C_{\text{SRAM}}}{S_{KV}}\right),$$

with $\alpha$ computed from footprint and treating KV accesses as uniform over the cache, the SRAM capacity available to the KV cache net of activations and resident weights, an alternative bound with concurrent tiers reported alongside the serialized one, an efficiency factor calibrated to measured data, and a capacity feasibility check.

**Cost model.** Area and energy are assigned to SRAM capacity, HBM interface and transfers, compute, and dequantization at reduced KV precision. Candidate values are about 0.20 mm² per MB of SRAM, about 12 mm² per HBM3 stack, and per-byte energies of about 15 pJ (SRAM) and 65 pJ (HBM). These are assumed values to be replaced or bounded with the sources in Section 6, and results will be reported with their sensitivity. The primary metric is throughput per unit of area and power, with a marginal-efficiency form (change in performance per change in area and energy) for comparing single interventions.

The formulation assumes dense weights; mixture-of-experts models would require activated-parameter traffic.

**Design space.** Context 2K to 256K tokens; batch 1, 4, 16, 64; KV precision 16, 8, 4, 2 bits with optional sparsity; SRAM 32 MB to 1 GB; HBM bandwidth 1.5 to 6.0 TB/s. Regime boundaries will be derived from the model and not assumed.

**Plan.**

| Phase | Content | Deliverable |
|---|---|---|
| 1 | Workload and system specification: model configurations, ranges, KV formats, baseline accelerator, scope of each metric, sourced cost parameters | Specification |
| 2 | Decode and two-level roofline module with unit tests; cost module | Parameterized model |
| 3 | Sweep engine with Pareto-front extraction; roofline, intensity, Pareto, and crossover plots | Results and recommended configuration for two to three context regimes |
| 4 | Validation against published measurements (Recasens et al., 2026; Hong et al., 2024; Chen, 2026) and Singh (2026); sensitivity analysis | Validated model and final report |

## 8. Limitations

This review is not exhaustive. Coverage of architecture-conference proceedings (for example ISCA, MICRO, HPCA, and ASPLOS) may be incomplete, so the statements of absence in Section 5 apply to the papers examined and could be affected by work not covered. For some papers the assessment rests on the abstract and the reported results. Several 2026 papers are preprints that have not been peer reviewed.

## References

- Agrawal, A., et al. (2024). Vidur: A Large-Scale Simulation Framework for LLM Inference. *MLSys*. arXiv:2405.05465.
- Atmer, H., et al. (2025). Prefill vs. Decode Bottlenecks: SRAM-Frequency Tradeoffs and the Memory-Bandwidth Ceiling. *arXiv preprint*. arXiv:2512.22066.
- Bambhaniya, A., et al. (2024). Demystifying AI Platform Design for Distributed Inference of Next-Generation LLM models (GenZ). *arXiv preprint*. arXiv:2406.01698.
- Bi, Z., et al. (2026). RooflineBench: A Benchmarking Framework for On-Device LLMs via Roofline Analysis. *arXiv preprint*. arXiv:2602.11506.
- Chen, P., and Yang, X. (2025). Titanus: Enabling KV Cache Pruning and Quantization On-the-Fly for LLM Acceleration. *GLSVLSI*. arXiv:2505.17787. DOI 10.1145/3716368.3735145.
- Chen, J. (2026). Memory-Bound but Not Bandwidth-Limited: The Physical AI Inference Gap in Batch-1 LLM Decode. *arXiv preprint*. arXiv:2605.30571.
- Erdil, E. (2025). Inference Economics of Language Models. *arXiv preprint*. arXiv:2506.04645.
- Fan, W., et al. (2026). Salca: A Sparsity-Aware Hardware Accelerator for Efficient Long-Context Attention Decoding. *arXiv preprint*. arXiv:2604.24820.
- Fang, C., et al. (2026). HiKV: Hierarchical Importance-Aware KV Cache with Hardware Acceleration for LLM Decoding. *IEEE Transactions on Circuits and Systems I (vol. 73, no. 10, October 2026)*. arXiv:2607.22389.
- Gholami, A., et al. (2024). AI and Memory Wall. *arXiv preprint*. arXiv:2403.14123.
- Hong, K., et al. (2024). FlashDecoding++: Faster Large Language Model Inference on GPUs. *MLSys*. arXiv:2311.01282.
- Hosseini, S. M. T., et al. (2026). InnerQ: Hardware-Aware Tuning-Free Quantization of KV Cache for Large Language Models. *arXiv preprint*. arXiv:2602.23200.
- Kwon, W., et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. *SOSP*. arXiv:2309.06180.
- Kwon, H., et al. (2024). PIMphony: Overcoming Bandwidth and Capacity Inefficiency in PIM-based Long-Context LLM Inference System. *arXiv preprint*. arXiv:2412.20166.
- Lee, M., et al. (2025). Architecting Long-Context LLM Acceleration with Packing-Prefetch Scheduler and Ultra-Large Capacity On-Chip Memories. *arXiv (submitted to IEEE Micro special issue)*. arXiv:2508.08457.
- Lee, M., et al. (2026). LLMET: Enabling Cross-Layer Evaluation of Emerging M3D Memories for Energy-Efficient LLM Serving. *arXiv preprint*. arXiv:2607.26491.
- Li, J., et al. (2026). From Tensor Buffer to Distributed Memory Hierarchy: A Survey of KV Cache Management for LLM Serving. *arXiv preprint*. arXiv:2607.02574.
- Liang, Y., et al. (2025). AccLLM: Accelerating Long-Context LLM Inference Via Algorithm-Hardware Co-Design. *arXiv preprint*. arXiv:2505.03745.
- Liu, Z., et al. (2024). KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. *ICML*. arXiv:2402.02750.
- Mamo, O., et al. (2026). Comparative Characterization of KV Cache Management Strategies for LLM Inference. *arXiv preprint*. arXiv:2604.05012.
- Patel, S., and Singh, R. (2026). AI Hardware Accelerators for Large Language Models: Architectures and the Memory Wall. *arXiv preprint*. arXiv:2608.28048.
- Pope, R., et al. (2023). Efficiently Scaling Transformer Inference. *MLSys*. arXiv:2211.05102.
- Recasens, P. G., et al. (2026). SLIM: Saturation-Aware Lightweight Performance Modeling for LLM Serving. *arXiv preprint*. arXiv:2607.29575.
- Sharma, A. (2025). AI Accelerators for Large Language Model Inference: Architecture Analysis and Scaling Strategies. *arXiv preprint*. arXiv:2506.00008.
- Singh, T. (2026). The KV Cache Is the New Memory Wall. *arXiv preprint*. arXiv:2609.30854.
- Sun, H., et al. (2025). ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference. *ICML*. arXiv:2410.21465.
- Tang, J., et al. (2024). Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference. *ICML*. arXiv:2406.10774.
- Wu, H., et al. (2025). Combating the Memory Walls: Optimization Pathways for Long-Context Agentic LLM Inference (PLENA). *arXiv preprint*. arXiv:2509.09505.
- Wu, H., et al. (2026). MemExplorer: Navigating the Heterogeneous Memory Design Space for Agentic Inference NPUs. *arXiv preprint*. arXiv:2604.16007.
- Xia, H., et al. (2025). Kitty: Accurate and Efficient 2-bit KV Cache Quantization with Dynamic Channel-wise Precision Boost. *arXiv (MLSys 2026 poster)*. arXiv:2511.18643.
- Xiao, C., et al. (2026). OasisKV: Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching. *arXiv preprint*. arXiv:2608.08097.
- Yang, Z., et al. (2026). RoofLang: Enabling AI-Driven Architecting of LLM Inference Systems. *arXiv preprint*. arXiv:2609.12551.
- Yao, D., et al. (2025). VecInfer: Efficient LLM Inference with Low-Bit KV Cache via Outlier-Suppressed Vector Quantization. *arXiv preprint*. arXiv:2510.06175.
- Yuan, Z., et al. (2024). LLM Inference Unveiled: Survey and Roofline Model Insights. *arXiv preprint*. arXiv:2402.16363.
- Yüzügüler, A. C., et al. (2025). PRESERVE: Prefetching Model Weights and KV-Cache in Distributed LLM Serving. *arXiv preprint*. arXiv:2501.08192.
- Zhang, Z., et al. (2023). H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. *NeurIPS*. arXiv:2306.14048.
- Zhang, H., et al. (2024). LLMCompass: Enabling Efficient Hardware Design for Large Language Model Inference. *ISCA*. arXiv:2312.03134. DOI 10.1109/ISCA59077.2024.00082.
- Zheng, J., et al. (2026). Interface-Aware KV Cache Quantization for Dense On-Chip NVM in Long-Context LLM Decoding. *arXiv preprint*. arXiv:2609.05764.
- Zhu, J., et al. (2024). Theseus: Exploring Efficient Wafer-Scale Chip Design for Large Language Models. *arXiv preprint*. arXiv:2407.02079.
