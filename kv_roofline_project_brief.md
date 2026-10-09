# Roofline-Guided Design-Space Exploration for KV-Cache-Bound Long-Context LLM Inference

## 1. Problem Statement

Large language models (LLMs) generate text one token at a time during autoregressive decoding. At every step, the model uses a **key-value (KV) cache** to retain attention keys and values computed for previously processed tokens.

As context length grows, the KV cache can become large. Accessing this cache from high-bandwidth memory (HBM) consumes memory bandwidth and can limit token-generation speed, even when the processor has unused computational capacity.

This project investigates how the memory hierarchy should be designed or configured to improve long-context LLM inference.

**Central research question:**

> For different context lengths and batch sizes, which memory-system interventions provide the greatest inference-performance benefit under area and energy constraints?

The interventions initially under consideration are:

- **Larger on-chip SRAM/cache:** retain more useful KV-cache data close to the compute units.
- **Higher HBM bandwidth:** transfer KV-cache data from off-chip memory faster.
- **KV-cache compression or quantization:** represent cached keys and values with fewer bits, reducing storage and potentially memory traffic.

The project uses a roofline-guided approach to understand when each intervention is useful. Whether these are the right variables to study, and whether existing work has already answered the central question, must be established through the literature review.

## 2. Project Objectives

### Objective 1: Understand existing research

Review analytical performance models, KV-cache optimization methods, inference systems, memory architectures, and hardware design-space exploration. Determine what has already been demonstrated and what assumptions existing approaches make.

### Objective 2: Develop a performance model

Build a parameterized roofline or analytical model that relates context length, batch size, KV-cache representation, compute capability, memory bandwidth, and memory traffic to inference performance.

### Objective 3: Explore hardware and memory-system designs

Vary SRAM capacity, HBM bandwidth, and KV-cache precision or compression. Compare their effects across workload regimes and account for hardware costs where reliable estimates are available.

### Objective 4: Produce evidence-based design recommendations

Identify which configurations are promising for short, medium, and long contexts, and for different batch sizes. Explain the trade-offs, assumptions, and limitations behind the recommendations.

These are project objectives, not confirmed research contributions. The literature review may show that some parts already exist or that the project needs to be narrowed or reframed.

## 3. Technical Foundation

The roofline model relates attainable performance to arithmetic intensity:

\[
P = \min(P_{\max}, BW_{\mathrm{eff}} \cdot AI)
\]

where:

- \(P\) is attainable computational performance.
- \(P_{\max}\) is the compute-performance ceiling.
- \(BW_{\mathrm{eff}}\) is effective memory bandwidth.
- \(AI\) is arithmetic intensity, measured as operations per byte transferred.

The ridge point is

\[
AI^* = \frac{P_{\max}}{BW_{\mathrm{eff}}}.
\]

Below the ridge point, performance is limited by memory bandwidth in the idealized model. Above it, compute throughput becomes the limiting factor.

For this project, the important question is how KV-cache accesses affect the memory traffic and effective arithmetic intensity of decoding, and how hardware or representation changes alter attainable performance.

A first-order estimate of KV-cache capacity is

\[
S_{\mathrm{KV}} \approx 2L H_{\mathrm{KV}} D_h C B s
\]

where:

- \(L\) is the number of layers.
- \(H_{\mathrm{KV}}\) is the number of KV heads.
- \(D_h\) is the head dimension.
- \(C\) is context length.
- \(B\) is batch size.
- \(s\) is bytes per stored element.

This is a starting point, not a complete latency model. Actual decoding performance also depends on attention implementation, cache reuse, memory traffic, batching, kernel efficiency, quantization overhead, and other architectural details.

## 4. End-to-End Project Plan

### Phase 1: Systematic Literature Review

Establish what is already known before committing to a novel architecture.

Tasks:

- Find relevant papers on roofline models, LLM decoding, KV-cache optimization, memory hierarchies, accelerator architectures, and hardware design-space exploration.
- Record each paper's methods, hardware assumptions, workloads, metrics, findings, and limitations.
- Compare the closest existing approaches.
- Identify candidate research gaps and verify them against primary sources.

**Deliverables:**

- Search protocol and search log.
- Deduplicated paper database and bibliography.
- Literature extraction matrix.
- Taxonomy of existing approaches.
- Evidence-backed research-gap analysis.

### Phase 2: Define the Workload and System Assumptions

Specify exactly what the model represents.

Tasks:

- Choose representative decoder-only LLM configurations.
- Define context-length and batch-size ranges.
- Specify the KV-cache formats and precision options to evaluate.
- Select a baseline hardware platform or abstract accelerator.
- Establish what is included in latency, memory traffic, area, and energy estimates.

**Deliverable:** A documented baseline system and workload specification.

### Phase 3: Construct the Analytical Model

Develop a parameterized model of decode performance.

Tasks:

- Estimate computation per generated token.
- Estimate KV-cache storage and bytes transferred.
- Calculate arithmetic intensity and roofline bounds.
- Account for relevant bandwidth ceilings and memory-hierarchy effects.
- Validate the model against published measurements or available benchmarks.

**Deliverable:** A reproducible model or tool that predicts performance under clearly stated assumptions.

### Phase 4: Run Design-Space Exploration

Systematically vary the hardware and KV-cache design parameters.

Tasks:

- Sweep SRAM/cache capacity.
- Sweep HBM bandwidth.
- Sweep KV-cache precision or compression.
- Repeat across context lengths and batch sizes.
- Measure predicted throughput, latency, memory traffic, and, where supportable, area and energy.
- Compare individual interventions against combinations of interventions.

**Deliverables:**

- Performance curves and comparison tables.
- Sensitivity analyses and design-space plots.
- Comparisons against the baseline design.
- Results across relevant workload regimes.

### Phase 5: Validate and Investigate Limitations

Test whether the model's conclusions hold beyond its simplest assumptions.

Tasks:

- Compare predictions with published results or measured baselines.
- Examine quantization overhead, cache hit rates, memory-transfer behavior, and bandwidth utilization where relevant.
- Perform sensitivity analysis on uncertain parameters.
- Distinguish idealized upper bounds from realistic performance estimates.

**Deliverable:** Validation results and a clear account of model accuracy and limitations.

### Phase 6: Synthesize Findings and Make Recommendations

Identify where each intervention is useful, where its benefit saturates, and which combinations offer the best trade-off.

Tasks:

- Characterize workload regimes.
- Identify crossover points between candidate designs.
- Explain the effects of area and energy constraints.
- Separate evidence-supported conclusions from results that depend on modeling assumptions.
- Decide whether a new architecture or a more detailed simulator is justified.

**Deliverables:** Final report, reproducible artifacts, design recommendations, and a defensible project contribution.

The ordering is deliberate: **review first, define the gap second, model third, and explore designs after that.** Do not commit to a custom accelerator or a particular simulator before the review establishes what is needed.

## 5. Expected Final Deliverables

| Deliverable | Expected contents |
|---|---|
| Literature review | Relevant research, taxonomy of approaches, comparisons, and evidence-backed research gap |
| Baseline specification | Workload configurations, hardware assumptions, parameter ranges, and evaluation metrics |
| Analytical model/tool | Parameterized roofline model with documented equations and assumptions |
| Design-space exploration | Experiments varying memory-system and KV-cache parameters |
| Evaluation | Performance, latency, memory traffic, and area/energy analysis where data permits |
| Validation | Comparison against published measurements, benchmarks, or other defensible references |
| Final report | Methodology, results, limitations, conclusions, and recommended configurations |
| Reproducibility package | Source code, configurations, scripts, data provenance, and reproduction instructions |

A custom accelerator or cycle-level simulation is a possible extension, not an automatic requirement. Whether it is necessary depends on the literature review and on how accurately the selected model must represent real hardware.

## 6. Criteria for Project Success

The project should ultimately answer three questions with evidence.

### 1. What limits long-context decoding?

Quantify the relevant compute, memory-capacity, and memory-bandwidth constraints under the chosen workloads.

### 2. Which intervention helps, and under what conditions?

Compare SRAM capacity, HBM bandwidth, and KV-cache compression across workload regimes rather than assuming one is universally best.

### 3. What does the analysis establish beyond existing work?

Demonstrate a genuine contribution, such as a validated model, a useful comparative study, a newly identified crossover condition, or a justified architecture proposal, if the literature review confirms that contribution is needed.

The final contribution does not have to be a new chip design. A rigorous, validated analytical tool and a carefully controlled design-space study may be sufficient, depending on the course requirements.

## 7. Scope and Important Caveats

- The initial focus is autoregressive decoding for long-context, decoder-only LLMs. Prefill should be considered where necessary to distinguish it from decode.
- The literature review must not assume that the proposed design-space comparison is novel.
- A simple roofline model may not fully predict real decode latency. Memory hierarchy, kernel efficiency, cache reuse, quantization overhead, and other effects may need to be represented.
- Reduced KV-cache storage does not automatically translate into proportional speedups.
- One intervention may not be best for every context length or batch size.
- Area and energy comparisons should only be made when their scope and estimation methods are sufficiently clear.
- Published hardware specifications can support baseline modeling, but assumptions and differences between measured, simulated, and analytically estimated results must be documented.
- The official course rubric takes precedence if it specifies additional milestones, implementation requirements, simulation tools, or presentation formats.

## 8. Immediate Next Steps

1. Create a repository for the project and its research records.
2. Write and commit a literature-review protocol before full screening.
3. Run a pilot search and refine the inclusion/exclusion criteria.
4. Conduct the full search, deduplication, screening, and citation chaining.
5. Build the literature matrix and compare the closest existing work.
6. Write an evidence-backed gap assessment.
7. Choose the appropriate modeling depth and tools based on the identified gap.
8. Implement the model, validate it, and conduct the design-space exploration.
9. Produce the final report and reproducibility package.

**Guiding principle:** Do not start by assuming the project needs a new accelerator. Start by establishing what existing work already answers, identify a defensible remaining question, and then build only the model or simulation needed to answer it.
