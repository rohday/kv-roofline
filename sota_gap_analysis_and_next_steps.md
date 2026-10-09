# State-of-the-Art (SOTA) Gap Analysis and Implementation Roadmap

**Project:** Roofline-Guided Design-Space Exploration for KV-Cache-Bound Long-Context LLM Inference  
**Document Version:** 1.0  
**Date:** October 2026  

---

## 1. Executive Summary

As Large Language Model (LLM) context lengths scale to tens and hundreds of thousands of tokens (32k, 64k, 128k+), autoregressive decoding shifts from being compute-bound to strictly **KV-cache-bandwidth-bound**. For every newly generated token, the model must reload the entire history of Key-Value (KV) cache tensors from memory, while performing only minimal floating-point operations.

While modern literature has acknowledged this bottleneck, existing solutions remain siloed between algorithmic compression methods and hardware memory-hierarchy simulations. 

This document synthesizes the State-of-the-Art (SOTA) across 8 foundational and recent papers (including publications up to 2026), exposes the critical blind spots in current research, defines the unique research contribution of this project, and provides an actionable, phased execution roadmap.

---

## 2. Taxonomy of State-of-the-Art (SOTA)

The literature surveyed can be categorized into three distinct research vectors:

```
                            SOTA Research Landscape
                                       |
    +----------------------------------+----------------------------------+
    |                                  |                                  |
[Category A]                      [Category B]                      [Category C]
Analytical Roofline Models      Hardware Memory & DSE            Algorithmic & Kernel
  & Serving Profilers                 Simulators                     Optimizations
- LLM-Viewer (Yuan et al. 2024) - LLMET (Lee et al. 2026)         - KIVI (Liu et al. 2024)
- SLIM (Recasens et al. 2026)   - MemExplorer (Wu et al. 2026)    - Quest (Tang et al. 2024)
- Inference Economics (Erdil)                                     - FlashDecoding++ (2024)
```

### Category A: Analytical Roofline Models & Serving Profilers
* **LLM Inference Unveiled / LLM-Viewer (Yuan et al., 2024):** Pioneered the layer-by-layer roofline analysis for LLMs, categorizing prefill vs. decode bottlenecks on commodity GPUs (e.g., A6000, A100).
* **SLIM (Recasens et al., 2026):** Formulates semi-analytical models demonstrating that the arithmetic intensity of attention kernels remains constant as context length grows, driving off-chip DRAM bandwidth saturation and causing throughput plateaus.
* **Inference Economics of Language Models (Erdil, 2025):** Derives macro-level economic Pareto frontiers (cost-per-token vs. serial generation latency) under cluster-level interconnect and DRAM bandwidth constraints.

### Category B: Hardware Memory & DSE Simulators
* **LLMET (Lee et al., 2026):** Explores monolithic 3D (M3D) back-end-of-line (BEOL) SRAM scaling (40 MB to 1–4 GB), demonstrating 24% to 44% energy reductions by keeping data on-chip instead of accessing HBM.
* **MemExplorer (Wu et al., 2026):** Synthesizes heterogeneous memory architectures (SRAM, HBM, LPDDR, GDDR, Flash) for agentic LLM workloads across separate prefill and decode NPUs.

### Category C: Algorithmic & Kernel-Level KV-Cache Optimizations
* **KIVI (Liu et al., ICML 2024):** Introduces tuning-free asymmetric 2-bit KV-cache quantization (per-channel Key, per-token Value), achieving $2.6\times$ footprint reduction and up to $3.47\times$ throughput speedup on GPUs.
* **Quest (Tang et al., ICML 2024):** Proposes query-aware dynamic page sparsity, estimating token criticality to fetch only Top-$K$ KV pages, speeding up long-context attention by up to $7\times$ and end-to-end decode by $2.23\times$.
* **FlashDecoding++ (Hong et al., MLSys 2024):** Overcomes single-batch GPU underutilization by parallelizing across the KV sequence length and eliminating softmax synchronization.

---

## 3. Critical Gaps in SOTA

A rigorous analysis of the surveyed works reveals four major research gaps:

### Gap 1: Flat (Single-Tier) vs. Hierarchical Memory Modeling
* **The SOTA Limitation:** Mainstream analytical tools (such as *LLM-Viewer* and *SLIM*) employ a **flat, single-tier roofline model** based entirely on off-chip DRAM/HBM bandwidth ($BW_{\text{HBM}}$):
  $$P = \min(P_{\max}, BW_{\text{HBM}} \cdot AI)$$
* **The Reality:** Real accelerator silicon includes a multi-level cache hierarchy (L1/L2 SRAM, 40–128 MB on modern GPUs, and up to hundreds of MBs in custom NPUs). When on-chip SRAM capacity increases, a significant portion of active KV tensors can be retained on-chip. SRAM provides $5\times - 10\times$ higher bandwidth and consumes $4\times - 8\times$ lower energy per bit than HBM.
* **The Consequence:** Flat roofline models systematically mispredict decode throughput and cannot guide cache sizing decisions.

### Gap 2: Disconnection Between Algorithmic Compression and Hardware Silicon Costs
* **The SOTA Limitation:** Algorithmic compression techniques (*KIVI*, *Quest*) evaluate memory savings purely from a software or CUDA-kernel perspective. They report speedups on existing fixed hardware (e.g., NVIDIA A100/H100).
* **The Reality:** In hardware architecture design, memory capacity and bandwidth are traded against silicon area and thermal design power (TDP). No prior work answers:
  * *Does 2-bit/4-bit KV quantization make large on-chip SRAM redundant?*
  * *At what context length does the dequantization/reconstruction compute overhead become a bottleneck on resource-constrained NPUs?*
* **The Consequence:** Hardware architects lack a quantitative co-design model that treats quantization precision ($s_{kv}$) as an architectural parameter on equal footing with physical SRAM size ($C_{\text{SRAM}}$) and HBM stacks.

### Gap 3: Absence of Area- and Energy-Normalized Optimization Metrics
* **The SOTA Limitation:** Hardware DSE works like *LLMET* and *MemExplorer* focus heavily on either the prefill phase or weight residency (e.g., fitting 1B–7B model weights into large SRAM caches to eliminate DRAM reads). 
* **The Reality:** For 70B+ models or long-context workloads (32k–128k+), the KV cache alone dwarfs the on-chip cache capacity. Simply "increasing SRAM" incurs huge die area penalties ($\approx 0.18 - 0.22\ \text{mm}^2/\text{MB}$ in advanced FinFET nodes). 
* **The Consequence:** Existing work fails to evaluate the marginal efficiency of interventions:
  $$\eta_{\text{DSE}} = \frac{\Delta \text{Arithmetic Intensity}}{\Delta \text{Silicon Area} \times \Delta \text{Energy per Token}}$$

### Gap 4: Lack of Regime-Specific Architectural Design Rules
* **The SOTA Limitation:** Most studies evaluate isolated scenarios (e.g., fixed context length of 2k or 16k) and report one-off performance numbers.
* **The Reality:** The dominant performance limiter changes qualitatively across context regimes:
  1. *Short Context ($\le 8\text{k}$):* Weight bandwidth dominates.
  2. *Medium Context ($8\text{k} - 64\text{k}$):* KV cache traffic matches and overtakes weight traffic.
  3. *Ultra-Long Context ($\ge 128\text{k}$):* KV cache traffic overwhelms the memory bus, and $AI$ collapses to a constant floor ($\approx 1 - 8\ \text{FLOP/Byte}$).
* **The Consequence:** Designers have no unified decision matrix or crossover boundary maps indicating which intervention is optimal for a given target context regime.

---

## 4. The Project's Strategic Contribution

To beat and extend the state-of-the-art, this project develops a **Hierarchical KV-Cache Roofline and Hardware-Software Co-Design Framework** that directly closes these gaps:

```
+-------------------------------------------------------------------------------+
|                        OUR PROPOSED UNIFIED FRAMEWORK                         |
+-------------------------------------------------------------------------------+
|  1. Hierarchical Roofline     | Models both On-Chip SRAM (Bandwidth &         |
|                               | Capacity) and Off-Chip HBM tiers              |
|  2. Joint Hardware-Software   | Co-explores SRAM (MB), HBM (TB/s), and        |
|     Design Space              | Quantization/Sparsity (FP16, INT8, INT4, 2-bit)|
|  3. Normalized Cost Functions | Evaluates improvements per unit silicon area  |
|                               | (mm²) and energy-per-token (pJ/token)         |
|  4. Crossover & Regime Maps   | Produces rigorous design rules for Short,     |
|                               | Medium, and Ultra-Long context regimes        |
+-------------------------------------------------------------------------------+
```

---

## 5. Detailed Step-by-Step Implementation Roadmap

The project execution is organized into five sequential phases:

```mermaid
flowchart TD
    P1["Phase 1: Core Analytical Modeling Engine<br/>(FLOPs, Bytes, Hierarchical Roofline)"]
    P2["Phase 2: Hardware Cost & Energy Formulation<br/>(SRAM Area/Energy, HBM PHY, Dequant Overhead)"]
    P3["Phase 3: Automated Design-Space Exploration (DSE)<br/>(Parameter Sweeps over Context, SRAM, HBM, Precision)"]
    P4["Phase 4: Pareto Optimization & Regime Characterization<br/>(Crossover Maps: Short, Med, Ultra-Long Contexts)"]
    P5["Phase 5: Validation, Reporting & Artifact Packaging<br/>(Cross-check with SLIM/FlashDecoding++, Final Report)"]

    P1 --> P2 --> P3 --> P4 --> P5
```

---

### Phase 1: Analytical Modeling Engine Core
**Goal:** Build the mathematical foundation that computes exact operations, memory traffic, and multi-tier bandwidth bounds.

* **Key Tasks:**
  1. Create a modular Python package: `src/core/model_params.py` containing exact Transformer configurations (LLaMA-3-8B, LLaMA-3-70B, Mistral-7B).
  2. Implement `src/core/analytical_decode.py`:
     - Compute dense FLOPs: $\text{FLOPs}_{\text{dense}} = 2 B N_{\text{params}}$
     - Compute attention FLOPs: $\text{FLOPs}_{\text{attn}} = 4 B L D C$
     - Compute weight traffic: $M_{\text{weights}} = N_{\text{params}} s_w$
     - Compute KV-cache traffic: $M_{\text{KV}} = 2 L H_{KV} D_h C B s_{kv}$
  3. Implement `src/core/hierarchical_roofline.py`:
     - Calculate SRAM hit fraction $\alpha_{\text{SRAM}} = \min(1.0, C_{\text{SRAM}} / S_{\text{KV}})$.
     - Evaluate two-level ceiling:
       $$T_{\text{decode}} = \max\left( \frac{\text{FLOPs}_{\text{dec}}}{P_{\max}},\ \frac{\alpha_{\text{SRAM}} M_{\text{KV}}}{BW_{\text{SRAM}}} + \frac{M_{\text{weights}} + (1 - \alpha_{\text{SRAM}}) M_{\text{KV}}}{BW_{\text{HBM}}} \right)$$

* **Deliverable:** Unit-tested analytical module outputting FLOPs, memory traffic, arithmetic intensity, and token execution latency.

---

### Phase 2: Hardware Cost and Energy Engine
**Goal:** Quantify the physical cost (area and power/energy) of each intervention to enable fair comparisons.

* **Key Tasks:**
  1. Implement `src/cost/area_model.py`:
     - Model SRAM area density in 5nm/4nm FinFET: $\rho_{\text{SRAM}} \approx 0.20\ \text{mm}^2/\text{MB}$.
     - Model HBM3 PHY / Controller area: $\approx 12\ \text{mm}^2$ per stack (plus interposer overhead).
  2. Implement `src/cost/energy_model.py`:
     - Model compute MAC energy: $e_{\text{compute}} \approx 0.4\ \text{pJ/FLOP}$.
     - Model SRAM read/write energy: $e_{\text{SRAM}} \approx 15\ \text{pJ/Byte}$.
     - Model HBM transfer energy: $e_{\text{HBM}} \approx 65\ \text{pJ/Byte}$.
     - Model dequantization energy overhead for INT8, INT4, and INT2.
  3. Formulate the composite efficiency metric:
     $$\text{Score}_{\text{eff}} = \frac{\text{Throughput (Tokens/s)}}{\text{Total Silicon Area } (\text{mm}^2) \times \text{Power } (\text{W})}$$

* **Deliverable:** Cost evaluation module providing area ($\text{mm}^2$) and energy per token ($\text{mJ/token}$) for any candidate accelerator configuration.

---

### Phase 3: Automated Design-Space Exploration (DSE) Engine
**Goal:** Systematically explore combinations of memory-hierarchy parameters across workload regimes.

* **Key Tasks:**
  1. Build `src/dse/sweep_engine.py` to sweep the design space:
     * **Context Length ($C$):** $2\text{k}, 4\text{k}, 8\text{k}, 16\text{k}, 32\text{k}, 64\text{k}, 128\text{k}, 256\text{k}$
     * **Batch Size ($B$):** $1, 4, 16, 64$
     * **KV Cache Precision ($s_{kv}$):** FP16 (16-bit), INT8 (8-bit), INT4 (4-bit), KIVI-style (2-bit)
     * **On-Chip SRAM Capacity ($C_{\text{SRAM}}$):** $32\text{ MB}, 64\text{ MB}, 128\text{ MB}, 256\text{ MB}, 512\text{ MB}, 1\text{ GB}$
     * **Off-Chip HBM Bandwidth ($BW_{\text{HBM}}$):** $1.5\text{ TB/s}, 2.5\text{ TB/s}, 3.35\text{ TB/s (H100)}, 4.8\text{ TB/s (B200)}, 6.0\text{ TB/s}$
  2. Implement Pareto frontier extraction filtering out dominated configurations.

* **Deliverable:** DSE engine producing comprehensive CSV/JSON result databases.

---

### Phase 4: Regime Analysis & Visualization
**Goal:** Synthesize empirical data into actionable design recommendations.

* **Key Tasks:**
  1. Generate visualizations:
     - Multi-level Roofline curves with operating points plotted per context length.
     - Arithmetic Intensity vs. Context Length curves under each intervention.
     - 2D Pareto Frontiers: Performance vs. Area and Performance vs. Energy.
     - Crossover heatmaps identifying the winning intervention in each region.
  2. Establish concrete regime recommendations:
     - **Regime 1 (Short Context, $\le 8\text{k}$):** Identify the crossover point where batch size and HBM bandwidth dominate.
     - **Regime 2 (Medium Context, $8\text{k} - 64\text{k}$):** Quantify the superiority of INT8/INT4 quantization as a zero-area intervention.
     - **Regime 3 (Ultra-Long Context, $\ge 128\text{k}$):** Assess why SRAM alone is insufficient and evaluate combinations of high HBM bandwidth and aggressive 2-bit/sparse compression.

* **Deliverable:** Publication-grade plots and regime recommendation summary tables.

---

### Phase 5: Validation, Final Report & Artifact Packaging
**Goal:** Ensure scientific credibility, reproducibility, and compliance with the project brief.

* **Key Tasks:**
  1. **Validation:** Cross-check model predictions against measured decode latency data from *SLIM* and *FlashDecoding++*.
  2. **Sensitivity Analysis:** Test model robustness against variations in SRAM area estimates and dequantization overhead.
  3. **Final Report:** Author the final project report documenting methodology, literature grounding, experimental results, and architectural guidelines.
  4. **Reproducibility Package:** Package codebase with clean CLI, automated tests, and reproducible figure generation scripts.

* **Deliverable:** Complete, reproducible repository ready for submission.

---

## 6. Summary Checklist & Milestones

| Milestone | Target Output | Status |
|---|---|---|
| **M1: Lit Review & Mathematical Foundation** | Comprehensive survey matrix & exact analytical formulas | **COMPLETED** |
| **M2: SOTA Gap Analysis & Roadmap** | Defensible research gap & implementation roadmap document | **COMPLETED** |
| **M3: Analytical Model Tool (`roofline_dse`)** | Parameterized Python engine with hierarchical memory & cost models | **NEXT UP** |
| **M4: DSE Experiments & Pareto Frontiers** | Sweep database across $(C, B, s_{kv}, C_{\text{SRAM}}, BW_{\text{HBM}})$ | *Scheduled* |
| **M5: Final Report & Recommendations** | Comprehensive technical report and regime recommendations | *Scheduled* |

