# Phase 3: KV Requirements and Technology Fit

Project context and status: [`MAIN.md`](../MAIN.md). Previous phase: [`phase2-plan.md`](phase2-plan.md), results in Section 4.9 of [`results.md`](../results.md).

Status: **Done** (2026-11-21). Results, verification and the answers to the questions of Section 1 are in Section 4.10 of [`results.md`](../results.md). All scope decisions are listed in Section 10; questions that arose during implementation, and how they were resolved, are in Section 11.

## 1. Purpose

Phases 0 to 2 compared three interventions (larger on-chip SRAM, higher HBM bandwidth, KV compression) for 20 models, with the memory described by two tiers of fixed technology: SRAM on chip and HBM. Larger SRAM won no workload of any model: its ceiling is set by how much of the traffic a small, fast tier can serve (x = S_SRAM / W_r and the bandwidth ratio q), and planar SRAM is too large per byte to raise x.

Phase 3 turns the question around. From the per-class record of Phase 2 it derives what each class of decode data requires from a memory, and then asks which memory technology, in which tier, meets those requirements (`MAIN.md`, Section 2.5). The extension stays anchored to the problem statement:

- SRAM variants and denser on-chip alternatives (3D-stacked SRAM, gain-cell eDRAM, MRAM) generalize "bigger on-chip SRAM";
- HBM generations generalize "HBM bandwidth increase" (already in the model);
- a capacity tier below HBM, for data that is stored but rarely read, is the one new position.

The approach stays analytical: requirements are closed forms of the per-class record; technologies are described by sourced parameter ranges on the seven memory measures; the decode model gains a third tier and a placement of data classes on tiers, and every new expression is checked against the model, as in Phases 1 and 2. Measured KV error tolerance and attention statistics remain Phase 4.

Phase 3 should answer the following questions with formulas and confirming numbers:

1. **Requirements.** For each data class (dense weights, active experts, inactive experts, global KV, windowed KV, MLA latent, recurrent state), what bandwidth, capacity, write rate, access granularity, data lifetime and error tolerance does decode need, as a function of model, context, batch and a speed target?
2. **Writes and endurance.** Which classes are write-heavy, and how many writes per cell over the device lifetime do they imply? Which technologies survive them?
3. **Retention.** How long must each class be held, and where does a technology's retention (eDRAM refresh, relaxed-retention MRAM, flash) fall short or cost refresh energy?
4. **On-chip tier.** How much hot KV can each on-chip technology hold per mm², at which bandwidth and energy? Is there a technology and size for which on-chip KV wins a workload, and what attention concentration does it need?
5. **Capacity tier.** Can cold KV (pages a sparse read does not select, tokens outside a window) and inactive experts live below HBM without slowing decode? What bandwidth must the capacity tier provide, and how far does it move the capacity wall C₂?
6. **Granularity and latency.** Do page-granularity reads reach peak bandwidth in each technology, and at which page size and concurrency?
7. **Energy.** How does energy per token change with the placement of each class, including write, refresh and leakage energy?
8. **Errors.** What ECC overhead does each technology need, and how does the requirement depend on the KV error tolerance (measured in Phase 4)?
9. **Regimes.** In each regime (weight-traffic-bound, KV-traffic-bound, capacity-bound), which technology fits which tier, and does the answer change the winners of Phases 1 and 2?
10. **Evidence frontier.** Which conclusions rest on values without measured support (emerging technologies, sparse-read accuracy, attention concentration)?

## 2. Data classes and requirements

### 2.1 Classes

The classes are those of the Phase 2 per-class record (`kvroofline/workload/analytical_decode.py`): dense and shared weights, active experts, inactive experts, KV of global attention layers, KV of windowed layers, the MLA latent and recurrent state. Phase 2 fills bytes read, bytes written and footprint per step; Phase 3 fills access granularity and data lifetime, and adds hot and cold parts of the KV classes when a placement splits them (Section 4).

### 2.2 Requirements

For a speed target T (tokens per second per request) and τ accepted tokens per step (1 without speculative decoding), the step rate is T/τ. Per class c:

| Requirement | Expression | Note |
|---|---|---|
| Read bandwidth | R_c · T / τ | R_c: bytes read per step (all requests) |
| Capacity | F_c | Footprint |
| Write bandwidth | W_c · T / τ | W_c: bytes written per step: one token per request per attention layer, the whole state of a recurrent layer |
| Access granularity | g_c | Contiguous bytes per access: a KV row of one token, layer and KV head (2 D_h s), a page of P tokens under paged KV or Quest, a latent row ((d_c + d_r) s), a whole recurrent state, a whole weight matrix |
| Data lifetime | λ_c | Weights: the deployment; KV and latent of a request: from its write to the end of the request; windowed KV: C_w steps; recurrent state: one step (overwritten) |
| Writes per cell over the device lifetime | N_w = W_c (T/τ) Y / F_c with uniform wear levelling | Y: device lifetime. For KV this is about Y divided by the request duration; for recurrent state Y times the step rate |
| Error tolerance | Bit-error rate the class tolerates after ECC | Not derivable analytically; a range until Phase 4 measures it |

The write-per-cell expression is the main new result expected: KV is written once and read many times, so its endurance need is set by how often requests turn over, whereas recurrent state is rewritten every step (about 10¹⁰ writes per cell over five years at 50 steps per second), which excludes every non-volatile technology with limited endurance for that class.

### 2.3 Workload inputs

- **Output lengths:** 256, 1K, 4K and 16K tokens as the grid, with the prompt given by the context C. The Azure LLM inference traces are used as a check of the distribution of request durations.
- **Device lifetime:** 5 years; 3 and 7 years as sensitivity.
- **Speed target:** 10, 20, 50 and 100 tokens per second per request, consistent with the optional speed target of the Phase 1 maps.

## 3. Technologies

### 3.1 Selection

| Tier | Technologies | Role |
|---|---|---|
| On-chip (tier 0) | Planar SRAM (high-density cells; the existing values), 3D-stacked SRAM (hybrid-bonded cache die, V-Cache-like), gain-cell eDRAM (silicon and oxide-semiconductor), STT-MRAM and SOT-MRAM | Full designs: hot KV, and the SRAM sensitivity of earlier phases |
| Main (tier 1) | HBM3, HBM3E, HBM4 (existing) | Full designs, as in Phases 1 and 2 |
| Capacity (tier 2) | LPDDR5X (on package, Grace-like), CXL-attached DDR5, high-bandwidth flash (HBF), NAND SSD | Full designs: cold KV and inactive experts |
| Reference only | ReRAM, PCM | Checked against the requirements (endurance, retention, write energy), not evaluated as tier designs |

### 3.2 Parameters

Every technology is described on the seven measures of `MAIN.md` (latency, bandwidth, density, energy per bit, retention, endurance, error rate), with the quantities the model needs for each:

| Measure | Quantity in the model |
|---|---|
| Latency | Read latency (ns) at the access granularity, for Little's law |
| Bandwidth | Peak bandwidth per mm² (on-chip), per stack or package (main and capacity tiers), and the concurrency (channels, banks, queue depth) |
| Density | Bits per mm² (on-chip, with array efficiency) or GB per stack or package |
| Energy per bit | Read and write energy (pJ/bit), static power per GB (leakage, refresh) |
| Retention | Retention time; refresh interval and energy where retention is shorter than the data lifetime |
| Endurance | Write cycles per cell |
| Error rate | Raw bit-error rate and the ECC scheme with its storage and energy overhead |

Each value carries its source, the process node or product generation it refers to, and a low and a high value for the sensitivity analysis, as the cost parameters of Phase 0 do. The values and their sources are collected in a reference document, `docs/phase3-technologies.md`, generated from the parameter file as `phase2-model-configs.md` was. Values are checked against their sources before use, as the accuracy evidence of Phase 2 was.

## 4. Model extension

1. **Granularity and lifetime.** `DataClassRecord.granularity_bytes` and `lifetime_steps` are filled for every class, with the page size of paged KV and Quest as an input.
2. **Requirements.** A function returns the requirements of Section 2.2 for a decode step, a speed target, an output length and a device lifetime.
3. **Three-tier roofline.** Tiers 0 (on-chip), 1 (main) and 2 (capacity), each with a technology and a size. The step time keeps the convention of the two-tier model (memory tiers serialized, compute overlapped): t = max(t_compute, t₀ + t₁ + t₂), with t_i the bytes served by tier i over its effective bandwidth. The capacity check applies per tier. With tier 2 absent and tier 0 planar SRAM, the model is the two-tier model of Phases 0 to 2.
4. **Placement.** A placement assigns each class, or a share of it, to a tier. Placements follow the decisions of `MAIN.md` (Section 7): dense weights stay in main memory; hot KV may go on chip; cold KV and inactive experts may go to the capacity tier. Four placements are evaluated:
   - **baseline:** the uniform SRAM share of Phases 0 to 2;
   - **hot KV on chip:** the recent window and the attention sinks are served from tier 0; as a sensitivity case, the share of attention they receive follows the attention model of Phase 0 with thresholds on α (Section 10);
   - **cold KV offload:** with sparse reads, the pages not selected stay in tier 2 and the selected pages are read from it each step (or from tier 1 when the selection is cached there);
   - **expert offload:** inactive experts stay in tier 2 and the experts a step uses are read from it unless resident in tier 1, with the uniform and Zipf-skewed routing of Phase 2 (the most popular experts resident in tier 1).
5. **Effective bandwidth.** BW_eff = min(BW_peak, N_out · g / L), with N_out the requests in flight, g the access granularity and L the latency (Little's law). Checked against Ramulator2 for the DRAM-based technologies (Section 8).
6. **Energy.** Per tier: read and write energy per bit times the bytes, plus static power (leakage, refresh) times the step time; refresh is charged where retention is shorter than the data lifetime.
7. **Errors.** ECC adds storage and read bytes per technology; the tolerated bit-error rate of each class is an input range (10⁻¹⁵ to 10⁻⁶ per bit), with KV without ECC as a sensitivity case.
8. **Regression.** For the existing placements and technologies every output of Phases 0 to 2 is unchanged (byte-identical, `scripts/regression/`).

## 5. Derivations

### 5.1 Requirements in closed form

Per class and per regime, from the ratios of Phase 2: the read bandwidth of a step at speed target T is (W_r + K + 2S) T / τ, split by class; the write bandwidth is dominated by the recurrent state where there is one (2S per step, read and written) and otherwise by the KV of the new tokens (B b s per step); the writes per cell over Y years are Y T / (τ L_req) for KV (L_req the request length in steps) and Y T / τ for recurrent state.

### 5.2 On-chip tier with denser technologies

The SRAM ceiling of Phase 2, G_max = (1 + ρ_rec + x − x₀(1 − 1/q))/(1 + ρ_rec + x/q) with x = S_on / W_r, applies to any on-chip technology with its own q and density: at a fixed area A, x = d A / W_r with d the density. To be derived: the area at which each technology reaches a gain of 1.2 and 2, and, with hot-KV placement, the gain as a function of the attention concentration (the Phase 0 attention model) instead of the uniform share.

### 5.3 Capacity tier

Offloading cold KV is free while the capacity tier serves its bytes faster than the main tier serves the rest: the condition on the capacity-tier bandwidth is BW₂ ≥ BW₁ · K₂ / (W_r + K₁ + 2S), with K₂ the bytes read from tier 2 per step. With sparse reads K₂ is the selected share of the cold pages. The capacity wall moves from C₂ (main memory only) to the context at which the main tier holds only the hot share. To be derived: the required BW₂ per regime and the new wall, and the same for expert offload, where the bytes read from tier 2 are the experts used by the batch and not resident in tier 1.

### 5.4 Effective bandwidth

From Little's law, peak bandwidth needs N_out ≥ BW_peak L / g requests in flight. To be derived per technology: the smallest page size that reaches 90% of peak at its concurrency.

### 5.5 Endurance and retention conditions

A technology fits a class if its endurance is at least N_w (Section 2.2) and its retention at least the data lifetime λ_c, or if refresh at the retention interval costs less than a stated share of the step energy. To be tabulated per class and technology.

## 6. Sources

- **Technology values:** published device and circuit papers (ISSCC, VLSI, IEDM), JEDEC standards and product datasheets, and surveys; each value with its node or generation and its range (Section 3.2).
- **Request trace:** the Azure LLM inference traces (prompt and output token counts per request).
- **Attention concentration:** the analytical attention model of Phase 0 (thresholds on α), for the sensitivity case of the hot-KV placement; measured in Phase 4.
- **Simulator:** Ramulator2, for the effective-bandwidth check of the DRAM-based technologies.

## 7. Sweep and maps

1. **Requirement tables.** Per model, regime and speed target: the requirements of every class.
2. **Fit matrix.** Data class × technology: pass or fail on each measure, with the margin.
3. **Three-tier designs.** On-chip technology and size, main-tier HBM configuration, capacity-tier technology and size, and placement, swept for a reference subset of the Phase 2 models (Llama-3-8B, Llama-3-70B, one MoE model, DeepSeek-V3, one hybrid) to keep the sweep bounded.
4. **Maps.** Regime maps under the constraint sets of Phase 1 with the new design classes (on-chip technology, capacity tier), all rankings, with and without the published accuracy range.
5. **Sensitivity.** Low and high values of each technology parameter, output length, device lifetime and speed target.

## 8. Verification

1. **Regression.** Every output of Phases 0 to 2 is unchanged for the existing placements and technologies.
2. **Limiting cases.**
   - Tier 2 absent and tier 0 planar SRAM: the two-tier model.
   - Infinite concurrency in Little's law: peak bandwidth.
   - A placement with every class in tier 1: the single-tier roofline.
   - An on-chip technology with the SRAM values: the SRAM results of Phases 1 and 2.
3. **Requirements.** Read and write bandwidths summed over classes equal the step totals; footprints sum to the capacity used.
4. **Transcription and independent checks.** As in Phases 1 and 2: the new closed forms (Section 5) recomputed for every design and compared with the model; the capacity-tier condition and the effective-bandwidth threshold checked by bisection on the model's own output.
5. **Little's law against Ramulator2.** For the DRAM technologies Ramulator2 provides (HBM3, HBM4, DDR5, LPDDR5), achieved bandwidth and latency for page reads of several sizes and concurrencies, against the formula; the error is reported.
6. **Technology values.** Each value checked against its source.

## 9. Deliverables

1. **Code.** Granularity and lifetime in the per-class record; the requirement function; technology parameters with sources and ranges; the three-tier roofline with placements; effective bandwidth; energy with write, refresh and leakage; ECC overhead.
2. **Technology reference.** `docs/phase3-technologies.md`, generated from the parameter file.
3. **Derivation note.** The expressions of Section 5 with their assumptions; once checked, a section of `results.md`.
4. **Tables.** Requirements per class, model and regime; the fit matrix; the area needed by each on-chip technology for a given gain; the capacity-tier bandwidth needed per regime.
5. **Maps.** Regime maps with the new design classes; the cross-model summary.
6. **Verification report.** Results of Section 8, including the Ramulator2 comparison.
7. **Answers.** The questions of Section 1, each with the formula and the number that confirms it.

## 10. Decisions

| Decision | Choice |
|---|---|
| Tiers | On-chip, main (HBM) and an optional capacity tier (`MAIN.md`, Section 7) |
| Placement | Dense weights stay in main memory; hot KV may go on chip; cold KV and inactive experts may go to the capacity tier (`MAIN.md`, Section 7) |
| On-chip technologies | Planar SRAM, 3D-stacked SRAM, gain-cell eDRAM, STT-MRAM and SOT-MRAM, as full designs |
| Capacity-tier technologies | LPDDR5X, CXL-attached DDR5, high-bandwidth flash and NAND SSD as full designs; ReRAM and PCM as reference, checked against the requirements only |
| Latency | Effective bandwidth from Little's law, checked against Ramulator2 (`MAIN.md`, Section 7) |
| Errors | ECC overhead modelled per technology; KV error tolerance an input range, measured in Phase 4 (`MAIN.md`, Section 7) |
| Output lengths and lifetime | Output lengths of 256, 1K, 4K and 16K tokens and one published trace as a check; device lifetime 5 years, with 3 and 7 years as sensitivity |
| Step-time convention | Memory tiers serialized and compute overlapped, as in the two-tier model |
| Node scaling | Each technology value is kept at the node or generation it was published for, which is recorded; the low and high values cover the spread between nodes. Comparisons across nodes are flagged rather than scaled (`MAIN.md`, Section 8) |
| Speed target | Requirements at 10, 20, 50 and 100 tokens per second per request |
| Hot-KV placement | Main case: the recent window and the attention sinks on chip, which needs no attention statistics. Sensitivity: the attention model of Phase 0 with thresholds on α (Section 4.5 of `results.md`), giving the concentration on-chip KV would need |
| MoE routing for expert offload | The uniform and Zipf-skewed (s = 0.5 and 1) routing of Phase 2 (`MAIN.md`, Section 8) |
| Request trace | The Azure LLM inference traces (public, with the prompt and output token counts of each request), used as a check of the output-length grid |
| Tolerated bit-error rate | 10⁻¹⁵ to 10⁻⁶ per bit until Phase 4 measures it; every technology with its standard ECC, and KV without ECC as a sensitivity case |

## 11. Open questions

Questions found during implementation are added here.

1. **Capacity-tier condition and the step-time convention** (found in step 3). The condition of Section 5.3, BW₂ ≥ BW₁ · K₂ / (W_r + K₁ + 2S), is the condition for tier 2 to add no time when the tiers run concurrently (the overlapped bound). Under the serialized convention of Section 10, moving K₂ bytes from tier 1 to tier 2 changes the step time by K₂ (1/BW₂ − 1/BW₁), so offloading is free only if BW₂ ≥ BW₁, which no capacity-tier technology reaches. Resolution:
   - The serialized bound stays the main convention, so the results of Phases 0 to 2 are unchanged.
   - A **prefetch bound** is reported beside it: t = max(t_compute, t₀ + t₁, t₂). Tiers 0 and 1 stay serialized (they share the chip's load path); tier 2 runs concurrently, since it sits behind its own link and copy engines, as in offload systems that prefetch over that link (ShadowKV, InfiniGen, expert prefetch). It holds when what to fetch is known a step or layer ahead: expert routing, or layer-ahead or speculative page selection for sparse KV. Section 5.3's condition is the condition for tier 2 to add no time under this bound. The fully overlapped bound is also kept.
   - Under the serialized bound the capacity-tier requirement is a **slowdown budget**: offloading K₂ bytes keeps the slowdown below ε if K₂ (1/BW₂ − 1/BW₁) ≤ ε t, which gives the BW₂ needed for each ε. Step 5 derives both forms; the results state which bound a conclusion depends on.
2. **Effective-bandwidth formula, simulator configuration and KV access size** (found in step 4, `docs/phase3-ramulator.md`). The check of Section 8 item 5 was run on Ramulator 2.1 for one unit of each DRAM technology of the model (an HBM3 and an HBM4 stack, a DDR5 DIMM, an LPDDR5 package; Ramulator 2.0, tried first, could not simulate LPDDR5). Findings and resolution:
   - **Formula.** The formula of Section 4 item 5, min(BW_peak, N_out g / L), misses the transfer time of each request and the lower plateau of small random requests, which open a new DRAM row in every channel they touch (requests up to one stripe, channels × transaction bytes, reach 36% of the simulated peak on HBM3, 38% on HBM4 and 48% on LPDDR5; DDR5 reaches its peak even with 64-byte requests). The model uses BW_eff = min(η(g) BW_peak, N_out g / (L + g / BW_peak)) with η(g) = k / (k + k₀), k = max(1, g / stripe), and k₀ fitted to the simulator (1.85 HBM3, also for HBM3E; 1.64 HBM4; 0.03 DDR5, for DDR5 behind CXL; 1.42 LPDDR5, for LPDDR5X). Median error over the sweep: 22% (HBM3), 19% (HBM4), 4.2% (DDR5), 17% (LPDDR5), against 42–50% for the plan's form on HBM and LPDDR5. Agreed with Joanna (transfer time plus row locality). The remaining error comes from the latency, which in the simulator grows with the requests in flight well before the peak (bank conflicts and queueing; for 32-byte reads on HBM3, from 39 ns at one request to 49 ns at 64); the formula uses the unloaded latency, so it overestimates the bandwidth near the knee (median 22–26% in the latency-bound regime on HBM and LPDDR5, 5.6% on DDR5). A load-dependent latency was not added: it would need a queueing model per technology, while the regime that matters for decode (many requests in flight) is bandwidth-bound, where the median error is 1.4–6.4%. Errors are largest at the knee (median 12–20%) and in queue overflow (below).
   - **Simulator configuration** (decided without Joanna, who asked for the best option to be chosen and recorded). With Ramulator's default controller (address mapping RoBaRaCoCh, 32 reads queued per controller), an HBM3 stack reaches only 46% of its pin bandwidth and an HBM4 stack 39%: a contiguous request stays in one bank and one pseudo-channel of each channel, and 32 queued reads cannot cover the latency at these data rates (Little's law inside the controller); requests of 64 KiB then reach less than 4 KiB ones, a shape no row-locality efficiency represents. Options tried: (a) the defaults; (b) RoBaRaCoCh with deeper queues (the peak rises, but the plateau still falls above 4 KiB); (c) MOP4CLXOR (four consecutive transactions in one row, then the next pseudo-channel, bank group and bank, with XOR bank hashing, as real controllers interleave) with 64, 128 or 256 queued reads per channel. Chosen: (c) with 64 reads per independent channel (128 per HBM channel of two pseudo-channels; 256 gained under 1%). The plateau then rises with request size, and the peak reaches 83% (HBM3), 61% (HBM4), 95% (DDR5) and 89% (LPDDR5) of the pins. The model's requests in flight are set to the same 64 per independent channel (`QUEUE_DEPTH`). The default-controller sweep is kept and reported for comparison.
   - **Product peak.** The model keeps each technology's product peak bandwidth; the share of the pin bandwidth the simulator sustains is evidence for the global efficiency factor η of Phases 0 to 2, not a second factor, so the loss is not counted twice. Options considered: scaling each tier's peak by the simulated share (would change the HBM results of Phases 0 to 2 and double-count η), or keeping η = 1 per tier with the global η as the place for sustained efficiency (chosen).
   - **Measurement.** The closed-loop frontend measures from the warm-up to the issue of the last request, in steady state with N requests in flight. A first version measured to the last completion and overstated the bandwidth at large N (DDR5 above its pin bandwidth); both sweeps were rerun after the fix.
   - **KV access size.** It follows the memory layout (agreed with Joanna): dense reads read a page of P tokens for all KV heads of a layer (one block for keys and one for values, as in paged KV caches), or the layer's whole cache without paging; Quest reads a page of one head, since it selects pages per head; the latent reads tokens × (d_c + d_r) × s bytes. The per-head row of Section 2.2 understated the access size of dense reads.
   - **Consequence**, quantified in steps 5 and 6: Quest's per-head 4 KiB pages reach η = 46% on the five HBM3 stacks of the baseline and 38% on six HBM4 stacks; 90% needs contiguous reads of about 42 KiB (5 × HBM3) and 89 KiB (6 × HBM4). A dense 16-token page of Llama-3-8B (8 KV heads, 32 KiB) reaches 87% and 77%. The capacity tiers reach 90% from about 6.4 KiB (four LPDDR5X packages) and from any size (CXL DDR5).
   - **Caveats.** The fits come from one simulator with a configuration chosen here; LPDDR5X uses the LPDDR5 fit and DDR5 behind CXL the DIMM fit; with far more transactions in flight than the queues hold, the bandwidth falls below the plateau, which the model does not represent. η = 1 stays the optimistic sensitivity case.

3. **Closed forms: scope, references and reference subset** (found in step 5, `kvroofline/analysis/three_tier_forms.py`, `docs/phase3-closed-forms.md`, `python -m kvroofline.dse.verify_phase3`). Resolution:
   - **Peak bandwidth and the read accounting of Phases 0 to 2.** The forms of Section 5 are stated at each tier's peak bandwidth (no row-locality efficiency, no Little's law limit, no access-size rounding) and without the KV writes, and are exact against the model under those settings (19 of 19 checks). Options considered: forms with every correction (a per-class effective bandwidth, which is the model itself rather than a closed form); forms at peak with the corrections measured on the same grid (chosen); forms at peak only. On the verification grid the KV writes add at most 1.8 % to the step time with dense reads and 4.8 % with Quest; the real tiers add at most 1.2 % with dense reads, but up to 184 % with Quest's per-head pages on HBM alone (row locality; Llama-3.2-1B at 1M tokens, batch 128) and 1,360 % on NAND SSD (4 KiB flash pages and the drive's concurrency). Conclusions on sparse reads therefore come from the model (step 6), not from the forms.
   - **Reference of the slowdown budget.** Beyond the capacity wall the design without offloading does not fit, so the slowdown of Section 11 item 1 is measured against the same design with an unlimited main tier (t_ref = (M₁ + K₂) / BW₁). Alternatives (tier 1 alone, or the largest context that fits) do not compare the same workload.
   - **Prefetch bound with a budget.** The condition of Section 5.3 (tier 2 adds no time, BW₂ ≥ BW₁ K₂ / M₁) grows without limit as tier 2 serves nearly all bytes (M₁ → 0), so the tables add the prefetch bound with the same budget as the serial bound, BW₂ ≥ BW₁ K₂ / ((1 + ε)(M₁ + K₂)), against the same reference.
   - **Hot KV.** The closed form takes the share h of the KV reads served on chip; with dense reads h is the held share. Quest's hot share (the placement's assumption that the most recent tokens are selected) is not a separate closed form and is checked through the model.
   - **Retention (Section 5.5).** The condition 'refresh costs less than a stated share of the step energy' became the exact condition under which the energy model skips refresh: KV of L_out output tokens lives L_out t / τ seconds, so a gain-cell tier skips refresh iff L_out / T ≤ retention (5,000 tokens at 50 tokens per second for IGZO; never for Si gain cells). Where refresh is needed it is charged as static power (step 3).
   - **Reference subset (Section 7 item 3):** Llama-3-8B and Llama-3-70B (dense), Qwen3-30B-A3B (the MoE model of the Phase 2 sensitivity subset), DeepSeek-V3 (MLA, MoE) and Qwen3-Next-80B-A3B (hybrid), each on the chips that hold its BF16 weights.
   - **SSD concurrency** (found while tabulating). The NAND SSD had no channel count in the technology table, so the model did not limit it by Little's law and gave its sequential 14 GB/s even for 4 KiB reads. Options considered: the NVMe queue depth (up to 64K entries, which never limits); an assumed channel count, as for LPDDR5X and CXL DDR5; or the drive's own concurrency from its datasheet (chosen). By Little's law the rated random-read IOPS (2,500K) at the rated read latency (90 µs) mean 225 reads in flight per drive (150 for the 60 µs drives of the low corner); the technology table now gives this as the drive's requests in flight (`queue_depth`, a derived value), and the capacity tier uses it instead of channels × the controller queue. With it the model reproduces both datasheet figures: 4 KiB reads reach 10.2 GB/s (the rated random-read bandwidth) and reads from 8 KiB reach 90 % of the 14 GB/s peak. Dense KV reads are large, so the cold-KV results do not change; Quest's pages on SSD lose more (above).

4. **Three-tier sweep and maps: grid, accounting, classes and area** (found in step 6, `kvroofline/dse/phase3.py`, `docs/phase3-maps.md`). Decided without Joanna, who asked for the best option to be chosen and recorded. Resolution:
   - **Workloads.** The workloads of the Phase 2 maps (contexts 2K–256K, batch 1–256) for the reference subset, on one chip and on the smallest chip count that holds the BF16 weights (Phase 2 rule), so every cell can be compared with Phase 2. Options considered: adding 512K and 1M contexts (beyond most of the models' context windows, and the 256K × 256 cells already lie far beyond every capacity wall), or more chip counts for DeepSeek-V3 (chip count is a map axis in Phase 2, not a design knob). Output length 1,024 tokens (it only sets the KV lifetime, so only the refresh of gain cells; 256 to 16K are sensitivity cases), and paged KV with 16-token blocks (vLLM's default) for the access size of dense reads, with unpaged reads as a sensitivity case.
   - **Accounting.** Every design, the baseline included, uses the real tiers of steps 3 and 4 (ECC, effective bandwidth, KV writes), and every ratio is against the baseline chip under the same accounting. Options considered: ratios against the Phase 2 baseline (mixes two accountings, so a ratio would partly measure the accounting); Phase 2 accounting for the new designs (would hide the access-size losses that step 5 found matter for sparse reads). The effect of the accounting alone is visible by comparing with the Phase 2 maps; the effect of the new classes alone by the `phase2_` columns, which give the winner with only the Phase 2 classes under the same accounting.
   - **Design grid.** On-chip tier: each of the six technologies at 64 MiB to 4 GiB (powers of two) plus the baseline's 37.5 MiB of planar SRAM, under the uniform placement and, where it differs (sparse reads or windowed layers; with dense reads every held byte is read either way), the hot-KV placement. Capacity tier: two sizes per technology (8 or 32 LPDDR5X packages, 128 or 512 GB behind one shared link; 4 or 8 CXL expanders, 0.5 or 1 TB; 1 or 2 high-bandwidth-flash stacks, 0.5 or 1 TB; 1 or 4 SSDs, 15 or 61 TB), with the cold-KV and expert-offload placements. Options considered for tier-2 sizing: sweeping the unit count freely (the throughput ranking would always take the most units, since off-package units cost no die area), one product size per technology (no view of the size trade-off), or two sizes spanning about 0.1–2 TB per chip (chosen). Tier-2 designs keep the baseline on-chip SRAM: a full tier-0 × tier-2 product would multiply the grid by about 80 for a combination whose tier-0 part changes the step time by under 3 % (below). Tier-2 designs are evaluated only for steps that do not fit the main tier; otherwise nothing is offloaded and the design equals one without tier 2 at more energy.
   - **Classes.** KV compression, larger planar SRAM under the uniform placement (the Phase 2 SRAM class), an on-chip tier of another technology or the hot-KV placement ("T0"), HBM, and a capacity tier ("T2"). Options considered: one on-chip class for planar SRAM and the new technologies (would hide whether the new technologies, rather than more SRAM, change anything), or a class per technology (classes too fine for the single-class winner rule).
   - **Area and package sites.** A new on-chip technology is a stacked die charged its full area, and the model's tier 0 is that technology alone (the baseline L2's 37.5 MiB is not added to it; this understates such designs by at most 37.5 MiB). Planar SRAM is charged the area above the baseline's, as in Phase 2. High-bandwidth flash sits on the package like HBM, so its stacks count against the six-site limit and each site above the baseline's five costs the PHY and controller area of an HBM stack; the other capacity tiers sit off package, cost no die area, and pay their static power in the energy. Stacked dies are exempt from the reticle limit (D8).
   - **Technology sensitivity (Section 7 item 5).** Section 7 asks for the low and high value of each technology parameter. Options considered: one parameter at a time (about 170 values, two corners each, about 2 minutes per map run: about 11 hours, and most parameters cannot move a map whose new classes lose by orders of magnitude in area or bandwidth); each technology at its corners (30 runs); or every technology of one tier at its low or high corner together (6 runs, chosen), which moves all the values that could favour that tier at once and so bounds the one-at-a-time cases in the direction that matters. Where a per-parameter answer is needed, the closed forms of step 5 give it directly (for example the on-chip area for a gain against density and bandwidth). The device lifetime does not enter the maps; its sensitivity (3 and 7 years) is in the endurance fit of `docs/phase3-requirements.md`, where it changes no outcome.
   - **Step-time bound.** Maps use the serial bound (the model's convention); the prefetch bound is reported per design (`t_prefetch_ms`) and as a sensitivity case.
   - **Verification.** With the Phase 2 accounting, designs and classes (`--legacy`) the driver reproduces the Phase 2 maps cell by cell (972 of 972 cells for the five reference models on 9 workloads, 3 constraint sets, 3 rankings, both scopes), and its selector agrees with the reference selection of `kvroofline/dse/select.py` on Phase 3 rows with every class (`python -m kvroofline.dse.verify_phase3`).

5. **Fit matrix and the trace check** (found when checking the plan before step 7: Section 7 item 2 asked for every measure, step 2 had tabulated endurance and retention only; Sections 2.3 and 10 asked for the Azure trace check, not yet done). `kvroofline/memory/fit_matrix.py`, `kvroofline/workload/request_trace.py`, both in `docs/phase3-requirements.md`. Decided without Joanna, who asked for the best option to be chosen and recorded. Resolution:
   - **Requirement per class.** The most demanding requirement on each measure separately over the reference models and operating points of step 2, per chip (divided by the smallest chip count that holds the BF16 weights, the rule of the maps). Options considered: one requirement per model (seven classes × five models × fifteen technologies, too large to read) or the worst case over all measures from one workload (hides which workload sets which measure).
   - **Technology configuration.** Each technology as one tier per chip in the largest configuration of the step-6 maps (100 mm² on chip, six HBM stacks, the larger capacity-tier size), built with the model's tier builders and ECC, so the matrix and the maps describe the same hardware. Options considered: one unit of each technology (makes off-chip technologies look far worse than any design the maps evaluate) or the reticle area on chip (above the maps' area budget).
   - **Granularity.** The share of the tier's peak at the class's smallest access size (16-token pages for dense KV), passing at 90 % (Section 5.4); the Quest pages are covered by the closed forms of step 5.
   - **Error rate.** The raw bit-error rate is compared with the tolerated range: below it passes, inside it is open until Phase 4, above it (NAND flash) passes through the technology's own ECC, which the product figures include. The rate after ECC is not modelled (Section 10). Retention is reported but never fails on its own, since refresh and rewrites are costed in the energy and the endurance.
   - **Traces.** The 2023 traces (two services, 28,185 requests, 1 MB, CC-BY 4.0) are committed under `data/azure_traces/` with their attribution, so the check and its test run without a download. Option considered: the 2024 week-long traces (much larger, the same two services); the 2023 sample is the one the dataset documents with the Splitwise paper and is enough for a distribution check.
   - **Outcome.** Outputs are short (medians 13 and 129 tokens; all but 2 of 28,185 requests at most 1,024 tokens), so the reference output length of 1,024 covers the traced services and 4K and 16K are stress cases for long-output (reasoning) workloads. No conclusion changes: the output length only sets the KV lifetime, and the maps are identical between 256 and 16K tokens.

## 12. Outside the scope of Phase 3

- Measurements and calibration, including the KV error tolerance and attention statistics: Phase 4.
- Keeping the pages a Quest read selects on chip: deferred to Phase 4. This placement needs the step-to-step overlap of the selected pages (how many of the pages selected at one step are selected again at the next), which has no analytical source. Phase 4 measures the overlap and then evaluates this placement with the three-tier model of Phase 3.
- Figures and the per-regime configuration: Phase 5.
- Prefill, communication between chips and parallelism schemes (multi-chip results remain upper bounds with ideal scaling).
- Circuit-level design of the memories (the values come from published designs) and memory-controller design beyond Little's law.
- Dollar cost.
