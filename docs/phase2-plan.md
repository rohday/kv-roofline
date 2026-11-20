# Phase 2: Model Breadth

Project context and status: [`MAIN.md`](../MAIN.md). Previous phase: [`phase1-plan.md`](phase1-plan.md), results in Sections 4.6 to 4.8 of [`results.md`](../results.md).

Status: **Done** (2026-11-20). Results, verification and the answers to the questions of Section 1 are in Section 4.9 of [`results.md`](../results.md). All scope decisions are listed in Section 10; questions that arose during implementation were resolved in the sections they concern.

## 1. Purpose

Phases 0 and 1 studied two dense grouped-query-attention (GQA) models, Llama-3-8B and Llama-3-70B. Phase 1 showed that, inside the model, a workload enters a decode step only through a few ratios (ρ, φ, B/R and I_kv), and that the switch point ρ\* = (k − 1)/(1 − k/r) and the ceilings of each intervention do not depend on the model. Phase 2 tests whether these conclusions hold across model sizes and every current attention and feed-forward architecture (multi-head, grouped-query, multi-head latent, sliding-window and hybrid linear attention; dense and mixture-of-experts feed-forward), and states how each architectural feature moves a workload on the map. It also extends the quantization parameter of the problem statement from the KV cache to the weights (FP8 weights as a sensitivity case), adds an FP8 KV format, and adds speculative decoding as a decode-side move.

The approach stays analytical: each model is described by its configuration, the decode model is generalized to the new features, and every new expression is checked against the generalized model and the sweep, as in Phase 1. Measured calibration on small models is Phase 4.

Phase 2 should answer the following questions with formulas and confirming numbers:

1. **Size.** Do the Phase 1 conclusions hold from 1B to 405B parameters? Where do C₁, C₂ and the compute boundary lie for each size, and how many chips does each model need?
2. **Collapse.** Does the winning intervention depend on the model only through ρ, φ, B/R and I_kv? Does ρ\* predict the winner in every workload of every model, and where it does not, which term breaks the collapse?
3. **Moves.** By how much does each architecture feature move a workload on the map, and into which regime?
4. **MHA.** Multi-head attention has the largest KV bytes per token and the smallest I_kv (1/s). How much earlier does it become KV-bound and capacity-bound than GQA of the same size?
5. **MLA.** Multi-head latent attention reduces the KV bytes per token by about an order of magnitude and raises I_kv toward the ridge point. Does attention become compute-bound at high HBM bandwidth (R = 82 FLOP/B at 12 TB/s), and does KV compression still pay?
6. **MoE.** Weight traffic depends on the batch through the number of distinct experts read, while capacity must hold all experts. How do C₁, C₂, the compute boundary and the energy floor change, and which of traffic and capacity binds first?
7. **Sliding window.** Windowed layers store at most the window. Does a local-global layer mix remove the KV-traffic-bound and capacity-bound regimes, and what share of global layers sets the limit?
8. **Hybrid linear attention.** Linear-attention and state-space layers keep a fixed-size state per request instead of a growing KV cache. Where do hybrid models sit on the map, and which share of attention layers sets their KV limit?
9. **Speculative decoding.** Verifying n drafted tokens per step multiplies the FLOPs per byte read. At which acceptance rate and n does it beat each memory intervention, and does it move workloads across the compute boundary?
10. **Precision.** How do FP8 weights (W halved) and an FP8 KV format change ρ, φ, the regimes and the winners?
11. **SRAM.** The SRAM ceiling grows with x = S_SRAM / W, so it is larger for small models and with FP8 weights. Is there a model size or architecture for which larger SRAM wins a workload?
12. **Evidence.** For which model types does published accuracy evidence for KV compression exist, and where does the published range end?

## 2. Models

### 2.1 Selection

About nineteen models, chosen so that every architecture feature appears at least twice where possible and each size decade is covered. All configuration values are taken from each model's Hugging Face `config.json`. The configurations have been fetched and checked: see [`phase2-model-configs.md`](phase2-model-configs.md) (raw files in `data/model_configs/`), where the parameter count computed from each configuration matches the checkpoint total exactly for every model except where the checkpoint holds more than the language model (vision encoder, multi-token-prediction modules). Two substitutions were needed because the official repositories are gated: Llama-3.1-405B uses the configuration of Hermes-3-Llama-3.1-405B (same architecture), and Jamba uses Jamba-v0.1 instead of Jamba-1.5-Mini (same 52B / 12B architecture).

| Model | Attention | Feed-forward | Why it is included |
|---|---|---|---|
| Llama-3.2-1B | GQA | Dense | Smallest size; largest x = S_SRAM / W |
| Llama-3.2-3B | GQA | Dense | Size scaling |
| Llama-3-8B (existing) | GQA | Dense | Reference; Phase 0 and 1 results |
| Llama-3-70B (existing) | GQA | Dense | Reference; no KV-traffic-bound regime on one chip |
| Llama-3.1-405B | GQA | Dense | Largest dense size; needs several chips |
| Qwen2.5-14B | GQA | Dense | Qwen family, for which accuracy evidence exists |
| Llama-2-7B | MHA | Dense | Classic multi-head attention (4K native context) |
| Phi-3-mini-128K | MHA | Dense | Multi-head attention with a long native context |
| Mistral-7B-v0.1 | Sliding window, all layers | Dense | Pure windowed attention |
| Gemma-2-9B | Local-global, alternating | Dense | Half the layers windowed |
| Gemma-3-4B, Gemma-3-27B | Local-global, mostly local | Dense | Mostly windowed layers with periodic global layers, two sizes |
| Mixtral-8x7B | GQA (window in some releases) | MoE, few large experts | Small number of large experts |
| Qwen3-30B-A3B | GQA | MoE, many small experts | Low active share |
| Qwen3-235B-A22B | GQA | MoE | Large MoE without MLA |
| gpt-oss-120b | Local-global, alternating | MoE | MoE combined with windowed attention |
| DeepSeek-V2-Lite | MLA | MoE | MLA at a size that fits on one chip |
| DeepSeek-V3 | MLA | MoE | Latent attention; largest MoE |
| Jamba-v0.1 | Hybrid: state-space and attention layers | MoE | State-space hybrid |
| Qwen3-Next-80B-A3B | Hybrid: linear and full attention layers | MoE | Linear-attention hybrid |

To separate features that the real models combine, the analytical model also evaluates hypothetical variants of Llama-3-8B with one feature changed at a time (Section 5.10).

### 2.2 Native context

Models differ in the context they were trained for (for example 4K for Llama-2, 8K for Llama-3, 128K for Llama-3.1). The sweep keeps the common grid of 2K to 256K so that maps are comparable, and every context above a model's native context is marked "beyond native context" in tables and maps, as an analytical statement about the architecture rather than about the released model. The existing Llama-3-8B and Llama-3-70B have the same shapes as Llama-3.1-8B and Llama-3.1-70B, whose native context is 128K; the results are unchanged, and the plan proposes labelling them by architecture.

## 3. Notation

New symbols, in addition to those of the Phase 1 plan (Section 2):

| Symbol | Meaning |
|---|---|
| N_tot, N_act | Total parameters and parameters active per token (equal for dense models) |
| p_w | Bytes per weight (2 for BF16, 1 for FP8) |
| W_s, W_r(B) | Weight bytes stored and weight bytes read per step (W_s = W_r = p_w N for dense models) |
| ν(B) | Weight FLOP per weight byte read, per request: 2 N_act / W_r(B) (1 for a dense BF16 model, 2 for dense FP8) |
| E, k, N_e, N_sh | Number of routed experts, experts per token, parameters per expert, shared (always active) parameters |
| g | Layer group: a set of layers with the same kind (global attention, windowed attention, latent attention, recurrent) |
| L_g, C_w | Layers in group g; window length of a windowed group |
| e_g | KV elements per token per layer in group g (2 H_KV D_h for GQA and MHA; d_c + d_r for MLA) |
| d_c, d_r | MLA latent dimension and decoupled RoPE key dimension |
| S_rec | Recurrent state bytes per request per recurrent layer (linear attention or state-space), independent of C |
| b(C) | KV bytes per token in BF16 averaged over the context: Σ_g L_g e_g · 2 · min(C, C_w,g) / C over attention groups |
| n, a | Drafted tokens per step and per-token acceptance probability of speculative decoding |

## 4. Model extension

The workload package currently describes one model type: a dense model with one GQA attention kind on every layer, BF16 weights and W = 2N. Phase 2 generalizes it without changing any existing result.

1. **Model configuration.** A model is a list of layer groups (kind, layer count, heads, KV heads, head dimension, window, latent dimensions, recurrent state size) and a parameter description (total and active parameters; for MoE the experts, top-k, shared parameters and dense layers). The existing `ModelConfig` stays valid as the single-group dense case.
2. **Decode step.** Per layer group: KV footprint with the window cap, KV traffic, attention FLOPs (with MLA weight absorption, which is how MLA decodes), recurrent-state traffic and FLOPs, and dequantization operations. Per model: weight bytes read W_r(B), weight bytes stored W_s and dense FLOPs 2 B N_act. The capacity check uses W_s; the traffic uses W_r(B).
3. **Recurrent layers.** A linear-attention or state-space layer reads and writes its state once per step: footprint B S_rec, traffic 2 B S_rec (read and write), and FLOPs per token proportional to the state size, from the layer's published recurrence. The state is stored in BF16 by default, like the weights and the KV cache (the default cache precision of common serving implementations), with an FP32 state as a sensitivity case; KV compression does not apply to it. The recurrence FLOPs are estimates (`kvroofline/workload/hf_config.py`).
4. **KV compression on the new types.** Quantization applies to all stored KV elements, including the MLA latent. Sparse reads (Quest) apply to global attention layers only: a windowed layer already reads at most its window, and a recurrent layer has no tokens to select. Compression is evaluated on every model type; designs without published evidence are labelled "no evidence" (Section 6).
5. **FP8 KV format.** A fourth quantized format with s = 1/2 (one byte per element, per-tensor or per-head scale with negligible metadata) and its dequantization cost, beside INT8, INT4 and 2-bit KIVI.
6. **Weight precision.** Weights are BF16 by default (p_w = 2), as in Phases 0 and 1. FP8 weights (p_w = 1) are a sensitivity case for every model. Peak compute stays at the BF16 value by default, and the FP8 peak (twice the BF16 peak on H100-class chips, which halves the step intensity needed to reach the ridge) is a further case through the existing peak-compute input.
7. **Speculative decoding.** A decode-side parameter (n, a): each step verifies n + 1 positions per request, so FLOPs scale by n + 1 while weights and KV are read once, and the expected accepted tokens per step are (1 − a^(n+1)) / (1 − a) (`analysis/model_moves.py`). The drafter is self-drafting (extra decoding heads or multi-token prediction, as in DeepSeek-V3), whose weights are small and counted; a separate draft model is not evaluated. Ranges: n of 1 to 4 drafted tokens and a of 0.6 to 0.9.
8. **MoE routing.** Independent uniform routing, so the expected number of distinct experts read is E (1 − (1 − k/E)^B). A skewed routing distribution (Zipf-like expert popularity, so fewer distinct experts are read per step) is a sensitivity case. Implemented as expert i chosen with probability proportional to i^-s, each token selecting expert i with probability q_i = min(1, c i^-s) (the q_i sum to k), so the distinct experts read are the sum over i of 1 − (1 − q_i)^B; s = 0 is uniform routing, and s = 0.5 and 1 are evaluated (`python -m kvroofline.dse.phase2_sensitivity --cases moe-skew`).
9. **Per-class record for Phase 3.** As MAIN.md (Section 5) requires, every decode step reports, per data class, the bytes read, the bytes written, the access granularity, the data lifetime and the footprint. The classes are: dense and shared weights; active experts; inactive experts; KV of global attention layers; KV of windowed layers; the MLA latent; and recurrent state. Phase 2 fills bytes read, bytes written (one new token per request per attention layer, the accepted tokens under speculative decoding, and the whole state of a recurrent layer) and footprint. Granularity and lifetime are filled in Phase 3.
10. **Regression.** For the two existing models, with BF16 weights and no speculative decoding, every output of `decode_step`, `evaluate_decode`, the sweep, the maps and the analysis is unchanged (byte-identical CSV files, as in Phase 1, Section 4.6).

## 5. Derivations

### 5.1 Generalized ratios

| Ratio | Expression | Change from Phase 1 |
|---|---|---|
| ρ | (K + K_rec) / W_r(B), with K = C B b(C) s f and K_rec = 2 B L_rec S_rec | W_r depends on B for MoE and on p_w; b depends on C with windows; recurrent traffic is independent of C |
| φ | (W_s + C B b(C) s + B L_rec S_rec) / (n_chips Cap) | Capacity uses stored weights and includes recurrent state |
| I | (n_v B ν + I_kv ρ) / (1 + ρ), with n_v = n + 1 verified positions | ν ≠ 1 for MoE and FP8; speculative decoding multiplies the FLOPs |
| I_kv | Traffic-weighted mean over groups of FLOP per KV or state byte, times n_v, plus dequantization | MLA groups have I_kv near R |

For a single-group dense BF16 model without speculative decoding these reduce to the Phase 1 expressions.

### 5.2 Grouped-query and multi-head attention

b is proportional to H_KV and I_kv = (H_Q / H_KV) / s. Multi-head attention (H_KV = H_Q) has the largest b and I_kv = 1/s: at a given C · B it has the largest ρ. To be tabulated: C₁ and C₂ of the MHA models against GQA models of similar size.

### 5.3 Multi-head latent attention

b = L (d_c + d_r) · 2 bytes and I_kv = H (4 d_c + 2 d_r) / ((d_c + d_r) · 2 bytes) (`model_moves.py`). For DeepSeek-V3-like dimensions (128 heads, d_c = 512, d_r = 64; to be confirmed) I_kv is about 240 FLOP/B, close to the baseline ridge point of 295 and above the ridge point of 82 at 12 TB/s. To be derived and checked:

- the compute boundary of MLA attention as a function of HBM bandwidth;
- whether the speedup of higher HBM bandwidth is then capped at R / I rather than k;
- the byte reduction r at which KV compression stops paying because the step is compute-bound.

### 5.4 Mixture of experts

- W_r(B) = p_w (N_sh + N_e E (1 − (1 − k/E)^B)) and ν(B) = 2 (N_sh + k N_e) / W_r(B).
- C₁ solves C B b s f = W_r(B); it is still closed form in C at fixed B.
- C₂ uses W_s = p_w N_tot, so an MoE model reaches the capacity wall at the size of its total parameters but the traffic crossover at the size of its weights read. The expected result is that MoE models are more KV-bound than dense models of the same total size and less KV-bound than dense models of the same active size.
- The energy floor: the weight term e_h W_r(B) / B falls more slowly than 1/B while experts are still being added.

### 5.5 Sliding window and local-global mixes

With a windowed share w of the attention layers, b(C) = b_global (1 − w) + b_window w min(1, C_w / C). As C grows, the windowed layers stop adding KV, so ρ and φ grow only through the global layers. For a model with no global layer (Mistral-7B-v0.1), ρ is bounded by B C_w b / W for every context, and the capacity wall moves to C = ∞ for batch sizes below a bound to be derived.

### 5.6 Hybrid linear attention

The recurrent layers contribute a constant 2 B L_rec S_rec to the traffic and B L_rec S_rec to the footprint, so they shift ρ and φ by an amount independent of C, and only the attention layers grow with context. To be derived: C₁ and C₂ as functions of the attention-layer share, and the context above which a hybrid model is KV-bound.

### 5.7 Speculative decoding

With n_v = n + 1 verified positions the FLOPs of a step are n_v times larger at the same bytes read, so the step intensity is n_v times larger. For a mixture of experts every verified position is routed, so the distinct experts read are those of B n_v tokens and W_r grows too: the memory-bound speedup is τ H₀ / H₁ (H the bytes read per step), not τ (found during the sensitivity step, 2026-11-20; for DeepSeek-V3 at B = 1 and n = 3 the weights read grow 2.5×). The throughput is B (1 − a^(n+1)) / (1 − a) accepted tokens per step time: while the step stays memory-bound, the step time barely changes and the speedup is the expected accepted tokens per step. To be derived:

- the speedup over plain decode as a function of (n, a) while memory-bound, and its ceiling when the step reaches the compute bound (I n_v ≥ R);
- the switch point between speculative decoding and each memory intervention, in the form of ρ\*;
- how KV compression and speculative decoding combine (compression lowers bytes, speculation raises FLOPs per byte, so together they reach the compute bound sooner).

### 5.8 Precision

FP8 weights halve W_s and W_r, so ρ doubles at fixed C · B, C₁ halves and C₂ grows by W/(2 Cap) of the free capacity; ν doubles, so the weight reads reach the ridge at half the batch. The FP8 KV format has s = 1/2. To be tabulated: the regime boundaries of every model in BF16 and FP8 weights, and the map changes.

### 5.9 Size scaling and SRAM

For dense GQA models b grows roughly with the layer count and W with the square of the width, so ρ at fixed C · B falls with size. To be tabulated: C₁, C₂, C₃, the compute boundary and the number of chips needed for each model and batch size; the SRAM ceiling G_max(x) with x = S_SRAM / W for each size and weight precision (Phase 1 gives 1.05× at x = 0.067 for Llama-3-8B; x is about 0.4 for a 1B model, where the ceiling is expected to be much higher).

### 5.10 Moves

Each feature is stated as a move of a reference workload on the (ρ, φ, B/R) map: replace one architecture parameter of Llama-3-8B (its KV heads; its attention by MLA of equal width; its MLP by an MoE of equal active size; a share of its layers by windowed or recurrent layers; its weights by FP8; plain decode by speculative decoding) and report the new ratios and winner. These hypothetical models isolate one feature; the real models of Section 2 combine several.

## 6. Accuracy evidence

The published-range labels (`kvroofline/evidence/`) cover the llama-like and qwen-like families of GQA models. Phase 2 extends them, with the same rules (score kept of at least 0.98, or 0.95 as a sensitivity check, on long-context benchmarks, by context bucket):

- **MLA models:** published KV quantization and sparse attention on DeepSeek models (for example DeepSeek's own sparse attention, which selects a fixed number of tokens per step);
- **windowed and local-global models:** KV compression results on Mistral and Gemma models;
- **MoE models:** KV compression results on Mixtral and Qwen MoE models;
- **FP8 KV:** published accuracy of FP8 KV caches;
- **hybrid models:** compression of their attention layers, where published.

A model type without evidence keeps the label "no evidence". Each evidence point records its source, model, benchmark and context bucket, as the existing points do, and is checked against the source paper.

**Status (2026-11-20).** Done in `kvroofline/evidence/compression_range.py`: families `mla`, `moe`, `local-global` and `hybrid` (a family is an architecture class, and evidence on one member stands for the others), FP8 points for the llama-like, qwen-like and hybrid families, and BABILong admitted as a long-context benchmark for the Phase 2 points (Section 10). The direct-evidence sensitivity case counts only evidence measured on each model itself. No published long-context score pair was found for DeepSeek's own sparse attention, for any compression on Jamba or Qwen3-Next itself, or for quantization on Gemma; those cases rely on the class evidence or stay "no evidence". Phi-3-mini-128K has no family.

## 7. Sweep and maps

1. **Model registry.** The sweep, the maps and the analysis accept any model of the registry. The default grid keeps the two existing models, so existing outputs are unchanged.
2. **Per-model sweeps.** Each new model is swept on the extended grid (322,560 designs per model on one chip count, before the FP8 KV format is added) and on the chip counts it needs. Full CSV files are written on request; maps and summary tables are the default output, because the full output for nineteen models would be several million rows.
3. **Sensitivity axes.** FP8 weights and speculative decoding (n of 1 to 4, a of 0.6 to 0.9) are evaluated for every model through the closed forms, and swept for a reference subset (Llama-3-8B, Llama-3-70B, one MoE, DeepSeek-V3) to keep the sweep size bounded.
4. **Maps.** Regime maps under the Phase 1 constraint sets (HBM3 only, up to HBM3E, up to HBM4; one chip and the smallest chip count that holds the model's BF16 weights) for every model, all six rankings.
5. **Cross-model summary.** One table per constraint set: per model, the number of workloads won by each intervention, forced to compress, not fitting and outside the published range, and the median speedups.

## 8. Verification

1. **Regression.** The two existing models reproduce every Phase 0 and Phase 1 output exactly.
2. **Limiting cases.**
   - An MoE with E = k = 1 equals the dense model of the same size.
   - A window at least as long as the context equals global attention.
   - GQA with H_KV = H_Q equals MHA.
   - MLA with absorption gives the same attention FLOPs per token as the unabsorbed form, up to the projection terms.
   - A hybrid model with no recurrent layer equals its attention-only counterpart.
   - Speculative decoding with n = 0 equals plain decode.
   - FP8 weights with p_w = 2 equal BF16 weights.
3. **Parameter counts.** Parameters computed from each configuration agree with the model card within a stated tolerance (embeddings and tied weights treated as the model card does).
4. **Transcription and independent checks.** As in Phase 1: the generalized ratios are recomputed for every design of every new model and compared with the model (transcription); boundaries, the compute boundary and ρ\* are checked by bisection on the model's own output (independent).
5. **Collapse.** For every model, plot speedup against ρ for each byte reduction r and against the curve (1 + ρ)/(1 + ρ/r); report the spread per model and its cause (compute bound for MLA and speculative decoding, ν for MoE and FP8 weights, the window for windowed models, the constant recurrent term for hybrids).
6. **Switch point.** The winner predicted from C₂ and ρ\* agrees with the map in every workload of every model, or each disagreement is attributed.
7. **Per-class record.** For every design the per-class bytes read and footprints sum to the step totals.

## 9. Deliverables

1. **Code.** Generalized model configuration and decode step (layer groups, MoE, MLA, windows, recurrent layers); configurations of the models of Section 2.1 with sources; the FP8 KV format; weight precision; speculative decoding; the per-class record; the analysis functions of Section 5 for any model.
2. **Evidence.** The extended evidence of Section 6 with sources.
3. **Derivation note.** The expressions of Section 5 with their assumptions; once checked, a section of `results.md`.
4. **Tables.** Per model: configuration summary (W_s, W_r at B = 1 and 256, b, I_kv, native context); C₁, C₂, C₃ and the compute boundary per batch size, in BF16 and FP8 weights; chips needed; SRAM ceiling; speculative-decoding switch points.
5. **Maps.** Regime maps per model and constraint set; the cross-model summary.
6. **Verification report.** Results of Section 8.
7. **Answers.** The questions of Section 1, each with the formula and the number that confirms it.

## 10. Decisions

| Decision | Choice |
|---|---|
| Models | Broad set of about nineteen models covering MHA, GQA, MLA, MoE, sliding-window, local-global and hybrid linear attention, from 1B to 405B dense and up to DeepSeek-V3 (Section 2.1) |
| Weight precision | BF16 for every model, as in Phases 0 and 1; FP8 weights as a sensitivity case for every model |
| Per-class record | Introduced in Phase 2 (Section 4, item 9); granularity and lifetime filled in Phase 3 |
| Extras in scope | Speculative decoding, hybrid linear-attention and state-space models, an FP8 KV format, and extended accuracy evidence |
| Weight traffic convention | W = p_w N (W = 2N in BF16) as in Phases 0 and 1, for dense models and for the dense and shared parameters of MoE models. This counts the whole input embedding table as read every step, whereas decode reads only the batch's rows; for untied models it overstates the weight bytes read (6.5% for Llama-3-8B; `phase2-model-configs.md`, Section 3). Kept for continuity, so earlier results stay unchanged; stated as a limitation |
| Compression on new types | Evaluated on every model type: quantization (including FP8) on all stored KV elements including the MLA latent; Quest on global attention layers only; recurrent state never compressed. Designs without published evidence are labelled "no evidence" (Section 4, items 3 and 4) |
| Native context | Common 2K to 256K grid for every model; contexts above a model's native context are marked "beyond native context" (Section 2.2) |
| FP8 compute | Peak compute stays at the BF16 value (989 TFLOP/s) with FP8 weights; the FP8 peak is a further case through the peak-compute input (Section 4, item 6) |
| Speculative decoding | n of 1 to 4 drafted tokens, acceptance a of 0.6 to 0.9; self-drafting only, no separate draft model (Section 4, item 7) |
| MoE routing | Uniform independent routing by default; a skewed (Zipf-like) routing as the sensitivity case (Section 4, item 8) |
| Recurrent state precision | BF16 by default, consistent with the weights and the KV cache; FP32 as a sensitivity case (Section 4, item 3). Revised 2026-11-20 from "released precision", which is not stated by the model releases and is BF16 by default in common serving implementations |
| Long-context benchmarks for new evidence | The Phase 1 list (LongBench, needle and passkey retrieval, RULER, InfiniteBench, SCBench) plus BABILong at a stated length, for the Phase 2 points only; the Phase 1 points are not re-derived (decided 2026-11-20) |
| Evidence transfer | Evidence on one model counts for every model of its family (an architecture class), as llama-like evidence on 7-8B models does for Llama-3-70B in Phase 1. Sensitivity case: only evidence measured on the model itself (`python -m kvroofline.dse.phase2 --direct-evidence`; decided 2026-11-20) |

## 11. Open questions

None at present. Questions found during implementation are added here.

## 12. Outside the scope of Phase 2

- Memory technologies, the seven memory measures and the capacity tier: Phase 3.
- Measurements and calibration: Phase 4.
- Figures and the per-regime configuration: Phase 5.
- Prefill, communication between chips and parallelism schemes (multi-chip results remain upper bounds with ideal scaling).
- Training, fine-tuning and accuracy prediction (accuracy stays an input range).
- Dollar cost.
