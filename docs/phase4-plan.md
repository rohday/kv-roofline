# Phase 4: Calibration and Measurement

Project context and status: [`MAIN.md`](../MAIN.md). Previous phase: [`phase3-plan.md`](phase3-plan.md), results in Section 4.10 of [`results.md`](../results.md).

Status: **Agreed** (2026-11-21). All scope decisions are listed in Section 10; questions that arise during implementation are added to Section 11.

## 1. Purpose

Phases 0 to 3 are analytical. Every speed is a roofline bound at an efficiency η = 1, the energy model's compute term is an upper bound, and four inputs have no analytical source:

- the decode efficiency η (results, caveat 1);
- the concentration of attention, which decides the accuracy of sparse reads and the hot-KV placement (Section 4.5 and Phase 3, answer 4);
- the step-to-step overlap of the pages a Quest read selects, needed before selected pages can be placed on chip (Phase 3 plan, Section 12);
- the KV bit-error tolerance, which decides whether the MRAMs and PCM can hold KV with their standard ECC (Phase 3, answer 8).

Phase 4 measures these on real GPUs and models, fits them into the model, and reports which conclusions of Phases 0 to 3 move. It answers:

1. **Efficiency.** How close do measured decode step times come to the roofline bound, per regime (weight-traffic-bound, KV-traffic-bound, compute-bound), and how large is the error of the calibrated model?
2. **Energy.** How does measured board power split into compute, memory traffic and static power, and what compute energy per FLOP excludes memory power?
3. **Attention concentration.** Per head, layer, model and context: how much attention mass does a token budget miss, what are the effective tokens and the sink and recent shares, and which power-law exponent α fits?
4. **Sparse-read accuracy.** What share of attention does Quest's page selection miss against the oracle selection, and how does task accuracy change with the token budget?
5. **Page overlap.** How many of the pages Quest selects at one step are selected again at the next, and does keeping them on chip win any workload under the three-tier model?
6. **Error tolerance.** Which KV bit-error rate does each model survive at a score kept of 0.98, by bit position, KV format and error pattern, and what ECC does each technology then need?
7. **Model error.** After calibration, where does the model still disagree with measurement, and why?
8. **Conclusions.** Which conclusions of Phases 0 to 3 change under the calibrated case, and which do not?

## 2. Measurements

### 2.1 Decode efficiency

Decode step time is measured with vLLM (production kernels, paged KV with 16-token blocks, as the Phase 3 maps assume) on two devices, the RTX 2080 Ti nodes of the Ada cluster and the DGX Spark (Section 3), over a grid of batch sizes and contexts chosen to place points in each regime of the model: weight-traffic-bound (short context, small batch), KV-traffic-bound (long context, large batch) and, where the GPU allows, compute-bound (large batch). Per point: median step time over warm decode steps, with prefill excluded. The model's prediction uses the measured GPU's own peak bandwidth, peak FLOPs and capacity, so the measurement does not depend on which GPU is available. The efficiency of a point is its predicted roofline time over its measured time, on that device's own roofline; one η is fitted per regime and per device (Section 4). Raw step times of the two devices are never pooled or compared: η is a dimensionless share of each device's own peak, so the two devices give two independent estimates of the same quantity. Similar values on two very different memories (GDDR6 and LPDDR5X) are evidence that η belongs to the decode kernels and carries over to the H100-class baseline; different values become the uncertainty of the calibrated case. Safeguards: both devices move the same bytes (FP16 on the 2080 Ti and BF16 on the Spark are both 2 bytes per value); only single-GPU points enter the fit, and multi-GPU points (Llama-3-8B on 2–4 RTX 2080 Ti, with tensor parallelism over PCIe, which the model does not represent) are reported as a check.

Published decode measurements on H100 and A100 (Chen 2026, SLIM, FlashDecoding++, named in `docs/baseline_spec.md`) are used as an independent check of the fitted η on the baseline-class hardware.

### 2.2 Energy

Board power is sampled through NVML during the timing runs. Energy per step is regressed on the step's FLOPs, bytes read from memory and step time, giving the compute energy per FLOP, the energy per byte moved and the static power of the measured GPU; these are compared with the cost parameters of `kvroofline/cost/params.py` (the compute energy of 0.71 pJ/FLOP is the value expected to fall).

### 2.3 Attention statistics

Measured in Hugging Face transformers, where each attention call can be hooked. Inputs are real long-context tasks (LongBench and RULER: question answering, summarisation, code, retrieval) and book text, at 4K to 32K tokens for every model and up to 128K where memory allows. The model decodes the task's answer, and the attention of every query head at each decode step is summarised:

- missed mass of the oracle token top-K and of the oracle 16-token-page top-K, for K = 256 to 4,096;
- effective tokens N_eff = 1 / Σ p², the mass on the first 4 tokens (sinks) and on the last 64 (recent window);
- the fit of the Phase 0 attention model (sink share, recent share, power-law exponent α) per head, written to the CSV format that `kvroofline.workload.attention.load_attention_mix` reads.

The script drafted on 2026-11-17 (`Project/phase4-prep/measure_attention.py`: prefill positions, three small models) is the starting point; it is extended to real decode steps, the models of Section 3 and the outputs above.

### 2.4 Sparse-read accuracy and page overlap

Quest's selection rule (per-page minimum and maximum keys, the page score as the upper bound of q·k, the top pages up to the token budget, the first two layers dense) is implemented in PyTorch inside the same hooks, so that it applies to every model without Quest's model-specific kernels. Per step and head:

- the attention mass the Quest selection misses against the oracle page top-K;
- the overlap of the selected pages with those of the previous step (and of the steps before it), as a share of the budget;
- task accuracy with the selection applied, at budgets of 1,024, 2,048 and 4,096 tokens, against dense attention.

### 2.5 KV bit-error tolerance

Bit errors are injected into the stored KV in Hugging Face, before each attention read, at rates from 10⁻¹² to 10⁻³ per bit:

- **main case:** independent random flips in every bit, in BF16 KV and in INT4 KV;
- **structured cases:** flips confined to the sign and exponent bits (the bits whose errors cost most), and whole-word errors, as left by an ECC word that is detected but not corrected.

Accuracy is the perplexity change on long documents for the fine-grained sweep, and the score kept on long-context tasks (needle retrieval and RULER or LongBench subsets) at the rates around the threshold. The tolerated rate is the largest at which the score kept stays at least 0.98 (0.95 and 0.99 as sensitivity), with run-to-run noise measured from repeated error-free runs. The many runs use the small models; the tolerated rate is then checked at a few points on the larger models.

## 3. Models, hardware and software

| Model | Why | Fits |
|---|---|---|
| Llama-3-8B | Dense GQA reference model of Phases 2 and 3; the validation model of the baseline spec | 16 GB: 2–4 RTX 2080 Ti on one Ada node, or the DGX Spark |
| Qwen3-30B-A3B | MoE reference model, measured directly | 61 GB in BF16: the DGX Spark only (an Ada job has at most 4 × 11 GB) |
| DeepSeek-V2-Lite (16B) | MLA, the small member of DeepSeek-V3's family | 32 GB in BF16: the DGX Spark (4 RTX 2080 Ti would leave too little room for long-context KV) |
| Qwen3-Next-80B-A3B | Hybrid reference model (optional) | About 80 GB in FP8, on the DGX Spark |
| Qwen2.5-0.5B, Qwen2.5-1.5B or Llama-3.2-1B | Small dense models for the error-tolerance sweeps (hundreds of runs) | One RTX 2080 Ti (or 1080 Ti for error sweeps); the local RTX 3050 for development |

- **Hardware.**
  - **Ada cluster, RTX 2080 Ti nodes** (`u22` partition, `--constraint=2080ti`): Turing (compute capability 7.5), 11 GB of GDDR6 at about 616 GB/s per GPU, FP16 tensor cores and no BF16, up to 4 GPUs per job without NVLink (QoS `medium`: 4 GPUs, 40 CPUs, 125 GB, 4 days per user). Efficiency and power runs with vLLM in FP16, and the instrumented Hugging Face runs (attention, overlap, error sweeps) of the small models and Llama-3-8B. The untagged `u22` nodes are GTX 1080 Ti (Pascal, compute capability 6.1), which vLLM does not support; they are used only for error sweeps if the 2080 Ti nodes are busy. The `ihub` (RTX 3080 Ti) and `plafnet2` and `rrc` (RTX 3090) partitions are restricted to other accounts.
  - **DGX Spark** (shared, mostly free): 128 GB of unified LPDDR5X at 273 GB/s, BF16. Efficiency and power runs with vLLM for every model, and the instrumented runs of the models above 11 GB per GPU (Qwen3-30B-A3B, DeepSeek-V2-Lite, the optional Qwen3-Next-80B-A3B). Long runs are split into short batches, since the machine is shared.
  - The local RTX 3050 (4 GB) is for development only.
- **Software.** vLLM for timing and power; Hugging Face transformers for attention statistics, Quest emulation and error injection. Versions are pinned in a requirements file for the measurement scripts, separate from the model package, which keeps no dependencies.
- **Data.** Measured results (summaries, fitted parameters, per-point timings and power) are committed as CSV under `data/measurements/` with the GPU, software versions and date; raw attention tensors are not committed.

## 4. Model extension

1. **Efficiency per regime.** `HardwareConfig.efficiency` (and the three-tier `Design.efficiency`) becomes a regime-dependent factor: η_w, η_kv and η_c for steps whose summed bound is set by weight traffic, KV traffic or compute. With all three equal to 1 every earlier output is unchanged. The calibrated case uses, per regime, the mean of the two devices' fitted η with the device spread (and the fit's own uncertainty) as the low and high values, checked against the published H100 and A100 measurements.
2. **Energy parameters.** A calibrated parameter set beside `NOMINAL` in `kvroofline/cost/params.py`, with the fitted compute energy per FLOP, energy per byte and static power, each with the fit's uncertainty as its low and high values.
3. **Measured attention.** Measured per-head shapes enter through `load_attention_mix`, for the attention-model cases of Section 4.5 and the hot-KV placement of Phase 3, replacing the thresholds on α with measured values where a model was measured.
4. **Quest-selected pages on chip.** A fifth three-tier placement: tier 0 holds the pages selected at the previous step, so the share of reads served on chip is the measured overlap; evaluated in the three-tier maps of Phase 3.
5. **Error tolerance in the fit.** The measured tolerated rate replaces the input range of 10⁻¹⁵ to 10⁻⁶ in the error-rate measure of the fit matrix, per KV format.
6. **Regression.** With the nominal parameters, η = 1 and no measured inputs, every output of Phases 0 to 3 is unchanged (byte-identical, `scripts/regression/`).

## 5. Derivations

- **Efficiency.** The calibrated step time is t = max(t_comp/η_c, t_mem/η_r), with η_r the factor of the step's memory regime; the predicted-over-measured ratio per point gives η, and the spread over the points of one regime gives its uncertainty.
- **Energy split.** E_step = e_op F + e_byte B + P_static t, solved by least squares over the measured points; the residual is reported.
- **Attention.** The fitted α per head gives the missed mass of any budget through the Phase 0 model; the measured and fitted missed mass are compared, and the share of heads above the thresholds of Section 4.5 (α ≥ 1.43 to 1.61 for 1 % missed at 1K tokens) is reported.
- **Overlap placement.** With Quest the KV reads are the selected pages, so if a share o of them was also selected at the previous step and kept on chip, tier 0 serves h = o of the KV reads (the dense first layers excepted), and the hot-KV form of Phase 3, G = (1 + ρ)/(1 + ρ − hρ_kv(1 − 1/q)), gives the gain; its inverse gives the overlap needed for a gain of 1.2. Tier 0 must hold the selected pages of every head and request, which bounds the batch and budget for which the placement fits.
- **ECC requirement.** For a technology with raw rate p and a code correcting t errors per word of n bits, the residual rate is about C(n, t + 1) p^(t+1); the smallest t that brings it below the tolerated rate gives the ECC overhead each technology needs for KV.

## 6. Sources

- **Efficiency checks:** Chen 2026, SLIM and FlashDecoding++ (decode step times on H100 and A100), as named in the baseline spec.
- **Tasks:** LongBench and RULER (long-context question answering, summarisation, code, retrieval), and public-domain book text; each with its licence recorded in `docs/references.md`.
- **Quest:** Tang et al., 2024, for the selection rule.
- **Models:** the Hugging Face checkpoints of Section 3, with their licences.

## 7. Runs and analysis

1. **Efficiency and power runs** on each available GPU: the grid of Section 2.1, with power sampled throughout.
2. **Attention and overlap runs:** every model of Section 3, the tasks and contexts of Section 2.3, with oracle and Quest selections recorded.
3. **Accuracy runs:** dense, Quest at three budgets, and the error-injection sweep of Section 2.5.
4. **Fits:** η per regime, the energy split, the per-head attention shapes, the overlap distribution, the tolerated error rates.
5. **Calibrated case:** the key tables and maps of Phases 1 to 3 rerun with the calibrated parameters and measured inputs, beside the nominal ones; `results.md` reports which conclusions move.

## 8. Verification

1. **Regression.** Every output of Phases 0 to 3 is unchanged with the nominal parameters.
2. **Limiting cases.** η_w = η_kv = η_c = 1 gives the uncalibrated model; the fitted energy split reproduces the measured energy of the fitting points; the Quest emulation with a budget at least the context equals dense attention; error injection at rate 0 equals the error-free run.
3. **Held-out points.** The efficiency and energy fits are checked on measured points not used in the fit; the error is reported per regime.
4. **Independent checks.** The fitted η against the published H100 and A100 decode measurements; the oracle missed mass against the drafted script's prefill-position estimates; the Quest emulation's selection against the reference implementation on a model it supports.
5. **Noise.** Every accuracy number with its run-to-run spread from repeated error-free runs; a tolerated rate is reported only where the score kept crosses 0.98 by more than the noise.

## 9. Deliverables

1. **Measurement scripts** (timing and power, attention and overlap, error injection) with a pinned requirements file and instructions for the Ada cluster and the DGX Spark.
2. **Measured data** under `data/measurements/`, with a generated reference document (`docs/phase4-measurements.md`).
3. **Code:** efficiency per regime, the calibrated parameter set, measured attention shapes, the overlap placement, the tolerated rate in the fit matrix.
4. **Calibrated case:** the reruns of Section 7 item 5.
5. **Verification report:** the results of Section 8.
6. **Answers:** the questions of Section 1 in a section of `results.md`, each with the measurement and the number that confirms it.

## 10. Decisions

Agreed with Joanna on 2026-11-21 (options were presented for each):

| Decision | Choice |
|---|---|
| Scope | All four measurements (efficiency, attention statistics, Quest page overlap, KV bit-error tolerance), plus energy calibration from GPU power; order: efficiency and attention first, overlap from the same runs, error tolerance last |
| Hardware | Ada's RTX 2080 Ti nodes and the DGX Spark: efficiency and power measured on both (two rooflines; η per device against each device's own peaks, never pooled raw times; single-GPU points in the fit); instrumentation on the 2080 Ti nodes, the large models on the Spark; the local RTX 3050 for development. Checked on Ada: 2080 Ti nodes usable with the `research` account, 1080 Ti nodes lack vLLM support, the 3080 Ti and 3090 partitions are restricted |
| Efficiency source | Own runs on the available GPUs, checked against published H100 and A100 measurements |
| Efficiency form | One η per regime (weight-traffic-bound, KV-traffic-bound, compute-bound) |
| Models | Llama-3-8B, Qwen3-30B-A3B, DeepSeek-V2-Lite, small dense models for the error sweeps; Qwen3-Next-80B-A3B in FP8 optional |
| Software | vLLM for timing and power; Hugging Face transformers for attention, Quest emulation and error injection |
| Workloads | Real long-context tasks (LongBench, RULER) and book text, 4K to 32K for every model and up to 128K where memory allows, decoding real answers |
| Error model | Independent random flips in BF16 and INT4 KV as the main case; sign and exponent bits only, and whole-word errors, as sensitivity cases |
| Accuracy | Perplexity change for the fine-grained sweep, long-context task scores at the thresholds |
| Tolerated rate | Score kept 0.98 (0.95 and 0.99 as sensitivity), the threshold of the published accuracy range |
| Feeding back | A calibrated case beside the nominal results; outputs of Phases 0 to 3 stay byte-identical |

Proposed in drafting and confirmed by Joanna on 2026-11-21:

| Decision | Choice | Alternatives considered |
|---|---|---|
| Quest | The selection rule implemented in PyTorch inside the attention hooks | Quest's own kernels (support few models and would need porting per architecture) |
| Code location | Measurement scripts in `measurements/` with their own pinned requirements; fitted values read by the model package from committed CSV | Adding torch and vLLM to the package (breaks its no-dependency rule) |
| GPU independence | Predictions use each measured GPU's own peaks, so η is a share of each device's own roofline and the two devices can be compared | Comparing raw step times across devices (meaningless across different peaks) |
| Calibrated η | Mean of the two devices per regime, spread as low and high, checked against published H100 and A100 numbers | One device's value only (would tie the baseline's η to one unrelated GPU) |

## 11. Open questions

Questions found during implementation are added here.

## 12. Outside the scope of Phase 4

- Figures, the per-regime configuration and the final recommendations: Phase 5.
- Prefill measurements and multi-GPU communication (multi-chip results remain upper bounds with ideal scaling).
- Training or fine-tuning models to tolerate errors or sparse reads.
- Measuring memory technologies other than the GPUs' own memories (the Phase 3 technology values stay literature values).
