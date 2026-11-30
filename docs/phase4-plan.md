# Phase 4: Calibration and Measurement

Project context and status: [`MAIN.md`](../MAIN.md). Previous phase: [`phase3-plan.md`](phase3-plan.md), results in Section 4.10 of [`results.md`](../results.md).

Status: **Done in reduced scope** (2026-11-30): decode efficiency η from published measurements only, fed into the model as a calibrated case (Section 10, "Chosen scope"). The energy split, attention statistics, page overlap and KV bit-error tolerance were not measured. Sections 2 to 9 describe the full option 3 and remain the plan for that work.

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

Decode step time is measured with vLLM (production kernels, paged KV with 16-token blocks, as the Phase 3 maps assume) on the DGX Spark (Section 3), over a grid of batch sizes and contexts chosen to place points in each regime of the model: weight-traffic-bound (short context, small batch), KV-traffic-bound (long context, large batch) and, where the GPU allows, compute-bound (large batch). Per point: median step time over warm decode steps, with prefill excluded. The model's prediction uses the measured GPU's own peak bandwidth, peak FLOPs and capacity, so the measurement does not depend on which GPU is available. The efficiency of a point is its predicted roofline time over its measured time, on the Spark's own roofline; one η is fitted per regime (Section 4). Every model of Section 3 fits on the Spark's single GPU, so every point enters the fit and no tensor parallelism (which the model does not represent) is involved. Timing runs need the Spark to themselves: another job on the machine shares the 273 GB/s and would slow the measured steps, so the timing script refuses to start while another process uses the GPU.

Published decode measurements on H100 and A100 (Chen 2026, SLIM, FlashDecoding++, named in `docs/baseline_spec.md`) are the second, independent estimate: η is a dimensionless share of each device's own peak, so the published step times are converted to η on their own GPU's roofline and compared with the Spark's, never as raw times. Similar values on LPDDR5X and HBM are evidence that η belongs to the decode kernels and carries over to the H100-class baseline; the difference widens the uncertainty of the calibrated case (Section 4).

### 2.2 Energy

Board power is sampled through NVML during the timing runs. Energy per step is regressed on the step's FLOPs, bytes read from memory and step time, giving the compute energy per FLOP, the energy per byte moved and the static power of the measured GPU; these are compared with the cost parameters of `kvroofline/cost/params.py` (the compute energy of 0.71 pJ/FLOP is the value expected to fall). On the Spark, NVML reports the GB10's GPU power (4.2 W idle, read on 2026-11-21), which most likely excludes the LPDDR5X; the first run checks what the reading covers (idle against a bandwidth-only load). If it excludes the memory, the fitted energy per byte is the GPU-side share only, and the memory's own energy per byte keeps its literature value.

### 2.3 Attention statistics

Measured in Hugging Face transformers, where each attention call can be hooked. Inputs are real long-context tasks (LongBench and RULER: question answering, summarisation, code, retrieval) and book text, at 4K to 32K tokens for every model and up to 128K where memory allows. The model decodes the task's answer, and the attention of every query head at each decode step is summarised:

- missed mass of the oracle token top-K and of the oracle 16-token-page top-K, for K = 256 to 4,096;
- effective tokens N_eff = 1 / Σ p², the mass on the first 4 tokens (sinks) and on the last 64 (recent window);
- the fit of the Phase 0 attention model (sink share, recent share, power-law exponent α) per head, written to the CSV format that `kvroofline.workload.attention.load_attention_mix` reads.

A preliminary script (prefill positions, three small models) is the starting point; it is extended to real decode steps, the models of Section 3 and the outputs above.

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

| Model | Why | Memory on the Spark (BF16) | Priority |
|---|---|---|---|
| Llama-3.2-1B | Small dense model: every measurement, and the hundreds of error-tolerance runs | 2.3 GiB of weights, 32 KiB of KV per token (4 GiB at 128K) | Core |
| Llama-3-8B | Dense GQA reference model of Phases 2 and 3; the validation model of the baseline spec | 15 GiB of weights, 128 KiB per token (16 GiB at 128K) | Core |
| DeepSeek-V2-Lite (16B) | MoE and MLA, the small member of DeepSeek-V3's family; the only measured MoE if the 30B model is skipped | 29 GiB of weights; 30 KiB per token in vLLM, about 270 KiB in Hugging Face (which expands the latent cache), so its instrumented runs stop at 32K | Recommended, after the core |
| Qwen3-30B-A3B | MoE reference model, measured directly | 57 GiB of weights, 96 KiB per token; 70–100 GB during runs | Optional, if Spark time allows |

- **Hardware.**
  - **DGX Spark** (shared; the only measurement device): GB10, 128 GB of unified LPDDR5X at 273 GB/s shared with the CPU (about 110–115 GB usable), BF16. All runs: efficiency and power with vLLM, and the instrumented Hugging Face runs (attention, overlap, error sweeps). Every vLLM run sets `--gpu-memory-utilization` to its own need (vLLM otherwise reserves 90 % of the memory at start); timing runs need the machine to themselves (Section 2.1), while accuracy-only runs can share it when memory allows.
  - **Ada cluster, RTX 2080 Ti nodes** (fallback, if the Spark is unavailable for long or its software fails; `u22` partition, `--constraint=2080ti`): Turing (compute capability 7.5), 11 GB of GDDR6 at about 616 GB/s per GPU, FP16 tensor cores and no BF16, up to 4 GPUs per job without NVLink (QoS `medium`: 4 GPUs, 40 CPUs, 125 GB, 4 days per user). Only single-GPU points would enter the fit (Llama-3.2-1B; Llama-3-8B needs 2–4 GPUs). The untagged `u22` nodes are GTX 1080 Ti (Pascal, compute capability 6.1), which vLLM does not support. The `ihub` (RTX 3080 Ti) and `plafnet2` and `rrc` (RTX 3090) partitions are not available.
  - The local RTX 3050 (4 GB) is for development only.
- **Software.** vLLM for timing and power; Hugging Face transformers for attention statistics, Quest emulation and error injection. Versions are pinned in a requirements file for the measurement scripts, separate from the model package, which keeps no dependencies.
- **Data.** Measured results (summaries, fitted parameters, per-point timings and power) are committed as CSV under `data/measurements/` with the GPU, software versions and date; raw attention tensors are not committed.

## 4. Model extension

1. **Efficiency per regime.** `HardwareConfig.efficiency` (and the three-tier `Design.efficiency`) becomes a regime-dependent factor: η_w, η_kv and η_c for steps whose summed bound is set by weight traffic, KV traffic or compute. With all three equal to 1 every earlier output is unchanged. The calibrated case uses, per regime, the Spark's fitted η, with low and high values covering both the fit's own uncertainty and the η derived from the published H100 and A100 measurements (Section 11).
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

1. **Efficiency and power runs** on the Spark: the grid of Section 2.1, with power sampled throughout.
2. **Attention and overlap runs:** every model of Section 3, the tasks and contexts of Section 2.3, with oracle and Quest selections recorded.
3. **Accuracy runs:** dense, Quest at three budgets, and the error-injection sweep of Section 2.5.
4. **Fits:** η per regime, the energy split, the per-head attention shapes, the overlap distribution, the tolerated error rates.
5. **Calibrated case:** the key tables and maps of Phases 1 to 3 rerun with the calibrated parameters and measured inputs, beside the nominal ones; `results.md` reports which conclusions move.

**Estimated Spark time** (GPU hours, from the GB10's bandwidth and compute; uncertain by about ±50 % until the first test run, which replaces these numbers):

| Runs | Llama-3.2-1B | Llama-3-8B | DeepSeek-V2-Lite | Qwen3-30B-A3B |
|---|---|---|---|---|
| Efficiency and power (vLLM, machine to itself) | 2 | 4 | 3 | 4 |
| Attention, overlap and Quest accuracy (Hugging Face) | 4 | 8 | 6 | 8 |
| Error tolerance (full sweep on the 1B model, checks on the 8B) | 7 | 3 | – | – |
| **Total** | **13** | **15** | **9** | **12** |

The core (Llama-3.2-1B and Llama-3-8B) is about 28 hours, in runs of 2–4 hours; DeepSeek-V2-Lite adds about 9 and Qwen3-30B-A3B about 12. Only the efficiency runs (6–9 hours for the core) need the machine to themselves; the rest uses at most about 40 GB at 32K and can share the Spark when memory allows.

## 8. Verification

1. **Regression.** Every output of Phases 0 to 3 is unchanged with the nominal parameters.
2. **Limiting cases.** η_w = η_kv = η_c = 1 gives the uncalibrated model; the fitted energy split reproduces the measured energy of the fitting points; the Quest emulation with a budget at least the context equals dense attention; error injection at rate 0 equals the error-free run.
3. **Held-out points.** The efficiency and energy fits are checked on measured points not used in the fit; the error is reported per regime.
4. **Independent checks.** The fitted η against the published H100 and A100 decode measurements; the oracle missed mass against the preliminary script's prefill-position estimates; the Quest emulation's selection against the reference implementation on a model it supports.
5. **Noise.** Every accuracy number with its run-to-run spread from repeated error-free runs; a tolerated rate is reported only where the score kept crosses 0.98 by more than the noise.

## 9. Deliverables

1. **Measurement scripts** (timing and power, attention and overlap, error injection) with a pinned requirements file and instructions for the DGX Spark (and the Ada cluster as fallback).
2. **Measured data** under `data/measurements/`, with a generated reference document (`docs/phase4-measurements.md`).
3. **Code:** efficiency per regime, the calibrated parameter set, measured attention shapes, the overlap placement, the tolerated rate in the fit matrix.
4. **Calibrated case:** the reruns of Section 7 item 5.
5. **Verification report:** the results of Section 8.
6. **Answers:** the questions of Section 1 in a section of `results.md`, each with the measurement and the number that confirms it.

## 10. Decisions

Decisions of the plan:

| Decision | Choice |
|---|---|
| Scope | All four measurements (efficiency, attention statistics, Quest page overlap, KV bit-error tolerance), plus energy calibration from GPU power; order: efficiency and attention first, overlap from the same runs, error tolerance last (pending, see below) |
| Efficiency source | Own runs on the measurement device (Section 3), checked against published H100 and A100 measurements |
| Efficiency form | One η per regime (weight-traffic-bound, KV-traffic-bound, compute-bound) |
| Software | vLLM for timing and power; Hugging Face transformers for attention, Quest emulation and error injection |
| Workloads | Real long-context tasks (LongBench, RULER) and book text, 4K to 32K for every model and up to 128K where memory allows, decoding real answers |
| Error model | Independent random flips in BF16 and INT4 KV as the main case; sign and exponent bits only, and whole-word errors, as sensitivity cases |
| Accuracy | Perplexity change for the fine-grained sweep, long-context task scores at the thresholds |
| Tolerated rate | Score kept 0.98 (0.95 and 0.99 as sensitivity), the threshold of the published accuracy range |
| Feeding back | A calibrated case beside the nominal results; outputs of Phases 0 to 3 stay byte-identical |

Design decisions, with the alternatives considered:

| Decision | Choice | Alternatives considered |
|---|---|---|
| Quest | The selection rule implemented in PyTorch inside the attention hooks | Quest's own kernels (support few models and would need porting per architecture) |
| Code location | Measurement scripts in `measurements/` with their own pinned requirements; fitted values read by the model package from committed CSV | Adding torch and vLLM to the package (breaks its no-dependency rule) |
| GPU independence | Predictions use each measured GPU's own peaks, so η is a share of each device's own roofline and can be compared with the η derived from the published H100 and A100 measurements | Comparing raw step times across devices (meaningless across different peaks) |

Hardware and models:

| Decision | Choice | Reason |
|---|---|---|
| Models | Qwen3-Next-80B-A3B dropped; Qwen3-30B-A3B optional; Llama-3.2-1B and Llama-3-8B the core, DeepSeek-V2-Lite recommended after them | Spark time is limited because the machine is shared; the hybrid reference model stays analytical |
| Devices | One device for all runs, for continuity (one environment) | Two devices would only be a cross-check, not a requirement of the fit; the published H100 and A100 numbers remain as the second estimate |

**Pending (raised 2026-11-21): the scope, that is how much to measure by own runs.** Phase 4 goes beyond the problem statement, and Phases 0 to 3 stand without it; running models only makes the model's inputs more trustworthy. Until the scope is chosen, no measurement software is set up on the Spark.

| Measurement | From published work | Own run needed |
|---|---|---|
| Decode efficiency η | Mostly: published H100 and A100 decode timings, on the baseline's own class of hardware, but with few points per regime and no control over the grid | vLLM on the Spark (the hardest setup) |
| Energy split | Partly: published power measurements of H100 inference | vLLM on the Spark, whose power reading most likely excludes the memory (Section 2.2) |
| Attention concentration | Partly: Quest and attention-sink papers report the attention mass captured by a token budget, but not per head in the model's format | Hugging Face only; cheap on a 1B model |
| Quest page overlap between steps | Essentially nothing published is known | Hugging Face only; cheap |
| KV bit-error tolerance | General bit-flip studies of neural networks, little on KV specifically | Hugging Face only; cheap |

| Option | What runs | Time | What is lost |
|---|---|---|---|
| 1. Literature only | Nothing; η and energy from published numbers, attention and error tolerance from published results with wide ranges | About 1 week | The page-overlap question goes unanswered; the error tolerance rests on weak sources |
| 2. Hybrid (recommended) | η and energy from published H100 and A100 data; attention, overlap and error tolerance measured in Hugging Face on Llama-3.2-1B (PyTorch and transformers, no vLLM; about 10 GPU hours, on the local RTX 3050 up to about 8K context or briefly on the Spark for longer contexts) | About 1–1.5 weeks | No own timing runs, so no held-out check of η; the compute-bound regime may have few published points (short Spark runs only for a regime with too few points). First step: count the usable published points (batch, context and step time all stated) |
| 3. Full revised plan | Everything in Sections 2 to 7 on the Spark with vLLM | About 2–3 weeks | Nothing; costs the vLLM installation on the GB10, exclusive Spark time for the timing runs and Llama-3-8B |

The recommendation keeps the three measurements only an own run can give (overlap, attention in the model's format, error tolerance) and drops what costs most time and risk, while taking η from the baseline-class hardware instead of one unrelated device.

**Chosen scope (2026-11-30): decode efficiency from published measurements only**, because the presentation is on 4 December. Own timing runs in Hugging Face were also set aside: published batch-1 decode in Hugging Face eager reaches only 0.19 to 0.31 of the roofline bound on H100 and A100, which reflects kernel-launch overhead rather than memory (Chen 2026), so such runs would not calibrate the production case.

- **Source.** 381 published decode measurements from four papers (Chen 2026, arXiv:2605.30571; SLIM, arXiv:2607.29575; FlashDecoding++, arXiv:2311.01282; Recasens 2025, arXiv:2503.08311), each converted to η as the model's roofline step time on the paper's own GPU over the measured step time (`data/measurements/eta_literature.csv`; tiers: A printed, B read from a figure, B2 derived, C ambiguous batch or context). No point exceeds η = 1.
- **Values.** For production decode kernels (vLLM, TensorRT-LLM, FlashDecoding++): weight traffic η_w = 0.70 (0.55 to 0.84), from 67 weight-traffic-bound points; KV traffic η_kv = 0.65 (0.48 to 0.90), from four FlashDecoding++ points at batch 8 or less, the upper value from attention kernels reaching 87 to 96 % of peak bandwidth; compute η_c = 0.70, set equal to η_w because no published decode point is compute-bound. The KV value is the weakest of the three.
- **Form.** Memory time is the weight-class bytes over η_w times the bandwidth plus the KV-class bytes over η_kv times the bandwidth, per tier, and compute time is the FLOPs over η_c times the peak: the continuous form of one η per regime (`kvroofline/memory/efficiency.py`). Regimes stay labelled by the byte ratio ρ.
- **Attention concentration and page overlap, from existing captures.** Decode-step attention captured earlier on the Spark (Llama-3.2-3B and Qwen3-4B, 8K and 32K tokens, 16 steps, one needle prompt; `measurements/`) gives the missed mass, α and the overlap of the oracle page selection between steps (`data/measurements/`). The selection is the oracle top pages, not Quest's own rule.
- **Not done.** The energy split and KV bit-error tolerance; the questions of Section 1 other than the first stay open, and the corresponding results of Phases 0 to 3 keep their stated ranges.

## 11. Open questions

Questions found during implementation are added here.

1. **Which single device** (2026-11-21). Options: the DGX Spark or Ada's RTX 2080 Ti nodes. **Chosen: the DGX Spark**, with Ada as fallback. On the Spark every model fits on one GPU, so every point enters the η fit (on Ada, Llama-3-8B needs 2–4 GPUs with tensor parallelism and would be a check only, and DeepSeek-V2-Lite and Qwen3-30B-A3B would not run); runs start directly, with no queue; BF16 and current kernels are supported (Turing has no BF16 and no FlashAttention 2). What is lost: Ada's board power includes its GDDR6, while the Spark's GPU reading most likely excludes the LPDDR5X (Section 2.2), so the memory side of the energy split is weaker; and timing runs must wait for the shared Spark to be free.
2. **Calibrated η from one device** (2026-11-21). Options: the Spark's η with the published values as a check only; the mean of the Spark's η and the published values; the Spark's η with low and high values covering both its fit uncertainty and the published values. **Chosen: the last**, which keeps the measured value as the centre and shows the device dependence as uncertainty instead of hiding it. The published papers give few points, so averaging with them would weight a handful of points like a full grid.
3. **Order of the models** (2026-11-21). Llama-3.2-1B first (scripts proven on a small model, and the error sweeps), then Llama-3-8B, then DeepSeek-V2-Lite, then Qwen3-30B-A3B if Spark time allows. DeepSeek-V2-Lite is kept ahead of the 30B model because it covers both MoE and MLA at half the memory.
4. **Software installation on the Spark** (2026-11-21; Spark: driver 580, CUDA 13.0, Python 3.12, Docker 29). Options: pip-installing vLLM and PyTorch in a virtual environment; NVIDIA's vLLM container from NGC; a rootless container tool, if installed. The container was the first choice (built and tested for the GB10 and CUDA 13), but running it needs membership of the `docker` group, which grants root-equivalent access and is not available without administrator rights. **Chosen: a separate virtual environment** with pip-installed vLLM, PyTorch and transformers, pinned in the requirements file; it needs no administrator and leaves the other environments on the machine untouched. Because pip builds may lack the GB10's kernels or fall back to slower ones, which would bias the measured η, the setup checks that the GPU's compute capability (12.1) is in the build's architecture list, and a PyTorch memory-copy test must reach most of the 273 GB/s before timing runs count. The existing Hugging Face cache is reused. Because the Spark's memory is unified, `nvidia-smi` does not report memory use: the scripts read free memory from the operating system, and the check before a timing run looks for other compute processes (type C), ignoring the desktop's graphics processes.

## 12. Outside the scope of Phase 4

- Figures, the per-regime configuration and the final recommendations: Phase 5.
- Measuring the hybrid reference model (Qwen3-Next-80B-A3B): its results stay analytical.
- Prefill measurements and multi-GPU communication (multi-chip results remain upper bounds with ideal scaling).
- Training or fine-tuning models to tolerate errors or sparse reads.
- Measuring memory technologies other than the GPUs' own memories (the Phase 3 technology values stay literature values).
