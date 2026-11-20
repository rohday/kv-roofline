# Phase 2 model configurations

Reference for Phase 2 ([`phase2-plan.md`](phase2-plan.md), Section 2.1). Every value is computed from the model's Hugging Face `config.json` (raw files in [`../data/model_configs/`](../data/model_configs/), sources in `_sources.json`), fetched on 2026-11-20. Regenerate with `python scripts/model_configs/fetch.py`, then `count_params.py` and `report.py` in the same folder; this file is generated, so edit `report.py` rather than this file.

**Checks.** Parameter counts are computed from each configuration by architecture-specific formulas and compared with the parameter total that Hugging Face reports for the same checkpoint (`safetensors.total`). Eighteen of the twenty-two match exactly; the four differences are parts of the checkpoint that are not the language model (vision encoder, multi-token-prediction modules) and are explained per model. Active parameters are compared with the model cards, which round and some of which exclude the input embedding table.

## 1. Sources

| Model | Repository used | Reason |
|---|---|---|
| Llama-3.2-1B | `unsloth/Llama-3.2-1B` | official repository gated (401); ungated copy of the same configuration |
| Llama-3.2-3B | `unsloth/Llama-3.2-3B` | official repository gated (401); ungated copy of the same configuration |
| Llama-3-8B | `unsloth/llama-3-8b` | official repository gated (401); ungated copy of the same configuration |
| Llama-3.1-8B | `unsloth/Meta-Llama-3.1-8B` | official repository gated (401); ungated copy of the same configuration |
| Llama-3-70B | `NousResearch/Meta-Llama-3-70B` | official repository gated (401); ungated copy of the same configuration |
| Llama-3.1-70B | `unsloth/Meta-Llama-3.1-70B` | official repository gated (401); ungated copy of the same configuration |
| Llama-3.1-405B | `NousResearch/Hermes-3-Llama-3.1-405B` | official repository gated; same architecture (see notes) |
| Qwen2.5-14B | `Qwen/Qwen2.5-14B` | official |
| Llama-2-7B | `NousResearch/Llama-2-7b-hf` | official repository gated (401); ungated copy of the same configuration |
| Phi-3-mini-128K | `microsoft/Phi-3-mini-128k-instruct` | official |
| Mistral-7B-v0.1 | `mistralai/Mistral-7B-v0.1` | official |
| Gemma-2-9B | `unsloth/gemma-2-9b` | official repository gated (401); ungated copy of the same configuration |
| Gemma-3-4B | `unsloth/gemma-3-4b-pt` | official repository gated (401); ungated copy of the same configuration |
| Gemma-3-27B | `unsloth/gemma-3-27b-pt` | official repository gated (401); ungated copy of the same configuration |
| Mixtral-8x7B | `mistralai/Mixtral-8x7B-v0.1` | official |
| Qwen3-30B-A3B | `Qwen/Qwen3-30B-A3B` | official |
| Qwen3-235B-A22B | `Qwen/Qwen3-235B-A22B` | official |
| gpt-oss-120b | `openai/gpt-oss-120b` | official |
| DeepSeek-V2-Lite | `deepseek-ai/DeepSeek-V2-Lite` | official |
| DeepSeek-V3 | `deepseek-ai/DeepSeek-V3` | official |
| Jamba-v0.1 | `ai21labs/Jamba-v0.1` | official repository gated; same architecture (see notes) |
| Qwen3-Next-80B-A3B | `Qwen/Qwen3-Next-80B-A3B-Instruct` | official |

## 2. Architecture

| Model | Attention | Layers | d_model | Heads / KV heads / head dim | Feed-forward | Native context | Tied embeddings |
|---|---|---|---|---|---|---|---|
| Llama-3.2-1B | GQA | 16 | 2048 | 32 / 8 / 64 | dense | 131,072 | yes |
| Llama-3.2-3B | GQA | 28 | 3072 | 24 / 8 / 128 | dense | 131,072 | yes |
| Llama-3-8B | GQA | 32 | 4096 | 32 / 8 / 128 | dense | 8,192 | no |
| Llama-3.1-8B | GQA | 32 | 4096 | 32 / 8 / 128 | dense | 131,072 | no |
| Llama-3-70B | GQA | 80 | 8192 | 64 / 8 / 128 | dense | 8,192 | no |
| Llama-3.1-70B | GQA | 80 | 8192 | 64 / 8 / 128 | dense | 131,072 | no |
| Llama-3.1-405B | GQA | 126 | 16384 | 128 / 8 / 128 | dense | 131,072 | no |
| Qwen2.5-14B | GQA | 48 | 5120 | 40 / 8 / 128 | dense | 131,072 | no |
| Llama-2-7B | MHA | 32 | 4096 | 32 / 32 / 128 | dense | 4,096 | no |
| Phi-3-mini-128K | MHA | 32 | 3072 | 32 / 32 / 96 | dense | 131,072 | no |
| Mistral-7B-v0.1 | GQA | 32 | 4096 | 32 / 8 / 128 | dense | 32,768 | no |
| Gemma-2-9B | GQA local-global | 42 | 3584 | 16 / 8 / 256 | dense | 8,192 | yes |
| Gemma-3-4B | GQA local-global | 34 | 2560 | 8 / 4 / 256 | dense | 131,072 | yes |
| Gemma-3-27B | GQA local-global | 62 | 5376 | 32 / 16 / 128 | dense | 131,072 | yes |
| Mixtral-8x7B | GQA | 32 | 4096 | 32 / 8 / 128 | MoE (8 routed, top-2) | 32,768 | no |
| Qwen3-30B-A3B | GQA | 48 | 2048 | 32 / 4 / 128 | MoE (128 routed, top-8) | 40,960 | no |
| Qwen3-235B-A22B | GQA | 94 | 4096 | 64 / 4 / 128 | MoE (128 routed, top-8) | 40,960 | no |
| gpt-oss-120b | GQA local-global | 36 | 2880 | 64 / 8 / 64 | MoE (128 routed, top-4) | 131,072 | no |
| DeepSeek-V2-Lite | MLA | 27 | 2048 | 16 heads, d_c = 512, d_r = 64 | MoE (64 routed + 2 shared, top-6; first 1 layers dense) | 163,840 | no |
| DeepSeek-V3 | MLA | 61 | 7168 | 128 heads, d_c = 512, d_r = 64 | MoE (256 routed + 1 shared, top-8; first 3 layers dense) | 163,840 | no |
| Jamba-v0.1 | hybrid: 4 attention (GQA) + 28 Mamba | 32 | 4096 | 32 / 8 / 128 | MoE (16 routed, top-2, on 16 of 32 layers) | 262,144 | no |
| Qwen3-Next-80B-A3B | hybrid: 12 gated attention (GQA) + 36 Gated DeltaNet | 48 | 2048 | 16 / 2 / 256 | MoE (512 routed + 1 shared, top-10) | 262,144 | no |

**Layer groups** (kind: layers × KV elements per token per layer, or recurrent state elements per request per layer):

- **Llama-3.2-1B:** global: 16 × 1,024
- **Llama-3.2-3B:** global: 28 × 2,048
- **Llama-3-8B:** global: 32 × 2,048
- **Llama-3.1-8B:** global: 32 × 2,048
- **Llama-3-70B:** global: 80 × 2,048
- **Llama-3.1-70B:** global: 80 × 2,048
- **Llama-3.1-405B:** global: 126 × 2,048
- **Qwen2.5-14B:** global: 48 × 2,048
- **Llama-2-7B:** global: 32 × 8,192
- **Phi-3-mini-128K:** global: 32 × 6,144
- **Mistral-7B-v0.1:** window 4,096: 32 × 2,048
- **Gemma-2-9B:** window 4,096: 21 × 4,096; global: 21 × 4,096
- **Gemma-3-4B:** window 1,024: 29 × 2,048; global: 5 × 2,048
- **Gemma-3-27B:** window 1,024: 52 × 4,096; global: 10 × 4,096
- **Mixtral-8x7B:** global: 32 × 2,048
- **Qwen3-30B-A3B:** global: 48 × 1,024
- **Qwen3-235B-A22B:** global: 94 × 1,024
- **gpt-oss-120b:** window 128: 18 × 1,024; global: 18 × 1,024
- **DeepSeek-V2-Lite:** latent: 27 × 576
- **DeepSeek-V3:** latent: 61 × 576
- **Jamba-v0.1:** global: 4 × 2,048; recurrent 28 × 155,648 state elements
- **Qwen3-Next-80B-A3B:** global: 12 × 1,024; recurrent 36 × 548,864 state elements

## 3. Parameters

| Model | Total, computed | HF checkpoint total | Difference | Active per token, computed | Active, model card | Read per step at B = 1 | BF16 weights | Chips (192 GB) for BF16 / FP8 weights |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-1B | 1.236B | 1.236B | 0 | 1.24B | = total | 1.24B | 2 GB | 1 / 1 |
| Llama-3.2-3B | 3.213B | 3.213B | 0 | 3.21B | = total | 3.21B | 6 GB | 1 / 1 |
| Llama-3-8B | 8.030B | 8.030B | 0 | 8.03B | = total | 7.50B | 16 GB | 1 / 1 |
| Llama-3.1-8B | 8.030B | 8.030B | 0 | 8.03B | = total | 7.50B | 16 GB | 1 / 1 |
| Llama-3-70B | 70.554B | 70.554B | 0 | 70.55B | = total | 69.50B | 141 GB | 1 / 1 |
| Llama-3.1-70B | 70.554B | 70.554B | 0 | 70.55B | = total | 69.50B | 141 GB | 1 / 1 |
| Llama-3.1-405B | 405.853B | 405.853B | 0 | 405.85B | = total | 403.75B | 812 GB | 8 / 4 |
| Qwen2.5-14B | 14.770B | 14.770B | 0 | 14.77B | = total | 13.99B | 30 GB | 1 / 1 |
| Llama-2-7B | 6.738B | 6.738B | 0 | 6.74B | = total | 6.61B | 13 GB | 1 / 1 |
| Phi-3-mini-128K | 3.821B | 3.821B | 0 | 3.82B | = total | 3.72B | 8 GB | 1 / 1 |
| Mistral-7B-v0.1 | 7.242B | 7.242B | 0 | 7.24B | = total | 7.11B | 14 GB | 1 / 1 |
| Gemma-2-9B | 9.242B | 9.242B | 0 | 9.24B | = total | 9.24B | 18 GB | 1 / 1 |
| Gemma-3-4B | 3.880B | 4.300B | -0.42B (-9.76%) | 3.88B | = total | 3.88B | 8 GB | 1 / 1 |
| Gemma-3-27B | 27.009B | 27.432B | -0.42B (-1.54%) | 27.01B | = total | 27.01B | 54 GB | 1 / 1 |
| Mixtral-8x7B | 46.703B | 46.703B | 0 | 12.88B | not stated in README | 12.75B | 93 GB | 1 / 1 |
| Qwen3-30B-A3B | 30.532B | 30.532B | 0 | 3.35B | 3.3B | 3.04B | 61 GB | 1 / 1 |
| Qwen3-235B-A22B | 235.094B | 235.094B | 0 | 22.19B | 22B | 21.57B | 470 GB | 4 / 2 |
| gpt-oss-120b | 116.829B | 116.829B | 0 | 5.71B | 5.1B | 5.13B | 234 GB | 2 / 1 |
| DeepSeek-V2-Lite | 15.706B | 15.706B | 0 | 2.66B | 2.4B | 2.45B | 31 GB | 1 / 1 |
| DeepSeek-V3 | 671.026B | 684.490B | -13.46B (-1.97%) | 37.55B | 37B | 36.63B | 1342 GB | 8 / 4 |
| Jamba-v0.1 | 51.570B | 51.570B | 0 | 12.11B | 12B | 11.84B | 103 GB | 1 / 1 |
| Qwen3-Next-80B-A3B | 79.674B | 81.325B | -1.65B (-2.03%) | 3.87B | 3B | 3.56B | 159 GB | 1 / 1 |

'Read per step at B = 1' is the active parameters minus the input embedding table when it is not tied to the output head: a decode step reads only the batch's rows of that table. For MoE models it grows with the batch toward the total (plan, Section 5.4). Chips are the smallest of 1, 2, 4, 8 and 16 whose HBM holds the weights alone, with no room for KV.

## 4. KV cache and attention intensity

| Model | KV bytes per token, BF16, all layers | Of which global layers | Window | I_kv in BF16 (FLOP per KV byte) | Recurrent state per request, BF16 |
|---|---|---|---|---|---|
| Llama-3.2-1B | 32.0 KiB | 32.0 KiB | - | 4.0 | - |
| Llama-3.2-3B | 112.0 KiB | 112.0 KiB | - | 3.0 | - |
| Llama-3-8B | 128.0 KiB | 128.0 KiB | - | 4.0 | - |
| Llama-3.1-8B | 128.0 KiB | 128.0 KiB | - | 4.0 | - |
| Llama-3-70B | 320.0 KiB | 320.0 KiB | - | 8.0 | - |
| Llama-3.1-70B | 320.0 KiB | 320.0 KiB | - | 8.0 | - |
| Llama-3.1-405B | 504.0 KiB | 504.0 KiB | - | 16.0 | - |
| Qwen2.5-14B | 192.0 KiB | 192.0 KiB | - | 5.0 | - |
| Llama-2-7B | 512.0 KiB | 512.0 KiB | - | 1.0 | - |
| Phi-3-mini-128K | 384.0 KiB | 384.0 KiB | - | 1.0 | - |
| Mistral-7B-v0.1 | 128.0 KiB | 0.0 KiB | 4,096 | 4.0 | - |
| Gemma-2-9B | 336.0 KiB | 168.0 KiB | 4,096 | 2.0 | - |
| Gemma-3-4B | 136.0 KiB | 20.0 KiB | 1,024 | 2.0 | - |
| Gemma-3-27B | 496.0 KiB | 80.0 KiB | 1,024 | 2.0 | - |
| Mixtral-8x7B | 128.0 KiB | 128.0 KiB | - | 4.0 | - |
| Qwen3-30B-A3B | 96.0 KiB | 96.0 KiB | - | 8.0 | - |
| Qwen3-235B-A22B | 188.0 KiB | 188.0 KiB | - | 16.0 | - |
| gpt-oss-120b | 72.0 KiB | 36.0 KiB | 128 | 8.0 | - |
| DeepSeek-V2-Lite | 30.4 KiB | 30.4 KiB | - | 30.2 | - |
| DeepSeek-V3 | 68.6 KiB | 68.6 KiB | - | 241.8 | - |
| Jamba-v0.1 | 16.0 KiB | 16.0 KiB | - | 4.0 | 8.3 MiB |
| Qwen3-Next-80B-A3B | 24.0 KiB | 24.0 KiB | - | 8.0 | 37.7 MiB |

- **KV bytes per token** count every attention layer at a context within the window. Above the window, a windowed layer stops growing, so only the global-layer column grows with context.
- **MLA** stores the latent and the decoupled key, (d_c + d_r) values per layer, and I_kv assumes weight absorption: H (4 d_c + 2 d_r) / ((d_c + d_r) · 2). DeepSeek-V3's 241.8 FLOP/B is close to the baseline ridge point (295) and above the ridge point at 6 TB/s or more (165 at 6 TB/s, 82 at 12 TB/s).
- **MHA** (Llama-2-7B, Phi-3-mini) has I_kv = 1, the lowest of all models, and the largest KV per token for its size.
- **Recurrent state** is the state-space or delta-rule state plus the convolution state of every recurrent layer, independent of context. In BF16 it equals the KV cache of about 530 tokens for Jamba and about 1,600 tokens for Qwen3-Next. Phase 2 stores the state in BF16 by default; an FP32 state, a sensitivity case, doubles it.

## 5. Notes per model

- **Llama-3-8B:** Existing model. Same shapes as Llama-3.1-8B (native context 8K against 128K).
- **Llama-3-70B:** Existing model. Same shapes as Llama-3.1-70B.
- **Llama-3.1-405B:** Gated; config from NousResearch/Hermes-3-Llama-3.1-405B, a fine-tune with the same architecture. Parameter total equals the 405.85B of Llama-3.1-405B.
- **Qwen2.5-14B:** use_sliding_window is false. Query, key and value projections have biases.
- **Phi-3-mini-128K:** MHA (32 KV heads). The config's sliding_window (262,144) exceeds the context, so no window applies.
- **Mistral-7B-v0.1:** Every layer has a 4,096-token window; no global layer.
- **Gemma-2-9B:** Alternating window (4,096) and global layers, 21 each. Native context 8K.
- **Gemma-3-4B:** Five window layers (1,024 tokens) per global layer. Checkpoint includes a vision encoder (0.42B), not counted.
- **Gemma-3-27B:** Five window layers (1,024 tokens) per global layer. Checkpoint includes a vision encoder (0.42B), not counted.
- **Mixtral-8x7B:** v0.1 has no sliding window.
- **gpt-oss-120b:** Alternating 128-token window and global layers, 18 each; attention sinks. Experts stored in MXFP4 (U8 in the checkpoint); counted as parameters.
- **DeepSeek-V2-Lite:** No query compression (q_lora_rank none). Card's 2.4B active excludes the input embedding table.
- **DeepSeek-V3:** Checkpoint is FP8 (E4M3) with scales and includes one multi-token-prediction module (about 13.5B), not counted: 671.0B main model.
- **Jamba-v0.1:** AI21-Jamba-Mini-1.5 is gated; Jamba-v0.1 used (same 52B / 12B architecture). Attention every 8th layer, MoE every 2nd layer.
- **Qwen3-Next-80B-A3B:** Full (gated) attention every 4th layer, Gated DeltaNet otherwise. Checkpoint includes a multi-token-prediction layer (about 1.65B), not counted.

## 6. Points for the implementation

1. **Weight traffic convention.** Phases 0 and 1 use W = 2N, which counts the whole input embedding table as read every step. For untied models this overstates the weight bytes read (by 6.5% for Llama-3-8B, 0.5B of 8.0B parameters). The table above gives both counts. **Decision (2026-11-20):** Phase 2 keeps W = 2N for continuity, so earlier results stay unchanged; the overstatement is stated as a limitation.
2. **Native context** differs widely (4K for Llama-2-7B, 8K for Gemma-2 and Llama-3, 32K for Mixtral and Mistral, about 40K for the Qwen3 MoE models, 128K to 256K for the rest), as the plan's 'beyond native context' marking anticipates.
3. **Llama-3-8B and Llama-3.1-8B** (and the 70B pair) have identical shapes, so the existing results hold for the 3.1 models, whose native context is 128K.
4. **Precision of released checkpoints.** DeepSeek-V3 is released in FP8 and gpt-oss-120b in MXFP4 for its experts; every other model in BF16 (Llama-2-7B in FP16). Phase 2 uses BF16 for all, with FP8 as the sensitivity case.
