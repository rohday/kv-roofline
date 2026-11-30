# Measured attention of decode steps: page overlap and concentration

`page_overlap.csv` and `attention_concentration.csv`, computed from the attention weights of the decode steps of two
open-weight models at long context. The raw tensors (0.1 to 0.4 GB per capture) are not committed; the scripts that produce
them and the two files are in `measurements/` (`capture_attention.py`, then `page_overlap.py` and `analyze_attention.py`, then
`summarize.py`, with the pinned environment in `measurements/requirements.txt`).

## Captures

- Models, as Hugging Face repository and revision: `unsloth/Llama-3.2-3B-Instruct` at `006f5dcd1393c3add266de40994ba96225e9689d`
  (28 layers, 24 query heads, 8 KV heads) and `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c` (36 layers,
  32 query heads, 8 KV heads). bfloat16 weights, SDPA attention, greedy decoding.
- Prompt: one needle-in-a-haystack prompt per context length, of 8,192 and 32,768 tokens: filler sentences, the sentence "the
  vault code is 7391-QXZ" at 50% depth and the question for the code. Both models answer correctly.
- 16 decode steps per capture. The attention weights of the new token, softmax(q K^T / sqrt(d)) per query head and layer, are
  recomputed from the post-RoPE query and the cached keys; the maximum absolute difference of the recomputed attention output to
  the model's own is 1.5e-2 (Llama) and 6.5e-2 (Qwen3), 0.4% of the largest output value.
- Captured on 2026-11-16 (NVIDIA GB10, torch 2.14.0+cu130, transformers 5.23.0); the overlap summaries were computed on
  2026-11-30 from the captures and reproduce the earlier arrays exactly.

## Files

- `page_overlap.csv`: overlap o_n = |S_t intersect (S_(t-1) union ... union S_(t-n))| / |S_t| of the oracle top-K pages of 16 tokens
  (K = 1,024, 2,048 and 4,096 tokens), in the query-head view (`qh`) and the KV-head view (`kv`, attention summed over the
  heads of a group), for n = 1, 2 and 4 earlier steps. Columns: mean over steps, layers and heads, its bootstrap 95% interval
  over steps, the 10th, 50th and 90th percentile over heads, the range of the per-layer medians, the number of steps used, the
  `headline` mark (K = 2,048, n = 1) and `flags`. Layers 0 and 1 are left out. The selection of values is stated at the top of
  `measurements/summarize.py`.
- `attention_concentration.csv`: per model and context, the attention mass missed by the oracle top-1K and top-2K tokens and by
  the top pages of the same token count (median and 90th percentile over heads, in percent), the median of the power-law
  exponent alpha implied by the 1K miss, the share of heads with alpha at least 1.43 and 1.61 (the thresholds at which the
  Phase 0 attention model misses 1% at 1K tokens), the share of heads at the limit of the alpha grid, the median effective
  number of tokens, and the median attention on the first 4 tokens and on the last 64.

## Caveats

- The pages are chosen by an oracle on the full attention weights, not by the min/max-key rule of Quest. The overlap of Quest's
  own selections can differ.
- One prompt per context length, 16 decode steps, two models of 3B and 4B parameters, and greedy decoding. The overlap is
  that of a needle-retrieval prompt; other tasks are not measured. The bootstrap interval resamples steps of one run and does
  not cover the variation between prompts.
- Llama-3.2-3B ends its answer after 10 tokens with an end-of-turn token and then repeats a header token; the steps from the first
  special token on repeat their selections, so the overlap uses the 9 (n = 1) answer steps only. Qwen3-4B emits no special
  token, so its overlap uses all 15 (n = 1) steps. `attention_concentration.csv` averages over all 16 steps of each capture,
  including the repeated-token steps of Llama.
- Overlap is higher at 8K than at 32K tokens: 2,048 of 8,192 tokens is a quarter of the pages, 2,048 of 32,768 a sixteenth.
