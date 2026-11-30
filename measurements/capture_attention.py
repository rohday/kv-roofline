"""Capture the attention weights of decode steps at long context (needs a GPU; the other scripts of this folder do not).

For each decode step and layer, the attention weights of the new token are recomputed from the post-RoPE query and the
cached post-RoPE keys, softmax(q K^T * scale) per query head (GQA: query head h uses KV head h // group). The recomputed
output weights @ V is compared with the output of the model's own SDPA call (the printed `verify` line).

The prompt is built by `build_prompt`: filler sentences, one key-value needle ("the vault code is 7391-QXZ") at 50% depth
and a final question. The model decodes greedily for `--steps` steps (default 16) and the weights of every step are saved
as fp16 arrays [layers, query heads, tokens] in `<out>/attn_<model_type>_<context>.npz`, with the generated token ids
(`gen_ids`) and the span of the needle (`needle_span`). One capture is 0.1 to 0.4 GB (compressed).

    HF_HOME=<cache of the models> python capture_attention.py --model qwen|llama --lens 8192 32768 --out attn

Models: `qwen` is Qwen/Qwen3-4B and `llama` unsloth/Llama-3.2-3B-Instruct, at the revisions pinned in `MODELS`; both are
loaded in bfloat16 with the SDPA attention implementation. Their weights must be in the Hugging Face cache of `HF_HOME`
(set HF_HUB_OFFLINE=1 on a machine without access to the hub).
"""
import argparse, gc, os, time, json
import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

# Hugging Face repository and pinned revision of each model
MODELS = {
    "qwen": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "llama": ("unsloth/Llama-3.2-3B-Instruct", "006f5dcd1393c3add266de40994ba96225e9689d"),
}

# ----------------------------------------------------------------------------------
# Capture wrapper around the stock SDPA attention function (attn_implementation="sdpa")
# ----------------------------------------------------------------------------------
_orig_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]


class Capture:
    active = False
    weights = {}      # layer_idx -> fp16 CPU tensor [H, T]
    err = {}          # layer_idx -> (max_abs_err, max_abs_out, max |sum(w)-1|)
    cap_time = 0.0

    @classmethod
    def reset(cls):
        cls.weights, cls.err, cls.cap_time = {}, {}, 0.0


def capturing_sdpa(module, query, key, value, attention_mask, *args, **kwargs):
    out, w = _orig_sdpa(module, query, key, value, attention_mask, *args, **kwargs)
    if not Capture.active or query.shape[2] != 1:
        return out, w
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    scaling = kwargs.get("scaling", None)
    if scaling is None:
        scaling = module.scaling
    B, H, _, D = query.shape
    Hkv = key.shape[1]
    g = H // Hkv
    assert B == 1 and H == Hkv * g
    # key/value: post-RoPE cache contents including the new token, [1, Hkv, T, D]
    q = query[0, :, 0, :].float().view(Hkv, g, D)
    scores = torch.einsum("hgd,htd->hgt", q, key[0].float()) * scaling
    p = torch.softmax(scores, dim=-1)                              # [Hkv, g, T]
    ref = torch.einsum("hgt,htd->hgd", p, value[0].float()).reshape(H, D)
    own_dtype = out.dtype
    own = out[0, 0].float()                                        # out: [B, q_len, H, D]
    err = (ref - own).abs().max().item()
    # SDPA returns bf16, so also compare after rounding the fp32 reference to bf16
    err_r = (ref.to(own_dtype).float() - own).abs().max().item()
    # independent fp32 check of the recomputed output: fp32 SDPA on the same cached q/K/V
    sdpa32 = torch.nn.functional.scaled_dot_product_attention(
        query.float(), key.float(), value.float(), scale=scaling, enable_gqa=True)[0, :, 0, :]
    err32 = (ref - sdpa32).abs().max().item()
    Capture.err[module.layer_idx] = (err, own.abs().max().item(),
                                     (p.sum(-1) - 1).abs().max().item(), err_r, err32)
    Capture.weights[module.layer_idx] = p.reshape(H, -1).to(torch.float16).cpu()
    torch.cuda.synchronize()
    Capture.cap_time += time.perf_counter() - t0
    return out, w


ALL_ATTENTION_FUNCTIONS["sdpa"] = capturing_sdpa


# ----------------------------------------------------------------------------------
def print_config(name, cfg):
    rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None)
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    print(f"[config] {name}: layers={cfg.num_hidden_layers} q_heads={cfg.num_attention_heads} "
          f"kv_heads={cfg.num_key_value_heads} head_dim={hd} hidden={cfg.hidden_size} "
          f"max_position_embeddings={cfg.max_position_embeddings} "
          f"rope_theta={getattr(cfg, 'rope_theta', None)} rope_scaling/parameters={rope} "
          f"sliding_window={getattr(cfg, 'sliding_window', None)} "
          f"use_sliding_window={getattr(cfg, 'use_sliding_window', None)} "
          f"dtype={getattr(cfg, 'dtype', None) or getattr(cfg, 'torch_dtype', None)} "
          f"vocab={cfg.vocab_size}", flush=True)


def build_prompt(tok, n_tokens, seed=0):
    """Token ids of exactly n_tokens: varied filler, one key-value needle at 50% depth,
    and a final question. Returns ids, needle span (start, end), expected answer string."""
    rng = np.random.RandomState(seed)
    colors = ["red", "green", "blue", "grey", "amber", "violet", "white", "black"]
    nouns = ["harbor", "orchard", "library", "bridge", "market", "station", "garden", "tower"]

    def filler_ids(n):
        ids = []
        i = 0
        while len(ids) < n:
            s = (f"Note {i}: on day {rng.randint(1, 400)} the {rng.choice(colors)} "
                 f"{rng.choice(nouns)} was visited by {rng.randint(2, 90)} people. ")
            ids += tok(s, add_special_tokens=False).input_ids
            i += 1
        return ids[:n]

    key = "the vault code is 7391-QXZ"
    needle = tok(f" IMPORTANT: {key}. Remember it. ", add_special_tokens=False).input_ids
    question = tok("\n\nQuestion: What is the vault code?\nAnswer: the vault code is",
                   add_special_tokens=False).input_ids
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    n_fill = n_tokens - len(bos) - len(needle) - len(question)
    n1 = n_fill // 2
    ids = bos + filler_ids(n1) + needle + filler_ids(n_fill - n1) + question
    s = len(bos) + n1
    assert len(ids) == n_tokens
    return torch.tensor([ids]), (s, s + len(needle)), "7391-QXZ"


def run_length(model, tok, n_ctx, n_steps, save, out_dir):
    dev = "cuda"
    ids, (ns, ne), answer = build_prompt(tok, n_ctx)
    ids = ids.to(dev)
    L = model.config.num_hidden_layers
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()

    # ---- prefill: SDPA, logits only at the last position ----
    Capture.active = False
    cache = DynamicCache()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t0
    peak_prefill = torch.cuda.max_memory_allocated()
    cache = out.past_key_values
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    del out

    # ---- decode with capture ----
    steps, gen = {}, []
    step_times, cap_times = [], []
    max_err, max_rel, max_sumdev, max_err_r = 0.0, 0.0, 0.0, 0.0
    max_err32 = 0.0
    per_layer_err = np.zeros(L)
    needle_mass = []
    for s in range(n_steps):
        gen.append(nxt.item())
        Capture.reset()
        Capture.active = True
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)
        cap_times.append(Capture.cap_time)
        Capture.active = False
        cache = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        assert len(Capture.weights) == L, (len(Capture.weights), L)
        for l in range(L):
            e, m, sd, er, e32 = Capture.err[l]
            max_err32 = max(max_err32, e32)
            max_err_r = max(max_err_r, er)
            per_layer_err[l] = max(per_layer_err[l], e)
            max_err = max(max_err, e); max_rel = max(max_rel, e / max(m, 1e-9))
            max_sumdev = max(max_sumdev, sd)
        W = torch.stack([Capture.weights[l] for l in range(L)])      # [L, H, T] fp16
        T = W.shape[-1]
        assert T == n_ctx + s + 1
        needle_mass.append(W[:, :, ns:ne].float().sum(-1).mean().item())
        if save:
            steps[f"step{s:02d}"] = W.numpy()
        del out
    peak_total = torch.cuda.max_memory_allocated()
    gen_text = tok.decode(gen)

    fsize = 0
    if save:
        os.makedirs(out_dir, exist_ok=True)
        path = f"{out_dir}/attn_{model.config.model_type}_{n_ctx}.npz"
        t0 = time.perf_counter()
        np.savez_compressed(path, gen_ids=np.array(gen), needle_span=np.array([ns, ne]), **steps)
        t_save = time.perf_counter() - t0
        fsize = os.path.getsize(path)
        raw = sum(a.nbytes for a in steps.values())
    print(f"\n[result] model={model.config.model_type} ctx={n_ctx}", flush=True)
    print(f"  prefill_s={t_prefill:.2f}  peak_alloc_prefill_GiB={peak_prefill/2**30:.2f}  "
          f"peak_alloc_total_GiB={peak_total/2**30:.2f}  weights_GiB={base_mem/2**30:.2f}  "
          f"kv_cache_GiB={(torch.cuda.memory_allocated()-base_mem)/2**30:.2f}")
    print("  decode_step_s (with capture+verify): " + " ".join(f"{t:.3f}" for t in step_times))
    print(f"  capture_overhead_s mean={np.mean(cap_times):.3f}  step_total mean={np.mean(step_times):.3f}")
    print(f"  verify: max_abs_err={max_err:.3e}  max_rel_err(err/max|out|)={max_rel:.3e}  "
          f"max|sum(w)-1|={max_sumdev:.2e}  max_abs_err_vs_bf16_rounded_ref={max_err_r:.3e}  max_abs_err_vs_fp32_sdpa={max_err32:.3e}  worst_layer={int(per_layer_err.argmax())}")
    print(f"  attention mass on needle (mean over layers/heads) per step: "
          + " ".join(f"{m:.3f}" for m in needle_mass))
    print(f"  generated: {gen_text!r}  (expected to contain {answer}: {answer in gen_text})")
    if save:
        print(f"  saved {path}: raw_fp16={raw/2**20:.0f} MiB, npz={fsize/2**20:.0f} MiB, "
              f"save_s={t_save:.1f}")
    del cache, steps
    gc.collect(); torch.cuda.empty_cache()
    return dict(ctx=n_ctx, prefill_s=t_prefill, step_s=step_times, peak_GiB=peak_total / 2**30,
                max_abs_err=max_err, max_rel_err=max_rel, npz_bytes=fsize)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--lens", type=int, nargs="+", default=[8192, 32768])
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--out", default="attn", help="directory of the captures (default: attn)")
    ap.add_argument("--nosave", action="store_true")
    ap.add_argument("--config-only", action="store_true")
    a = ap.parse_args()
    repo, revision = MODELS[a.model]
    cfg = AutoConfig.from_pretrained(repo, revision=revision)
    print(f"torch={torch.__version__} transformers={transformers.__version__} cuda={torch.version.cuda} "
          f"device={torch.cuda.get_device_name(0)}", flush=True)
    print_config(repo, cfg)
    if a.config_only:
        return
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    kw = dict(attn_implementation="sdpa", revision=revision)
    try:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, **kw)
    model.to("cuda").eval()
    print(f"attn_implementation={model.config._attn_implementation} "
          f"param_dtype={next(model.parameters()).dtype}", flush=True)
    results = [run_length(model, tok, n, a.steps, save=not a.nosave, out_dir=a.out) for n in a.lens]
    print("\n[summary-json]", json.dumps(results))


if __name__ == "__main__":
    main()
