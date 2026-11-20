"""Write the Phase 2 model-configuration reference (docs/phase2-model-configs.md) from _derived.json and _sources.json.

Usage: python scripts/model_configs/report.py   (run count_params.py first)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data" / "model_configs"
derived = json.loads((DATA / "_derived.json").read_text())
index = json.loads((DATA / "_sources.json").read_text())
out = ROOT / "docs" / "phase2-model-configs.md"
CAP = 192e9

ORDER = ["Llama-3.2-1B", "Llama-3.2-3B", "Llama-3-8B", "Llama-3.1-8B", "Llama-3-70B", "Llama-3.1-70B", "Llama-3.1-405B",
         "Qwen2.5-14B", "Llama-2-7B", "Phi-3-mini-128K", "Mistral-7B-v0.1", "Gemma-2-9B", "Gemma-3-4B", "Gemma-3-27B",
         "Mixtral-8x7B", "Qwen3-30B-A3B", "Qwen3-235B-A22B", "gpt-oss-120b", "DeepSeek-V2-Lite", "DeepSeek-V3",
         "Jamba-v0.1", "Qwen3-Next-80B-A3B"]
LABEL = {}  # display names that differ from the file names (none at present)
CARD_ACTIVE = {  # model-card statements, fetched from each README on 2026-11-20
    "Qwen3-30B-A3B": "3.3B", "Qwen3-235B-A22B": "22B", "gpt-oss-120b": "5.1B", "DeepSeek-V2-Lite": "2.4B",
    "DeepSeek-V3": "37B", "Jamba-v0.1": "12B", "Qwen3-Next-80B-A3B": "3B", "Mixtral-8x7B": "not stated in README",
}
NOTES = {
    "Llama-3-8B": "Existing model. Same shapes as Llama-3.1-8B (native context 8K against 128K).",
    "Llama-3-70B": "Existing model. Same shapes as Llama-3.1-70B.",
    "Llama-3.1-405B": "Gated; config from NousResearch/Hermes-3-Llama-3.1-405B, a fine-tune with the same architecture. Parameter total equals the 405.85B of Llama-3.1-405B.",
    "Phi-3-mini-128K": "MHA (32 KV heads). The config's sliding_window (262,144) exceeds the context, so no window applies.",
    "Qwen2.5-14B": "use_sliding_window is false. Query, key and value projections have biases.",
    "Mistral-7B-v0.1": "Every layer has a 4,096-token window; no global layer.",
    "Gemma-2-9B": "Alternating window (4,096) and global layers, 21 each. Native context 8K.",
    "Gemma-3-4B": "Five window layers (1,024 tokens) per global layer. Checkpoint includes a vision encoder (0.42B), not counted.",
    "Gemma-3-27B": "Five window layers (1,024 tokens) per global layer. Checkpoint includes a vision encoder (0.42B), not counted.",
    "Mixtral-8x7B": "v0.1 has no sliding window.",
    "gpt-oss-120b": "Alternating 128-token window and global layers, 18 each; attention sinks. Experts stored in MXFP4 (U8 in the checkpoint); counted as parameters.",
    "DeepSeek-V2-Lite": "No query compression (q_lora_rank none). Card's 2.4B active excludes the input embedding table.",
    "DeepSeek-V3": "Checkpoint is FP8 (E4M3) with scales and includes one multi-token-prediction module (about 13.5B), not counted: 671.0B main model.",
    "Jamba-v0.1": "AI21-Jamba-Mini-1.5 is gated; Jamba-v0.1 used (same 52B / 12B architecture). Attention every 8th layer, MoE every 2nd layer.",
    "Qwen3-Next-80B-A3B": "Full (gated) attention every 4th layer, Gated DeltaNet otherwise. Checkpoint includes a multi-token-prediction layer (about 1.65B), not counted.",
}

by = {r["name"]: r for r in derived}
L = []
w = L.append
w("# Phase 2 model configurations")
w("")
w("Reference for Phase 2 ([`phase2-plan.md`](phase2-plan.md), Section 2.1). Every value is computed from the model's Hugging Face `config.json` (raw files in [`../data/model_configs/`](../data/model_configs/), sources in `_sources.json`), fetched on 2026-11-20. Regenerate with `python scripts/model_configs/fetch.py`, then `count_params.py` and `report.py` in the same folder; this file is generated, so edit `report.py` rather than this file.")
w("")
w("**Checks.** Parameter counts are computed from each configuration by architecture-specific formulas and compared with the parameter total that Hugging Face reports for the same checkpoint (`safetensors.total`). Eighteen of the twenty-two match exactly; the four differences are parts of the checkpoint that are not the language model (vision encoder, multi-token-prediction modules) and are explained per model. Active parameters are compared with the model cards, which round and some of which exclude the input embedding table.")
w("")
w("## 1. Sources")
w("")
w("| Model | Repository used | Reason |")
w("|---|---|---|")
for n in ORDER:
    rec = index[n]
    gated = [t for t in rec["tried"] if t.endswith(": 401")]
    reason = "official" if not gated else "official repository gated (401); ungated copy of the same configuration"
    if n in ("Llama-3.1-405B", "Jamba-v0.1"):
        reason = "official repository gated; same architecture (see notes)"
    w(f"| {LABEL.get(n, n)} | `{rec['repo']}` | {reason} |")
w("")
w("## 2. Architecture")
w("")
w("| Model | Attention | Layers | d_model | Heads / KV heads / head dim | Feed-forward | Native context | Tied embeddings |")
w("|---|---|---|---|---|---|---|---|")
for n in ORDER:
    r = by[n]
    h = r["heads"]
    heads = f"{h[0]} / {h[1]} / {h[2]}" if h[2] else f"{r['mla']['heads']} heads, d_c = {r['mla']['d_c']}, d_r = {r['mla']['d_r']}"
    ffn = r["ffn"] + (f" ({r['experts']})" if r.get("experts") else "")
    w(f"| {LABEL.get(n, n)} | {r['attn']} | {r['layers']} | {r['d_model']} | {heads} | {ffn} | {r['native_context']:,} | {'yes' if r['tied'] else 'no'} |")
w("")
w("**Layer groups** (kind: layers × KV elements per token per layer, or recurrent state elements per request per layer):")
w("")
for n in ORDER:
    r = by[n]
    parts = []
    for g in r["groups"]:
        if g["kind"] == "recurrent":
            parts.append(f"recurrent {g['layers']} × {g['elems_per_layer']:,} state elements")
        elif g["kind"] == "window":
            parts.append(f"window {g['window']:,}: {g['layers']} × {g['elems_per_layer']:,}")
        else:
            parts.append(f"{g['kind']}: {g['layers']} × {g['elems_per_layer']:,}")
    w(f"- **{LABEL.get(n, n)}:** " + "; ".join(parts))
w("")
w("## 3. Parameters")
w("")
w("| Model | Total, computed | HF checkpoint total | Difference | Active per token, computed | Active, model card | Read per step at B = 1 | BF16 weights | Chips (192 GB) for BF16 / FP8 weights |")
w("|---|---|---|---|---|---|---|---|---|")
for n in ORDER:
    r = by[n]
    t, st, a, rd = r["params_total"], r["safetensors_total"], r["params_active"], r["params_read_per_step_b1"]
    wb = 2 * t
    chips = lambda b: next(c for c in (1, 2, 4, 8, 16) if b < c * CAP)  # noqa: E731
    diff = "0" if abs(t - st) < 0.5e6 else f"{(t - st) / 1e9:+.2f}B ({100 * (t - st) / st:+.2f}%)"
    w(f"| {LABEL.get(n, n)} | {t / 1e9:.3f}B | {st / 1e9:.3f}B | {diff} | {a / 1e9:.2f}B | {CARD_ACTIVE.get(n, '= total')} | {rd / 1e9:.2f}B | {wb / 1e9:.0f} GB | {chips(wb)} / {chips(t)} |")
w("")
w("'Read per step at B = 1' is the active parameters minus the input embedding table when it is not tied to the output head: a decode step reads only the batch's rows of that table. For MoE models it grows with the batch toward the total (plan, Section 5.4). Chips are the smallest of 1, 2, 4, 8 and 16 whose HBM holds the weights alone, with no room for KV.")
w("")
w("## 4. KV cache and attention intensity")
w("")
w("| Model | KV bytes per token, BF16, all layers | Of which global layers | Window | I_kv in BF16 (FLOP per KV byte) | Recurrent state per request, BF16 |")
w("|---|---|---|---|---|---|")
for n in ORDER:
    r = by[n]
    win = ", ".join(sorted({f"{g['window']:,}" for g in r["groups"] if g["kind"] == "window"})) or "-"
    st = r["recurrent_state_elems_per_request"]
    state = f"{2 * st / 2**20:.1f} MiB" if st else "-"
    w(f"| {LABEL.get(n, n)} | {r['kv_bytes_per_token_bf16_full'] / 1024:.1f} KiB | {r['kv_bytes_per_token_bf16_global_only'] / 1024:.1f} KiB | {win} | {r['I_kv_bf16']:.1f} | {state} |")
w("")
w("- **KV bytes per token** count every attention layer at a context within the window. Above the window, a windowed layer stops growing, so only the global-layer column grows with context.")
w("- **MLA** stores the latent and the decoupled key, (d_c + d_r) values per layer, and I_kv assumes weight absorption: H (4 d_c + 2 d_r) / ((d_c + d_r) · 2). DeepSeek-V3's 241.8 FLOP/B is close to the baseline ridge point (295) and above the ridge point at 6 TB/s or more (165 at 6 TB/s, 82 at 12 TB/s).")
w("- **MHA** (Llama-2-7B, Phi-3-mini) has I_kv = 1, the lowest of all models, and the largest KV per token for its size.")
w("- **Recurrent state** is the state-space or delta-rule state plus the convolution state of every recurrent layer, independent of context. In BF16 it equals the KV cache of about 530 tokens for Jamba and about 1,600 tokens for Qwen3-Next. Phase 2 stores the state in BF16 by default; an FP32 state, a sensitivity case, doubles it.")
w("")
w("## 5. Notes per model")
w("")
for n in ORDER:
    if n in NOTES:
        w(f"- **{LABEL.get(n, n)}:** {NOTES[n]}")
w("")
w("## 6. Points for the implementation")
w("")
w("1. **Weight traffic convention.** Phases 0 and 1 use W = 2N, which counts the whole input embedding table as read every step. For untied models this overstates the weight bytes read (by 6.5% for Llama-3-8B, 0.5B of 8.0B parameters). The table above gives both counts. **Decision (2026-11-20):** Phase 2 keeps W = 2N for continuity, so earlier results stay unchanged; the overstatement is stated as a limitation.")
w("2. **Native context** differs widely (4K for Llama-2-7B, 8K for Gemma-2 and Llama-3, 32K for Mixtral and Mistral, about 40K for the Qwen3 MoE models, 128K to 256K for the rest), as the plan's 'beyond native context' marking anticipates.")
w("3. **Llama-3-8B and Llama-3.1-8B** (and the 70B pair) have identical shapes, so the existing results hold for the 3.1 models, whose native context is 128K.")
w("4. **Precision of released checkpoints.** DeepSeek-V3 is released in FP8 and gpt-oss-120b in MXFP4 for its experts; every other model in BF16 (Llama-2-7B in FP16). Phase 2 uses BF16 for all, with FP8 as the sensitivity case.")
out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote", out)
