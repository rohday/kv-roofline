"""Parameter counts and decode-relevant quantities computed from each config.json.

Counts are of the language model only (no vision tower, no multi-token-prediction module),
and are compared with the safetensors total reported by Hugging Face for the same repository.

Usage: python scripts/model_configs/count_params.py [DATADIR]   (default: data/model_configs; writes _derived.json there)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data" / "model_configs"
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
index = json.loads((RAW / "_sources.json").read_text())
BF16 = 2


def head_dim(c):
    return c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]


def gqa_attn_params(c, bias=False, gate=False, qk_norm=False, o_bias=False, sinks=False):
    d, h, hk, dh = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], head_dim(c)
    p = d * h * dh * (2 if gate else 1) + 2 * d * hk * dh + h * dh * d
    if bias:
        p += h * dh + 2 * hk * dh
    if o_bias:
        p += d
    if qk_norm:
        p += 2 * dh
    if sinks:
        p += h
    return p


def mlp(d, ff):
    return 3 * d * ff


def analyse(name, c):
    arch = c.get("model_type")
    t = c.get("text_config", c)
    d, L, V = t["hidden_size"], t["num_hidden_layers"], t["vocab_size"]
    tie = t.get("tie_word_embeddings", c.get("tie_word_embeddings"))
    if tie is None:
        tie = arch in ("gemma2", "gemma3")  # Gemma ties by default
    r = {"name": name, "type": arch, "layers": L, "d_model": d, "vocab": V, "tied": bool(tie)}
    embed = V * d
    head = 0 if tie else V * d
    total = embed + head + d  # embeddings, LM head, final norm
    inactive = 0  # parameters of routed experts not selected for a token
    groups = []  # (kind, layers, kv elements per token per layer or state elements, window)
    tt = t.get("model_type", arch)

    if tt in ("llama", "mistral", "qwen2", "phi3"):
        per = gqa_attn_params(t, bias=(tt == "qwen2")) + mlp(d, t["intermediate_size"]) + 2 * d
        total += L * per
        w = t.get("sliding_window") if (tt == "mistral" or t.get("use_sliding_window")) else None
        kv = 2 * t["num_key_value_heads"] * head_dim(t)
        groups.append(("window" if w else "global", L, kv, w))
        r["attn"] = "MHA" if t["num_key_value_heads"] == t["num_attention_heads"] else "GQA"
        r["ffn"] = "dense"
    elif tt in ("gemma2", "gemma3_text", "gemma3"):
        per = gqa_attn_params(t, qk_norm=(tt != "gemma2")) + mlp(d, t["intermediate_size"]) + 4 * d
        total += L * per
        kv = 2 * t["num_key_value_heads"] * head_dim(t)
        if t.get("layer_types"):
            n_local = sum(1 for x in t["layer_types"] if x == "sliding_attention")
        else:
            pat = t["sliding_window_pattern"]
            n_local = sum(1 for i in range(L) if (i + 1) % pat != 0)
        groups += [("window", n_local, kv, t["sliding_window"]), ("global", L - n_local, kv, None)]
        r["attn"], r["ffn"] = "GQA local-global", "dense"
    elif tt == "mixtral":
        E, k, ff = t["num_local_experts"], t["num_experts_per_tok"], t["intermediate_size"]
        per = gqa_attn_params(t) + d * E + E * mlp(d, ff) + 2 * d
        total += L * per
        inactive += L * (E - k) * mlp(d, ff)
        groups.append(("window" if t.get("sliding_window") else "global", L, 2 * t["num_key_value_heads"] * head_dim(t), t.get("sliding_window")))
        r["attn"], r["ffn"], r["experts"] = "GQA", "MoE", f"{E} routed, top-{k}"
    elif tt == "qwen3_moe":
        E, k, ff = t["num_experts"], t["num_experts_per_tok"], t["moe_intermediate_size"]
        per = gqa_attn_params(t, qk_norm=True) + d * E + E * mlp(d, ff) + 2 * d
        total += L * per
        inactive += L * (E - k) * mlp(d, ff)
        groups.append(("global", L, 2 * t["num_key_value_heads"] * head_dim(t), None))
        r["attn"], r["ffn"], r["experts"] = "GQA", "MoE", f"{E} routed, top-{k}"
    elif tt == "gpt_oss":
        E, k, ff = t["num_local_experts"], t["num_experts_per_tok"], t["intermediate_size"]
        experts = E * (d * 2 * ff + 2 * ff + ff * d + d)
        per = gqa_attn_params(t, bias=True, o_bias=True, sinks=True) + (d * E + E) + experts + 2 * d
        total += L * per
        inactive += L * (E - k) * (d * 2 * ff + 2 * ff + ff * d + d)
        kv = 2 * t["num_key_value_heads"] * head_dim(t)
        n_local = sum(1 for x in t["layer_types"] if x == "sliding_attention")
        groups += [("window", n_local, kv, t["sliding_window"]), ("global", L - n_local, kv, None)]
        r["attn"], r["ffn"], r["experts"] = "GQA local-global", "MoE", f"{E} routed, top-{k}"
    elif tt in ("deepseek_v2", "deepseek_v3"):
        h, qr, kvr = t["num_attention_heads"], t["q_lora_rank"], t["kv_lora_rank"]
        nope, rope, vd = t["qk_nope_head_dim"], t["qk_rope_head_dim"], t["v_head_dim"]
        q = (d * qr + qr + qr * h * (nope + rope)) if qr else d * h * (nope + rope)
        attn = q + d * (kvr + rope) + kvr + kvr * h * (nope + vd) + h * vd * d
        E, k, ns, ff = t["n_routed_experts"], t["num_experts_per_tok"], t["n_shared_experts"], t["moe_intermediate_size"]
        dense_layers = t["first_k_dense_replace"]
        moe = d * E + (E if tt == "deepseek_v3" else 0) + (E + ns) * mlp(d, ff)
        total += L * (attn + 2 * d) + dense_layers * mlp(d, t["intermediate_size"]) + (L - dense_layers) * moe
        inactive += (L - dense_layers) * (E - k) * mlp(d, ff)
        groups.append(("latent", L, kvr + rope, None))
        r["attn"], r["ffn"] = "MLA", "MoE"
        r["experts"] = f"{E} routed + {ns} shared, top-{k}; first {dense_layers} layers dense"
        r["mla"] = {"heads": h, "d_c": kvr, "d_r": rope}
        r["mtp_layers"] = t.get("num_nextn_predict_layers", 0)
    elif tt == "jamba":
        di, ds, dc, dtr = t["mamba_expand"] * d, t["mamba_d_state"], t["mamba_d_conv"], t["mamba_dt_rank"]
        mamba = d * 2 * di + di * dc + di + di * (dtr + 2 * ds) + dtr * di + di + di * ds + di + di * d + (dtr + 2 * ds)
        n_attn = sum(1 for i in range(L) if i % t["attn_layer_period"] == t["attn_layer_offset"])
        n_moe = sum(1 for i in range(L) if i % t["expert_layer_period"] == t["expert_layer_offset"])
        E, k, ff = t["num_experts"], t["num_experts_per_tok"], t["intermediate_size"]
        total += n_attn * gqa_attn_params(t) + (L - n_attn) * mamba + L * 2 * d
        total += (L - n_moe) * mlp(d, ff) + n_moe * (d * E + E * mlp(d, ff))
        inactive += n_moe * (E - k) * mlp(d, ff)
        groups += [("global", n_attn, 2 * t["num_key_value_heads"] * head_dim(t), None),
                   ("recurrent", L - n_attn, di * ds + di * (dc - 1), None)]
        r["attn"], r["ffn"] = f"hybrid: {n_attn} attention (GQA) + {L - n_attn} Mamba", "MoE"
        r["experts"] = f"{E} routed, top-{k}, on {n_moe} of {L} layers"
    elif tt == "qwen3_next":
        n_full = sum(1 for i in range(L) if (i + 1) % t["full_attention_interval"] == 0)
        nk, dk, nv, dv, kc = t["linear_num_key_heads"], t["linear_key_head_dim"], t["linear_num_value_heads"], t["linear_value_head_dim"], t["linear_conv_kernel_dim"]
        kd, vd = nk * dk, nv * dv
        lin = d * (2 * kd + 2 * vd) + d * 2 * nv + (2 * kd + vd) * kc + nv + nv + dv + vd * d
        E, k, ff, sff = t["num_experts"], t["num_experts_per_tok"], t["moe_intermediate_size"], t["shared_expert_intermediate_size"]
        moe = d * E + E * mlp(d, ff) + mlp(d, sff) + d
        total += n_full * gqa_attn_params(t, gate=True, qk_norm=True) + (L - n_full) * lin + L * (moe + 2 * d)
        inactive += L * (E - k) * mlp(d, ff)
        groups += [("global", n_full, 2 * t["num_key_value_heads"] * head_dim(t), None),
                   ("recurrent", L - n_full, nv * dk * dv + (2 * kd + vd) * (kc - 1), None)]
        r["attn"] = f"hybrid: {n_full} gated attention (GQA) + {L - n_full} Gated DeltaNet"
        r["ffn"], r["experts"] = "MoE", f"{E} routed + 1 shared, top-{k}"
    else:
        raise ValueError(tt)

    r["params_total"] = total
    r["params_active"] = total - inactive
    r["params_read_per_step_b1"] = total - inactive - (embed if not tie else 0)  # input embedding rows only, not the table
    r["groups"] = [{"kind": g[0], "layers": g[1], "elems_per_layer": g[2], "window": g[3]} for g in groups]
    attn_groups = [g for g in groups if g[0] != "recurrent"]
    r["kv_bytes_per_token_bf16_full"] = sum(g[1] * g[2] for g in attn_groups) * BF16
    r["kv_bytes_per_token_bf16_global_only"] = sum(g[1] * g[2] for g in attn_groups if g[0] != "window") * BF16
    r["recurrent_state_elems_per_request"] = sum(g[1] * g[2] for g in groups if g[0] == "recurrent")
    if tt in ("deepseek_v2", "deepseek_v3"):
        m = r["mla"]
        r["I_kv_bf16"] = m["heads"] * (4 * m["d_c"] + 2 * m["d_r"]) / ((m["d_c"] + m["d_r"]) * BF16)
    else:
        r["I_kv_bf16"] = t["num_attention_heads"] / t["num_key_value_heads"]
    r["native_context"] = t.get("max_position_embeddings")
    r["heads"] = (t["num_attention_heads"], t["num_key_value_heads"], head_dim(t) if tt not in ("deepseek_v2", "deepseek_v3") else None)
    st = index[name].get("safetensors") or {}
    r["safetensors_total"] = st.get("total")
    r["safetensors_dtypes"] = st.get("parameters")
    r["repo"] = index[name]["repo"]
    r["diff_vs_safetensors"] = (total - st["total"]) / st["total"] if st.get("total") else None
    return r


rows = [analyse(p.stem, json.loads(p.read_text())) for p in sorted(RAW.glob("[!_]*.json"))]
(RAW / "_derived.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
for r in rows:
    print(f"{r['name']:20s} total {r['params_total']/1e9:8.3f}B  safetensors {r['safetensors_total']/1e9:8.3f}B  diff {r['diff_vs_safetensors']*100:+6.2f}%  "
          f"active {r['params_active']/1e9:7.2f}B  KV/token {r['kv_bytes_per_token_bf16_full']/1024:7.1f} KiB (global {r['kv_bytes_per_token_bf16_global_only']/1024:6.1f})  "
          f"I_kv {r['I_kv_bf16']:6.1f}  state {r['recurrent_state_elems_per_request']/1e6:6.2f}M  dtypes {r['safetensors_dtypes']}")
