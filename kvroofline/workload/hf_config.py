"""Build a `ModelConfig` from a Hugging Face config.json (Phase 2 plan, Section 2.1; docs/phase2-model-configs.md).

Supported architectures (the `model_type` of the config, or of its `text_config`):
llama, mistral, qwen2, phi3, gemma2, gemma3 / gemma3_text, mixtral, qwen3_moe, gpt_oss,
deepseek_v2, deepseek_v3, jamba, qwen3_next.

Parameter counts are of the language model only (no vision encoder, no multi-token-prediction
module) and follow `scripts/model_configs/count_params.py`, whose totals equal the checkpoint
totals reported by Hugging Face (docs/phase2-model-configs.md, Section 3).

Layer groups:

- dense models whose every layer is global grouped-query or multi-head attention are uniform
  models (no groups), so the closed forms of Phase 1 apply to them;
- windowed layers (Mistral, Gemma, gpt-oss) form an attention group with a window;
- MLA layers (DeepSeek) form a latent group caching d_c + d_r values per token and layer;
- Mamba layers (Jamba) and Gated DeltaNet layers (Qwen3-Next) form a recurrent group whose
  state is the recurrence state plus the convolution state of one request.

Recurrent FLOPs per layer per token are estimates of the recurrence alone (the projections
are weights and are counted in the dense FLOPs): Mamba 8 d_inner d_state (discretization,
state update and readout) plus 2 d_inner d_conv (convolution); Gated DeltaNet 7 d_k d_v per
value head (decay, S^T k, rank-one update, S^T q) plus 2 d_conv per convolution channel.
"""

from kvroofline.workload.model_params import ATTENTION, LATENT, RECURRENT, LayerGroup, ModelConfig, MoESpec

SUPPORTED = (
    "llama", "mistral", "qwen2", "phi3", "gemma2", "gemma3", "gemma3_text", "mixtral",
    "qwen3_moe", "gpt_oss", "deepseek_v2", "deepseek_v3", "jamba", "qwen3_next",
)


def _head_dim(c: dict) -> int:
    return c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]


def _attn_params(c: dict, bias=False, gate=False, qk_norm=False, o_bias=False, sinks=False) -> int:
    d, h, hk, dh = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], _head_dim(c)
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


def _mlp(d: int, ff: int) -> int:
    return 3 * d * ff


def _attention_group(c: dict, n_layers: int, window: int | None = None) -> LayerGroup:
    return LayerGroup(n_layers, ATTENTION, c["num_attention_heads"], c["num_key_value_heads"], _head_dim(c), window=window)


def model_from_hf_config(name: str, config: dict, state_bytes_per_elem: float = 2.0) -> ModelConfig:
    """`ModelConfig` of the language model described by `config` (a parsed config.json).

    `state_bytes_per_elem` is the storage of the recurrent state of hybrid models (2: BF16).
    """
    t = config.get("text_config", config)
    arch = t.get("model_type", config.get("model_type"))
    if arch not in SUPPORTED:
        raise ValueError(f"{name}: unsupported model_type {arch!r}")
    d, L, V = t["hidden_size"], t["num_hidden_layers"], t["vocab_size"]
    tie = t.get("tie_word_embeddings", config.get("tie_word_embeddings"))
    if tie is None:
        tie = arch in ("gemma2", "gemma3", "gemma3_text")  # Gemma ties by default
    total = V * d * (1 if tie else 2) + d  # embeddings, output head, final norm
    groups: tuple[LayerGroup, ...] = ()
    moe = None
    heads = (t["num_attention_heads"], t.get("num_key_value_heads", t["num_attention_heads"]), _head_dim(t))

    if arch in ("llama", "mistral", "qwen2", "phi3"):
        total += L * (_attn_params(t, bias=(arch == "qwen2")) + _mlp(d, t["intermediate_size"]) + 2 * d)
        if arch == "mistral" and t.get("sliding_window"):
            groups = (_attention_group(t, L, t["sliding_window"]),)
    elif arch in ("gemma2", "gemma3", "gemma3_text"):
        total += L * (_attn_params(t, qk_norm=(arch != "gemma2")) + _mlp(d, t["intermediate_size"]) + 4 * d)
        if t.get("layer_types"):
            n_local = sum(1 for x in t["layer_types"] if x == "sliding_attention")
        else:
            pattern = t["sliding_window_pattern"]
            n_local = sum(1 for i in range(L) if (i + 1) % pattern != 0)
        groups = (_attention_group(t, n_local, t["sliding_window"]), _attention_group(t, L - n_local))
    elif arch == "mixtral":
        E, k, ff = t["num_local_experts"], t["num_experts_per_tok"], t["intermediate_size"]
        total += L * (_attn_params(t) + d * E + E * _mlp(d, ff) + 2 * d)
        moe = MoESpec(E, k, L * _mlp(d, ff))
        groups = (_attention_group(t, L, t.get("sliding_window")),)
    elif arch == "qwen3_moe":
        E, k, ff = t["num_experts"], t["num_experts_per_tok"], t["moe_intermediate_size"]
        total += L * (_attn_params(t, qk_norm=True) + d * E + E * _mlp(d, ff) + 2 * d)
        moe = MoESpec(E, k, L * _mlp(d, ff))
        groups = (_attention_group(t, L),)
    elif arch == "gpt_oss":
        E, k, ff = t["num_local_experts"], t["num_experts_per_tok"], t["intermediate_size"]
        expert = d * 2 * ff + 2 * ff + ff * d + d  # gate-up and down projections with biases
        total += L * (_attn_params(t, bias=True, o_bias=True, sinks=True) + d * E + E + E * expert + 2 * d)
        moe = MoESpec(E, k, L * expert)
        n_local = sum(1 for x in t["layer_types"] if x == "sliding_attention")
        groups = (_attention_group(t, n_local, t["sliding_window"]), _attention_group(t, L - n_local))
    elif arch in ("deepseek_v2", "deepseek_v3"):
        h, qr, kvr = t["num_attention_heads"], t["q_lora_rank"], t["kv_lora_rank"]
        nope, rope, vd = t["qk_nope_head_dim"], t["qk_rope_head_dim"], t["v_head_dim"]
        q = (d * qr + qr + qr * h * (nope + rope)) if qr else d * h * (nope + rope)
        attn = q + d * (kvr + rope) + kvr + kvr * h * (nope + vd) + h * vd * d
        E, k, ns, ff = t["n_routed_experts"], t["num_experts_per_tok"], t["n_shared_experts"], t["moe_intermediate_size"]
        n_dense = t["first_k_dense_replace"]
        router = d * E + (E if arch == "deepseek_v3" else 0)  # V3 adds a score-correction bias per expert
        total += L * (attn + 2 * d) + n_dense * _mlp(d, t["intermediate_size"]) + (L - n_dense) * (router + (E + ns) * _mlp(d, ff))
        moe = MoESpec(E, k, (L - n_dense) * _mlp(d, ff))
        groups = (LayerGroup(L, LATENT, n_heads=h, latent_dim=kvr, rope_dim=rope),)
        heads = (h, h, vd)
    elif arch == "jamba":
        di, ds, dc, dtr = t["mamba_expand"] * d, t["mamba_d_state"], t["mamba_d_conv"], t["mamba_dt_rank"]
        mamba = d * 2 * di + di * dc + di + di * (dtr + 2 * ds) + dtr * di + di + di * ds + di + di * d + (dtr + 2 * ds)
        n_attn = sum(1 for i in range(L) if i % t["attn_layer_period"] == t["attn_layer_offset"])
        n_moe = sum(1 for i in range(L) if i % t["expert_layer_period"] == t["expert_layer_offset"])
        E, k, ff = t["num_experts"], t["num_experts_per_tok"], t["intermediate_size"]
        total += n_attn * _attn_params(t) + (L - n_attn) * mamba + L * 2 * d
        total += (L - n_moe) * _mlp(d, ff) + n_moe * (d * E + E * _mlp(d, ff))
        moe = MoESpec(E, k, n_moe * _mlp(d, ff))
        groups = (
            _attention_group(t, n_attn),
            LayerGroup(L - n_attn, RECURRENT, state_elems=di * ds + di * (dc - 1), state_bytes_per_elem=state_bytes_per_elem,
                       state_flops_per_token=8 * di * ds + 2 * di * dc),
        )
    elif arch == "qwen3_next":
        n_full = sum(1 for i in range(L) if (i + 1) % t["full_attention_interval"] == 0)
        nk, dk, nv, dv, kc = (t["linear_num_key_heads"], t["linear_key_head_dim"], t["linear_num_value_heads"],
                              t["linear_value_head_dim"], t["linear_conv_kernel_dim"])
        kd, vd = nk * dk, nv * dv
        linear = d * (2 * kd + 2 * vd) + d * 2 * nv + (2 * kd + vd) * kc + nv + nv + dv + vd * d
        E, k, ff, sff = t["num_experts"], t["num_experts_per_tok"], t["moe_intermediate_size"], t["shared_expert_intermediate_size"]
        total += n_full * _attn_params(t, gate=True, qk_norm=True) + (L - n_full) * linear
        total += L * (d * E + E * _mlp(d, ff) + _mlp(d, sff) + d + 2 * d)
        moe = MoESpec(E, k, L * _mlp(d, ff))
        groups = (
            _attention_group(t, n_full),
            LayerGroup(L - n_full, RECURRENT, state_elems=nv * dk * dv + (2 * kd + vd) * (kc - 1),
                       state_bytes_per_elem=state_bytes_per_elem, state_flops_per_token=7 * nv * dk * dv + 2 * kc * (2 * kd + vd)),
        )

    return ModelConfig(
        name=name, n_layers=L, d_model=d, n_heads=heads[0], n_kv_heads=heads[1], head_dim=heads[2],
        n_params=float(total), groups=groups, moe=moe, native_context=t.get("max_position_embeddings"),
    )
