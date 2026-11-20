"""Phase 2 models built from config.json (Phase 2 plan, Section 2.1; docs/phase2-model-configs.md).

Each model is checked against `data/model_configs/_derived.json`, written by the separate
script `scripts/model_configs/count_params.py`, whose parameter totals equal the checkpoint
totals reported by Hugging Face.
"""

import json
from dataclasses import replace

import pytest

from kvroofline.analysis.ratios import ratios
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.hierarchical_roofline import evaluate, fits_in_hbm
from kvroofline.workload import BF16, INT2_KIVI, KV_FORMATS, LLAMA3_8B, LLAMA3_70B, QuestSparsity, decode_step
from kvroofline.workload.hf_config import model_from_hf_config
from kvroofline.workload.model_zoo import CONFIG_DIR, PHASE2_MODELS, ZOO, load_model, read_config

DERIVED = {r["name"]: r for r in json.loads((CONFIG_DIR / "_derived.json").read_text(encoding="utf-8"))}
BUILT = sorted(n for n in DERIVED if n not in ("Llama-3-8B", "Llama-3-70B"))
UNIFORM = {"Llama-3.2-1B", "Llama-3.2-3B", "Llama-3.1-8B", "Llama-3.1-70B", "Llama-3.1-405B", "Qwen2.5-14B", "Llama-2-7B", "Phi-3-mini-128K"}


def test_every_phase2_model_has_a_configuration():
    assert len(PHASE2_MODELS) == 20 and set(PHASE2_MODELS) <= set(DERIVED)
    assert set(ZOO.all()) == set(PHASE2_MODELS)


@pytest.mark.parametrize("name", BUILT)
def test_parameter_counts_match_the_independent_count(name):
    m, d = load_model(name), DERIVED[name]
    assert m.n_params == d["params_total"]
    assert m.n_params_active == pytest.approx(d["params_active"], rel=1e-15)


@pytest.mark.parametrize("name", BUILT)
def test_cache_and_state_per_token_match_the_independent_count(name):
    m, d = load_model(name), DERIVED[name]
    assert 2 * m.kv_elems_per_token_at(1) == d["kv_bytes_per_token_bf16_full"]  # every layer holds the one token
    assert sum(2 * g.kv_elems_per_token for g in m.layer_groups if g.is_global) == d["kv_bytes_per_token_bf16_global_only"]
    assert sum(g.n_layers * g.state_elems for g in m.layer_groups) == d["recurrent_state_elems_per_request"]
    assert m.native_context == d["native_context"]


@pytest.mark.parametrize("name", BUILT)
def test_attention_intensity_matches_the_independent_count(name):
    step = decode_step(load_model(name), 64, 1)  # within every window, so all attention layers count
    assert step.flops_attn / step.kv_traffic_bytes == pytest.approx(DERIVED[name]["I_kv_bf16"], rel=1e-12)


@pytest.mark.parametrize("name", BUILT)
def test_weights_read_at_batch_one_are_the_active_parameters(name):
    m = load_model(name)
    assert m.weight_bytes_read(1) == pytest.approx(2 * m.n_params_active, rel=1e-12)
    assert m.weight_bytes() == 2 * m.n_params


@pytest.mark.parametrize("name", BUILT)
def test_dense_models_without_windows_are_uniform(name):
    m = load_model(name)
    assert m.is_uniform == (name in UNIFORM)
    if m.is_uniform:
        assert ratios(m, 8192, 4).traffic_ratio > 0  # the Phase 1 closed forms apply


def test_layer_layouts():
    assert [(g.n_layers, g.window) for g in ZOO["Gemma-3-27B"].layer_groups] == [(52, 1024), (10, None)]
    assert [(g.n_layers, g.window) for g in ZOO["Gemma-3-4B"].layer_groups] == [(29, 1024), (5, None)]
    assert [(g.n_layers, g.window) for g in ZOO["Gemma-2-9B"].layer_groups] == [(21, 4096), (21, None)]
    assert [(g.n_layers, g.window) for g in ZOO["gpt-oss-120b"].layer_groups] == [(18, 128), (18, None)]
    assert [(g.n_layers, g.window) for g in ZOO["Mistral-7B-v0.1"].layer_groups] == [(32, 4096)]
    assert [(g.kind, g.n_layers) for g in ZOO["Jamba-v0.1"].layer_groups] == [("attention", 4), ("recurrent", 28)]
    assert [(g.kind, g.n_layers) for g in ZOO["Qwen3-Next-80B-A3B"].layer_groups] == [("attention", 12), ("recurrent", 36)]
    v3 = ZOO["DeepSeek-V3"]
    assert [(g.kind, g.latent_dim, g.rope_dim) for g in v3.layer_groups] == [("latent", 512, 64)]
    assert (v3.moe.n_experts, v3.moe.top_k) == (256, 8)
    assert (ZOO["Mixtral-8x7B"].moe.n_experts, ZOO["Mixtral-8x7B"].moe.top_k) == (8, 2)


def test_existing_llama_models_are_kept_and_agree_with_their_configurations():
    assert ZOO["Llama-3-8B"] is LLAMA3_8B and ZOO["Llama-3-70B"] is LLAMA3_70B
    for existing in (LLAMA3_8B, LLAMA3_70B):
        built = model_from_hf_config(existing.name, read_config(existing.name))
        assert built.is_uniform
        assert built.kv_elems_per_token == existing.kv_elems_per_token and built.attn_width == existing.attn_width
        assert built.n_params == pytest.approx(existing.n_params, rel=1e-3)  # model card rounds to 8.03B and 70.6B


def test_llama_31_has_the_shapes_of_llama_3():
    for a, b in (("Llama-3.1-8B", LLAMA3_8B), ("Llama-3.1-70B", LLAMA3_70B)):
        m = load_model(a)
        assert (m.kv_elems_per_token, m.attn_width) == (b.kv_elems_per_token, b.attn_width)
        assert m.native_context == 131072


@pytest.mark.parametrize("name", PHASE2_MODELS)
def test_every_model_evaluates_for_every_kv_format(name):
    m = ZOO[name]
    for fmt in KV_FORMATS.values():
        for sparsity in (None, QuestSparsity(1024)):
            for context in (2048, 262144):
                r = evaluate(decode_step(m, context, 16, fmt, sparsity), BASELINE)
                assert r.throughput > 0 and r.t_hbm > 0


def test_capacity_needs_of_the_largest_models():
    small = decode_step(ZOO["DeepSeek-V3"], 2048, 1)
    assert not fits_in_hbm(small, BASELINE)  # 1.34 TB of BF16 weights
    assert fits_in_hbm(small, replace(BASELINE, n_chips=8))
    assert fits_in_hbm(decode_step(ZOO["Qwen3-30B-A3B"], 2048, 1, INT2_KIVI), BASELINE)


def test_hybrid_and_latent_models_hold_far_less_kv_than_dense_attention():
    context = 131072
    per_token = {n: decode_step(ZOO[n], context, 1, BF16).kv_footprint_bytes / context for n in PHASE2_MODELS}
    assert per_token["Jamba-v0.1"] < per_token["Llama-3-8B"] / 7
    assert per_token["DeepSeek-V3"] < per_token["Llama-3-70B"] / 4
    assert per_token["Llama-2-7B"] == 4 * per_token["Llama-3-8B"]  # MHA: 32 KV heads against 8
