"""Layer groups and mixture of experts in the decode step (Phase 2 plan, Section 4, items 1, 2 and 10).

The limiting cases of plan Section 8 are checked against the uniform model, and each
new feature against a value computed by hand.
"""

from dataclasses import fields, replace

import pytest

from kvroofline.analysis.boundaries import traffic_ratio_at_wall
from kvroofline.analysis.ratios import ratios
from kvroofline.cost.energy import step_energy
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.hierarchical_roofline import evaluate, fits_in_hbm
from kvroofline.workload import (
    ATTENTION,
    BF16,
    INT2_KIVI,
    INT8,
    LATENT,
    LLAMA3_8B,
    RECURRENT,
    AttentionShape,
    LayerGroup,
    ModelConfig,
    MoESpec,
    QuestSparsity,
    decode_step,
    kv_weight_crossover,
)

QUEST_1K = QuestSparsity(token_budget=1024)
LLAMA_GROUP = LayerGroup(32, ATTENTION, n_heads=32, n_kv_heads=8, head_dim=128)
COMPARED = [f.name for f in fields(decode_step(LLAMA3_8B, 2048, 1)) if f.name not in ("model", "uniform")]


def with_groups(model: ModelConfig, *groups: LayerGroup, **changes) -> ModelConfig:
    return replace(model, name=model.name + " (groups)", groups=groups, **changes)


# --- limiting cases: each must reduce exactly to the uniform model -----------------------------


@pytest.mark.parametrize("kv_format", [BF16, INT8, INT2_KIVI])
@pytest.mark.parametrize("sparsity", [None, QUEST_1K])
@pytest.mark.parametrize("context", [100, 2048, 131072])
def test_one_explicit_group_equals_uniform_model(kv_format, sparsity, context):
    explicit = with_groups(LLAMA3_8B, LLAMA_GROUP)
    a = decode_step(LLAMA3_8B, context, 16, kv_format, sparsity)
    b = decode_step(explicit, context, 16, kv_format, sparsity)
    assert {k: getattr(a, k) for k in COMPARED} == {k: getattr(b, k) for k in COMPARED}
    assert a.uniform and not b.uniform


@pytest.mark.parametrize("kv_format", [BF16, INT2_KIVI])
def test_window_at_least_the_context_equals_global_attention(kv_format):
    windowed = with_groups(LLAMA3_8B, replace(LLAMA_GROUP, window=262144))
    for context in (2048, 262144):
        a = decode_step(LLAMA3_8B, context, 4, kv_format, QUEST_1K)
        b = decode_step(windowed, context, 4, kv_format)  # a windowed layer is read in full
        c = decode_step(LLAMA3_8B, context, 4, kv_format)
        assert b.kv_footprint_bytes == a.kv_footprint_bytes == c.kv_footprint_bytes
        assert b.kv_traffic_bytes == c.kv_traffic_bytes


def test_mha_is_gqa_with_as_many_kv_heads_as_query_heads():
    mha = replace(LLAMA3_8B, name="MHA", n_kv_heads=32)
    step = decode_step(mha, 4096, 1)
    assert step.kv_footprint_bytes == 2 * 32 * 32 * 128 * 2 * 4096  # 512 KiB per token, 4x Llama-3-8B
    assert step.flops_attn / step.kv_traffic_bytes == pytest.approx(1.0)  # I_kv = H_q / H_kv = 1 in BF16


def test_moe_with_one_expert_equals_the_dense_model():
    dense = replace(LLAMA3_8B, n_params=8e9)
    moe = replace(dense, name="MoE 1 of 1", moe=MoESpec(n_experts=1, top_k=1, expert_params=5e9))
    for batch in (1, 16, 256):
        a, b = decode_step(dense, 32768, batch), decode_step(moe, 32768, batch)
        assert b.weight_bytes == a.weight_bytes == 16e9
        assert b.flops_dense == a.flops_dense
        assert b.weight_capacity_bytes == a.weight_capacity_bytes


# --- mixture of experts ----------------------------------------------------------------------------


MIXTRAL_LIKE = replace(LLAMA3_8B, name="Mixtral-like", n_params=46e9, moe=MoESpec(n_experts=8, top_k=2, expert_params=5e9))


def test_moe_reads_shared_weights_and_the_distinct_experts_of_the_batch():
    shared = 46e9 - 8 * 5e9  # 6e9
    assert MIXTRAL_LIKE.shared_params == shared
    assert MIXTRAL_LIKE.n_params_active == shared + 2 * 5e9
    assert MIXTRAL_LIKE.moe.active_experts(1) == 2.0
    assert MIXTRAL_LIKE.moe.active_experts(2) == pytest.approx(8 * (1 - 0.75**2))
    one = decode_step(MIXTRAL_LIKE, 4096, 1)
    assert one.weight_bytes == 2 * (shared + 2 * 5e9)
    assert one.weight_capacity_bytes == 2 * 46e9
    assert one.flops_dense == 2 * (shared + 2 * 5e9)
    big = decode_step(MIXTRAL_LIKE, 4096, 256)
    assert big.weight_bytes == pytest.approx(2 * 46e9)  # every expert is read at large batch
    assert big.flops_dense == 256 * one.flops_dense  # FLOPs follow the active parameters, not the experts read


def test_moe_weight_traffic_grows_with_batch_toward_the_stored_weights():
    reads = [MIXTRAL_LIKE.weight_bytes_read(b) for b in (1, 2, 4, 8, 16, 64)]
    assert reads == sorted(reads) and reads[-1] <= MIXTRAL_LIKE.weight_bytes()


def test_capacity_counts_every_expert_while_traffic_counts_those_read():
    step = decode_step(MIXTRAL_LIKE, 2048, 1)
    between = (step.weight_bytes + step.weight_capacity_bytes) / 2 + step.kv_footprint_bytes
    hw = replace(BASELINE, hbm_capacity=between)
    assert not fits_in_hbm(step, hw)  # would fit if only the weights read were stored
    r = evaluate(step, BASELINE)
    assert r.t_hbm == pytest.approx((step.weight_bytes + r.hbm_kv_bytes) / BASELINE.hbm_bandwidth)


# --- sliding windows and local-global mixes ----------------------------------------------------------


def test_windowed_layers_stop_growing_at_the_window():
    mistral_like = with_groups(LLAMA3_8B, replace(LLAMA_GROUP, window=4096))
    at_window = decode_step(mistral_like, 4096, 2)
    beyond = decode_step(mistral_like, 32768, 2)
    assert beyond.kv_footprint_bytes == at_window.kv_footprint_bytes == 2 * 32 * 2048 * 4096 * 2
    assert beyond.flops_attn == at_window.flops_attn


def test_local_global_mix_and_quest_on_global_layers_only():
    mix = with_groups(
        LLAMA3_8B,
        LayerGroup(16, ATTENTION, 32, 8, 128, window=1024),
        LayerGroup(16, ATTENTION, 32, 8, 128),
    )
    context, batch = 32768, 4
    per_layer_token = 2 * 8 * 128 * 2  # bytes
    local = batch * 16 * per_layer_token * 1024
    glob = batch * 16 * per_layer_token * context
    dense = decode_step(mix, context, batch)
    assert dense.kv_footprint_bytes == local + glob
    assert mix.kv_elems_per_token_at(context) * 2 * batch * context == pytest.approx(local + glob)
    sparse = decode_step(mix, context, batch, BF16, QUEST_1K)
    rho_global = QUEST_1K.read_fraction(16, context)
    assert sparse.kv_footprint_bytes == dense.kv_footprint_bytes
    assert sparse.kv_traffic_bytes == pytest.approx(local + rho_global * glob)
    assert sparse.kv_read_fraction == pytest.approx(sparse.kv_traffic_bytes / sparse.kv_footprint_bytes)


# --- multi-head latent attention -------------------------------------------------------------------


DEEPSEEK_V3_LIKE = ModelConfig(
    "DeepSeek-V3-like", n_layers=61, d_model=7168, n_heads=128, n_kv_heads=128, head_dim=128, n_params=671e9,
    groups=(LayerGroup(61, LATENT, n_heads=128, latent_dim=512, rope_dim=64),),
    moe=MoESpec(n_experts=256, top_k=8, expert_params=58 * 3 * 7168 * 2048),
)


def test_latent_attention_caches_the_latent_and_rope_key():
    step = decode_step(DEEPSEEK_V3_LIKE, 8192, 2)
    assert step.kv_footprint_bytes == 2 * 8192 * 61 * (512 + 64) * 2  # 70,272 bytes per token
    # FLOP per KV byte with weight absorption: H (4 d_c + 2 d_r) / ((d_c + d_r) * 2) = 241.8
    assert step.flops_attn / step.kv_traffic_bytes == pytest.approx(128 * (4 * 512 + 2 * 64) / (576 * 2))


def test_kv_quantization_and_quest_apply_to_the_latent():
    bf16 = decode_step(DEEPSEEK_V3_LIKE, 65536, 1)
    kivi = decode_step(DEEPSEEK_V3_LIKE, 65536, 1, INT2_KIVI, QUEST_1K)
    assert kivi.kv_footprint_bytes < bf16.kv_footprint_bytes / 4
    assert kivi.kv_read_fraction == QUEST_1K.read_fraction(61, 65536)
    assert kivi.ops_dequant > 0


# --- recurrent layers --------------------------------------------------------------------------------


JAMBA_LIKE = with_groups(
    LLAMA3_8B,
    LayerGroup(4, ATTENTION, 32, 8, 128),
    LayerGroup(28, RECURRENT, state_elems=155_648, state_bytes_per_elem=4.0, state_flops_per_token=1e6),
)


def test_recurrent_state_is_fixed_size_read_and_written_every_step():
    state = 3 * 28 * 155_648 * 4.0
    short, long = decode_step(JAMBA_LIKE, 2048, 3), decode_step(JAMBA_LIKE, 262144, 3)
    for step in (short, long):
        assert step.state_footprint_bytes == state
        assert step.state_traffic_bytes == 2 * state
        assert step.flops_state == 3 * 28 * 1e6
        assert step.hbm_bytes == step.weight_bytes + step.kv_traffic_bytes + 2 * state
    assert long.kv_footprint_bytes == 3 * 4 * 2 * 8 * 128 * 2 * 262144  # only the attention layers grow


def test_recurrent_state_is_not_compressed_and_counts_in_capacity_time_and_energy():
    bf16, kivi = decode_step(JAMBA_LIKE, 32768, 8), decode_step(JAMBA_LIKE, 32768, 8, INT2_KIVI, QUEST_1K)
    assert kivi.state_traffic_bytes == bf16.state_traffic_bytes
    step = bf16
    hw = replace(BASELINE, hbm_capacity=step.weight_capacity_bytes + step.kv_footprint_bytes + step.state_footprint_bytes / 2)
    assert not fits_in_hbm(step, hw)
    r = evaluate(step, BASELINE)
    assert r.t_hbm == pytest.approx((step.weight_bytes + r.hbm_kv_bytes + step.state_traffic_bytes) / BASELINE.hbm_bandwidth)
    without_state = replace(step, state_traffic_bytes=0.0, flops_state=0.0)
    e, e0 = step_energy(r, BASELINE), step_energy(replace(r, step=without_state), BASELINE)
    assert e.hbm_read_kv - e0.hbm_read_kv == pytest.approx(e.hbm_read_kv * step.state_traffic_bytes / (r.hbm_kv_bytes + step.state_traffic_bytes))
    assert e.compute > e0.compute


# --- guards and validation ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", [JAMBA_LIKE, MIXTRAL_LIKE, DEEPSEEK_V3_LIKE])
def test_phase1_closed_forms_refuse_non_uniform_models(model):
    with pytest.raises(NotImplementedError):
        ratios(model, 8192, 1)
    with pytest.raises(NotImplementedError):
        traffic_ratio_at_wall(model)
    with pytest.raises(NotImplementedError):
        kv_weight_crossover(model, 16)
    with pytest.raises(NotImplementedError):
        model.kv_elems_per_token  # noqa: B018


def test_sparse_read_sram_mode_refuses_non_uniform_models():
    step = decode_step(MIXTRAL_LIKE, 32768, 4, BF16, QUEST_1K)
    with pytest.raises(NotImplementedError):
        evaluate(step, BASELINE, AttentionShape(4, 0.1, 64, 0.2, 1.0))


def test_invalid_configurations_are_rejected():
    with pytest.raises(ValueError):
        with_groups(LLAMA3_8B, LayerGroup(31, ATTENTION, 32, 8, 128))  # 31 of 32 layers
    with pytest.raises(ValueError):
        LayerGroup(4, LATENT, n_heads=8, latent_dim=512, rope_dim=64, window=1024)
    with pytest.raises(ValueError):
        LayerGroup(4, "mamba")
    with pytest.raises(ValueError):
        MoESpec(n_experts=8, top_k=9, expert_params=1e9)
    with pytest.raises(ValueError):
        replace(LLAMA3_8B, moe=MoESpec(n_experts=8, top_k=2, expert_params=2e9))  # experts exceed 8.03e9
