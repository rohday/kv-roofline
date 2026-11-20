"""Speedups, ceilings and switch points for any model (Phase 2 plan, Sections 5.2, 5.3, 5.7 to 5.9; Section 8, check 4).

Each closed form is checked against throughput ratios of the decode model (`evaluate`), and
reduces to the Phase 1 form for uniform models.
"""

from dataclasses import replace

import pytest

from kvroofline.analysis import ceilings as phase1
from kvroofline.analysis.boundaries import kv_over_hbm_switch_ratio
from kvroofline.analysis.general import general_ratios
from kvroofline.analysis.general_ceilings import (
    compression_ceiling,
    compression_speedup,
    hbm_ceiling,
    hbm_speedup,
    speculative_speedup,
    sram_gain_ceiling,
    switch_point,
    traffic_split,
)
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.hierarchical_roofline import evaluate
from kvroofline.workload import BF16, FP8, INT2_KIVI, LLAMA3_8B, QuestSparsity, SpeculativeDecoding, decode_step
from kvroofline.workload.model_zoo import PHASE2_MODELS, ZOO

MiB, GiB = 2**20, 2**30
NO_SRAM = replace(BASELINE, sram_capacity=0.0, n_chips=8)  # 8 chips so that every model fits
WORKLOADS = ((2048, 1), (32768, 16), (131072, 4), (8192, 256))


def throughput(model, context, batch, hw, kv_format=BF16, sparsity=None, speculative=None):
    return evaluate(decode_step(model, context, batch, kv_format, sparsity, 2.0, speculative), hw).throughput


# --- reduction to Phase 1 ---------------------------------------------------------------------------------------


def test_uniform_models_reduce_to_the_phase1_forms():
    for context, batch in WORKLOADS:
        r = general_ratios(LLAMA3_8B, context, batch)
        rho = r.traffic_ratio
        assert traffic_split(r) == (pytest.approx(rho), 0.0)
        for byte_reduction in (2, 5.3, 40):
            assert compression_speedup(r, byte_reduction) == pytest.approx(phase1.compression_speedup(rho, byte_reduction), rel=1e-12)
        assert compression_ceiling(r) == pytest.approx(phase1.compression_ceiling(rho), rel=1e-12)
    for k in (1.2, 1.79, 3.58):
        for byte_reduction in (1.5, 4, 8, 40):
            assert switch_point(k, byte_reduction) == kv_over_hbm_switch_ratio(k, byte_reduction)
    r = general_ratios(LLAMA3_8B, 2048, 1)
    q, x, x0 = 16 / 3.35, GiB / r.weight_read, 37.5 * MiB / r.weight_read
    assert sram_gain_ceiling(r, GiB, 37.5 * MiB, q) == pytest.approx(phase1.sram_gain_from_capacity(x, x, x0, q), rel=1e-12)


# --- HBM bandwidth -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", PHASE2_MODELS)
def test_hbm_speedup_is_exact_at_the_flat_roofline(name):
    m = ZOO[name]
    for context, batch in WORKLOADS:
        r = general_ratios(m, context, batch, hw=NO_SRAM)
        for k in (1.2, 1.79, 3.58):
            measured = throughput(m, context, batch, replace(NO_SRAM, hbm_bandwidth=k * 3.35e12)) / throughput(m, context, batch, NO_SRAM)
            assert hbm_speedup(r, k) == pytest.approx(measured, rel=1e-12)
            assert hbm_speedup(r, k) <= min(k, hbm_ceiling(r)) * (1 + 1e-12)


def test_latent_attention_caps_the_hbm_gain_where_kv_dominates():
    """Plan Section 5.3: with I_kv = 241.8 close to the ridge, DeepSeek-V3 gains less than k once KV traffic dominates.

    I is a weighted mean of the weight side and I_kv, so the cap needs rho well above 1: here FP8 weights
    (more room for KV on 8 chips), batch 32 and 256K context give rho = 1.36 and I = 142.
    """
    v3 = general_ratios(ZOO["DeepSeek-V3"], 262144, 32, hw=NO_SRAM, bytes_per_weight=1.0)
    assert v3.fits and v3.traffic_ratio > 1.2 and 120 < v3.intensity < 160
    assert hbm_ceiling(v3) < 2.5 and hbm_speedup(v3, 3.58) == pytest.approx(hbm_ceiling(v3))
    weight_dominated = general_ratios(ZOO["DeepSeek-V3"], 131072, 1, hw=NO_SRAM)  # KV only 12% of the weights read
    assert weight_dominated.intensity < 30 and hbm_speedup(weight_dominated, 3.58) == pytest.approx(3.58)
    dense = general_ratios(LLAMA3_8B, 131072, 16, hw=NO_SRAM)
    assert hbm_speedup(dense, 3.58) == pytest.approx(3.58)


# --- KV compression ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", PHASE2_MODELS)
@pytest.mark.parametrize("design", [(INT2_KIVI, None), (BF16, QuestSparsity(1024)), (FP8, QuestSparsity(2048))], ids=["kivi", "quest", "fp8+quest"])
def test_compression_speedup_while_memory_bound(name, design):
    m, (kv_format, sparsity) = ZOO[name], design
    for context, batch in WORKLOADS:
        base = general_ratios(m, context, batch, hw=NO_SRAM)
        comp = general_ratios(m, context, batch, kv_format, sparsity, NO_SRAM)
        if base.compute_bound or comp.compute_bound:
            continue
        byte_reduction = base.kv_traffic / comp.kv_traffic
        measured = throughput(m, context, batch, NO_SRAM, kv_format, sparsity) / throughput(m, context, batch, NO_SRAM)
        assert compression_speedup(base, byte_reduction) == pytest.approx(measured, rel=1e-12)
        assert measured <= compression_ceiling(base) * (1 + 1e-12)


def test_recurrent_state_lowers_the_compression_ceiling():
    for name in ("Jamba-v0.1", "Qwen3-Next-80B-A3B"):
        r = general_ratios(ZOO[name], 32768, 64)
        rho_kv, rho_rec = traffic_split(r)
        assert rho_rec > 0
        assert compression_ceiling(r) == pytest.approx((1 + rho_kv + rho_rec) / (1 + rho_rec))
        assert compression_ceiling(r) < 1 + r.traffic_ratio


def test_switch_point_with_recurrent_state_matches_the_decode_model():
    """At the context where compression and faster HBM give the same speedup, rho_kv equals the switch point."""
    m, k, batch = ZOO["Qwen3-Next-80B-A3B"], 1.79, 16
    fast = replace(NO_SRAM, hbm_bandwidth=k * 3.35e12)

    def gap(c):
        return throughput(m, c, batch, NO_SRAM, INT2_KIVI) - throughput(m, c, batch, fast)

    lo, hi = 1e3, 1e7
    assert gap(lo) < 0 < gap(hi)
    for _ in range(200):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    base = general_ratios(m, hi, batch, hw=NO_SRAM)
    byte_reduction = base.kv_traffic / general_ratios(m, hi, batch, INT2_KIVI, hw=NO_SRAM).kv_traffic
    rho_kv, rho_rec = traffic_split(base)
    assert rho_kv == pytest.approx(switch_point(k, byte_reduction, rho_rec), rel=1e-6)
    assert switch_point(k, byte_reduction, rho_rec) > switch_point(k, byte_reduction)  # the state raises it


# --- speculative decoding ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", PHASE2_MODELS)
def test_speculative_speedup_is_exact(name):
    m, spec = ZOO[name], SpeculativeDecoding(3, 0.8)
    for context, batch in WORKLOADS:
        plain = general_ratios(m, context, batch, hw=NO_SRAM)
        fast = general_ratios(m, context, batch, hw=NO_SRAM, speculative=spec)
        measured = throughput(m, context, batch, NO_SRAM, speculative=spec) / throughput(m, context, batch, NO_SRAM)
        assert speculative_speedup(plain, fast) == pytest.approx(measured, rel=1e-12)
        h0, h1 = (r.weight_read + r.kv_traffic + r.state_traffic for r in (plain, fast))
        assert h1 >= h0 if m.moe is not None else h1 == h0  # MoE: every verified position is routed (more experts, until all are read)
        if not fast.compute_bound and not plain.compute_bound:
            assert measured == pytest.approx(spec.tokens_per_step * h0 / h1, rel=1e-12)  # memory-bound
        if h1 > h0 or fast.compute_bound:
            assert measured < spec.tokens_per_step


def test_speculation_gains_less_where_attention_is_near_the_ridge():
    """At 12 TB/s (R = 82) verifying 4 positions pushes DeepSeek-V3 at B = 16 past the ridge (I_kv = 241.8), but not
    Llama-3-8B (I_kv = 4). DeepSeek-V3 also reads more experts (4 B tokens routed), so it gains far less than tau."""
    spec = SpeculativeDecoding(3, 0.8)
    hbm12 = replace(NO_SRAM, hbm_bandwidth=12e12)
    v3_plain = general_ratios(ZOO["DeepSeek-V3"], 131072, 16, hw=hbm12)
    v3_spec = general_ratios(ZOO["DeepSeek-V3"], 131072, 16, hw=hbm12, speculative=spec)
    llama = speculative_speedup(general_ratios(LLAMA3_8B, 131072, 16, hw=hbm12), general_ratios(LLAMA3_8B, 131072, 16, hw=hbm12, speculative=spec))
    assert llama == pytest.approx(spec.tokens_per_step)
    assert not v3_plain.compute_bound and v3_spec.compute_bound
    assert v3_spec.weight_read / v3_plain.weight_read == pytest.approx(ZOO["DeepSeek-V3"].weight_bytes_read(64) / ZOO["DeepSeek-V3"].weight_bytes_read(16))
    h0, h1 = (r.weight_read + r.kv_traffic + r.state_traffic for r in (v3_plain, v3_spec))
    v3 = speculative_speedup(v3_plain, v3_spec)
    assert v3 == pytest.approx(spec.tokens_per_step * h0 * v3_plain.ridge_point / (h1 * v3_spec.intensity))
    assert 1 < v3 < 0.5 * spec.tokens_per_step


def test_speculation_on_moe_reads_the_experts_of_every_verified_position():
    """DeepSeek-V3 at B = 1: 4 routed tokens read about 31 of 256 experts per layer instead of 8, so the memory-bound
    speedup is tau W_0 / W_1, well below tau; a dense model gains tau."""
    spec = SpeculativeDecoding(3, 0.8)
    m = ZOO["DeepSeek-V3"]
    plain, fast = general_ratios(m, 32768, 1, hw=NO_SRAM), general_ratios(m, 32768, 1, hw=NO_SRAM, speculative=spec)
    assert fast.weight_read == pytest.approx(m.weight_bytes_read(4))
    assert m.moe.active_experts(4) == pytest.approx(256 * (1 - (1 - 8 / 256) ** 4))
    assert not fast.compute_bound
    assert speculative_speedup(plain, fast) < 0.5 * spec.tokens_per_step


# --- SRAM ceiling by model size ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["Llama-3.2-1B", "Llama-3-8B", "Mixtral-8x7B", "Jamba-v0.1", "Qwen3-Next-80B-A3B", "Gemma-3-4B"])
@pytest.mark.parametrize("bpw", [2.0, 1.0])
def test_sram_ceiling_equals_the_best_gain_over_contexts(name, bpw):
    m, batch, q = ZOO[name], 1, 16 / 3.35
    small = replace(BASELINE, sram_bandwidth=16e12)  # baseline SRAM, 37.5 MiB
    large = replace(small, sram_capacity=GiB)

    def gain(c):
        s = decode_step(m, c, batch, BF16, None, bpw)
        return evaluate(s, large).throughput / evaluate(s, small).throughput

    lo, hi = 1.0, 1e9  # context at which the KV footprint equals 1 GiB
    for _ in range(200):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if general_ratios(m, mid, batch, bytes_per_weight=bpw).kv_footprint < GiB else (lo, mid)
    ceiling = sram_gain_ceiling(general_ratios(m, hi, batch, bytes_per_weight=bpw), GiB, 37.5 * MiB, q)
    assert gain(hi) == pytest.approx(ceiling, rel=1e-6)
    assert gain(hi * 0.7) < ceiling and gain(hi * 1.4) < ceiling


def test_sram_ceiling_grows_as_the_weights_shrink():
    """Plan Section 5.9: x = S_SRAM / W, so 1 GiB is worth far more to a 1B model, and more with FP8 weights."""
    q = 16 / 3.35
    ceiling = {n: sram_gain_ceiling(general_ratios(ZOO[n], 2048, 1), GiB, 37.5 * MiB, q) for n in ("Llama-3.2-1B", "Llama-3-8B", "Llama-3-70B")}
    assert ceiling["Llama-3.2-1B"] > 1.25 > ceiling["Llama-3-8B"] > ceiling["Llama-3-70B"] > 1
    fp8 = sram_gain_ceiling(general_ratios(ZOO["Llama-3.2-1B"], 2048, 1, bytes_per_weight=1.0), GiB, 37.5 * MiB, q)
    assert fp8 > ceiling["Llama-3.2-1B"]
