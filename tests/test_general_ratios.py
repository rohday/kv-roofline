"""Generalized governing ratios and boundaries (Phase 2 plan, Sections 5.1 to 5.6, and Section 8, checks 2 and 4).

Three kinds of check, as in Phase 1 (results.md, Section 4.7):
- reduction: for uniform dense BF16 models the general ratios equal the Phase 1 ratios;
- transcription: for every Phase 2 model the ratios equal those of the decode model;
- independent: the boundaries equal those found by bisection on the decode model's own output.
"""

from dataclasses import replace

import pytest

from kvroofline.analysis import boundaries as phase1_boundaries
from kvroofline.analysis.general import (
    C_MAX,
    capacity_context,
    compute_bound_intervals,
    crossover_closed_form,
    crossover_context,
    general_ratios,
    traffic_ratio_limit,
    window_traffic_cap,
)
from kvroofline.analysis.ratios import ratios as phase1_ratios
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.hierarchical_roofline import evaluate, fits_in_hbm
from kvroofline.workload import (
    ALL_KV_FORMATS,
    BF16,
    FP8,
    INT2_KIVI,
    KV_FORMATS,
    LLAMA3_8B,
    LLAMA3_70B,
    QuestSparsity,
    SpeculativeDecoding,
    decode_step,
)
from kvroofline.workload.model_zoo import PHASE2_MODELS, ZOO

QUEST = QuestSparsity(1024)
HBM12 = replace(BASELINE, hbm_bandwidth=12e12)
NO_SRAM = replace(BASELINE, sram_capacity=0.0)


def step_ratios(step, hw=BASELINE):
    """rho, phi and I of a decode step, from the decode model's own totals."""
    rho = (step.kv_traffic_bytes + step.state_traffic_bytes) / step.weight_bytes
    phi = (step.weight_capacity_bytes + step.kv_footprint_bytes + step.state_footprint_bytes) / (hw.hbm_capacity * hw.n_chips)
    return rho, phi, step.flops / step.hbm_bytes


def bisect(predicate, lo=1.0, hi=C_MAX):
    """Independent bisection, for the checks only."""
    if not predicate(hi):
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if predicate(mid) else (mid, hi)
    return hi


# --- reduction to Phase 1 ------------------------------------------------------------------------------


@pytest.mark.parametrize("model", [LLAMA3_8B, LLAMA3_70B])
@pytest.mark.parametrize("kv_format", list(KV_FORMATS.values()))
@pytest.mark.parametrize("sparsity", [None, QUEST])
def test_uniform_models_reduce_to_the_phase1_ratios(model, kv_format, sparsity):
    for context in (128, 4096, 131072):
        for batch in (1, 16, 256):
            g, p = general_ratios(model, context, batch, kv_format, sparsity), phase1_ratios(model, context, batch, kv_format, sparsity)
            assert g.traffic_ratio == pytest.approx(p.traffic_ratio, rel=1e-12)
            assert g.capacity_ratio == pytest.approx(p.capacity_ratio, rel=1e-12)
            assert g.intensity == pytest.approx(p.intensity, rel=1e-12)
            assert g.kv_intensity == pytest.approx(p.kv_intensity, rel=1e-12)
            assert g.weight_flop_rate == pytest.approx(1.0, rel=1e-15) and g.positions == 1


@pytest.mark.parametrize("model", [LLAMA3_8B, LLAMA3_70B])
@pytest.mark.parametrize("kv_format", [BF16, INT2_KIVI])
@pytest.mark.parametrize("sparsity", [None, QUEST])
def test_uniform_boundaries_equal_the_phase1_boundaries(model, kv_format, sparsity):
    for batch in (1, 16, 256):
        assert crossover_context(model, batch, kv_format, sparsity) == pytest.approx(
            phase1_boundaries.crossover_context(model, batch, kv_format, sparsity), rel=1e-8)
        phase1 = phase1_boundaries.capacity_context(model, batch, kv_format)
        if phase1 is not None and phase1 > 1:
            assert capacity_context(model, batch, kv_format) == pytest.approx(phase1, rel=1e-8)


# --- transcription: every Phase 2 model against the decode model --------------------------------------------


@pytest.mark.parametrize("name", PHASE2_MODELS)
def test_general_ratios_equal_the_decode_model(name):
    m = ZOO[name]
    for kv_format in ALL_KV_FORMATS.values():
        for sparsity in (None, QUEST):
            for bpw in (2.0, 1.0):
                for spec in (None, SpeculativeDecoding(3, 0.8, draft_params=1e9)):
                    for context, batch in ((100, 1), (8192, 16), (262144, 64)):
                        step = decode_step(m, context, batch, kv_format, sparsity, bpw, spec)
                        g = general_ratios(m, context, batch, kv_format, sparsity, NO_SRAM, bpw, spec)
                        rho, phi, intensity = step_ratios(step)
                        assert g.traffic_ratio == pytest.approx(rho, rel=1e-12)
                        assert g.capacity_ratio == pytest.approx(phi, rel=1e-12)
                        assert g.intensity == pytest.approx(intensity, rel=1e-12)
                        assert g.fits == fits_in_hbm(step, NO_SRAM)
                        assert g.throughput == pytest.approx(evaluate(step, NO_SRAM).throughput, rel=1e-12)


# --- independent checks of the boundaries --------------------------------------------------------------------

CHECKED = ("Llama-3.2-1B", "Llama-2-7B", "Gemma-3-27B", "Mixtral-8x7B", "Qwen3-30B-A3B", "gpt-oss-120b", "DeepSeek-V2-Lite",
           "Jamba-v0.1", "Qwen3-Next-80B-A3B")


@pytest.mark.parametrize("name", CHECKED)
@pytest.mark.parametrize("kv_format", [BF16, INT2_KIVI, FP8])
def test_crossover_matches_bisection_on_the_decode_model(name, kv_format):
    m = ZOO[name]
    for batch in (1, 16, 256):
        def rho_at_least_one(c):
            s = decode_step(m, c, batch, kv_format, QUEST)
            return s.kv_traffic_bytes + s.state_traffic_bytes >= s.weight_bytes
        expected = bisect(rho_at_least_one)
        got = crossover_context(m, batch, kv_format, QUEST)
        assert (got is None) == (expected is None)
        if got is not None:
            assert got == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("name", CHECKED)
@pytest.mark.parametrize("kv_format", [BF16, INT2_KIVI])
def test_capacity_wall_matches_the_decode_models_capacity_check(name, kv_format):
    m = ZOO[name]
    for batch in (1, 16, 256):
        wall = capacity_context(m, batch, kv_format)
        if wall is None:  # every context fits
            assert fits_in_hbm(decode_step(m, C_MAX, batch, kv_format), BASELINE)
        elif wall == 0.0:  # the weights alone do not fit
            assert not fits_in_hbm(decode_step(m, 1, batch, kv_format), BASELINE)
        else:
            assert fits_in_hbm(decode_step(m, wall * (1 - 1e-6), batch, kv_format), BASELINE)
            assert not fits_in_hbm(decode_step(m, wall * (1 + 1e-6), batch, kv_format), BASELINE)


@pytest.mark.parametrize("name", ("Llama-3-8B", "Mixtral-8x7B", "DeepSeek-V3", "Gemma-3-27B", "Jamba-v0.1"))
@pytest.mark.parametrize("hw", [BASELINE, HBM12], ids=["3.35TBs", "12TBs"])
def test_compute_bound_intervals_match_the_decode_models_limiter(name, hw):
    m, hw = ZOO[name], replace(hw, sram_capacity=0.0, n_chips=8)
    for batch in (1, 64, 256):
        intervals = compute_bound_intervals(m, batch, BF16, None, hw)
        for c in (64, 512, 2048, 16384, 131072, 1e6, 1e8):
            inside = any(lo <= c <= hi for lo, hi in intervals)
            assert (evaluate(decode_step(m, c, batch), hw).limiter == "compute") == inside, (batch, c, intervals)


# --- closed forms and the plan's predictions -------------------------------------------------------------------


@pytest.mark.parametrize("name", ("Llama-3-8B", "Llama-2-7B", "Mixtral-8x7B", "Qwen3-235B-A22B", "DeepSeek-V3", "Jamba-v0.1", "Qwen3-Next-80B-A3B"))
@pytest.mark.parametrize("kv_format", [BF16, FP8])
@pytest.mark.parametrize("bpw", [2.0, 1.0])
def test_crossover_closed_form(name, kv_format, bpw):
    m = ZOO[name]
    for batch in (1, 4, 16, 256):
        closed = crossover_closed_form(m, batch, kv_format, bpw)
        solved = crossover_context(m, batch, kv_format, None, bpw)
        assert (closed is None) == (solved is None)
        if closed is not None:
            assert closed == pytest.approx(solved, rel=1e-8)


def test_moe_crossover_follows_the_weights_read_by_the_batch():
    """Plan Section 5.4: C1 = W_r(B) / (B b s); W_r grows with B until every expert is read."""
    m = ZOO["Mixtral-8x7B"]
    b = 2 * 32 * 8 * 128 * 2
    for batch in (1, 2, 8, 64):
        assert crossover_closed_form(m, batch) == pytest.approx(m.weight_bytes_read(batch) / (batch * b), rel=1e-12)
    assert crossover_closed_form(m, 1) == pytest.approx(2 * m.n_params_active / b)  # active parameters at B = 1


def test_fp8_weights_halve_the_crossover():
    for name in ("Llama-3-8B", "Mixtral-8x7B"):
        assert crossover_closed_form(ZOO[name], 16, BF16, 1.0) == pytest.approx(crossover_closed_form(ZOO[name], 16, BF16, 2.0) / 2)


def test_windowed_only_models_have_a_bounded_traffic_ratio():
    """Plan Section 5.5: with no global layer, rho stays below B C_w b s / W for every context."""
    m = ZOO["Mistral-7B-v0.1"]
    for batch in (1, 16, 64):
        cap = window_traffic_cap(m, batch)
        assert traffic_ratio_limit(m, batch) == pytest.approx(cap, rel=1e-12)
        assert general_ratios(m, 4096, batch).traffic_ratio == pytest.approx(cap, rel=1e-12)
        assert general_ratios(m, 10**7, batch).traffic_ratio == pytest.approx(cap, rel=1e-12)
        assert (crossover_context(m, batch) is None) == (cap < 1)
    assert window_traffic_cap(m, 1) < 1 < window_traffic_cap(m, 64)
    assert capacity_context(m, 1) is None  # the cache stops at the window, so every context fits at B = 1
    assert traffic_ratio_limit(ZOO["Gemma-3-27B"], 1) == float("inf")


def test_hybrid_state_shifts_the_crossover_by_its_traffic():
    """Plan Section 5.6: the state adds 2 S to the traffic at every context, so C1 = (W_r - 2 S) / (B b s)."""
    m = ZOO["Qwen3-Next-80B-A3B"]
    r = general_ratios(m, 1.0, 16)
    b = sum(g.kv_elems_per_token for g in m.layer_groups if g.caches_tokens) * 2
    assert crossover_context(m, 16) == pytest.approx((r.weight_read - r.state_traffic) / (16 * b), rel=1e-8)
    assert general_ratios(m, 2048, 16).state_traffic == general_ratios(m, 262144, 16).state_traffic


def test_latent_attention_is_compute_bound_at_long_context_with_fast_hbm():
    """Plan Section 5.3: I_kv of DeepSeek-V3 (241.8) lies below the baseline ridge (295) and above the 12 TB/s ridge (82)."""
    m = ZOO["DeepSeek-V3"]
    assert general_ratios(m, 8192, 1).kv_intensity == pytest.approx(128 * (4 * 512 + 2 * 64) / (576 * 2))
    assert compute_bound_intervals(m, 1, hw=BASELINE) == []
    (lo, hi), = compute_bound_intervals(m, 1, hw=HBM12)
    assert hi == C_MAX and 1e3 < lo < 1e6  # every context above lo is compute-bound
    assert general_ratios(m, 2 * lo, 1, hw=HBM12).compute_bound and not general_ratios(m, lo / 2, 1, hw=HBM12).compute_bound


def test_speculation_widens_the_short_context_compute_region():
    m = LLAMA3_8B
    plain = compute_bound_intervals(m, 256, hw=HBM12)
    spec = compute_bound_intervals(m, 256, hw=HBM12, speculative=SpeculativeDecoding(3, 0.8))
    assert plain and spec and plain[0][0] == spec[0][0] == 1.0 and spec[0][1] > plain[0][1]
