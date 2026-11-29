"""Efficiency per traffic class (`kvroofline.memory.efficiency`; Phase 4 plan, Sections 4.1 and 5)."""

from dataclasses import replace

import pytest

from kvroofline.analysis import ratios, step_time
from kvroofline.analysis import energy as closed_energy
from kvroofline.analysis.general import general_ratios
from kvroofline.analysis.general_ceilings import hbm_speedup, switch_point
from kvroofline.cost.energy import step_energy
from kvroofline.dse import regime_config as rc
from kvroofline.dse.sweep import sweep_workload
from kvroofline.dse.grid import DEFAULT_GRID
from kvroofline.memory import BASELINE, evaluate
from kvroofline.memory.efficiency import (
    CALIBRATED_EFFICIENCY,
    CALIBRATED_EFFICIENCY_HIGH,
    CALIBRATED_EFFICIENCY_LOW,
    NOMINAL_EFFICIENCY,
    class_time,
    effective_memory_efficiency,
)
from kvroofline.memory.three_tier import design_from_hardware, evaluate_three_tier, three_tier_energy
from kvroofline.workload import BF16, FP8, INT2_KIVI, LLAMA3_8B, QuestSparsity, decode_step
from kvroofline.workload.model_zoo import ZOO

ONES = NOMINAL_EFFICIENCY.fields()
WORKLOADS = ((LLAMA3_8B, 4096, 1), (LLAMA3_8B, 131072, 16), (ZOO["Qwen3-Next-80B-A3B"], 65536, 8), (ZOO["DeepSeek-V3"], 32768, 64))
NO_SRAM = rc.NO_SRAM


def chips(**kw):
    return replace(BASELINE, **kw)


@pytest.mark.parametrize("model,context,batch", WORKLOADS)
def test_all_efficiencies_one_equal_the_bound_exactly(model, context, batch):
    for fmt, sp in ((BF16, None), (INT2_KIVI, QuestSparsity(1024))):
        step = decode_step(model, context, batch, fmt, sp)
        old, new = evaluate(step, BASELINE), evaluate(step, chips(**ONES))
        assert (new.t_summed, new.t_overlapped, new.limiter) == (old.t_summed, old.t_overlapped, old.limiter)
        d_old, d_new = design_from_hardware(BASELINE), design_from_hardware(chips(**ONES))
        a, b = evaluate_three_tier(step, d_old), evaluate_three_tier(step, d_new)
        assert (b.t_summed, b.t_overlapped, b.t_prefetch, b.limiter) == (a.t_summed, a.t_overlapped, a.t_prefetch, a.limiter)
        assert three_tier_energy(b, d_new).total == three_tier_energy(a, d_old).total


@pytest.mark.parametrize("model,context,batch", WORKLOADS)
@pytest.mark.parametrize("eta", (0.65, 0.7))
def test_equal_efficiencies_scale_every_time_by_the_inverse(model, context, batch, eta):
    step = decode_step(model, context, batch, BF16, None)
    hw_one, hw_eta = chips(n_chips=2), chips(n_chips=2, efficiency=eta)
    hw_split = chips(n_chips=2, efficiency=eta, efficiency_kv=eta, efficiency_compute=eta)  # explicit, equal to the scalar
    one, scaled, split = evaluate(step, hw_one), evaluate(step, hw_eta), evaluate(step, hw_split)
    assert scaled.t_summed == pytest.approx(one.t_summed / eta, rel=1e-12)
    assert scaled.t_overlapped == pytest.approx(one.t_overlapped / eta, rel=1e-12)
    assert split.t_summed == scaled.t_summed
    t1 = evaluate_three_tier(step, design_from_hardware(hw_one))
    te = evaluate_three_tier(step, design_from_hardware(hw_eta))
    for name in ("t_summed", "t_overlapped", "t_prefetch"):
        assert getattr(te, name) == pytest.approx(getattr(t1, name) / eta, rel=1e-12)
    # the class split with equal efficiencies, summed the other way, gives the same
    assert sum(te.tier_times) == pytest.approx(te.t_memory / eta, rel=1e-12)


def test_effective_efficiency_reduces_to_the_class_values_in_the_limits():
    assert effective_memory_efficiency(1.0, 0.0, 0.7, 0.65) == pytest.approx(0.7)
    assert effective_memory_efficiency(0.0, 1.0, 0.7, 0.65) == pytest.approx(0.65)
    assert effective_memory_efficiency(3.0, 5.0, 0.6, 0.6) == 0.6
    # between the two, monotone in the KV share
    values = [effective_memory_efficiency(1.0, rho, 0.7, 0.65) for rho in (0.01, 0.1, 1, 10, 100)]
    assert values == sorted(values, reverse=True) and 0.65 < values[-1] < values[0] < 0.7
    assert class_time(2.0, 5.0, 0.5, 0.25) == pytest.approx(2.0 / 0.5 + 3.0 / 0.25)


def test_step_time_of_a_memory_bound_step_is_its_bytes_over_the_effective_bandwidth():
    hw = replace(NO_SRAM, **CALIBRATED_EFFICIENCY.fields())
    for context in (1, 4096, 131072, 10_000_000):
        step = decode_step(LLAMA3_8B, context, 4, BF16, None)
        r = evaluate(step, hw)
        w, k = step.weight_bytes, step.kv_traffic_bytes
        assert r.limiter == "hbm"
        eta = effective_memory_efficiency(w, k, hw.efficiency, hw.eta_kv)
        assert r.t_summed == pytest.approx((w + k) / (hw.hbm_bandwidth * eta), rel=1e-12)
        assert r.throughput == pytest.approx(4 / r.t_summed)
    short = evaluate(decode_step(LLAMA3_8B, 1, 1, BF16, None), hw)
    long = evaluate(decode_step(LLAMA3_8B, 10_000_000, 1, BF16, None), hw)
    assert short.t_summed * hw.hbm_bandwidth * 0.7 / short.step.weight_bytes == pytest.approx(1.0, rel=1e-3)  # weight-bound: eta_w
    assert long.t_summed * hw.hbm_bandwidth * 0.65 / long.hbm_bytes == pytest.approx(1.0, rel=2e-3)  # KV-bound: eta_kv


def test_compute_time_takes_the_compute_efficiency():
    hw = replace(NO_SRAM, efficiency=0.8, efficiency_kv=0.8, efficiency_compute=0.4)
    step = decode_step(LLAMA3_8B, 16, 4096, BF16, None)  # compute-bound
    r = evaluate(step, hw)
    assert r.limiter == "compute"
    assert r.t_summed == pytest.approx(r.t_compute / 0.4, rel=1e-12)


@pytest.mark.parametrize("model,context,batch", WORKLOADS)
def test_three_tier_path_equals_the_hierarchical_path_with_class_efficiencies(model, context, batch):
    for case in (CALIBRATED_EFFICIENCY, CALIBRATED_EFFICIENCY_LOW, CALIBRATED_EFFICIENCY_HIGH):
        hw = chips(n_chips=4, **case.fields())
        for fmt, sp in ((BF16, None), (INT2_KIVI, QuestSparsity(1024))):
            step = decode_step(model, context, batch, fmt, sp)
            a = evaluate(step, hw)
            d = design_from_hardware(hw)
            b = evaluate_three_tier(step, d, writes=False)
            assert b.t_summed == pytest.approx(a.t_summed, rel=1e-12)
            assert b.t_overlapped == pytest.approx(a.t_overlapped, rel=1e-12)
            assert (b.limiter == "compute") == (a.limiter == "compute")
            assert three_tier_energy(b, d).total == pytest.approx(step_energy(a, hw).total, rel=1e-12)


def test_static_energy_follows_the_step_time():
    step = decode_step(LLAMA3_8B, 65536, 16, BF16, None)
    nominal = evaluate(step, BASELINE)
    for case in (CALIBRATED_EFFICIENCY, CALIBRATED_EFFICIENCY_LOW, CALIBRATED_EFFICIENCY_HIGH):
        hw = chips(**case.fields())
        r = evaluate(step, hw)
        a, b = step_energy(nominal, BASELINE), step_energy(r, hw)
        assert b.step_time == r.t_summed
        for name in ("sram_leakage", "hbm_background"):
            assert getattr(b, name) / getattr(a, name) == pytest.approx(r.t_summed / nominal.t_summed, rel=1e-12)
        assert (b.hbm_read_weights, b.hbm_read_kv, b.compute) == (a.hbm_read_weights, a.hbm_read_kv, a.compute)
        design = design_from_hardware(hw)
        t = evaluate_three_tier(step, design, writes=False)
        e = three_tier_energy(t, design)
        assert sum(e.static) == pytest.approx(b.sram_leakage + b.hbm_background, rel=1e-12)
        assert e.step_time == t.t_summed


def test_closed_forms_follow_the_class_efficiencies():
    """Phase 1 closed form (uniform dense model, SRAM), Phase 2 general ratios and the model agree."""
    hw = chips(**CALIBRATED_EFFICIENCY.fields())
    for context, batch in ((4096, 1), (131072, 16), (32768, 256)):
        r = ratios(LLAMA3_8B, context, batch, hw=hw)
        step = decode_step(LLAMA3_8B, context, batch, BF16, None)
        assert step_time(r) == pytest.approx(evaluate(step, hw).t_summed, rel=1e-12)
        flat = replace(hw, sram_capacity=0.0)
        g = general_ratios(LLAMA3_8B, context, batch, hw=flat)
        assert g.throughput == pytest.approx(evaluate(step, flat).throughput, rel=1e-12)
        assert g.compute_bound == (evaluate(step, flat).limiter == "compute")
    # static energy per token in closed form takes the longer step
    r1, r2 = ratios(LLAMA3_8B, 65536, 16, hw=BASELINE), ratios(LLAMA3_8B, 65536, 16, hw=hw)
    assert closed_energy.energy_per_token(r2).static == pytest.approx(
        closed_energy.energy_per_token(r1).static * step_time(r2) / step_time(r1), rel=1e-12)
    # the floor at large batch takes eta_c for compute and eta_kv for the KV bytes
    floor1, floor2 = closed_energy.energy_floor(r1), closed_energy.energy_floor(r2)
    assert floor2.static >= floor1.static / 0.7 * 0.999  # the slowest class is at most 0.65 / 0.70 slower than 1 / 0.7


def test_sweep_applies_the_grid_efficiency_to_every_design():
    grid = replace(DEFAULT_GRID, kv_formats=(BF16,), sparsity_budgets=(None,), sram_mib=(37.5,), sram_bandwidths=(5.5e12,))
    nominal = sweep_workload(LLAMA3_8B, 65536, 16, grid)
    calibrated = sweep_workload(LLAMA3_8B, 65536, 16, replace(grid, efficiency=CALIBRATED_EFFICIENCY))
    for a, b in zip(nominal, calibrated):
        assert 0.65 <= a["throughput"] and 0.64 < b["throughput"] / a["throughput"] < 0.71
        assert b["energy_per_token_mj"] > a["energy_per_token_mj"]
    unity = sweep_workload(LLAMA3_8B, 65536, 16, replace(grid, efficiency=NOMINAL_EFFICIENCY))
    assert [r["throughput"] for r in unity] == [r["throughput"] for r in nominal]


def test_switch_point_is_crossed_on_the_effective_ratio():
    k, r = 1.5, 2.0
    case = CALIBRATED_EFFICIENCY
    kappa = case.kv_penalty
    assert kappa == pytest.approx(0.70 / 0.65)
    for rho_rec in (0.0, 0.3):
        assert switch_point(k, r, rho_rec, kappa) * kappa == pytest.approx((k - 1) * (1 + kappa * rho_rec) / (1 - k / r))
    assert switch_point(k, r, 0.0, kappa) == pytest.approx(switch_point(k, r) / kappa)
    assert switch_point(k, r, 0.2, 1.0) == switch_point(k, r, 0.2)
    # at the threshold the model's compression speedup equals its HBM speedup, at the calibrated efficiencies
    hw = replace(NO_SRAM, **case.fields())
    one = general_ratios(LLAMA3_8B, 1.0, 16, hw=hw)
    star = switch_point(k, 2.0, 0.0, kappa)
    context = star / one.traffic_ratio  # rho_kv is proportional to the context for a dense uniform model
    bf16 = general_ratios(LLAMA3_8B, context, 16, hw=hw)
    fp8 = general_ratios(LLAMA3_8B, context, 16, FP8, hw=hw)
    assert bf16.kv_traffic / fp8.kv_traffic == pytest.approx(2.0)
    fast = general_ratios(LLAMA3_8B, context, 16, hw=replace(hw, hbm_bandwidth=k * hw.hbm_bandwidth))
    assert not bf16.compute_bound and not fp8.compute_bound
    assert fp8.throughput / bf16.throughput == pytest.approx(fast.throughput / bf16.throughput, rel=1e-9)
    assert hbm_speedup(bf16, k) == pytest.approx(k)


@pytest.mark.parametrize("case", (CALIBRATED_EFFICIENCY, CALIBRATED_EFFICIENCY_LOW, CALIBRATED_EFFICIENCY_HIGH))
def test_decision_context_scales_by_the_efficiency_ratio(case, monkeypatch):
    """With a constant byte reduction and no recurrent state, C* moves by exactly eta_kv / eta_w; with Quest's growing reduction it only moves about so."""
    monkeypatch.setattr(rc, "_best_kv", lambda m, c, b, hw, bpw=2.0, in_range=False: (4.0, 3.0))
    args = ("throughput", "Llama-3-8B", 16, 1, "up to HBM3E", 2.0, False)
    nominal = rc.decision_context(*args)
    calibrated = rc.decision_context(*args, eff=case)
    assert calibrated / nominal == pytest.approx(case.kv / case.weights, rel=1e-5)


def test_nominal_case_is_the_default_of_every_rule():
    for ranking in rc.RANKINGS:
        a = rc.predict(ranking, "Llama-3-8B", 32768, 16, 1, "up to HBM3E")
        assert a == rc.predict(ranking, "Llama-3-8B", 32768, 16, 1, "up to HBM3E", eff=None)
        assert a == rc.predict(ranking, "Llama-3-8B", 32768, 16, 1, "up to HBM3E", eff=NOMINAL_EFFICIENCY)


def test_calibrated_energy_options_equal_the_model_energy_and_time_when_memory_bound():
    base, designs = rc._designs("Llama-3-8B", 32768, 16, 2.0)
    hw = replace(NO_SRAM, **CALIBRATED_EFFICIENCY.fields())
    for step in (base, designs[0][0]):
        option = rc._option("x", base, step, rc.BASELINE_HBM, 1, CALIBRATED_EFFICIENCY)
        result = evaluate(step, hw)
        assert not option.compute_bound
        assert option.energy == pytest.approx(step_energy(result, hw).total, rel=1e-12)
        assert option.time == pytest.approx(result.t_summed, rel=1e-12)
