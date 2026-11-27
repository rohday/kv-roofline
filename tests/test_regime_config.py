"""Regime intervals and the direction check (`kvroofline.dse.regime_config`; Phase 5 plan, Sections 2.1 and 2.4)."""

import re
from dataclasses import replace

import pytest

from kvroofline.analysis.boundaries import context_at_traffic_ratio
from kvroofline.cost.energy import step_energy
from kvroofline.cost.hbm import BASELINE_HBM
from kvroofline.dse import phase3, verify_phase2
from kvroofline.dse import regime_config as rc
from kvroofline.dse.maps import Selection
from kvroofline.dse.phase2 import PHASE2_GRID, model_maps
from kvroofline.memory.hierarchical_roofline import evaluate
from kvroofline.workload.kv_formats import BF16
from kvroofline.workload.model_zoo import ZOO

WINDOWED = "Mistral-7B-v0.1"


@pytest.fixture(scope="module")
def intervals():
    return rc.interval_rows()


def test_existence_flag_equals_traffic_ratio_at_the_wall_above_one_except_windowed_mistral(intervals):
    differing = {(r["model"], r["weights"], r["batch"]) for r in intervals if r["kv_regime_exists"] != (r["rho_at_wall"] > 1)}
    assert differing == {(WINDOWED, "BF16", 1), (WINDOWED, "BF16", 16), (WINDOWED, "FP8", 1)}


def test_models_without_a_kv_traffic_bound_regime(intervals):
    def absent(weights, batch):
        return sum(r["rho_at_wall"] <= 1 for r in intervals if r["weights"] == weights and r["batch"] == batch)

    assert [absent("BF16", b) for b in (1, 16, 256)] == [2, 6, 7]
    assert [absent("FP8", b) for b in (1, 16, 256)] == [1, 3, 4]


def test_absent_regime_causes(intervals):
    cause = {(r["model"], r["weights"], r["batch"]): r["absent_cause"] for r in intervals}
    assert cause[("Llama-3-70B", "BF16", 1)] == rc.ABSENT_CAUSES[0] and cause[("Llama-3-8B", "BF16", 1)] is None
    assert cause[(WINDOWED, "BF16", 1)] == rc.ABSENT_CAUSES[1] and cause[(WINDOWED, "BF16", 256)] is None
    assert [sum(r["absent_cause"] is not None for r in intervals if r["weights"] == "BF16" and r["batch"] == b) for b in (1, 16, 64, 256)] == [3, 7, 7, 7]


def test_decision_boundary_of_llama3_8b_lies_below_c1(intervals):
    rows = rc.decision_rows(intervals, ("Llama-3-8B",))
    (row,) = [r for r in rows if (r["weights"], r["batch"], r["constraint_set"]) == ("BF16", 16, "HBM3 only")]
    assert row["C_star"] < row["C1"] == 7658 and row["C_star"] == 1878 and row["C_star_in_range"] == 2137
    # against the closed form of the uniform dense model: rho = rho* at C*, with the byte reduction of the best design there
    m, hw = ZOO["Llama-3-8B"], rc.NO_SRAM
    r, _ = rc._best_kv(m, row["C_star"], 16, hw)
    star = rc.switch_point(row["k"], r)
    assert row["C_star"] == pytest.approx(context_at_traffic_ratio(m, 16, BF16, None, star), rel=1e-3)


def test_llama3_8b_interval_and_regime_of_one_workload_per_regime(intervals):
    (row,) = [r for r in intervals if (r["model"], r["weights"], r["batch"]) == ("Llama-3-8B", "BF16", 16)]
    assert (row["chips"], row["C1"], row["C2"]) == (1, 7658, 83895)
    for context, expected in ((4096, rc.WEIGHT), (32768, rc.KV), (131072, rc.CAPACITY)):
        assert rc.workload_regime("Llama-3-8B", context, 16, 1) == expected


def test_direction_of_one_workload_per_regime_in_the_phase2_and_phase3_maps():
    grid = replace(PHASE2_GRID, contexts=(4096, 32768, 131072), batches=(16,))
    maps = model_maps(ZOO["Llama-3-8B"], (Selection(),), grid)
    rows = [row for (set_name, _), by in maps.items() for m in by.values() for row in rc.check_map("Phase 2", set_name, m, m)]
    top = {r["context"]: r for r in rows if r["constraint_set"] == "up to HBM4"}
    assert [(top[c]["regime"], top[c]["predicted"], top[c]["winner"]) for c in (4096, 32768, 131072)] == [
        (rc.WEIGHT, "hbm", "hbm"), (rc.KV, "kv", "kv"), (rc.CAPACITY, "kv", "kv")]
    # a capacity-bound cell in the Phase 3 maps: a design without a capacity tier fits, so KV compression is predicted
    rows3 = rc.phase3_rows(("Llama-3-8B",), grid=replace(phase3.Phase3Grid(), contexts=(131072,), batches=(16,)), log=lambda *_: None)
    cell = next(r for r in rows3 if (r["constraint_set"], r["ranking"], r["scope"]) == ("up to HBM4", "throughput", "unrestricted"))
    assert (cell["regime"], cell["predicted"], cell["winner"], cell["agree"]) == (rc.CAPACITY, "kv", "kv", True)


def test_switch_point_part_reproduces_the_existing_check_on_llama3_8b():
    """The full check is 1,676 of 1,677 contested cells of the Phase 2 throughput maps (`python -m kvroofline.dse.regime_config`)."""
    models = ["Llama-3-8B"]
    rows = [row for name in models for (set_name, _), by in model_maps(ZOO[name], (Selection(), Selection(published_range=True))).items()
            for m in by.values() for row in rc.check_map("Phase 2", set_name, m, m)]
    _, lines = verify_phase2.switch_points(models)
    expected = tuple(map(int, re.search(r"(\d+) of (\d+) contested", lines[-1]).groups()))
    unrestricted, published = ("Phase 2", "throughput", "unrestricted"), ("Phase 2", "throughput", "published range")
    agreement = rc.switch_point_agreement(rows)
    assert agreement[unrestricted] == expected and expected[1] > 20
    # inside the published range the rule needs the byte reduction of the best design inside it
    assert agreement[published][0] == agreement[published][1]
    assert rc.switch_point_agreement(rows, unrestricted_r=True)[published][0] < agreement[published][1]


def test_combined_winner_with_a_capacity_tier_follows_the_direction():
    grid = replace(phase3.Phase3Grid(), contexts=(16384,), batches=(256,))
    rows = rc.phase3_rows(("DeepSeek-V3",), grid=grid, log=lambda *_: None)
    cell = next(r for r in rows if (r["n_chips"], r["constraint_set"], r["ranking"], r["scope"]) == (1, "HBM3 only", "throughput", "unrestricted"))
    assert (cell["regime"], cell["predicted"], cell["winner"], cell["agree"]) == (rc.CAPACITY, "capacity", "combined", True)
    assert "capacity" in cell["winner_interventions"] and cell["cause"].startswith("combined design with a capacity tier")


def test_energy_options_equal_the_model_energy_and_time_when_memory_bound():
    base, designs = rc._designs("Llama-3-8B", 32768, 16, 2.0)
    for step in (base, designs[0][0]):
        option = rc._option("x", base, step, BASELINE_HBM, 1)
        result = evaluate(step, rc.NO_SRAM)
        assert not option.compute_bound
        assert option.energy == pytest.approx(step_energy(result, rc.NO_SRAM).total, rel=1e-12)
        assert option.time == pytest.approx(result.t_summed, rel=1e-12)


def test_energy_switch_point_reduces_to_the_time_form_without_energy_per_bit_and_compute(monkeypatch):
    """Only static energy: E is proportional to the time, so rho*_E is (k - 1) / (1 - k / r) with the largest k of the set."""
    monkeypatch.setattr(rc, "OP_J", 0.0)
    monkeypatch.setattr(rc, "DEQ_J", 0.0)
    monkeypatch.setattr(rc, "hbm_energy_per_byte", lambda cfg: 0.0)
    energy = rc.predict("energy", "Llama-3-8B", 32768, 16, 1, "HBM3 only")
    r, _ = rc._best_kv(ZOO["Llama-3-8B"], 32768, 16, rc.NO_SRAM)
    assert energy.rho_star == pytest.approx(rc.switch_point(rc.hbm_factor("HBM3 only"), r), rel=1e-9)
    assert energy.hbm == "HBM3 x6"


def test_energy_and_edp_boundaries_and_agreement_of_llama3_8b(intervals):
    (row,) = [r for r in rc.decision_rows(intervals, ("Llama-3-8B",)) if (r["weights"], r["batch"], r["constraint_set"]) == ("BF16", 16, "HBM3 only")]
    assert (row["C_star"], row["C_star_energy"], row["C_star_edp"]) == (1878, 308, 1245)
    selections = tuple(Selection(r) for r in ("throughput", "energy", "edp"))
    rows = [row for (set_name, _), by in model_maps(ZOO["Llama-3-8B"], selections).items() for m in by.values() for row in rc.check_map("Phase 2", set_name, m, m)]
    for ranking, thr_rule in (("throughput", 102), ("energy", 86), ("edp", 96)):
        tested = [r for r in rows if r["ranking"] == ranking and r["agree"] is not None]
        assert (sum(r["agree"] for r in tested), len(tested), sum(r["agree_throughput_rule"] for r in tested)) == (102, 102, thr_rule)
