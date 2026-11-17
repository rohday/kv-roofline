import csv
from dataclasses import replace

import pytest

from kvroofline.workload import BF16, INT2_KIVI, LLAMA3_8B, LLAMA3_70B
from kvroofline.memory import BASELINE, evaluate_decode
from kvroofline.cost.params import NOMINAL
from kvroofline.dse import DEFAULT_GRID, SweepGrid, best_under_budget, pareto_front, run, sweep_workload, winning_class
from kvroofline.dse.sensitivity import compare, selections

SMALL_GRID = SweepGrid(
    models=(LLAMA3_8B,),
    contexts=(4096, 32768),
    batches=(1, 16),
    sram_bandwidths=(5.5e12,),
    kv_formats=(BF16, INT2_KIVI),
    sparsity_budgets=(None, 2048),
    sram_mib=(37.5, 256, 1024),
    hbm_bandwidths=(3.35e12, 6.0e12),
)


@pytest.fixture(scope="module")
def rows_8b_32k_b16():
    return sweep_workload(LLAMA3_8B, 32768, 16, SMALL_GRID)


def test_default_grid_size():
    assert DEFAULT_GRID.designs_per_workload == 4 * 4 * 4 * 7 * 5
    assert DEFAULT_GRID.size == 2 * 8 * 5 * DEFAULT_GRID.designs_per_workload


def test_workload_has_one_row_per_design(rows_8b_32k_b16):
    assert len(rows_8b_32k_b16) == SMALL_GRID.designs_per_workload


def test_baseline_row_matches_direct_evaluation(rows_8b_32k_b16):
    (base,) = [r for r in rows_8b_32k_b16 if r["interventions"] == "none" and not r["downgrade"]]
    direct = evaluate_decode(LLAMA3_8B, 32768, 16, BASELINE)
    assert base["added_area_mm2"] == 0
    assert base["throughput"] == pytest.approx(direct.throughput)
    assert base["kv_format"] == "BF16" and base["sram_mib"] == 37.5 and base["hbm_bw_tbs"] == 3.35


def test_intervention_labels(rows_8b_32k_b16):
    labels = {
        (r["kv_format"], r["sparsity_budget"], r["sram_mib"], r["hbm_bw_tbs"]): r["interventions"]
        for r in rows_8b_32k_b16
    }
    assert labels[("INT2-KIVI", 0, 37.5, 3.35)] == "kv"
    assert labels[("BF16", 2048, 37.5, 3.35)] == "kv"
    assert labels[("BF16", 0, 1024, 3.35)] == "sram"
    assert labels[("BF16", 0, 37.5, 6.0)] == "hbm"
    assert labels[("INT2-KIVI", 0, 1024, 6.0)] == "kv+sram+hbm"


def test_downgrades_are_flagged():
    grid = SweepGrid(models=(LLAMA3_8B,), contexts=(4096,), batches=(1,), sram_mib=(32, 37.5), hbm_bandwidths=(1.5e12, 3.35e12))
    rows = sweep_workload(LLAMA3_8B, 4096, 1, grid)
    assert all(r["downgrade"] == (r["sram_mib"] < 37.5 or r["hbm_bw_tbs"] < 3.35) for r in rows)


@pytest.mark.parametrize("budget", [50, 100, 400])
def test_best_respects_budget_and_feasibility(rows_8b_32k_b16, budget):
    best = best_under_budget(rows_8b_32k_b16, budget)
    assert best["added_area_mm2"] <= budget
    assert best["feasible"]
    assert all(
        r["throughput"] <= best["throughput"]
        for r in rows_8b_32k_b16
        if r["feasible"] and r["added_area_mm2"] <= budget and not r["downgrade"]
    )


def test_single_class_selection_uses_only_that_class(rows_8b_32k_b16):
    sram_only = best_under_budget(rows_8b_32k_b16, 400, ("sram",))
    assert sram_only["kv_format"] == "BF16" and sram_only["sparsity_budget"] == 0
    assert sram_only["hbm_bw_tbs"] == 3.35


def test_combining_classes_is_never_worse(rows_8b_32k_b16):
    _, best = winning_class(rows_8b_32k_b16, 400)
    assert all(best["any"]["throughput"] >= best[c]["throughput"] for c in ("kv", "sram", "hbm"))


def test_kv_wins_at_32k_batch_16(rows_8b_32k_b16):
    # Matches the cost-model sample: 2-bit KIVI gives ~2.9x for 3 mm², 6 TB/s HBM ~1.8x for 16 mm².
    winner, _ = winning_class(rows_8b_32k_b16, 50)
    assert winner == "kv"


def test_energy_objective_picks_lowest_energy_per_token(rows_8b_32k_b16):
    best = best_under_budget(rows_8b_32k_b16, 400, objective="energy")
    assert all(
        r["energy_per_token_mj"] >= best["energy_per_token_mj"]
        for r in rows_8b_32k_b16
        if r["feasible"] and r["added_area_mm2"] <= 400 and not r["downgrade"]
    )


def test_unknown_objective_is_rejected(rows_8b_32k_b16):
    with pytest.raises(ValueError):
        best_under_budget(rows_8b_32k_b16, 400, objective="cost")


def test_sweep_rows_carry_energy_terms(rows_8b_32k_b16):
    r = rows_8b_32k_b16[0]
    terms = sum(r[f"e_{k}_mj"] for k in ("weights", "kv", "compute", "static"))
    assert terms == pytest.approx(r["energy_per_token_mj"])
    assert r["energy_dominant"] in ("weights", "kv", "compute", "static")


def test_pareto_front_is_non_dominated(rows_8b_32k_b16):
    front = pareto_front(rows_8b_32k_b16)
    areas = [r["added_area_mm2"] for r in front]
    tputs = [r["throughput"] for r in front]
    assert areas == sorted(areas)
    assert tputs == sorted(tputs)
    for p in front:
        assert not any(
            q["feasible"] and q["added_area_mm2"] <= p["added_area_mm2"] and q["throughput"] > p["throughput"]
            for q in rows_8b_32k_b16
        )


def test_infeasible_workload_yields_no_selection():
    # Llama-3-70B at 256K context and batch 256 needs ~10 TB of BF16 KV cache.
    grid = SweepGrid(models=(LLAMA3_70B,), contexts=(262144,), batches=(256,), kv_formats=(BF16,), sparsity_budgets=(None,))
    rows = sweep_workload(LLAMA3_70B, 262144, 256, grid)
    assert not any(r["feasible"] for r in rows)
    assert winning_class(rows, 400) == (None, {"kv": None, "sram": None, "hbm": None, "any": None})


def test_run_writes_csvs(tmp_path):
    counts = run(tmp_path, SMALL_GRID, budgets=(50.0,))
    assert counts["designs"] == SMALL_GRID.size
    with (tmp_path / "sweep.csv").open() as f:
        assert sum(1 for _ in csv.DictReader(f)) == SMALL_GRID.size
    with (tmp_path / "best_by_budget.csv").open() as f:
        best = list(csv.DictReader(f))
    assert len(best) == counts["selections"] > 0
    assert {r["allowed"] for r in best} == {"kv", "sram", "hbm", "any"}
    assert {r["objective"] for r in best} == {"throughput", "energy"}


def test_sensitivity_nominal_against_itself_changes_nothing():
    nominal = selections(NOMINAL, SMALL_GRID, (50.0,))
    counts = compare(nominal, nominal)
    assert all(c["selections"] > 0 for c in counts.values())
    assert all(c["winner"] == c["design"] == c["energy_dominant"] == 0 for c in counts.values())


def test_sensitivity_detects_dominant_term_change():
    # Llama-3-8B, 2K, batch 256, BF16: compute dominates at 0.71 pJ/FLOP, KV reads at 0.2 pJ/FLOP.
    grid = replace(SMALL_GRID, contexts=(2048,), batches=(256,), kv_formats=(BF16,), sparsity_budgets=(None,))
    nominal = selections(NOMINAL, grid, (50.0,))
    low = selections(replace(NOMINAL, op_pj=0.2), grid, (50.0,))
    assert compare(nominal, low)["throughput"]["energy_dominant"] > 0
