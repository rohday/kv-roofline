import csv
from dataclasses import replace

import pytest

from kvroofline.workload import BF16, INT2_KIVI, LLAMA3_8B, LLAMA3_70B
from kvroofline.memory import BASELINE, evaluate_decode
from kvroofline.cost.params import NOMINAL
from kvroofline.dse import DEFAULT_GRID, EXTENDED_GRID, SweepGrid, best_under_budget, pareto_front, run, sweep_workload, winning_class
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


# --- Extended grid: HBM bandwidth to the stack limit, peak compute, more than one chip ---


def _grid(**kwargs):
    base = dict(models=(LLAMA3_8B,), contexts=(32768,), batches=(64,), sram_bandwidths=(5.5e12,), sram_mib=(37.5,))
    return SweepGrid(**{**base, **kwargs})


def test_grids():
    assert DEFAULT_GRID.max_chips == 1 and DEFAULT_GRID.peak_flops == (989e12,)
    assert DEFAULT_GRID.hbm_bandwidths == (1.5e12, 2.5e12, 3.35e12, 4.8e12, 6.0e12)
    assert EXTENDED_GRID.hbm_bandwidths == (*DEFAULT_GRID.hbm_bandwidths, 8e12, 10e12, 12e12)
    assert EXTENDED_GRID.max_chips == 8
    assert EXTENDED_GRID.designs_per_workload == DEFAULT_GRID.designs_per_workload * 8 // 5
    assert replace(EXTENDED_GRID, hbm_bandwidths=DEFAULT_GRID.hbm_bandwidths, max_chips=1) == DEFAULT_GRID


def test_new_bandwidths_map_to_stacks_and_generations_in_the_sweep():
    grid = _grid(hbm_bandwidths=(6.0e12, 8e12, 10e12, 12e12), kv_formats=(BF16,), sparsity_budgets=(None,), max_chips=2)
    rows = sweep_workload(LLAMA3_8B, 32768, 64, grid)
    got = {r["hbm_bw_tbs"]: (r["hbm_generation"], r["hbm_stacks"], r["added_area_mm2"]) for r in rows}
    # 8 TB/s needs 4 HBM4 stacks, one fewer than the baseline's 5, so the added area is negative.
    assert got == {
        6.0: ("HBM3E", 6, pytest.approx(16.2)),
        8.0: ("HBM4", 4, pytest.approx(-16.2)),
        10.0: ("HBM4", 5, 0.0),
        12.0: ("HBM4", 6, pytest.approx(16.2)),
    }
    assert all(r["interventions"] == "hbm" and not r["downgrade"] and r["feasible"] for r in rows)


def test_hbm_capacity_stays_fixed_across_bandwidths():
    grid = _grid(hbm_bandwidths=(3.35e12, 8e12, 12e12), kv_formats=(BF16,), sparsity_budgets=(None,))
    rows = sweep_workload(LLAMA3_8B, 32768, 64, replace(grid, max_chips=2))
    assert {r["n_chips"] for r in rows} == {2}  # 275 GB of KV cache needs the same two chips at every bandwidth


def test_chip_count_is_the_smallest_that_fits():
    grid = _grid(hbm_bandwidths=(3.35e12,), kv_formats=(BF16, INT2_KIVI), sparsity_budgets=(None,), max_chips=8)
    rows = {r["kv_format"]: r for r in sweep_workload(LLAMA3_8B, 32768, 64, grid)}
    assert (rows["BF16"]["n_chips"], rows["BF16"]["fits_one_chip"], rows["BF16"]["feasible"]) == (2, False, True)
    assert (rows["INT2-KIVI"]["n_chips"], rows["INT2-KIVI"]["fits_one_chip"], rows["INT2-KIVI"]["feasible"]) == (1, True, True)


def test_design_beyond_the_maximum_chip_count_is_infeasible():
    # Llama-3-8B, 64K, batch 256, BF16 needs 2.2 TB, more than 8 chips hold.
    grid = _grid(hbm_bandwidths=(3.35e12,), kv_formats=(BF16,), sparsity_budgets=(None,), max_chips=8)
    (row,) = sweep_workload(LLAMA3_8B, 65536, 256, grid)
    assert (row["feasible"], row["fits_one_chip"], row["n_chips"]) == (False, False, 1)
    # With fewer chips allowed, 32K batch 64 BF16 (2 chips) is infeasible too, evaluated on one chip.
    (row,) = sweep_workload(LLAMA3_8B, 32768, 64, replace(grid, max_chips=1))
    assert (row["feasible"], row["fits_one_chip"], row["n_chips"]) == (False, False, 1)


def test_two_chip_row_has_ideal_scaling_and_per_chip_area():
    grid = _grid(hbm_bandwidths=(3.35e12,), kv_formats=(BF16,), sparsity_budgets=(None,))
    (one,) = sweep_workload(LLAMA3_8B, 32768, 64, replace(grid, max_chips=1))
    (two,) = sweep_workload(LLAMA3_8B, 32768, 64, replace(grid, max_chips=2))
    # The workload does not fit on one chip, so the one-chip row is only evaluated as infeasible.
    assert not one["feasible"] and two["feasible"] and two["n_chips"] == 2
    direct = evaluate_decode(LLAMA3_8B, 32768, 64, replace(BASELINE, sram_capacity=37.5 * 2**20, n_chips=2))
    assert two["throughput"] == pytest.approx(direct.throughput)
    assert two["added_area_mm2"] == one["added_area_mm2"] == 0  # area is per chip
    assert two["hbm_bw_tbs"] == 3.35 and two["sram_mib"] == 37.5  # per-chip values


def test_selection_ignores_multi_chip_designs():
    grid = _grid(hbm_bandwidths=(3.35e12, 12e12), kv_formats=(BF16, INT2_KIVI), sparsity_budgets=(None,), max_chips=8)
    rows = sweep_workload(LLAMA3_8B, 32768, 64, grid)
    multi = [r for r in rows if r["feasible"] and r["n_chips"] > 1]
    assert multi and {r["kv_format"] for r in multi} == {"BF16"}
    for objective in ("throughput", "energy"):
        best = best_under_budget(rows, 400, objective=objective)
        assert best["n_chips"] == 1 and best["fits_one_chip"]
    _, per_class = winning_class(rows, 400)
    assert all(r is None or r["n_chips"] == 1 for r in per_class.values())
    assert all(r["n_chips"] == 1 for r in pareto_front(rows))
    # Multi-chip BF16 designs are the only HBM-only (BF16, dense) designs that fit, and they are not selectable.
    assert per_class["hbm"] is None
    # Selection gives the same designs as on a grid that has no multi-chip designs.
    single = sweep_workload(LLAMA3_8B, 32768, 64, replace(grid, max_chips=1))
    for objective in ("throughput", "energy"):
        for classes in (("kv", "sram", "hbm"), ("kv",), ("hbm",)):
            assert best_under_budget(rows, 400, classes, objective=objective) == best_under_budget(
                single, 400, classes, objective=objective
            )
    assert pareto_front(rows) == pareto_front(single)


def test_workload_that_fits_only_on_several_chips_has_no_selection():
    grid = _grid(hbm_bandwidths=(3.35e12, 12e12), kv_formats=(BF16,), sparsity_budgets=(None,), max_chips=8)
    rows = sweep_workload(LLAMA3_8B, 32768, 64, grid)
    assert all(r["feasible"] and r["n_chips"] == 2 for r in rows)
    assert best_under_budget(rows, 400) is None
    assert winning_class(rows, 400) == (None, {"kv": None, "sram": None, "hbm": None, "any": None})
    assert pareto_front(rows) == []


def test_peak_compute_is_a_grid_axis_that_leaves_baseline_rows_unchanged():
    one = _grid(hbm_bandwidths=(3.35e12, 6.0e12), kv_formats=(BF16,), sparsity_budgets=(None,))
    two = replace(one, peak_flops=(989e12, 1979e12))
    assert two.designs_per_workload == 2 * one.designs_per_workload
    rows_one = sweep_workload(LLAMA3_8B, 32768, 16, one)
    rows_two = sweep_workload(LLAMA3_8B, 32768, 16, two)
    assert {r["peak_tflops"] for r in rows_one} == {989.0}
    assert [r for r in rows_two if r["peak_tflops"] == 989.0] == rows_one


def test_peak_compute_changes_compute_bound_steps_only():
    grid = _grid(hbm_bandwidths=(3.35e12,), kv_formats=(BF16,), sparsity_budgets=(None,), peak_flops=(989e12, 1979e12))
    slow, fast = sweep_workload(LLAMA3_8B, 128, 1024, grid)
    assert slow["limiter"] == "compute"
    assert slow["throughput"] < fast["throughput"] <= slow["throughput"] * 1979 / 989 * (1 + 1e-9)
    memory_bound = sweep_workload(LLAMA3_8B, 2048, 1, grid)
    assert memory_bound[0]["throughput"] == memory_bound[1]["throughput"]


def test_run_selects_per_peak_compute(tmp_path):
    grid = replace(SMALL_GRID, peak_flops=(989e12, 1979e12), max_chips=2)
    counts = run(tmp_path, grid, budgets=(50.0,))
    with (tmp_path / "best_by_budget.csv").open() as f:
        best = list(csv.DictReader(f))
    assert {r["peak_tflops"] for r in best} == {"989.0", "1979.0"}
    assert len(best) == counts["selections"]
    assert {r["n_chips"] for r in best} == {"1"} and {r["fits_one_chip"] for r in best} == {"True"}
