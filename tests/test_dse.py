import csv
from dataclasses import replace

import pytest

from kvroofline.workload import BF16, INT2_KIVI, LLAMA3_8B, LLAMA3_70B
from kvroofline.memory import BASELINE, evaluate_decode
from kvroofline.cost.params import NOMINAL
from kvroofline.cost import BASELINE_HBM, HBM_GENERATIONS, HBMConfig, can_realize, hbm_config, hbm_configurations
from kvroofline.dse import DEFAULT_GRID, EXTENDED_GRID, RANKINGS, SweepGrid, best_under_budget, edp, pareto_front, run, sweep_workload, winning_class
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
    assert DEFAULT_GRID.n_chips == 1 and DEFAULT_GRID.peak_flops == (989e12,)
    assert DEFAULT_GRID.hbm_bandwidths == (1.5e12, 2.5e12, 3.35e12, 4.8e12, 6.0e12) and DEFAULT_GRID.hbm_configs is None
    assert EXTENDED_GRID.n_chips == 1 and EXTENDED_GRID.hbm_bandwidths == ()
    assert EXTENDED_GRID.hbm_configs == hbm_configurations() and len(EXTENDED_GRID.hbm_configs) == 18
    assert EXTENDED_GRID.designs_per_workload == DEFAULT_GRID.designs_per_workload * 18 // 5
    assert EXTENDED_GRID.size == 645_120 and DEFAULT_GRID.size == 179_200
    assert replace(EXTENDED_GRID, hbm_configs=None, hbm_bandwidths=DEFAULT_GRID.hbm_bandwidths) == DEFAULT_GRID


def test_hbm_configurations_are_every_generation_and_stack_count():
    configs = hbm_configurations()
    assert [(c.generation.name, c.stacks) for c in configs] == [(g.name, n) for g in HBM_GENERATIONS for n in range(1, 7)]
    assert BASELINE_HBM in configs and BASELINE_HBM.bandwidth == 3.35e12
    # The bandwidth is the stack count times the bandwidth per stack, exactly: 2, 4 and 6 TB/s occur in two generations.
    bandwidths = [c.bandwidth for c in configs]
    assert max(bandwidths) == 12e12 and min(bandwidths) == 6.7e11
    assert sorted(b for b in set(bandwidths) if bandwidths.count(b) > 1) == [2e12, 4e12, 6e12]
    assert hbm_configurations(tuple(reversed(HBM_GENERATIONS)), 2) == (
        HBMConfig(HBM_GENERATIONS[0], 1), HBMConfig(HBM_GENERATIONS[0], 2),
        HBMConfig(HBM_GENERATIONS[1], 1), HBMConfig(HBM_GENERATIONS[1], 2),
        HBMConfig(HBM_GENERATIONS[2], 1), HBMConfig(HBM_GENERATIONS[2], 2),
    )


def test_six_hbm3_stacks_are_exactly_4_02_tbs():
    assert HBMConfig(HBM_GENERATIONS[0], 6).bandwidth == 6 * 3.35e12 / 5 == 4.02e12
    cfg = hbm_config(4.02e12)
    assert (cfg.generation.name, cfg.stacks) == ("HBM3", 6)
    assert (hbm_config(4.02e12, (HBM_GENERATIONS[0],)).stacks, can_realize(4.02e12, (HBM_GENERATIONS[0],))) == (6, True)
    assert not can_realize(4.02e12, (HBM_GENERATIONS[0],), max_stacks=5)
    assert hbm_config(4.02e12 * (1 + 1e-12)).stacks == 6  # rounding noise does not add a seventh stack


@pytest.mark.parametrize("n_chips", [0, 3, 16])
def test_chip_count_must_be_a_power_of_two_up_to_eight(n_chips):
    with pytest.raises(ValueError):
        replace(DEFAULT_GRID, n_chips=n_chips)


def test_new_bandwidths_map_to_stacks_and_generations_in_the_sweep():
    grid = _grid(hbm_bandwidths=(6.0e12, 8e12, 10e12, 12e12), kv_formats=(BF16,), sparsity_budgets=(None,), n_chips=2)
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


def test_hbm_realization_follows_the_allowed_generations_and_stack_limit():
    hbm3, hbm3e, hbm4 = HBM_GENERATIONS
    grid = _grid(hbm_bandwidths=(1.5e12, 3.35e12, 6.0e12), kv_formats=(BF16,), sparsity_budgets=(None,), n_chips=2)
    rows = lambda **kw: {  # noqa: E731
        r["hbm_bw_tbs"]: (r["hbm_generation"], r["hbm_stacks"], r["added_area_mm2"], r["energy_per_token_mj"])
        for r in sweep_workload(LLAMA3_8B, 32768, 64, replace(grid, **kw))
    }
    default = rows()
    only_hbm4 = rows(hbm_generations=(hbm4,))
    assert default[3.35][:2] == ("HBM3", 5) and only_hbm4[3.35][:3] == ("HBM4", 2, pytest.approx(-3 * 16.2))
    assert only_hbm4[3.35][3] < default[3.35][3]  # lower energy per bit
    assert rows(hbm_generations=(hbm3e,))[6.0][:2] == ("HBM3E", 6)
    # A bandwidth that the allowed generations cannot reach within the stack limit is an error of `hbm_config`.
    with pytest.raises(ValueError):
        rows(hbm_generations=(hbm3,))  # 6 TB/s needs 9 HBM3 stacks


def _by_config(rows):
    return {(r["hbm_generation"], r["hbm_stacks"]): r for r in rows}


def test_explicit_hbm_configurations_set_bandwidth_class_downgrade_and_area():
    hbm3, hbm3e, hbm4 = HBM_GENERATIONS
    configs = (HBMConfig(hbm3, 4), BASELINE_HBM, HBMConfig(hbm3, 6), HBMConfig(hbm3e, 3), HBMConfig(hbm4, 2), HBMConfig(hbm4, 4))
    grid = _grid(hbm_configs=configs, kv_formats=(BF16, INT2_KIVI), sparsity_budgets=(None,), n_chips=2)
    rows = sweep_workload(LLAMA3_8B, 32768, 64, grid)
    assert len(rows) == grid.designs_per_workload == 2 * len(configs)
    bf16 = _by_config([r for r in rows if r["kv_format"] == "BF16"])
    # Every configuration but the baseline's five HBM3 stacks is an HBM intervention; a downgrade has less than 3.35 TB/s.
    got = {k: (r["hbm_bw_tbs"], r["interventions"], r["downgrade"]) for k, r in bf16.items()}
    assert got == {
        ("HBM3", 4): (2.68, "hbm", True),
        ("HBM3", 5): (3.35, "none", False),
        ("HBM3", 6): (4.02, "hbm", False),
        ("HBM3E", 3): (3.0, "hbm", True),  # a newer generation with less bandwidth
        ("HBM4", 2): (4.0, "hbm", False),
        ("HBM4", 4): (8.0, "hbm", False),
    }
    # With a compressed format the same designs are combinations.
    assert {r["interventions"] for r in rows if r["kv_format"] == "INT2-KIVI"} == {"kv+hbm", "kv"}
    # Added area keeps its sign; the budget charges nothing for fewer stacks.
    assert {k: (r["added_area_mm2"], r["area_charged_mm2"]) for k, r in bf16.items()} == {
        ("HBM3", 4): (pytest.approx(-16.2), 0.0),
        ("HBM3", 5): (0.0, 0.0),
        ("HBM3", 6): (pytest.approx(16.2), pytest.approx(16.2)),
        ("HBM3E", 3): (pytest.approx(-32.4), 0.0),
        ("HBM4", 2): (pytest.approx(-48.6), 0.0),
        ("HBM4", 4): (pytest.approx(-16.2), 0.0),
    }


def test_two_configurations_of_equal_bandwidth_differ_only_in_energy_and_area():
    hbm3, hbm3e, hbm4 = HBM_GENERATIONS
    grid = _grid(hbm_configs=(HBMConfig(hbm3e, 2), HBMConfig(hbm4, 1)), kv_formats=(BF16,), sparsity_budgets=(None,), n_chips=2)
    old, new = sweep_workload(LLAMA3_8B, 32768, 64, grid)
    assert old["hbm_bw_tbs"] == new["hbm_bw_tbs"] == 2.0
    assert old["throughput"] == new["throughput"] and old["t_summed_ms"] == new["t_summed_ms"]
    assert new["energy_per_token_mj"] < old["energy_per_token_mj"]  # 2.2 against 3.0 pJ/bit
    assert (old["hbm_generation"], new["hbm_generation"]) == ("HBM3E", "HBM4") and old["hbm_stacks"] == 2 and new["hbm_stacks"] == 1


def test_a_restricted_grid_yields_the_identical_rows_of_the_full_grid():
    grid = _grid(hbm_configs=hbm_configurations(), kv_formats=(BF16, INT2_KIVI), sparsity_budgets=(None, 1024), n_chips=2)
    full = sweep_workload(LLAMA3_8B, 32768, 64, grid)
    narrow = sweep_workload(LLAMA3_8B, 32768, 64, grid.restricted(("HBM3", "HBM3E"), 4))
    assert narrow and all(r in full for r in narrow)
    assert {(r["hbm_generation"], r["hbm_stacks"]) for r in narrow} == {(g, n) for g in ("HBM3", "HBM3E") for n in range(1, 5)}
    assert [r for r in full if (r["hbm_generation"], r["hbm_stacks"]) in {(g, n) for g in ("HBM3", "HBM3E") for n in range(1, 5)}] == narrow


def test_restricted_bandwidth_grid_realizes_with_the_oldest_allowed_generation():
    narrow = DEFAULT_GRID.restricted(("HBM3", "HBM3E"), 5)
    assert narrow.hbm_bandwidths == (1.5e12, 2.5e12, 3.35e12, 4.8e12)  # six HBM3E stacks are not allowed
    assert [(c.generation.name, c.stacks) for _, c in narrow.hbm_options()] == [("HBM3", 3), ("HBM3", 4), ("HBM3", 5), ("HBM3E", 5)]
    assert DEFAULT_GRID.restricted(("HBM3",), 4).hbm_bandwidths == (1.5e12, 2.5e12)


def test_hbm_capacity_stays_fixed_across_bandwidths():
    grid = _grid(hbm_bandwidths=(3.35e12, 8e12, 12e12), kv_formats=(BF16,), sparsity_budgets=(None,))
    # 275 GB of KV cache needs the same two chips at every bandwidth.
    assert [r["feasible"] for r in sweep_workload(LLAMA3_8B, 32768, 64, replace(grid, n_chips=2))] == [True] * 3
    assert [r["feasible"] for r in sweep_workload(LLAMA3_8B, 32768, 64, grid)] == [False] * 3


def test_every_design_is_evaluated_on_exactly_the_grid_chip_count():
    grid = _grid(hbm_bandwidths=(3.35e12,), kv_formats=(BF16, INT2_KIVI), sparsity_budgets=(None,))
    for n in (1, 2, 4, 8):
        rows = {r["kv_format"]: r for r in sweep_workload(LLAMA3_8B, 32768, 64, replace(grid, n_chips=n))}
        assert {r["n_chips"] for r in rows.values()} == {n}
        # BF16 needs 2 chips; 2-bit KIVI fits on one.
        assert rows["BF16"]["feasible"] == (n >= 2)
        assert rows["INT2-KIVI"]["feasible"]


def test_design_beyond_the_chip_count_is_infeasible():
    # Llama-3-8B, 64K, batch 256, BF16 needs 2.2 TB, more than 8 chips hold.
    grid = _grid(hbm_bandwidths=(3.35e12,), kv_formats=(BF16,), sparsity_budgets=(None,), n_chips=8)
    (row,) = sweep_workload(LLAMA3_8B, 65536, 256, grid)
    assert (row["feasible"], row["n_chips"]) == (False, 8)


def test_two_chip_row_has_ideal_scaling_and_per_chip_area():
    grid = _grid(hbm_bandwidths=(3.35e12,), kv_formats=(BF16,), sparsity_budgets=(None,))
    (one,) = sweep_workload(LLAMA3_8B, 32768, 64, grid)
    (two,) = sweep_workload(LLAMA3_8B, 32768, 64, replace(grid, n_chips=2))
    # The workload does not fit on one chip, so the one-chip row is only evaluated as infeasible.
    assert not one["feasible"] and two["feasible"] and two["n_chips"] == 2
    direct = evaluate_decode(LLAMA3_8B, 32768, 64, replace(BASELINE, sram_capacity=37.5 * 2**20, n_chips=2))
    assert two["throughput"] == pytest.approx(direct.throughput)
    assert two["added_area_mm2"] == one["added_area_mm2"] == 0  # area is per chip
    assert two["hbm_bw_tbs"] == 3.35 and two["sram_mib"] == 37.5  # per-chip values


def test_selection_considers_only_designs_that_fit_the_chip_count():
    grid = _grid(hbm_bandwidths=(3.35e12, 12e12), kv_formats=(BF16, INT2_KIVI), sparsity_budgets=(None,))
    one = sweep_workload(LLAMA3_8B, 32768, 64, grid)
    two = sweep_workload(LLAMA3_8B, 32768, 64, replace(grid, n_chips=2))
    # On one chip only 2-bit KIVI fits; on two chips BF16 does too, and higher HBM bandwidth wins as a single class.
    for objective in RANKINGS:
        assert best_under_budget(one, 400, objective=objective)["kv_format"] == "INT2-KIVI"
    assert winning_class(one, 400)[1]["hbm"] is None
    assert winning_class(two, 400)[1]["hbm"]["kv_format"] == "BF16"
    assert all(r["n_chips"] == 1 for r in pareto_front(one)) and all(r["n_chips"] == 2 for r in pareto_front(two))
    assert {r["kv_format"] for r in pareto_front(one)} == {"INT2-KIVI"}


def test_workload_that_fits_only_on_several_chips_has_no_selection_on_one_chip():
    grid = _grid(hbm_bandwidths=(3.35e12, 12e12), kv_formats=(BF16,), sparsity_budgets=(None,))
    rows = sweep_workload(LLAMA3_8B, 32768, 64, grid)
    assert not any(r["feasible"] for r in rows)
    assert best_under_budget(rows, 400) is None
    assert winning_class(rows, 400) == (None, {"kv": None, "sram": None, "hbm": None, "any": None})
    assert pareto_front(rows) == []
    assert best_under_budget(sweep_workload(LLAMA3_8B, 32768, 64, replace(grid, n_chips=2)), 400) is not None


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
    grid = replace(SMALL_GRID, peak_flops=(989e12, 1979e12), n_chips=2)
    counts = run(tmp_path, grid, budgets=(50.0,))
    with (tmp_path / "best_by_budget.csv").open() as f:
        best = list(csv.DictReader(f))
    assert {r["peak_tflops"] for r in best} == {"989.0", "1979.0"}
    assert len(best) == counts["selections"]
    assert {r["n_chips"] for r in best} == {"2"}


# --- Rankings, tie-breaks and the published-range restriction ---


def _design_row(**kw):
    base = dict(
        feasible=True, downgrade=False, interventions="kv", published_range="uncompressed", added_area_mm2=0.0,
        throughput=100.0, energy_per_token_mj=10.0, t_summed_ms=10.0, batch=1,
    )
    row = {**base, **kw}
    row.setdefault("area_charged_mm2", row["added_area_mm2"])
    return row


def test_edp_is_energy_per_token_times_step_time_per_token():
    row = _design_row(energy_per_token_mj=8.0, t_summed_ms=20.0, batch=4)
    assert edp(row) == pytest.approx(8.0 * 20.0 / 4)


def test_all_three_rankings_pick_the_best_by_their_metric():
    fast = _design_row(throughput=200.0, energy_per_token_mj=12.0, t_summed_ms=5.0)  # EDP 60
    frugal = _design_row(throughput=100.0, energy_per_token_mj=8.0, t_summed_ms=10.0)  # EDP 80
    balanced = _design_row(throughput=190.0, energy_per_token_mj=9.0, t_summed_ms=5.3)  # EDP 47.7
    rows = [fast, frugal, balanced]
    assert best_under_budget(rows, 100, objective="throughput") is fast
    assert best_under_budget(rows, 100, objective="energy") is frugal
    assert best_under_budget(rows, 100, objective="edp") is balanced
    with pytest.raises(ValueError):
        best_under_budget(rows, 100, objective="latency")


def test_throughput_ties_are_broken_by_energy_per_token_then_charged_area():
    same = dict(throughput=100.0, energy_per_token_mj=10.0, t_summed_ms=10.0)
    near, far = _design_row(**same, added_area_mm2=1.0), _design_row(**same, added_area_mm2=5.0)
    cheap = _design_row(throughput=100.0, energy_per_token_mj=9.0, t_summed_ms=10.0, added_area_mm2=50.0)
    assert best_under_budget([far, near], 100, objective="throughput") is near
    assert best_under_budget([near, cheap], 100, objective="throughput") is cheap


def test_energy_ties_are_broken_by_throughput_then_charged_area():
    same = dict(energy_per_token_mj=10.0, t_summed_ms=10.0)
    slow_near = _design_row(**same, throughput=100.0, added_area_mm2=1.0)
    fast_far = _design_row(**same, throughput=150.0, added_area_mm2=50.0)
    fast_near = _design_row(**same, throughput=150.0, added_area_mm2=20.0)
    assert best_under_budget([slow_near, fast_far], 100, objective="energy") is fast_far
    assert best_under_budget([fast_far, slow_near, fast_near], 100, objective="energy") is fast_near


def test_edp_ties_are_broken_by_throughput_then_charged_area():
    # Energy per token times step time per token is 40 for both.
    a = _design_row(energy_per_token_mj=8.0, t_summed_ms=20.0, batch=4, throughput=200.0, added_area_mm2=9.0)
    b = _design_row(energy_per_token_mj=10.0, t_summed_ms=16.0, batch=4, throughput=250.0, added_area_mm2=30.0)
    c = _design_row(energy_per_token_mj=10.0, t_summed_ms=16.0, batch=4, throughput=250.0, added_area_mm2=3.0)
    assert edp(a) == pytest.approx(edp(b))
    assert best_under_budget([a, b], 100, objective="edp") is b
    assert best_under_budget([b, a, c], 100, objective="edp") is c


def test_fewer_hbm_stacks_than_the_baseline_give_no_area_credit_in_the_budget():
    # An SRAM of 128 MiB adds 32.58 mm²; four HBM4 stacks remove 16.2 mm² (added area 16.38), but the budget charges 32.58 mm².
    row = _design_row(added_area_mm2=16.38, area_charged_mm2=32.58)
    assert best_under_budget([row], 20.0) is None and best_under_budget([row], 32.58) is row
    grid = _grid(hbm_configs=(HBMConfig(HBM_GENERATIONS[2], 4),), sram_mib=(128,), kv_formats=(BF16,), sparsity_budgets=(None,), n_chips=2)
    (swept,) = sweep_workload(LLAMA3_8B, 32768, 64, grid)
    assert swept["added_area_mm2"] == pytest.approx(32.58 - 16.2) and swept["area_charged_mm2"] == pytest.approx(32.58)
    assert best_under_budget([swept], 20.0) is None and best_under_budget([swept], 34.0) is swept


def test_published_range_restriction_keeps_uncompressed_and_within():
    rows = [
        _design_row(throughput=300.0, published_range="beyond-context"),
        _design_row(throughput=250.0, published_range="no-evidence"),
        _design_row(throughput=200.0, published_range="untested-combination"),
        _design_row(throughput=150.0, published_range="within"),
        _design_row(throughput=100.0, published_range="uncompressed"),
    ]
    assert best_under_budget(rows, 100)["throughput"] == 300.0
    assert best_under_budget(rows, 100, within_range=True)["throughput"] == 150.0
    assert best_under_budget(rows[:3], 100, within_range=True) is None
    assert winning_class(rows, 100, within_range=True)[1]["any"]["throughput"] == 150.0


@pytest.mark.parametrize("ranking", RANKINGS)
@pytest.mark.parametrize("within_range", [False, True])
def test_every_ranking_and_range_combination_selects_among_swept_designs(ranking, within_range, rows_8b_32k_b16):
    winner, best = winning_class(rows_8b_32k_b16, 400, ranking, within_range)
    assert winner in ("kv", "sram", "hbm") and best["any"] is not None
    for design in best.values():
        assert design["feasible"] and not design["downgrade"] and design["added_area_mm2"] <= 400
        assert not within_range or design["published_range"] in ("uncompressed", "within")
