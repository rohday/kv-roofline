import csv
from dataclasses import replace

import pytest

from kvroofline.dse import DEFAULT_GRID, EXTENDED_GRID, RANKINGS, sweep_workload
from kvroofline.dse import map_summary
from kvroofline.dse.maps import (
    Constraints,
    Selection,
    describe,
    main,
    ranked_ratio,
    regime_map,
    regime_maps,
    write_csv,
)
from kvroofline.dse.select import rank_key
from kvroofline.memory import BASELINE, evaluate_decode
from kvroofline.workload import BF16, LLAMA3_8B, LLAMA3_70B

GRID = replace(EXTENDED_GRID, contexts=(4096, 32768, 131072), batches=(1, 16, 64), sram_mib=(37.5, 128))
SMALL = replace(EXTENDED_GRID, contexts=(2048, 4096, 32768, 131072), batches=(1, 16, 64, 256), sram_mib=(37.5, 128))  # adds 2K and B=256
SRAM_BW = 5.5e12
IN_RANGE = ("uncompressed", "within")


@pytest.fixture(scope="module")
def default_map():
    return regime_map(grid=GRID)


def cells(m):
    return list(m.cells.values())


def designs(m):
    return [c.design for c in cells(m) if c.design]


def one(model, context, batch, grid=SMALL):
    """The grid restricted to one workload."""
    return replace(grid, models=(model,), contexts=(context,), batches=(batch,))


# --- the default maps reproduce the earlier maps ---


@pytest.fixture(scope="module")
def original_map():
    return regime_map(grid=DEFAULT_GRID)


# Entries of the throughput-ranked map of results.md, Section 4.1 (original grid, one chip, 100 mm²).
SECTION_4_1 = [
    ("Llama-3-8B", 2048, 1, "hbm", 1.8),
    ("Llama-3-8B", 2048, 64, "kv", 1.8),
    ("Llama-3-8B", 2048, 256, "kv", 3.3),
    ("Llama-3-8B", 4096, 64, "kv", 2.7),
    ("Llama-3-8B", 8192, 16, "kv", 2.0),
    ("Llama-3-8B", 8192, 256, "kv", None),  # needed to fit
    ("Llama-3-8B", 32768, 1, "hbm", 1.8),
    ("Llama-3-8B", 131072, 1, "kv", 2.0),
    ("Llama-3-8B", 262144, 4, "kv", 8.0),
    ("Llama-3-8B", 32768, 256, None, None),  # does not fit
    ("Llama-3-70B", 2048, 64, "hbm", 1.8),
    ("Llama-3-70B", 2048, 256, "kv", None),
    ("Llama-3-70B", 131072, 1, "hbm", 1.8),
    ("Llama-3-70B", 262144, 1, "kv", None),
    ("Llama-3-70B", 262144, 4, None, None),
]


@pytest.mark.parametrize("model, context, batch, winner, speedup", SECTION_4_1)
def test_default_constraints_on_the_original_grid_reproduce_the_map_of_section_4_1(original_map, model, context, batch, winner, speedup):
    cell = original_map.cell(model, context, batch)
    assert cell.winner == winner
    if winner is None:
        assert cell.reason == "does not fit"
    elif speedup is None:
        assert cell.needed_to_fit and cell.speedup is None
    else:
        assert round(cell.speedup, 1) == speedup


def test_up_to_hbm3e_on_the_extended_grid_gives_the_class_and_speedup_of_the_original_grid(original_map):
    # The extended grid has no 4.8 TB/s but 5 TB/s (five HBM3E stacks), and the binding limit differs ("gen" instead of "BW"): only
    # the winning class, the speedup and whether the baseline fits are the same in all 80 cells.
    current = regime_map(Constraints(hbm_generations=("HBM3", "HBM3E")))
    for key, cell in current.cells.items():
        ref = original_map.cells[key]
        assert (cell.winner, cell.needed_to_fit, cell.reason) == (ref.winner, ref.needed_to_fit, ref.reason)
        assert cell.speedup == pytest.approx(ref.speedup) if ref.speedup else cell.speedup is None


def test_regime_map_without_arguments_uses_the_documented_defaults():
    c, s = Constraints(), Selection()
    assert (c.area_budget_mm2, c.max_stacks, c.n_chips, c.power_cap_w, c.peak_flops) == (100.0, 6, 1, None, 989e12)
    assert c.hbm_generations == ("HBM3", "HBM3E", "HBM4")
    assert (s.ranking, s.published_range, s.speed_target) == ("throughput", False, None)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(max_stacks=0), dict(max_stacks=7), dict(n_chips=3), dict(hbm_generations=()), dict(hbm_generations=("HBM5",)),
        dict(area_budget_mm2=-1.0), dict(power_cap_w=0.0), dict(peak_flops=0.0),
    ],
)
def test_invalid_constraints_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Constraints(**kwargs)


def test_invalid_selections_are_rejected():
    with pytest.raises(ValueError):
        Selection(ranking="latency")
    with pytest.raises(ValueError):
        Selection(speed_target=0.0)


# --- selection by brute force ---

KEYS = {  # the order of a design under each ranking, written out here and not taken from `select`
    "throughput": lambda r: (r["throughput"], -r["energy_per_token_mj"], -r["area_charged_mm2"]),
    "energy": lambda r: (-r["energy_per_token_mj"], r["throughput"], -r["area_charged_mm2"]),
    "edp": lambda r: (-r["energy_per_token_mj"] * r["t_summed_ms"] / r["batch"], r["throughput"], -r["area_charged_mm2"]),
}


def brute_force(model, context, batch, ranking, within_range, area=100.0, power_cap=None, target=None, grid=GRID):
    """(winning class, winner, best design over all classes) by argmax over every swept design.

    Designs with less HBM bandwidth than the baseline compete only under a power cap (the baseline's HBM is allowed in these
    grids); a design that is below the baseline only in SRAM never competes.
    """
    pool = [
        r
        for r in sweep_workload(model, context, batch, replace(grid, sram_bandwidths=(SRAM_BW,)))
        if r["feasible"] and (not r["downgrade"] or (power_cap is not None and r["hbm_bw_tbs"] < 3.35)) and r["area_charged_mm2"] <= area
        and (not within_range or r["published_range"] in IN_RANGE)
        and (power_cap is None or r["power_w"] / r["n_chips"] <= power_cap)
        and (target is None or 1e3 / r["t_summed_ms"] >= target)
    ]
    classes = lambda r: set() if r["interventions"] == "none" else set(r["interventions"].split("+"))  # noqa: E731
    best = {c: max((r for r in pool if classes(r) <= {c}), key=KEYS[ranking], default=None) for c in ("kv", "sram", "hbm")}
    any_best = max(pool, key=KEYS[ranking], default=None)
    singles = {c: r for c, r in best.items() if r}
    if not singles:
        return None, None, any_best
    winner = max(singles, key=lambda c: KEYS[ranking](singles[c]))
    return ("baseline" if not classes(singles[winner]) else winner), singles[winner], any_best


@pytest.mark.parametrize("ranking", RANKINGS)
@pytest.mark.parametrize("within_range", [False, True])
def test_every_cell_is_the_argmax_over_all_designs_at_or_above_the_baseline(ranking, within_range):
    m = regime_map(selection=Selection(ranking, within_range), grid=GRID)
    for model in GRID.models:
        for context in GRID.contexts:
            for batch in GRID.batches:
                cell = m.cell(model.name, context, batch)
                winner, design, best = brute_force(model, context, batch, ranking, within_range)
                if best is None:
                    assert cell.design is None and cell.reason in ("does not fit", "none within range")
                    continue
                assert cell.winner == (winner or "combined")
                assert KEYS[ranking](cell.design) == KEYS[ranking](design or best)
                assert KEYS[ranking](cell.combined) == KEYS[ranking](best)
                assert not cell.below_baseline


@pytest.mark.parametrize("ranking", RANKINGS)
@pytest.mark.parametrize("cap", [200.0, 250.0])
def test_with_a_power_cap_every_cell_is_the_argmax_over_all_designs_including_those_with_less_hbm_bandwidth(ranking, cap):
    m = regime_map(Constraints(power_cap_w=cap), Selection(ranking), grid=SMALL)
    marked = 0
    for model in SMALL.models:
        for context in SMALL.contexts:
            for batch in SMALL.batches:
                cell = m.cell(model.name, context, batch)
                winner, design, best = brute_force(model, context, batch, ranking, False, power_cap=cap, grid=SMALL)
                if best is None:
                    assert cell.design is None
                    continue
                assert KEYS[ranking](cell.combined) == KEYS[ranking](best)
                assert KEYS[ranking](cell.design) == KEYS[ranking](design or best)
                assert cell.below_baseline == bool(cell.design["downgrade"])
                marked += cell.below_baseline
    assert marked > 0 or cap > 200.0


# --- each constraint excludes what it should ---


def test_area_budget_excludes_designs_that_are_charged_more_area(default_map):
    zero = regime_map(Constraints(area_budget_mm2=0.0), grid=GRID)
    assert designs(zero) and all(d["area_charged_mm2"] <= 0 for d in designs(zero))
    # Six HBM4 stacks (12 TB/s) add 16.2 mm²: allowed at 100 mm², not at 0. Ten TB/s (five HBM4 stacks) adds none.
    assert any(d["hbm_bw_tbs"] == 12.0 for d in designs(default_map))
    assert not any(d["hbm_bw_tbs"] == 12.0 for d in designs(zero))
    cell = zero.cell("Llama-3-8B", 4096, 1)
    assert (cell.design["hbm_generation"], cell.design["hbm_stacks"]) == ("HBM4", 5)
    assert cell.binding == "area budget" and cell.speedup < default_map.cell("Llama-3-8B", 4096, 1).speedup


def test_a_zero_area_budget_is_allowed_and_a_negative_one_is_not():
    assert Constraints(area_budget_mm2=0.0).area_budget_mm2 == 0.0
    with pytest.raises(ValueError):
        Constraints(area_budget_mm2=-0.1)


def test_fewer_hbm_stacks_get_no_area_credit_in_the_budget():
    # At zero budget, 8 TB/s (four HBM4 stacks, added area -16.2 mm²) is allowed, and an SRAM that adds area is not paid for by it.
    zero = regime_map(Constraints(area_budget_mm2=0.0), grid=one(LLAMA3_8B, 4096, 64))
    (cell,) = zero.cells.values()
    assert cell.design["sram_mib"] == 37.5  # the 128 MiB SRAM adds 32.6 mm²
    rows = [r for r in sweep_workload(LLAMA3_8B, 4096, 64, replace(one(LLAMA3_8B, 4096, 64), sram_bandwidths=(SRAM_BW,))) if r["hbm_generation"] == "HBM4" and r["hbm_stacks"] == 4]
    assert any(r["added_area_mm2"] < 0 < r["area_charged_mm2"] for r in rows)  # signed added area, but charged in full


def test_stack_limit_caps_the_hbm_bandwidth(default_map):
    four = regime_map(Constraints(max_stacks=4), grid=GRID)
    assert all(d["hbm_stacks"] <= 4 for d in designs(four))
    assert max(four.bandwidths_tbs) == 8.0  # four HBM4 stacks
    assert four.cell("Llama-3-8B", 4096, 1).binding == "HBM stacks"
    assert four.cell("Llama-3-8B", 4096, 1).speedup == pytest.approx(8 / 3.35, rel=5e-3)  # the SRAM tier shifts it slightly


def test_one_stack_leaves_only_designs_below_the_baseline():
    # One stack reaches at most 2 TB/s (HBM4), below the 3.35 TB/s of the baseline: every cell with a design is marked below baseline.
    m = regime_map(Constraints(max_stacks=1), grid=GRID)
    assert designs(m) and all(c.below_baseline for c in cells(m) if c.design)
    assert {c.reason for c in cells(m) if not c.design} == {"does not fit"}
    assert all(d["hbm_stacks"] == 1 and d["hbm_bw_tbs"] <= 2.0 for d in designs(m))
    assert all(c.label().endswith("(below base)") or "(below base) (combined" in c.label() for c in cells(m) if c.design)


def test_allowed_generations_set_the_configurations_available_and_the_bandwidth_reached():
    for names, top in ((("HBM3",), 4.02), (("HBM3", "HBM3E"), 6.0), (("HBM4",), 12.0)):
        m = regime_map(Constraints(hbm_generations=names), grid=GRID)
        assert max(m.bandwidths_tbs) == top
        assert {d["hbm_generation"] for d in designs(m)} <= set(names)
    only_hbm3 = regime_map(Constraints(hbm_generations=("HBM3",)), grid=GRID)
    assert all(d["hbm_bw_tbs"] <= 4.02 for d in designs(only_hbm3))
    assert {d["hbm_stacks"] for d in designs(only_hbm3) if d["hbm_bw_tbs"] == 4.02} == {6}
    assert only_hbm3.cell("Llama-3-8B", 4096, 1).binding == "HBM generations"
    # HBM4 only has no configuration at the baseline's 3.35 TB/s: two stacks give 4 TB/s, which is higher HBM bandwidth.
    hbm4_only = regime_map(Constraints(hbm_generations=("HBM4",)), grid=GRID)
    assert 3.35 not in hbm4_only.bandwidths_tbs and min(hbm4_only.bandwidths_tbs) == 2.0
    assert {(c.generation.name, c.stacks) for bw, c in GRID.restricted(("HBM4",), 6).hbm_options() if bw == 4e12} == {("HBM4", 2)}
    assert hbm4_only.cell("Llama-3-8B", 4096, 1).winner == "hbm"


def test_original_grid_realizes_a_bandwidth_with_the_oldest_allowed_generation():
    m = regime_map(Constraints(hbm_generations=("HBM3", "HBM3E")), grid=replace(DEFAULT_GRID, contexts=(4096,), batches=(1,)))
    assert m.bandwidths_tbs == (1.5, 2.5, 3.35, 4.8, 6.0)
    only_hbm3 = regime_map(Constraints(hbm_generations=("HBM3",)), grid=replace(DEFAULT_GRID, contexts=(4096,), batches=(1,)))
    assert only_hbm3.bandwidths_tbs == (1.5, 2.5, 3.35)


def test_power_cap_excludes_designs_above_it_per_chip(default_map):
    typical = max(d["power_w"] for d in designs(default_map))
    cap = 250.0
    assert typical > cap
    m = regime_map(Constraints(power_cap_w=cap), grid=GRID)
    assert designs(m) and all(d["power_w"] / d["n_chips"] <= cap for d in designs(m) if not d["downgrade"])
    assert any(c.binding == "power cap" for c in cells(m))
    tight = regime_map(Constraints(power_cap_w=20.0), grid=GRID)
    assert not designs(tight)
    assert {c.reason for c in cells(tight)} == {"does not fit", "no design allowed: power cap"}


def test_power_cap_is_per_chip_on_several_chips():
    key = ("Llama-3-8B", 4096, 16)
    uncapped = regime_map(Constraints(n_chips=2), grid=GRID).cell(*key).design
    assert uncapped["n_chips"] == 2
    per_chip = uncapped["power_w"] / 2  # power_w of a row is the total over both chips
    # A cap between the per-chip and the total power keeps the design eligible, and a cap just below the per-chip power removes it.
    above = regime_map(Constraints(n_chips=2, power_cap_w=per_chip * 1.001), grid=GRID).cell(*key)
    below = regime_map(Constraints(n_chips=2, power_cap_w=per_chip * 0.999), grid=GRID).cell(*key)
    assert above.design == uncapped
    assert below.design != uncapped
    assert uncapped["power_w"] > per_chip * 1.001  # the same cap on the total would have excluded it


def test_a_power_cap_below_every_design_at_the_baseline_leaves_designs_below_it():
    # Llama-3-8B, 2K, batch 256 on the baseline draws 242 W; at 200 W only designs with less HBM bandwidth (or SRAM) remain.
    grid = one(LLAMA3_8B, 2048, 256)
    free = regime_map(grid=grid).cell("Llama-3-8B", 2048, 256)
    cap = regime_map(Constraints(power_cap_w=200.0), grid=grid).cell("Llama-3-8B", 2048, 256)
    assert not free.below_baseline and free.baseline["power_w"] > 200.0
    assert cap.below_baseline and cap.design["power_w"] <= 200.0 and cap.design["hbm_bw_tbs"] < 3.35
    assert cap.binding == "power cap" and cap.speedup < 1.0
    assert "(below base)" in cap.label() and "[power]" in cap.label()
    # Every design at or above the baseline draws more than 200 W.
    rows = sweep_workload(LLAMA3_8B, 2048, 256, replace(grid, sram_bandwidths=(SRAM_BW,)))
    assert not [r for r in rows if r["feasible"] and not r["downgrade"] and r["area_charged_mm2"] <= 100 and r["power_w"] <= 200.0]
    # A cell where a design at or above the baseline meets the cap and wins is not marked.
    easy = regime_map(Constraints(power_cap_w=200.0), grid=one(LLAMA3_8B, 131072, 1)).cell("Llama-3-8B", 131072, 1)
    assert easy.design is not None and not easy.below_baseline


def test_the_csv_marks_cells_below_the_baseline(tmp_path):
    m = regime_map(Constraints(power_cap_w=200.0), grid=one(LLAMA3_8B, 2048, 256))
    write_csv(tmp_path / "m.csv", [m])
    (row,) = csv.DictReader((tmp_path / "m.csv").open())
    assert row["below_baseline"] == "True" and row["binding_limit"] == "power cap"


def test_peak_compute_is_a_constraint_that_changes_compute_bound_cells(default_map):
    low = regime_map(Constraints(peak_flops=100e12), grid=GRID)
    assert {d["peak_tflops"] for d in designs(low)} == {100.0} and low.cell("Llama-3-8B", 4096, 64).baseline["peak_tflops"] == 100.0
    cell = low.cell("Llama-3-8B", 4096, 64)
    assert cell.binding == "compute" and cell.speedup < default_map.cell("Llama-3-8B", 4096, 64).speedup
    # Memory-bound cells do not change.
    assert low.cell("Llama-3-8B", 4096, 1).speedup == pytest.approx(default_map.cell("Llama-3-8B", 4096, 1).speedup)


# --- relaxing a constraint never worsens the best design ---

GENERATION_CHAINS = [
    [Constraints(hbm_generations=("HBM3",)), Constraints(hbm_generations=("HBM3", "HBM3E")), Constraints()],
    [Constraints(hbm_generations=("HBM4",)), Constraints(hbm_generations=("HBM3E", "HBM4")), Constraints()],
]
STACK_CHAINS = [
    [Constraints(max_stacks=n) for n in range(1, 7)],
    [Constraints(hbm_generations=("HBM3",), max_stacks=n) for n in range(4, 7)],  # fewer than 5 stacks: designs below the baseline compete
]
CAP_CHAINS = [  # the same chains under a power cap, where designs below the baseline always compete
    [replace(c, power_cap_w=cap) for c in chain] for cap in (200.0, 250.0) for chain in GENERATION_CHAINS + STACK_CHAINS
]


def assert_relaxation_never_worsens(chain, winner_too=False, grid=SMALL):
    selections = tuple(Selection(r, p) for r in RANKINGS for p in (False, True))
    maps = [regime_maps(selections, c, grid) for c in chain]
    for narrow, wide in zip(maps, maps[1:]):
        for s in selections:
            for key, cell in narrow[s].cells.items():
                if cell.design is None:
                    continue
                relaxed = wide[s].cells[key]
                assert relaxed.design is not None
                pairs = [(cell.combined, relaxed.combined)] + ([(cell.design, relaxed.design)] if winner_too else [])
                for before, after in pairs:
                    value = rank_key(before, s.ranking)[0]
                    assert rank_key(after, s.ranking)[0] >= value - 1e-12 * abs(value), (s, key)


@pytest.mark.parametrize("chain", GENERATION_CHAINS)
def test_relaxing_the_allowed_generations_never_worsens_the_best_throughput_energy_or_edp(chain):
    assert_relaxation_never_worsens(chain)


def test_relaxing_the_allowed_generations_never_worsens_the_class_winner_while_the_baseline_hbm_is_allowed():
    assert_relaxation_never_worsens(GENERATION_CHAINS[0], winner_too=True)  # HBM3, then HBM3E, then HBM4 added


@pytest.mark.parametrize("chain", [GENERATION_CHAINS[1], STACK_CHAINS[0]])
def test_relaxation_never_worsens_the_best_design_with_the_sram_below_the_baseline_in_the_grid(chain):
    # The 32 MiB SRAM is marginally faster than the baseline's 37.5 MiB at high HBM bandwidth; it never competes, so making the
    # baseline's HBM available does not remove a better design.
    assert_relaxation_never_worsens(chain, grid=replace(SMALL, sram_mib=(32.0, 37.5, 128.0)))


@pytest.mark.parametrize("chain", STACK_CHAINS + CAP_CHAINS)
def test_relaxing_the_stack_limit_or_generations_never_worsens_the_best_design_over_all_classes(chain):
    assert_relaxation_never_worsens(chain, winner_too=False)


def test_the_class_winner_can_fall_when_the_baseline_hbm_becomes_available():
    # Llama-3-8B, 32K, batch 64 needs compression to fit. With at most 4 stacks (or with HBM4 only) the baseline's five HBM3 stacks are
    # unavailable, so no single class has a design: the cell is won by a combination (INT2-KIVI with sparse reads on four HBM4 stacks,
    # 21,382 tokens/s). With 5 stacks, KV compression alone (baseline HBM) exists and is the class winner (8,956 tokens/s), while the
    # best design over all classes rises to 26,726 tokens/s. The class winner is the best single-class design, not the best design.
    grid = one(LLAMA3_8B, 32768, 64)
    four = regime_map(Constraints(max_stacks=4), grid=grid).cell("Llama-3-8B", 32768, 64)
    five = regime_map(Constraints(max_stacks=5), grid=grid).cell("Llama-3-8B", 32768, 64)
    assert (four.winner, five.winner) == ("combined", "kv")
    assert five.design["throughput"] < four.design["throughput"] < five.combined["throughput"]


def test_under_a_power_cap_relaxing_the_stack_limit_does_not_lower_the_best_throughput():
    # Llama-3-8B, 4K, batch 256 at 200 W per chip. Designs below the baseline compete under the cap, so a second stack only adds designs:
    # the best throughput is 11,874 tokens/s with one stack and with two (the best design is the same).
    grid = one(LLAMA3_8B, 4096, 256)
    one_stack = regime_map(Constraints(max_stacks=1, power_cap_w=200.0), grid=grid).cell("Llama-3-8B", 4096, 256)
    two_stacks = regime_map(Constraints(max_stacks=2, power_cap_w=200.0), grid=grid).cell("Llama-3-8B", 4096, 256)
    assert one_stack.below_baseline
    assert one_stack.combined["throughput"] == pytest.approx(11873.7, rel=1e-4)
    assert two_stacks.combined["throughput"] >= one_stack.combined["throughput"]


def test_a_design_available_under_a_narrower_set_is_the_identical_row_under_a_wider_one():
    narrow = regime_map(Constraints(hbm_generations=("HBM3", "HBM3E"), max_stacks=5), grid=one(LLAMA3_8B, 32768, 16)).cell("Llama-3-8B", 32768, 16)
    rows = sweep_workload(LLAMA3_8B, 32768, 16, replace(one(LLAMA3_8B, 32768, 16), sram_bandwidths=(SRAM_BW,)))
    assert narrow.design in rows and narrow.combined in rows


# --- chip count ---


def test_a_map_has_one_chip_count_and_never_mixes_counts():
    for n in (1, 2, 4, 8):
        m = regime_map(Constraints(n_chips=n), grid=GRID)
        assert m.constraints.n_chips == n
        for cell in cells(m):
            assert cell.baseline["n_chips"] == n
            for d in (cell.design, cell.combined):
                assert d is None or d["n_chips"] == n
        assert {r["n_chips"] for r in m.rows()} == {n}


def test_speedup_is_against_the_baseline_on_the_same_chip_count():
    two = regime_map(Constraints(n_chips=2), grid=GRID)
    cell = two.cell("Llama-3-8B", 4096, 16)
    direct = evaluate_decode(LLAMA3_8B, 4096, 16, replace(BASELINE, n_chips=2))
    assert cell.baseline["throughput"] == pytest.approx(direct.throughput)
    assert cell.speedup == pytest.approx(cell.design["throughput"] / direct.throughput)
    # The chip count is not compared across maps: the speedup of a cell on two chips is not relative to one chip.
    one_chip = regime_map(grid=GRID)
    assert cell.baseline["throughput"] == pytest.approx(2 * one_chip.cell("Llama-3-8B", 4096, 16).baseline["throughput"], rel=1e-2)


def test_more_chips_make_more_workloads_fit_and_a_cell_needing_two_chips_is_empty_on_one():
    one_chip, two = regime_map(grid=GRID), regime_map(Constraints(n_chips=2), grid=GRID)
    # Llama-3-70B, 32K, batch 16 does not fit in BF16 on one chip: compression is needed to fit.
    assert one_chip.cell("Llama-3-70B", 32768, 16).needed_to_fit and one_chip.cell("Llama-3-70B", 32768, 16).binding == "capacity"
    assert not two.cell("Llama-3-70B", 32768, 16).needed_to_fit
    # Llama-3-8B, 128K, batch 64 does not fit on one chip at all, but fits on two.
    assert one_chip.cell("Llama-3-8B", 131072, 64).reason == "does not fit"
    assert two.cell("Llama-3-8B", 131072, 64).design is not None
    assert two.summary()["does not fit"] < one_chip.summary()["does not fit"]


# --- speed target ---


def test_speed_target_excludes_slower_designs_and_names_the_limit_when_none_remains():
    target = 400.0
    m = regime_map(selection=Selection(speed_target=target), grid=GRID)
    assert all(1e3 / d["t_summed_ms"] >= target for d in designs(m))
    unreachable = [c for c in cells(m) if c.reason and c.reason.startswith("target not reachable: ")]
    assert unreachable
    limits = {c.reason.split(": ")[1] for c in unreachable}
    assert limits <= {"HBM bandwidth", "SRAM", "compute", "accuracy evidence", "area budget", "HBM stacks", "HBM generations", "power cap"}
    # The cell is empty because even the fastest design is below the target.
    off = regime_map(grid=GRID)
    for c in unreachable:
        fastest = max(d["throughput"] / c.batch for d in [off.cell(c.model, c.context, c.batch).design, off.cell(c.model, c.context, c.batch).combined])
        assert fastest < target
    # Llama-3-70B at B=1 reaches about 70 tokens/s per request at the stack limit and cannot reach 400.
    cell = m.cell("Llama-3-70B", 4096, 1)
    assert cell.design is None and cell.reason == "target not reachable: HBM bandwidth"


def test_target_not_reachable_names_the_limit_of_the_fastest_design_over_all_classes():
    # Llama-3-8B, 2K, batch 256: the fastest design (higher HBM bandwidth with KV compression) is compute-bound,
    # whereas the best single class, higher HBM bandwidth alone, is limited by HBM bandwidth.
    grid = one(LLAMA3_8B, 2048, 256, GRID)
    cell = regime_map(selection=Selection(speed_target=400.0), grid=grid).cell("Llama-3-8B", 2048, 256)
    assert cell.design is None and cell.reason == "target not reachable: compute"
    assert regime_map(grid=grid).cell("Llama-3-8B", 2048, 256).binding == "HBM bandwidth"


def test_target_not_reachable_names_the_limiter_and_not_capacity_where_the_baseline_does_not_fit():
    # Llama-3-70B, 2K, batch 256 does not fit in BF16 on one chip. Its fastest design is compute-bound at 26.7 tokens/s per request.
    grid = one(LLAMA3_70B, 2048, 256)
    fastest = regime_map(grid=grid).cell("Llama-3-70B", 2048, 256)
    assert fastest.needed_to_fit and fastest.combined["limiter"] == "compute"
    assert 1e3 / fastest.combined["t_summed_ms"] == pytest.approx(26.7, abs=0.05)
    cell = regime_map(selection=Selection(speed_target=100.0), grid=grid).cell("Llama-3-70B", 2048, 256)
    assert cell.reason == "target not reachable: compute" and cell.lifting_reaches_target is None
    assert cell.label() == "target: comp"


def test_target_not_reachable_says_whether_lifting_the_binding_constraint_reaches_it():
    hbm3 = Constraints(hbm_generations=("HBM3",))
    # Llama-3-8B, 4K, batch 1 reaches about 245 tokens/s with HBM3 and about 700 with HBM4: lifting the generation set reaches 400.
    reach = regime_map(hbm3, Selection(speed_target=400.0), grid=one(LLAMA3_8B, 4096, 1, GRID)).cell("Llama-3-8B", 4096, 1)
    assert reach.reason == "target not reachable: HBM generations" and reach.lifting_reaches_target is True
    assert reach.label() == "target: gen, lifting reaches it"
    # Llama-3-70B reaches at most 26 tokens/s per request at batch 256 whatever the generations: lifting does not reach 100.
    miss = regime_map(hbm3, Selection(speed_target=100.0), grid=one(LLAMA3_70B, 2048, 256)).cell("Llama-3-70B", 2048, 256)
    assert miss.reason == "target not reachable: HBM generations" and miss.lifting_reaches_target is False
    assert miss.label() == "target: gen, lifting does not"


def test_constraints_that_exclude_every_design_only_together_are_named_as_such():
    # Llama-3-70B, 4K, batch 64 needs a quantized format, which adds 3 mm² for dequantization. A zero area budget excludes every design, and
    # so does a cap of 20 W: lifting either alone leaves the other excluding all.
    grid = one(LLAMA3_70B, 4096, 64, GRID)
    key = ("Llama-3-70B", 4096, 64)
    assert regime_map(Constraints(area_budget_mm2=0.0, power_cap_w=20.0), grid=grid).cell(*key).reason == "no design allowed: constraints together"
    assert regime_map(Constraints(area_budget_mm2=0.0), grid=grid).cell(*key).reason == "no design allowed: area budget"
    assert regime_map(Constraints(power_cap_w=20.0), grid=grid).cell(*key).reason == "no design allowed: power cap"


def test_a_constraint_that_excludes_every_design_takes_precedence_over_the_published_range():
    # Llama-3-8B, 128K, batch 16 has no design inside the published range. With a cap of 20 W no design is allowed at all, and that is
    # what the cell says: the restriction is only reported where the constraints allow a design without it.
    grid = one(LLAMA3_8B, 131072, 16, GRID)
    ranged = Selection(published_range=True)
    assert regime_map(Constraints(), ranged, grid=grid).cell("Llama-3-8B", 131072, 16).reason == "none within range"
    assert regime_map(Constraints(power_cap_w=20.0), ranged, grid=grid).cell("Llama-3-8B", 131072, 16).reason == "no design allowed: power cap"


def test_target_can_be_met_only_by_a_combination_of_interventions():
    # Llama-3-8B, 128K, batch 1: higher HBM bandwidth alone gives 3.6x, below 400 tokens/s; with KV compression it is above.
    m = regime_map(selection=Selection(speed_target=400.0), grid=GRID)
    cell = m.cell("Llama-3-8B", 131072, 1)
    assert cell.winner == "combined" and cell.design["interventions"].count("+") >= 1
    assert 1e3 / cell.design["t_summed_ms"] >= 400.0


def test_target_off_changes_nothing(default_map):
    same = regime_map(selection=Selection(speed_target=None), grid=GRID)
    assert [c.label() for c in cells(same)] == [c.label() for c in cells(default_map)]
    easy = regime_map(selection=Selection(speed_target=1e-6), grid=GRID)
    assert [c.label() for c in cells(easy)] == [c.label() for c in cells(default_map)]


# --- rankings and the published range ---


@pytest.fixture(scope="module")
def all_maps():
    selections = tuple(Selection(r, p) for r in RANKINGS for p in (False, True))
    return regime_maps(selections, grid=GRID)


def test_all_six_ranking_combinations_exist(all_maps):
    assert len(all_maps) == 6
    assert {(s.ranking, s.published_range) for s in all_maps} == {(r, p) for r in RANKINGS for p in (False, True)}
    assert all(len(m.cells) == 2 * 3 * 3 for m in all_maps.values())


def test_published_range_restricts_the_winners(all_maps):
    for ranking in RANKINGS:
        free, within = all_maps[Selection(ranking, False)], all_maps[Selection(ranking, True)]
        assert all(d["published_range"] in IN_RANGE for d in designs(within))
        for key, cell in within.cells.items():
            if cell.design and free.cells[key].design:  # the restricted winner ranks no higher by the ranking metric
                restricted, unrestricted = rank_key(cell.design, ranking)[0], rank_key(free.cells[key].design, ranking)[0]
                assert restricted <= unrestricted + 1e-12 * abs(unrestricted)
    # For the throughput ranking the unrestricted map does use a compression level outside the published range.
    assert any(d["published_range"] not in IN_RANGE for d in designs(all_maps[Selection("throughput", False)]))


def test_a_workload_with_no_design_inside_the_range_is_marked_none_within_range(all_maps):
    # Llama-3-8B, 128K, batch 16 needs KV compression to fit, and no published method covers it at that context.
    cell = all_maps[Selection("throughput", True)].cell("Llama-3-8B", 131072, 16)
    assert cell.design is None and cell.reason == "none within range" and cell.label() == "none in range"
    assert all_maps[Selection("throughput", False)].cell("Llama-3-8B", 131072, 16).design is not None


def test_accuracy_evidence_is_the_binding_limit_where_lifting_the_restriction_helps(all_maps):
    cell = all_maps[Selection("throughput", True)].cell("Llama-3-8B", 32768, 16)
    assert cell.binding == "accuracy evidence"
    assert cell.speedup < all_maps[Selection("throughput", False)].cell("Llama-3-8B", 32768, 16).speedup
    # Where the restriction costs nothing, the binding limit is a resource.
    assert all_maps[Selection("throughput", True)].cell("Llama-3-8B", 4096, 1).binding == "HBM bandwidth"


def test_energy_ranking_can_choose_another_class_than_the_throughput_ranking(all_maps):
    # Llama-3-8B, 128K, batch 1: higher HBM bandwidth gives the larger speedup, KV compression the lower energy per token.
    assert all_maps[Selection("throughput", False)].cell("Llama-3-8B", 131072, 1).winner == "hbm"
    assert all_maps[Selection("energy", False)].cell("Llama-3-8B", 131072, 1).winner == "kv"


def test_energy_and_edp_labels_show_the_ranked_ratio_and_an_energy_term_as_binding_limit(all_maps):
    for ranking, unit in (("energy", " E"), ("edp", " EDP")):
        m = all_maps[Selection(ranking, False)]
        for cell in cells(m):
            if cell.design is None or cell.needed_to_fit:
                continue
            ratio = ranked_ratio(cell.design, cell.baseline, ranking)
            assert f"{ratio:.2f}×{unit} [" in cell.label() if ratio < 1.1 else f"{ratio:.1f}×{unit} [" in cell.label()
            assert cell.binding == "energy: " + {"kv": "KV"}.get(cell.design["energy_dominant"], cell.design["energy_dominant"])
    assert all(" E [" not in c.label() and " EDP [" not in c.label() for c in cells(all_maps[Selection("throughput", False)]))
    # Where compression is needed to fit, capacity binds whatever the ranking.
    assert all_maps[Selection("energy", False)].cell("Llama-3-70B", 32768, 16).label() == "KV fit"


def test_energy_ratio_and_edp_ratio_are_against_the_baseline_on_the_same_chips(all_maps):
    baseline_grid = replace(one(LLAMA3_8B, 4096, 16), kv_formats=(BF16,), sparsity_budgets=(None,), sram_mib=(37.5,), sram_bandwidths=(SRAM_BW,), hbm_bandwidths=(3.35e12,), hbm_configs=None)
    (base,) = sweep_workload(LLAMA3_8B, 4096, 16, baseline_grid)
    assert base["interventions"] == "none"
    for ranking in RANKINGS:
        cell = all_maps[Selection(ranking, False)].cell("Llama-3-8B", 4096, 16)
        row = next(r for r in all_maps[Selection(ranking, False)].rows() if r["context"] == 4096 and r["batch"] == 16 and r["model"] == "Llama-3-8B")
        d = cell.design
        assert row["energy_per_token_ratio"] == pytest.approx(d["energy_per_token_mj"] / base["energy_per_token_mj"])
        assert row["edp_ratio"] == pytest.approx(
            (d["energy_per_token_mj"] * d["t_summed_ms"] / d["batch"]) / (base["energy_per_token_mj"] * base["t_summed_ms"] / base["batch"])
        )
        assert row["speedup"] == pytest.approx(d["throughput"] / base["throughput"])
        c = cell.combined
        assert row["combined_speedup"] == pytest.approx(c["throughput"] / base["throughput"])
        assert row["combined_energy_per_token_ratio"] == pytest.approx(c["energy_per_token_mj"] / base["energy_per_token_mj"])
        assert row["combined_edp_ratio"] == pytest.approx((c["energy_per_token_mj"] * c["t_summed_ms"] / c["batch"]) / (base["energy_per_token_mj"] * base["t_summed_ms"] / base["batch"]))
    # Where compression is needed to fit, the baseline does not fit and every ratio is undefined.
    row = next(r for r in all_maps[Selection("energy", False)].rows() if r["context"] == 32768 and r["batch"] == 16 and r["model"] == "Llama-3-70B")
    assert row["needed_to_fit"] and row["speedup"] is None and row["energy_per_token_ratio"] is None and row["combined_edp_ratio"] is None


# --- the best combined design ---


def test_a_cell_shows_the_best_combined_design_next_to_the_class_winner(default_map):
    cell = default_map.cell("Llama-3-8B", 32768, 16)  # KV compression wins as a class; with 12 TB/s HBM as well it is faster still
    assert cell.winner == "kv" and cell.combined["interventions"] == "kv+hbm" and cell.combined_gain
    assert cell.label() == f"KV {cell.speedup:.1f}× [BW] (combined {cell.ratio(cell.combined):.1f}×)"
    assert cell.ratio(cell.combined) > cell.speedup * 3
    # Where the winner is the best design, nothing is added; a "combo" cell is its own best design.
    assert "combined" not in default_map.cell("Llama-3-70B", 32768, 16).label()  # forced to fit: no speedup is defined
    combo = regime_map(selection=Selection(speed_target=400.0), grid=GRID).cell("Llama-3-8B", 131072, 1)
    assert combo.winner == "combined" and combo.combined is combo.design and "(combined" not in combo.label()


def test_the_csv_holds_the_best_combined_design_and_the_contest_can_be_counted_with_and_without_forced_cells(default_map):
    rows = default_map.rows()
    contested = [r for r in rows if r["status"] == "design" and not r["needed_to_fit"]]
    forced = [r for r in rows if r["status"] == "design" and r["needed_to_fit"]]
    assert len(contested) + len(forced) == 14 and len(forced) == 4
    assert {r["winner_class"] for r in forced} == {"kv"}
    assert sum(r["winner_class"] == "hbm" for r in contested) == 9 and sum(r["winner_class"] == "kv" for r in contested) == 1
    assert all(r["combined_interventions"] and float(r["combined_speedup"]) >= float(r["speedup"]) - 1e-12 for r in contested)


# --- binding limits ---


def test_binding_limit_names(default_map):
    # The default map is limited by resources only: area, stacks and generations are not set below their loosest value.
    assert {c.binding for c in cells(default_map) if c.design} <= {"HBM bandwidth", "capacity", "SRAM", "compute"}
    assert default_map.cell("Llama-3-70B", 32768, 16).binding == "capacity"
    assert default_map.cell("Llama-3-8B", 4096, 1).binding == "HBM bandwidth"


# --- output ---


def test_labels_and_tables(default_map):
    hbm = default_map.cell("Llama-3-8B", 4096, 1)
    assert hbm.label() == f"HBM 3.6× [BW] (combined {hbm.ratio(hbm.combined):.1f}×)" and hbm.label().startswith("HBM 3.6× [BW] (combined 3.7")
    assert default_map.cell("Llama-3-70B", 32768, 16).label() == "KV fit"
    assert default_map.cell("Llama-3-70B", 32768, 64).label() == "does not fit"
    table = default_map.table("Llama-3-8B").splitlines()
    assert table[0] == "| Context | B=1 | B=16 | B=64 |" and table[2].startswith("| 4K | HBM 3.6× [BW] (combined 3.7×)")
    both = default_map.table().splitlines()
    assert both[0] == "| Context | 8B B=1 | 8B B=16 | 8B B=64 | 70B B=1 | 70B B=16 | 70B B=64 |"
    assert both[2].endswith("| KV fit |")
    assert default_map.summary() == {"HBM": 9, "KV": 5, "does not fit": 4}
    assert "1 chip" in describe(default_map) and "no accuracy restriction" in describe(default_map)


def test_csv_holds_the_full_winning_design(tmp_path, all_maps):
    maps = [all_maps[Selection("throughput", False)], all_maps[Selection("edp", True)]]
    assert write_csv(tmp_path / "maps.csv", maps) == 36
    with (tmp_path / "maps.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {r["ranking"] for r in rows} == {"throughput", "edp"}
    design = next(r for r in rows if r["model"] == "Llama-3-8B" and r["context"] == "32768" and r["batch"] == "16" and r["ranking"] == "throughput")
    for column in ("winner_class", "binding_limit", "speedup", "kv_format", "sparsity_budget", "sram_mib", "hbm_bw_tbs", "hbm_generation", "hbm_stacks", "combined_kv_format", "n_chips", "below_baseline"):
        assert design[column] != ""
    assert design["winner_class"] == "kv" and design["kv_format"] == "INT2-KIVI"
    empty = next(r for r in rows if r["status"] == "empty")
    assert empty["reason"] and empty["kv_format"] == ""


# --- command line ---


def test_command_line_prints_the_maps_and_writes_the_csv(tmp_path, capsys):
    out = tmp_path / "cells.csv"
    main(["--chips", "2", "--generations", "hbm3e,Hbm4", "--ranking", "energy", "--stacks", "5", "--out", str(out)])
    text = capsys.readouterr().out
    assert "2 chips" in text and "up to 5 HBM stacks" in text and "HBM generations HBM3E, HBM4" in text and "ranked by energy" in text
    assert "| Context | 8B B=1" in text and " E [" in text and f"Wrote 80 cells to {out}" in text
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 80 and {r["hbm_generations"] for r in rows} == {"HBM3E+HBM4"} and {r["max_stacks"] for r in rows} == {"5"}


@pytest.mark.parametrize(
    "args",
    [["--generations", "HBM5"], ["--generations", ""], ["--stacks", "7"], ["--stacks", "0"], ["--area", "-1"], ["--peak-tflops", "0"], ["--power-cap", "-5"], ["--chips", "3"], ["--speed-target", "0"]],
)
def test_command_line_rejects_invalid_values(args, capsys):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert capsys.readouterr().err


# --- the summary of results.md, Section 4.8 ---


def test_the_summary_prints_the_counts_of_the_maps(capsys):
    grid = replace(EXTENDED_GRID, contexts=(4096, 32768), batches=(1, 16), sram_mib=(37.5, 128))
    map_summary.print_summary(grid)
    text = capsys.readouterr().out
    for section in range(1, 10):
        assert f"== {section}. " in text
    direct = regime_map(grid=grid)
    designs_ = sum(1 for c in direct.cells.values() if c.design)
    forced = sum(1 for c in direct.cells.values() if c.design and c.needed_to_fit)
    assert f"up to HBM4, unrestricted: cells with a design {designs_} " in text and f"forced by capacity {forced}; contested {designs_ - forced} " in text
    assert "cap 200 W, up to HBM4, unrestricted" in text and "up to HBM3E, 2 chips" in text


def test_a_design_below_the_baseline_only_in_sram_never_competes():
    # Without a power cap and with a power cap that does not bind, the 32 MiB SRAM version of a design (0.004% to 0.04% faster at 12 TB/s of
    # HBM, because less SRAM leaves more KV traffic to the faster tier) is not a winner and not the best combined design.
    grid = replace(one(LLAMA3_8B, 2048, 64), sram_mib=(32.0, 37.5, 128.0))
    free = regime_map(grid=grid).cell("Llama-3-8B", 2048, 64)
    capped = regime_map(Constraints(power_cap_w=700.0), grid=grid).cell("Llama-3-8B", 2048, 64)
    assert free.design["sram_mib"] >= 37.5 and capped.design["sram_mib"] >= 37.5 and capped.combined["sram_mib"] >= 37.5
    assert not capped.below_baseline
