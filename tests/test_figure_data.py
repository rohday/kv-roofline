"""CSV behind the Phase 5 figures (`kvroofline.dse.figure_data`; Phase 5 plan, Sections 3 and 8.5)."""

import math
import pytest

from kvroofline.dse import figure_data as fd
from kvroofline.dse import regime_config as rc
from kvroofline.dse.maps import Selection
from kvroofline.dse.phase2 import PHASE2_GRID, model_maps
from kvroofline.memory.hierarchical_roofline import evaluate
from kvroofline.workload.analytical_decode import decode_step
from kvroofline.workload.kv_formats import KV_FORMATS
from kvroofline.workload.model_zoo import ZOO

TOL = 1e-12  # the transcription tolerance of the Phase 1 closed-form checks (`verify_analysis.TRANSCRIPTION_TOLERANCE`)


@pytest.fixture(scope="module")
def f1():
    return fd.f1_rows()


@pytest.fixture(scope="module")
def f3():
    return fd.f3_rows()


# --- F1 ----------------------------------------------------------------------------------------------------------------


def test_f1_attainable_equals_model_throughput_times_flops_per_token(f1):
    steps = [r for r in f1 if r["kind"] == "step"]
    assert len(steps) == len(fd.F1_CONTEXTS) * len(fd.F1_BATCHES) * len(fd.F1_FORMATS)
    for r in steps:
        assert r["attainable_tflops"] == pytest.approx(r["throughput_times_flops_tflops"], rel=1e-9)


def test_f1_attainable_equals_step_model_throughput_times_flops_per_token(f1):
    """Against the decode step and the roofline evaluation, an independent route to the FLOPs and the bytes."""
    model = ZOO[fd.F1_MODEL]
    for r in (r for r in f1 if r["kind"] == "step"):
        step = decode_step(model, r["context"], r["batch"], KV_FORMATS[r["kv_format"]])
        result = evaluate(step, fd.NO_SRAM)
        assert r["intensity_flop_per_byte"] == pytest.approx(step.arithmetic_intensity, rel=1e-9)
        assert r["attainable_tflops"] * 1e12 == pytest.approx(result.throughput * step.flops / step.tokens, rel=1e-9)


def test_f1_roofs_and_ridge_points(f1):
    roofs = {r["name"]: r for r in f1 if r["kind"] == "roof"}
    assert [r["bandwidth_tbs"] for r in roofs.values()] == pytest.approx([3.35, 6.0, 12.0])
    for r in roofs.values():
        assert r["ridge_flop_per_byte"] == pytest.approx(989e12 / (r["bandwidth_tbs"] * 1e12))
    assert roofs["baseline: 5 HBM3"]["ridge_flop_per_byte"] == pytest.approx(295.2, abs=0.05)


def test_f1_step_intensity_lies_between_the_weight_and_kv_intensities(f1):
    for r in (r for r in f1 if r["kind"] == "step"):
        low, high = sorted((r["weight_intensity"], r["kv_intensity"]))
        assert low - 1e-9 <= r["intensity_flop_per_byte"] <= high + 1e-9
        assert r["memory_bound"]


# --- F3 ----------------------------------------------------------------------------------------------------------------


def test_f3_swept_speedup_equals_the_closed_form_while_memory_bound(f3):
    bound = [r for r in f3 if r["memory_bound"]]
    assert len(bound) == len(f3) == 3 * len(PHASE2_GRID.kv_formats) * 10
    for r in bound:
        assert r["swept_speedup"] == pytest.approx(r["closed_form_speedup"], rel=TOL)


def test_f3_panels_are_the_traffic_ratios_of_llama3_8b_at_batch_16(f3):
    rho = {r["context"]: r["rho"] for r in f3}
    assert rho == {2048: pytest.approx(0.2674, abs=1e-4), 8192: pytest.approx(1.0697, abs=1e-4), 32768: pytest.approx(4.2789, abs=1e-4)}


def test_f3_kv_only_and_hbm_only_designs_reduce_to_the_single_intervention_forms(f3):
    for r in f3:
        if r["class"] == "hbm":
            assert r["swept_speedup"] == pytest.approx(r["k"], rel=TOL)
        if r["class"] == "kv":
            assert r["swept_speedup"] == pytest.approx((1 + r["rho"]) / (1 + r["rho"] / r["r"]), rel=TOL)
        if r["class"] == "baseline":
            assert r["swept_speedup"] == pytest.approx(1.0, rel=TOL)


def test_f3_switch_curve_is_where_compression_alone_equals_hbm_alone():
    for r in fd.f3_switch_rows(points=25):
        if r["r"] is None:
            assert r["k"] >= 1 + r["rho"]
            continue
        assert (1 + r["rho"]) / (1 + r["rho"] / r["r"]) == pytest.approx(r["k"], rel=1e-12)
        if r["k"] > 1:  # rho = rho* = (k - 1) / (1 - k / r)
            assert r["rho"] == pytest.approx((r["k"] - 1) / (1 - r["k"] / r["r"]), rel=1e-9)


def test_f3_surface_is_the_closed_form():
    rows = fd.f3_surface_rows()
    assert {r["context"] for r in rows} == set(fd.F3_CONTEXTS)
    for r in rows[:: len(rows) // 50]:
        assert r["speedup"] == pytest.approx(r["k"] * (1 + r["rho"]) / (1 + r["rho"] / r["r"]), rel=TOL)
    assert min(r["speedup"] for r in rows) == pytest.approx(1.0)


# --- F2 ----------------------------------------------------------------------------------------------------------------

SET = {"HBM3 only": ("HBM3",)}


@pytest.fixture(scope="module")
def f2():
    return fd.f2_rows(sets=SET), model_maps(ZOO[fd.F2_MODEL], tuple(Selection("throughput", p) for p in fd.F2_SCOPES.values()), PHASE2_GRID, SET)


def test_f2_cells_equal_the_map_driver(f2):
    rows, maps = f2
    (by_selection,) = maps.values()
    cells = {(sel.published_range, key[1], key[2]): cell for sel, m in by_selection.items() for key, cell in m.cells.items()}
    assert len(rows) == len(cells) == 2 * 8 * 5
    designs = 0
    for r in rows:
        cell = cells[(r["scope"] == "published range", r["context"], r["batch"])]
        assert r["status"] == ("design" if cell.design else "empty")
        if cell.design is None:
            assert r["reason"] == cell.reason and r["speedup"] is None
            continue
        designs += 1
        assert r["winner"] == cell.winner and r["needed_to_fit"] == cell.needed_to_fit
        if cell.needed_to_fit:
            assert r["speedup"] is None
        else:  # the speedup of the winning design over the baseline design of the same workload
            assert r["speedup"] == pytest.approx(cell.design["throughput"] / cell.baseline["throughput"], rel=1e-12)
    assert designs > 40


def test_f2_known_cells(f2):
    rows, _ = f2
    cell = {(r["scope"], r["context"], r["batch"]): r for r in rows}
    assert cell[("unrestricted", 2048, 1)]["winner"] == "hbm" and cell[("unrestricted", 2048, 1)]["speedup"] == pytest.approx(1.2, abs=0.005)
    assert cell[("unrestricted", 32768, 16)]["winner"] == "kv"
    assert cell[("published range", 65536, 16)]["winner"] == "hbm"  # beyond the published range of every KV design
    assert cell[("unrestricted", 262144, 256)]["reason"] == "does not fit"


def test_f2_capacity_tier_wins_marks_the_cells_the_phase3_map_gives_to_the_tier():
    cells = [{"family": "Phase 3", "model": "Llama-3-8B", "ranking": "throughput", "n_chips": "1", "constraint_set": "HBM3 only",
              "scope": "unrestricted", "context": "262144", "batch": "256", "winner": "capacity"},
             {"family": "Phase 3", "model": "Llama-3-8B", "ranking": "throughput", "n_chips": "1", "constraint_set": "HBM3 only",
              "scope": "unrestricted", "context": "2048", "batch": "1", "winner": "hbm"},
             {"family": "Phase 2", "model": "Llama-3-8B", "ranking": "throughput", "n_chips": "1", "constraint_set": "HBM3 only",
              "scope": "unrestricted", "context": "2048", "batch": "4", "winner": "capacity"}]
    wins = fd.f2_capacity_wins(cells)
    assert wins == {("HBM3 only", "unrestricted", 262144, 256)}
    rows = fd.f2_rows(sets=SET, capacity_wins=wins)
    assert [(r["context"], r["batch"]) for r in rows if r["capacity_tier_wins"]] == [(262144, 256)]
    assert all(r["capacity_tier_wins"] is None for r in fd.f2_rows(sets=SET))


def test_f2_lines_equal_the_boundary_tables():
    lines = fd.f2_line_rows(sets=SET, batches=(1, 16, 256))
    value = {(r["scope"], r["batch"], r["kind"]): r["context"] for r in lines}
    (iv,) = [r for r in rc.interval_rows(("Llama-3-8B",)) if (r["weights"], r["batch"]) == ("BF16", 16)]
    assert value[("unrestricted", 16, "C1")] == pytest.approx(iv["C1"], abs=0.5) and value[("unrestricted", 16, "C2")] == pytest.approx(iv["C2"], abs=0.5)
    (row,) = [r for r in rc.decision_rows(rc.interval_rows(("Llama-3-8B",)), ("Llama-3-8B",)) if (r["weights"], r["batch"], r["constraint_set"]) == ("BF16", 16, "HBM3 only")]
    assert value[("unrestricted", 16, "Cstar")] == pytest.approx(row["C_star"], abs=0.5)
    assert value[("published range", 16, "Cstar")] == pytest.approx(row["C_star_in_range"], abs=0.5)
    assert all(r["k"] == pytest.approx(1.2) for r in lines)


# --- F10 ---------------------------------------------------------------------------------------------------------------

MODELS = ("Llama-3-8B", "Llama-3-70B", "DeepSeek-V3")


@pytest.fixture(scope="module")
def tables():
    intervals = rc.interval_rows(MODELS)
    decisions = rc.decision_rows(intervals, MODELS)
    return intervals, decisions, fd.interval_rows_f10(decisions, intervals, MODELS)


def pick(rows, model, interval, ranking="throughput", set_name="up to HBM3E", scope="published range", batch=16):
    (r,) = [r for r in rows if (r["model"], r["interval"], r["ranking"], r["constraint_set"], r["scope"], r["batch"]) == (model, interval, ranking, set_name, scope, batch)]
    return r


def test_f10_intervals_equal_the_boundary_tables(tables):
    intervals, decisions, rows = tables
    assert len(rows) == len(MODELS) * 4 * 3 * 3 * 2 * 3
    d = {(r["model"], r["weights"], r["batch"], r["constraint_set"]): r for r in decisions}
    c = {(r["model"], r["weights"], r["batch"]): r for r in intervals}
    for r in rows:
        t = d[(r["model"], "BF16", r["batch"], r["constraint_set"])]
        assert (r["C1"], r["C2"]) == (c[(r["model"], "BF16", r["batch"])]["C1"], c[(r["model"], "BF16", r["batch"])]["C2"]) == (t["C1"], t["C2"])
        column = fd.CSTAR_COLUMN[r["ranking"]] + ("_in_range" if r["scope"] == "published range" else "")
        assert r["Cstar"] == t[column]
        wall = math.inf if t["C2"] is None else t["C2"]
        if r["interval"] == fd.INTERVALS[0]:
            assert r["lo"] == 1 and (r["hi"] or math.inf) == min(r["Cstar"] or math.inf, wall)
        elif r["interval"] == fd.INTERVALS[1] and r["status"] == "present":
            assert r["lo"] == r["Cstar"] and r["lo"] < r["hi"] <= wall
            assert r["scope"] == "unrestricted" or r["hi"] <= r["C3"]
        elif r["interval"] == fd.INTERVALS[2]:
            assert r["lo"] == t["C2"] and r["hi"] is None


def test_f10_llama3_8b_row_values(tables):
    below, middle, beyond = (pick(tables[2], "Llama-3-8B", i) for i in fd.INTERVALS)
    assert (below["lo"], below["hi"]) == (1, 7778) and (middle["lo"], middle["hi"]) == (7778, 32768) and beyond["lo"] == 83895
    assert (below["tail_lo"], below["tail_hi"]) == (32768, 83895)  # published range: HBM bandwidth again from C3 to C2
    assert (below["first"], below["then"], middle["first"], middle["then"]) == ("HBM bandwidth", "KV compression", "KV compression", "HBM bandwidth")
    assert beyond["kv_regime_exists"] and (beyond["first"], beyond["then"]) == ("KV compression", "capacity tier")


def test_f10_absent_and_empty_intervals(tables):
    rows = tables[2]
    r70 = pick(rows, "Llama-3-70B", fd.INTERVALS[1])  # the wall (9,689) comes before C* (23,368); no KV-traffic-bound regime
    assert (r70["status"], r70["empty_cause"], r70["kv_regime_exists"]) == ("empty", fd.EMPTY_C2, False)
    assert r70["absent_cause"] == rc.ABSENT_CAUSES[0]
    dsv3 = pick(rows, "DeepSeek-V3", fd.INTERVALS[1])  # published range ends at 8K, C* is 403K
    assert (dsv3["status"], dsv3["empty_cause"], dsv3["Cstar"]) == ("empty", fd.EMPTY_C3, None)
    assert pick(rows, "DeepSeek-V3", fd.INTERVALS[1], scope="unrestricted")["status"] == "empty"  # C* (404K) beyond the wall (172K)


def test_f10_energy_ranking_uses_its_own_boundary_and_generation_first(tables):
    r = pick(tables[2], "Llama-3-8B", fd.INTERVALS[0], ranking="energy", scope="unrestricted")
    assert r["hi"] == 2875 and r["first"] == "HBM generation"


def test_f10_shares_count_the_cells_of_the_model_on_each_side():
    def cell(side, regime, agree, family="Phase 2"):
        return {"family": family, "model": "M", "n_chips": "1", "constraint_set": "s", "ranking": "throughput", "scope": "u",
                "side": side, "regime": regime, "agree": agree}

    cells = [cell("below C*", "weight-traffic-bound", "True"), cell("below C*", "KV-traffic-bound", "False"), cell("above C*", "KV-traffic-bound", "True"),
             cell("", "capacity-bound", "True"), cell("", "capacity-bound", "True", "Phase 3"), cell("", "capacity-bound", "", "Phase 3")]
    base = {"model": "M", "chips": 1, "constraint_set": "s", "ranking": "throughput", "scope": "u"}
    rows = [{**base, "interval": i} for i in fd.INTERVALS]
    fd.add_shares(rows, cells)
    assert [(r["followed"], r["tested"], r["cells"]) for r in rows] == [(1, 2, 2), (1, 1, 1), (1, 1, 2)]
    assert rows[0]["share_follow"] == 0.5


def test_f10_worked_label_and_pareto():
    row = {"hbm_generation": "HBM3E", "hbm_stacks": "5", "capacity_tier": "ssd", "capacity_units": "4", "on_chip": "sram", "on_chip_mib": "37.5", "quantized_kv": "True"}
    assert fd.worked_label(row) == "HBM3E x5 + ssd x4, quantized KV"
    assert fd.worked_label({**row, "capacity_tier": "", "on_chip": "edram", "on_chip_mib": "64.0", "quantized_kv": "False"}) == "HBM3E x5 + edram 64 MiB"
    assert fd.pareto([(0.16, 1.003), (0.69, 1.77), (0.77, 1.50), (0.99, 197.0), (1.0, 49.0)]) == [True, False, True, False, True]


# --- F11 ---------------------------------------------------------------------------------------------------------------


def test_f11_rows_equal_the_data_file_and_the_csv_written(tmp_path):
    import csv

    with fd.F11_DATA.open(newline="") as f:
        data = list(csv.DictReader(f))
    (path,) = fd.build("F11", tmp_path)
    with path.open(newline="") as f:
        written = list(csv.DictReader(f))
    assert len(written) == len(data) == 381
    for a, b in zip(data, written):
        assert all(a[k] == b[k] or float(a[k]) == float(b[k]) for k in a)  # every column of the data file, unchanged
    rows = fd.f11_rows()
    assert sum(r["plotted"] for r in rows) == 73
    assert {r["engine_group"] for r in rows} == {fd.F11_PRODUCTION, fd.F11_EAGER}
    assert all(r["eta"] == pytest.approx(r["predicted_step_ms"] / r["measured_step_ms"], abs=6e-4) for r in rows)


def test_f2_traffic_rows_are_the_decision_boundary_and_the_crossing_batches():
    rows = fd.f2_traffic_rows()
    n = fd.weight_chip_count(ZOO[fd.F2_MODEL])
    cstar = {r["batch"]: r["context"] for r in rows if r["kind"] == "Cstar"}
    assert cstar[64] == rc.decision_context("throughput", fd.F2_MODEL, 64, n, fd.F2_TRAFFIC_SET, 2.0, True)
    assert cstar[1] is None and max(cstar) == fd.F2_TRAFFIC_MAX_BATCH  # published range: no crossing at batch 1
    crossing = {r["trace"]: r["batch"] for r in rows if r["kind"] == "crossing"}
    assert crossing == {"azure-conversation": 158, "azure-code": 81, "mooncake-conversation": 9}
    for trace, b in crossing.items():  # the line is orange (H) below B* and violet (K) from B* until the wall
        line = [r for r in rows if r["kind"] == "traffic" and r["trace"] == trace]
        assert all(r["class"] == "H" for r in line if r["batch"] < b) and next(r for r in line if r["batch"] == b)["class"] == "K"
        assert all(r["cstar"] <= r["context"] for r in line if r["class"] == "K")
