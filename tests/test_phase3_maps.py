"""Phase 3 step 6: three-tier sweep and regime maps (`kvroofline.dse.phase3`)."""

from dataclasses import replace

import pytest

from kvroofline.cost.hbm import BASELINE_HBM
from kvroofline.dse import phase2 as p2
from kvroofline.dse import phase3 as p3
from kvroofline.dse.maps import Constraints, Selection
from kvroofline.memory import three_tier as tt
from kvroofline.memory.hardware import BASELINE
from kvroofline.workload.model_zoo import ZOO

SMALL = replace(p3.Phase3Grid(), on_chip_mib=(256.0, 4096.0), kv_formats=p3.Phase3Grid().kv_formats[::2])


def test_legacy_driver_reproduces_the_phase2_maps():
    """With the Phase 2 accounting, designs and classes, every cell equals the Phase 2 map's (the full check is
    `python -m kvroofline.dse.verify_phase3`)."""
    sels = (Selection("throughput"), Selection("energy", True))
    grid = replace(p3.Phase3Grid(legacy=True), contexts=(8192, 262144), batches=(1, 256))
    new = p3.run_maps(("Llama-3-8B",), sels, grid, log=lambda *_: None)["Llama-3-8B"].maps
    old = p2.model_maps(ZOO["Llama-3-8B"], sels, replace(p2.PHASE2_GRID, contexts=(8192, 262144), batches=(1, 256)))
    for (set_name, chips), by_sel in old.items():
        for s, m in by_sel.items():
            for k, c in m.cells.items():
                d = new[(set_name, chips, "all")][s].cells[k]
                assert (c.label(), c.binding, c.reason) == (d.label(), d.binding, d.reason)
                if c.design is not None:
                    assert d.design["throughput"] == pytest.approx(c.design["throughput"], rel=1e-12)
                    assert d.design["energy_per_token_mj"] == pytest.approx(c.design["energy_per_token_mj"], rel=1e-12)


def test_baseline_row_is_the_baseline_chip_with_real_tiers():
    m = ZOO["Llama-3-8B"]
    base = p3.baseline_row(m, 32768, 16, p3.Phase3Grid())
    step = p3.decode_step(m, 32768, 16, output_tokens=1024, page_tokens=16)
    d = tt.Design("b", tt.main_tier(BASELINE_HBM), BASELINE.peak_flops,
                  tt.on_chip_tier("sram", capacity=BASELINE.sram_capacity), None, BASELINE.efficiency)
    r = tt.evaluate_three_tier(step, d)
    assert base["interventions"] == "none" and base["feasible"]
    assert base["throughput"] == pytest.approx(r.throughput, rel=1e-12)
    assert base["energy_per_token_mj"] == pytest.approx(tt.three_tier_energy(r, d).per_token * 1e3, rel=1e-12)


def test_rows_classes_and_area():
    rows = p3.sweep_workload3(ZOO["Qwen3-30B-A3B"], 262144, 64, SMALL)
    by = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]  # noqa: E731
    base_hbm = dict(hbm_generation="HBM3", hbm_stacks=5, kv_format="BF16", sparsity_budget=0)
    igzo = by(on_chip="edram-os", sram_mib=4096.0, placement="baseline", **base_hbm)[0]
    assert igzo["interventions"] == "onchip"
    assert igzo["area_charged_mm2"] == pytest.approx(tt.on_chip_tier("edram-os", capacity=4096 * 2**20).area_mm2)
    sram = by(on_chip="sram", sram_mib=256.0, placement="baseline", **base_hbm)[0]
    assert sram["interventions"] == "sram"
    assert by(on_chip="sram", sram_mib=256.0, placement="hot_kv", hbm_generation="HBM3", hbm_stacks=5, sparsity_budget=2048)[0]["interventions"].split("+")[-1] == "onchip"
    assert not by(placement="hot_kv", sparsity_budget=0)  # identical to the uniform placement with dense reads
    # the workload does not fit the main tier: offloading designs exist, and high-bandwidth flash takes HBM sites
    flash = by(capacity_tier="hbf", capacity_units=2, hbm_generation="HBM4", hbm_stacks=4)
    assert flash and all(r["stacks_used"] == 6 and r["interventions"].endswith("capacity") for r in flash)
    assert all(r["area_charged_mm2"] >= 16.2 for r in flash)  # one site above the baseline's five
    assert not by(capacity_tier="hbf", capacity_units=2, hbm_stacks=6)  # 8 sites: never allowed


def test_offloading_designs_only_where_the_main_tier_is_full():
    rows = p3.sweep_workload3(ZOO["Llama-3-8B"], 8192, 1, SMALL)
    assert rows and not any(r["capacity_tier"] for r in rows)


def test_capacity_tier_fits_workloads_beyond_the_wall():
    sels = (Selection("throughput"),)
    grid = replace(SMALL, contexts=(262144,), batches=(64,))
    mm = p3.run_maps(("Qwen3-30B-A3B",), sels, grid, sets={"up to HBM4": p2.CONSTRAINT_SETS["up to HBM4"]}, log=lambda *_: None)
    maps = mm["Qwen3-30B-A3B"].maps
    cell = maps[("up to HBM4", 1, "all")][sels[0]].cell("Qwen3-30B-A3B", 262144, 64)
    phase2_classes = maps[("up to HBM4", 1, "phase2")][sels[0]].cell("Qwen3-30B-A3B", 262144, 64)
    assert phase2_classes.reason == "does not fit"
    assert cell.needed_to_fit and cell.winner == "capacity" and cell.design["capacity_tier"]
    row = p3.summary_row("Qwen3-30B-A3B", "up to HBM4", maps[("up to HBM4", 1, "all")][sels[0]], maps[("up to HBM4", 1, "phase2")][sels[0]])
    assert row["fit_by_capacity_tier"] == 1 and row["fit_best_uses_capacity"] == 1 and row["newly_fit"] == 1


def test_selector_matches_the_reference_selection():
    from kvroofline.dse.select import best_under_budget, rank_key

    m = ZOO["Llama-3-8B"]
    rows = p3.sweep_workload3(m, 65536, 16, SMALL)
    w = p3._Workload3(m, 65536, 16, Constraints(), SMALL, p3.CLASSES3, p3._Table(rows), p3.baseline_row(m, 65536, 16, SMALL))
    allowed = [r for r in rows if not r["downgrade"] or r["hbm_bw_tbs"] < BASELINE.hbm_bandwidth / 1e12]
    for s in (Selection("throughput"), Selection("energy"), Selection("edp", True)):
        got = w.pick(Constraints(), s)
        ref = {k: best_under_budget(allowed, 100.0, (k,), False, s.ranking, s.published_range) for k in p3.CLASSES3}
        singles = {k: r for k, r in ref.items() if r is not None}
        win = max(singles, key=lambda k: rank_key(singles[k], s.ranking))
        assert got[1] is singles[win]
        assert got[2] is best_under_budget(allowed, 100.0, p3.CLASSES3, False, s.ranking, s.published_range)


def test_grid_rejects_unknown_bound():
    with pytest.raises(ValueError):
        p3.Phase3Grid(bound="overlapped")


def test_sensitivity_cases_are_defined():
    from kvroofline.dse import phase3_sensitivity as ps

    for case in ps.CASES:
        st = ps.case_settings(case)
        assert st["models"] and st["selections"]
    assert ps.case_settings("eta-1")["grid"].row_locality is False
    assert all(c == "low" for _, c in ps.case_settings("capacity-low")["grid"].corners)
    assert ps.case_settings("attention-a2")["models"] == ("Llama-3-8B", "Llama-3-70B")
    assert ps.case_settings("target-10")["selections"][0].speed_target == 10
    with pytest.raises(ValueError):
        ps.case_settings("unknown")


def test_sensitivity_aggregate_counts_the_cells():
    from kvroofline.dse import phase3_sensitivity as ps

    grid = replace(SMALL, contexts=(262144,), batches=(64,))
    res = p3.run_maps(("Qwen3-30B-A3B",), (Selection("throughput"),), grid, log=lambda *_: None)
    row, rows = ps.aggregate("x", res)
    assert row["t2_fit_cells"] == 3 and row["t2_newly_fit"] == 3  # one cell in each of the three constraint sets
    assert len(rows) == 3 and all(r["case"] == "x" for r in rows)
