"""Worked configuration (`kvroofline.dse.worked_config`; Phase 5 plan, Sections 2.5 and 8): small slices of the Phase 3 grid."""

import math
from dataclasses import replace

import pytest

from kvroofline.cost.hbm import BASELINE_HBM
from kvroofline.dse import phase3 as p3
from kvroofline.dse import regime_config as rc
from kvroofline.dse import worked_config as wc
from kvroofline.dse.maps import Selection
from kvroofline.dse.phase2 import CONSTRAINT_SETS, weight_chip_count
from kvroofline.dse.select import edp, rank_key
from kvroofline.memory import three_tier as tt
from kvroofline.memory.hardware import BASELINE
from kvroofline.workload.analytical_decode import decode_step
from kvroofline.workload.kv_formats import BF16
from kvroofline.workload.model_zoo import ZOO

SMALL = replace(p3.Phase3Grid(), contexts=(4096, 32768, 131072), batches=(16, 256))  # Llama-3-8B: all three regimes at batch 16
DEEP = replace(p3.Phase3Grid(), contexts=(16384,), batches=(16, 256))  # DeepSeek-V3 on one and eight chips: capacity tiers
SLICES = (("Llama-3-8B", SMALL), ("DeepSeek-V3", DEEP))
BASE_CONFIG = wc.Config("sram", 37.5, "HBM3", 5, "", 0, False)


@pytest.fixture(scope="module")
def space():
    return wc.build_space(SMALL)


@pytest.fixture(scope="module")
def datas(space):
    return [d for name, grid in SLICES for d in wc.collect((name,), grid)[1]]


@pytest.fixture(scope="module")
def res(datas, space):
    return wc.solve(datas, space, SMALL)


@pytest.fixture(scope="module")
def maps():
    return {name: p3.run_maps((name,), wc.SELECTIONS, grid, log=lambda *_: None)[name] for name, grid in SLICES}


def _metric(row, ranking):
    return row["throughput"] if ranking == "throughput" else row["energy_per_token_mj"] if ranking == "energy" else edp(row)


def test_best_over_configurations_equals_the_combined_design_of_the_map(res, datas, maps):
    checked = empty = 0
    for (set_name, s), items in res.items.items():
        sel = wc.SELECTIONS[s]
        for it in items:
            d = it.data
            cell = maps[d.model].maps[(set_name, d.n_chips, "all")][sel].cells[(d.model, d.context, d.batch)]
            if cell.combined is None:
                assert it.best is None
                empty += 1
                continue
            assert it.best == pytest.approx(_metric(cell.combined, sel.ranking), rel=1e-9)
            assert min(it.loss) >= 1 - 1e-9 and min(it.loss) == pytest.approx(1.0, abs=1e-9)
            checked += 1
    assert checked >= 6 * 3 * len(datas) - empty and empty < checked


def test_baseline_design_gives_the_losses_of_the_map_ratios_to_the_baseline(res, datas, maps, space):
    """The baseline configuration also allows sparse reads of BF16 KV and the hot-KV placement, so its loss can be below the map's ratio;
    restricted to the baseline design (the row without an intervention) it equals it."""
    bi = space.index[(*BASE_CONFIG[:6], False)]
    strict = {d.key: wc.workload_data(d.model, d.context, d.batch, d.n_chips, SMALL, space, row_filter=lambda r: r["interventions"] == "none")
              for d in datas if d.model == "Llama-3-8B" and d.batch == 16}
    gaps = []
    for (set_name, s), items in res.items.items():
        sel = wc.SELECTIONS[s]
        for it in items:
            d = it.data
            if d.key not in strict or it.best is None:
                continue
            cell = maps[d.model].maps[(set_name, d.n_chips, "all")][sel].cells[(d.model, d.context, d.batch)]
            ratio = cell.ratio(cell.combined)
            m = strict[d.key].metric[s][bi]
            if ratio is None:  # the baseline does not fit
                assert m != m
                continue
            loss = it.best / m if sel.ranking == "throughput" else m / it.best
            assert loss == pytest.approx(ratio if sel.ranking == "throughput" else 1 / ratio, rel=1e-9)  # speedup; energy and EDP ratios are below 1
            # with the choices of the configuration the baseline is at least as good
            assert it.loss[bi] <= loss * (1 + 1e-9)
            gaps.append(loss / it.loss[bi])
    assert len(gaps) >= 18 and max(gaps) >= 1.0


def test_shared_configuration_is_at_least_as_lossy_as_the_own_choices_up_to_the_near_tie_margin(res):
    """The own choice has the lowest worst loss only within the 2% margin, so the shared worst loss on a model can be below it by up to that margin."""
    assert res.models_rows and res.regimes_rows
    ratios = [r["added_worst_ratio"] for r in (*res.models_rows, *res.regimes_rows) if r["added_worst_ratio"] is not None]
    assert len(ratios) > 20 and min(ratios) >= 1 / (1 + wc.TOL) - 1e-9
    for r in (*res.models_rows, *res.regimes_rows):
        if r["added_worst"] is not None:
            assert r["added_worst"] == pytest.approx(r["worst_loss"] - r["own_worst_loss"], abs=1e-12)


def test_shared_across_models_uses_the_weight_chip_count_only(res, datas):
    units = {("Llama-3-8B", 1), ("DeepSeek-V3", weight_chip_count(ZOO["DeepSeek-V3"]))}
    assert units == {("Llama-3-8B", 1), ("DeepSeek-V3", 8)}
    for (set_name, s, regime), ch in res.shared_models.items():
        items = [it for it in res.items[(set_name, s)] if it.best is not None and it.regime == regime and (it.data.model, it.data.n_chips) in units]
        assert ch.counted == len(items)
    assert any(r["model"] == "DeepSeek-V3" and r["n_chips"] == 8 for r in res.models_rows)
    assert not any(r["model"] == "DeepSeek-V3" and r["n_chips"] == 1 for r in res.models_rows)


def _matching(rows, cfg: wc.Config, space, s):
    """Independent re-selection: the rows of the sweep that belong to the configuration, best by rank_key."""
    ranking = wc.SELECTIONS[s].ranking
    rng = wc.SELECTIONS[s].published_range
    out = []
    for r in rows:
        base = (r["on_chip"], r["sram_mib"], r["hbm_generation"], r["hbm_stacks"], r["capacity_tier"], r["capacity_units"])
        fmt_q = r["kv_format"] != "BF16"
        if not r["feasible"] or (fmt_q and not cfg.quantized) or (rng and r["published_range"] not in ("uncompressed", "within")):
            continue
        if base == cfg[:6]:
            out.append(r)
        elif cfg.capacity_key and base == (*cfg[:4], "", 0) and base[0] == "sram":
            out.append({**r, "energy_per_token_mj": r["energy_per_token_mj"] + wc.capacity_static_mj({**r, "energy_per_token_mj": 0.0}, space.static_w[(cfg.capacity_key, cfg.capacity_units)])})
    return max(out, key=lambda r: rank_key(r, ranking)) if out else None


def test_chosen_configuration_metric_equals_the_matching_row_of_the_sweep(res, datas, space):
    keys = [("Llama-3-8B", 1, 32768, 16), ("DeepSeek-V3", 8, 16384, 256)]
    seen_capacity = False
    for model, n, context, batch in keys:
        rows = p3.sweep_workload3(ZOO[model], context, batch, SMALL, n)
        for set_name in CONSTRAINT_SETS:
            for s, sel in enumerate(wc.SELECTIONS):
                items = {it.data.key: it for it in res.items[(set_name, s)]}
                it = items[(model, n, context, batch)]
                if it.best is None:
                    continue
                chosen = {res.own[(model, n, set_name, s, it.regime)].config, res.shared_regimes[(model, n, set_name, s)].config}
                for c in chosen:
                    row = _matching(rows, space.configs[c], space, s)
                    seen_capacity |= bool(space.configs[c].capacity_key)
                    assert row is not None
                    assert it.data.metric[s][c] == pytest.approx(_metric(row, sel.ranking), rel=1e-12)
                    assert it.data.energy[s][c] == pytest.approx(row["energy_per_token_mj"], rel=1e-12)
    assert seen_capacity  # the capacity-bound DeepSeek-V3 workloads choose a capacity tier


def test_capacity_tier_static_energy_equals_the_tier_term_of_the_energy_model(space):
    model, context, batch = ZOO["Llama-3-8B"], 4096, 16
    plain, offload = p3._options(SMALL, 1, BASELINE.peak_flops)
    step = decode_step(model, context, batch, BF16, None, 2.0, None, SMALL.output_tokens, SMALL.page_tokens)
    base_opt = next(o for o in plain if o.on_chip_key == "sram" and o.on_chip_mib == 37.5 and o.hbm == BASELINE_HBM and o.placement == tt.BASELINE)
    d0 = tt.Design("d", base_opt.main, BASELINE.peak_flops, base_opt.on_chip, None, BASELINE.efficiency, 1)
    r0 = tt.evaluate_three_tier(step, d0, tt.BASELINE, moe=None, writes=True)
    row0 = p3._row(model, context, batch, BF16, None, "uncompressed", base_opt, r0, d0, SMALL)
    checked = set()
    for key, units in p3.CAPACITY_OPTIONS:
        opt = next(o for o in offload if (o.capacity_key, o.capacity_units, o.hbm) == (key, units, BASELINE_HBM) and o.placement == tt.COLD_KV) \
            if not (key in p3.ON_PACKAGE and BASELINE_HBM.stacks + units > 6) else None
        if opt is None:
            continue
        assert not opt.capacity.refresh_only
        d = tt.Design("d", opt.main, BASELINE.peak_flops, opt.on_chip, opt.capacity, BASELINE.efficiency, 1)
        r = tt.evaluate_three_tier(step, d, tt.BASELINE, moe=None, writes=True)
        assert r.t_summed == r0.t_summed and r.tiers[2].stored_bytes == 0 and r.tiers[2].time == 0.0
        e = tt.three_tier_energy(r, d)
        assert all(ld.tier != 2 for ld in r.loads)
        row = p3._row(model, context, batch, BF16, None, "uncompressed", replace(base_opt, capacity_key=key, capacity_units=units, capacity=opt.capacity), r, d, SMALL)
        tier_term = e.static[2] / step.tokens * 1e3
        assert tier_term == pytest.approx(space.static_w[(key, units)] * r.t_summed / step.tokens * 1e3, rel=1e-12)
        assert wc.capacity_static_mj(row0, space.static_w[(key, units)]) == pytest.approx(row["energy_per_token_mj"], rel=1e-12)
        assert row["throughput"] == row0["throughput"]
        checked.add(key)
    assert checked == {"lpddr5x", "cxl-ddr5", "hbf", "ssd"}


def test_static_term_of_an_offload_row_splits_into_the_three_tiers():
    rows = p3.sweep_workload3(ZOO["DeepSeek-V3"], 16384, 256, DEEP, 1)
    row = next(r for r in rows if r["capacity_tier"] == "lpddr5x" and r["capacity_units"] == 8 and r["hbm_generation"] == "HBM3" and r["hbm_stacks"] == 5)
    t0, t1 = p3._on_chip(DEEP, "sram", 37.5), p3._main(DEEP, BASELINE_HBM)
    t2 = p3._capacity(DEEP, "lpddr5x", 8)
    tokens = row["throughput"] * row["t_summed_ms"] * 1e-3
    expected = (t0.static_w + t1.static_w + t2.static_w) * row["n_chips"] * row["t_summed_ms"] * 1e-3 / tokens * 1e3
    assert row["e_static_mj"] == pytest.approx(expected, rel=1e-9)


def test_tie_breaks_choose_the_smallest_area_among_configurations_within_the_near_tie_margin(res, space):
    """Independent restatement of the stages: most capacity-bound workloads fit, then worst loss, median loss and geometric-mean energy
    each within 2% of the lowest left; no configuration of the last stage has a smaller area than the chosen one."""
    assert wc.TOL == rc.NEAR_TIE == 0.02
    cons = wc.constraint_objects()
    onchip = {}
    for (model, n, set_name, s, regime), ch in res.own.items():
        if ch is None:
            continue
        items = [it for it in res.items[(set_name, s)] if it.best is not None and (it.data.model, it.data.n_chips, it.regime) == (model, n, regime)]
        stats = {}
        for c in space.eligible(cons[set_name]):
            losses = [it.loss[c] for it in items]
            if any(x == math.inf and it.regime != wc.CAPACITY for x, it in zip(losses, items)) or all(x == math.inf for x in losses):
                continue
            fin = [(x, it) for x, it in zip(losses, items) if x < math.inf]
            stats[c] = (len(fin), max(x for x, _ in fin), sorted(x for x, _ in fin)[(len(fin) - 1) // 2] if len(fin) % 2 else None,
                        math.exp(sum(math.log(it.data.energy[s][c]) for _, it in fin) / len(fin)), fin)
        top = max(v[0] for v in stats.values())
        cands = [c for c, v in stats.items() if v[0] == top]
        for k in (1, 2, 3):  # worst loss, median loss, geometric-mean energy
            val = {c: (stats[c][1] if k == 1 else wc.statistics.median(x for x, _ in stats[c][4]) if k == 2 else stats[c][3]) for c in cands}
            low = min(val.values())
            cands = [c for c in cands if val[c] <= low * (1 + 0.02)]
        assert ch.config in cands
        assert space.area[ch.config] <= min(space.area[c] for c in cands) + 1e-9
        if set_name == "up to HBM4" and wc.SELECTIONS[s].ranking == "throughput" and not wc.SELECTIONS[s].published_range:
            onchip[(model, regime)] = (space.configs[ch.config].on_chip, space.configs[ch.config].on_chip_mib)
    assert onchip


def test_listed_workloads_are_not_counted(res):
    for key, items in res.items.items():
        listed = {it.data.key for it in items if it.best is None}
        counted = {it.data.key for it in items if it.best is not None}
        assert not listed & counted
    assert len(res.listed) == sum(it.best is None for items in res.items.values() for it in items)


def test_regime_of_the_direction_check_equals_workload_regime_on_the_slice(datas):
    assert [d.key for d in datas if d.regime != d.regime_closed] == []
    assert {d.regime for d in datas if d.model == "Llama-3-8B"} == set(rc.REGIMES)


def _frontier(res, group, set_name, s, model=None, n=None):
    return [r for r in res.frontier if (r["group"], r["constraint_set"], r["scope"], r["ranking"]) == (group, set_name, wc._scope(s), wc.SELECTIONS[s].ranking)
            and (model is None or (r["model"], r["n_chips"]) == (model, n))]


def test_capacity_frontier_row_of_the_fit_first_option_is_the_fit_first_choice_and_no_row_fits_more(res, space):
    groups = 0
    for (group, model, n, set_name, s), choices in res.frontier_choice.items():
        first = res.own[(model, n, set_name, s, wc.CAPACITY)] if group == "per model" else res.shared_models[(set_name, s, wc.CAPACITY)]
        cfg = space.configs[first.config]
        assert choices[(cfg.capacity_key, cfg.capacity_units)].config == first.config
        assert all(ch is None or ch.fit <= first.fit for ch in choices.values())
        rows = _frontier(res, group, set_name, s, *(() if model == "(all models)" else (model, n)))
        assert [r["fit_first"] for r in rows].count(True) == 1
        assert max(r["fit"] for r in rows) == first.fit
        groups += 1
    assert groups >= 3 * 6 * 2


def test_capacity_frontier_none_row_fits_the_workloads_that_fit_without_a_capacity_tier(res, space):
    cons = wc.constraint_objects()
    checked = 0
    for (group, model, n, set_name, s), choices in res.frontier_choice.items():
        if group != "per model":
            continue
        elig = [c for c in space.eligible(cons[set_name]) if not space.configs[c].capacity_key]
        items = [it for it in res.items[(set_name, s)] if it.best is not None and (it.data.model, it.data.n_chips, it.regime) == (model, n, wc.CAPACITY)]
        expected = sum(any(it.loss[c] < math.inf for c in elig) for it in items)
        (row,) = [r for r in _frontier(res, group, set_name, s, model, n) if r["capacity_option"] == "none"]
        assert row["fit"] == expected and row["counted"] == len(items)
        assert row["not_fit"].count(";") + bool(row["not_fit"]) == len(items) - expected
        checked += 1
    assert checked >= 6
