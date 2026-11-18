"""The counts quoted in results.md, Section 4.8, computed from the regime maps.

Run from the repository root (about two minutes):

    python -m kvroofline.dse.maps --summary

Four constraint sets (HBM3 only, up to HBM3E, up to HBM4 on one chip, and up to HBM3E on two chips; area budget 100 mm²,
six stacks, baseline peak compute) are mapped with every ranking, with and without the published accuracy range, and
the set up to HBM4 also under power caps of 700, 500, 300 and 200 W per chip, area budgets of 50, 200 and 400 mm² and SRAM
bandwidths of 3.8, 8 and 16 TB/s. Contested cells are those in which the baseline fits, so that KV compression is not
forced by capacity. The throughput ranking is used unless stated.
"""

import statistics
from collections import Counter

from kvroofline.dse.grid import EXTENDED_GRID, SweepGrid
from kvroofline.dse.maps import Constraints, RegimeMap, Selection, regime_map, regime_maps
from kvroofline.dse.select import RANKINGS
from kvroofline.memory.hardware import BASELINE

CONSTRAINT_SETS = {
    "HBM3 only": Constraints(hbm_generations=("HBM3",)),
    "up to HBM3E": Constraints(hbm_generations=("HBM3", "HBM3E")),
    "up to HBM4": Constraints(),
    "up to HBM3E, 2 chips": Constraints(hbm_generations=("HBM3", "HBM3E"), n_chips=2),
}
POWER_CAPS_W = (700.0, 500.0, 300.0, 200.0)
AREA_BUDGETS_MM2 = (50.0, 200.0, 400.0)  # against the 100 mm² of the constraint sets
SRAM_BANDWIDTHS = (3.8e12, 8e12, 16e12)  # against the 5.5 TB/s of the maps
POWER_LIMIT_W = 700.0  # the compute energy per FLOP (0.71 pJ at 989 TFLOP/s) implies about 702 W
CONTEXT_END_OF_RANGE = 32768  # published methods cover contexts up to here
RANGES = {"unrestricted": False, "published range": True}


def _design_key(d: dict | None) -> tuple | None:
    return None if d is None else (d["kv_format"], d["sparsity_budget"], d["sram_mib"], d["hbm_generation"], d["hbm_stacks"])


def _name(key: tuple) -> str:
    model, context, batch = key
    return f"{model.split('-')[-1]} {context // 1024}K B={batch}"


def _with_design(m: RegimeMap) -> dict:
    return {k: c for k, c in m.cells.items() if c.design}


def _fmt(counter: Counter) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(counter.items(), key=lambda kv: str(kv[0]))) or "none"


def _stats(values: list[float]) -> str:
    return f"n {len(values)}, median {statistics.median(values):.3f}, min {min(values):.3f}, max {max(values):.3f}" if values else "n 0"


def _build_maps(grid: SweepGrid) -> dict:
    """(constraint set, ranking, published range) -> RegimeMap, and the maps of the sections 5 and 9 under ("cap", W), ("area", mm²) and ("sram", B/s)."""
    selections = tuple(Selection(r, p) for r in RANKINGS for p in RANGES.values())
    maps = {}
    for name, constraints in CONSTRAINT_SETS.items():
        for s, m in regime_maps(selections, constraints, grid).items():
            maps[(name, s.ranking, s.published_range)] = m
    for cap in POWER_CAPS_W:
        maps[("cap", cap)] = regime_map(Constraints(power_cap_w=cap), grid=grid)
    for area in AREA_BUDGETS_MM2:
        maps[("area", area)] = regime_map(Constraints(area_budget_mm2=area), grid=grid)
    for bandwidth in SRAM_BANDWIDTHS:
        maps[("sram", bandwidth)] = regime_map(grid=grid, sram_bandwidth=bandwidth)
    return maps


def _class_counts(maps: dict) -> None:
    print("\n== 1. Winning class (throughput ranking): all cells, and contested cells (baseline fits) ==")
    for name in CONSTRAINT_SETS:
        for label, rng in RANGES.items():
            m = maps[(name, "throughput", rng)]
            cells = _with_design(m)
            forced = [c for c in cells.values() if c.needed_to_fit]
            contested = [c for c in cells.values() if not c.needed_to_fit]
            empty = Counter(c.reason.split(":")[0] for c in m.cells.values() if not c.design)
            print(
                f"  {name}, {label}: cells with a design {len(cells)} ({_fmt(Counter(c.winner for c in cells.values()))}); "
                f"forced by capacity {len(forced)}; contested {len(contested)} ({_fmt(Counter(c.winner for c in contested))}); "
                f"empty: {_fmt(empty)}; below baseline {sum(c.below_baseline for c in cells.values())}"
            )
            gains = [c.speedup for c in contested if c.winner == "kv"]
            print(f"    speedup of KV compression where it wins a contested cell: {_stats(gains)}")


def _binding(maps: dict) -> None:
    print("\n== 2. Binding limit (throughput ranking) ==")
    for name in CONSTRAINT_SETS:
        for label, rng in RANGES.items():
            m = maps[(name, "throughput", rng)]
            print(f"  {name}, {label}: {_fmt(Counter(c.binding for c in _with_design(m).values()))}")


def _combined(maps: dict) -> None:
    print("\n== 3. Best combined design against the class winner (throughput ranking) ==")
    for name in CONSTRAINT_SETS:
        for label, rng in RANGES.items():
            cells = [c for c in _with_design(maps[(name, "throughput", rng)]).values() if not c.needed_to_fit]
            better = [c for c in cells if c.combined_gain]
            ratios = [c.combined["throughput"] / c.design["throughput"] for c in better]
            print(
                f"  {name}, {label}: contested cells {len(cells)}; the combined design is faster than the winner in {len(better)}; "
                f"combined / winner throughput {_stats(ratios)}; combined speedup over the baseline {_stats([c.ratio(c.combined) for c in cells])}"
            )
            winners = [c.speedup for c in cells if c.winner in ("hbm", "kv")]
            print(f"    speedup of the class winner in contested cells: {_stats(winners)}; interventions of the combined designs: {_fmt(Counter(c.combined['interventions'] for c in cells))}")


def _changes_between_sets(maps: dict) -> None:
    print("\n== 4. Changes between constraint sets, one chip (throughput ranking) ==")
    for older, newer in (("HBM3 only", "up to HBM3E"), ("up to HBM3E", "up to HBM4")):
        for label, rng in RANGES.items():
            a, b = _with_design(maps[(older, "throughput", rng)]), _with_design(maps[(newer, "throughput", rng)])
            both = a.keys() & b.keys()
            moved = Counter((a[k].winner, b[k].winner) for k in both if a[k].winner != b[k].winner)
            different = sum(_design_key(a[k].design) != _design_key(b[k].design) for k in both)
            print(f"  {older} to {newer}, {label}: cells with a design in both {len(both)}; class changes {sum(moved.values())} ({_fmt(moved)}); design changes {different}")


def _power(maps: dict) -> None:
    print("\n== 5. Power per chip (W) ==")
    pooled = []
    for name in CONSTRAINT_SETS:
        for label, rng in RANGES.items():
            cells = list(_with_design(maps[(name, "throughput", rng)]).values())
            winners = [c.design["power_w"] / c.design["n_chips"] for c in cells]
            combined = [c.combined["power_w"] / c.combined["n_chips"] for c in cells]
            pooled += winners
            print(
                f"  {name}, {label}: winners {len(winners)}, max {max(winners):.0f}, median {statistics.median(winners):.0f}, above {POWER_LIMIT_W:g} W: {sum(w > POWER_LIMIT_W for w in winners)}; "
                f"combined designs max {max(combined):.0f}, above {POWER_LIMIT_W:g} W: {sum(w > POWER_LIMIT_W for w in combined)}"
            )
    print(f"  winners pooled over the eight maps: {len(pooled)}, max {max(pooled):.0f} W, above {POWER_LIMIT_W:g} W: {sum(w > POWER_LIMIT_W for w in pooled)}")
    free = _with_design(maps[("up to HBM4", "throughput", False)])
    for cap in POWER_CAPS_W:
        m = maps[("cap", cap)]
        cells = _with_design(m)
        same = [k for k, c in free.items() if _design_key(c.design) == _design_key(m.cells[k].design) and c.binding == m.cells[k].binding]
        same_combined = [k for k, c in free.items() if _design_key(c.combined) == _design_key(m.cells[k].combined)]
        same_speed = [
            k for k, c in free.items()
            if (c.winner, c.binding) == (m.cells[k].winner, m.cells[k].binding) and abs(m.cells[k].design["throughput"] / c.design["throughput"] - 1) < 1e-3
        ]
        print(
            f"  cap {cap:g} W, up to HBM4, unrestricted: cells with a design {len(cells)}; binding limit: {_fmt(Counter(c.binding for c in cells.values()))}; "
            f"empty: {_fmt(Counter(c.reason for c in m.cells.values() if not c.design))}; below baseline {sum(c.below_baseline for c in cells.values())}; "
            f"winner design and binding limit as without a cap in {len(same)} of {len(free)} cells, winning class, binding limit and throughput within 0.1% in {len(same_speed)}, combined design in {len(same_combined)}"
        )
        below = [(k, c) for k, c in sorted(cells.items()) if c.below_baseline]
        by_bandwidth = sum(c.design["hbm_bw_tbs"] < BASELINE.hbm_bandwidth / 1e12 for _, c in below)
        print(f"    below baseline: {len(below)} cells, of which with less HBM bandwidth {by_bandwidth} and with only the 32 MiB SRAM {len(below) - by_bandwidth}")
        for k, c in below:
            d = c.design
            if d["hbm_bw_tbs"] < BASELINE.hbm_bandwidth / 1e12 or d["kv_format"] != "BF16":
                print(
                    f"      {_name(k)}: {c.label()}; {d['kv_format']}, sparse budget {d['sparsity_budget']}, {d['sram_mib']:g} MiB SRAM, {d['hbm_generation']} x{d['hbm_stacks']}; "
                    f"{d['power_w'] / d['n_chips']:.0f} W per chip, {d['throughput']:.0f} tokens/s; baseline {c.baseline['throughput']:.0f} tokens/s at {c.baseline['power_w'] / c.baseline['n_chips']:.0f} W"
                )


def _rankings(maps: dict) -> None:
    print("\n== 6. Other rankings against the throughput ranking (winning class) ==")
    for name in CONSTRAINT_SETS:
        for label, rng in RANGES.items():
            base = _with_design(maps[(name, "throughput", rng)])
            for ranking in ("energy", "edp"):
                other = _with_design(maps[(name, ranking, rng)])
                moved = Counter((base[k].winner, other[k].winner) for k in base.keys() & other.keys() if base[k].winner != other[k].winner)
                print(f"  {name}, {label}, {ranking}: cells with a design in both {len(base.keys() & other.keys())}; class changes {sum(moved.values())} ({_fmt(moved)})")
    energy = _with_design(maps[("up to HBM4", "energy", False)])
    print(f"  up to HBM4, energy ranking, unrestricted: HBM configuration of the winners: {_fmt(Counter(c.design['hbm_generation'] + ' x' + str(c.design['hbm_stacks']) for c in energy.values()))}")
    print(f"  up to HBM4, energy ranking, binding limit: {_fmt(Counter(c.binding for c in energy.values()))}")
    edp_map = _with_design(maps[("up to HBM4", "edp", False)])
    print(f"  up to HBM4, EDP ranking, binding limit: {_fmt(Counter(c.binding for c in edp_map.values()))}")


def _published_range(maps: dict) -> None:
    print("\n== 7. Published accuracy range (throughput ranking) ==")
    for name in CONSTRAINT_SETS:
        free, within = maps[(name, "throughput", False)], maps[(name, "throughput", True)]
        a, b = _with_design(free), _with_design(within)
        both = sorted(a.keys() & b.keys())
        none = [k for k, c in within.cells.items() if c.reason == "none within range"]
        evidence = sum(c.binding == "accuracy evidence" for c in b.values())
        differ_class = sum(a[k].winner != b[k].winner for k in both)
        differ_design = sum(_design_key(a[k].design) != _design_key(b[k].design) for k in both)
        low = [b[k].design["throughput"] / a[k].design["throughput"] for k in both if k[1] <= CONTEXT_END_OF_RANGE]
        high = [b[k].design["throughput"] / a[k].design["throughput"] for k in both if k[1] > CONTEXT_END_OF_RANGE]
        print(f"  {name}: none within range {len(none)}; accuracy evidence is the binding limit of {evidence} cells; cells with a design in both {len(both)}; class differs {differ_class}; design differs {differ_design}")
        print(f"    score kept as throughput ratio, contexts up to 32K: {_stats(low)}; above 32K: {_stats(high)}")
        if name == "up to HBM4":
            print(f"    none within range: {', '.join(_name(k) for k in none)}")


def _chip_count(maps: dict) -> None:
    print("\n== 8. One chip and two chips, up to HBM3E (a side-by-side statement; throughput and energy of the whole system, ideal scaling) ==")
    for label, rng in RANGES.items():
        one, two = maps[("up to HBM3E", "throughput", rng)], maps[("up to HBM3E, 2 chips", "throughput", rng)]
        a, b = _with_design(one), _with_design(two)
        both = sorted(a.keys() & b.keys())
        switched = [k for k in both if a[k].winner != b[k].winner]
        print(
            f"  {label}: cells with a design on one chip {len(a)}, on two chips {len(b)}; in both {len(both)}; class differs in {len(switched)}; "
            f"forced by capacity: {sum(c.needed_to_fit for c in a.values())} on one chip, {sum(c.needed_to_fit for c in b.values())} on two; "
            f"does not fit: {one.summary()['does not fit']} on one chip, {two.summary()['does not fit']} on two"
        )
        print(f"    class changes: {_fmt(Counter((a[k].winner, b[k].winner) for k in switched))}")
        for k in switched:
            x, y = a[k].design, b[k].design
            print(
                f"    {_name(k)}: {a[k].winner} on one chip to {b[k].winner} on two; throughput of the two-chip design / the one-chip design "
                f"{y['throughput'] / x['throughput']:.3f}; energy per token {y['energy_per_token_mj'] / x['energy_per_token_mj'] - 1:+.1%}"
            )
        gained = [k for k, c in two.cells.items() if c.design and not one.cells[k].design and one.cells[k].reason != "does not fit"]
        fitting = [k for k, c in two.cells.items() if c.design and one.cells[k].reason == "does not fit"]
        print(f"    cells with a design on two chips only: {len(fitting)} that do not fit on one chip, {len(gained)} that are empty on one chip for another reason ({_fmt(Counter(one.cells[k].reason for k in gained))})")
        print(f"    winning class on two chips in those cells: {_fmt(Counter(two.cells[k].winner for k in fitting + gained))}")


def _area_and_sram_bandwidth(maps: dict) -> None:
    print("\n== 9. Area budget and SRAM bandwidth against the default map (up to HBM4, 100 mm², 5.5 TB/s; throughput ranking) ==")
    default = maps[("up to HBM4", "throughput", False)].cells
    for label, keys in (("area budget", [("area", a) for a in AREA_BUDGETS_MM2]), ("SRAM bandwidth", [("sram", b) for b in SRAM_BANDWIDTHS])):
        for key in keys:
            other = maps[key].cells
            value = f"{key[1]:g} mm²" if key[0] == "area" else f"{key[1] / 1e12:g} TB/s"
            print(
                f"  {label} {value}: cells with another winning class {sum(default[k].winner != other[k].winner for k in default)}; "
                f"with another winning design {sum(_design_key(default[k].design) != _design_key(other[k].design) for k in default)}; "
                f"with a speedup differing by more than 0.05: {sum(abs((default[k].speedup or 0) - (other[k].speedup or 0)) > 0.05 for k in default)}"
            )


def print_summary(grid: SweepGrid = EXTENDED_GRID) -> None:
    maps = _build_maps(grid)
    for section in (_class_counts, _binding, _combined, _changes_between_sets, _power, _rankings, _published_range, _chip_count, _area_and_sram_bandwidth):
        section(maps)
