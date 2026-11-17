"""Choose designs from sweep rows (baseline spec, Section 8.3).

All functions take the rows of one workload, one SRAM-bandwidth scenario and
one peak compute, as produced by `sweep_workload`. Only designs that fit on one
chip are considered: designs with different chip counts are never ranked
against each other, so rows with more than one chip are ignored.
"""

CLASSES = ("kv", "sram", "hbm")
OBJECTIVES = ("throughput", "energy")


def _rank(row: dict, objective: str) -> tuple[float, float]:
    """Sort key, higher is better: the objective first, the other metric as tie-break."""
    if objective == "throughput":
        return row["throughput"], -row["energy_per_token_mj"]
    if objective == "energy":
        return -row["energy_per_token_mj"], row["throughput"]
    raise ValueError(f"unknown objective {objective!r}; expected one of {OBJECTIVES}")


def _allowed(row: dict, classes: tuple[str, ...], include_downgrades: bool) -> bool:
    if not (row["feasible"] and row["fits_one_chip"]) or (row["downgrade"] and not include_downgrades):
        return False
    used = () if row["interventions"] == "none" else row["interventions"].split("+")
    return all(c in classes for c in used)


def best_under_budget(
    rows: list[dict],
    budget_mm2: float,
    classes: tuple[str, ...] = CLASSES,
    include_downgrades: bool = False,
    objective: str = "throughput",
) -> dict | None:
    """Best feasible design within `budget_mm2` of added area, using only `classes`.

    `objective` is 'throughput' (highest tokens per second, ties broken by lower
    energy per token) or 'energy' (lowest energy per token, ties broken by higher
    throughput). Returns None if no design qualifies.
    """
    candidates = [
        r
        for r in rows
        if r["added_area_mm2"] <= budget_mm2 and _allowed(r, classes, include_downgrades)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda r: _rank(r, objective))


def winning_class(
    rows: list[dict], budget_mm2: float, objective: str = "throughput"
) -> tuple[str | None, dict[str, dict | None]]:
    """Best design per single intervention class and with all classes combined.

    Returns the class whose single-class best ranks highest under `objective`
    (the regime-map entry, gap G3), and the chosen design for each of
    'kv', 'sram', 'hbm' and 'any'.
    """
    best = {c: best_under_budget(rows, budget_mm2, (c,), objective=objective) for c in CLASSES}
    best["any"] = best_under_budget(rows, budget_mm2, objective=objective)
    singles = {c: r for c, r in best.items() if c in CLASSES and r is not None}
    if not singles:
        return None, best
    winner = max(singles, key=lambda c: _rank(singles[c], objective))
    return winner, best


def pareto_front(rows: list[dict], cost: str = "added_area_mm2", value: str = "throughput") -> list[dict]:
    """Feasible single-chip designs not dominated in (lower `cost`, higher `value`), sorted by cost."""
    feasible = sorted((r for r in rows if r["feasible"] and r["fits_one_chip"]), key=lambda r: (r[cost], -r[value]))
    front, best_value = [], float("-inf")
    for r in feasible:
        if r[value] > best_value:
            front.append(r)
            best_value = r[value]
    return front
