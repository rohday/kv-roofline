"""Real traffic against the decision boundary: at which batch does a served traffic mix cross from higher HBM bandwidth to KV
compression (Phase 5 plan, trends T1 and T4).

Run from the repository root:

    python -m kvroofline.dse.real_traffic [--efficiency calibrated] [--jobs 5]

The decision statistic. One decode step of a batch of B requests reads W_read(B) bytes of weights and B times the mean context of
the batch members in KV bytes, so the traffic ratio of the step is rho = B (batch-mean context) b_kv / W_read(B), and the step is
decided by the batch-mean context against the decision context C*(B) of `kvroofline.dse.regime_config`, not by the length of any one
request. The contexts a step sees are step-weighted (`kvroofline.workload.request_trace`): a request enters in proportion to its
generated tokens, at the context C + j of the step j it is in. The mean of B such contexts concentrates as 1 / sqrt(B) (about 10%
at B = 64 for the Azure traces), so the traffic is summarised by its step-weighted mean, and the batch-mean spread is reported
(p5, p50 and p95 at B = 16, 64 and 256).

Class of a workload (`classify`):

    H   higher HBM bandwidth: the rule of the ranking (`regime_config.predict`) predicts the HBM intervention
    K   KV compression
    W   capacity wall: the context is above C2(B), where weights and KV cache no longer fit the HBM of the chips that hold the
        weights, so neither the HBM intervention nor compression decides before the workload fits (a capacity tier or a fit-making
        compression does)

Crossing batch (`crossing_batch`): the first B on a geometric grid (1 to 4096) at which the class is K for the step-weighted mean
context, B*; the first B at which K wins outside the 2% near tie of `regime_config` (B*>2%); and B_cap, the largest B at which the
context still fits (C <= C2(B)). The batch is scanned, never bisected, because inside the published range the decision is not monotone
in the context: beyond C3 the best design inside the range vanishes and the class returns to H. In the published-range scope a mean
context above C3 therefore has no crossing at any batch.

Output (`rows`), in `--out` (default results/phase5, results/phase5/<case> for a calibrated case): `real_traffic.csv`, one row per
reference model, trace (Azure 2023 conversation and code; Mooncake FAST'25 conversation, tool-and-agent and synthetic; the mean prompt of
the Copilot agent 2026 trace as a labelled scenario), ranking (throughput, energy), constraint set and scope, with the step-weighted mean
context of the trace and the batch-mean quantiles. The weights are BF16 on the smallest chip count that holds them, as the decision
boundary table.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from kvroofline.analysis.general import capacity_context
from kvroofline.dse import regime_config as rc
from kvroofline.dse.phase2 import CONSTRAINT_SETS, weight_chip_count
from kvroofline.dse.verify_phase2 import NO_SRAM
from kvroofline.memory.efficiency import EFFICIENCY_CASES, EfficiencyCase
from kvroofline.workload import request_trace as rt
from kvroofline.workload.kv_formats import BF16
from kvroofline.workload.model_zoo import ZOO

MODELS = ("Llama-3-8B", "Llama-3-70B", "Qwen3-30B-A3B", "DeepSeek-V3", "Qwen3-Next-80B-A3B")
RANKING_NAMES = ("throughput", "energy")
BATCH_GRID = tuple(sorted(b for b in {int(round(1.04**i)) for i in range(150)} | {1, 2, 3, 4, 8, 16, 32, 64, 128, 256} if b <= 4096))
CAP_LIMIT = 100_000  # largest batch searched for B_cap
QUANTILE_BATCHES = (16, 64, 256)
BOOTSTRAP_DRAWS = 2000
SEED = 0
BYTES_PER_WEIGHT = 2.0

# trace name -> (kind, loader); the scenario has no trace, only its published mean prompt
TRACES = {
    "azure-conversation": ("real", lambda: rt.load("conversation")),
    "azure-code": ("real", lambda: rt.load("code")),
    "mooncake-conversation": ("real", lambda: rt.load_mooncake("conversation")),
    "mooncake-toolagent": ("real", lambda: rt.load_mooncake("toolagent")),
    "mooncake-synthetic": ("synthetic", lambda: rt.load_mooncake("synthetic")),
}
SCENARIOS = {"copilot-agent-2026": 67_900.0}  # published mean prompt in tokens; the trace is not used, so the mean ignores the output tokens
SCENARIO_NOTE = "scenario: published mean prompt, no trace"


@lru_cache(maxsize=None)
def _chips(model: str) -> int:
    return weight_chip_count(ZOO[model], BYTES_PER_WEIGHT)


@lru_cache(maxsize=None)
def wall_context(model: str, batch: int) -> float | None:
    """C2(B): the largest context at which weights and KV cache fit the HBM of the chips that hold the weights; None if every context fits."""
    hw = replace(NO_SRAM, n_chips=_chips(model))
    return capacity_context(ZOO[model], batch, BF16, hw, BYTES_PER_WEIGHT)


def fits(model: str, context: float, batch: int) -> bool:
    wall = wall_context(model, batch)
    return wall is None or context <= wall


def batch_cap(model: str, context: float) -> int:
    """B_cap: the largest batch at which `context` still fits (C <= C2(B), which falls with B); 0 if it does not fit at batch 1,
    `CAP_LIMIT` if it fits there."""
    if not fits(model, context, 1):
        return 0
    if fits(model, context, CAP_LIMIT):
        return CAP_LIMIT
    lo, hi = 1, CAP_LIMIT
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if fits(model, context, mid) else (lo, mid)
    return lo


def classify(ranking: str, model: str, context: float, batch: int, set_name: str, in_range: bool = True,
             eff: EfficiencyCase | None = None) -> str:
    """'H', 'K' or 'W' for the mean context of a batch (module docstring), from the rule of the ranking and the capacity check."""
    if not fits(model, context, batch):
        return "W"
    return "K" if predict(ranking, model, context, batch, set_name, in_range, eff).switch == "kv" else "H"


def predict(ranking: str, model: str, context: float, batch: int, set_name: str, in_range: bool, eff: EfficiencyCase | None) -> rc.Prediction:
    return rc.predict(ranking, model, context, batch, _chips(model), set_name, BYTES_PER_WEIGHT, in_range, eff)


class Crossing(NamedTuple):
    b_star: int | None  # first grid batch whose class is K; None if there is none up to min(B_cap, 4096)
    b_star_clear: int | None  # first grid batch won by KV compression outside the 2% near tie
    b_cap: int  # largest batch at which the context fits
    near_tie: bool | None  # the closed forms of the two classes are within 2% at B*
    compute_bound: bool | None  # a compared step is compute-bound at B*, where the memory-bound forms do not hold
    limit: str  # where the scan for a missing B* ended: "none up to B_cap" (B_cap below the grid end), "none up to 4096", or "" with a B*


def crossing_batch(ranking: str, model: str, context: float, set_name: str, in_range: bool = True,
                   eff: EfficiencyCase | None = None) -> Crossing:
    """The crossing batch of a traffic mix with mean context `context` (module docstring)."""
    cap = batch_cap(model, context)
    first = clear = flags = None
    for batch in BATCH_GRID:
        if batch > cap:
            break
        p = predict(ranking, model, context, batch, set_name, in_range, eff)
        if p.switch == "kv":
            first, flags = (batch, p) if first is None else (first, flags)
            if not p.near_tie:
                clear = batch
                break
    limit = "" if first else "none up to B_cap" if cap < BATCH_GRID[-1] else f"none up to {BATCH_GRID[-1]}"
    return Crossing(first, clear, cap, None if flags is None else flags.near_tie, None if flags is None else flags.compute_bound, limit)


# --- the table -----------------------------------------------------------------------------------------------------


def trace_rows(traces: dict | None = None, scenarios: dict | None = None, n: int = BOOTSTRAP_DRAWS) -> list[dict]:
    """One row per trace (and scenario): the step-weighted mean context, the means of the requests and the batch-mean quantiles."""
    rows = []
    for name, (kind, loader) in (TRACES if traces is None else traces).items():
        t = loader()
        row = {"trace": name, "kind": kind, "requests": len(t), "mean_input": sum(t.context_tokens) / len(t),
               "mean_output": sum(t.generated_tokens) / len(t), "step_weighted_mean": rt.step_weighted_mean(t)}
        for b in QUANTILE_BATCHES:
            lo, mid, hi = rt.batch_mean_quantiles(t, b, n, SEED)
            row.update({f"batch_mean_p5_B{b}": lo, f"batch_mean_p50_B{b}": mid, f"batch_mean_p95_B{b}": hi})
        rows.append(row)
    for name, mean in (SCENARIOS if scenarios is None else scenarios).items():
        rows.append({"trace": name, "kind": SCENARIO_NOTE, "step_weighted_mean": mean})
    return rows


def model_rows(model: str, traffic: list[dict], eff: EfficiencyCase | None = None, rankings=RANKING_NAMES) -> list[dict]:
    """The crossing batch of every trace row for one model, ranking, constraint set and scope."""
    rows = []
    for t in traffic:
        mean = t["step_weighted_mean"]
        for ranking in rankings:
            for set_name in CONSTRAINT_SETS:
                for in_range, scope in rc.SCOPES.items():
                    c = crossing_batch(ranking, model, mean, set_name, in_range, eff)
                    rows.append({
                        **t, "model": model, "chips": _chips(model), "ranking": ranking, "constraint_set": set_name, "scope": scope,
                        "efficiency": "nominal" if eff is None else eff.name,
                        "B_star": c.b_star, "B_star_outside_near_tie": c.b_star_clear, "B_cap": c.b_cap,
                        "near_tie_at_B_star": c.near_tie, "compute_bound_at_B_star": c.compute_bound, "no_crossing_reason": c.limit,
                        **{f"class_B{b}": classify(ranking, model, mean, b, set_name, in_range, eff) for b in QUANTILE_BATCHES},
                    })
    return rows


def _job(args) -> list[dict]:
    return model_rows(*args)


def rows(eff: EfficiencyCase | None = None, jobs: int = 1, models: tuple[str, ...] = MODELS) -> list[dict]:
    traffic = trace_rows()
    work = [(m, traffic, eff) for m in models]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            results = list(ex.map(_job, work))
    else:
        results = [_job(w) for w in work]
    return [r for part in results for r in part]


def print_table(table: list[dict]) -> None:
    print("\n== Crossing batch B* of the step-weighted mean context (B*>2%: outside the near tie; B_cap: the context stops fitting) ==")
    for ranking in RANKING_NAMES:
        for scope in rc.SCOPES.values():
            print(f"\n{ranking}, {scope}, up to HBM3E")
            traces = list(dict.fromkeys(r["trace"] for r in table))
            print(f"  {'model':20s} " + " ".join(f"{t[:22]:>22s}" for t in traces))
            for m in dict.fromkeys(r["model"] for r in table):
                cells = []
                for t in traces:
                    r = next(r for r in table if (r["model"], r["trace"], r["ranking"], r["scope"], r["constraint_set"]) == (m, t, ranking, scope, "up to HBM3E"))
                    cells.append("-" if r["B_star"] is None else f"{r['B_star']} ({r['B_star_outside_near_tie'] or '-'})")
                print(f"  {m:20s} " + " ".join(f"{c:>22s}" for c in cells))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efficiency", choices=("nominal", *EFFICIENCY_CASES), default="nominal",
                        help="efficiency of the traffic classes: nominal (eta = 1, the roofline bound; default) or a calibrated case")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes, one model each (default: 1)")
    parser.add_argument("--out", type=Path, help="output directory (default: results/phase5, results/phase5/<case> for a calibrated case)")
    args = parser.parse_args(argv)
    eff = EFFICIENCY_CASES.get(args.efficiency)
    out = args.out or Path("results/phase5") / (args.efficiency if eff else "")
    start = time.perf_counter()
    table = rows(eff, args.jobs)
    rc.write_csv(out / "real_traffic.csv", table)
    print_table(table)
    print(f"\nWrote {len(table):,} rows to {out / 'real_traffic.csv'}; {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
