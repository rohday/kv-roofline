"""Sensitivity runs of the Phase 2 regime maps (Phase 2 plan, Section 7, item 3, and Section 4, items 6 to 8).

Run from the repository root:

    python -m kvroofline.dse.phase2_sensitivity                       # every case (about 15 minutes)
    python -m kvroofline.dse.phase2_sensitivity --cases fp8-weights speculative
    python -m kvroofline.dse.phase2_sensitivity --help

Cases (each compared with `reference`, the same models with BF16 weights, plain decoding and uniform routing):

    reference     reference subset, BF16 weights, plain decoding
    fp8-weights   reference subset, FP8 weights (bytes per weight 1; peak compute stays at the BF16 value)
    speculative   reference subset, speculative decoding with n = 1 to 4 drafted tokens and acceptance 0.6 to 0.9
                  (self-drafting, drafter weights not counted)
    moe-skew      every mixture-of-experts model, uniform routing and Zipf-skewed routing with exponent 0.5 and 1
    rankings      every model, all three rankings (throughput, energy per token, energy-delay product)

The reference subset is Llama-3-8B, Llama-3-70B, one MoE model (Qwen3-30B-A3B) and DeepSeek-V3 (plan Section 7,
item 3). Every case uses the constraint sets and chip counts of `kvroofline.dse.phase2`, with and without the
published-range restriction, ranked by throughput unless stated.

Output: `summary.csv` in `--out` (default results/phase2_sensitivity), the rows of `kvroofline.dse.phase2.summary_row`
with the case and its settings (bytes per weight, drafted tokens, acceptance, routing skew) in front. The cells of
each map are not written; rerun `python -m kvroofline.dse.phase2` with the case's options to get them.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

from kvroofline.dse.maps import Selection
from kvroofline.dse.phase2 import PHASE2_GRID, run
from kvroofline.dse.select import RANKINGS
from kvroofline.workload.model_params import with_routing_skew
from kvroofline.workload.model_zoo import PHASE2_MODELS, ZOO
from kvroofline.workload.speculative import SpeculativeDecoding

REFERENCE_MODELS = ("Llama-3-8B", "Llama-3-70B", "Qwen3-30B-A3B", "DeepSeek-V3")
N_DRAFT = (1, 2, 3, 4)
ACCEPTANCE = (0.6, 0.7, 0.8, 0.9)
ROUTING_SKEW = (0.0, 0.5, 1.0)
CASES = ("reference", "fp8-weights", "speculative", "moe-skew", "rankings")
BOTH_RANGES = (False, True)


def moe_models() -> tuple[str, ...]:
    return tuple(n for n in PHASE2_MODELS if ZOO[n].moe is not None)


def runs(case: str) -> list[dict]:
    """The runs of one case: settings (written to the summary) and the arguments of `phase2.run`."""
    throughput = tuple(Selection("throughput", p) for p in BOTH_RANGES)
    base = {"bytes_per_weight": 2.0, "n_draft": 0, "acceptance": None, "routing_skew": 0.0}
    if case == "reference":
        return [{**base, "models": REFERENCE_MODELS, "selections": throughput}]
    if case == "fp8-weights":
        return [{**base, "bytes_per_weight": 1.0, "models": REFERENCE_MODELS, "selections": throughput}]
    if case == "speculative":
        return [{**base, "n_draft": n, "acceptance": a, "models": REFERENCE_MODELS, "selections": throughput}
                for n in N_DRAFT for a in ACCEPTANCE]
    if case == "moe-skew":
        return [{**base, "routing_skew": s, "models": moe_models(), "selections": throughput} for s in ROUTING_SKEW]
    if case == "rankings":
        return [{**base, "models": PHASE2_MODELS, "selections": tuple(Selection(r, p) for r in RANKINGS for p in BOTH_RANGES)}]
    raise ValueError(f"unknown case {case!r}; expected one of {CASES}")


def run_case(case: str, log=print) -> list[dict]:
    rows = []
    for r in runs(case):
        spec = SpeculativeDecoding(r["n_draft"], r["acceptance"]) if r["n_draft"] else None
        grid = replace(PHASE2_GRID, bytes_per_weight=r["bytes_per_weight"], speculative=spec)
        skew = r["routing_skew"]
        transform = (lambda m, s=skew: with_routing_skew(m, s)) if skew else None
        settings = {k: r[k] for k in ("bytes_per_weight", "n_draft", "acceptance", "routing_skew")}
        log(f"== {case} {settings}")
        for row in run(r["models"], r["selections"], grid, log=log, transform=transform):
            rows.append({"case": case, **settings, **row})
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES), help="cases to run (default: all)")
    parser.add_argument("--out", type=Path, default=Path("results/phase2_sensitivity"), help="output directory")
    args = parser.parse_args(argv)
    rows = [row for case in args.cases for row in run_case(case)]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "summary.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} summary rows to {path}")


if __name__ == "__main__":
    main()
