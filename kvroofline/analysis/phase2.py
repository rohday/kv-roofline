"""Closed-form tables of every Phase 2 model (Phase 2 plan, Section 9, item 4).

Run from the repository root:

    python -m kvroofline.analysis.phase2              # every table, printed as CSV and written to results/phase2_tables
    python -m kvroofline.analysis.phase2 --models Llama-3-8B DeepSeek-V3 --tables boundaries

Tables, each for BF16 and FP8 weights where the weights matter:

    configuration  weights stored and read (B = 1 and 256), KV bytes per token per request at 32K, recurrent state per
                   request, attention intensity I_kv, native context, evidence family, chips that hold the weights
    boundaries     per batch size: C1 (traffic crossover), C2 (capacity wall on the chips that hold the weights), C3 (largest
                   context inside the published range at a score kept of 0.98, for FP8 KV, INT4 KV and Quest with 2,048
                   tokens, from the model's evidence family), and the context intervals in which the step is compute-bound
                   at the baseline (3.35 TB/s, R = 295) and at 12 TB/s (R = 82)
    sram           SRAM gain ceiling of 1 GiB over the 37.5 MiB baseline at SRAM bandwidths 5.5 and 16 TB/s, per batch size
    speculative    at 32K: speedup of speculative decoding (n = 1 to 4 at a = 0.6, 0.8, 0.9; best n) over plain decoding,
                   the speedups of 12 TB/s HBM and of INT4 KV, and the smallest acceptance at which speculation (best n)
                   beats each of them

All values are closed forms of `kvroofline.analysis.general` and `general_ceilings` at the flat roofline (no SRAM tier
except in the SRAM table, efficiency 1). Contexts are in tokens; "none" means the boundary does not exist below 1e9
tokens, "all" that every context fits, "0" that the weights do not fit.
"""

import argparse
import csv
import math
from dataclasses import replace
from pathlib import Path

from kvroofline.analysis.general import C_MAX, C_MIN, capacity_context, compute_bound_intervals, crossover_context, general_ratios
from kvroofline.analysis.general_ceilings import sram_gain_ceiling
from kvroofline.evidence.compression_range import model_family, published_range_label_for_model
from kvroofline.memory.hardware import BASELINE
from kvroofline.workload.kv_formats import BF16, FP8, INT4
from kvroofline.workload.model_params import ModelConfig
from kvroofline.workload.model_zoo import PHASE2_MODELS, ZOO
from kvroofline.workload.sparsity import QuestSparsity
from kvroofline.workload.speculative import SpeculativeDecoding

GiB, MiB = 2**30, 2**20
CHIP_COUNTS = (1, 2, 4, 8)  # as kvroofline.dse.grid.CHIP_COUNTS
BATCHES = (1, 16, 256)
PRECISIONS = (("BF16", 2.0), ("FP8", 1.0))
GRID_CONTEXTS = tuple(2048 * 2**j for j in range(8))  # 2K to 256K, the sweep grid
NO_SRAM = replace(BASELINE, sram_capacity=0.0)
HBM_TOP = 12e12
SRAM_BYTES, BASELINE_SRAM_BYTES = GiB, 37.5 * MiB
SRAM_BANDWIDTHS = (5.5e12, 16e12)
SPEC_CONTEXT = 32768
N_DRAFT = (1, 2, 3, 4)
ACCEPTANCE = (0.6, 0.8, 0.9)
TABLES = ("configuration", "boundaries", "sram", "speculative")


def weight_chips(model: ModelConfig, bytes_per_weight: float) -> int | None:
    """Smallest chip count that holds the weights (all experts), or None (as `kvroofline.dse.phase2.weight_chip_count`)."""
    return next((n for n in CHIP_COUNTS if model.weight_bytes(bytes_per_weight) <= n * BASELINE.hbm_capacity), None)


def _ctx(value: float | None, none: str = "none") -> str:
    if value is None:
        return none
    if math.isinf(value):
        return "inf"
    return f"{value:.0f}"


def _intervals(intervals: list[tuple[float, float]]) -> str:
    """Compute-bound context intervals: "<=C" from the shortest context, ">=C" to the longest, "lo-hi" otherwise."""
    def one(lo: float, hi: float) -> str:
        if lo <= C_MIN and hi >= C_MAX:
            return "all"
        if lo <= C_MIN:
            return f"<={hi:.0f}"
        if hi >= C_MAX:
            return f">={lo:.0f}"
        return f"{lo:.0f}-{hi:.0f}"
    return " and ".join(one(lo, hi) for lo, hi in intervals) if intervals else "none"


def published_context(model: ModelConfig, kv_format, sparsity) -> int | None:
    """C3: the largest grid context whose design is inside the published range (score kept 0.98), from the model's family."""
    inside = [c for c in GRID_CONTEXTS if published_range_label_for_model(kv_format, sparsity, c, model.name) == "within"]
    return max(inside) if inside else None


def configuration_rows(models: list[ModelConfig]) -> list[dict]:
    rows = []
    for m in models:
        r = general_ratios(m, 32768, 1, hw=NO_SRAM)
        rows.append({
            "model": m.name,
            "family": model_family(m.name) or "none",
            "weights_stored_GB": round(m.weight_bytes(2.0) / 1e9, 2),
            "weights_read_B1_GB": round(m.weight_bytes_read(1, 2.0) / 1e9, 2),
            "weights_read_B256_GB": round(m.weight_bytes_read(256, 2.0) / 1e9, 2),
            "kv_bytes_per_token_32K": round(r.kv_footprint / 32768),
            "state_bytes_per_request_MB": round(r.state_footprint / 1e6, 2),
            "I_kv_32K": round(r.kv_intensity, 2),
            "native_context": m.native_context or "",  # not recorded for the Phase 1 model objects
            "chips_BF16": weight_chips(m, 2.0),
            "chips_FP8": weight_chips(m, 1.0),
        })
    return rows


def boundary_rows(models: list[ModelConfig]) -> list[dict]:
    rows = []
    fast = replace(NO_SRAM, hbm_bandwidth=HBM_TOP)
    c3 = {}
    for m in models:
        c3[m.name] = (published_context(m, FP8, None), published_context(m, INT4, None), published_context(m, BF16, QuestSparsity(2048)))
        for weights, bpw in PRECISIONS:
            n = weight_chips(m, bpw) or max(CHIP_COUNTS)
            hw = replace(NO_SRAM, n_chips=n)
            for batch in BATCHES:
                c2 = capacity_context(m, batch, BF16, hw, bpw)
                rows.append({
                    "model": m.name,
                    "weights": weights,
                    "batch": batch,
                    "C1": _ctx(crossover_context(m, batch, BF16, None, bpw)),
                    "chips": n,
                    "C2": _ctx(c2, "all"),
                    "C3_FP8_KV": _ctx(c3[m.name][0]),
                    "C3_INT4_KV": _ctx(c3[m.name][1]),
                    "C3_Quest2048": _ctx(c3[m.name][2]),
                    "compute_bound_baseline": _intervals(compute_bound_intervals(m, batch, BF16, None, NO_SRAM, bpw)),
                    "compute_bound_12TBs": _intervals(compute_bound_intervals(m, batch, BF16, None, fast, bpw)),
                })
    return rows


def sram_rows(models: list[ModelConfig]) -> list[dict]:
    rows = []
    for m in models:
        for weights, bpw in PRECISIONS:
            for batch in BATCHES:
                r = general_ratios(m, 2048, batch, hw=NO_SRAM, bytes_per_weight=bpw)
                row = {"model": m.name, "weights": weights, "batch": batch, "x": round(SRAM_BYTES / r.weight_read, 4)}
                for bw in SRAM_BANDWIDTHS:
                    row[f"G_max_{bw / 1e12:g}TBs"] = round(sram_gain_ceiling(r, SRAM_BYTES, BASELINE_SRAM_BYTES, bw / BASELINE.hbm_bandwidth), 4)
                rows.append(row)
    return rows


def _speculative_throughput(m: ModelConfig, batch: int, a: float) -> float:
    """Best throughput over n = 1 to 4 drafted tokens at acceptance a."""
    return max(general_ratios(m, SPEC_CONTEXT, batch, hw=NO_SRAM, speculative=SpeculativeDecoding(n, a)).throughput for n in N_DRAFT)


def _acceptance_to_beat(m: ModelConfig, batch: int, target: float) -> float | None:
    """Smallest acceptance in [0, 0.999] at which speculation (best n) reaches `target` throughput; None if it never does."""
    lo, hi = 0.0, 0.999
    if _speculative_throughput(m, batch, hi) < target:
        return None
    if _speculative_throughput(m, batch, lo) >= target:
        return 0.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _speculative_throughput(m, batch, mid) < target else (lo, mid)
    return hi


def speculative_rows(models: list[ModelConfig]) -> list[dict]:
    rows = []
    for m in models:
        for batch in BATCHES:
            plain = general_ratios(m, SPEC_CONTEXT, batch, hw=NO_SRAM).throughput
            hbm = general_ratios(m, SPEC_CONTEXT, batch, hw=replace(NO_SRAM, hbm_bandwidth=HBM_TOP)).throughput
            int4 = general_ratios(m, SPEC_CONTEXT, batch, INT4, hw=NO_SRAM).throughput
            row = {"model": m.name, "batch": batch, "context": SPEC_CONTEXT}
            for a in ACCEPTANCE:
                for n in N_DRAFT:
                    t = general_ratios(m, SPEC_CONTEXT, batch, hw=NO_SRAM, speculative=SpeculativeDecoding(n, a)).throughput
                    row[f"speedup_n{n}_a{a}"] = round(t / plain, 3)
            row["speedup_HBM_12TBs"] = round(hbm / plain, 3)
            row["speedup_INT4_KV"] = round(int4 / plain, 3)
            for name, target in (("HBM_12TBs", hbm), ("INT4_KV", int4)):
                a = _acceptance_to_beat(m, batch, target)
                row[f"acceptance_to_beat_{name}"] = "never" if a is None else round(a, 3)
            rows.append(row)
    return rows


BUILDERS = {"configuration": configuration_rows, "boundaries": boundary_rows, "sram": sram_rows, "speculative": speculative_rows}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(PHASE2_MODELS), choices=PHASE2_MODELS, metavar="MODEL")
    parser.add_argument("--tables", nargs="+", default=list(TABLES), choices=TABLES)
    parser.add_argument("--out", type=Path, default=Path("results/phase2_tables"), help="output directory")
    args = parser.parse_args(argv)
    models = [ZOO[n] for n in args.models]
    args.out.mkdir(parents=True, exist_ok=True)
    for table in args.tables:
        rows = BUILDERS[table](models)
        path = args.out / f"{table}.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n## {table} ({path})\n")
        print(",".join(rows[0]))
        for r in rows:
            print(",".join(str(v) for v in r.values()))


if __name__ == "__main__":
    main()
