"""CSV behind each Phase 5 figure (Phase 5 plan, Sections 3 and 6).

Run from the repository root:

    python -m kvroofline.dse.figure_data                  # every figure
    python -m kvroofline.dse.figure_data --only F1 F3 --jobs 4

Each figure has a CSV in `--out` (default results/phase5/figures); the plotting scripts of `figures/` read only these files.

    F1   roofline: the compute roof and the HBM roofs of the baseline and of the largest HBM3E and HBM4 configurations, and
         the decode step of Llama-3-8B at 4K, 32K and 128K tokens, batch 1, 16 and 256, BF16 and INT4 KV, on one baseline
         chip without SRAM (the flat roofline, `general.GeneralRatios`): intensity, attainable FLOP/s and the model's
         throughput times the FLOPs per token (`F1.csv`), with the weight and KV intensities the step is the byte-weighted
         mean of
    F2   regime map of Llama-3-8B on one chip: for the three constraint sets and the unrestricted and published-range
         scopes, the winning class and its speedup over the baseline in each cell of `kvroofline.dse.phase2.model_maps`
         (`F2.csv`; with `capacity_tier_wins`, the cells that the capacity tier wins in the Phase 3 maps, read from
         `results/phase5`), and C1, C2 and C* as functions of the batch size (`F2_lines.csv`); and the traffic overlay: C* and C2 on
         the batch grid of `kvroofline.dse.real_traffic`, the step-weighted mean context of three traces (Azure conversation and code,
         Mooncake conversation) against batch with its class and crossing batch (`F2_traffic.csv`)
    F3   interaction of HBM bandwidth and KV compression: the memory-bound speedup k (1 + rho) / (1 + rho / r) on a grid of
         k and r at the traffic ratios of Llama-3-8B at batch 16 and 2K, 8K and 32K tokens (`F3_surface.csv`), the switch
         curve rho = rho* (`F3_switch.csv`) and the designs of the grid with the speedup of the step model and of the
         closed form (`F3.csv`)
    F10  per-regime recommendation: for five model types and every ranking, constraint set and scope, the context
         intervals below C*, from C* to min(C2, C3) and beyond C2, the interventions in order and the share of the
         workloads of the direction check that follow them (`F10.csv`), the worked configuration of each regime
         (`F10_worked.csv`) and the capacity-tier frontier (`F10_frontier.csv`)

    F11  model against measurement: the published decode step times behind the calibrated efficiencies
         (`data/measurements/eta_literature.csv`, 381 measurements of Chen 2026, SLIM, FlashDecoding++ and Recasens 2025), each
         with the engine group (production kernels or Hugging Face) and whether the figure draws it (`F11.csv`)

F10 takes the shares and the worked configurations from `results/phase5` (`python -m kvroofline.dse.regime_config` and
`python -m kvroofline.dse.worked_config`, which this module does not rerun); every other number is computed here.
"""

import argparse
import csv
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

from kvroofline.analysis import three_tier_forms as ttf
from kvroofline.analysis.general import capacity_context, crossover_context, general_ratios
from kvroofline.cost.hbm import BASELINE_HBM, HBM_GENERATIONS, MAX_STACKS, hbm_configurations
from kvroofline.dse import phase3
from kvroofline.dse import real_traffic as rt_real
from kvroofline.dse import regime_config as rc
from kvroofline.dse.maps import CLASS_LABELS, Selection
from kvroofline.dse.phase2 import CONSTRAINT_SETS, PHASE2_GRID, model_maps, weight_chip_count
from kvroofline.memory import fit_matrix
from kvroofline.memory import three_tier as tt
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.hierarchical_roofline import evaluate
from kvroofline.memory.requirements import DEVICE_LIFETIME_YEARS
from kvroofline.memory.technologies import TECHNOLOGIES
from kvroofline.workload.analytical_decode import decode_step
from kvroofline.workload.kv_formats import BF16, INT4
from kvroofline.workload.model_zoo import ZOO
from kvroofline.workload import request_trace as rt
from kvroofline.workload.sparsity import QuestSparsity

FIGURES = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F10", "F11")
OUT_DIR = Path("results/phase5/figures")
RESULTS_DIR = Path("results/phase5")
NO_SRAM = replace(BASELINE, sram_capacity=0.0)  # the flat roofline: every byte comes from HBM

# F1
F1_MODEL = "Llama-3-8B"
F1_CONTEXTS = (4096, 32768, 131072)
F1_BATCHES = (1, 16, 256)
F1_FORMATS = (BF16, INT4)

# F2
F2_MODEL = "Llama-3-8B"
F2_SCOPES = {"unrestricted": False, "published range": True}
F2_LINE_BATCHES = tuple(2**i for i in range(9))  # 1 to 256
F2_TRAFFIC_SET, F2_TRAFFIC_SCOPE = "up to HBM3E", "published range"  # the map of the real-traffic overlay (`F2_traffic.csv`)
F2_TRAFFIC_MAX_BATCH = 256
F2_TRAFFIC = (("azure-conversation", "chat"), ("azure-code", "code"), ("mooncake-conversation", "long-context chat"))

# F3
F3_MODEL = "Llama-3-8B"
F3_BATCH = 16
F3_CONTEXTS = (2048, 8192, 32768)  # rho = 0.27, 1.07, 4.28
F3_K_RANGE = (1.0, 4.0)
F3_R_RANGE = (1.0, 8.0)
F3_SURFACE_POINTS = 61

# F4
F4_MODEL = "Llama-3-8B"
F4_CONTEXT = 32768
F4_BATCH = 16
F4_BUDGET = 2048  # Quest token budget: the attention shape matters only for sparse reads
F4_AREA_BUDGET_MM2 = 100.0  # the area budget of the Phase 3 maps
MIB = 2**20

# F5
F5_BATCHES = (1, 16, 256)
F5_SETS = ("HBM3 only", "up to HBM4")  # constraint sets whose decision boundary C* bracket the others
F5_CONTEXT = 32768
F5_BATCH = 16


def architecture(model_name: str) -> str:
    """Architecture class of a Phase 2 model: hybrid, MLA, local-global, windowed, MoE (with plain attention), MHA or dense GQA."""
    m = ZOO[model_name]
    kinds = {g.kind for g in m.groups}
    if "recurrent" in kinds:
        return "hybrid"
    if "latent" in kinds:
        return "MLA"
    windows = [g.window for g in m.groups]
    if len(windows) > 1 and any(w is not None for w in windows):
        return "local-global"
    if windows and windows[0] is not None:
        return "windowed"
    if m.moe is not None:
        return "MoE"
    return "MHA" if m.n_kv_heads == m.n_heads else "dense GQA"


# F6
F6_MODEL = "Llama-3-8B"
F6_WORKLOADS = (("weight-traffic-bound", 2048, 1), ("KV-traffic-bound", 32768, 16), ("capacity-bound", 131072, 16))
F6_SINGLE = {"kv", "onchip", "sram", "hbm", "capacity"}

# F7
F7_MODELS = ("Llama-3-70B", "DeepSeek-V3")
F7_BATCHES = (16, 64)

# F8 (the reference case of `kvroofline.memory.requirements_report`)
F8_MODELS = ("Llama-3-8B", "Llama-3-70B", "gpt-oss-120b", "DeepSeek-V3", "Qwen3-Next-80B-A3B")
F8_POINTS = ((4096, 1), (8192, 64), (131072, 4))
F8_SPEED = 50.0  # tokens per second per request
F8_OUTPUT = 1024  # output tokens per request

# F11
F11_DATA = Path(__file__).resolve().parents[2] / "data" / "measurements" / "eta_literature.csv"
F11_DATACENTER_GPUS = frozenset({"A100-80GB-SXM", "H100-SXM", "H100-64GB-HBM2", "H100-64GB-HBM2(MMG)"})
F11_DRAWN_TIERS = frozenset({"A", "B"})  # printed values and values read from a figure; B2 (derived) and C (ambiguous) are not drawn
F11_PRODUCTION, F11_EAGER = "production kernels", "Hugging Face eager"

# F10
F10_MODELS = (
    ("Llama-3-8B", "dense GQA"),
    ("Llama-3-70B", "large dense"),
    ("Qwen3-30B-A3B", "MoE"),
    ("DeepSeek-V3", "MLA-MoE"),
    ("Qwen3-Next-80B-A3B", "hybrid"),
)
F10_WEIGHTS = "BF16"
INTERVALS = ("below C*", "C* to min(C2, C3)", "beyond C2")
CSTAR_COLUMN = {"throughput": "C_star", "energy": "C_star_energy", "edp": "C_star_edp"}
C3_COLUMNS = ("C3_FP8_KV", "C3_INT4_KV", "C3_Quest2048")
EMPTY_C3 = "C3 < C*"
EMPTY_C2 = "C2 <= C*"
EMPTY_NO_IN_RANGE = "no crossing inside the published range"
EMPTY_NEVER = "compression does not pay below 1e9 tokens"
CAPACITY_FIRST = "KV compression"
CAPACITY_THEN = "capacity tier"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    """Rows of a CSV as dicts of strings."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run `python -m kvroofline.dse.regime_config --jobs N` and `python -m kvroofline.dse.worked_config --jobs N`"
        )
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


# --- F1: roofline ----------------------------------------------------------------------------------------------------


def hbm_roofs() -> list[tuple[str, float]]:
    """(name, bandwidth in B/s) of the baseline HBM and of the six-stack configuration of each newer generation."""
    roofs = [("baseline: 5 HBM3", BASELINE_HBM.bandwidth)]
    configs = hbm_configurations(max_stacks=MAX_STACKS)
    for generation in HBM_GENERATIONS[1:]:
        top = max((c for c in configs if c.generation == generation), key=lambda c: c.bandwidth)
        roofs.append((f"{top.generation.name} x{top.stacks}", top.bandwidth))
    return roofs


def attainable_flops(intensity: float, peak_flops: float, bandwidth: float) -> float:
    """min(P, I BW): the roof of the chip at an arithmetic intensity (FLOP per byte)."""
    return min(peak_flops, intensity * bandwidth)


def f1_rows() -> list[dict]:
    model, hw = ZOO[F1_MODEL], NO_SRAM
    peak, bandwidth = hw.peak_flops, hw.hbm_bandwidth
    rows = [{"kind": "roof", "name": name, "bandwidth_tbs": bw / 1e12, "peak_tflops": peak / 1e12, "ridge_flop_per_byte": peak / bw}
            for name, bw in hbm_roofs()]
    for kv_format in F1_FORMATS:
        for context in F1_CONTEXTS:
            g = general_ratios(model, context, 1, kv_format, None, hw)
            rows.append({"kind": "kv_intensity", "model": F1_MODEL, "context": context, "kv_format": kv_format.name,
                         "intensity_flop_per_byte": g.kv_intensity,
                         "attainable_tflops": attainable_flops(g.kv_intensity, peak, bandwidth) / 1e12})
    for batch in F1_BATCHES:
        g = general_ratios(model, F1_CONTEXTS[0], batch, BF16, None, hw)
        intensity = g.positions * batch * g.weight_flop_rate
        rows.append({"kind": "weight_intensity", "model": F1_MODEL, "batch": batch, "intensity_flop_per_byte": intensity,
                     "attainable_tflops": attainable_flops(intensity, peak, bandwidth) / 1e12})
    for kv_format, context, batch in product(F1_FORMATS, F1_CONTEXTS, F1_BATCHES):
        g = general_ratios(model, context, batch, kv_format, None, hw)
        step_bytes = g.weight_read + g.kv_traffic + g.state_traffic
        flops = g.intensity * step_bytes
        flops_per_token = flops / (batch * g.tokens_per_request)
        rows.append({
            "kind": "step", "model": F1_MODEL, "context": context, "batch": batch, "kv_format": kv_format.name,
            "intensity_flop_per_byte": g.intensity,
            "attainable_tflops": attainable_flops(g.intensity, peak, bandwidth) / 1e12,
            "throughput_tok_s": g.throughput,
            "flops_per_token": flops_per_token,
            "throughput_times_flops_tflops": g.throughput * flops_per_token / 1e12,
            "rho": g.traffic_ratio, "weight_intensity": g.positions * batch * g.weight_flop_rate, "kv_intensity": g.kv_intensity,
            "memory_bound": not g.compute_bound, "fits": g.fits,
        })
    return rows


# --- F2: regime map --------------------------------------------------------------------------------------------------


def f2_capacity_wins(cells: list[dict], model_name: str = F2_MODEL) -> set[tuple]:
    """(constraint set, scope, context, batch) of the one-chip throughput cells of `model_name` that the capacity tier wins in the
    Phase 3 maps, from the cells of the direction check (`direction_cells.csv`)."""
    return {(c["constraint_set"], c["scope"], int(c["context"]), int(c["batch"])) for c in cells
            if (c["family"], c["model"], c["ranking"], int(c["n_chips"])) == ("Phase 3", model_name, "throughput", 1) and c["winner"] == "capacity"}


def f2_rows(model_name: str = F2_MODEL, sets: dict[str, tuple[str, ...]] | None = None, capacity_wins: set[tuple] | None = None) -> list[dict]:
    """One row per cell of the Phase 2 throughput maps of `model_name` on one chip.

    `capacity_tier_wins` is True where the Phase 3 map of the same cell is won by the capacity tier (`f2_capacity_wins`; None
    when no Phase 3 cells are given). The Phase 2 classes do not include the tier, so these cells are empty or won by another class there.
    """
    sets = CONSTRAINT_SETS if sets is None else sets
    model = ZOO[model_name]
    selections = tuple(Selection("throughput", published) for published in F2_SCOPES.values())
    maps = model_maps(model, selections, PHASE2_GRID, sets)
    rows = []
    for (set_name, n_chips), by_selection in maps.items():
        if n_chips != 1:
            continue
        for selection, rmap in by_selection.items():
            scope = next(name for name, published in F2_SCOPES.items() if published == selection.published_range)
            for (_, context, batch), cell in rmap.cells.items():
                d = cell.design
                rows.append({
                    "constraint_set": set_name, "scope": scope, "context": context, "batch": batch,
                    "status": "design" if d else "empty",
                    "winner": cell.winner, "label": None if d is None else CLASS_LABELS[cell.winner],
                    "speedup": cell.speedup, "needed_to_fit": cell.needed_to_fit, "reason": cell.reason,
                    "interventions": None if d is None else d["interventions"], "kv_format": None if d is None else d["kv_format"],
                    "hbm_generation": None if d is None else d["hbm_generation"], "hbm_stacks": None if d is None else d["hbm_stacks"],
                    "binding": cell.binding,
                    "capacity_tier_wins": None if capacity_wins is None else (set_name, scope, context, batch) in capacity_wins,
                })
    return rows


def f2_line_rows(model_name: str = F2_MODEL, sets: dict[str, tuple[str, ...]] | None = None, batches: tuple[int, ...] = F2_LINE_BATCHES) -> list[dict]:
    """C1, C2 and the throughput decision boundary C* (tokens) against the batch size, per constraint set and scope."""
    sets = CONSTRAINT_SETS if sets is None else sets
    model, hw = ZOO[model_name], NO_SRAM
    rows = []
    for set_name in sets:
        for scope, published in F2_SCOPES.items():
            for batch in batches:
                values = {
                    "C1": crossover_context(model, batch),
                    "C2": capacity_context(model, batch, BF16, hw),
                    "Cstar": rc.decision_context("throughput", model_name, batch, 1, set_name, 2.0, published),
                }
                rows += [{"constraint_set": set_name, "scope": scope, "batch": batch, "kind": kind, "context": value, "k": rc.hbm_factor(set_name)}
                         for kind, value in values.items()]
    return rows


def f2_traffic_rows(model_name: str = F2_MODEL, set_name: str = F2_TRAFFIC_SET, scope: str = F2_TRAFFIC_SCOPE,
                    traces: tuple[tuple[str, str], ...] = F2_TRAFFIC) -> list[dict]:
    """Real traffic on the regime map: C* and the capacity wall C2 on the batch grid of `kvroofline.dse.real_traffic` (kinds `Cstar`
    and `C2`), and for each trace the step-weighted mean context against batch (kind `traffic`, with C*(B) and the class H, K or W
    of `real_traffic.classify`) and its crossing batch B* (kind `crossing`)."""
    published = F2_SCOPES[scope]
    batches = tuple(b for b in rt_real.BATCH_GRID if b <= F2_TRAFFIC_MAX_BATCH)
    n = weight_chip_count(ZOO[model_name])
    base = {"constraint_set": set_name, "scope": scope}
    rows = []
    for b in batches:
        rows.append({**base, "kind": "Cstar", "batch": b, "context": rc.decision_context("throughput", model_name, b, n, set_name, 2.0, published)})
        rows.append({**base, "kind": "C2", "batch": b, "context": rt_real.wall_context(model_name, b)})
    for trace, label in traces:
        mean = rt.step_weighted_mean(rt_real.TRACES[trace][1]())
        for b in batches:
            cstar = rc.decision_context("throughput", model_name, b, n, set_name, 2.0, published)
            rows.append({**base, "kind": "traffic", "trace": trace, "label": label, "batch": b, "context": mean, "cstar": cstar,
                         "class": rt_real.classify("throughput", model_name, mean, b, set_name, published)})
        crossing = rt_real.crossing_batch("throughput", model_name, mean, set_name, published)
        rows.append({**base, "kind": "crossing", "trace": trace, "label": label, "batch": crossing.b_star, "context": mean, "class": "K" if crossing.b_star else None})
    return rows


# --- F3: HBM bandwidth against KV compression ------------------------------------------------------------------------


def memory_bound_speedup(rho: float, k: float, r: float) -> float:
    """S = k (1 + rho) / (1 + rho / r): HBM bandwidth factor k and KV byte reduction r while memory-bound."""
    return k * (1 + rho) / (1 + rho / r)


def switch_byte_reduction(rho: float, k: float) -> float | None:
    """r at which compression alone equals HBM alone, (1 + rho) / (1 + rho / r) = k; None if k >= 1 + rho (never)."""
    return rho * k / (1 + rho - k) if k < 1 + rho else None


def f3_rho(context: int) -> float:
    return general_ratios(ZOO[F3_MODEL], context, F3_BATCH, BF16, None, NO_SRAM).traffic_ratio


def f3_surface_rows() -> list[dict]:
    ks = [F3_K_RANGE[0] + (F3_K_RANGE[1] - F3_K_RANGE[0]) * i / (F3_SURFACE_POINTS - 1) for i in range(F3_SURFACE_POINTS)]
    rs = [F3_R_RANGE[0] * (F3_R_RANGE[1] / F3_R_RANGE[0]) ** (i / (F3_SURFACE_POINTS - 1)) for i in range(F3_SURFACE_POINTS)]
    return [{"context": c, "rho": rho, "k": k, "r": r, "speedup": memory_bound_speedup(rho, k, r)}
            for c in F3_CONTEXTS for rho in (f3_rho(c),) for k in ks for r in rs]


def f3_switch_rows(points: int = 241) -> list[dict]:
    """The switch curve r(k) of each panel, where defined (k < 1 + rho; its end is the compression ceiling of the panel)."""
    rows = []
    for c in F3_CONTEXTS:
        rho = f3_rho(c)
        for i in range(points):
            k = F3_K_RANGE[0] + (F3_K_RANGE[1] - F3_K_RANGE[0]) * i / (points - 1)
            r = switch_byte_reduction(rho, k)
            rows.append({"context": c, "rho": rho, "k": k, "r": r, "ceiling_k": 1 + rho})
    return rows


def f3_rows() -> list[dict]:
    """The designs of the grid (HBM configuration x dense KV format, no SRAM) with the step model's speedup and the closed form."""
    model = ZOO[F3_MODEL]
    configs = [c for c in hbm_configurations() if c.bandwidth >= BASELINE.hbm_bandwidth * (1 - 1e-9)]
    rows = []
    for context in F3_CONTEXTS:
        base_step = decode_step(model, context, F3_BATCH, BF16)
        base = evaluate(base_step, NO_SRAM)
        base_ratios = general_ratios(model, context, F3_BATCH, BF16, None, NO_SRAM)
        rho = base_ratios.traffic_ratio
        for kv_format, cfg in product(PHASE2_GRID.kv_formats, configs):
            step = decode_step(model, context, F3_BATCH, kv_format)
            hw = replace(NO_SRAM, hbm_bandwidth=cfg.bandwidth)
            swept = evaluate(step, hw)
            k = cfg.bandwidth / BASELINE.hbm_bandwidth
            r = base_step.kv_traffic_bytes / step.kv_traffic_bytes
            rows.append({
                "context": context, "batch": F3_BATCH, "rho": rho, "kv_format": kv_format.name, "hbm": f"{cfg.generation.name} x{cfg.stacks}",
                "k": k, "r": r, "swept_speedup": swept.throughput / base.throughput,
                "closed_form_speedup": memory_bound_speedup(rho, k, r),
                "memory_bound": swept.limiter != "compute" and base.limiter != "compute",
                "class": ("baseline" if kv_format is BF16 else "kv") if cfg == BASELINE_HBM else "hbm" if kv_format is BF16 else "combined",
            })
    return rows


# --- F4, page reuse: share of the KV reads served on chip against the on-chip capacity ---------------------------------

F4_OVERLAP_DATA = Path(__file__).resolve().parents[2] / "data" / "measurements" / "page_overlap.csv"
F4_REUSE_TECH = "sram-3d"
F4_REUSE_MIB = tuple(64.0 * 2 ** (i / 8) for i in range(65))  # 64 MiB to 16 GiB per chip
F4_GAINS = (1.02, 1.05, 1.10, 1.20)


def f4_overlap_band(path: Path = F4_OVERLAP_DATA) -> tuple[float, float, float]:
    """(lowest, mean, highest) mean overlap o over the headline rows of the measured page overlap (`page_overlap.csv`)."""
    values = [float(r["mean_o"]) for r in read_csv(path) if r["headline"] == "True"]
    return min(values), sum(values) / len(values), max(values)


def f4_reuse_tables(model_name: str = F4_MODEL, context: int = F4_CONTEXT, batch: int = F4_BATCH, budget: int = F4_BUDGET,
                    tech: str = F4_REUSE_TECH, mibs: tuple[float, ...] = F4_REUSE_MIB, gains: tuple[float, ...] = F4_GAINS) -> tuple[list[dict], list[dict], list[dict]]:
    """Read-set cache on the workload of F4 (`ttf.read_set_cache_bound`, at peak bandwidth, over no tier 0). Three tables:

    - the share h of the KV reads served on chip and the gain G against the on-chip capacity per chip, for the capacity bound
      min(1, Cap / K) and for the read-set cache at the lowest, the mean and the highest measured overlap;
    - for each target gain, the share h(G) that reaches it, the capacity at which the capacity bound allows that share, and the
      overlap needed at the largest capacity of the grid (empty where the share is above 1 or the capacity is too small);
    - marks: the capacity of 100 mm^2 of the technology, 4 GiB, K, D + M, the overlaps, q, rho_kv and the gain at 4 GiB.
    """
    model = ZOO[model_name]
    sparsity = QuestSparsity(token_budget=budget)
    n_chips = weight_chip_count(model)
    t = ttf.traffic(model, context, batch, BF16, sparsity)
    reads = ttf.quest_reads(model, context, batch, BF16, sparsity)
    tier = tt.on_chip_tier(tech, capacity=1.0)
    q = tier.read_bandwidth / tt.main_tier(BASELINE_HBM).read_bandwidth
    o_low, o_mid, o_high = f4_overlap_band()
    overlaps = {"low": o_low, "mid": o_mid, "high": o_high}

    def bound(mib: float, o: float) -> ttf.ReadSetBound:
        return ttf.read_set_cache_bound(reads, o, mib * MIB * n_chips, q, t.rho_kv, t.rho_rec)

    curve = []
    for mib in mibs:
        share = min(1.0, mib * MIB * n_chips / reads.total)
        row = {"mib": mib, "share_capacity": share, "gain_capacity": ttf.hot_kv_gain(share, t.rho_kv, t.rho_rec, q)}
        for name, o in overlaps.items():
            b = bound(mib, o)
            row[f"share_{name}"], row[f"gain_{name}"] = b.share, b.gain
        curve.append(row)
    targets = []
    for g in gains:
        share = ttf.hot_kv_share_for_gain(g, t.rho_kv, t.rho_rec, q)
        need = ttf.read_set_cache_overlap_for_gain(g, reads, mibs[-1] * MIB * n_chips, q, t.rho_kv, t.rho_rec)
        targets.append({"gain": g, "share": share, "capacity_mib": None if share is None else share * reads.total / MIB / n_chips,
                        "overlap_needed_at_largest": need})
    four = bound(4096.0, o_mid)
    marks = {"area_100mm2_mib": tt.on_chip_tier(tech, area_mm2=F4_AREA_BUDGET_MM2).capacity / MIB, "four_gib_mib": 4096.0,
             "kv_reads_mib": reads.total / MIB / n_chips, "dense_plus_metadata_mib": (reads.window + reads.dense + reads.metadata) / MIB / n_chips,
             "overlap_low": o_low, "overlap_mid": o_mid, "overlap_high": o_high, "q": q, "rho_kv": t.rho_kv,
             "share_at_4gib": four.share, "gain_at_4gib": four.gain, "gain_at_area_100mm2": bound(tt.on_chip_tier(tech, area_mm2=F4_AREA_BUDGET_MM2).capacity / MIB, o_mid).gain}
    return curve, targets, [{"name": k, "value": v} for k, v in marks.items()]


# --- F5: model breadth -------------------------------------------------------------------------------------------------


def f5_rows(models: tuple[str, ...] = rc.PHASE2_MODELS) -> list[dict]:
    """Per model and batch size (BF16 weights, one weight-holding chip group): C1 (rho = 1), C2 (capacity wall), C* of the
    constraint sets of `F5_SETS` (throughput ranking, every KV design of the grid) and rho at `F5_CONTEXT` tokens."""
    bf16 = tuple(rc.PRECISIONS[:1])
    intervals = [r for r in rc.interval_rows(models) if r["weights"] == "BF16" and r["batch"] in F5_BATCHES]
    decisions = {}
    for name in models:
        for d in rc._model_decisions(name):
            decisions[(d["model"], d["weights"], d["batch"], d["constraint_set"])] = d
    rows = []
    for r in intervals:
        name, batch = r["model"], r["batch"]
        ratios = general_ratios(ZOO[name], F5_CONTEXT, batch, hw=replace(NO_SRAM, n_chips=r["chips"]))
        row = {"model": name, "architecture": architecture(name), "moe": ZOO[name].moe is not None, "batch": batch, "chips": r["chips"],
               "C1": r["C1"], "C2": r["C2"], "kv_regime_exists": r["kv_regime_exists"], "absent_cause": r["absent_cause"],
               "rho_at_context": ratios.traffic_ratio, "context": F5_CONTEXT, "fits_at_context": ratios.fits}
        for set_name in F5_SETS:
            d = decisions[(name, bf16[0][0], batch, set_name)]
            row[f"k_{set_name}"] = d["k"]
            row[f"C_star_{set_name}"] = d["C_star"]
        row["C3_FP8_KV"] = decisions[(name, bf16[0][0], batch, F5_SETS[0])]["C3_FP8_KV"]
        rows.append(row)
    return rows


# --- F6: Pareto fronts of throughput against added area ----------------------------------------------------------------


def intervention_class(interventions: str) -> str:
    """Class of a design of `phase3.sweep_workload3`: the single intervention, 'combined' for several, 'baseline' for none."""
    if interventions == "none":
        return "baseline"
    return interventions if interventions in F6_SINGLE else "combined"


def pareto_area_throughput(points: list[tuple[float, float]]) -> list[bool]:
    """Whether each (area, throughput) point is on the front: no other point has at most the area and at least the throughput
    with one of the two strictly better. Equal points are all kept."""
    on_front = [False] * len(points)
    best, last = -math.inf, None
    for i in sorted(range(len(points)), key=lambda i: (points[i][0], -points[i][1])):
        if points[i][1] > best:
            best, last = points[i][1], points[i]
            on_front[i] = True
        elif points[i] == last:
            on_front[i] = True
    return on_front


def f6_rows(model_name: str = F6_MODEL, workloads: tuple[tuple[str, int, int], ...] = F6_WORKLOADS, grid: phase3.Phase3Grid | None = None) -> list[dict]:
    """The feasible designs of one workload per regime (every design of the Phase 3 grid), thinned to the distinct
    (class, area, throughput, energy) values (two significant digits; the front at six), with the Pareto front of throughput against
    charged area and the baseline design."""
    grid = grid or phase3.Phase3Grid()
    model = ZOO[model_name]
    rows = []
    for regime, context, batch in workloads:
        base = phase3.baseline_row(model, context, batch, grid)
        designs = [r for r in phase3.sweep_workload3(model, context, batch, grid) if r["feasible"]]
        front = pareto_area_throughput([(r["area_charged_mm2"], r["throughput"]) for r in designs])
        seen = set()
        for r, on_front in zip(designs, front):
            cls = intervention_class(r["interventions"])
            digits = 6 if on_front else 2
            key = (cls, float(f"{r['area_charged_mm2']:.{digits}g}"), float(f"{r['throughput']:.{digits}g}"), float(f"{r['energy_per_token_mj']:.{digits}g}"))
            if key in seen:
                continue
            seen.add(key)
            row = {"regime": regime, "model": model_name, "context": context, "batch": batch, "class": cls,
                   "area_charged_mm2": r["area_charged_mm2"], "throughput": r["throughput"], "energy_per_token_mj": r["energy_per_token_mj"],
                   "pareto": on_front, "baseline": False, "baseline_feasible": base["feasible"]}
            if on_front:  # the design is spelled out for the front only
                row.update({"interventions": r["interventions"], "placement": r["placement"], "on_chip": r["on_chip"], "sram_mib": r["sram_mib"],
                            "hbm": f"{r['hbm_generation']} x{r['hbm_stacks']}", "capacity_tier": r["capacity_tier"], "kv_format": r["kv_format"],
                            "sparsity_budget": r["sparsity_budget"]})
            rows.append(row)
        rows.append({
            "regime": regime, "model": model_name, "context": context, "batch": batch, "class": "baseline", "interventions": "none",
            "area_charged_mm2": base["area_charged_mm2"], "throughput": base["throughput"], "energy_per_token_mj": base["energy_per_token_mj"],
            "pareto": False, "baseline": True, "baseline_feasible": base["feasible"],
        })
    return rows


# --- F7: capacity tier --------------------------------------------------------------------------------------------------


def f7_grid() -> phase3.Phase3Grid:
    """The Phase 3 grid cut to the capacity tier: BF16 dense KV, the baseline HBM and SRAM, every capacity option."""
    return replace(phase3.Phase3Grid(), kv_formats=(BF16,), sparsity_budgets=(None,), hbm_configs=(BASELINE_HBM,), on_chip_keys=(), hot_kv=False)


def f7_rows(models: tuple[str, ...] = F7_MODELS, batches: tuple[int, ...] = F7_BATCHES, grid: phase3.Phase3Grid | None = None) -> list[dict]:
    """Designs with a capacity tier (cold-KV and, for MoE models, expert-offload placement) per model, batch and context, with the
    tokens per second per request, and the baseline (no tier) beside them; the designs of `phase3.sweep_workload3`, whose capacity
    designs exist only for steps that do not fit in the main tier."""
    grid = grid or f7_grid()
    rows = []
    for name in models:
        model = ZOO[name]
        n_chips = weight_chip_count(model, grid.bytes_per_weight)
        for batch in batches:
            for context in grid.contexts:
                base = phase3.baseline_row(model, context, batch, grid, n_chips)
                swept = phase3.sweep_workload3(model, context, batch, grid, n_chips)
                common = {"model": name, "batch": batch, "context": context, "n_chips": n_chips}
                rows.append({**common, "capacity_tier": "none", "capacity_units": 0, "placement": base["placement"], "feasible": base["feasible"],
                             "tok_s_request": base["throughput"] / batch, "kv_offloaded_share": base["kv_offloaded_share"], "limiter": base["limiter"],
                             "baseline_tok_s_request": base["throughput"] / batch, "baseline_feasible": base["feasible"]})
                for r in swept:
                    if not r["capacity_tier"]:
                        continue
                    rows.append({**common, "capacity_tier": r["capacity_tier"], "capacity_units": r["capacity_units"], "placement": r["placement"],
                                 "feasible": r["feasible"], "tok_s_request": r["throughput"] / batch, "kv_offloaded_share": r["kv_offloaded_share"],
                                 "limiter": r["limiter"], "t1_ms": r["t1_ms"], "t2_ms": r["t2_ms"],
                                 "baseline_tok_s_request": base["throughput"] / batch, "baseline_feasible": base["feasible"]})
    return rows


def f7_wall_rows(models: tuple[str, ...] = F7_MODELS, batches: tuple[int, ...] = F7_BATCHES, grid: phase3.Phase3Grid | None = None) -> list[dict]:
    """The capacity wall (largest context that fits) without a tier, C2, and with each capacity option, per chip group."""
    grid = grid or f7_grid()
    cap1 = BASELINE.hbm_capacity
    rows = []
    for name in models:
        model = ZOO[name]
        n_chips = weight_chip_count(model, grid.bytes_per_weight)
        for batch in batches:
            rows.append({"model": name, "batch": batch, "n_chips": n_chips, "capacity_tier": "none", "capacity_units": 0, "tier_gb": 0.0,
                         "wall": ttf.capacity_wall(model, batch, cap1, n_chips)})
            for key, units in grid.capacity:
                cap2 = tt.capacity_tier(key, units).capacity
                rows.append({"model": name, "batch": batch, "n_chips": n_chips, "capacity_tier": key, "capacity_units": units, "tier_gb": cap2 / 1e9,
                             "wall": ttf.capacity_wall(model, batch, cap1 + cap2, n_chips)})
    return rows


# --- F8: requirements and fit --------------------------------------------------------------------------------------------


def f8_rows(models: tuple[str, ...] = F8_MODELS, points: tuple[tuple[int, int], ...] = F8_POINTS, speed: float = F8_SPEED,
            output: int = F8_OUTPUT, years: float = DEVICE_LIFETIME_YEARS) -> list[dict]:
    """The fit matrix of Phase 3 (data class x technology x measure) with the margin of each cell, the tier configuration it is
    evaluated in and the binding measure of the pair.

    The margin is what the technology provides over what the class needs (above 1 passes) on the five measures that pass or fail:
    read and write bandwidth, capacity, endurance and granularity (the share of the peak that reads of the class's access size reach,
    over the 90 % threshold). The binding measure of a pair is the one with the smallest of these margins. Retention never fails (the
    technology holds, refreshes or rewrites the data, `outcome`); its row carries the ratio of the technology's retention to the
    requirement, and the error-rate row the raw bit-error rate in `raw_ber`, with no margin.
    """
    worst, cells = fit_matrix.matrix(models, points, speed, output, years)
    tech = {t.key: t for t in TECHNOLOGIES}
    deciding = (fit_matrix.READ, fit_matrix.WRITE, fit_matrix.CAPACITY, fit_matrix.GRANULARITY, fit_matrix.ENDURANCE)
    rows = []
    for (cls, key), by_measure in cells.items():
        t = tech[key]
        _, config = fit_matrix.tier(t)
        margins = {m: (c.margin / fit_matrix.GRANULARITY_SHARE if m == fit_matrix.GRANULARITY else c.margin) for m, c in by_measure.items()
                   if m in deciding and c.margin is not None}
        binding = min(margins, key=margins.get) if margins else None
        for m in fit_matrix.MEASURES:
            c = by_measure[m]
            rows.append({
                "data_class": cls, "technology": key, "tier": t.tier, "configuration": config, "measure": m,
                "passed": c.passed, "margin": margins.get(m, c.margin if m == fit_matrix.RETENTION else None), "outcome": c.text,
                "raw_ber": c.margin if m == fit_matrix.ERRORS else None, "binding": m == binding,
                "requirement": f8_requirement(worst[cls], m),
            })
    return rows


def f8_requirement(w: fit_matrix.Worst, measure: str) -> float | None:
    """The most demanding per-chip requirement of the class on `measure`, in the unit of the measure."""
    return {fit_matrix.READ: w.read, fit_matrix.WRITE: w.write, fit_matrix.CAPACITY: w.capacity, fit_matrix.GRANULARITY: w.granularity,
            fit_matrix.ENDURANCE: w.endurance_req.writes_per_cell, fit_matrix.RETENTION: w.retention_req.retention_s}.get(measure)


# --- F11: model against measurement ----------------------------------------------------------------------------------


def f11_group(engine_class: str) -> str:
    """Engine group of a measurement: Hugging Face eager (with its CUDA-graph and FlashAttention-2 variants) or production kernels."""
    return F11_EAGER if engine_class.startswith("HF") else F11_PRODUCTION


def f11_rows(path: Path = F11_DATA) -> list[dict]:
    """Every measurement of the data file with its engine group and `plotted`: datacenter GPU, tier A or B and no flag, the points
    of the calibration (`kvroofline.memory.efficiency.CALIBRATED_EFFICIENCY`). Numbers are converted; the other columns are kept."""
    rows = []
    for r in read_csv(path):
        row = {k: (float(v) if k in ("peak_bw_TBps", "peak_tflops", "measured_step_ms", "predicted_step_ms", "eta", "rho") else
                   int(v) if k in ("batch", "context") else v) for k, v in r.items()}
        row["engine_group"] = f11_group(r["engine_class"])
        row["plotted"] = r["gpu"] in F11_DATACENTER_GPUS and r["tier"] in F11_DRAWN_TIERS and not r["flag"]
        rows.append(row)
    return rows


# --- F10: per-regime recommendation ----------------------------------------------------------------------------------


def _int(x):
    return None if x in (None, "") else int(float(x))


def interval_rows_f10(decisions: list[dict], intervals: list[dict], models: tuple[str, ...] = tuple(m for m, _ in F10_MODELS)) -> list[dict]:
    """The three context intervals per model, batch, constraint set, ranking and scope, from the boundary tables.

    Below C*: [1, min(C*, C2)). From C* to min(C2, C3): [C*, min(C2, C3)), with C3 the largest of the published-range extents of
    the three KV designs of the boundary table and no C3 in the unrestricted scope. Beyond C2: [C2, inf). In the published-range
    scope the contexts from C3 to C2 follow the first interval (the winner is higher HBM bandwidth again, `tail_*`).
    """
    exists = {(r["model"], r["weights"], r["batch"]): r for r in intervals}
    rows = []
    for d in decisions:
        if d["model"] not in models or d["weights"] != F10_WEIGHTS:
            continue
        iv = exists[(d["model"], d["weights"], d["batch"])]
        c1, c2 = _int(d["C1"]), _int(d["C2"])
        c3s = [_int(d[c]) for c in C3_COLUMNS]
        c3_all = max((c for c in c3s if c is not None), default=None)
        for ranking, column in CSTAR_COLUMN.items():
            for scope, published in F2_SCOPES.items():
                cstar = _int(d[column + ("_in_range" if published else "")])
                cstar_unrestricted = _int(d[column])
                c3 = c3_all if published else None
                common = {
                    "ranking": ranking, "constraint_set": d["constraint_set"], "scope": scope, "model": d["model"], "batch": d["batch"],
                    "chips": d["chips"], "k": d["k"], "C1": c1, "Cstar": cstar, "C2": c2, "C3": c3,
                    "C3_FP8_KV": c3s[0], "C3_INT4_KV": c3s[1], "C3_Quest2048": c3s[2],
                    "kv_regime_exists": iv["kv_regime_exists"], "absent_cause": iv["absent_cause"],
                }
                wall = math.inf if c2 is None else c2
                first_hi = min(math.inf if cstar is None else cstar, wall)
                tail = published and cstar is not None and c3 is not None and c3 < wall
                rows.append({**common, "interval": INTERVALS[0], "lo": 1, "hi": None if first_hi == math.inf else first_hi,
                             "status": "present" if first_hi > 1 else "empty", "empty_cause": None if first_hi > 1 else "C* = 1",
                             "tail_lo": c3 if tail else None, "tail_hi": c2 if tail else None,
                             "first": "HBM bandwidth" if ranking != "energy" else "HBM generation",
                             "then": "KV compression" if cstar is not None and cstar < wall else None})
                if cstar is None:
                    cause = EMPTY_NEVER if not published else (
                        EMPTY_NO_IN_RANGE if c3 is None or cstar_unrestricted is None or c3 >= cstar_unrestricted else EMPTY_C3)
                    row2 = {"lo": None, "hi": None, "status": "empty", "empty_cause": cause}
                else:
                    hi = min(wall, math.inf if c3 is None else c3)
                    if cstar >= wall:
                        row2 = {"lo": cstar, "hi": c2, "status": "empty", "empty_cause": EMPTY_C2}
                    elif hi <= cstar:
                        row2 = {"lo": cstar, "hi": c3, "status": "empty", "empty_cause": EMPTY_C3}
                    else:
                        row2 = {"lo": cstar, "hi": None if hi == math.inf else hi, "status": "present", "empty_cause": None}
                rows.append({**common, "interval": INTERVALS[1], **row2,
                             "first": "KV compression" if row2["status"] == "present" else None,
                             "then": "HBM bandwidth" if row2["status"] == "present" else None})
                rows.append({**common, "interval": INTERVALS[2], "lo": c2, "hi": None,
                             "status": "present" if c2 is not None else "absent",
                             "empty_cause": None if c2 is not None else "every context fits",
                             "first": CAPACITY_FIRST if c2 is not None else None, "then": CAPACITY_THEN if c2 is not None else None})
    return rows


def _flag(x: str) -> bool | None:
    return None if x == "" else x == "True"


def add_shares(rows: list[dict], cells: list[dict]) -> None:
    """Add `share_follow`, `followed` and `tested` to the interval rows: the cells of the direction check of the model (all batches).

    Below C* and from C* up: the Phase 2 cells of the model on its chip count, the side of C* they lie on, outside the capacity-bound
    regime. Beyond C2: the capacity-bound cells of Phase 3, which includes the capacity tier in the prediction.
    """
    groups: dict = {}
    for c in cells:
        key = (c["family"], c["model"], int(c["n_chips"]), c["constraint_set"], c["ranking"], c["scope"])
        groups.setdefault(key, []).append(c)
    for row in rows:
        if row["interval"] == INTERVALS[2]:
            family, pick = "Phase 3", lambda c: c["regime"] == rc.CAPACITY
        else:
            side = rc.SIDES[row["interval"] == INTERVALS[1]]
            family, pick = "Phase 2", lambda c, side=side: c["side"] == side
        pool = [c for c in groups.get((family, row["model"], int(row["chips"]), row["constraint_set"], row["ranking"], row["scope"]), []) if pick(c)]
        tested = [c for c in pool if _flag(c["agree"]) is not None]
        followed = sum(_flag(c["agree"]) for c in tested)
        row.update({"cells": len(pool), "tested": len(tested), "followed": followed, "share_follow": followed / len(tested) if tested else None})


def worked_label(r: dict) -> str:
    """Short name of a worked configuration from its row: HBM, capacity tier and on-chip tier if it differs from the baseline SRAM."""
    parts = [f"{r['hbm_generation']} x{r['hbm_stacks']}"]
    if r["capacity_tier"]:
        parts.append(f"{r['capacity_tier']} x{r['capacity_units']}")
    if r["on_chip"] != "sram" or float(r["on_chip_mib"]) != 37.5:
        parts.append(f"{r['on_chip']} {float(r['on_chip_mib']):g} MiB")
    return " + ".join(parts) + (", quantized KV" if r["quantized_kv"] == "True" else "")


def f10_worked_rows(shared: list[dict]) -> list[dict]:
    return [{"constraint_set": r["constraint_set"], "ranking": r["ranking"], "scope": r["scope"], "regime": r["regime"],
             "config": r["config"], "label": worked_label(r), "worst_loss": float(r["worst_loss"]), "median_loss": float(r["median_loss"]),
             "workloads": int(r["counted"]), "fit_share": float(r["fit_share"]), "first_interventions": r["first_interventions"]}
            for r in shared if r["model"] == "(all models)"]


def pareto(points: list[tuple[float, float]]) -> list[bool]:
    """Whether each (fit share, worst loss) point is on the frontier: no other point fits at least as many with a loss at most as large."""
    return [not any((q[0] >= p[0] and q[1] <= p[1]) and q != p for q in points) for p in points]


def f10_frontier_rows(frontier: list[dict]) -> list[dict]:
    rows = []
    for key in sorted({(r["constraint_set"], r["ranking"], r["scope"]) for r in frontier}):
        group = [r for r in frontier if r["model"] == "(all models)" and r["group"] == "shared across models"
                 and (r["constraint_set"], r["ranking"], r["scope"]) == key and r["worst_loss"] != ""]
        flags = pareto([(float(r["fit_share"]), float(r["worst_loss"])) for r in group])
        rows += [{"constraint_set": key[0], "ranking": key[1], "scope": key[2], "capacity_option": r["capacity_option"],
                  "fit_first": _flag(r["fit_first"]), "label": worked_label(r), "fit_share": float(r["fit_share"]),
                  "worst_loss": float(r["worst_loss"]), "median_loss": float(r["median_loss"]), "workloads": int(r["counted"]),
                  "on_frontier": on} for r, on in zip(group, flags)]
    return rows


def f10_tables(results_dir: Path = RESULTS_DIR) -> tuple[list[dict], list[dict], list[dict]]:
    models = tuple(m for m, _ in F10_MODELS)
    intervals = rc.interval_rows(models)
    decisions = rc.decision_rows(intervals, models)
    rows = interval_rows_f10(decisions, intervals)
    add_shares(rows, read_csv(results_dir / "direction_cells.csv"))
    worked = f10_worked_rows(read_csv(results_dir / "worked_config_shared_models.csv"))
    frontier = f10_frontier_rows(read_csv(results_dir / "worked_config_capacity_frontier.csv"))
    return rows, worked, frontier


# --- driver ----------------------------------------------------------------------------------------------------------


def build(figure: str, out: Path = OUT_DIR, results_dir: Path = RESULTS_DIR) -> list[Path]:
    """Write the CSVs of one figure to `out`; returns the paths."""
    tables = {
        "F1": lambda: {"F1": f1_rows()},
        "F2": lambda: {"F2": f2_rows(capacity_wins=f2_capacity_wins(read_csv(results_dir / "direction_cells.csv"))), "F2_lines": f2_line_rows(), "F2_traffic": f2_traffic_rows()},
        "F3": lambda: {"F3": f3_rows(), "F3_surface": f3_surface_rows(), "F3_switch": f3_switch_rows()},
        "F4": lambda: dict(zip(("F4", "F4_gains", "F4_marks"), f4_reuse_tables())),
        "F5": lambda: {"F5": f5_rows()},
        "F6": lambda: {"F6": f6_rows()},
        "F7": lambda: {"F7": f7_rows(), "F7_walls": f7_wall_rows()},
        "F8": lambda: {"F8": f8_rows()},
        "F10": lambda: dict(zip(("F10", "F10_worked", "F10_frontier"), f10_tables(results_dir))),
        "F11": lambda: {"F11": f11_rows()},
    }[figure]()
    paths = []
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
        paths.append(out / f"{name}.csv")
    return paths


def _build_job(args) -> list[Path]:
    return build(*args)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=FIGURES, default=list(FIGURES), metavar="FIG", help=f"figures (default: all of {', '.join(FIGURES)})")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes, one figure each (default: 1)")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help=f"output directory (default: {OUT_DIR})")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR, help=f"directory of the Phase 5 results read by F10 (default: {RESULTS_DIR})")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    jobs = [(figure, args.out, args.results) for figure in args.only]
    if args.jobs > 1:
        with ProcessPoolExecutor(min(args.jobs, len(jobs))) as ex:
            written = list(ex.map(_build_job, jobs))
    else:
        written = [_build_job(job) for job in jobs]
    for path in (p for paths in written for p in paths):
        print(f"wrote {path}")
    print(f"{time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
