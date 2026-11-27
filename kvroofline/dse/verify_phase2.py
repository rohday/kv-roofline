"""Verification of Phase 2 (Phase 2 plan, Section 8): the generalized closed forms against the generalized model.

Run from the repository root:

    python -m kvroofline.dse.verify_phase2            # report, a few minutes
    python -m kvroofline.dse.verify_phase2 --check    # the same, exit status 1 if any check fails
    python -m kvroofline.dse.verify_phase2 --models Llama-3-8B DeepSeek-V3

Sections, by item of plan Section 8 (item 1, regression, is the snapshot comparison of `scripts/regression/`):

    limiting cases (2)   the limits the generalized model must reduce to; MLA absorption against the unabsorbed form
    parameters (3)       parameters counted from each configuration against the checkpoint totals
    transcription (4)    every grid workload of every model (5 KV formats, dense and 3 Quest budgets, BF16 and FP8 weights,
                         plain and speculative decoding, every HBM bandwidth of the grid, no SRAM tier) recomputed from
                         `general_ratios` and compared with `evaluate`: rho, phi, I, fits and throughput. Agreement shows the
                         closed forms are transcribed correctly; it does not test the model.
    independent (4)      C1 by bisection on `decode_step` bytes, C2 against the model's capacity check just inside and outside
                         the wall, and the compute-bound intervals against the model's limiter at contexts off the grid
    collapse (5)         speedup of each KV format against the Phase 1 curve (1 + rho) / (1 + rho / r) with the nominal r,
                         and against the general form (1 + rho) / (1 + rho_kv / r + rho_rec) with the exact r; the spread of
                         the Phase 1 curve is attributed to its cause per cell
    switch point (6)     winner of every contested cell of the throughput maps (both HBM and KV designs allowed) against the
                         prediction rho_kv > rho* = (k - 1)(1 + rho_rec) / (1 - k / r), with k the largest HBM factor allowed and
                         r the byte reduction of the best KV design; each disagreement is attributed
    per-class record (7) bytes read and footprints of the data classes against the step totals, for every workload above
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from kvroofline.analysis.general import (
    C_MAX,
    capacity_context,
    compute_bound_intervals,
    crossover_context,
    general_ratios,
)
from kvroofline.analysis.general_ceilings import switch_point, traffic_split
from kvroofline.dse.maps import Selection
from kvroofline.dse.phase2 import CONSTRAINT_SETS, PHASE2_GRID, model_maps, weight_chip_count
from kvroofline.dse.select import IN_RANGE
from kvroofline.evidence.compression_range import published_range_label_for_model
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.hierarchical_roofline import evaluate, fits_in_hbm
from kvroofline.workload import ALL_KV_FORMATS, BF16, FP8, INT2_KIVI, INT4, INT8, QuestSparsity, SpeculativeDecoding, decode_step
from kvroofline.workload.model_params import ATTENTION, RECURRENT, LayerGroup, MoESpec, ModelConfig
from kvroofline.workload.model_zoo import CONFIG_DIR, PHASE2_MODELS, ZOO

NO_SRAM = replace(BASELINE, sram_capacity=0.0)
TOL = 1e-9  # relative tolerance of the transcription and per-class checks
NEAR_TIE = 0.02  # winners within 2 % are near ties
NOMINAL_R = {"FP8": 2.0, "INT8": 2.0, "INT4": 4.0, "INT2-KIVI": 8.0}


@dataclass
class Check:
    section: str
    name: str
    passed: bool
    detail: str


def rel(a: float, b: float) -> float:
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b))


# --- limiting cases (plan Section 8, item 2) ---------------------------------------------------------------------


def _same_step(a, b) -> bool:
    keys = ("weight_bytes", "weight_capacity_bytes", "kv_traffic_bytes", "kv_footprint_bytes", "state_traffic_bytes",
            "state_footprint_bytes", "flops")
    return all(rel(getattr(a, k), getattr(b, k)) < 1e-12 for k in keys)


def limiting_cases() -> list[Check]:
    out = []
    llama, mistral, jamba = ZOO["Llama-3-8B"], ZOO["Mistral-7B-v0.1"], ZOO["Jamba-v0.1"]
    # MoE with E = k = 1: the expert is always read, so the model equals the dense model of the same size
    moe = replace(llama, groups=(LayerGroup(32, ATTENTION, 32, 8, 128),), moe=MoESpec(1, 1, 5e9))
    ok = all(_same_step(decode_step(moe, c, b), decode_step(llama, c, b)) for c in (512, 32768) for b in (1, 64))
    out.append(Check("limits", "MoE with E = k = 1 equals the dense model", ok, "Llama-3-8B with 5e9 parameters in one expert"))
    # a window at least as long as the context equals global attention
    (g,) = mistral.layer_groups
    unwindowed = replace(mistral, groups=(replace(g, window=None),))
    ok = all(_same_step(decode_step(mistral, c, 4), decode_step(unwindowed, c, 4)) for c in (128, 1024, g.window))
    ok &= decode_step(mistral, 4 * g.window, 4).kv_footprint_bytes < decode_step(unwindowed, 4 * g.window, 4).kv_footprint_bytes
    out.append(Check("limits", "window >= context equals global attention", ok, f"Mistral-7B-v0.1, window {g.window}"))
    # GQA with H_KV = H_Q equals MHA: I_kv = H / H_KV / s = 1 / s
    mha = replace(llama, n_kv_heads=32)
    r = general_ratios(mha, 8192, 1)
    ok = rel(r.kv_intensity, 1.0) < 1e-12 and rel(decode_step(mha, 8192, 1).kv_traffic_bytes, 4 * decode_step(llama, 8192, 1).kv_traffic_bytes) < 1e-12
    out.append(Check("limits", "GQA with H_KV = H_Q is MHA (I_kv = 1/s, 4x the KV of 8 KV heads)", ok, f"I_kv = {r.kv_intensity:.3f}"))
    # a hybrid whose recurrent layers hold no state equals its attention-only counterpart
    no_state = replace(jamba, groups=tuple(replace(x, state_elems=0) if x.kind == RECURRENT else x for x in jamba.layer_groups))
    kept = tuple(x for x in jamba.layer_groups if x.kind != RECURRENT)
    attention_only = replace(jamba, groups=kept, n_layers=sum(x.n_layers for x in kept))
    a, b = decode_step(no_state, 32768, 16), decode_step(attention_only, 32768, 16)
    ok = a.state_footprint_bytes == 0 and all(rel(getattr(a, k), getattr(b, k)) < 1e-12 for k in ("weight_bytes", "kv_traffic_bytes", "kv_footprint_bytes", "flops_attn"))
    out.append(Check("limits", "hybrid without recurrent state equals its attention layers alone", ok, "Jamba-v0.1"))
    # speculative decoding with n = 0 equals plain decoding; p_w = 2 is BF16
    ok = all(_same_step(decode_step(ZOO[n], 8192, 8, speculative=SpeculativeDecoding(0, 0.8)), decode_step(ZOO[n], 8192, 8)) for n in ("Llama-3-8B", "DeepSeek-V3", "Jamba-v0.1"))
    out.append(Check("limits", "speculative decoding with n = 0 equals plain decoding", ok, "Llama-3-8B, DeepSeek-V3, Jamba-v0.1"))
    ok = all(_same_step(decode_step(ZOO[n], 8192, 8, BF16, None, 2.0), decode_step(ZOO[n], 8192, 8)) for n in PHASE2_MODELS)
    out.append(Check("limits", "weights at p_w = 2 equal BF16 weights", ok, "every model"))
    # MLA: absorbed attention FLOPs per cached token against the unabsorbed form
    cfg = json.loads((CONFIG_DIR / "DeepSeek-V3.json").read_text(encoding="utf-8"))
    H, dc, dr, dn, dv = cfg["num_attention_heads"], cfg["kv_lora_rank"], cfg["qk_rope_head_dim"], cfg["qk_nope_head_dim"], cfg["v_head_dim"]
    (lat,) = ZOO["DeepSeek-V3"].layer_groups
    absorbed = H * (4 * dc + 2 * dr)
    core = H * (2 * (dn + dr) + 2 * dv)  # scores and value sum on the up-projected keys and values
    up = 2 * dc * H * (dn + dv)  # up-projection of each cached latent to keys and values, per token
    ok = lat.latent_flops_per_token == absorbed and absorbed < core + up
    out.append(Check("limits", "MLA with absorption: same attention, projections moved to the query side", ok,
                     f"DeepSeek-V3 per cached token and layer: absorbed {absorbed:,} FLOPs (scores and value sum on the {dc}-dim "
                     f"latent); unabsorbed {core:,} on up-projected heads + {up:,} to up-project the latent, {(core + up) / absorbed:.0f}x more"))
    return out


# --- parameter counts (item 3) -----------------------------------------------------------------------------------


def parameter_checks() -> list[Check]:
    derived = json.loads((CONFIG_DIR / "_derived.json").read_text(encoding="utf-8"))
    diffs = {d["name"]: d["diff_vs_safetensors"] for d in derived if d.get("diff_vs_safetensors") is not None}
    exact = [n for n, d in diffs.items() if abs(d) < 1e-4]
    other = {n: d for n, d in diffs.items() if abs(d) >= 1e-4}
    detail = f"{len(exact)} of {len(diffs)} configurations equal the checkpoint total; differences " + ", ".join(
        f"{n} {d:+.2%}" for n, d in sorted(other.items())) + " (non-language-model parts, docs/phase2-model-configs.md)"
    return [Check("parameters", "parameters from each configuration against the checkpoint totals", all(abs(d) < 0.15 for d in diffs.values()), detail)]


# --- transcription and per-class record (items 4 and 7) ------------------------------------------------------------


def transcription(models: list[str]) -> list[Check]:
    bandwidths = sorted({c.bandwidth for c in PHASE2_GRID.hbm_configs})
    worst = defaultdict(float)
    count = mismatched_fit = 0
    class_read = class_store = 0.0
    for name in models:
        m = ZOO[name]
        for spec in (None, SpeculativeDecoding(3, 0.8)):
            for bpw in (2.0, 1.0):
                n = weight_chip_count(m, bpw) or 8
                for context in PHASE2_GRID.contexts:
                    for batch in PHASE2_GRID.batches:
                        for kv_format in ALL_KV_FORMATS.values():
                            for budget in (None, 1024, 2048, 4096):
                                sparsity = QuestSparsity(budget) if budget else None
                                step = decode_step(m, context, batch, kv_format, sparsity, bpw, spec)
                                read = sum(r.bytes_read for r in step.data_classes)
                                stored = sum(r.footprint_bytes for r in step.data_classes)
                                # the state is read once and written once (S each): bytes read are W + K + S
                                class_read = max(class_read, rel(read, step.weight_bytes + step.kv_traffic_bytes + step.state_footprint_bytes))
                                class_store = max(class_store, rel(stored, step.weight_capacity_bytes + step.kv_footprint_bytes + step.state_footprint_bytes))
                                g0 = general_ratios(m, context, batch, kv_format, sparsity, replace(NO_SRAM, n_chips=n), bpw, spec)
                                for bw in bandwidths:
                                    hw = replace(NO_SRAM, hbm_bandwidth=bw, n_chips=n)
                                    g = replace(g0, hw=hw)
                                    res = evaluate(step, hw)
                                    count += 1
                                    rho = (step.kv_traffic_bytes + step.state_traffic_bytes) / step.weight_bytes
                                    phi = (step.weight_capacity_bytes + step.kv_footprint_bytes + step.state_footprint_bytes) / (hw.hbm_capacity * n)
                                    worst["rho"] = max(worst["rho"], rel(g.traffic_ratio, rho))
                                    worst["phi"] = max(worst["phi"], rel(g.capacity_ratio, phi))
                                    worst["I"] = max(worst["I"], rel(g.intensity, step.flops / step.hbm_bytes))
                                    worst["throughput"] = max(worst["throughput"], rel(g.throughput, res.throughput))
                                    mismatched_fit += g.fits != fits_in_hbm(step, hw)
    detail = f"{count:,} designs; largest relative difference " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()) + f"; fits disagrees in {mismatched_fit}"
    return [
        Check("transcription", "general_ratios against evaluate on every design", max(worst.values()) < TOL and mismatched_fit == 0, detail),
        Check("per-class", "data classes sum to the step totals", class_read < TOL and class_store < TOL,
              f"largest relative difference: bytes read {class_read:.1e}, footprint {class_store:.1e}"),
    ]


# --- independent checks (item 4) -------------------------------------------------------------------------------------


def _bisect(predicate, lo=1.0, hi=C_MAX):
    if not predicate(hi):
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if predicate(mid) else (mid, hi)
    return hi


def independent(models: list[str]) -> list[Check]:
    c1_n = c1_bad = c2_n = c2_bad = cb_n = cb_bad = 0
    fast = replace(NO_SRAM, hbm_bandwidth=12e12)
    for name in models:
        m = ZOO[name]
        for bpw in (2.0, 1.0):
            n = weight_chip_count(m, bpw) or 8
            hw = replace(NO_SRAM, n_chips=n)
            for batch in (1, 16, 256):
                for kv_format in (BF16, FP8, INT2_KIVI):
                    def crossed(c):
                        s = decode_step(m, c, batch, kv_format, None, bpw)
                        return s.kv_traffic_bytes + s.state_traffic_bytes >= s.weight_bytes
                    got, expected = crossover_context(m, batch, kv_format, None, bpw), _bisect(crossed)
                    c1_n += 1
                    c1_bad += (got is None) != (expected is None) or (got is not None and rel(got, expected) > 1e-6)
                    wall = capacity_context(m, batch, kv_format, hw, bpw)
                    fits = lambda c: fits_in_hbm(decode_step(m, c, batch, kv_format, None, bpw), hw)  # noqa: E731
                    c2_n += 1
                    if wall is None:
                        c2_bad += not fits(C_MAX)
                    elif wall == 0:
                        c2_bad += fits(1)
                    else:
                        c2_bad += not fits(wall * (1 - 1e-6)) or fits(wall * (1 + 1e-6))
                for h in (replace(hw, hbm_bandwidth=BASELINE.hbm_bandwidth), replace(fast, n_chips=n)):
                    intervals = compute_bound_intervals(m, batch, BF16, None, h, bpw)
                    for c in (100, 1000, 3000, 30000, 300000, 3e6, 3e7):
                        inside = any(lo <= c <= hi for lo, hi in intervals)
                        cb_n += 1
                        cb_bad += (evaluate(decode_step(m, c, batch, BF16, None, bpw), h).limiter == "compute") != inside
    return [
        Check("independent", "C1 against bisection on decode_step bytes", c1_bad == 0, f"{c1_n} cases, {c1_bad} disagree"),
        Check("independent", "C2 against the capacity check of the model", c2_bad == 0, f"{c2_n} cases, {c2_bad} disagree"),
        Check("independent", "compute-bound intervals against the model's limiter", cb_bad == 0, f"{cb_n} points off the grid, {cb_bad} disagree"),
    ]


# --- collapse (item 5) ---------------------------------------------------------------------------------------------


def collapse(models: list[str]) -> tuple[list[Check], list[str]]:
    lines, worst_general = [], 0.0
    for name in models:
        m = ZOO[name]
        n = weight_chip_count(m) or 8
        hw = replace(NO_SRAM, n_chips=n)
        cells, spread, causes = 0, 0.0, Counter()
        for context in PHASE2_GRID.contexts:
            for batch in PHASE2_GRID.batches:
                base_step = decode_step(m, context, batch)
                base = evaluate(base_step, hw)
                if not base.feasible:
                    continue
                r0 = general_ratios(m, context, batch, hw=hw)
                rho_kv, rho_rec = traffic_split(r0)
                rho = r0.traffic_ratio
                for kv_format in (FP8, INT8, INT4, INT2_KIVI):
                    step = decode_step(m, context, batch, kv_format)
                    res = evaluate(step, hw)
                    measured = res.throughput / base.throughput
                    r_nom = NOMINAL_R[kv_format.name]
                    nominal = (1 + rho) / (1 + rho / r_nom)
                    r_exact = base_step.kv_traffic_bytes / step.kv_traffic_bytes if step.kv_traffic_bytes else math.inf
                    general = (1 + rho) / (1 + rho_kv / r_exact + rho_rec)
                    memory_bound = base.limiter == "hbm" and res.limiter == "hbm"
                    if memory_bound:
                        worst_general = max(worst_general, rel(measured, general))
                    cells += 1
                    dev = abs(measured / nominal - 1)
                    spread = max(spread, dev)
                    if dev > 0.01:
                        if not memory_bound:
                            causes["compute bound"] += 1
                        elif rho_rec > 0.01 * max(rho, 1e-30):
                            causes["recurrent state"] += 1
                        elif rel(r_exact, r_nom) > 0.01:
                            causes["exact r differs from nominal (metadata, full-precision window, windowed layers)"] += 1
                        else:
                            causes["other"] += 1
        lines.append(f"  {name:20s} {cells:4d} cells; largest departure from (1 + rho)/(1 + rho/r) {spread:6.1%}; "
                     + (", ".join(f"{k} {v}" for k, v in causes.most_common()) if causes else "no cell above 1 %"))
    return [Check("collapse", "memory-bound speedups equal (1 + rho)/(1 + rho_kv/r + rho_rec) with the exact r", worst_general < TOL,
                  f"largest relative difference {worst_general:.1e}")], lines


# --- switch point (item 6) -------------------------------------------------------------------------------------------


def _best_kv(m: ModelConfig, context: int, batch: int, hw, bytes_per_weight: float = 2.0, in_range: bool = False) -> tuple[float, float]:
    """Byte reduction and closed-form speedup of the best KV design (any grid format and budget) at baseline HBM.
    With `in_range` only designs inside the published accuracy range of the model's evidence family count."""
    base = general_ratios(m, context, batch, hw=hw, bytes_per_weight=bytes_per_weight)
    best_r, best_s = 1.0, 1.0
    for kv_format in PHASE2_GRID.kv_formats:
        for budget in PHASE2_GRID.sparsity_budgets:
            sparsity = QuestSparsity(budget) if budget else None
            if kv_format is BF16 and sparsity is None:
                continue
            if in_range and published_range_label_for_model(kv_format, sparsity, context, m.name) not in IN_RANGE:
                continue
            g = general_ratios(m, context, batch, kv_format, sparsity, hw, bytes_per_weight)
            s = g.throughput / base.throughput
            if s > best_s:
                best_r, best_s = base.kv_traffic / g.kv_traffic if g.kv_traffic else math.inf, s
    return best_r, best_s


def switch_points(models: list[str]) -> tuple[list[Check], list[str]]:
    agree = total = 0
    causes, others, lines = Counter(), Counter(), []
    for name in models:
        m = ZOO[name]
        maps = model_maps(m, (Selection(),))
        for (set_name, n), by_selection in maps.items():
            (rm,) = by_selection.values()
            k = max(rm.bandwidths_tbs) * 1e12 / BASELINE.hbm_bandwidth
            hw = replace(NO_SRAM, n_chips=n)
            for (_, context, batch), cell in rm.cells.items():
                if cell.design is None or cell.needed_to_fit:
                    continue
                if cell.winner not in ("hbm", "kv"):
                    others[cell.winner] += 1
                    continue
                r0 = general_ratios(m, context, batch, hw=hw)
                rho_kv, rho_rec = traffic_split(r0)
                r, s_kv = _best_kv(m, context, batch, hw)
                star = switch_point(k, r, rho_rec)
                predicted = "kv" if star is not None and rho_kv > star else "hbm"
                total += 1
                if predicted == cell.winner:
                    agree += 1
                    continue
                s_hbm = general_ratios(m, context, batch, hw=replace(hw, hbm_bandwidth=k * BASELINE.hbm_bandwidth)).throughput / r0.throughput
                design_k = cell.design["hbm_bw_tbs"] * 1e12 / BASELINE.hbm_bandwidth
                if r0.compute_bound or r0.intensity * k >= r0.ridge_point:
                    causes["compute bound at k (rho* assumes both memory-bound)"] += 1
                elif abs(s_kv / s_hbm - 1) < NEAR_TIE:
                    causes[f"near tie (closed-form speedups within {NEAR_TIE:.0%}; SRAM tier and area decide)"] += 1
                elif cell.winner == "kv" and design_k < 1.001:
                    causes["HBM design limited below k by the area budget or power"] += 1
                else:
                    causes["other"] += 1
        lines.append(f"  {name:20s} cumulative: {agree} of {total} contested cells agree")
    detail = f"{agree} of {total} cells ({agree / total:.1%}) agree; disagreements: " + (
        ", ".join(f"{v} {k}" for k, v in causes.most_common()) or "none") + "; cells won by other classes: " + (
        ", ".join(f"{v} {k}" for k, v in others.items()) or "none")
    return [Check("switch point", "winner against rho_kv > rho*, every disagreement attributed", causes["other"] == 0, detail)], lines


# --- report ----------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(PHASE2_MODELS), choices=PHASE2_MODELS, metavar="MODEL")
    parser.add_argument("--check", action="store_true", help="exit with status 1 if any check fails")
    args = parser.parse_args(argv)
    models = args.models
    checks = limiting_cases() + parameter_checks() + transcription(models) + independent(models)
    collapse_checks, collapse_lines = collapse(models)
    switch_checks, switch_lines = switch_points(models)
    checks += collapse_checks + switch_checks
    section = None
    for c in checks:
        if c.section != section:
            section = c.section
            print(f"\n== {section}")
        print(f"  [{'pass' if c.passed else 'FAIL'}] {c.name}: {c.detail}")
    print("\n== collapse per model (Phase 1 curve with the nominal r; cells above 1 % by cause)")
    print("\n".join(collapse_lines))
    print("\n== switch point per model")
    print("\n".join(switch_lines))
    failed = [c for c in checks if not c.passed]
    print(f"\n{len(checks) - len(failed)} of {len(checks)} checks pass")
    return 1 if failed and args.check else 0


if __name__ == "__main__":
    sys.exit(main())
