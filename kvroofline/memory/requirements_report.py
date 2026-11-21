"""Markdown tables of the Phase 3 requirements and the endurance and retention fit (docs/phase3-requirements.md).

`render()` returns the document; scripts/requirements/report.py writes it, and a test checks the file is current.
"""

from __future__ import annotations

import math

from kvroofline.memory.requirements import (
    DEVICE_LIFETIME_YEARS,
    DEVICE_LIFETIMES_YEARS,
    HOLDS,
    OUTPUT_LENGTHS,
    REFRESH,
    REFRESHED,
    SPEED_TARGETS,
    TOLERATED_BER,
    ClassRequirement,
    fit,
    kv_min_context,
    requirements,
)
from kvroofline.memory import fit_matrix as fm
from kvroofline.memory.technologies import TECHNOLOGIES, YEAR_S
from kvroofline.memory.technology_report import cell, fmt, fmt_time
from kvroofline.workload import BF16, INT2_KIVI, KVFormat, decode_step
from kvroofline.workload.analytical_decode import DATA_CLASSES, KV_GLOBAL, KV_LATENT, KV_WINDOW, RECURRENT_STATE
from kvroofline.workload.model_zoo import ZOO

# Reference subset of the plan (Section 7, item 3)
REFERENCE_MODELS = ("Llama-3-8B", "Llama-3-70B", "gpt-oss-120b", "DeepSeek-V3", "Qwen3-Next-80B-A3B")
# Operating points (context, batch): one short request, a large batch, a long context
OPERATING_POINTS = ((4096, 1), (8192, 64), (131072, 4))
SPEED = 50.0  # tokens per second per request, the reference speed target
OUTPUT = 1024  # output tokens per request, the reference output length

CLASS_TITLES = {
    "weights": "Dense and shared weights",
    "experts_active": "Active experts",
    "experts_inactive": "Inactive experts",
    "kv_global": "Global KV",
    "kv_window": "Windowed KV",
    "kv_latent": "MLA latent",
    "recurrent_state": "Recurrent state",
}
GB = 1e9


def fmt_bytes(x: float | None) -> str:
    if x is None:
        return "—"
    for unit, size in (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if x >= size:
            return f"{x / size:.3g} {unit}"
    return f"{x:.0f} B"


def fmt_retention(x: float | None) -> str:
    return "unknown" if x is None else fmt_time(x)


def step_at(model: str, context: int, batch: int, kv_format: KVFormat = BF16, output: int = OUTPUT):
    return decode_step(ZOO[model], context, batch, kv_format, output_tokens=output)


def requirement_table(reqs: tuple[ClassRequirement, ...]) -> list[str]:
    lines = [
        "| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in reqs:
        life = "deployment" if r.lifetime_steps is not None and math.isinf(r.lifetime_steps) else fmt(r.lifetime_steps)
        lines.append(
            "| "
            + " | ".join(
                cell(c)
                for c in (
                    CLASS_TITLES[r.name],
                    fmt(r.read_bandwidth / GB),
                    fmt(r.write_bandwidth / GB),
                    fmt(r.capacity_bytes / GB),
                    fmt_bytes(r.granularity_bytes),
                    life,
                    fmt_retention(r.retention_s),
                    fmt(r.writes_per_cell),
                )
            )
            + " |"
        )
    return lines


def retention_table() -> list[str]:
    """Retention needed by the classes whose lifetime ends with the request, by output length and speed target."""
    head = ["Output tokens"] + [f"{fmt(t)} tok/s" for t in SPEED_TARGETS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n in OUTPUT_LENGTHS:
        lines.append("| " + " | ".join([fmt(n)] + [fmt_time(n / t) for t in SPEED_TARGETS]) + " |")
    lines.append("| Recurrent state (one step) | " + " | ".join(fmt_time(1 / t) for t in SPEED_TARGETS) + " |")
    return lines


def writes_table(model: str, kv_format: KVFormat) -> list[str]:
    """Writes per cell of the KV class of `model` over the nominal device lifetime, by context and speed target."""
    kv = next(n for n in (KV_GLOBAL, KV_LATENT) if step_at(model, 4096, 1).data_class(n) is not None)
    head = ["Context"] + [f"{fmt(t)} tok/s" for t in SPEED_TARGETS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for context in (1024, 4096, 32768, 131072):
        step = step_at(model, context, 1, kv_format)
        by_t = [next(r for r in requirements(step, t) if r.name == kv).writes_per_cell for t in SPEED_TARGETS]
        lines.append("| " + " | ".join([fmt(context)] + [fmt(x) for x in by_t]) + " |")
    return lines


def worst_requirements(speed: float, output: int, years: float) -> dict[str, ClassRequirement]:
    """Per class, over the reference models and operating points: the requirement with the most writes per cell,
    and among equals the longest retention."""
    worst: dict[str, ClassRequirement] = {}
    for model in REFERENCE_MODELS:
        for context, batch in OPERATING_POINTS:
            for r in requirements(step_at(model, context, batch, output=output), speed, years):
                cur = worst.get(r.name)
                key = (r.writes_per_cell, r.retention_s or 0.0)
                if cur is None or key > (cur.writes_per_cell, cur.retention_s or 0.0):
                    worst[r.name] = r
    return {n: worst[n] for n in DATA_CLASSES if n in worst}


def fit_cell(f) -> str:
    ret = {HOLDS: "holds", REFRESH: "refresh"}.get(f.retention, "rewrite")
    if math.isinf(f.endurance_margin):
        end = "no wear"
    else:
        mark = "" if f.endurance_margin >= 1 else "fails "
        end = f"{mark}{fmt(f.endurance_margin)}×"
    return f"{ret}; {end}"


def fit_matrix(worst: dict[str, ClassRequirement], years: float) -> list[str]:
    techs = TECHNOLOGIES
    head = ["Class (retention, writes per cell)"] + [t.key for t in techs]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, req in worst.items():
        label = f"{CLASS_TITLES[name]} ({fmt_retention(req.retention_s)}, {fmt(req.writes_per_cell)})"
        lines.append("| " + " | ".join([label] + [fit_cell(fit(t, req, years)) for t in techs]) + " |")
    return lines


def survivors(worst: dict[str, ClassRequirement], years: float) -> list[str]:
    """One line per class: the technologies whose nominal (and low) endurance cover its writes."""
    lines = []
    for name, req in worst.items():
        fits = [fit(t, req, years) for t in TECHNOLOGIES]
        ok = [f.technology for f in fits if f.endurance_margin_low >= 1]
        nominal_only = [f.technology for f in fits if f.endurance_margin >= 1 > f.endurance_margin_low]
        failing = [f.technology for f in fits if f.endurance_margin < 1]
        text = f"- **{CLASS_TITLES[name]}**: fails on endurance: {', '.join(failing) or 'none'}"
        if nominal_only:
            text += f"; survives at the nominal but not the low endurance: {', '.join(nominal_only)}"
        lines.append(text + ".")
    return lines


def render() -> str:
    out = [
        "# Phase 3 requirements of the decode data classes",
        "",
        "**Generated** by `scripts/requirements/report.py` from `kvroofline/memory/requirements.py`, the per-class "
        "record of `kvroofline/workload/analytical_decode.py` and the technologies of "
        "`kvroofline/memory/technologies.py` (`docs/phase3-technologies.md`). Do not edit this document; regenerate it.",
        "",
        "This is step 2 of the Phase 3 plan (`docs/phase3-plan.md`, Sections 2.2, 4 item 2 and 5.5): what each data "
        "class of a decode step requires from a memory, and which technologies meet the requirements on endurance and "
        "retention. Bandwidth, energy, ECC and placement are the three-tier model of step 3.",
        "",
        "## Definitions",
        "",
        "For a speed target T (tokens per second per request) and τ tokens accepted per request per step (1 without "
        "speculative decoding), the step rate is T/τ. Per class c, with R_c, W_c and F_c the bytes read, the bytes "
        "written and the footprint of one step (all requests):",
        "",
        "- **Read and write bandwidth:** R_c T/τ and W_c T/τ.",
        "- **Capacity:** F_c.",
        "- **Granularity:** contiguous bytes per access, from the memory layout (plan, Section 11, item 2). KV read "
        "densely: keys and values in separate blocks holding a page of P tokens for all KV heads of a layer "
        "(P H_kv D_h s), or the layer's whole cache without paging, as in the tables below; latent: (d_c + d_r) s per "
        "token. With Quest: a page of one head (16 D_h s), since Quest selects pages per head. Recurrent state: the "
        "state of one request and layer; weights: a d_model × d_model matrix; experts: one matrix of one expert in one "
        "layer.",
        "- **Lifetime:** steps an entry must be held. Weights and experts: the deployment. Global KV and latent: the "
        "KV of the prompt is held for the whole decode, L_out/τ steps. Windowed KV: min(C_w, L_out)/τ steps. "
        "Recurrent state: one step.",
        "- **Retention:** the lifetime in seconds, λ_c τ/T, at most the device lifetime Y.",
        f"- **Writes per cell:** N_w = W_c (T/τ) Y / F_c over the device lifetime (Y = {fmt(DEVICE_LIFETIME_YEARS)} "
        f"years; {', '.join(fmt(y) for y in DEVICE_LIFETIMES_YEARS)} as sensitivity), with uniform wear levelling "
        "over the class's footprint. For dense BF16 KV, W_c/F_c = 1/C, so N_w = Y T/(τ C): KV cells are rewritten "
        "about once per request, as the request's context turns over.",
        f"- **Tolerated bit-error rate:** {fmt(TOLERATED_BER[0])} to {fmt(TOLERATED_BER[1])} per bit after ECC, an "
        "input range until Phase 4 measures it. It does not enter the tables below; ECC is part of step 3.",
        "",
        "Weights and experts are written once, when the model is loaded, so their decode writes are zero. "
        "Expert offload, which rewrites experts in the main tier, is evaluated with the placements of step 3.",
        "",
        f"## Requirements per model (T = {fmt(SPEED)} tok/s, L_out = {fmt(OUTPUT)} tokens, BF16, dense reads)",
        "",
        "Operating points: one short request (C = 4,096, B = 1), a large batch (C = 8,192, B = 64) and a long context "
        "(C = 131,072, B = 4). Bandwidths scale linearly with T; writes per cell with T and Y. Each point is labelled "
        "with its regime on the chips that hold the model's BF16 weights: capacity-bound if weights, KV and state do not "
        "fit in their main memory (192 GB per chip), otherwise KV-traffic-bound if ρ = (K + 2S)/W_r ≥ 1 and "
        "weight-traffic-bound if not.",
        "",
    ]
    for model in REFERENCE_MODELS:
        out += [f"### {model}", ""]
        for context, batch in OPERATING_POINTS:
            step = step_at(model, context, batch)
            reqs = requirements(step, SPEED)
            out += [f"C = {fmt(context)}, B = {batch} ({regime(model, step)}):", ""] + requirement_table(reqs) + [""]

    out += [
        "## Retention",
        "",
        "Retention needed by the global KV and the latent (the prompt's KV is held for the whole decode): L_out/T, "
        "by output length and speed target. Windowed KV needs min(C_w, L_out)/T; recurrent state one step, 1/T "
        "(last row).",
        "",
    ] + retention_table() + [
        "",
        "Planar and 3D SRAM hold data while powered. Silicon gain cells (27 µs) refresh for every class. DRAM "
        "(32 ms) refreshes for every class except the recurrent state at 50 and 100 tok/s, which is rewritten "
        "before it decays. Oxide-semiconductor gain cells (100 s nominal) hold the KV of requests of up to 100 T "
        "output tokens, and STT-MRAM at its relaxed-retention low value (60 s) up to 60 T.",
        "",
        "## Writes per cell",
        "",
        f"Writes per KV cell over {fmt(DEVICE_LIFETIME_YEARS)} years, one request, by context and speed target. The "
        "count depends on the context, not on the model, for dense BF16 KV (Y T / C).",
        "",
        "Llama-3-8B, BF16:",
        "",
    ] + writes_table("Llama-3-8B", BF16) + [
        "",
        "Llama-3-8B, INT2-KIVI. The new token is written in BF16 and requantized after leaving the 128-token "
        "window, while the footprint shrinks about 5×, so each cell is written several times more often:",
        "",
    ] + writes_table("Llama-3-8B", INT2_KIVI) + [
        "",
        "DeepSeek-V3 (MLA latent), BF16:",
        "",
    ] + writes_table("DeepSeek-V3", BF16) + [
        "",
        "Windowed KV is rewritten once per window: N_w = Y T/(τ C_w), independent of the context "
        f"({fmt(window_writes('gpt-oss-120b', SPEED))} writes per cell for gpt-oss-120b's {fmt(window_tokens('gpt-oss-120b'))}-token window at "
        f"{fmt(SPEED)} tok/s).",
        "",
        f"Recurrent state is rewritten every step: N_w = Y T/τ, {fmt(DEVICE_LIFETIME_YEARS * YEAR_S * SPEED)} writes "
        f"per cell at {fmt(SPEED)} tok/s over {fmt(DEVICE_LIFETIME_YEARS)} years.",
        "",
        "### Smallest context that a technology's endurance allows",
        "",
        "For dense BF16 global KV, N_w ≤ E gives C ≥ Y T/(τ E). Smallest context in tokens, Y = "
        f"{fmt(DEVICE_LIFETIME_YEARS)} years, nominal endurance (low endurance in brackets); technologies without "
        "wear-out are not listed. A context above the model's trained length (128K–1M tokens) means the "
        "technology cannot hold this KV. Quantized KV needs several times more (the INT2-KIVI table above).",
        "",
    ] + min_context_table() + [""]

    for title, speed, output, years in (
        (f"reference case (T = {fmt(SPEED)} tok/s, L_out = {fmt(OUTPUT)}, Y = {fmt(DEVICE_LIFETIME_YEARS)} years)",
         SPEED, OUTPUT, DEVICE_LIFETIME_YEARS),
        (f"stress case (T = {fmt(max(SPEED_TARGETS))} tok/s, L_out = {fmt(max(OUTPUT_LENGTHS))}, "
         f"Y = {fmt(max(DEVICE_LIFETIMES_YEARS))} years)", max(SPEED_TARGETS), max(OUTPUT_LENGTHS),
         max(DEVICE_LIFETIMES_YEARS)),
    ):
        worst = worst_requirements(speed, output, years)
        out += [
            f"## Fit on endurance and retention, {title}",
            "",
            "Per class, the most demanding requirement over the reference models and operating points (most writes "
            "per cell, then longest retention). Each cell gives the retention outcome and the endurance margin "
            "(endurance over decode writes plus refresh writes):",
            "",
            "- *holds*: retention at least the requirement;",
            f"- *refresh*: refreshed in place, without wear ({', '.join(sorted(REFRESHED))}); the cost is static "
            "power, charged in the energy model of step 3;",
            "- *rewrite*: a non-volatile technology with shorter retention, rewritten once per retention interval, "
            "which adds Y / retention writes per cell;",
            "- *no wear*: no endurance limit; *fails*: the nominal endurance is below the writes.",
            "",
        ] + fit_matrix(worst, years) + ["", "Endurance:", ""] + survivors(worst, years) + [""]
    out += lifetime_check()

    out += full_fit()
    out += trace_check()
    out += ["## Reading", ""] + reading() + [""]
    return "\n".join(out)


def regime(model: str, step) -> str:
    """Regime of `step` on the chips that hold the model's BF16 weights (see the section text)."""
    n = fm.weight_chips(model)
    if step.weight_capacity_bytes + step.state_footprint_bytes + step.kv_footprint_bytes > n * fm.MAIN_CAPACITY:
        return f"capacity-bound on {n} chip{'s' if n > 1 else ''}"
    rho = (step.kv_traffic_bytes + step.state_traffic_bytes) / step.weight_bytes
    return f"{'KV' if rho >= 1 else 'weight'}-traffic-bound, ρ = {rho:.2g}"


def lifetime_check() -> list[str]:
    """The endurance failures at every device lifetime of the plan (reference speed and output length)."""
    out = ["Device lifetime: the technologies that fail on endurance, per class, at "
           + ", ".join(f"{fmt(y)}" for y in DEVICE_LIFETIMES_YEARS) + f" years (T = {fmt(SPEED)} tok/s, L_out = {fmt(OUTPUT)}):", ""]
    by_year = {}
    for y in DEVICE_LIFETIMES_YEARS:
        worst = worst_requirements(SPEED, OUTPUT, y)
        by_year[y] = {n: tuple(t.key for t in TECHNOLOGIES if fit(t, r, y).endurance_margin < 1) for n, r in worst.items()}
    same = all(by_year[y] == by_year[DEVICE_LIFETIMES_YEARS[0]] for y in DEVICE_LIFETIMES_YEARS)
    for name in by_year[DEVICE_LIFETIMES_YEARS[0]]:
        cells = [", ".join(by_year[y][name]) or "none" for y in DEVICE_LIFETIMES_YEARS]
        out.append(f"- **{CLASS_TITLES[name]}**: " + ("; ".join(f"{fmt(y)} yr: {c}" for y, c in zip(DEVICE_LIFETIMES_YEARS, cells))
                                                     if not same else f"{cells[0]} (every lifetime)"))
    out += ["", "The same technologies fail at every lifetime: writes per cell scale linearly with Y (0.6× at 3 years, 1.4× at "
            "7 years against 5), and no endurance margin crosses 1 within that range (the closest is STT-MRAM for KV, which fails by about 2× at 5 years and by "
            "1.16× at 3 years), so the lifetime changes no conclusion." if same else
            "The lifetime changes which technologies survive for the classes listed with different entries.", ""]
    return out


def trace_check() -> list[str]:
    """Section 'Output lengths against the Azure traces' (plan, Sections 2.3 and 10)."""
    from kvroofline.workload import request_trace as rt

    head = ["Service", "Requests", "Generated tokens: median", "90th pct", "99th pct", "max"] + [
        f"≤ {fmt(L)}" for L in OUTPUT_LENGTHS] + ["Context tokens: median", "99th pct", "max"]
    out = ["## Output lengths against the Azure traces", "",
           "The Azure LLM inference traces of 2023 (`data/azure_traces/`, CC-BY 4.0; Patel et al., Splitwise, ISCA 2024; "
           "`kvroofline/workload/request_trace.py`): every request of a code-completion and a conversation service over "
           "one hour (16 November 2023, 18:15 to 19:14). Share of requests with at most each output length of the grid:", "",
           "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    traces = [rt.load(s) for s in rt.SERVICES]
    for t in traces:
        g, c = t.generated_tokens, t.context_tokens
        out.append(f"| {t.service} | {fmt(len(t))} | " + " | ".join(fmt(rt.quantile(g, q)) for q in (0.5, 0.9, 0.99, 1.0))
                   + " | " + " | ".join(f"{100 * rt.share_at_most(g, L):.2f} %" for L in OUTPUT_LENGTHS)
                   + f" | {fmt(rt.quantile(c, 0.5))} | {fmt(rt.quantile(c, 0.99))} | {fmt(max(c))} |")
    longest = max(max(t.generated_tokens) for t in traces)
    total = sum(len(t) for t in traces)
    above = sum(1 for t in traces for x in t.generated_tokens if x > OUTPUT)
    out += ["", f"The longest traced request generates {fmt(longest)} tokens; the reference output length "
            f"({fmt(OUTPUT)} tokens) covers all but {above} of the {fmt(total)} requests, and the grid's lowest value (256) "
            "covers most; 4,096 and 16,384 lie "
            "beyond these 2023 services and stand for long-output (reasoning) workloads, as stress cases. The output length "
            "sets only the KV lifetime, so the retention requirement and the refresh of gain cells: shorter outputs make "
            "retention easier, and the Phase 3 maps do not change between 256 and 16,384 tokens (`docs/phase3-maps.md`, "
            "sensitivity). The traced contexts are short too (99 % below "
            f"{fmt(max(rt.quantile(t.context_tokens, 0.99) for t in traces))} tokens); the long-context cells of the maps "
            "describe other workloads (long documents, agents, retrieval), for which no public trace with lengths was used.", ""]
    return out


def _margin_text(c) -> str:
    if c.margin is None:
        return c.text or "—"
    if math.isinf(c.margin):
        return "no need"
    return ("fails " if c.passed is False else "") + f"{fmt(c.margin)}×"


def full_fit() -> list[str]:
    """Section 'Fit on every measure' (plan, Section 7, item 2), reference case."""
    worst, cells = fm.matrix(REFERENCE_MODELS, OPERATING_POINTS, SPEED, OUTPUT, DEVICE_LIFETIME_YEARS)
    techs = TECHNOLOGIES
    head = ["Class"] + [t.key for t in techs]
    sep = "|" + "---|" * len(head)
    out = [
        f"## Fit on every measure, reference case (T = {fmt(SPEED)} tok/s, L_out = {fmt(OUTPUT)}, Y = {fmt(DEVICE_LIFETIME_YEARS)} years)",
        "",
        "Per class, the most demanding requirement over the reference models and operating points on each measure, per "
        "chip: the system requirement divided by the smallest chip count that holds the model's BF16 weights "
        "(`kvroofline/memory/fit_matrix.py`). Each technology is one tier per chip in the largest configuration of the "
        "Phase 3 maps, with ECC: "
        + ", ".join(f"{t.key} {fm.tier(t)[1]}" for t in techs if fm.tier(t)[0] is not None)
        + "; reram has no bandwidth or capacity values. Bandwidths assume the class alone is served by the tier at the "
        "speed target; dense KV is read in 16-token pages.",
        "",
        "| Class | Read bandwidth | Write bandwidth | Capacity | Smallest access | Retention | Writes per cell |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, w in worst.items():
        out.append(f"| {CLASS_TITLES[name]} | {fmt(w.read / GB)} GB/s | {fmt(w.write / GB)} GB/s | {fmt(w.capacity / GB)} GB | "
                   f"{fmt_bytes(w.granularity)} | {fmt_retention(w.retention_req.retention_s)} | {fmt(w.endurance_req.writes_per_cell)} |")
    out += ["", "Measures that fail (read and write bandwidth, capacity, granularity below 90 % of peak, endurance); "
            "'BER?' marks a raw bit-error rate inside the tolerated range, which passes or fails with the tolerance "
            "Phase 4 measures; '—' passes every measure. Retention never fails on its own: a shorter retention costs "
            "refresh energy (DRAM, gain cells) or rewrites, which count in the endurance.", "", "| " + " | ".join(head) + " |", sep]
    short = {fm.READ: "read", fm.WRITE: "write", fm.CAPACITY: "capacity", fm.GRANULARITY: "granularity", fm.ENDURANCE: "endurance"}
    for name in worst:
        row = []
        for t in techs:
            c = cells[(name, t.key)]
            failed = [short[m] for m in short if c[m].passed is False]
            if c[fm.ERRORS].passed is None:
                failed.append("BER?")
            text = ", ".join(failed) or "—"
            if c[fm.READ].passed is None:  # no bandwidth or capacity values
                text = "no values" + ("; " + text if failed else "")
            row.append(text)
        out.append(f"| {CLASS_TITLES[name]} | " + " | ".join(row) + " |")
    for measure, title in ((fm.READ, "Read-bandwidth margin"), (fm.CAPACITY, "Capacity margin"),
                           (fm.GRANULARITY, "Share of the tier's peak reached at the class's smallest access (fails below 90 %)")):
        out += ["", f"{title}:", "", "| " + " | ".join(head) + " |", sep]
        for name in worst:
            vals = []
            for t in techs:
                c = cells[(name, t.key)][measure]
                if measure == fm.GRANULARITY and c.margin is not None:
                    vals.append(("fails " if not c.passed else "") + f"{100 * c.margin:.0f} %")
                else:
                    vals.append(_margin_text(c))
            out.append(f"| {CLASS_TITLES[name]} | " + " | ".join(vals) + " |")
    ber = [t for t in techs if t.bit_error_rate is not None]
    out += ["", "Error rate: raw bit-error rate " + "; ".join(f"{t.key} {fmt(t.bit_error_rate.nominal)}" for t in ber)
            + f" against {fmt(TOLERATED_BER[0])} to {fmt(TOLERATED_BER[1])} tolerated after ECC. NAND flash (high-bandwidth "
            "flash, SSD) is above the range and relies on its controller's ECC, part of the product's data figures; the "
            "MRAMs and PCM fall inside it, so whether they need more than their standard ECC is a Phase 4 result. The other "
            "technologies give no raw rate and are taken as passing with their standard ECC.", ""]
    return out


def window_writes(model: str, speed: float) -> float:
    step = step_at(model, 131072, 1)
    return next(r for r in requirements(step, speed) if r.name == KV_WINDOW).writes_per_cell


def worn() -> list:
    """Technologies with a finite nominal endurance, in table order."""
    return [t for t in TECHNOLOGIES if t.endurance_cycles is not None and not math.isinf(t.endurance_cycles.nominal)]


def min_context_table() -> list[str]:
    head = ["Technology", "Endurance"] + [f"{fmt(t)} tok/s" for t in SPEED_TARGETS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for t in worn():
        e = t.endurance_cycles
        row = [t.name, f"{fmt(e.nominal)} ({fmt(e.low)})"]
        row += [f"{fmt_tokens(kv_min_context(e.nominal, s))} ({fmt_tokens(kv_min_context(e.low, s))})" for s in SPEED_TARGETS]
        lines.append("| " + " | ".join(cell(c) for c in row) + " |")
    return lines


def reading() -> list[str]:
    """Conclusions, with the numbers computed from the tables above."""
    years, speed = DEVICE_LIFETIME_YEARS, SPEED
    stt = next(t for t in TECHNOLOGIES if t.key == "stt-mram").endurance_cycles
    kv_ok = [t.name for t in worn() if kv_min_context(t.endurance_cycles.nominal, speed) <= 4096]
    kv_long = [t.name for t in worn() if 4096 < kv_min_context(t.endurance_cycles.nominal, speed) <= 131072]
    kv_never = [t.name for t in worn() if kv_min_context(t.endurance_cycles.nominal, speed) > 131072]
    rec = years * YEAR_S * speed
    rec_ok = [t.name for t in worn() if t.endurance_cycles.nominal >= rec]
    kivi = writes_ratio()
    return [
        f"- **KV is written about once per request per cell.** N_w = Y T/(τ C): at {fmt(speed)} tok/s over "
        f"{fmt(years)} years, {fmt(kv_writes(4096, speed))} writes per cell at C = 4,096 and "
        f"{fmt(kv_writes(131072, speed))} at C = 131,072. With finite endurance, KV from 4K tokens fits in: "
        f"{', '.join(kv_ok) or 'none'}; only at longer contexts (up to 128K): {', '.join(kv_long) or 'none'}; "
        f"not even at 128K: {', '.join(kv_never) or 'none'}. STT-MRAM needs C ≥ "
        f"{fmt_tokens(kv_min_context(stt.nominal, speed))} at its nominal endurance and "
        f"{fmt_tokens(kv_min_context(stt.low, speed))} at its low endurance.",
        f"- **Quantized KV is written more per cell**: INT2-KIVI {fmt(kivi[0])}–{fmt(kivi[1])}× BF16 over the "
        "contexts above, because the write includes the full-precision window and the footprint shrinks.",
        f"- **Windowed KV is write-heavy**: rewritten once per window, {fmt(window_writes('gpt-oss-120b', speed))} "
        f"writes per cell for a {fmt(window_tokens('gpt-oss-120b'))}-token window, which only technologies without wear-out and those above 10⁸ "
        "cycles survive.",
        f"- **Recurrent state rules out most technologies with finite endurance**: {fmt(rec)} writes per cell; of "
        f"those with finite endurance only {', '.join(rec_ok) or 'none'} survive.",
        "- **Retention is short.** KV must be held seconds to minutes (L_out/T), the recurrent state one step. "
        "DRAM and silicon gain cells refresh; oxide-semiconductor gain cells and relaxed-retention STT-MRAM hold "
        "most requests without refresh. Weights and experts in flash are rewritten about every three months, a "
        "negligible wear.",
    ]


def kv_writes(context: int, speed: float, kv_format: KVFormat = BF16) -> float:
    step = step_at("Llama-3-8B", context, 1, kv_format)
    return next(r for r in requirements(step, speed) if r.name == KV_GLOBAL).writes_per_cell


def writes_ratio() -> tuple[float, float]:
    ratios = [kv_writes(c, SPEED, INT2_KIVI) / kv_writes(c, SPEED) for c in (1024, 4096, 32768, 131072)]
    return min(ratios), max(ratios)


def fmt_tokens(x: float) -> str:
    """A token count rounded up; below one token as "< 1"."""
    return "< 1" if x < 1 else fmt(math.ceil(x))


def window_tokens(model: str) -> int:
    return min(g.window for g in ZOO[model].layer_groups if g.window is not None)
