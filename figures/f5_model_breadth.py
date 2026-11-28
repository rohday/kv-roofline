"""F5: the regime intervals of the 20 Phase 2 models by architecture: where each crosses rho = 1 (C1), the capacity wall (C2)
and the decision boundary rho = rho* (C*), and rho at 32K tokens per batch size (data: F5.csv)."""

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style as S

NAME = "f5_model_breadth"
GROUP_ORDER = ("dense GQA", "MHA", "MoE", "MLA", "windowed", "local-global", "hybrid")
GROUP_LABELS = {"dense GQA": "dense GQA", "MHA": "MHA", "MoE": "MoE", "MLA": "MLA + MoE", "windowed": "windowed", "local-global": "local-global",
                "hybrid": "hybrid"}
X_RANGE = (512.0, 2.0 * 1024 ** 2)
REGIME_COLORS = {"weight": S.BLUE[100], "kv": S.BLUE[450], "capacity": S.AXIS}
SET_LOW, SET_HIGH = "HBM3 only", "up to HBM4"


def _halo(w=2.5):
    return [pe.withStroke(linewidth=w, foreground=S.SURFACE)]


def segments(c1, c2):
    """(start, end, regime) of the track from the first to the last context: weight, KV-traffic and capacity bound."""
    lo, hi = X_RANGE
    if c2 is not None and (c1 is None or c2 <= c1):
        return [(lo, c2, "weight"), (c2, hi, "capacity")]
    out = [(lo, c1 if c1 is not None else hi, "weight")]
    if c1 is not None:
        out.append((c1, c2 if c2 is not None else hi, "kv"))
        if c2 is not None:
            out.append((c2, hi, "capacity"))
    return out


def plot() -> list:
    rows = S.read_csv("F5")
    batches = sorted({r["batch"] for r in rows})
    main_batch = 16
    by = {(r["model"], r["batch"]): r for r in rows}
    models = []
    for g in GROUP_ORDER:
        models += [(g, m) for m in dict.fromkeys(r["model"] for r in rows if r["architecture"] == g)]
    n = len(models)
    exists = sum(by[(m, main_batch)]["kv_regime_exists"] for _, m in models)
    c1s = [by[(m, main_batch)]["C1"] for _, m in models if by[(m, main_batch)]["kv_regime_exists"]]
    context = rows[0]["context"]
    fig = S.new_figure(
        f"At batch {main_batch} the KV-traffic-bound interval exists for {exists} of {n} models",
        f"C1 is {S.format_tokens(min(c1s))} to {S.format_tokens(max(c1s))} tokens where it exists; BF16 weights on the smallest chip group that holds them")
    left, right, top, bottom = 0.285, 0.715, 0.855, 0.125
    ax = fig.add_axes([left, bottom, right - left, top - bottom])
    ax2 = fig.add_axes([0.775, bottom, 0.195, top - bottom])
    rowy = {}
    y = 0.0
    prev = None
    group_span = {}
    for g, m in models:
        if prev is not None and g != prev:
            y += 0.55
        rowy[m] = y
        group_span.setdefault(g, [y, y])[1] = y
        y += 1.0
        prev = g
    top_y = y - 0.5
    for a in (ax, ax2):
        S.style_axes(a, grid=False)
        a.set_ylim(top_y, -0.5)
        a.set_yticks([])
        a.spines["left"].set_visible(False)
    ax.set_xscale("log", base=2)
    ax.set_xlim(*X_RANGE)
    ticks = [2 ** k * 1024 for k in range(0, 12, 2)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([S.format_tokens(t) for t in ticks])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.grid(True, axis="x", color=S.GRID, linewidth=0.8)
    ax.set_xlabel("context (tokens)")
    for g, m in models:
        r = by[(m, main_batch)]
        yy = rowy[m]
        for a, b, regime in segments(r["C1"], r["C2"]):
            ax.barh(yy, b - a, left=a, height=0.62, color=REGIME_COLORS[regime], linewidth=0, zorder=2)
        for key, filled in ((f"C_star_{SET_LOW}", False), (f"C_star_{SET_HIGH}", True)):
            c = r[key]
            if c is not None and X_RANGE[0] <= c <= X_RANGE[1]:
                ax.plot([c], [yy], marker="D", markersize=6.5, markerfacecolor=S.INK if filled else S.SURFACE, markeredgecolor=S.INK, markeredgewidth=1.3, zorder=4)
        ax.text(-0.012, yy, m, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=S.TICK_SIZE - 0.5, color=S.INK)
    for g, (a, b) in group_span.items():
        mid = (a + b) / 2
        ax.text(-0.5, mid, GROUP_LABELS[g], transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=S.TICK_SIZE, fontweight="bold", color=S.INK_2)
    # rho at the context, per batch
    ax2.set_xscale("log")
    rhos = [r["rho_at_context"] for r in rows]
    ax2.set_xlim(min(rhos) / 1.5, max(rhos) * 1.5)
    ax2.axvline(1.0, color=S.INK, linewidth=1.0, zorder=1)
    ax2.set_xticks([0.1, 1, 10, 100])
    ax2.set_xticklabels(["0.1", "1", "10", "100"])
    ax2.xaxis.set_minor_locator(plt.NullLocator())
    ax2.grid(True, axis="x", color=S.GRID, linewidth=0.8)
    ax2.set_xlabel(f"rho at {S.format_tokens(context)} tokens")
    colors = dict(zip(batches, S.ORDINAL))
    for g, m in models:
        for b in batches:
            r = by[(m, b)]
            ax2.plot([r["rho_at_context"]], [rowy[m]], marker="o", markersize=6.5, markerfacecolor=colors[b] if r["fits_at_context"] else S.SURFACE,
                     markeredgecolor=colors[b], markeredgewidth=1.4, linestyle="none", zorder=3)
    handles = [Patch(facecolor=REGIME_COLORS["weight"], label="weight-traffic-bound"), Patch(facecolor=REGIME_COLORS["kv"], label="KV-traffic-bound"),
               Patch(facecolor=REGIME_COLORS["capacity"], label="capacity-bound"),
               Line2D([], [], marker="D", markerfacecolor=S.INK, markeredgecolor=S.INK, linestyle="none", label=f"C*, {SET_HIGH}"),
               Line2D([], [], marker="D", markerfacecolor=S.SURFACE, markeredgecolor=S.INK, markeredgewidth=1.3, linestyle="none", label=f"C*, {SET_LOW}")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(left - 0.005, 0.0), ncol=5, fontsize=S.LEGEND_SIZE, handlelength=1.4, columnspacing=1.4, borderaxespad=0.2)
    handles2 = [Line2D([], [], marker="o", markerfacecolor=colors[b], markeredgecolor=colors[b], linestyle="none", label=f"batch {b}") for b in batches]
    handles2.append(Line2D([], [], marker="o", markerfacecolor=S.SURFACE, markeredgecolor=S.INK_2, linestyle="none", label="does not fit"))
    fig.legend(handles=handles2, loc="lower left", bbox_to_anchor=(0.77, top + 0.005), ncol=2, fontsize=S.LEGEND_SIZE, handletextpad=0.2, columnspacing=0.9, borderaxespad=0.0)
    return S.save(fig, NAME)


if __name__ == "__main__":
    for p in plot():
        print(p)
