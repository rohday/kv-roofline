"""F6: throughput against charged added area for every design of the Phase 3 grid, one workload per regime, with the Pareto front
and the energy per token as colour (data: F6.csv)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

import style as S

NAME = "f6_pareto"
MARKERS = {"hbm": "s", "kv": "^", "combined": "o", "sram": "p", "onchip": "D", "capacity": "*"}
MARKER_SIZES = {"hbm": 9, "kv": 9, "combined": 8.5, "sram": 10, "onchip": 8, "capacity": 13}
CLASS_LABELS = {"hbm": "HBM", "kv": "KV compression", "combined": "several interventions", "sram": "larger SRAM", "onchip": "on-chip tier", "capacity": "capacity tier"}
AREA_BUDGET = 100.0
LINTHRESH = 10.0
SHORT_AREA = 30.0


def plot() -> list:
    rows = S.read_csv("F6")
    regimes = list(dict.fromkeys(r["regime"] for r in rows))
    vals = [r["energy_per_token_mj"] for r in rows]
    norm = LogNorm(min(vals), max(vals))
    ymin = min(r["throughput"] for r in rows) / 1.4
    ymax = max(r["throughput"] for r in rows) * 1.4
    shares = []
    for regime in regimes:
        front = [r for r in rows if r["regime"] == regime and r["pareto"]]
        top = max(r["throughput"] for r in front)
        shares.append(max(r["throughput"] for r in front if r["area_charged_mm2"] <= SHORT_AREA) / top)
    fig = S.new_figure(
        f"Each front reaches {min(shares):.0%} to {max(shares):.0%} of its top throughput within {SHORT_AREA:g} mm² of added area",
        f"Every design of the Phase 3 grid for Llama-3-8B on one chip (HBM, KV format, Quest budget, on-chip and capacity tiers); colour: energy per token; "
        "line: Pareto front")
    left, right, bottom, top = 0.075, 0.885, 0.16, 0.80
    gap = 0.014
    w = (right - left - 2 * gap) / 3
    used = set()
    mesh = None
    for i, regime in enumerate(regimes):
        ax = fig.add_axes([left + i * (w + gap), bottom, w, top - bottom])
        S.style_axes(ax, grid=False)
        ax.set_xscale("symlog", linthresh=LINTHRESH, linscale=0.6)
        ax.set_yscale("log")
        ax.set_xlim(-1.5, 6000)
        ax.set_ylim(ymin, ymax)
        ax.grid(True, color=S.GRID, linewidth=0.8)
        sel = [r for r in rows if r["regime"] == regime]
        bg = [r for r in sel if not r["pareto"] and not r["baseline"]]
        mesh = ax.scatter([r["area_charged_mm2"] for r in bg], [r["throughput"] for r in bg], c=[r["energy_per_token_mj"] for r in bg], cmap=S.SEQUENTIAL,
                          norm=norm, s=4, alpha=0.55, linewidths=0, rasterized=True, zorder=2)
        front = sorted((r for r in sel if r["pareto"]), key=lambda r: (r["area_charged_mm2"], r["throughput"]))
        xs, ys = [], []
        for r in front:
            xs += [r["area_charged_mm2"]]
            ys += [r["throughput"]]
        ax.step(xs, ys, where="post", color=S.INK, linewidth=1.3, zorder=3)
        for r in front:
            ax.plot([r["area_charged_mm2"]], [r["throughput"]], marker=MARKERS[r["class"]], markersize=MARKER_SIZES[r["class"]],
                    markerfacecolor=S.SEQUENTIAL(norm(r["energy_per_token_mj"])), markeredgecolor=S.INK, markeredgewidth=1.1, linestyle="none", zorder=4)
            used.add(r["class"])
        base = next(r for r in sel if r["baseline"])
        ax.plot([base["area_charged_mm2"]], [base["throughput"]], marker="X", markersize=9, markerfacecolor=S.SURFACE if not base["baseline_feasible"] else S.MUTED,
                markeredgecolor=S.MUTED if base["baseline_feasible"] else S.INK_2, markeredgewidth=1.4, linestyle="none", zorder=5)
        ax.axvline(AREA_BUDGET, color=S.INK, linewidth=1.0, linestyle=(0, (4, 3)), zorder=3)
        ax.set_xticks([0, 10, 100, 1000])
        ax.set_xticklabels(["0", "10", "100", "1,000"])
        ctx = sel[0]
        ax.set_title(f"{regime}\n{S.format_tokens(ctx['context'])} tokens, batch {ctx['batch']}", fontsize=S.LABEL_SIZE - 0.5, color=S.INK, loc="left", pad=6)
        if i:
            ax.set_yticklabels([])
            ax.yaxis.set_minor_formatter(plt.NullFormatter())
        else:
            ax.set_ylabel("tokens per second")
            ax.set_yticks([100, 1000, 10000])
            ax.set_yticklabels(["100", "1,000", "10,000"])
            ax.yaxis.set_minor_formatter(plt.NullFormatter())
        if i == 0:
            ax.text(AREA_BUDGET * 1.12, ymin * 1.15, "100 mm² budget", fontsize=S.NOTE_SIZE - 0.5, color=S.INK, ha="left", va="bottom")
    fig.text((left + right) / 2, bottom - 0.075, "added area charged per chip (mm², symmetric log)", fontsize=S.LABEL_SIZE, color=S.INK, ha="center", va="center")
    cax = fig.add_axes([right + 0.018, bottom, 0.014, top - bottom])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("energy per token (mJ)", fontsize=S.LABEL_SIZE)
    cb.outline.set_edgecolor(S.AXIS)
    cb.ax.tick_params(labelsize=S.TICK_SIZE)
    handles = [Line2D([], [], marker=MARKERS[c], markersize=MARKER_SIZES[c], markerfacecolor=S.BLUE[300], markeredgecolor=S.INK, linestyle="none", label=CLASS_LABELS[c])
               for c in MARKERS if c in used]
    handles.append(Line2D([], [], marker="X", markersize=9, markerfacecolor=S.MUTED, markeredgecolor=S.MUTED, linestyle="none", label="baseline (open: does not fit)"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(left - 0.005, 0.0), ncol=len(handles), fontsize=S.LEGEND_SIZE, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
    return S.save(fig, NAME)


if __name__ == "__main__":
    for p in plot():
        print(p)
