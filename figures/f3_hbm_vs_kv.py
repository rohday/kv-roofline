"""F3: interaction of HBM bandwidth (k) and KV compression (r): memory-bound speedup, contours, switch curve and the grid designs
(data: F3_surface.csv, F3_switch.csv, F3.csv)."""

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

import style as S

NAME = "f3_hbm_vs_kv"
LEVELS = (1.5, 2, 3, 4, 6, 9, 14)
CLASS_MARKERS = {"hbm": "s", "kv": "^", "combined": "o"}
FORMAT_LABELS = {"FP8": "FP8", "INT8": "INT8", "INT4": "INT4", "INT2-KIVI": "INT2"}


def _halo(w=3.0):
    return [pe.withStroke(linewidth=w, foreground="#ffffff")]


def plot() -> list:
    surface = S.read_csv("F3_surface")
    switch = S.read_csv("F3_switch")
    designs = S.read_csv("F3")
    contexts = sorted({r["context"] for r in surface})
    ks = sorted({r["k"] for r in surface})
    rs = sorted({r["r"] for r in surface})
    vmax = max(r["speedup"] for r in surface)
    norm = LogNorm(1.0, vmax)
    batch = designs[0]["batch"]
    fig = S.new_figure("The two gains multiply while memory-bound; compression alone passes HBM alone above ρ*",
                       f"Llama-3-8B, batch {batch}; S = k (1 + ρ) / (1 + ρ / r); markers are grid designs "
                       "(step model, no SRAM); one panel per traffic ratio ρ")
    left, right, bottom, top = 0.075, 0.885, 0.19, 0.835
    gap = 0.03
    w = (right - left - 2 * gap) / 3
    for i, c in enumerate(contexts):
        ax = fig.add_axes([left + i * (w + gap), bottom, w, top - bottom])
        S.style_axes(ax, grid=False)
        rho = next(r["rho"] for r in surface if r["context"] == c)
        grid = {(r["k"], r["r"]): r["speedup"] for r in surface if r["context"] == c}
        Z = np.array([[grid[(k, r)] for k in ks] for r in rs])
        K, R = np.meshgrid(ks, rs)
        ax.pcolormesh(K, R, Z, cmap=S.SEQUENTIAL, norm=norm, shading="gouraud", rasterized=True, zorder=1)
        cs = ax.contour(K, R, Z, levels=[l for l in LEVELS if l < vmax], colors=S.INK, linewidths=0.9, zorder=2, alpha=0.75)
        manual = []
        for level in cs.levels:  # label each contour on its right-hand part, away from the switch curve
            for k in (3.5, 3.1, 2.7, 2.3):
                den = (1 + rho) * k / level - 1
                r = rho / den if den > 0 else None
                if r is not None and 1.15 < r < 7.2:
                    manual.append((k, r))
                    break
            else:
                manual.append(None)
        keep = [(lv, m) for lv, m in zip(cs.levels, manual) if m]
        ax.clabel(cs, levels=[lv for lv, _ in keep], fmt=lambda v: f"{v:g}\u00d7", fontsize=11, inline=True, inline_spacing=4,
                  colors=[S.INK], manual=[m for _, m in keep])
        ax.set_yscale("log")
        ax.set_xlim(ks[0], ks[-1])
        ax.set_ylim(rs[0], rs[-1])
        # switch curve
        curve = [(r["k"], r["r"]) for r in switch if r["context"] == c and r["r"] is not None and r["r"] <= rs[-1] * 1.0001]
        if curve:
            ax.plot(*zip(*curve), color=S.INK, lw=2.4, path_effects=_halo(4.2), zorder=4)
        ceiling = 1 + rho
        if ceiling < ks[-1]:
            ax.axvline(ceiling, color=S.INK, lw=1.2, zorder=3, path_effects=_halo(3))
            ax.text(ceiling + 0.04, rs[-1] * 0.93, f"k = 1 + ρ = {ceiling:.2f}\ncompression ceiling", fontsize=11, ha="left", va="top",
                    color=S.INK, path_effects=_halo(3), zorder=6)
        # grid designs
        pts = {}
        for d in (d for d in designs if d["context"] == c):
            pts.setdefault((round(d["k"], 4), round(d["r"], 4), d["class"]), d)
        for (k, r, cls), d in pts.items():
            color = S.CLASS_COLORS[cls]
            ax.plot(k, r, CLASS_MARKERS.get(cls, "o"), ms=S.MARK_SIZE - 0.5 if cls != "baseline" else S.MARK_SIZE + 1,
                    mfc=color, mec="#ffffff", mew=1.4, zorder=7, clip_on=False)
        # byte-reduction formats on the right edge
        fmts = {}
        for d in designs:
            if d["context"] == c:
                fmts[d["kv_format"]] = d["r"]
        for name, r in fmts.items():
            if name in FORMAT_LABELS:
                ax.annotate(FORMAT_LABELS[name], (ks[-1], r), xytext=(-5, 0), textcoords="offset points", fontsize=11.5, color=S.INK,
                            va="center", ha="right", path_effects=_halo(3), zorder=8)
        ax.set_xticks([1, 1.5, 2, 3, 4])
        ax.set_xticklabels(["1", "1.5", "2", "3", "4"])
        ax.set_yticks([1, 2, 3, 4, 6, 8])
        ax.set_yticklabels(["1", "2", "3", "4", "6", "8"] if i == 0 else [])
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("HBM bandwidth factor k (against 3.35 TB/s)")
        if i == 0:
            ax.set_ylabel("KV byte reduction r (read bytes, baseline / design)")
        tokens = S.format_tokens(c)
        ax.set_title(f"ρ = {rho:.2f}  ({tokens} tokens)", fontsize=S.LABEL_SIZE + 1, fontweight="bold", color=S.INK, loc="left", pad=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax = fig.add_axes([0.915, bottom, 0.016, top - bottom])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=S.SEQUENTIAL), cax=cax)
    ticks = [t for t in (1, 2, 3, 4, 6, 9, 14) if t <= vmax]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t:g}\u00d7" for t in ticks])
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=S.TICK_SIZE, length=3, color=S.AXIS)
    cb.set_label("Memory-bound speedup S (log scale)", fontsize=S.LABEL_SIZE - 1, labelpad=10)

    handles = [Line2D([], [], color=S.INK, lw=2.4, label="switch curve: compression alone = HBM alone (ρ = ρ*); above it compression wins"),
               Line2D([], [], color=S.INK, lw=0.9, label="iso-speedup contour"),
               Line2D([], [], marker="o", color="none", mfc=S.CLASS_COLORS["baseline"], mec="#ffffff", ms=9, label="baseline (5 HBM3, BF16)"),
               Line2D([], [], marker="s", color="none", mfc=S.CLASS_COLORS["hbm"], mec="#ffffff", ms=9, label="HBM configuration only"),
               Line2D([], [], marker="^", color="none", mfc=S.CLASS_COLORS["kv"], mec="#ffffff", ms=9, label="KV format only"),
               Line2D([], [], marker="o", color="none", mfc=S.CLASS_COLORS["combined"], mec="#ffffff", ms=9, label="both")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 0.0), ncol=3, fontsize=S.LEGEND_SIZE, columnspacing=2.0, handlelength=2.2,
               labelspacing=0.45, borderaxespad=0.3)
    return S.save(fig, NAME)


if __name__ == "__main__":
    plot()
