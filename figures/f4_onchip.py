"""F4: gain of an on-chip tier over the baseline against its size and the attention concentration, per technology
(data: F4.csv, F4_area.csv)."""

import textwrap

import matplotlib.patheffects as pe
import numpy as np

import style as S

NAME = "f4_onchip"
TECH_NAMES = {"sram": "planar SRAM", "sram-3d": "3D SRAM", "edram-si": "eDRAM (silicon)", "stt-mram": "STT-MRAM"}
ROWS = (("swept_gain", "tiers at peak bandwidth\n(closed form)"), ("real_gain", "with row-miss efficiency\nof HBM (Phase 3 model)"))
LEVELS = (0.8, 0.9, 1.02, 1.04, 1.06, 1.08, 1.1)


def _size(mib: float) -> str:
    return f"{mib:g} MiB" if mib < 1024 else f"{mib / 1024:g} GiB"


def _halo(w=3.0):
    return [pe.withStroke(linewidth=w, foreground="#ffffff")]


def plot() -> list:
    rows = S.read_csv("F4")
    area = {r["on_chip"]: r["mib"] for r in S.read_csv("F4_area")}
    techs = list(dict.fromkeys(r["on_chip"] for r in rows))
    mibs = sorted({r["mib"] for r in rows})
    alphas = sorted({r["alpha"] for r in rows})
    lo = min(min(r[c] for r in rows) for c, _ in ROWS)
    hi = max(max(r[c] for r in rows) for c, _ in ROWS)
    norm = S.diverging_norm(min(lo, 0.7), max(hi, 1.2))
    first = rows[0]
    peak = {t: max(r["swept_gain"] for r in rows if r["on_chip"] == t) for t in techs}
    real = {t: max(r["real_gain"] for r in rows if r["on_chip"] == t) for t in techs}
    fig = S.new_figure(
        "On-chip tier gain is capped by q and size, whatever the attention concentration",
        f"Llama-3-8B, {S.format_tokens(first['context'])} tokens, batch {first['batch']}, Quest budget 2,048, hot-KV placement; "
        "gain over the baseline design (37.5 MiB SRAM, HBM3)")
    left, right, top, bottom = 0.105, 0.885, 0.79, 0.205
    gap_x, gap_y = 0.016, 0.085
    w = (right - left - 3 * gap_x) / 4
    h = (top - bottom - gap_y) / 2
    x = np.log2(mibs)
    mesh = None
    for j, (column, row_label) in enumerate(ROWS):
        for i, tech in enumerate(techs):
            ax = fig.add_axes([left + i * (w + gap_x), top - (j + 1) * h - j * gap_y, w, h])
            S.style_axes(ax, grid=False)
            grid = {(r["mib"], r["alpha"]): r[column] for r in rows if r["on_chip"] == tech}
            Z = np.array([[grid[(m, a)] for m in mibs] for a in alphas])
            mesh = ax.pcolormesh(x, alphas, Z, cmap=S.DIVERGING, norm=norm, shading="gouraud", rasterized=True, zorder=1)
            levels = [lv for lv in LEVELS if Z.min() < lv < Z.max()]
            if levels:
                cs = ax.contour(x, alphas, Z, levels=levels, colors=S.INK, linewidths=0.8, alpha=0.8, zorder=2)
                ax.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=10.5, inline=True, inline_spacing=3, colors=[S.INK])
            xa = np.log2(area[tech])
            ax.axvline(xa, color=S.INK, linewidth=1.0, linestyle=(0, (4, 3)), zorder=3)
            ax.set_xlim(x[0], x[-1])
            ax.set_ylim(alphas[0], alphas[-1])
            ticks = [7, 9, 11]
            ax.set_xticks(ticks)
            ax.set_xticklabels([_size(2.0 ** t) for t in ticks] if j == 1 else [])
            ax.set_yticks([0, 1, 2, 3])
            if i:
                ax.set_yticklabels([])
            if j == 0:
                q = next(r["q"] for r in rows if r["on_chip"] == tech)
                ceiling = next(r["ceiling"] for r in rows if r["on_chip"] == tech)
                ax.set_title(f"{TECH_NAMES[tech]}\nq = {q:.2f}, ceiling {ceiling:.2f}×", fontsize=S.LABEL_SIZE - 0.5, color=S.INK, loc="left", pad=6)
            if i == 0:
                ax.set_ylabel("alpha")
                ax.text(-0.38, 0.5, row_label, transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=S.NOTE_SIZE, color=S.INK_2)
            if i == 0 and j == 0:
                ax.text(xa + 0.1, 2.95, "100 mm²", fontsize=S.NOTE_SIZE - 0.5, color=S.INK, ha="left", va="top", path_effects=_halo())
    cax = fig.add_axes([right + 0.018, bottom, 0.014, top - bottom])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("gain over baseline (×)", fontsize=S.LABEL_SIZE)
    cb.outline.set_edgecolor(S.AXIS)
    cb.ax.tick_params(labelsize=S.TICK_SIZE)
    fig.text((left + right) / 2, 0.122, "on-chip capacity", fontsize=S.LABEL_SIZE, color=S.INK, ha="center", va="center")
    note = (f"alpha: power-law exponent of the attention over the middle tokens (0 uniform); 4 sinks (30 %) and 64 recent tokens (30 %) fixed. "
            f"Dashed line: capacity of 100 mm\u00b2 of the technology. Ceiling: gain with every KV read served from the tier (h = 1) at peak bandwidth. "
            f"Largest gain on the grid at peak bandwidth: {peak['sram']:.2f}\u00d7 SRAM, {peak['sram-3d']:.2f}\u00d7 3D SRAM; "
            f"with the row-miss efficiency of the main tier (reads of 16-token pages) {real['sram']:.2f}\u00d7 and {real['sram-3d']:.2f}\u00d7.")
    fig.text(left, 0.052, "\n".join(textwrap.wrap(note, 150)), fontsize=S.NOTE_SIZE, color=S.INK_2, ha="left", va="center")
    return S.save(fig, NAME)


if __name__ == "__main__":
    for p in plot():
        print(p)
