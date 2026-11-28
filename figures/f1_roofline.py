"""F1: roofline with the decode operating points of Llama-3-8B (data: F1.csv)."""

import numpy as np
from matplotlib.lines import Line2D

import style as S

NAME = "f1_roofline"


def plot() -> list:
    rows = S.read_csv("F1")
    roofs = [r for r in rows if r["kind"] == "roof"]
    steps = [r for r in rows if r["kind"] == "step"]
    peak = roofs[0]["peak_tflops"]
    batches = sorted({r["batch"] for r in steps})
    contexts = sorted({r["context"] for r in steps})
    shades = dict(zip(batches, S.ORDINAL))
    shapes = {"BF16": "o", "INT4": "s"}
    context_label = {c: S.format_tokens(c) for c in contexts}

    low = min(r["ridge_flop_per_byte"] for r in roofs)
    fractions = [r["attainable_tflops"] / peak for r in steps]
    right_of_ridge = [r for r in steps if r["intensity_flop_per_byte"] >= low]
    title = (f"Decode reaches {min(fractions):.1%} to {max(fractions):.0%} of peak FLOP/s: "
             + ("every operating point lies left of every ridge" if not right_of_ridge else "most points lie left of the ridge"))
    fig = S.new_figure(title, f"{steps[0]['model']} on one baseline chip (989 TFLOP/s), flat roofline without SRAM; "
                              "points are the decode step at 4K, 32K and 128K tokens")
    ax = fig.add_axes([0.075, 0.115, 0.90, 0.76])
    S.style_axes(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    xmin, xmax = 0.6, 900
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(1.5, 2200)

    # roofs: memory slopes up to each ridge, one compute roof
    fig.canvas.draw()
    for i, r in enumerate(roofs):
        color = S.CLASS_COLORS["baseline"] if i == 0 else S.CLASS_COLORS["hbm"]
        ridge = r["ridge_flop_per_byte"]
        bw = r["bandwidth_tbs"]
        ax.plot([xmin, ridge], [xmin * bw, peak], color=color, lw=2.2, zorder=3)
        ax.plot(ridge, peak, "o", ms=S.MARK_SIZE, mfc=S.SURFACE, mec=color, mew=1.8, zorder=4)
        ax.annotate(f"{ridge:.0f}", (ridge, peak), xytext=(0, 9), textcoords="offset points", ha="center", va="bottom",
                    fontsize=S.NOTE_SIZE, color=S.INK_2)
        # label along the slope, near the left end
        x0, x1 = (45, 90) if i == 0 else (0.75, 1.5)
        p0 = ax.transData.transform((x0, x0 * bw))
        p1 = ax.transData.transform((x1, x1 * bw))
        angle = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        ax.annotate(f"{r['name']}, {bw:g} TB/s", (x0, x0 * bw), xytext=(2, -7) if i == 0 else (2, 6), textcoords="offset points", rotation=angle,
                    rotation_mode="anchor", ha="left", va="top" if i == 0 else "bottom", fontsize=S.NOTE_SIZE, color=S.INK_2)
    ax.plot([min(r["ridge_flop_per_byte"] for r in roofs), xmax], [peak, peak], color=S.INK, lw=2.2, zorder=3)
    ax.text(xmax * 0.9, peak * 0.9, "peak 989 TFLOP/s", ha="right", va="top", fontsize=S.NOTE_SIZE + 0.5, color=S.INK)
    ax.text(min(r["ridge_flop_per_byte"] for r in roofs) * 0.8, peak * 1.38, "ridge points (FLOP/B)", ha="right", va="bottom",
            fontsize=S.NOTE_SIZE, color=S.INK_2)

    # separate weight and KV intensities, on the baseline roof
    wrows = [r for r in rows if r["kind"] == "weight_intensity"]
    krows = [r for r in rows if r["kind"] == "kv_intensity"]
    ax.plot([r["intensity_flop_per_byte"] for r in wrows], [r["attainable_tflops"] for r in wrows], "^", ms=S.MARK_SIZE + 1.5,
            mfc=S.INK_2, mec=S.SURFACE, mew=1.4, ls="none", zorder=5)
    seen = set()
    for r in krows:
        key = (r["kv_format"], round(r["intensity_flop_per_byte"], 1))
        if key in seen:
            continue
        seen.add(key)
        ax.plot(r["intensity_flop_per_byte"], r["attainable_tflops"], "v", ms=S.MARK_SIZE + 1.5, mfc=S.INK_2, mec=S.SURFACE, mew=1.4, zorder=5)
    kv_x = {r["kv_format"]: r["intensity_flop_per_byte"] for r in krows}

    # operating points, one trajectory over the context per (batch, format)
    for fmt in ("BF16", "INT4"):
        for batch in batches:
            pts = sorted((r for r in steps if r["batch"] == batch and r["kv_format"] == fmt), key=lambda r: r["context"])
            ax.plot([p["intensity_flop_per_byte"] for p in pts], [p["attainable_tflops"] for p in pts], color=shades[batch], lw=1.2, alpha=0.9, zorder=4)
            for p in pts:
                fits = p["fits"]
                ax.plot(p["intensity_flop_per_byte"], p["attainable_tflops"], shapes[fmt], ms=S.MARK_SIZE + 1,
                        mfc=shades[batch] if fits else S.SURFACE, mec=shades[batch] if fits else shades[batch], mew=1.8 if not fits else 1.2,
                        zorder=6)
    # context labels on the BF16 points
    for batch in batches:
        for p in (r for r in steps if r["batch"] == batch and r["kv_format"] == "BF16"):
            ax.annotate(context_label[p["context"]], (p["intensity_flop_per_byte"], p["attainable_tflops"]), xytext=(-7, 9) if batch == 256 else (7, -9),
                        textcoords="offset points", ha="right" if batch == 256 else "left", va="bottom" if batch == 256 else "top", fontsize=S.NOTE_SIZE, color=S.INK_2)

    ax.set_xlabel("Arithmetic intensity of the decode step (FLOP per byte of HBM traffic)")
    ax.set_ylabel("Attainable performance (TFLOP/s)")
    ax.set_xticks([1, 4, 16, 64, 256])
    ax.set_xticklabels(["1", "4", "16", "64", "256"])
    ax.set_yticks([2, 10, 50, 250, 1000])
    ax.set_yticklabels(["2", "10", "50", "250", "1,000"])
    ax.tick_params(which="minor", length=2.5)

    handles = [Line2D([], [], marker="o", color="none", mfc=shades[b], mec=shades[b], ms=9, label=f"batch {b}") for b in batches]
    handles += [Line2D([], [], marker="o", color="none", mfc=S.INK_2, mec=S.INK_2, ms=9, label="BF16 KV"),
                Line2D([], [], marker="s", color="none", mfc=S.INK_2, mec=S.INK_2, ms=9, label="INT4 KV"),
                Line2D([], [], marker="o", color="none", mfc=S.SURFACE, mec=S.INK_2, mew=1.8, ms=9, label="open: does not fit in 192 GB"),
                Line2D([], [], marker="^", color="none", mfc=S.INK_2, mec=S.INK_2, ms=9, label="weights alone (I = batch)"),
                Line2D([], [], marker="v", color="none", mfc=S.INK_2, mec=S.INK_2, ms=9,
                       label=f"KV alone (BF16 {kv_x['BF16']:.0f}, INT4 about {kv_x['INT4']:.0f})")]
    ax.legend(handles=handles, loc="lower right", ncol=1, fontsize=S.LEGEND_SIZE - 0.5, handletextpad=0.5, borderaxespad=0.6,
              labelspacing=0.35)
    return S.save(fig, NAME)


if __name__ == "__main__":
    plot()
