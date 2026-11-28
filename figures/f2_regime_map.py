"""F2: regime map of Llama-3-8B, the winning class of every cell (data: F2.csv, F2_lines.csv).

    python f2_regime_map.py

Speaker notes

One chip, Llama-3-8B, BF16 weights, constraint set "up to HBM3E" (largest HBM bandwidth factor k = 1.79), throughput ranking,
published range (KV compression only up to the end of the accuracy evidence of the KV designs, 32K tokens). Rows are
context lengths from 2K to 256K (K = 1,024), columns the batch sizes 1, 4, 16, 64 and 256.

Cell colour is the class of the winning design: orange higher HBM bandwidth, violet KV compression, green a capacity tier.
A cell is green where the capacity tier wins in the three-tier (Phase 3) map of the same workload; in the Phase 2 map these
cells are empty ("does not fit" or "none within range"), because the Phase 2 classes do not include a tier. Pale grey would
mean that no design fits at all; no cell of this view is grey. Cell classes, counted over the 40 cells: 19 HBM, 12 KV
compression (3 of them make a workload fit that the baseline cannot hold), 9 capacity tier.

Lines
- C* (solid): decision boundary of the throughput ranking, the context above which KV compression beats the largest HBM bandwidth
  factor k (rho > rho*), as a function of the batch size. With the published range it exists from batch 4: at batch 1 and 2 the
  crossing lies beyond the end of the evidence (32K tokens). It leaves the plot at the bottom between batch 64 and 256, where
  C* is below 2K tokens.
- Capacity wall C2 (dashed): context at which weights plus KV cache no longer fit in the HBM of the chip. At batch 1 and 2 it
  lies above 256K; it enters the plot at about batch 4. Above it the baseline does not fit.
- C1, where KV traffic equals weight traffic (rho = 1), is not drawn.

Speedups, not drawn: the HBM winners gain 1.79x over the baseline (the factor k of the largest HBM3E configuration); the KV compression
winners that do not owe their win to a fit gain 1.84 to 6.01x, growing with the context and the batch size. The cells that
need compression to fit have no speedup (the baseline has no throughput). Two cells differ between the Phase 2 and the Phase 3 map
in a non-capacity class: published range, 8K tokens at batch 16 (KV compression in Phase 2, HBM bandwidth in Phase 3, a near tie
listed as an exception of the direction check), and unrestricted, 2K tokens at batch 64. The Phase 2 class is drawn.
"""

import math

import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle

import style as S

NAME = "f2_regime_map"
SET_NAME, SCOPE = "up to HBM3E", "published range"
CLASS_OF_WINNER = {"hbm": "hbm", "kv": "kv"}


def cell_class(r: dict) -> str:
    """Key of the class colour of a cell: the capacity tier where it wins, else the Phase 2 winner, else 'none'."""
    if r["capacity_tier_wins"]:
        return "capacity"
    if r["status"] == "empty":
        return "none"
    return CLASS_OF_WINNER[r["winner"]]  # a KeyError means a winning class this figure has no colour for


def plot(set_name: str = SET_NAME, scope: str = SCOPE):
    cells = [r for r in S.read_csv("F2") if r["constraint_set"] == set_name and r["scope"] == scope]
    lines = [r for r in S.read_csv("F2_lines") if r["constraint_set"] == set_name and r["scope"] == scope]
    batches = sorted({r["batch"] for r in cells})
    contexts = sorted({r["context"] for r in cells})
    xs = {b: math.log(b, 4) for b in batches}
    ys = {c: math.log2(c / contexts[0]) for c in contexts}

    fig = S.headline("Compress above C*, buy bandwidth below")
    ax = fig.add_axes([0.125, 0.205, 0.835, 0.615])
    ax.set_xlim(-0.5, len(batches) - 0.5)
    ax.set_ylim(-0.5, len(contexts) - 0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([xs[b] for b in batches], [str(b) for b in batches])
    ax.set_yticks([ys[c] for c in contexts], [S.format_tokens(c) for c in contexts])
    ax.tick_params(length=0, labelsize=S.VISUAL_TICK, pad=8)
    ax.set_xlabel("Batch size (requests)", fontsize=S.VISUAL_TEXT, color=S.INK_2, labelpad=10)
    ax.set_ylabel("Context length (tokens)", fontsize=S.VISUAL_TEXT, color=S.INK_2, labelpad=10)

    used = set()
    for r in cells:
        cls = cell_class(r)
        used.add(cls)
        fill = S.NONE_FILL if cls == "none" else S.CLASS_COLORS[cls]
        ax.add_patch(Rectangle((xs[r["batch"]] - 0.5, ys[r["context"]] - 0.5), 1, 1, facecolor=fill, edgecolor=S.SURFACE, linewidth=3.5, zorder=1))

    def points(kind):
        return sorted((xs_b, math.log2(r["context"] / contexts[0])) for r in lines if r["kind"] == kind and r["context"]
                      for xs_b in (math.log(r["batch"], 4),))

    halo = [pe.withStroke(linewidth=4, foreground="#ffffff")]
    cstar, wall = points("Cstar"), points("C2")
    ax.plot(*zip(*cstar), color=S.INK, lw=2.2, zorder=3, path_effects=halo)
    ax.plot(*zip(*wall), color=S.INK, lw=2.2, ls=(0, (5, 3)), zorder=3, path_effects=halo)

    def pill(x, y, text, **kw):
        ax.text(x, y, text, fontsize=S.VISUAL_TEXT, fontweight="bold", color=S.INK, zorder=6, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=S.SURFACE, edgecolor="none"), **kw)

    # labels beside the ends of the lines: C* where it leaves the bottom edge, the wall below its last point
    pill(cstar[-1][0] - 0.72, 0.5, "C*")
    pill(wall[-1][0] - 0.15, wall[-1][1] - 0.4, "capacity wall")

    keys = tuple(S.KEY_CLASSES) + ((("none", "None fits"),) if "none" in used else ())
    S.class_key(fig, 0.125, 0.045, keys)
    return S.save(fig, NAME)


if __name__ == "__main__":
    for path in plot():
        print(f"wrote {path}")
