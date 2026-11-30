"""F2: regime map of Llama-3-8B with real traffic overlaid (data: F2.csv, F2_lines.csv, F2_traffic.csv).

    python f2_regime_map.py [--set "up to HBM3E"] [--scope "published range"]

Speaker notes

Setting: one chip, Llama-3-8B, BF16 weights, constraint set "up to HBM3E" (largest HBM bandwidth factor k = 1.79), throughput
ranking, published range (KV compression only inside the accuracy evidence of the KV designs, up to 32K tokens). Columns are batch
sizes 1, 4, 16, 64 and 256, rows are context lengths (K = 1,024). The map cells exist from 2K tokens, the grid of Phase 2; the strip
below is outside it and is left empty.

Cell colour is the class of the winning design: orange higher HBM bandwidth, violet KV compression, green a capacity tier (it wins
where the baseline does not hold the workload and no design of the other classes does). Pale grey would mean that nothing fits or
nothing is in range; no cell of this view is grey. Over the 40 cells: 19 HBM, 12 KV compression (3 of which only make the workload
fit), 9 capacity tier. The speedups are not drawn: the HBM winners gain 1.79x, the KV compression winners 1.84 to 6.01x, growing with
context and batch.

Lines
- C* (thin dark line): the context above which KV compression beats the largest HBM bandwidth factor (rho > rho*), against the batch
  size. With the published range it exists from batch 4: at batch 1 and 2 the crossing lies beyond 32K tokens. It falls with the batch
  because W_read(B) is nearly constant while the KV bytes grow with B, and passes below 2K tokens near batch 80.
- Capacity wall C2 (dashed): above it, weights and KV cache do not fit the HBM of the chip (192 GB of the baseline). It enters the plot near batch 4.
- Traffic (horizontal lines): the step-weighted mean context of a trace. The roofline ratio of a step depends on the mean context of
  the batch members, B times it in KV bytes, so the decision compares the batch-mean context with C*(B). The line is orange while the
  mean is below C*(B) and violet from the crossing batch B* (dot), where it reaches C*(B). Chat is the Azure conversation trace
  (mean 1,226 tokens, B* = 158), code the Azure code trace (2,130 tokens, B* = 81), long-context chat the Mooncake conversation trace
  (13,125 tokens, B* = 9). Values are from `real_traffic.csv` (nominal efficiency, B* is the first batch on a geometric grid of
  about 4% steps). With the calibrated efficiencies (0.70 weights, 0.65 KV) B* is 146, 75 and 9; outside the published range
  (unrestricted) 146, 61 and 8. Energy instead of throughput gives about a third of the batch (57, 30 and 4).

Caveats
- Trace age. The Azure traces are one hour of 16 November 2023; the Mooncake files carry no date and were released with the FAST 2025
  paper. Both predate the current models and the agent workloads (a Copilot agent trace of 2026 has a published mean prompt of about
  67.9K tokens, beyond the published range, where the map gives HBM bandwidth at every batch it holds).
- Served model and batch are unknown. The traces give lengths and arrival times, not the model or the batch the service ran, so the
  lines are the traffic's mean context placed on the map of Llama-3-8B, not a measurement of that service.
- Step weighting. A request enters the batch in proportion to its output length, and its context grows during decode, so the mean is
  sum G (C + (G - 1) / 2) / sum G, not the mean prompt. For Mooncake conversation it is 13,125 against a mean prompt of 12,035; for the
  Mooncake tool-and-agent trace 12,776 against 8,596, because the long outputs belong to the long prompts. The mean of B members
  varies by about 10% at B = 64 (p5 to p95), which moves B* by a few percent, so the switch across B is sharp.
- Batch is bounded by arrivals (Little's law). If one replica served the whole Azure conversation trace at 25 ms per token, about 29
  requests would be decoding at once, so B* = 158 is not reached by that traffic on one replica; the code trace, at about 2 requests,
  is far below its B* = 81. Mooncake conversation, about 29, exceeds its B* = 9. A larger batch needs a faster arrival rate or a
  slower step, for example the batching of a larger fleet.
- Tokenizers differ between the traces and the model (token counts are those of the served model of each trace, not of Llama-3).
- Near ties. At B* the two classes are within 2% on the closed forms (B* is where the sign changes); outside the near tie the
  crossing batches are 170, 84 and 10.
"""

import argparse
import math

import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle

import style as S

NAME = "f2_regime_map"
SET_NAME, SCOPE = "up to HBM3E", "published range"
CLASS_OF_WINNER = {"hbm": "hbm", "kv": "kv"}
TRAFFIC_COLOR = {"H": S.CLASS_COLORS["hbm"], "K": S.CLASS_COLORS["kv"]}
BASE_CONTEXT = 2048  # the first row of the map; the row below is the empty strip
FLOOR = 512  # lowest context drawn


def cell_class(r: dict) -> str:
    """Key of the class colour of a cell: the capacity tier where it wins, else the Phase 2 winner, else 'none'."""
    if r["capacity_tier_wins"]:
        return "capacity"
    if r["status"] == "empty":
        return "none"
    return CLASS_OF_WINNER[r["winner"]]  # a KeyError means a winning class this figure has no colour for


def plot(set_name: str = SET_NAME, scope: str = SCOPE):
    cells = [r for r in S.read_csv("F2") if r["constraint_set"] == set_name and r["scope"] == scope]
    drawn = [r for r in S.read_csv("F2_traffic") if r["constraint_set"] == set_name and r["scope"] == scope]  # empty for other variants
    batches = sorted({r["batch"] for r in cells})
    contexts = sorted({r["context"] for r in cells})
    x_of = lambda b: math.log(b, 4)  # noqa: E731
    y_of = lambda c: math.log2(c / BASE_CONTEXT)  # noqa: E731
    ys = {c: y_of(c) for c in contexts}

    fig = S.headline("Compress above C*, buy bandwidth below")
    ax = fig.add_axes([0.105, 0.2, 0.745, 0.625])
    ax.set_xlim(-0.5, len(batches) - 0.5)
    ax.set_ylim(y_of(FLOOR), len(contexts) - 0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([x_of(b) for b in batches], [str(b) for b in batches])
    rows = [FLOOR, 2 * FLOOR, *contexts]
    ax.set_yticks([y_of(c) for c in rows], [S.format_tokens(c) for c in rows])
    ax.tick_params(length=0, labelsize=S.VISUAL_TICK, pad=8)
    ax.set_xlabel("Batch size (requests)", fontsize=S.VISUAL_TEXT, color=S.INK_2, labelpad=10)
    ax.set_ylabel("Context length (tokens)", fontsize=S.VISUAL_TEXT, color=S.INK_2, labelpad=10)

    used = set()
    for r in cells:
        cls = cell_class(r)
        used.add(cls)
        fill = S.NONE_FILL if cls == "none" else S.CLASS_COLORS[cls]
        ax.add_patch(Rectangle((x_of(r["batch"]) - 0.5, ys[r["context"]] - 0.5), 1, 1, facecolor=fill, edgecolor=S.SURFACE, linewidth=3.5, zorder=1))

    # the C* and capacity-wall curves: on the fine batch grid of the traffic data, else (other variants) at the powers of two of F2_lines
    if drawn:
        curve = lambda kind: sorted((x_of(r["batch"]), y_of(r["context"])) for r in drawn if r["kind"] == kind and r["context"])  # noqa: E731
    else:
        lines = [r for r in S.read_csv("F2_lines") if r["constraint_set"] == set_name and r["scope"] == scope]
        curve = lambda kind: sorted((x_of(r["batch"]), y_of(r["context"])) for r in lines if r["kind"] == kind and r["context"])  # noqa: E731
    halo = [pe.withStroke(linewidth=3.6, foreground=S.SURFACE)]
    cstar, wall = curve("Cstar"), curve("C2")
    ax.plot(*zip(*cstar), color=S.INK, lw=1.4, zorder=3, path_effects=halo)
    ax.plot(*zip(*wall), color=S.INK, lw=1.4, ls=(0, (5, 3)), zorder=3, path_effects=halo)

    def label(x, y, text, **kw):
        ax.text(x, y, text, fontsize=S.VISUAL_TEXT, fontweight="bold", color=S.INK, zorder=6, va="center",
                path_effects=[pe.withStroke(linewidth=4, foreground=S.SURFACE)], **kw)

    label(cstar[-1][0] + 0.07, cstar[-1][1], "C*", ha="left")
    # the wall is named along its line, above it
    def on_wall(x):
        return next(y0 + (y1 - y0) * (x - x0) / (x1 - x0) for (x0, y0), (x1, y1) in zip(wall, wall[1:]) if x0 <= x <= x1)

    xa, xb = 2.6, 3.0
    (pa, pb) = ax.transData.transform([(xa, on_wall(xa)), (xb, on_wall(xb))])
    angle = math.degrees(math.atan2(pb[1] - pa[1], pb[0] - pa[0]))
    xm = (xa + xb) / 2
    label(xm, on_wall(xm) + 0.65, "capacity wall", ha="center", rotation=angle, rotation_mode="anchor")

    # real traffic: the step-weighted mean context, orange while below C*(B) and violet from the crossing batch B*; beyond the
    # capacity wall (class W) the baseline does not hold the batch, and the line is drawn thin and dotted
    x_left, x_right = -0.5, len(batches) - 0.5
    for trace in dict.fromkeys(r["trace"] for r in drawn if r["kind"] == "traffic"):
        line = sorted((r for r in drawn if r["kind"] == "traffic" and r["trace"] == trace), key=lambda r: r["batch"])
        y = y_of(line[0]["context"])
        xs = [x_left, *(x_of(r["batch"]) for r in line[1:]), x_right]
        runs = []  # (x0, x1, class): the segment from one grid batch to the next takes the class of the first
        for x0, x1, r in zip(xs, xs[1:], line):
            if runs and runs[-1][2] == r["class"]:
                runs[-1][1] = x1
            else:
                runs.append([x0, x1, r["class"]])
        ax.plot([x_left, x_right], [y, y], color=S.SURFACE, lw=5.4, zorder=3.9, solid_capstyle="butt")
        for x0, x1, cls in runs:
            if cls == "W":
                ax.plot([x0, x1], [y, y], color=S.INK_2, lw=1.6, ls=(0, (1.5, 2)), zorder=4, solid_capstyle="butt")
            else:
                ax.plot([x0, x1], [y, y], color=TRAFFIC_COLOR[cls], lw=2.8, zorder=4, solid_capstyle="butt")
        cross = next(r for r in drawn if r["kind"] == "crossing" and r["trace"] == trace)
        if cross["batch"]:
            ax.plot([x_of(cross["batch"])], [y], marker="o", markersize=10, color=S.CLASS_COLORS["kv"], markeredgecolor=S.SURFACE,
                    markeredgewidth=2.2, zorder=5)
        ax.annotate(line[0]["label"], (x_right, y), xytext=(10, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=S.VISUAL_TEXT, color=S.INK, annotation_clip=False)

    keys = tuple(S.KEY_CLASSES) + ((("none", "None fits"),) if "none" in used else ())
    S.class_key(fig, 0.105, 0.045, keys)
    return S.save(fig, NAME)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="F2 regime map; the real-traffic lines appear for the default variant only")
    parser.add_argument("--set", dest="set_name", default=SET_NAME, help=f"constraint set (default: {SET_NAME})")
    parser.add_argument("--scope", default=SCOPE, choices=("published range", "unrestricted"), help=f"scope (default: {SCOPE})")
    args = parser.parse_args(argv)
    for path in plot(args.set_name, args.scope):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
