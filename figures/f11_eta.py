"""F11: production kernels reach about 70% of the roofline bound (data: F11.csv, from data/measurements/eta_literature.csv).

    python f11_eta.py

Speaker notes

Each point is one published decode step time on a datacenter GPU: x is the step time the roofline model predicts on that GPU
(weights and KV bytes over the printed bandwidth, FLOPs over the printed peak), y is the measured step time. Both axes are
logarithmic. The solid line is the bound (efficiency eta = 1, measured = predicted); the two dashed lines are eta = 0.7 and
eta = 0.3, measured = predicted / eta. Blue circles are production kernels (FlashDecoding++, vLLM, TensorRT-LLM, OpenPPL,
FlashDecoding, DeepSpeed); grey triangles are Hugging Face Transformers in eager mode. Production kernels lie near the eta = 0.7
line, eager Hugging Face near the eta = 0.3 line.

Where the numbers come from
- eta of a point is predicted / measured step time. Medians of the drawn points: production kernels 0.69, Hugging Face eager
  0.27. The calibrated case of `kvroofline.memory.efficiency` takes eta = 0.70 for weight traffic and 0.65 for KV traffic from the
  production-kernel points of the weight-bound and the KV-bound regime (n = 40 and n = 6 among the drawn points; the KV value is the
  median of the four FlashDecoding++ KV-bound points, 0.48 to 0.68).
- Sources: Chen 2026 (arXiv 2605.30571), SLIM (2607.29575), FlashDecoding++ (2311.01282), Recasens 2025 (2503.08311).

Caveats
- Drawn: datacenter GPUs (A100-80GB, H100), tiers A (printed value) and B (read from a figure) and no flag, 73 of the 381
  measurements. Not drawn: tier B2 (derived from a speedup bar and a throughput marker; the error compounds), tier C
  (ambiguous), consumer and other GPUs (RTX 3090, L4, L40S, MI210) and the two flagged groups (ChatGLM2-6B KV path at 8K tokens
  and beyond, OPT-6.7B beyond 2K tokens without the asynchronized softmax). All are in the data file.
- Only 6 production-kernel points are KV-traffic-bound (rho >= 1), with eta from 0.21 to 0.68; the KV value 0.65 is the weakest
  number of the calibration. No compute-bound decode point exists in the data, so the
  compute efficiency of the calibrated case is an assumption (equal to the weight value).
- The predicted time is the model's roofline time at the printed peaks, not a tuned prediction; the drawn batch sizes (1 to 256)
  and contexts (128 to 32K tokens) are those of the papers.
"""

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import style as S

PRODUCTION, EAGER = "production kernels", "Hugging Face eager"
STYLE = {PRODUCTION: {"color": S.BLUE[500], "marker": "o"}, EAGER: {"color": S.MUTED, "marker": "^"}}
LINES = ((1.0, "η = 1 (the bound)", "-"), (0.7, "η = 0.7", "--"), (0.3, "η = 0.3", "--"))
XLIM, YLIM = (4.0, 30.0), (4.0, 110.0)
XTICKS, YTICKS = (5, 10, 20), (5, 10, 20, 50, 100)
MARKER_SIZE = 12  # pt


def plot(name: str = "f11_eta"):
    rows = [r for r in S.read_csv("F11") if r["plotted"]]
    fig = S.headline("Production kernels reach about 70% of the bound")
    ax = fig.add_axes([0.085, 0.19, 0.74, 0.62])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    for axis, ticks in ((ax.xaxis, XTICKS), (ax.yaxis, YTICKS)):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.tick_params(labelsize=S.VISUAL_TICK, length=5, color=S.AXIS, pad=6)
    ax.set_xlabel("Predicted step time at the roofline bound (ms)", fontsize=S.VISUAL_TEXT, color=S.INK_2, labelpad=10)
    ax.set_ylabel("Measured step time (ms)", fontsize=S.VISUAL_TEXT, color=S.INK_2, labelpad=10)
    S.style_axes(ax, grid=False)

    x_end = XLIM[1]
    for eta, label, dash in LINES:
        ax.plot(XLIM, [x / eta for x in XLIM], color=S.INK if eta == 1.0 else S.INK_2, lw=S.MARK_LINE, ls=dash, zorder=2)
        ax.annotate(label, (x_end, x_end / eta), xytext=(10, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=S.VISUAL_TEXT, color=S.INK, annotation_clip=False)

    for group in (EAGER, PRODUCTION):  # production kernels on top
        mine = [r for r in rows if r["engine_group"] == group]
        ax.scatter([r["predicted_step_ms"] for r in mine], [r["measured_step_ms"] for r in mine], s=MARKER_SIZE ** 2,
                   marker=STYLE[group]["marker"], color=STYLE[group]["color"], edgecolor=S.SURFACE, linewidth=1.2, zorder=4)

    handles = [Line2D([], [], linestyle="", markersize=MARKER_SIZE, markeredgecolor=S.SURFACE, label=group, **STYLE[group])
               for group in (PRODUCTION, EAGER)]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.075, 0.015), ncol=2, fontsize=S.VISUAL_TEXT, frameon=False,
               labelcolor=S.INK_2, handletextpad=0.4, columnspacing=2.5)
    return S.save(fig, name)


def main():
    for path in plot():
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
