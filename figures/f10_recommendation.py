"""F10: which memory upgrade first, by context length (data: F10.csv).

    python f10_recommendation.py [--ranking throughput|energy|edp] [--set "up to HBM3E"] [--scope "published range"|unrestricted] [--batch 16]

Speaker notes

One horizontal bar per reference model on a log context axis (1K to 256K tokens, K = 1,024). Each bar is cut into
segments by the first intervention of each context interval: orange is higher HBM bandwidth (for the energy ranking, the
newest HBM generation), violet is KV compression, green is a capacity tier. Default view: batch 16, constraint set "up to
HBM3E", throughput ranking, published range. The tag at the top right names the view when it is not the default except for
the batch size, which it always names.

Definitions
- C*: first context at which KV compression beats the largest HBM bandwidth factor k of the constraint set (rho > rho*).
  The throughput boundary is used for the throughput ranking, C*_E for energy, C*_EDP for the energy-delay product.
- C2: capacity wall, the context at which the KV cache no longer fits next to the weights on the chip count that holds the
  weights. Beyond it the first lever is a capacity tier.
- C3: end of the accuracy evidence of the KV designs, the largest of the FP8, INT4 and Quest extents (32K tokens for
  Llama-3-8B and Llama-3-70B, 64K for the two Qwen3 models, 8K for DeepSeek-V3). Not used with `--scope unrestricted`.
- Ticks: a dark tick above a bar marks C* where the violet segment starts and C2 (labelled "capacity wall") where the green
  segment starts. The labels appear once, on the first bar that shows the tick.

Segments, in order along the bar: orange below C*; violet from C* to min(C2, C3); orange again from C3 to C2 where C3 < C2
(past the end of the evidence only HBM bandwidth remains); green beyond C2. The violet segment is empty when C3 <= C*
(no crossing inside the published range: Llama-3-8B at batch 1, Qwen3-30B-A3B at batch 1, DeepSeek-V3, Qwen3-Next at
batch 1) or when C2 <= C* (the wall comes first: Llama-3-70B at batch 16 and above, Qwen3-Next-80B-A3B at batch 256). A bar that
has no green segment has its capacity wall beyond 256K.

Beyond C2 the direction of the Phase 5 plan (Section 2.3) is KV compression inside the published range (it moves the wall
by about 1/s), then a capacity tier; the green segment shows the tier, the lever that remains once the wall is reached.

Where each number comes from
- The intervals are `interval_rows_f10` of `kvroofline.analysis.figure_data` from the boundary tables of
  `kvroofline.dse.regime_config`; the CSV columns `lo`, `hi`, `tail_lo` and `tail_hi` are the segment edges.
- Direction check (Phase 5 plan, Section 2.4): `share_follow` in the CSV is the share of workloads whose regime-map winner is
  the class of the segment (all batches of the model on the same side of C*; beyond C2, the capacity-bound workloads of the
  three-tier maps). Not drawn.
- Worked configuration per regime and the capacity-tier frontier: `F10_worked.csv` and `F10_frontier.csv`. Not drawn.
"""

import argparse

from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import style as S

MODELS = (("Llama-3-8B", "dense"), ("Llama-3-70B", "dense"), ("Qwen3-30B-A3B", "MoE"), ("DeepSeek-V3", "MLA-MoE"),
          ("Qwen3-Next-80B-A3B", "hybrid"))
INTERVALS = ("below C*", "C* to min(C2, C3)", "beyond C2")
CLASS_OF = {"HBM bandwidth": "hbm", "HBM generation": "hbm", "KV compression": "kv", "capacity tier": "capacity"}
XMIN, XMAX = 1024, 262144
TICKS = (1024, 4096, 16384, 65536, 262144)
DEFAULT = ("throughput", "up to HBM3E", "published range", 16)
RANKING_NAMES = {"throughput": "throughput", "energy": "energy", "edp": "energy-delay product"}


def segments(by: dict, model: str) -> list[tuple[float, float, str]]:
    """(lo, hi, class) of the coloured segments of a model's bar, in order; hi is infinite for the open end."""
    inf = float("inf")
    r1, r2, r3 = (by[(model, interval)] for interval in INTERVALS)
    out = []
    if r1["status"] == "present":
        out.append((r1["lo"], r1["hi"] or inf, CLASS_OF[r1["first"]]))
    if r1.get("tail_lo"):
        out.append((r1["tail_lo"], r1["tail_hi"], CLASS_OF[r1["first"]]))
    if r2["status"] == "present":
        out.append((r2["lo"], r2["hi"] or inf, CLASS_OF[r2["first"]]))
    if r3["status"] == "present":
        out.append((r3["lo"], inf, CLASS_OF[r3["then"]]))  # beyond C2 compression comes first in the plan; the bar shows the tier
    return sorted(out)


def plot(ranking: str = DEFAULT[0], set_name: str = DEFAULT[1], scope: str = DEFAULT[2], batch: int = DEFAULT[3], name: str | None = None):
    rows = [r for r in S.read_csv("F10") if (r["ranking"], r["constraint_set"], r["scope"], r["batch"]) == (ranking, set_name, scope, batch)]
    by = {(r["model"], r["interval"]): r for r in rows}

    tag = f"batch {batch}"
    extras = [text for value, default, text in ((ranking, DEFAULT[0], RANKING_NAMES[ranking]), (set_name, DEFAULT[1], set_name), (scope, DEFAULT[2], scope))
              if value != default]
    if extras:
        tag += ", " + ", ".join(extras)
    fig = S.headline("Which memory upgrade first, by context length", tag)

    ax = fig.add_axes([0.255, 0.22, 0.705, 0.60])
    n = len(MODELS)
    height = 0.48
    ax.set_xscale("log", base=2)
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(n - 0.5 + 0.1, -0.5 - 0.7)
    ax.xaxis.set_major_locator(FixedLocator(TICKS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: S.format_tokens(v)))
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(S.AXIS)
    ax.tick_params(axis="x", labelsize=S.VISUAL_TICK, length=5, color=S.AXIS, pad=6)
    ax.set_xlabel("Context length (tokens)", fontsize=S.VISUAL_TEXT, color=S.INK_2, labelpad=10)
    ax.grid(False)

    labelled = set()
    for i, (model, kind) in enumerate(MODELS):
        ax.text(-0.025, i - 0.1, model, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=S.VISUAL_TEXT + 2, fontweight="bold", color=S.INK)
        ax.text(-0.025, i + 0.2, kind, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=S.VISUAL_TICK, color=S.MUTED)
        for lo, hi, cls in segments(by, model):
            lo, hi = max(lo, XMIN), min(hi, XMAX)
            if hi <= lo:
                continue
            ax.add_patch(Rectangle((lo, i - height / 2), hi - lo, height, facecolor=S.CLASS_COLORS[cls], edgecolor=S.SURFACE, linewidth=3.0, zorder=3))
        # switch points: where the violet segment starts (C*) and where the green one starts (the capacity wall)
        r2, r3 = by[(model, INTERVALS[1])], by[(model, INTERVALS[2])]
        for key, present, value, label in (("cstar", r2["status"] == "present", r2["lo"], "C*"), ("wall", r3["status"] == "present", r3["lo"], "capacity wall")):
            if not present or not XMIN < value < XMAX:
                continue
            top = i - height / 2
            ax.plot([value, value], [top - 0.02, top - 0.13], color=S.INK, lw=S.MARK_LINE, solid_capstyle="butt", zorder=5)
            if key not in labelled:
                labelled.add(key)
                ax.text(value, top - 0.16, label, ha="center", va="bottom", fontsize=S.VISUAL_TEXT, color=S.INK, zorder=6)

    S.class_key(fig, 0.255, 0.05)
    return S.save(fig, name or "f10_recommendation")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ranking", default=DEFAULT[0], choices=("throughput", "energy", "edp"))
    parser.add_argument("--set", dest="set_name", default=DEFAULT[1], choices=("HBM3 only", "up to HBM3E", "up to HBM4"))
    parser.add_argument("--scope", default=DEFAULT[2], choices=("published range", "unrestricted"))
    parser.add_argument("--batch", type=int, default=DEFAULT[3], choices=(1, 16, 64, 256))
    a = parser.parse_args()
    suffix = "" if (a.ranking, a.set_name, a.scope, a.batch) == DEFAULT else "_" + "_".join(str(v).replace(" ", "-") for v in (a.ranking, a.set_name, a.scope, a.batch))
    for path in plot(a.ranking, a.set_name, a.scope, a.batch, "f10_recommendation" + suffix):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
