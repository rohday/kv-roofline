"""F4: measured page reuse cannot buy back on-chip capacity (data: F4.csv, F4_gains.csv, F4_marks.csv).

    python f4_onchip.py

Speaker notes

x is the on-chip capacity per chip (3D SRAM, logarithmic, 64 MiB to 16 GiB) and y the share h of the KV reads of a decode step
that the tier serves. The workload is Llama-3-8B, 32K tokens, batch 16, BF16 KV and Quest with a 2,048-token budget on one chip.
Its KV reads are K = 11.5 GiB per step: 4.0 GiB of the two dense layers, 3.75 GiB of page metadata and 3.75 GiB of selected pages.
The horizontal lines are contours of the gain G over a design without an on-chip tier, G = (1 + rho) / (1 + rho - h rho_kv
(1 - 1/q)) with rho = rho_kv = 0.77 and q = 1.93 (3D SRAM against the baseline HBM): they depend on h only, at h = 0.09, 0.23,
0.43 and 0.79 for G = 1.02, 1.05, 1.10 and 1.20. The dashed line is the capacity bound h = min(1, Cap / K): a byte can be served
from the tier only if the tier holds it, and each held byte is read once per step. Above it nothing is reachable (pale).

The magenta band is a read-set cache: the tier keeps the pages selected at the previous step and is the best case of that policy.
It is filled with the dense layers, then the metadata (both read at every step), and the room left holds selected pages, of
which the measured share o is selected again: bytes served = D + M + min(o P, room left). The band spans the lowest and the
highest measured o of the headline rows of `data/measurements/page_overlap.csv` (0.66 to 0.79). It lies on the capacity bound up
to D + M + o P (10.2 to 10.7 GiB) and then stays below 1, at 0.89 to 0.93; page reuse changes nothing below D + M = 7.75 GiB
(o does not enter) and lowers h relative to the bound above it. The gain at 4 GiB (G = 1.079) comes from holding the dense
layers and does not depend on o. At the 100 mm^2 budget (126 MiB of 3D SRAM) the bound gives G = 1.002.

Where the numbers come from
- o is the share of the oracle top-2,048-token pages (16 tokens each) that were also selected at the previous decode step, per
  head, layers 0 and 1 excluded; it is measured on Llama-3.2-3B and Qwen3-4B at 8K and 32K tokens (both query-head and KV-head
  views), 9 or 15 decode steps each. The band is the lowest and highest of the 8 mean values; at 32K tokens, the context of the
  workload, they are 0.66 to 0.71.
- The function is `kvroofline.analysis.three_tier_forms.read_set_cache_bound`; the grid is `kvroofline.dse.figure_data.f4_reuse_tables`.

Caveats
- Pages are chosen by the oracle on the full attention weights, not by the min/max rule of Quest, so the measured o is an
  upper-quality selection; Quest's own selection can differ in o. One needle-in-a-haystack prompt per context length, 16 decode
  steps, two models of 3B and 4B parameters (not Llama-3-8B), greedy decoding; Llama-3.2-3B stops after the answer and only the
  answer steps are used. The overlap with the last 2 and 4 steps (a bigger cache) is in the data file and is not drawn.
- The bound ignores the fills (pages that are not reused still have to be written into the tier) and the page granularity, and it
  keeps exactly the pages that are selected again: it overstates what a real cache serves.
- The gains are at the peak bandwidth of both tiers (the closed forms). With the row-miss efficiency of the main tier of the
  Phase 3 maps, a given h gives a larger gain, so the contours would lie lower.
- One workload; the split of K into D, M and P depends on the context and the budget (P is 33% of K here, 11% at 128K).
"""

from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import style as S

NAME = "f4_onchip"
TITLE = "Measured page reuse cannot buy back on-chip capacity"
XLIM, YLIM = (64.0, 16384.0), (0.0, 1.0)
XTICKS = (64.0, 256.0, 1024.0, 4096.0, 16384.0)
YTICKS = (0.0, 0.25, 0.5, 0.75, 1.0)
BAND_ALPHA = 0.85


def _size(mib: float) -> str:
    return f"{mib:g} MiB" if mib < 1024 else f"{mib / 1024:g} GiB"


def plot(name: str = NAME):
    rows = S.read_csv("F4")
    gains = S.read_csv("F4_gains")
    marks = {r["name"]: r["value"] for r in S.read_csv("F4_marks")}
    mib = [r["mib"] for r in rows]
    magenta = S.CLASS_COLORS["onchip"]

    fig = S.headline(TITLE)
    ax = fig.add_axes([0.085, 0.17, 0.74, 0.63])
    ax.set_xscale("log", base=2)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.xaxis.set_major_locator(FixedLocator(XTICKS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _size(v)))
    ax.set_yticks(YTICKS)
    ax.set_yticklabels([f"{v:g}" for v in YTICKS])
    ax.tick_params(labelsize=S.VISUAL_TICK, length=5, color=S.AXIS, pad=6)
    ax.set_xlabel("On-chip capacity per chip (3D SRAM)", fontsize=S.VISUAL_TEXT, color=S.INK_2, labelpad=10)
    ax.set_ylabel("Share of KV reads served on chip", fontsize=S.VISUAL_TEXT, color=S.INK_2, labelpad=10)
    S.style_axes(ax, grid=False)

    # nothing above the capacity bound is reachable
    bound = [r["share_capacity"] for r in rows]
    ax.fill_between(mib, bound, YLIM[1], color=S.NEUTRAL, linewidth=0, zorder=1)

    # contours of the gain: h depends on G only
    for r in gains:
        if r["share"] is None:
            continue
        ax.axhline(r["share"], color=S.AXIS, lw=1.3, zorder=2)
        ax.annotate(f"G = {r['gain']:.2f}", (XLIM[1], r["share"]), xytext=(10, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=S.VISUAL_TEXT, color=S.INK, annotation_clip=False)

    # budget of the maps and the reference capacity
    ax.axvline(marks["area_100mm2_mib"], color=S.MUTED, lw=1.0, zorder=2)
    ax.annotate("100 mm²", (marks["area_100mm2_mib"], 0.985), xytext=(6, 0), textcoords="offset points", ha="left", va="top",
                fontsize=S.VISUAL_TEXT, color=S.INK_2)
    ax.plot([marks["four_gib_mib"]] * 2, [0.0, 0.035], color=S.INK, lw=S.MARK_LINE, zorder=5, solid_capstyle="butt", clip_on=False)

    # read-set cache at the measured overlap
    ax.fill_between(mib, [r["share_low"] for r in rows], [r["share_high"] for r in rows], color=magenta, alpha=BAND_ALPHA, linewidth=0, zorder=3)
    ax.plot(mib, [r["share_mid"] for r in rows], color=magenta, lw=5.0, solid_capstyle="butt", zorder=3)
    ax.plot(mib, bound, color=S.INK, lw=S.MARK_LINE, ls=(0, (4, 3)), zorder=4)

    last = rows[-1]
    ax.annotate(f"read-set cache,\no = {marks['overlap_low']:.2f} to {marks['overlap_high']:.2f}", (XLIM[1], last["share_mid"]),
                xytext=(10, 0), textcoords="offset points", ha="left", va="center", fontsize=S.VISUAL_TEXT, color=S.INK, annotation_clip=False,
                linespacing=1.15)
    ax.text(5200.0, 0.60, "capacity bound\nh = Cap / K", ha="right", va="center", fontsize=S.VISUAL_TEXT, color=S.INK_2, linespacing=1.15)
    return S.save(fig, name)


def main():
    for path in plot():
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
