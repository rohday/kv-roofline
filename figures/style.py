"""Shared style of the Phase 5 figures: palette, ink colours, type sizes, slide-sized canvas, CSV access and saving.

The figures are static 16:9 slide figures (13.33 x 7.5 in). Colour follows one rule set:

- One fixed hue per intervention class in every figure (`CLASS_COLORS`). The hues are slots 2, 3 and 5 to 8 of the
  documented categorical palette in the order below, with the baseline in the muted ink; slot 1 (blue) is kept for the
  sequential ramp and the ordinal ramp, so that a class never has the colour of the values it sits on.
- Sequential values (speedup) use one hue, light to dark (`SEQUENTIAL`, steps 100 to 700 of the blue ramp); an ordered
  variable with few levels (the batch size) takes three steps of the same ramp (`ORDINAL`, none lighter than step 250).
- Text is set in the ink colours, never in a series colour; the one exception is a letter inside a fill, which is white or
  near-black by the luminance of the fill.

Palette validation (`node validate_palette.js "<hex,...>" --mode light`, surface `SURFACE`): the classes that share a panel
(HBM, KV, combined) pass all-pairs (worst CVD delta E 9.2, normal vision 27.6); the six hues in the order of `CLASS_ORDER`
pass the adjacent-pair gates (worst CVD 9.1, normal 19.6), where all-pairs cannot hold for more than three hues, so the
fourth to sixth classes only appear beside their name. Aqua, yellow and magenta are below 3:1 against the surface, which
the legends and labels next to every mark relieve.
"""

import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("FIGURE_DATA", ROOT.parent / "results" / "phase5" / "figures"))
OUT_DIR = ROOT / "out"

# surfaces and ink
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# intervention classes: the fixed identity of each class in every figure
CLASS_COLORS = {
    "hbm": "#eb6834",  # orange
    "kv": "#6250d6",  # violet
    "combined": "#1baf7a",  # aqua
    "sram": "#eda100",  # yellow
    "onchip": "#e87ba4",  # magenta
    "capacity": "#008300",  # green
    "baseline": MUTED,
}
CLASS_ORDER = ("hbm", "kv", "combined", "sram", "onchip", "capacity")
CLASS_NAMES = {
    "hbm": "higher HBM bandwidth",
    "kv": "KV compression",
    "combined": "HBM and KV combined",
    "sram": "larger SRAM",
    "onchip": "on-chip tier",
    "capacity": "capacity tier",
    "baseline": "baseline",
}

# blue ramp, steps 100 to 700 (light to dark)
BLUE = {100: "#cde2fb", 150: "#b7d3f6", 200: "#9ec5f4", 250: "#86b6ef", 300: "#6da7ec", 350: "#5598e7", 400: "#3987e5",
        450: "#2a78d6", 500: "#256abf", 550: "#1c5cab", 600: "#184f95", 650: "#104281", 700: "#0d366b"}
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_sequential", [BLUE[s] for s in sorted(BLUE)])
ORDINAL = (BLUE[250], BLUE[450], BLUE[650])

# diverging pair for polarity (gain against loss, margin against shortfall): blue above the midpoint, red below, neutral
# gray at the midpoint, three stops per arm
NEUTRAL = "#f0efec"
RED_ARM = ("#8f1f1f", "#e34948", "#f3b9b7")  # dark to light, light end next to the midpoint
DIVERGING = LinearSegmentedColormap.from_list("blue_red_diverging", [*RED_ARM, NEUTRAL, BLUE[250], BLUE[450], BLUE[650]])


def diverging_norm(vmin: float, vmax: float, center: float = 1.0) -> TwoSlopeNorm:
    """Normalization with the neutral midpoint at `center`; the arms are scaled separately."""
    return TwoSlopeNorm(center, vmin=vmin, vmax=vmax)

# type sizes in points at 13.33 x 7.5 in (a slide)
TITLE_SIZE = 20
LABEL_SIZE = 13
TICK_SIZE = 12
LEGEND_SIZE = 12
NOTE_SIZE = 11.5
SLIDE = (13.333, 7.5)

MARK_LINE = 1.6  # pt, ~2 px
MARK_SIZE = 7.5  # pt, marker diameter

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": TICK_SIZE,
    "axes.labelsize": LABEL_SIZE,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 1.0,
    "axes.facecolor": SURFACE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.minor.size": 2.5,
    "ytick.minor.size": 2.5,
    "legend.fontsize": LEGEND_SIZE,
    "legend.frameon": False,
    "legend.labelcolor": INK,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "axes.unicode_minus": True,
    "svg.fonttype": "none",
})


def read_csv(name: str) -> list[dict]:
    """Rows of `<name>.csv` in the figure-data directory, with numbers and flags converted (empty fields are None)."""
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing; run `python -m kvroofline.analysis.figure_data` from the repository root first")
    with path.open(newline="") as f:
        return [{k: _convert(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _convert(value: str):
    if value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def new_figure(title: str, subtitle: str | None = None):
    """A slide-sized figure with its one-line title (the takeaway) at the top left."""
    fig = plt.figure(figsize=SLIDE, dpi=100)
    fig.text(0.035, 0.955, title, fontsize=TITLE_SIZE, fontweight="bold", color=INK, ha="left", va="center")
    if subtitle:
        fig.text(0.035, 0.915, subtitle, fontsize=NOTE_SIZE + 0.5, color=INK_2, ha="left", va="center")
    return fig


def save(fig, name: str) -> list[Path]:
    """Write `figures/out/<name>.png` (200 dpi) and `.svg`."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, kwargs in (("png", {"dpi": 200}), ("svg", {})):
        path = OUT_DIR / f"{name}.{ext}"
        fig.savefig(path, **kwargs)
        paths.append(path)
    plt.close(fig)
    return paths


def luminance(color) -> float:
    """WCAG relative luminance of a colour."""
    def channel(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in to_rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ink_on(fill) -> str:
    """White or near-black text for a label set inside a fill."""
    return INK if luminance(fill) > 0.30 else "#ffffff"


def style_axes(ax, grid: bool = True) -> None:
    """Hairline recessive grid and axis rules."""
    ax.set_facecolor(SURFACE)
    if grid:
        ax.grid(True, which="major", color=GRID, linewidth=0.8, linestyle="-")
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def format_tokens(value: float | None) -> str:
    """Context length as 2K, 7.8K, 84K, 1.3M (K = 1,024 tokens, as the grid)."""
    if value is None:
        return "none"
    if value >= 1024 * 1024:
        return f"{value / 1024 ** 2:.1f}M"
    if value >= 1024:
        v = value / 1024
        return f"{v:.0f}K" if v >= 10 or abs(v - round(v)) < 0.05 else f"{v:.1f}K"
    return f"{value:.0f}"


# visual-first figures (F2, F10): one point per figure, colour carries the class, text only at 14 pt and above
NONE_FILL = "#e4e3dd"  # nothing fits or nothing is allowed
HEADLINE_SIZE = 28
VISUAL_TEXT = 15
VISUAL_TICK = 14
KEY_CLASSES = (("hbm", "HBM bandwidth"), ("kv", "KV compression"), ("capacity", "Capacity tier"))


def headline(title: str, tag: str | None = None):
    """A slide-sized figure with the title (the point, about 8 words) at the top left and an optional grey tag at the top right."""
    fig = plt.figure(figsize=SLIDE, dpi=100)
    fig.text(0.04, 0.925, title, fontsize=HEADLINE_SIZE, fontweight="bold", color=INK, ha="left", va="center")
    if tag:
        fig.text(0.96, 0.925 if len(tag) <= 12 else 0.855, tag, fontsize=VISUAL_TEXT, color=MUTED, ha="right", va="center")  # a long tag goes below the title
    return fig


def class_key(fig, x: float, y: float, entries=KEY_CLASSES, gap: float = 0.03):
    """Compact horizontal colour key in figure coordinates, left edge at `x`, vertical centre at `y`."""
    from matplotlib.patches import Rectangle

    renderer = fig.canvas.get_renderer()
    w, h = SLIDE
    side = 0.2 / h  # swatch edge, 0.2 in
    for cls, label in entries:
        color = NONE_FILL if cls == "none" else CLASS_COLORS[cls]
        fig.add_artist(Rectangle((x, y - side / 2), side * h / w, side, transform=fig.transFigure, facecolor=color, edgecolor="none"))
        x += side * h / w + 0.008
        t = fig.text(x, y, label, fontsize=VISUAL_TEXT, color=INK_2, ha="left", va="center")
        x = t.get_window_extent(renderer).x1 / (w * fig.dpi) + gap
