"""Threshold tables for the analytical attention model (no measurements).

The power-law exponent alpha and the sink and recent-window shares of
`kvroofline.workload.attention` are unknown inputs. This script reports the
condition on alpha under which a result holds, for a few settings of the shares:
the smallest alpha at which a token budget misses at most 1% or 5% of the
attention, and the smallest alpha at which 1 GiB of SRAM gives at least 2% or
5% step-time gain. Run from the repository root:

    python -m kvroofline.dse.attention_report
"""

from dataclasses import replace

from kvroofline.workload.attention import (
    UNIFORM,
    AttentionShape,
    effective_tokens,
    key_score_noise,
    min_alpha_for_missed_mass,
    missed_mass,
    value_output_noise,
)
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.hierarchical_roofline import evaluate_decode
from kvroofline.workload.kv_formats import BF16, INT2_KIVI, INT4, INT8
from kvroofline.workload.model_params import LLAMA3_8B
from kvroofline.workload.sparsity import QuestSparsity
from kvroofline.dse.grid import DEFAULT_GRID

MiB = 2**20
CONTEXTS = tuple(8192 * 2**k for k in range(6))  # 8K to 256K
BUDGETS = (1024, 2048, 4096)
MISSED_TARGETS = (0.01, 0.05)
GAIN_TARGETS = (0.02, 0.05)
# (label, n_sink, s_sink, n_recent, s_recent): settings of the sink and recent-window shares.
SHARE_SETTINGS = (
    ("none", 0, 0.0, 0, 0.0),
    ("10% / 20%", 4, 0.10, 64, 0.20),
    ("30% / 30%", 4, 0.30, 64, 0.30),
)
ALPHA_MAX = 4.0
SRAM_BANDWIDTHS = (5.5e12, 16e12)
WORKLOADS = ((32768, 16), (131072, 8))  # (context, batch) for Llama-3-8B in BF16
ALPHAS = (0.0, 0.5, 1.0, 1.5, 2.0)
SCALING_CONTEXTS = (8192, 32768, 131072, 262144)
QUANT_ALPHAS = (1.0, 2.0)
QUANT_FORMATS = (INT8, INT4, INT2_KIVI)
GAIN_TOL = 1e-4


def _shape(setting: tuple, alpha: float) -> AttentionShape:
    _, n_sink, s_sink, n_recent, s_recent = setting
    return AttentionShape(n_sink, s_sink, n_recent, s_recent, alpha)


def _fmt(alpha: float | None) -> str:
    return f">{ALPHA_MAX:g}" if alpha is None else f"{alpha:.2f}"


def missed_mass_threshold_rows(target: float) -> list[list[str]]:
    """Smallest alpha with missed mass <= target, one row per share setting and budget, one column per context."""
    rows = []
    for label, n_sink, s_sink, n_recent, s_recent in SHARE_SETTINGS:
        for k in BUDGETS:
            alphas = [
                min_alpha_for_missed_mass(target, c, k, n_sink, s_sink, n_recent, s_recent, alpha_max=8.0)
                for c in CONTEXTS
            ]
            rows.append([label, str(k), *("> 8" if a is None else f"{a:.2f}" for a in alphas)])
    return rows


def context_scaling_rows(budget: int = 1024, setting: tuple = SHARE_SETTINGS[2]) -> list[list[str]]:
    """Missed mass in percent against context for several values of alpha, with the given shares."""
    return [
        [f"{alpha:g}", *(f"{100 * missed_mass(_shape(setting, alpha), c, budget):.2f}" for c in SCALING_CONTEXTS)]
        for alpha in ALPHAS
    ]


def effective_token_rows(setting: tuple = SHARE_SETTINGS[1]) -> list[list[str]]:
    shapes = [("uniform", UNIFORM)] + [(f"alpha = {a:g}", _shape(setting, a)) for a in ALPHAS[1:]]
    return [[name, *(f"{effective_tokens(shape, c):,.0f}" for c in CONTEXTS)] for name, shape in shapes]


def quantization_rows(context: int = 131072, group_size: int = 32, setting: tuple = SHARE_SETTINGS[1]) -> list[list[str]]:
    """Relative key-score and value-output noise in percent at one context."""
    shapes = [UNIFORM] + [_shape(setting, a) for a in QUANT_ALPHAS]
    rows = []
    for fmt in QUANT_FORMATS:
        key = [f"{100 * key_score_noise(fmt.bits, group_size, r):.1f}" for r in (1.0, 3.0)]
        values = [
            f"{100 * value_output_noise(fmt.bits, group_size, effective_tokens(shape, context)):.2f}" for shape in shapes
        ]
        rows.append([fmt.name, *key, *values])
    return rows


def sram_gain(shape: AttentionShape, context: int, batch: int, sram_bandwidth: float, budget: int = 1024) -> float:
    """Step-time gain of 1 GiB of SRAM over the baseline with uniform access, Llama-3-8B, BF16, Quest."""
    sparsity = QuestSparsity(token_budget=budget)
    base = evaluate_decode(LLAMA3_8B, context, batch, BASELINE, BF16, sparsity)
    hw = replace(BASELINE, sram_capacity=1024 * MiB, sram_bandwidth=sram_bandwidth)
    return base.t_summed / evaluate_decode(LLAMA3_8B, context, batch, hw, BF16, sparsity, attention=shape).t_summed


def min_alpha_for_sram_gain(
    target: float, setting: tuple, context: int, batch: int, sram_bandwidth: float, budget: int = 1024
) -> tuple[float | None, float]:
    """Smallest alpha in [0, ALPHA_MAX] with gain >= 1 + target, and the gain at ALPHA_MAX.

    The gain rises with alpha (checked on a grid in the tests), so the threshold
    is found by bisection. The threshold is None if the gain at ALPHA_MAX is below the target.
    """

    def gain(alpha: float) -> float:
        return sram_gain(_shape(setting, alpha), context, batch, sram_bandwidth, budget)

    best = gain(ALPHA_MAX)
    if best < 1 + target:
        return None, best
    if gain(0.0) >= 1 + target:
        return 0.0, best
    lo, hi = 0.0, ALPHA_MAX
    while hi - lo > 1e-4:
        mid = (lo + hi) / 2
        if gain(mid) < 1 + target:
            lo = mid
        else:
            hi = mid
    return hi, best


def sram_threshold_rows(budget: int = 1024) -> list[list[str]]:
    """Alpha thresholds for a 2% and a 5% gain, and the gain at alpha = ALPHA_MAX, per workload, bandwidth and share setting."""
    rows = []
    for context, batch in WORKLOADS:
        for bw in SRAM_BANDWIDTHS:
            for setting in SHARE_SETTINGS:
                found = [min_alpha_for_sram_gain(t, setting, context, batch, bw, budget) for t in GAIN_TARGETS]
                rows.append(
                    [
                        f"{context // 1024}K, {batch}",
                        f"{bw / 1e12:g}",
                        setting[0],
                        *(_fmt(a) for a, _ in found),
                        f"{100 * (found[0][1] - 1):.2f}",
                    ]
                )
    return rows


def max_sram_gain(shape: AttentionShape, budget: int = 1024) -> tuple[float, int, int, str]:
    """Largest step-time gain of 1 GiB of SRAM at 16 TB/s over the baseline, Llama-3-8B, over the sweep workloads.

    Returns the gain with the context, batch and KV format where it occurs. Only workloads
    that fit in HBM at baseline are considered.
    """
    sparsity = QuestSparsity(token_budget=budget)
    hw = replace(BASELINE, sram_capacity=1024 * MiB, sram_bandwidth=16e12)
    best = (1.0, 0, 0, "")
    for context in DEFAULT_GRID.contexts:
        for batch in DEFAULT_GRID.batches:
            for fmt in DEFAULT_GRID.kv_formats:
                base = evaluate_decode(LLAMA3_8B, context, batch, BASELINE, fmt, sparsity)
                if not base.feasible:
                    continue
                gain = base.t_summed / evaluate_decode(LLAMA3_8B, context, batch, hw, fmt, sparsity, attention=shape).t_summed
                if gain > best[0]:
                    best = (gain, context, batch, fmt.name)
    return best


def _print(title: str, header: list[str], rows: list[list[str]]) -> None:
    print(f"\n{title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def main() -> None:
    contexts = [f"{c // 1024}K" for c in CONTEXTS]
    for target in MISSED_TARGETS:
        _print(
            f"Smallest alpha at which the missed mass is at most {100 * target:g}%",
            ["Sink / recent share", "Budget", *contexts],
            missed_mass_threshold_rows(target),
        )
    _print(
        "Missed mass at budget 1024 (%) against alpha, sink / recent shares 30% / 30%",
        ["alpha", *(f"{c // 1024}K" for c in SCALING_CONTEXTS)],
        context_scaling_rows(),
    )
    _print(
        "Effective tokens N_eff, sink / recent shares 10% / 20%",
        ["Concentration", *contexts],
        effective_token_rows(),
    )
    _print(
        "Quantization noise at 128K, G=32 (%), value-output noise with shares 10% / 20%",
        ["Format", "Key score, ratio 1", "Key score, ratio 3", "Value output, uniform", *(f"Value output, alpha = {a:g}" for a in QUANT_ALPHAS)],
        quantization_rows(),
    )
    _print(
        f"Smallest alpha at which 1 GiB of SRAM gives the stated step-time gain (Llama-3-8B, BF16, Quest-1K; alpha up to {ALPHA_MAX:g})",
        ["Context, batch", "SRAM TB/s", "Sink / recent share", "Gain >= 2%", "Gain >= 5%", f"Gain at alpha = {ALPHA_MAX:g} (%)"],
        sram_threshold_rows(),
    )
    shapes = [("uniform", UNIFORM)] + [(f"alpha = {ALPHA_MAX:g}, {s[0]}", _shape(s, ALPHA_MAX)) for s in SHARE_SETTINGS]
    _print(
        "Largest gain of 1 GiB SRAM at 16 TB/s over the sweep workloads (Llama-3-8B, Quest-1K)",
        ["Access", "Gain", "Context", "Batch", "KV format"],
        [[n, f"{g:.3f}", str(c), str(b), f] for n, (g, c, b, f) in ((n, max_sram_gain(s)) for n, s in shapes)],
    )


if __name__ == "__main__":
    main()
