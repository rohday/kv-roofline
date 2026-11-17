"""Analytical model of how attention is spread over past tokens (no measurements).

Shape. For one head at one decode step over a context of C tokens, the
attention weights a_i (summing to 1) have three parts: the first n_sink
tokens share a fixed mass s_sink, the last n_recent tokens share a fixed mass
s_recent, and the remaining mass 1 - s_sink - s_recent is spread over the
other ("middle") tokens by a power law in rank, a(r) proportional to
r^(-alpha), where rank 1 is the most attended middle token. alpha = 0 is
uniform over the middle; larger alpha is more concentrated. The exponent and
the sink and recent shares are free parameters, not estimates of real
attention. Within the sink and recent groups the weight is uniform. If
C <= n_sink + n_recent there is no middle and the two shares are rescaled to
sum to 1.

Ranking. Tokens are ranked by weight, and the top-k set is the k largest
weights, whichever group they belong to. A concentrated middle can exceed the
per-token weight of the recent window, so the sinks and the recent window are
not always ranked first. The ranking is computed exactly by merging the three
groups, in constant time apart from harmonic sums.

Errors (dimensionless, for explanation; they are not task scores).
- Sparsity: the attention mass missed by a budget of k tokens, 1 - top_k_mass.
  Dropping mass m and renormalizing changes the output by about m times the
  typical value magnitude (ASSUMPTION: coefficient 1).
- Quantization: a b-bit uniform quantizer over a group range R has step
  R / (2^b - 1) and noise variance step^2 / 12 (valid when the step is small
  against the signal, so least accurate at 2 bits). The range of a group of G
  Gaussian elements is taken as the expected range of G samples times
  `outlier_ratio`; outlier_ratio = 1 means no outlier channels and larger
  values model channels that stretch the range. Noise is measured relative to
  the RMS element magnitude. The relative key-score noise is the relative
  noise of one element, and it is not averaged over tokens (conservative:
  independent per-token errors would partly average). The relative
  value-output noise is averaged over the attended tokens, so its variance
  falls as 1/N_eff (ASSUMPTION: the output has the magnitude of one value
  vector, that is, the attended values are coherent). Key and value noise are
  independent and add in quadrature.

Page view. Tokens are grouped into pages of P contiguous positions. The sink
tokens and the recent window each occupy whole pages. The hot middle tokens
are assumed to be scattered at random over positions (no spatial locality),
so each hot token sits in its own page together with P - 1 tokens of average
weight. A page read therefore captures less than the same number of top
tokens: this is the cost of page granularity.

KV placement in SRAM. With dense attention every token is read once per step
whatever its weight, so an SRAM that holds a fraction of the tokens serves
exactly that fraction of the reads: min(1, sram_tokens / context), for any
shape. The shape matters only when reads are sparse, because then the read
set is the selected tokens, and an SRAM that holds the tokens read most often
serves more than its share. Static placement cannot follow the selected set as
it changes from step to step, so the model uses read frequencies instead: a
token with attention weight a_i is selected with probability
min(1, lambda * a_i), where lambda is set so that the probabilities sum to the
budget k (a stationary hotness profile: ASSUMPTION). The SRAM holds the tokens
with the highest probability, and the hit fraction is the share of expected
reads that fall on them. This reduces to sram_tokens / context for a uniform
shape and for k = context, to sram_tokens / k while the SRAM holds no more
tokens than the always-selected set (probability 1), and needs no separate
reuse parameter. It assumes the hotness profile is stationary across steps,
layers and heads that share the SRAM; real changes in the hot set lower the
hit fraction. Selection is at token granularity, whereas Quest reads pages;
with hot tokens scattered one per page (the page view above), the token-level
hit fraction is an upper bound on what a page-granular SRAM would serve.

Mix of shapes. Heads differ, so a single shape is an average that hides the
spread. An AttentionMix is a weighted collection of (share of heads, layer
index or None, shape). The mix functions average the per-head quantity (missed
mass, top-k mass, SRAM hit fraction) with the weights, which is what a design
that serves all heads from one SRAM sees: the hit fraction is averaged over
heads, not computed for an averaged shape (the quantities are not linear in the
shape parameters). Layers marked dense are read in full under Quest, so the
averages leave them out and renormalize the remaining weights. A mix of one
shape reproduces that shape exactly.
"""

import csv
import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist

_EXACT_TERMS = 64  # harmonic sums use exact terms up to here, Euler-Maclaurin beyond
_NORMAL = NormalDist()


@dataclass(frozen=True)
class AttentionShape:
    """Sink share, recent-window share and power-law concentration of attention (see module docstring)."""

    n_sink: int
    s_sink: float
    n_recent: int
    s_recent: float
    alpha: float

    def __post_init__(self) -> None:
        if min(self.n_sink, self.n_recent) < 0 or min(self.s_sink, self.s_recent) < 0 or self.alpha < 0:
            raise ValueError("token counts, shares and alpha must be non-negative")
        if (self.n_sink == 0) != (self.s_sink == 0) or (self.n_recent == 0) != (self.s_recent == 0):
            raise ValueError("a group has tokens if and only if it has a share")
        if self.s_sink + self.s_recent >= 1:
            raise ValueError("the sink and recent shares must leave mass for the middle tokens")


@dataclass(frozen=True)
class MixComponent:
    """One group of heads in an AttentionMix: its share of the heads, its layer (None if not tied to a layer) and shape."""

    weight: float
    layer: int | None
    shape: AttentionShape

    def __post_init__(self) -> None:
        if not self.weight > 0:
            raise ValueError("a component weight must be positive")


@dataclass(frozen=True)
class AttentionMix:
    """Weighted collection of attention shapes; the weights need not sum to 1 (they are normalized)."""

    components: tuple[MixComponent, ...]
    dense_layers: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        if not self.components:
            raise ValueError("a mix needs at least one component")
        object.__setattr__(self, "dense_layers", frozenset(self.dense_layers))
        if not self.sparse_components():
            raise ValueError("every component lies in a dense layer")

    @classmethod
    def single(cls, shape: AttentionShape) -> "AttentionMix":
        return cls((MixComponent(1.0, None, shape),))

    def with_dense_layers(self, layers: Iterable[int]) -> "AttentionMix":
        """The same mix with `layers` added to the dense layers."""
        return AttentionMix(self.components, self.dense_layers | frozenset(layers))

    def sparse_components(self) -> tuple[MixComponent, ...]:
        return tuple(c for c in self.components if c.layer is None or c.layer not in self.dense_layers)


def _mix_average(mix: AttentionMix, per_shape) -> float:
    parts = mix.sparse_components()
    return sum(c.weight * per_shape(c.shape) for c in parts) / sum(c.weight for c in parts)


# The exact uniform baseline: top-k mass is k / context and N_eff is the context.
UNIFORM = AttentionShape(n_sink=0, s_sink=0.0, n_recent=0, s_recent=0.0, alpha=0.0)


@lru_cache(maxsize=2**16)
def harmonic(n: int, a: float) -> float:
    """Generalized harmonic number sum_{r=1}^{n} r^(-a).

    Exact for n up to 64; beyond that, the first 64 terms plus the integral
    and the first two Euler-Maclaurin corrections (relative error below 1e-8).
    """
    if n <= _EXACT_TERMS:
        return sum(r**-a for r in range(1, n + 1))
    n0 = _EXACT_TERMS
    if abs(a - 1.0) < 1e-9:
        integral = math.log(n / n0)
    else:
        integral = (n ** (1 - a) - n0 ** (1 - a)) / (1 - a)
    edge = (n**-a - n0**-a) / 2
    slope = -a * (n ** (-a - 1) - n0 ** (-a - 1)) / 12
    return harmonic(n0, a) + integral + edge + slope


@dataclass(frozen=True)
class _Profile:
    """Weights for one context: per-token weight of each group and the middle power law."""

    n_sink: int
    w_sink: float
    n_recent: int
    w_recent: float
    n_mid: int
    coeff: float  # middle weight at rank r is coeff * r^(-alpha)
    alpha: float


@lru_cache(maxsize=4096)
def _profile(shape: AttentionShape, context: int) -> _Profile:
    n_s = min(shape.n_sink, context)
    n_r = min(shape.n_recent, context - n_s)
    n_mid = context - n_s - n_r
    mass_s = shape.s_sink if n_s else 0.0
    mass_r = shape.s_recent if n_r else 0.0
    if n_mid == 0:
        total = mass_s + mass_r
        mass_s, mass_r = mass_s / total, mass_r / total
        coeff = 0.0
    else:
        coeff = (1.0 - mass_s - mass_r) / harmonic(n_mid, shape.alpha)
    return _Profile(
        n_sink=n_s,
        w_sink=mass_s / n_s if n_s else 0.0,
        n_recent=n_r,
        w_recent=mass_r / n_r if n_r else 0.0,
        n_mid=n_mid,
        coeff=coeff,
        alpha=shape.alpha,
    )


def _blocks(p: _Profile) -> list[tuple[int, float]]:
    """Non-empty sink and recent groups as (tokens, weight per token), heaviest first."""
    groups = [(p.n_sink, p.w_sink), (p.n_recent, p.w_recent)]
    return sorted((g for g in groups if g[0] > 0), key=lambda g: -g[1])


def _mid_count_above(p: _Profile, w: float) -> int:
    """Number of middle tokens whose weight is at least w."""
    if p.n_mid == 0:
        return 0
    if p.alpha == 0:
        return p.n_mid if p.coeff >= w else 0
    log_rank = math.log(p.coeff / w) / p.alpha
    return int(math.exp(min(log_rank, math.log(p.n_mid))))


def _above(p: _Profile, w: float) -> tuple[int, float]:
    """Count and total mass of the tokens whose weight is at least w."""
    count, mass = 0, 0.0
    for n, wt in _blocks(p):
        if wt >= w:
            count, mass = count + n, mass + n * wt
    mid = _mid_count_above(p, w)
    return count + mid, mass + p.coeff * harmonic(mid, p.alpha)


def _top_mass(p: _Profile, k: int) -> float:
    """Mass of the k heaviest tokens, merging the middle power law with the two groups."""
    mass, left, used = 0.0, k, 0  # used: middle tokens already taken
    for n, w in (*_blocks(p), (0, 0.0)):  # the last entry stands for the rest of the middle
        stop = p.n_mid if n == 0 else _mid_count_above(p, w)
        take = min(left, stop - used)
        mass += p.coeff * (harmonic(used + take, p.alpha) - harmonic(used, p.alpha))
        left, used = left - take, used + take
        if left == 0 or n == 0:
            return mass
        take = min(left, n)
        mass, left = mass + take * w, left - take
        if left == 0:
            return mass
    return mass


def top_k_mass(shape: AttentionShape, context: int, k: int) -> float:
    """Fraction of attention captured by the k most-attended tokens."""
    k = min(int(k), context)
    if k <= 0:
        return 0.0
    if k == context:
        return 1.0
    return min(1.0, _top_mass(_profile(shape, context), k))


def missed_mass(shape: AttentionShape, context: int, k: int) -> float:
    """Attention missed by a budget of k tokens, 1 - top_k_mass: the sparsity error term."""
    return max(0.0, 1.0 - top_k_mass(shape, context, k))


def effective_tokens(shape: AttentionShape, context: int) -> float:
    """N_eff = 1 / sum(a_i^2), the effective number of attended tokens."""
    p = _profile(shape, context)
    sum_sq = (
        p.n_sink * p.w_sink**2
        + p.n_recent * p.w_recent**2
        + p.coeff**2 * harmonic(p.n_mid, 2 * p.alpha)
    )
    return 1.0 / sum_sq


def page_top_mass(shape: AttentionShape, context: int, n_pages: int, page_size: int = 16) -> float:
    """Fraction of attention in the n hottest pages of `page_size` contiguous tokens.

    Pages holding the sinks and the recent window are taken first (ASSUMPTION:
    they are the hottest pages), then middle pages. Each hot middle token is
    assumed to lie in its own page, whose other page_size - 1 tokens have the
    average weight of the middle tokens not yet captured. Block boundaries are
    assumed to coincide with page boundaries.
    """
    total_pages = -(-context // page_size)
    if n_pages <= 0:
        return 0.0
    if n_pages >= total_pages:
        return 1.0
    p = _profile(shape, context)
    mass, left = 0.0, n_pages
    for n, w in sorted(((p.n_sink, p.w_sink), (p.n_recent, p.w_recent)), key=lambda g: -g[1]):
        pages = -(-n // page_size)
        take = min(left, pages)
        if pages:
            mass += n * w * take / pages
        left -= take
    if left == 0 or p.n_mid == 0:
        return mass
    leaders = min(left, p.n_mid)
    mid_mass = p.coeff * harmonic(p.n_mid, p.alpha)
    captured = p.coeff * harmonic(leaders, p.alpha)
    rest = p.n_mid - leaders
    filler = min(left * (page_size - 1), rest)
    return min(1.0, mass + captured + (filler * (mid_mass - captured) / rest if rest else 0.0))


def _inclusion_scale(p: _Profile, budget: int) -> float:
    """lambda such that the selection probabilities min(1, lambda * a_i) sum to `budget`."""
    weights = [w for n, w in _blocks(p)]
    if p.n_mid:
        weights.append(p.coeff * p.n_mid ** -p.alpha)
    lo, hi = math.log(budget), math.log(1.0 / min(weights))  # F(budget) <= budget <= F(1 / a_min)
    for _ in range(60):
        mid = (lo + hi) / 2
        lam = math.exp(mid)
        count, mass = _above(p, 1.0 / lam)
        if count + lam * (1.0 - mass) < budget:
            lo = mid
        else:
            hi = mid
    return math.exp((lo + hi) / 2)


@lru_cache(maxsize=4096)
def _selection_profile(shape: AttentionShape, context: int, budget: int) -> tuple[float, int, float]:
    """lambda, and the count and mass of the tokens selected with probability 1."""
    p = _profile(shape, context)
    lam = _inclusion_scale(p, budget)
    count, mass = _above(p, 1.0 / lam)
    return lam, count, mass


def sram_hit_fraction(shape: AttentionShape, context: int, sram_tokens: float, budget: int | None = None) -> float:
    """Fraction of KV reads served by an SRAM that holds `sram_tokens` of the context's tokens.

    `budget` is the number of tokens read per step; None means dense attention,
    where every token is read and the result is min(1, sram_tokens / context)
    for any shape. For sparse reads, the SRAM holds the tokens with the highest
    selection probability (module docstring).
    """
    held = min(sram_tokens, context)
    if held <= 0:
        return 0.0
    if budget is None or budget >= context:
        return held / context
    whole = int(held)  # expected reads are interpolated linearly between whole token counts
    reads = _expected_reads(shape, context, budget, whole)
    if held > whole:
        reads += (held - whole) * (_expected_reads(shape, context, budget, whole + 1) - reads)
    return min(1.0, reads / budget)


def _expected_reads(shape: AttentionShape, context: int, budget: int, held: int) -> float:
    """Expected reads per step that fall on the `held` tokens with the highest selection probability."""
    lam, certain, certain_mass = _selection_profile(shape, context, budget)
    if held <= certain:
        return float(held)
    return certain + lam * max(0.0, top_k_mass(shape, context, held) - certain_mass)


def top_k_mass_mix(mix: AttentionMix, context: int, k: int) -> float:
    """Weighted mean over the sparse (non-dense) heads of `top_k_mass`."""
    return _mix_average(mix, lambda shape: top_k_mass(shape, context, k))


def missed_mass_mix(mix: AttentionMix, context: int, k: int) -> float:
    """Weighted mean over the sparse (non-dense) heads of `missed_mass`."""
    return _mix_average(mix, lambda shape: missed_mass(shape, context, k))


def sram_hit_fraction_mix(mix: AttentionMix, context: int, sram_tokens: float, budget: int | None = None) -> float:
    """Weighted mean over the sparse (non-dense) heads of `sram_hit_fraction`."""
    return _mix_average(mix, lambda shape: sram_hit_fraction(shape, context, sram_tokens, budget))


FIT_COLUMNS = ("model", "context", "layer", "head", "n_sink", "s_sink", "n_recent", "s_recent", "alpha")


def load_attention_mix(
    path: str, model: str, context: int, dense_layers: Iterable[int] = ()
) -> AttentionMix:
    """AttentionMix from a CSV of fitted per-head parameters, one row per (model, context, layer, head).

    The columns are `FIT_COLUMNS`. The rows of the given model and context are
    used, each with the same weight (one head, all layers), and the layers in
    `dense_layers` are marked dense.
    """
    components = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["model"] == model and int(row["context"]) == context:
                shape = AttentionShape(
                    int(row["n_sink"]), float(row["s_sink"]), int(row["n_recent"]), float(row["s_recent"]), float(row["alpha"])
                )
                components.append(MixComponent(1.0, int(row["layer"]), shape))
    if not components:
        raise ValueError(f"no rows for model {model!r} and context {context} in {path}")
    return AttentionMix(tuple(components), frozenset(dense_layers))


def group_range(group_size: int, outlier_ratio: float = 1.0) -> float:
    """Expected range of a quantization group, in units of the RMS element magnitude.

    For G Gaussian elements the expected range is twice the expected maximum,
    approximated by Blom's formula; `outlier_ratio` scales it.
    """
    return outlier_ratio * 2 * _NORMAL.inv_cdf((group_size - 0.375) / (group_size + 0.25))


def _element_noise(bits: int, group_size: int, outlier_ratio: float) -> float:
    """RMS quantization noise of one element relative to its RMS magnitude: step / sqrt(12)."""
    if bits >= 16:
        return 0.0
    return group_range(group_size, outlier_ratio) / (2**bits - 1) / math.sqrt(12)


def key_score_noise(bits: int, group_size: int, outlier_ratio: float = 1.0) -> float:
    """Relative noise of a key-score contribution; not averaged over tokens."""
    return _element_noise(bits, group_size, outlier_ratio)


def value_output_noise(bits: int, group_size: int, n_eff: float, outlier_ratio: float = 1.0) -> float:
    """Relative noise of the attention output from quantized values; averaged over N_eff tokens."""
    return _element_noise(bits, group_size, outlier_ratio) / math.sqrt(n_eff)


def quantization_error(
    bits: int,
    group_size: int,
    n_eff: float,
    key_outlier_ratio: float = 1.0,
    value_outlier_ratio: float = 1.0,
) -> float:
    """Key and value noise added in quadrature."""
    return math.hypot(
        key_score_noise(bits, group_size, key_outlier_ratio),
        value_output_noise(bits, group_size, n_eff, value_outlier_ratio),
    )


def min_alpha_for_missed_mass(
    target: float,
    context: int,
    budget: int,
    n_sink: int = 0,
    s_sink: float = 0.0,
    n_recent: int = 0,
    s_recent: float = 0.0,
    alpha_max: float = 8.0,
    tol: float = 1e-6,
) -> float | None:
    """Smallest power-law exponent alpha at which a budget of `budget` tokens misses at most `target` of the attention.

    The sink and recent-window parameters are held fixed. The missed mass falls
    as alpha rises, so the threshold is found by bisection on [0, alpha_max].
    Returns 0.0 if the uniform middle already meets the target, and None if
    even alpha_max does not.
    """

    def missed(alpha: float) -> float:
        return missed_mass(AttentionShape(n_sink, s_sink, n_recent, s_recent, alpha), context, budget)

    if missed(0.0) <= target:
        return 0.0
    if missed(alpha_max) > target:
        return None
    lo, hi = 0.0, alpha_max
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if missed(mid) > target:
            lo = mid
        else:
            hi = mid
    return hi
