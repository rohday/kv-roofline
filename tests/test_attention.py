import math
from dataclasses import replace

import pytest

from kvroofline.workload import BF16, LLAMA3_8B, QuestSparsity, decode_step
from kvroofline.memory import BASELINE, evaluate, evaluate_decode
from kvroofline.workload import attention
from kvroofline.workload.attention import (
    FIT_COLUMNS,
    UNIFORM,
    AttentionMix,
    AttentionShape,
    MixComponent,
    effective_tokens,
    group_range,
    harmonic,
    key_score_noise,
    load_attention_mix,
    min_alpha_for_missed_mass,
    missed_mass,
    missed_mass_mix,
    page_top_mass,
    quantization_error,
    sram_hit_fraction,
    sram_hit_fraction_mix,
    top_k_mass,
    top_k_mass_mix,
    value_output_noise,
)
from kvroofline.dse.attention_report import (
    ALPHA_MAX,
    SHARE_SETTINGS,
    min_alpha_for_sram_gain,
    missed_mass_threshold_rows,
    sram_gain,
    sram_threshold_rows,
)

MiB = 2**20

# Test fixtures only: illustrative shapes that are not estimates of real attention.
MODERATE = AttentionShape(n_sink=4, s_sink=0.10, n_recent=64, s_recent=0.20, alpha=0.5)
CONCENTRATED = AttentionShape(n_sink=4, s_sink=0.30, n_recent=64, s_recent=0.30, alpha=1.0)
FIXTURES = [UNIFORM, MODERATE, CONCENTRATED]

# Four sinks with 0.4 of the mass, no recent window, uniform middle: weights are explicit.
SINKS_ONLY = AttentionShape(n_sink=4, s_sink=0.4, n_recent=0, s_recent=0.0, alpha=0.0)


def explicit_weights(shape: AttentionShape, context: int) -> list[float]:
    """Weights by direct construction, heaviest first (reference for the closed forms)."""
    n_s = min(shape.n_sink, context)
    n_r = min(shape.n_recent, context - n_s)
    n_mid = context - n_s - n_r
    mass_s = shape.s_sink if n_s else 0.0
    mass_r = shape.s_recent if n_r else 0.0
    if n_mid == 0:  # no middle: the two shares are rescaled to sum to 1
        mass_s, mass_r = mass_s / (mass_s + mass_r), mass_r / (mass_s + mass_r)
    weights = [mass_s / n_s] * n_s if n_s else []
    weights += [mass_r / n_r] * n_r if n_r else []
    if n_mid:
        raw = [r**-shape.alpha for r in range(1, n_mid + 1)]
        total = sum(raw)
        weights += [(1 - mass_s - mass_r) * x / total for x in raw]
    return sorted(weights, reverse=True)


def test_invalid_shapes_rejected():
    with pytest.raises(ValueError):
        AttentionShape(4, 0.0, 64, 0.2, 0.5)  # sinks without a share
    with pytest.raises(ValueError):
        AttentionShape(4, 0.6, 64, 0.4, 0.5)  # no mass left for the middle
    with pytest.raises(ValueError):
        AttentionShape(4, 0.1, 64, 0.2, -1.0)


@pytest.mark.parametrize("shape", FIXTURES)
@pytest.mark.parametrize("context", [40, 5000, 70000])
def test_masses_sum_to_one_and_match_explicit_weights(shape, context):
    weights = explicit_weights(shape, context)
    assert sum(weights) == pytest.approx(1.0)
    assert top_k_mass(shape, context, context) == 1.0
    for k in (1, 3, 20, 39):
        assert top_k_mass(shape, context, k) == pytest.approx(sum(weights[:k]), rel=1e-8)
    assert effective_tokens(shape, context) == pytest.approx(1 / sum(w * w for w in weights), rel=1e-8)


def test_short_context_rescales_shares():
    # 20 tokens fit in the sinks and the recent window: the shares 0.1 and 0.2 are rescaled to 1/3 and 2/3.
    assert top_k_mass(MODERATE, 20, 4) == pytest.approx(1 / 3)
    assert top_k_mass(MODERATE, 20, 5) == pytest.approx(1 / 3 + 2 / 3 / 16)
    assert top_k_mass(MODERATE, 20, 20) == 1.0


def test_hand_checked_values():
    # 4 sinks of 0.1; 96 middle tokens of 0.6 / 96 = 0.00625 each.
    assert top_k_mass(SINKS_ONLY, 100, 4) == pytest.approx(0.4)
    assert top_k_mass(SINKS_ONLY, 100, 10) == pytest.approx(0.4 + 6 * 0.00625)
    assert missed_mass(SINKS_ONLY, 100, 10) == pytest.approx(0.5625)
    assert effective_tokens(SINKS_ONLY, 100) == pytest.approx(1 / (4 * 0.1**2 + 96 * 0.00625**2))


def test_uniform_shape():
    for context, k in [(1000, 10), (65536, 1024), (262144, 4096)]:
        assert top_k_mass(UNIFORM, context, k) == pytest.approx(k / context)
        assert effective_tokens(UNIFORM, context) == pytest.approx(context)


def test_harmonic_matches_direct_sum_for_large_n():
    for n, a in [(1000, 0.5), (262144, 1.0), (262144, 0.3), (100000, 2.0)]:
        assert harmonic(n, a) == pytest.approx(sum(r**-a for r in range(1, n + 1)), rel=1e-9)


def test_missed_mass_falls_with_budget_and_with_concentration():
    for shape in (MODERATE, CONCENTRATED):
        values = [missed_mass(shape, 65536, k) for k in (256, 1024, 4096, 16384)]
        assert values == sorted(values, reverse=True)
    context, k = 65536, 1024
    by_alpha = [missed_mass(replace(MODERATE, alpha=a), context, k) for a in (0.0, 0.5, 1.0, 1.5, 2.0)]
    assert by_alpha == sorted(by_alpha, reverse=True)
    assert missed_mass(CONCENTRATED, context, k) < missed_mass(MODERATE, context, k) < missed_mass(UNIFORM, context, k)


def test_missed_mass_saturates_with_context_only_above_alpha_one():
    def growth(alpha):
        shape = replace(CONCENTRATED, alpha=alpha)
        return missed_mass(shape, 262144, 1024) / missed_mass(shape, 8192, 1024)

    assert growth(1.0) > 1.5
    assert growth(2.0) < 1.5


def test_page_mass():
    # Uniform: n pages of 16 tokens hold n * 16 / C of the mass.
    assert page_top_mass(UNIFORM, 65536, 64) == pytest.approx(1024 / 65536)
    assert page_top_mass(UNIFORM, 65536, 4096) == 1.0
    for shape in (MODERATE, CONCENTRATED):
        values = [page_top_mass(shape, 65536, n) for n in (1, 4, 64, 512, 4095)]
        assert values == sorted(values)
        # Reading pages cannot beat reading the same number of top tokens.
        assert page_top_mass(shape, 65536, 64) <= top_k_mass(shape, 65536, 1024) + 1e-12
    # The sink page and the four recent-window pages are taken first: 0.1 + 0.2 of the mass.
    assert page_top_mass(MODERATE, 65536, 5) == pytest.approx(0.30)


@pytest.mark.parametrize("shape", FIXTURES)
def test_dense_sram_hits_are_capacity_over_footprint(shape):
    assert sram_hit_fraction(shape, 32768, 1024) == pytest.approx(1024 / 32768)
    assert sram_hit_fraction(shape, 32768, 40000) == 1.0
    assert sram_hit_fraction(shape, 32768, 0) == 0.0
    assert sram_hit_fraction(shape, 1024, 100, budget=2048) == pytest.approx(100 / 1024)  # budget covers the context


def test_sparse_sram_hits_hand_checked():
    # K = 20 of 100: lambda = 26.67, so the sinks are always read and each middle token is read with probability 1/6.
    assert sram_hit_fraction(SINKS_ONLY, 100, 4, budget=20) == pytest.approx(4 / 20)
    assert sram_hit_fraction(SINKS_ONLY, 100, 10, budget=20) == pytest.approx((4 + 6 / 6) / 20)
    assert sram_hit_fraction(SINKS_ONLY, 100, 100, budget=20) == pytest.approx(1.0)


def test_sparse_sram_hits_order_and_limits():
    context, budget, held = 65536, 1024, 512
    uniform = sram_hit_fraction(UNIFORM, context, held, budget)
    moderate = sram_hit_fraction(MODERATE, context, held, budget)
    concentrated = sram_hit_fraction(CONCENTRATED, context, held, budget)
    assert uniform == pytest.approx(held / context)
    assert concentrated > moderate > uniform
    fractions = [sram_hit_fraction(CONCENTRATED, context, h, budget) for h in (16, 128, 1024, 8192, 65536)]
    assert fractions == sorted(fractions)
    assert fractions[-1] == pytest.approx(1.0)


def test_evaluate_without_attention_is_unchanged():
    quest = QuestSparsity(token_budget=1024)
    for sparsity in (None, quest):
        step = decode_step(LLAMA3_8B, 32768, 16, BF16, sparsity)
        assert evaluate(step, BASELINE, None) == evaluate(step, BASELINE)
        assert evaluate_decode(LLAMA3_8B, 32768, 16, BASELINE, BF16, sparsity) == evaluate(step, BASELINE)


def test_attention_is_ignored_for_dense_steps():
    step = decode_step(LLAMA3_8B, 32768, 16, BF16)
    assert evaluate(step, BASELINE, CONCENTRATED) == evaluate(step, BASELINE)


def test_uniform_attention_reproduces_uniform_access():
    quest = QuestSparsity(token_budget=1024)
    plain = evaluate_decode(LLAMA3_8B, 32768, 16, BASELINE, BF16, quest)
    shaped = evaluate_decode(LLAMA3_8B, 32768, 16, BASELINE, BF16, quest, attention=UNIFORM)
    assert shaped.sram_kv_bytes == pytest.approx(plain.sram_kv_bytes)
    assert shaped.t_summed == pytest.approx(plain.t_summed)


def test_concentrated_attention_raises_sram_share_and_lowers_step_time():
    quest = QuestSparsity(token_budget=1024)
    hw = replace(BASELINE, sram_capacity=1024 * MiB)
    plain = evaluate_decode(LLAMA3_8B, 32768, 16, hw, BF16, quest)
    shaped = evaluate_decode(LLAMA3_8B, 32768, 16, hw, BF16, quest, attention=CONCENTRATED)
    assert shaped.sram_resident_fraction == plain.sram_resident_fraction
    assert shaped.sram_kv_bytes > 3 * plain.sram_kv_bytes
    assert shaped.t_summed < plain.t_summed
    assert shaped.sram_kv_bytes + shaped.hbm_kv_bytes == pytest.approx(shaped.step.kv_traffic_bytes)


def test_cache_in_sram_is_fully_served_whatever_the_shape():
    quest = QuestSparsity(token_budget=128)
    r = evaluate_decode(LLAMA3_8B, 256, 1, BASELINE, BF16, quest, attention=CONCENTRATED)
    assert r.sram_kv_bytes == pytest.approx(r.step.kv_traffic_bytes)


def test_group_range_and_quantization_noise_hand_checked():
    assert group_range(1) == 0.0
    assert group_range(32) == pytest.approx(4.133, abs=1e-3)  # Blom's approximation of the expected range of 32 normals
    # INT4, G = 32: step = 4.133 / 15, noise = step / sqrt(12) = 0.0796 of the RMS magnitude.
    assert key_score_noise(4, 32) == pytest.approx(0.0796, abs=1e-4)
    assert key_score_noise(16, 32) == 0.0


def test_quantization_noise_scaling():
    assert key_score_noise(2, 32) > key_score_noise(4, 32) > key_score_noise(8, 32)
    assert key_score_noise(4, 32, 3.0) == pytest.approx(3 * key_score_noise(4, 32))
    assert value_output_noise(4, 32, 100.0) == pytest.approx(key_score_noise(4, 32) / 10)
    assert key_score_noise(4, 128) > key_score_noise(4, 32)
    n_eff = 40.0
    assert quantization_error(4, 32, n_eff) == pytest.approx(
        math.hypot(key_score_noise(4, 32), value_output_noise(4, 32, n_eff))
    )


def test_combined_error_is_not_defined():
    assert not hasattr(attention, "combined_error")


SHARES = [(n, ns, ss, nr, sr) for n, ns, ss, nr, sr in SHARE_SETTINGS]
CONTEXT_GRID = [8192 * 2**k for k in range(6)]


@pytest.mark.parametrize("setting", SHARES, ids=[x[0] for x in SHARES])
@pytest.mark.parametrize("target", [0.01, 0.05])
def test_missed_mass_threshold_reproduces_target(setting, target):
    _, n_sink, s_sink, n_recent, s_recent = setting
    for context, budget in [(8192, 4096), (32768, 1024), (262144, 2048)]:
        alpha = min_alpha_for_missed_mass(target, context, budget, n_sink, s_sink, n_recent, s_recent)
        shape = AttentionShape(n_sink, s_sink, n_recent, s_recent, alpha)
        assert missed_mass(shape, context, budget) == pytest.approx(target, abs=1e-6)
        below = replace(shape, alpha=alpha - 1e-3)
        assert missed_mass(below, context, budget) > target


@pytest.mark.parametrize("setting", SHARES, ids=[x[0] for x in SHARES])
@pytest.mark.parametrize("target", [0.01, 0.05])
def test_missed_mass_threshold_is_monotone_in_budget_and_context(setting, target):
    _, n_sink, s_sink, n_recent, s_recent = setting

    def threshold(context, budget):
        return min_alpha_for_missed_mass(target, context, budget, n_sink, s_sink, n_recent, s_recent)

    for context in CONTEXT_GRID:
        by_budget = [threshold(context, k) for k in (1024, 2048, 4096)]
        assert by_budget == sorted(by_budget, reverse=True)  # a larger budget needs less concentration
    for budget in (1024, 2048, 4096):
        by_context = [threshold(c, budget) for c in CONTEXT_GRID]
        assert by_context == sorted(by_context)  # a longer context needs more concentration


def test_missed_mass_threshold_orders_with_target_and_shares():
    for context, budget in [(8192, 1024), (131072, 4096)]:
        assert min_alpha_for_missed_mass(0.05, context, budget) < min_alpha_for_missed_mass(0.01, context, budget)
        by_share = [
            min_alpha_for_missed_mass(0.01, context, budget, ns, ss, nr, sr) for _, ns, ss, nr, sr in SHARE_SETTINGS
        ]
        assert by_share == sorted(by_share, reverse=True)  # larger sink and recent shares need less concentration


def test_missed_mass_threshold_limits():
    assert min_alpha_for_missed_mass(0.99, 65536, 1024) == 0.0  # the uniform middle already meets the target
    assert min_alpha_for_missed_mass(0.01, 65536, 1024, alpha_max=1.0) is None  # unreachable within alpha_max
    # With k = 4 the four heaviest tokens hold at most 0.9 of the mass here (0.6 in one middle token, 0.3 in sinks).
    assert min_alpha_for_missed_mass(0.01, 100, 4, 4, 0.4, 0, 0.0, alpha_max=8.0) is None


@pytest.mark.parametrize("setting", SHARES, ids=[x[0] for x in SHARES])
def test_sram_gain_rises_with_alpha(setting):
    grid = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    for context, batch in [(32768, 16), (131072, 8)]:
        for bw in (5.5e12, 16e12):
            gains = [
                sram_gain(AttentionShape(*setting[1:], alpha), context, batch, bw) for alpha in grid
            ]
            assert gains == sorted(gains)


def test_sram_gain_threshold_reproduces_target_and_reports_unreachable():
    setting = SHARE_SETTINGS[1]
    alpha, best = min_alpha_for_sram_gain(0.02, setting, 32768, 16, 16e12)
    assert 0 < alpha < ALPHA_MAX
    shape = AttentionShape(*setting[1:], alpha)
    assert sram_gain(shape, 32768, 16, 16e12) == pytest.approx(1.02, abs=2e-4)
    assert sram_gain(replace(shape, alpha=alpha - 0.01), 32768, 16, 16e12) < 1.02
    assert best == pytest.approx(sram_gain(replace(shape, alpha=ALPHA_MAX), 32768, 16, 16e12))
    # At 5.5 TB/s a 2% gain is not reached for any alpha up to ALPHA_MAX, and 5% is not reached at 16 TB/s either.
    assert min_alpha_for_sram_gain(0.02, setting, 32768, 16, 5.5e12)[0] is None
    assert min_alpha_for_sram_gain(0.05, setting, 32768, 16, 16e12)[0] is None


def test_report_tables_have_expected_shape():
    rows = missed_mass_threshold_rows(0.01)
    assert len(rows) == 9
    assert all(len(row) == 8 for row in rows)
    assert len(sram_threshold_rows()) == 12


def make_mix(dense_layers=()):
    parts = (
        MixComponent(1.0, 0, UNIFORM),
        MixComponent(1.0, 1, MODERATE),
        MixComponent(2.0, 2, MODERATE),
        MixComponent(4.0, 3, CONCENTRATED),
    )
    return AttentionMix(parts, frozenset(dense_layers))


@pytest.mark.parametrize("shape", FIXTURES)
def test_mix_of_one_shape_equals_the_shape(shape):
    mix = AttentionMix.single(shape)
    context, k = 32768, 1024
    assert missed_mass_mix(mix, context, k) == pytest.approx(missed_mass(shape, context, k), abs=1e-12)
    assert top_k_mass_mix(mix, context, k) == pytest.approx(top_k_mass(shape, context, k), abs=1e-12)
    for held in (0, 500, 5000, 20000):
        assert sram_hit_fraction_mix(mix, context, held, k) == pytest.approx(
            sram_hit_fraction(shape, context, held, k), abs=1e-12
        )


def test_mix_averages_are_weighted_means():
    mix = make_mix()
    context, k, held = 32768, 1024, 4096
    weights = [1.0, 1.0, 2.0, 4.0]
    shapes = [UNIFORM, MODERATE, MODERATE, CONCENTRATED]

    def mean(f):
        return sum(w * f(s) for w, s in zip(weights, shapes)) / sum(weights)

    assert missed_mass_mix(mix, context, k) == pytest.approx(mean(lambda s: missed_mass(s, context, k)))
    assert top_k_mass_mix(mix, context, k) == pytest.approx(mean(lambda s: top_k_mass(s, context, k)))
    assert top_k_mass_mix(mix, context, k) + missed_mass_mix(mix, context, k) == pytest.approx(1.0)
    assert sram_hit_fraction_mix(mix, context, held, k) == pytest.approx(
        mean(lambda s: sram_hit_fraction(s, context, held, k))
    )
    # Scaling all weights changes nothing; a mix of two equal shapes is that shape.
    scaled = AttentionMix(tuple(MixComponent(3 * c.weight, c.layer, c.shape) for c in mix.components))
    assert missed_mass_mix(scaled, context, k) == pytest.approx(missed_mass_mix(mix, context, k))


def test_mix_hit_fraction_is_not_the_hit_fraction_of_the_mean_shape():
    mix = AttentionMix((MixComponent(1.0, None, UNIFORM), MixComponent(1.0, None, CONCENTRATED)))
    context, k, held = 32768, 1024, 2048
    mean_alpha = AttentionShape(2, 0.15, 32, 0.15, 0.5)
    assert sram_hit_fraction_mix(mix, context, held, k) != pytest.approx(sram_hit_fraction(mean_alpha, context, held, k), rel=0.05)


def test_dense_layers_are_left_out_of_the_averages():
    context, k = 32768, 1024
    mix = make_mix(dense_layers=(0, 1))
    kept = AttentionMix(tuple(c for c in make_mix().components if c.layer >= 2))
    assert missed_mass_mix(mix, context, k) == pytest.approx(missed_mass_mix(kept, context, k))
    assert sram_hit_fraction_mix(mix, context, 4096, k) == pytest.approx(sram_hit_fraction_mix(kept, context, 4096, k))
    assert missed_mass_mix(mix, context, k) != pytest.approx(missed_mass_mix(make_mix(), context, k))
    assert mix.with_dense_layers([2]).dense_layers == frozenset({0, 1, 2})
    # Components with no layer are never dense.
    assert len(AttentionMix.single(MODERATE).with_dense_layers(range(2)).sparse_components()) == 1
    with pytest.raises(ValueError):
        make_mix().with_dense_layers(range(4))
    with pytest.raises(ValueError):
        AttentionMix(())
    with pytest.raises(ValueError):
        MixComponent(0.0, None, UNIFORM)


def test_evaluate_with_a_one_shape_mix_equals_evaluate_with_the_shape():
    hw = replace(BASELINE, sram_capacity=256 * MiB)
    for shape in FIXTURES:
        for context, batch, budget in ((32768, 16, 1024), (131072, 8, 2048)):
            quest = QuestSparsity(token_budget=budget)
            step = decode_step(LLAMA3_8B, context, batch, BF16, quest)
            by_shape = evaluate(step, hw, shape)
            by_mix = evaluate(step, hw, AttentionMix.single(shape))
            assert by_mix.sram_kv_bytes == pytest.approx(by_shape.sram_kv_bytes, rel=1e-12)
            assert by_mix.t_summed == pytest.approx(by_shape.t_summed, rel=1e-12)


def test_evaluate_mix_skips_the_steps_dense_layers_and_ignores_dense_steps():
    hw = replace(BASELINE, sram_capacity=256 * MiB)
    quest = QuestSparsity(token_budget=1024)  # dense_layers = 2
    step = decode_step(LLAMA3_8B, 32768, 16, BF16, quest)
    # The two dense-layer components (uniform) are excluded when evaluating, so the result equals the shape's.
    mix = AttentionMix(
        (MixComponent(5.0, 0, UNIFORM), MixComponent(5.0, 1, UNIFORM), MixComponent(1.0, 2, CONCENTRATED))
    )
    assert evaluate(step, hw, mix).sram_kv_bytes == pytest.approx(evaluate(step, hw, CONCENTRATED).sram_kv_bytes)
    dense = decode_step(LLAMA3_8B, 32768, 16, BF16)
    assert evaluate(dense, hw, mix) == evaluate(dense, hw)


def test_evaluate_without_attention_is_still_unchanged_by_the_mix_support():
    step = decode_step(LLAMA3_8B, 32768, 16, BF16, QuestSparsity(token_budget=1024))
    assert evaluate(step, BASELINE, None) == evaluate(step, BASELINE)


def test_load_attention_mix_from_csv(tmp_path):
    rows = [
        ("m", 8192, 0, 0, 4, 0.1, 64, 0.2, 0.5),
        ("m", 8192, 1, 0, 4, 0.1, 64, 0.2, 0.5),
        ("m", 8192, 2, 0, 4, 0.3, 64, 0.3, 1.0),
        ("m", 8192, 2, 1, 4, 0.3, 64, 0.3, 1.0),
        ("m", 32768, 2, 0, 4, 0.3, 64, 0.3, 1.5),
        ("other", 8192, 2, 0, 0, 0.0, 0, 0.0, 0.0),
    ]
    path = tmp_path / "fits.csv"
    path.write_text(",".join(FIT_COLUMNS) + "\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n")
    mix = load_attention_mix(str(path), "m", 8192, dense_layers=(0, 1))
    assert len(mix.components) == 4 and mix.dense_layers == frozenset({0, 1})
    assert mix.components[2].shape == CONCENTRATED
    assert missed_mass_mix(mix, 8192, 256) == pytest.approx(missed_mass(CONCENTRATED, 8192, 256))
    assert len(load_attention_mix(str(path), "m", 32768).components) == 1
    with pytest.raises(ValueError):
        load_attention_mix(str(path), "m", 65536)
