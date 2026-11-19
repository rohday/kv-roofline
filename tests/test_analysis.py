"""Closed forms of `kvroofline.analysis` against the model (`decode_step`, `evaluate`, `step_energy`) and the sweep."""

import math
from dataclasses import replace

import pytest

from kvroofline.analysis import (
    Design,
    bottleneck_sequence,
    energy_floor,
    energy_per_token,
    improvement,
    metrics,
    ratios,
    step_time,
    throughput,
)
from kvroofline.analysis import model_moves
from kvroofline.analysis.boundaries import (
    accuracy_context,
    best_byte_reduction,
    capacity_context,
    compute_boundary_batch,
    compute_boundary_context,
    compute_boundary_traffic_ratio,
    compute_context_limit,
    compute_context_limit_fitting,
    context_at_traffic_ratio,
    crossover_context,
    kv_over_hbm_switch_ratio,
    traffic_ratio_at_wall,
)
from kvroofline.analysis.ceilings import (
    baseline_time_units,
    combined_ceiling,
    compression_ceiling,
    compression_speedup,
    hbm_ceiling,
    hbm_speedup,
    speedup,
    sram_bandwidth_ratio_for_gain,
    sram_ceiling,
    sram_gain_from_capacity,
    sram_hit_share_for_gain,
    sram_speedup,
)
from kvroofline.analysis.efficiency import hbm_intensity_over_ridge, per_unit, sram_speedup_derivative
from kvroofline.analysis.energy import compression_energy_reduction
from kvroofline.analysis.ratios import nominal_read_fraction, nominal_stored_size, stored_size_factor
from kvroofline.analysis.step import hbm_intensity, hit_share, limiter
from kvroofline.cost import BASELINE_HBM, HBM_GENERATIONS, HBMConfig, step_energy
from kvroofline.dse import SweepGrid, sweep_workload
from kvroofline.dse import verify_analysis
from kvroofline.dse.verify_analysis import design_of
from kvroofline.evidence.compression_range import published_range_label
from kvroofline.memory import BASELINE, evaluate_decode
from kvroofline.workload import (
    BF16,
    INT2_KIVI,
    INT4,
    INT8,
    KV_FORMATS,
    LLAMA3_8B,
    LLAMA3_70B,
    QuestSparsity,
    decode_step,
    hbm_capacity_context,
    kv_weight_crossover,
)

MiB = 2**20
GiB = 2**30
FORMATS = (BF16, INT8, INT4, INT2_KIVI)


def hw(**kwargs):
    return replace(BASELINE, name="test", **kwargs)


def model_compute_bound(model, context, batch, chip, kv_format=BF16, sparsity=None) -> bool:
    return evaluate_decode(model, context, batch, chip, kv_format, sparsity).limiter == "compute"


# --- ratios against decode_step ---

RATIO_WORKLOADS = [
    (LLAMA3_8B, 2048, 1, BF16, None),
    (LLAMA3_8B, 32768, 16, INT4, None),
    (LLAMA3_8B, 131072, 4, INT2_KIVI, QuestSparsity(1024)),
    (LLAMA3_70B, 8192, 64, INT8, QuestSparsity(4096)),
    (LLAMA3_70B, 262144, 1, BF16, QuestSparsity(1024)),
]


@pytest.mark.parametrize("model, context, batch, kv_format, sparsity", RATIO_WORKLOADS)
def test_ratios_equal_the_decode_step(model, context, batch, kv_format, sparsity):
    step = decode_step(model, context, batch, kv_format, sparsity)
    r = ratios(model, context, batch, kv_format, sparsity)
    assert r.weight_bytes == step.weight_bytes
    assert r.kv_footprint_bytes == pytest.approx(step.kv_footprint_bytes, rel=1e-14)
    assert r.kv_traffic_bytes == pytest.approx(step.kv_traffic_bytes, rel=1e-14)
    # FLOPs are the weight FLOPs B W plus I_kv K, so I = (B + I_kv rho) / (1 + rho) is the step intensity.
    assert r.intensity == pytest.approx(step.arithmetic_intensity, rel=1e-13)
    assert r.kv_intensity * r.kv_traffic_bytes == pytest.approx(step.flops_attn + step.ops_dequant, rel=1e-13)
    assert r.fits == (step.weight_bytes + step.kv_footprint_bytes <= 192e9)


def test_stored_size_includes_metadata_and_the_residual_window():
    c = 131072
    assert stored_size_factor(BF16, c) == 1
    assert stored_size_factor(INT2_KIVI, c) == pytest.approx((128 * 16 + (c - 128) * 3) / (16 * c))
    assert nominal_stored_size(INT2_KIVI) == 2 / 16
    assert stored_size_factor(INT2_KIVI, c) / nominal_stored_size(INT2_KIVI) == pytest.approx(1.5, rel=1e-2)
    assert stored_size_factor(INT2_KIVI, 64) == 1  # inside the window every token is BF16


def test_read_fraction_has_a_floor_that_budget_over_context_ignores():
    sp = QuestSparsity(1024)
    # The floor is the dense layers plus the page metadata of the others.
    assert ratios(LLAMA3_8B, 10**9, 1, BF16, sp).read_fraction == pytest.approx((2 + 30 / 16) / 32, rel=1e-4)
    assert ratios(LLAMA3_70B, 10**9, 1, BF16, sp).read_fraction == pytest.approx((2 + 78 / 16) / 80, rel=1e-4)
    assert nominal_read_fraction(sp, 262144) == 1024 / 262144  # 30 times below the floor
    assert nominal_read_fraction(None, 4096) == 1.0


def test_intensities():
    assert ratios(LLAMA3_8B, 4096, 1).attn_intensity == 4
    assert ratios(LLAMA3_70B, 4096, 1).attn_intensity == 8
    r = ratios(LLAMA3_8B, 131072, 1, INT2_KIVI)
    assert r.attn_intensity == pytest.approx(4 / r.stored_size)
    assert r.dequant_intensity == pytest.approx(2 / (2 * r.stored_size) * (1 - 128 / 131072))
    assert r.ridge_point == pytest.approx(989e12 / 3.35e12)


def test_capacity_ratio_per_chip():
    r1 = ratios(LLAMA3_8B, 131072, 16)
    r2 = ratios(LLAMA3_8B, 131072, 16, hw=hw(n_chips=2))
    assert r2.capacity_ratio == pytest.approx(r1.capacity_ratio / 2)
    assert r1.capacity_ratio > 1 >= r2.capacity_ratio


# --- step time and throughput against evaluate ---

DESIGNS = [
    Design(),
    Design(INT2_KIVI, None, hw(hbm_bandwidth=12e12)),
    Design(INT4, QuestSparsity(2048), hw(sram_capacity=1 * GiB, sram_bandwidth=16e12)),
    Design(BF16, QuestSparsity(1024), hw(sram_capacity=256 * MiB, hbm_bandwidth=6e12, n_chips=2)),
    Design(INT8, None, hw(hbm_bandwidth=1.5e12, sram_capacity=32 * MiB, n_chips=8, peak_flops=2e15, efficiency=0.6)),
]


@pytest.mark.parametrize("model, context, batch", [(LLAMA3_8B, 32768, 16), (LLAMA3_8B, 131072, 4), (LLAMA3_70B, 2048, 256)])
@pytest.mark.parametrize("design", DESIGNS)
def test_step_time_energy_and_limiter_equal_the_model(model, context, batch, design):
    ref = evaluate_decode(model, context, batch, design.hw, design.kv_format, design.sparsity)
    r = ratios(model, context, batch, design.kv_format, design.sparsity, design.hw)
    assert hit_share(r) == pytest.approx(ref.sram_resident_fraction, rel=1e-14)
    assert step_time(r) == pytest.approx(ref.t_summed, rel=1e-13)
    assert step_time(r, overlapped=True) == pytest.approx(ref.t_overlapped, rel=1e-13)
    assert throughput(r) == pytest.approx(ref.throughput, rel=1e-13)
    assert limiter(r) == ref.limiter
    assert hbm_intensity(r) == pytest.approx(ref.arithmetic_intensity, rel=1e-13)
    e_ref = step_energy(ref, design.hw).terms_per_token()
    e = energy_per_token(r)
    assert (e.weights, e.kv, e.compute, e.static) == pytest.approx(
        (e_ref["weights"], e_ref["kv"], e_ref["compute"], e_ref["static"]), rel=1e-13
    )
    assert metrics(model, context, batch, design).feasible == ref.feasible


def test_a_compute_bound_design_is_found_by_the_closed_form():
    d = Design(INT2_KIVI, None, hw(hbm_bandwidth=12e12))
    ref = evaluate_decode(LLAMA3_70B, 2048, 256, d.hw, d.kv_format)
    r = ratios(LLAMA3_70B, 2048, 256, d.kv_format, None, d.hw)
    assert ref.limiter == limiter(r) == "compute"
    assert r.compute_bound
    assert step_time(r) == pytest.approx(ref.step.flops / 989e12, rel=1e-13)


def test_efficiency_factor_divides_the_throughput():
    chip = hw(efficiency=0.5)
    ref = evaluate_decode(LLAMA3_8B, 32768, 16, chip)
    assert step_time(ratios(LLAMA3_8B, 32768, 16, hw=chip)) == pytest.approx(ref.t_summed, rel=1e-13)
    assert ref.t_summed == pytest.approx(2 * evaluate_decode(LLAMA3_8B, 32768, 16, BASELINE).t_summed)


# --- limits ---


def test_limit_of_infinite_compression_is_one_plus_rho():
    rho = 3.0
    assert compression_speedup(rho, 1e12) == pytest.approx(compression_ceiling(rho))
    assert compression_speedup(rho, 1.0) == 1.0
    assert compression_speedup(rho, 4.0) == pytest.approx(4 / 1.75)


def test_no_hits_no_gain_and_no_speedup_at_k_one():
    assert sram_speedup(rho=5.0, h=0.0, q=4.0) == 1.0
    assert hbm_speedup(ratios(LLAMA3_8B, 32768, 16), 1.0) == 1.0


def test_hbm_speedup_is_k_when_memory_bound_and_capped_by_compute():
    def model_gain(model, context, batch, k):
        chip = hw(sram_capacity=0)
        fast = replace(chip, hbm_bandwidth=k * chip.hbm_bandwidth)
        return evaluate_decode(model, context, batch, fast).throughput / evaluate_decode(model, context, batch, chip).throughput

    r = ratios(LLAMA3_8B, 8192, 1, hw=hw(sram_capacity=0))
    assert hbm_speedup(r, 3.0) == pytest.approx(3.0) == pytest.approx(model_gain(LLAMA3_8B, 8192, 1, 3.0))
    # A step at I < R gains at most R / I however fast the HBM is, and a compute-bound step gains nothing.
    slow = ratios(LLAMA3_70B, 2048, 256, hw=hw(sram_capacity=0))
    assert slow.intensity_over_ridge < 1
    assert hbm_speedup(slow, 1e9) == pytest.approx(1 / slow.intensity_over_ridge) == pytest.approx(model_gain(LLAMA3_70B, 2048, 256, 1e9))
    assert hbm_ceiling(slow, 1e9) == pytest.approx(1 / slow.intensity_over_ridge)
    assert hbm_ceiling(slow, 1.2) == pytest.approx(1.2)
    fast_chip = ratios(LLAMA3_70B, 2048, 256, hw=hw(sram_capacity=0, hbm_bandwidth=12e12))
    assert fast_chip.compute_bound and hbm_speedup(fast_chip, 2.0) == pytest.approx(1.0)


def test_hbm_speedup_matches_the_model_with_an_sram_tier():
    model_gain = (
        evaluate_decode(LLAMA3_8B, 4096, 4, hw(hbm_bandwidth=2 * 3.35e12)).throughput
        / evaluate_decode(LLAMA3_8B, 4096, 4, BASELINE).throughput
    )
    assert hbm_speedup(ratios(LLAMA3_8B, 4096, 4), 2.0) == pytest.approx(model_gain, rel=1e-13)
    assert model_gain < 2.0  # the SRAM bandwidth does not scale


def test_n_chips_scale_time_and_leave_energy_unchanged_without_sram():
    one = ratios(LLAMA3_8B, 131072, 16, hw=hw(sram_capacity=0))
    for n in (2, 8):
        many = replace(one, hw=replace(one.hw, n_chips=n))
        assert throughput(many) == pytest.approx(n * throughput(one), rel=1e-13)
        assert energy_per_token(many).total == pytest.approx(energy_per_token(one).total, rel=1e-13)
        assert many.capacity_ratio == pytest.approx(one.capacity_ratio / n)


def test_n_chips_scale_throughput_when_the_cache_is_inside_sram():
    # h = 1 for every n: the whole cache is in SRAM, so only the (n-scaled) bandwidths matter.
    one = ratios(LLAMA3_8B, 256, 1, hw=hw(sram_capacity=4 * GiB))
    many = replace(one, hw=replace(one.hw, n_chips=4))
    assert hit_share(one) == hit_share(many) == 1.0
    assert throughput(many) == pytest.approx(4 * throughput(one), rel=1e-13)


# --- boundaries ---


@pytest.mark.parametrize("model", [LLAMA3_8B, LLAMA3_70B])
@pytest.mark.parametrize("batch", [1, 256])
@pytest.mark.parametrize("kv_format", [BF16, INT2_KIVI])
def test_dense_boundaries_equal_the_existing_functions(model, batch, kv_format):
    assert crossover_context(model, batch, kv_format) == pytest.approx(kv_weight_crossover(model, batch, kv_format), rel=1e-12)
    assert capacity_context(model, batch, kv_format) == pytest.approx(hbm_capacity_context(model, 192e9, batch, kv_format), rel=1e-12)


def test_crossover_and_capacity_values_of_the_plan():
    assert crossover_context(LLAMA3_8B, 16) == pytest.approx(7658, abs=1)
    assert crossover_context(LLAMA3_70B, 16) == pytest.approx(26932, abs=1)
    assert crossover_context(LLAMA3_8B, 1) == pytest.approx(122528, abs=1)
    assert capacity_context(LLAMA3_70B, 1) == pytest.approx(155029, abs=1)  # 158,691 for the 70.0 B parameters of Singh (2026)
    assert capacity_context(LLAMA3_70B, 1, hw=hw(hbm_capacity=80e9)) is None
    # Compression moves the wall by about 1 / s; sparse reads do not move it.
    assert capacity_context(LLAMA3_8B, 4, INT2_KIVI) / capacity_context(LLAMA3_8B, 4) == pytest.approx(16 / 3, rel=0.02)
    assert capacity_context(LLAMA3_8B, 4, n_chips=2) > capacity_context(LLAMA3_8B, 4)


# C1 of a Quest design is where rho reaches 1; the three pieces of K(C) are C below the residual window (every token
# in BF16), C between the window and the Quest cap (the budget covers the cache) and C above the cap.
QUEST_WORKLOADS = [
    (LLAMA3_8B, INT2_KIVI, 1024, 1024, (0, 128)),
    (LLAMA3_8B, INT2_KIVI, 1024, 600, (128, 1092)),
    (LLAMA3_8B, INT2_KIVI, 1024, 64, (1092, math.inf)),
    (LLAMA3_8B, BF16, 1024, 1024, (0, 1092)),
    (LLAMA3_8B, BF16, 4096, 1, (4369, math.inf)),
    (LLAMA3_70B, INT4, 2048, 16, (2185, math.inf)),
]


@pytest.mark.parametrize("model, kv_format, budget, batch, window", QUEST_WORKLOADS)
def test_quest_crossover_is_where_rho_reaches_one(model, kv_format, budget, batch, window):
    sp = QuestSparsity(budget)
    c = crossover_context(model, batch, kv_format, sp)
    assert window[0] <= c < window[1]
    assert ratios(model, int(c * 0.99), batch, kv_format, sp).traffic_ratio < 1
    assert ratios(model, int(c * 1.01) + 1, batch, kv_format, sp).traffic_ratio > 1
    assert ratios(model, round(c), batch, kv_format, sp).traffic_ratio == pytest.approx(1, abs=0.01)


def test_traffic_ratio_target_generalizes_the_crossover():
    c = context_at_traffic_ratio(LLAMA3_8B, 16, BF16, None, 3.0)
    assert ratios(LLAMA3_8B, round(c), 16).traffic_ratio == pytest.approx(3.0, rel=1e-3)


def test_capacity_wall_is_phi_one_and_rho_there_is_independent_of_batch_and_s():
    c2 = capacity_context(LLAMA3_70B, 1)
    assert ratios(LLAMA3_70B, round(c2), 1).capacity_ratio == pytest.approx(1, abs=1e-4)
    rho = traffic_ratio_at_wall(LLAMA3_70B)
    assert rho == pytest.approx(0.36, abs=0.005)
    # Llama-3-70B on one chip is therefore never KV-traffic-bound while it fits, at any batch size and KV format.
    for batch in (1, 16, 256):
        for kv_format in (BF16, INT2_KIVI):
            at_wall = ratios(LLAMA3_70B, round(capacity_context(LLAMA3_70B, batch, kv_format)), batch, kv_format)
            assert at_wall.traffic_ratio == pytest.approx(rho, abs=2e-3)
    assert traffic_ratio_at_wall(LLAMA3_8B) > 1  # for Llama-3-8B the traffic crossover comes first
    assert traffic_ratio_at_wall(LLAMA3_70B, n_chips=8) > 1


def test_compute_boundary_in_traffic_ratio_batch_and_context():
    chip = hw(hbm_bandwidth=12e12, sram_capacity=0)  # without SRAM the closed forms and the model count the same bytes
    ridge, i_kv = 82.0, 4.0
    lo, hi = compute_boundary_traffic_ratio(256, i_kv, ridge)
    assert lo == 0 and hi == pytest.approx((256 - 82) / (82 - 4))
    assert compute_boundary_traffic_ratio(64, i_kv, ridge) is None  # B <= R: never compute-bound
    c = compute_boundary_context(LLAMA3_70B, 256, chip.peak_flops / chip.hbm_bandwidth)
    assert model_compute_bound(LLAMA3_70B, int(c) - 1, 256, chip)
    assert not model_compute_bound(LLAMA3_70B, int(c) + 2, 256, chip)
    assert compute_boundary_context(LLAMA3_70B, 256, 295.0) is None  # the baseline ridge point exceeds B = 256
    b = compute_boundary_batch(ratios(LLAMA3_70B, 2048, 1, hw=chip))
    assert model_compute_bound(LLAMA3_70B, 2048, math.ceil(b), chip)
    assert not model_compute_bound(LLAMA3_70B, 2048, math.ceil(b) - 1, chip)


@pytest.mark.parametrize("model", [LLAMA3_8B, LLAMA3_70B])
@pytest.mark.parametrize("kv_format, budget", [(BF16, None), (INT2_KIVI, 1024)])
def test_compute_context_limit_separates_compute_bound_batches_from_none(model, kv_format, budget):
    # C_inf: below it a large enough batch is compute-bound, above it no batch size is.
    sp = None if budget is None else QuestSparsity(budget)
    chip = hw(hbm_bandwidth=12e12, sram_capacity=0)
    limit = compute_context_limit(model, chip.peak_flops / chip.hbm_bandwidth, kv_format, sp)
    assert model_compute_bound(model, int(limit * 0.95), 10**9, chip, kv_format, sp)
    assert not model_compute_bound(model, int(limit * 1.05) + 1, 10**9, chip, kv_format, sp)


def test_compute_context_limit_grows_with_compression_and_with_chips():
    ridge = 989.0 / 12.0
    assert compute_context_limit(LLAMA3_8B, ridge) < 2000  # BF16, dense reads: about 1.6K tokens
    assert compute_context_limit(LLAMA3_8B, ridge, INT2_KIVI) > 5 * compute_context_limit(LLAMA3_8B, ridge)
    assert compute_context_limit(LLAMA3_70B, ridge, INT2_KIVI, QuestSparsity(1024)) > 262144
    assert compute_context_limit(LLAMA3_8B, 3.0) is None  # I_kv above the ridge point: no limit
    chip = hw(hbm_bandwidth=12e12)
    limits = [compute_context_limit_fitting(LLAMA3_70B, replace(chip, n_chips=n), INT2_KIVI, QuestSparsity(1024)) for n in (1, 2, 8)]
    assert limits[0] < limits[1] < limits[2] < compute_context_limit(LLAMA3_70B, ridge, INT2_KIVI, QuestSparsity(1024))


def test_accuracy_context_agrees_with_the_published_range_label():
    for family in ("llama-like", "qwen-like"):
        for score_kept in (0.98, 0.95):
            for kv_format in FORMATS:
                for budget in (None, 1024, 2048, 4096):
                    sp = None if budget is None else QuestSparsity(budget)
                    c3 = accuracy_context(kv_format, sp, family, score_kept)
                    for context in (2048 * 2**k for k in range(8)):
                        label = published_range_label(kv_format, sp, context, family, score_kept)
                        if label == "uncompressed":
                            continue
                        # Where the budget covers the whole cache (page metadata included) the sparse reads are inactive.
                        active = sp is not None and sp.layer_fraction(context) < 1
                        expected = accuracy_context(kv_format, sp if active else None, family, score_kept)
                        assert (label == "within") == (expected is not None and context <= expected)
                        if active or sp is None:
                            assert (label == "within") == (c3 is not None and context <= c3)


def test_accuracy_context_values():
    assert accuracy_context(BF16) == math.inf
    assert accuracy_context(INT2_KIVI, score_kept=0.98) == 16384
    assert accuracy_context(INT2_KIVI, score_kept=0.95) == 65536
    assert accuracy_context(INT8, score_kept=0.98) == 32768
    assert accuracy_context(BF16, QuestSparsity(256)) is None
    assert accuracy_context(INT2_KIVI, QuestSparsity(1024)) is None  # untested combination
    with pytest.raises(ValueError):
        accuracy_context(INT8, score_kept=0.97)


def test_bottleneck_sequence_order():
    seq = bottleneck_sequence(LLAMA3_8B, 16, INT2_KIVI)
    assert seq.c3_score_kept_098 == 16384 and seq.c1 == pytest.approx(40288, abs=1)
    assert seq.order() == ("C3", "C1", "C2")
    assert bottleneck_sequence(LLAMA3_8B, 16, BF16).order() == ("C1", "C2")  # C3 omitted: nothing to validate
    assert bottleneck_sequence(LLAMA3_70B, 16, BF16).order() == ("C2", "C1")  # capacity before traffic
    no_evidence = bottleneck_sequence(LLAMA3_8B, 16, INT2_KIVI, QuestSparsity(1024))
    assert no_evidence.order()[0] == "C3"
    with pytest.raises(KeyError):
        seq.order(0.97)  # only the two scores kept of the evidence are defined


def test_switch_point_between_compression_and_bandwidth():
    assert kv_over_hbm_switch_ratio(1.79, 20) == pytest.approx(0.79 / (1 - 1.79 / 20))
    assert kv_over_hbm_switch_ratio(2.0, 1e12) == pytest.approx(1.0)  # rho* tends to k - 1: 1 only for k = 2
    assert kv_over_hbm_switch_ratio(4.0, 3.0) is None  # compression never reaches k
    k, r = 2.0, 8.0
    assert compression_speedup(kv_over_hbm_switch_ratio(k, r), r) == pytest.approx(k)


def test_best_byte_reduction_inside_and_outside_the_published_range():
    formats, budgets = tuple(KV_FORMATS.values()), (1024, 2048, 4096)
    assert best_byte_reduction(LLAMA3_8B, 65536, formats, budgets, 0.98) == 1.0  # nothing validated beyond 32K
    in_range = best_byte_reduction(LLAMA3_8B, 8192, formats, budgets, 0.98)
    assert 1.0 < in_range < best_byte_reduction(LLAMA3_8B, 8192, formats, budgets)
    r = ratios(LLAMA3_8B, 8192, 1, INT2_KIVI, QuestSparsity(1024))
    assert best_byte_reduction(LLAMA3_8B, 8192, formats, budgets) == pytest.approx(1 / (r.stored_size * r.read_fraction))


# --- ceilings ---


def test_old_sram_maximum_is_reproduced_by_the_formula():
    w = LLAMA3_8B.weight_bytes()
    rho = 1 * GiB / w  # 1 GiB of KV: C * B = 8192
    gain = sram_gain_from_capacity(rho, 1 * GiB / w, 37.5 * MiB / w, 16 / 3.35)
    assert gain == pytest.approx(1.0502, abs=1e-4)
    d = Design(BF16, None, hw(sram_capacity=1 * GiB, sram_bandwidth=16e12))
    assert speedup(LLAMA3_8B, 2048, 4, Design(hw=hw(sram_bandwidth=16e12)), d) == pytest.approx(gain, rel=1e-12)
    # The gain falls as rho grows for the same SRAM size.
    assert sram_gain_from_capacity(10 * rho, 1 * GiB / w, 37.5 * MiB / w, 16 / 3.35) < gain


def test_sram_ceiling_is_set_by_x_and_q_not_by_the_workload_with_the_whole_cache_in_sram():
    # S_SRAM = W with F = W (rho = 1): (1 + x) / (1 + x / q) at x = 1 and q = 4.78 is the 1.65 of the results.
    q = 16 / 3.35
    assert sram_gain_from_capacity(1.0, 1.0, 0.0, q) == pytest.approx(2 / (1 + 1 / q))
    assert sram_gain_from_capacity(1.0, 1.0, 0.0, q) == pytest.approx(1.654, abs=1e-3)
    # The whole cache in SRAM gives (1 + rho) / (1 + rho / q), which approaches q as rho grows.
    assert sram_ceiling(4.279, q) == pytest.approx(2.784, abs=1e-3)
    assert sram_ceiling(1e9, q) == pytest.approx(q, rel=1e-6)


def test_sram_gain_requirements():
    # h (1 - 1/q) >= 1 - 1/G in the limit of large rho; at h = 1, q >= G.
    assert sram_hit_share_for_gain(1e9, 1e9, 1.2) == pytest.approx(1 / 6, rel=1e-6)
    assert sram_hit_share_for_gain(1e9, 1e9, 2.0) == pytest.approx(1 / 2, rel=1e-6)
    assert sram_bandwidth_ratio_for_gain(1e9, 1.2) == pytest.approx(1.2, rel=1e-6)
    rho, q = 4.27, 16 / 3.35
    h = sram_hit_share_for_gain(rho, q, 1.2)
    assert sram_speedup(rho, h, q) == pytest.approx(1.2)
    assert sram_hit_share_for_gain(rho, 1.64, 2.0) is None  # the ceiling at q = 1.64 is below 2
    assert sram_ceiling(rho, 1.64) < 2.0
    q_needed = sram_bandwidth_ratio_for_gain(rho, 2.0)
    assert sram_ceiling(rho, q_needed) == pytest.approx(2.0)
    assert sram_bandwidth_ratio_for_gain(0.5, 2.0) is None  # the ceiling is 1 + rho < 2 whatever q


def test_overlapped_sram_form_is_at_least_the_summed_form():
    for h in (0.1, 0.5, 1.0):
        assert sram_speedup(4.0, h, 3.0, overlapped=True) >= sram_speedup(4.0, h, 3.0)


def test_speedups_of_bandwidth_and_compression_multiply_while_memory_bound_and_not_at_the_compute_bound():
    kv = Design(INT2_KIVI, QuestSparsity(1024), BASELINE)
    both = Design(INT2_KIVI, QuestSparsity(1024), hw(hbm_bandwidth=12e12))

    def model_gain(chip, context, batch, kv_format=BF16, sparsity=None):
        return (
            evaluate_decode(LLAMA3_8B, context, batch, chip, kv_format, sparsity).throughput
            / evaluate_decode(LLAMA3_8B, context, batch, BASELINE).throughput
        )

    # Memory-bound: bandwidth scales all bytes and compression removes bytes, up to the SRAM tier.
    s_kv = model_gain(BASELINE, 32768, 16, INT2_KIVI, QuestSparsity(1024))
    s_fast = model_gain(hw(hbm_bandwidth=12e12), 32768, 16)
    s_both = model_gain(both.hw, 32768, 16, INT2_KIVI, QuestSparsity(1024))
    assert speedup(LLAMA3_8B, 32768, 16, Design(), both) == pytest.approx(s_both, rel=1e-12)
    assert s_both == pytest.approx(s_kv * s_fast, rel=1e-2)
    assert s_both <= combined_ceiling(ratios(LLAMA3_8B, 32768, 16), 12 / 3.35)
    # The compressed step reaches the compute bound: the gains no longer multiply.
    s_kv = model_gain(BASELINE, 2048, 256, INT2_KIVI, QuestSparsity(1024))
    s_fast = model_gain(hw(hbm_bandwidth=12e12), 2048, 256)
    s_both = model_gain(both.hw, 2048, 256, INT2_KIVI, QuestSparsity(1024))
    assert speedup(LLAMA3_8B, 2048, 256, Design(), kv) == pytest.approx(s_kv, rel=1e-12)
    assert s_both < 0.9 * s_kv * s_fast


# --- energy ---


def test_energy_per_token_of_the_headline_workload():
    assert energy_per_token(ratios(LLAMA3_8B, 131072, 1)).total * 1e3 == pytest.approx(1240.1, abs=0.1)
    assert energy_per_token(ratios(LLAMA3_8B, 131072, 256)).total * 1e3 == pytest.approx(672.8, abs=0.1)


def test_energy_floor_is_the_limit_of_large_batch():
    for model, context, kv_format in ((LLAMA3_8B, 131072, BF16), (LLAMA3_70B, 8192, INT2_KIVI), (LLAMA3_8B, 2048, INT4)):
        floor = energy_floor(ratios(model, context, 1, kv_format))
        assert floor.weights == 0
        assert energy_per_token(ratios(model, context, 256, kv_format)).total > floor.total
    # n cancels in the floor.
    one = ratios(LLAMA3_8B, 131072, 1)
    assert energy_floor(replace(one, hw=replace(one.hw, n_chips=4))).total == pytest.approx(energy_floor(one).total, rel=1e-13)


def test_energy_floor_includes_the_efficiency_factor():
    # At eta = 0.5 the step takes twice as long, so the static term doubles; the model at B = 10^9 is the reference.
    chip = hw(efficiency=0.5)
    full, half = energy_floor(ratios(LLAMA3_8B, 131072, 1)), energy_floor(ratios(LLAMA3_8B, 131072, 1, hw=chip))
    assert half.static == pytest.approx(2 * full.static, rel=1e-13)
    assert (half.kv, half.compute) == (full.kv, full.compute)
    reference = step_energy(evaluate_decode(LLAMA3_8B, 131072, 10**9, chip), chip).per_token
    assert half.total == pytest.approx(reference, rel=1e-6)
    assert reference > step_energy(evaluate_decode(LLAMA3_8B, 131072, 10**9, BASELINE), BASELINE).per_token


@pytest.mark.parametrize("efficiency", [1.0, 0.5])
def test_energy_reduction_of_compression_has_the_amdahl_form(efficiency):
    chip = hw(sram_capacity=0, efficiency=efficiency)

    def exact(kv_format):
        return step_energy(evaluate_decode(LLAMA3_8B, 131072, 4, chip, kv_format), chip).per_token

    base = ratios(LLAMA3_8B, 131072, 4, hw=chip)
    design = ratios(LLAMA3_8B, 131072, 4, INT2_KIVI, hw=chip)
    assert compression_energy_reduction(base, design) == pytest.approx(exact(BF16) / exact(INT2_KIVI), rel=1e-12)
    # The reduction is smaller than the speedup: attention FLOPs scale with f but not with s, and dequantization adds FLOPs.
    assert compression_energy_reduction(base, design) < compression_speedup(base.traffic_ratio, 1 / (design.stored_size * design.read_fraction))


# --- improvement per mm2 and per W ---


def test_improvement_of_higher_hbm_bandwidth():
    imp = improvement(LLAMA3_8B, 8192, 1, Design(), Design(hw=hw(hbm_bandwidth=6e12)))
    assert imp.speedup == pytest.approx(6 / 3.35, rel=5e-3)
    assert imp.added_area_mm2 == pytest.approx(16.2)
    assert imp.intensity_gain == pytest.approx(imp.speedup, rel=5e-3)
    assert imp.speedup_gain_per_mm2 == pytest.approx((imp.speedup - 1) / 16.2)
    assert imp.added_power_w > 0  # the same step energy in less time


def test_per_unit_is_defined_only_for_an_added_cost():
    assert per_unit(1.0, 2.0) == 0.5
    assert per_unit(1.0, 0.0) is None  # no area added
    assert per_unit(1.0, -16.2) is None  # area removed
    assert per_unit(-0.12, -1.9) is None  # a quotient of two negatives would read as a gain
    no_area = improvement(LLAMA3_8B, 8192, 1, Design(), Design(hw=hw(hbm_bandwidth=4.8e12)))
    assert no_area.added_area_mm2 == 0 and no_area.d_iota_per_mm2 is None
    fewer = improvement(LLAMA3_8B, 8192, 1, Design(), Design(hw=hw(hbm_bandwidth=8e12)))
    assert fewer.added_area_mm2 == pytest.approx(-16.2) and fewer.speedup_gain_per_mm2 is None
    quest = improvement(LLAMA3_8B, 8192, 1, Design(), Design(BF16, QuestSparsity(1024), BASELINE))
    assert quest.added_power_w < 0 and quest.d_iota < 0 and quest.d_iota_per_w is None


def test_intensity_gain_differs_from_speedup_through_the_flop_changes():
    quant = improvement(LLAMA3_8B, 131072, 1, Design(), Design(INT4, None, BASELINE))
    assert quant.added_area_mm2 == pytest.approx(3.0)
    assert quant.intensity_gain > quant.speedup  # dequantization adds FLOPs
    sparse = improvement(LLAMA3_8B, 131072, 1, Design(), Design(BF16, QuestSparsity(1024), BASELINE))
    assert sparse.added_area_mm2 == 0 and sparse.speedup_gain_per_mm2 is None
    assert sparse.intensity_gain < sparse.speedup  # sparse reads remove attention FLOPs


def test_the_two_intensities_over_ridge_differ_only_by_the_sram_served_bytes():
    m = metrics(LLAMA3_8B, 8192, 4, Design())
    assert hit_share(m.ratios) > 0 and hbm_intensity_over_ridge(m) > m.ratios.intensity_over_ridge
    no_sram = metrics(LLAMA3_8B, 8192, 4, Design(hw=hw(sram_capacity=0)))
    assert hbm_intensity_over_ridge(no_sram) == pytest.approx(no_sram.ratios.intensity_over_ridge)


def test_sram_derivative_matches_the_finite_difference():
    model, context, batch = LLAMA3_8B, 32768, 16
    lo, hi = 256 * MiB, 512 * MiB
    tau_0 = baseline_time_units(ratios(model, context, batch))
    thr = lambda sram: throughput(ratios(model, context, batch, hw=hw(sram_capacity=sram)))  # noqa: E731
    mid = ratios(model, context, batch, hw=hw(sram_capacity=(lo + hi) / 2))
    deriv = sram_speedup_derivative(mid.traffic_ratio, hit_share(mid), mid.hw.sram_bandwidth / mid.hw.hbm_bandwidth, mid.kv_footprint_bytes, tau_0)
    assert deriv * (hi - lo) == pytest.approx((thr(hi) - thr(lo)) / thr(BASELINE.sram_capacity), rel=1e-3)


# --- model-side moves (plan 4.7) ---


def test_gqa_and_mla_relations():
    assert model_moves.gqa_attn_intensity(32, 8) == 4 and model_moves.gqa_attn_intensity(64, 8, 3 / 16) == pytest.approx(8 * 16 / 3)
    assert model_moves.gqa_kv_bytes_per_token(LLAMA3_8B, 8) == 128 * 1024
    assert model_moves.gqa_kv_bytes_per_token(LLAMA3_8B, 32) == 4 * 128 * 1024
    assert model_moves.mla_kv_bytes_per_token(61, 512, 64) == 70272
    assert model_moves.mla_attn_intensity(128, 512, 64) == pytest.approx(128 * 2176 / 1152)


def test_moe_relations():
    assert model_moves.moe_active_experts(64, 6, 1) == pytest.approx(6)
    assert model_moves.moe_active_experts(64, 6, 10**6) == pytest.approx(64)
    w1 = model_moves.moe_weight_bytes(1e9, 1e8, 64, 6, 1)
    w_all = model_moves.moe_weight_bytes(1e9, 1e8, 64, 6, 10**6)
    assert w1 == pytest.approx(2 * (1e9 + 6e8)) and w_all == pytest.approx(2 * (1e9 + 64e8))
    nu = model_moves.moe_weight_flop_rate(1e9, 1e8, 6, w_all)
    assert nu == pytest.approx(2 * 1.6e9 / w_all) and nu < 1


def test_sliding_window_and_speculative_relations():
    assert model_moves.sliding_window_kv_factor(1000, 4096, 0.5) == 1
    assert model_moves.sliding_window_kv_factor(131072, 4096, 0.5) == pytest.approx(0.5 + 0.5 * 4096 / 131072)
    assert model_moves.sliding_window_kv_factor(10**9, 4096, 1.0) == pytest.approx(0, abs=1e-5)
    assert model_moves.sliding_window_traffic_cap(4, 4096, 1000.0, 1e9) == pytest.approx(4 * 4096 * 1000 / 1e9)
    # n drafted tokens: n + 1 positions are verified in one step, and between 1 and n + 1 tokens are produced.
    assert model_moves.speculative_intensity(2.0, 4) == 10.0
    assert model_moves.speculative_intensity(2.0, 0) == 2.0  # no drafting: one position, intensity unchanged
    assert model_moves.speculative_tokens_per_step(0.0, 4) == 1.0
    assert model_moves.speculative_tokens_per_step(1.0, 4) == 5.0
    assert model_moves.speculative_tokens_per_step(0.5, 3) == pytest.approx(1.875)


# --- independent checks of `kvroofline.dse.verify_analysis` (model side, off the grid) ---


def assert_all(checks):
    failed = [c for c in checks if not c.ok]
    assert not failed, failed


def test_energy_floor_against_the_model_at_large_batch():
    assert_all(verify_analysis.check_energy_floor())


def test_compute_boundaries_against_bisection_on_the_models_limiter():
    assert_all(verify_analysis.check_compute_boundaries())


def test_capacity_aware_context_limit_against_the_models_feasibility():
    assert_all(verify_analysis.check_capacity_aware_limit())


def test_switch_point_against_the_models_winner():
    assert_all(verify_analysis.check_switch_point())


def test_collapse_without_sram_is_exact_through_the_model():
    assert_all(verify_analysis.check_sram_tier_collapse())


# --- the sweep ---

SMALL_GRID = SweepGrid(
    models=(LLAMA3_8B,),
    contexts=(4096, 131072),
    batches=(1, 16),
    sram_bandwidths=(5.5e12,),
    kv_formats=(BF16, INT2_KIVI),
    sparsity_budgets=(None, 1024),
    sram_mib=(32, 37.5, 1024),
    hbm_bandwidths=(3.35e12, 12e12),
)


@pytest.mark.parametrize("n_chips", [1, 4])
@pytest.mark.parametrize("context, batch", [(4096, 1), (131072, 16)])
def test_every_design_of_a_swept_workload_is_reproduced(context, batch, n_chips):
    for row in sweep_workload(LLAMA3_8B, context, batch, replace(SMALL_GRID, n_chips=n_chips)):
        m = metrics(LLAMA3_8B, context, batch, design_of(row))
        assert m.throughput == pytest.approx(row["throughput"], rel=1e-13)
        assert m.energy_per_token * 1e3 == pytest.approx(row["energy_per_token_mj"], rel=1e-13)
        assert m.feasible == row["feasible"]


def test_every_design_on_explicit_hbm_configurations_is_reproduced_with_its_generation_and_stacks():
    hbm3, hbm3e, hbm4 = HBM_GENERATIONS
    configs = (HBMConfig(hbm3, 4), BASELINE_HBM, HBMConfig(hbm3e, 3), HBMConfig(hbm4, 2), HBMConfig(hbm4, 6))
    grid = replace(SMALL_GRID, hbm_bandwidths=(), hbm_configs=configs, n_chips=2)
    for row in sweep_workload(LLAMA3_8B, 131072, 16, grid):
        design = design_of(row)
        assert (design.hbm.generation.name, design.hbm.stacks) == (row["hbm_generation"], row["hbm_stacks"])
        m = metrics(LLAMA3_8B, 131072, 16, design)
        assert m.throughput == pytest.approx(row["throughput"], rel=1e-13)
        assert m.energy_per_token * 1e3 == pytest.approx(row["energy_per_token_mj"], rel=1e-13)
        assert m.added_area_mm2 == pytest.approx(row["added_area_mm2"], rel=1e-13, abs=1e-12)
    # Without the configuration the closed form realizes 4 TB/s with six HBM3 stacks, which has another energy and area.
    (row,) = [r for r in sweep_workload(LLAMA3_8B, 131072, 16, grid) if (r["hbm_generation"], r["hbm_stacks"], r["kv_format"], r["sram_mib"], r["sparsity_budget"]) == ("HBM4", 2, "BF16", 37.5, 0)]
    plain = metrics(LLAMA3_8B, 131072, 16, replace(design_of(row), hbm=None))
    assert plain.energy_per_token * 1e3 != pytest.approx(row["energy_per_token_mj"], rel=1e-3)
