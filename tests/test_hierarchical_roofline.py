from dataclasses import replace

import pytest

from kvroofline.workload import (
    BF16,
    INT2_KIVI,
    INT4,
    LLAMA3_8B,
    LLAMA3_70B,
    QuestSparsity,
    decode_step,
    flat_roofline_time,
    hbm_capacity_context,
)
from kvroofline.memory import BASELINE, H100_SXM, chips_needed, evaluate, evaluate_decode, fits_in_hbm

MiB = 2**20
GiB = 2**30


def test_baseline_configs_match_spec():
    assert H100_SXM.sram_capacity == 37.5 * MiB
    assert H100_SXM.hbm_capacity == 80e9
    assert BASELINE.hbm_capacity == 192e9
    assert BASELINE.sram_capacity == H100_SXM.sram_capacity


@pytest.mark.parametrize("context, batch", [(2048, 1), (32768, 4), (131072, 16)])
def test_no_sram_reduces_to_flat_roofline(context, batch):
    hw = replace(BASELINE, sram_capacity=0)
    r = evaluate_decode(LLAMA3_70B, context, batch, hw)
    flat = flat_roofline_time(r.step, hw.peak_flops, hw.hbm_bandwidth)
    assert r.sram_resident_fraction == 0
    assert r.t_summed == pytest.approx(flat)
    assert r.t_overlapped == pytest.approx(flat)


def test_worked_example_whole_cache_in_sram():
    # Llama-3-8B, 256 tokens, batch 1: KV = 256 * 128 KiB = 32 MiB, below the 37.5 MiB available.
    r = evaluate_decode(LLAMA3_8B, 256, 1, BASELINE)
    assert r.sram_resident_fraction == 1.0
    assert r.hbm_kv_bytes == 0
    assert r.hbm_bytes == r.step.weight_bytes
    assert r.t_hbm == pytest.approx(16.06e9 / 3.35e12)  # 4.794 ms of weights
    assert r.t_sram == pytest.approx(32 * MiB / 5.5e12)  # 6.1 us of KV
    assert r.t_compute == pytest.approx((2 * 8.03e9 + 4 * 32 * 4096 * 256) / 989e12)
    assert r.t_summed == pytest.approx(r.t_hbm + r.t_sram)
    assert r.limiter == "hbm"


def test_worked_example_half_cache_in_sram():
    # Llama-3-8B, 16K tokens, batch 1: KV = 2 GiB; 1 GiB of SRAM holds half of it.
    hw = replace(BASELINE, sram_capacity=1 * GiB)
    r = evaluate_decode(LLAMA3_8B, 16384, 1, hw)
    assert r.sram_resident_fraction == 0.5
    assert r.sram_kv_bytes == 1 * GiB
    assert r.hbm_kv_bytes == 1 * GiB


def test_resident_fraction_falls_with_context():
    alphas = [evaluate_decode(LLAMA3_8B, c, 1, BASELINE).sram_resident_fraction for c in (256, 4096, 65536)]
    assert alphas[0] == 1.0
    assert alphas[0] > alphas[1] > alphas[2]


def test_lower_precision_raises_resident_fraction():
    bf16 = evaluate_decode(LLAMA3_70B, 32768, 1, BASELINE, BF16)
    int2 = evaluate_decode(LLAMA3_70B, 32768, 1, BASELINE, INT2_KIVI)
    assert int2.sram_resident_fraction > 5 * bf16.sram_resident_fraction


def test_sparsity_cuts_traffic_but_not_resident_fraction():
    dense = evaluate_decode(LLAMA3_70B, 65536, 4, BASELINE)
    sparse = evaluate_decode(LLAMA3_70B, 65536, 4, BASELINE, sparsity=QuestSparsity(token_budget=4096))
    assert sparse.sram_resident_fraction == dense.sram_resident_fraction
    assert sparse.hbm_kv_bytes < dense.hbm_kv_bytes
    assert sparse.t_summed < dense.t_summed


def test_more_sram_never_slower():
    times = [
        evaluate_decode(LLAMA3_8B, 32768, 1, replace(BASELINE, sram_capacity=s * MiB)).t_summed
        for s in (0, 32, 256, 1024, 4096)
    ]
    assert all(a >= b for a, b in zip(times, times[1:]))


@pytest.mark.parametrize("context", [2048, 16384, 131072])
@pytest.mark.parametrize("batch", [1, 16, 256])
@pytest.mark.parametrize("fmt", [BF16, INT4, INT2_KIVI])
def test_overlapped_bound_never_exceeds_summed(context, batch, fmt):
    hw = replace(BASELINE, sram_capacity=256 * MiB)
    r = evaluate_decode(LLAMA3_8B, context, batch, hw, fmt)
    assert r.t_overlapped <= r.t_summed


def test_efficiency_scales_time():
    ideal = evaluate_decode(LLAMA3_8B, 8192, 1, BASELINE)
    half = evaluate_decode(LLAMA3_8B, 8192, 1, replace(BASELINE, efficiency=0.5))
    assert half.t_summed == pytest.approx(2 * ideal.t_summed)
    assert half.throughput == pytest.approx(ideal.throughput / 2)


def test_feasibility_matches_capacity_limit():
    limit = hbm_capacity_context(LLAMA3_8B, H100_SXM.hbm_capacity)  # ~487.8K tokens
    assert evaluate_decode(LLAMA3_8B, int(limit) - 1000, 1, H100_SXM).feasible
    assert not evaluate_decode(LLAMA3_8B, int(limit) + 1000, 1, H100_SXM).feasible


def test_70b_bf16_infeasible_on_h100_feasible_on_baseline():
    assert not evaluate_decode(LLAMA3_70B, 2048, 1, H100_SXM).feasible
    assert evaluate_decode(LLAMA3_70B, 2048, 1, BASELINE).feasible


def test_large_batch_short_context_is_compute_bound():
    r = evaluate_decode(LLAMA3_70B, 128, 1024, BASELINE)
    assert r.limiter == "compute"


def test_slow_sram_becomes_the_limiter():
    hw = replace(BASELINE, sram_capacity=4 * GiB, sram_bandwidth=0.1e12)
    r = evaluate_decode(LLAMA3_8B, 16384, 1, hw)
    assert r.sram_resident_fraction == 1.0
    assert r.limiter == "sram"


def test_sram_hits_raise_hbm_arithmetic_intensity():
    step = decode_step(LLAMA3_8B, 4096, 16)
    without = evaluate(step, replace(BASELINE, sram_capacity=0))
    with_sram = evaluate(step, replace(BASELINE, sram_capacity=1 * GiB))
    assert with_sram.arithmetic_intensity > without.arithmetic_intensity
    assert without.arithmetic_intensity == pytest.approx(step.arithmetic_intensity)


# --- More than one chip: ideal scaling, no communication ---


def test_one_chip_is_the_default():
    assert BASELINE.n_chips == 1


@pytest.mark.parametrize(
    "kv_format, max_chips, expected",
    [
        (BF16, 8, 2),  # Llama-3-8B, 32K, batch 64: weights plus 275 GB of BF16 KV cache
        (BF16, 1, None),
        (INT2_KIVI, 8, 1),
    ],
)
def test_chips_needed_is_the_smallest_count_that_fits(kv_format, max_chips, expected):
    step = decode_step(LLAMA3_8B, 32768, 64, kv_format)
    assert chips_needed(step, BASELINE, max_chips) == expected
    if expected is not None and expected > 1:
        assert not fits_in_hbm(step, replace(BASELINE, n_chips=expected - 1))
    if expected is not None:
        assert fits_in_hbm(step, replace(BASELINE, n_chips=expected))


def test_chips_needed_rounds_up_to_a_power_of_two():
    # Llama-3-8B, 64K, batch 64, BF16: about 566 GB, which three chips would hold; four are used.
    step = decode_step(LLAMA3_8B, 65536, 64)
    assert fits_in_hbm(step, replace(BASELINE, n_chips=3))
    assert chips_needed(step, BASELINE, 8) == 4
    assert chips_needed(step, BASELINE, 3) is None


def test_chips_needed_is_none_beyond_the_maximum():
    # Llama-3-70B, 256K, batch 16, BF16: needs 8 chips, so 7 are not enough.
    step = decode_step(LLAMA3_70B, 262144, 16)
    assert chips_needed(step, BASELINE, 8) == 8
    assert chips_needed(step, BASELINE, 7) is None
    # Llama-3-8B, 64K, batch 256, BF16: 2.2 TB of KV cache, more than the 1.5 TB of 8 chips.
    assert chips_needed(decode_step(LLAMA3_8B, 65536, 256), BASELINE, 8) is None


def test_feasibility_uses_the_capacity_of_all_chips():
    step = decode_step(LLAMA3_8B, 32768, 64)
    assert not evaluate(step, BASELINE).feasible
    assert evaluate(step, replace(BASELINE, n_chips=2)).feasible


def test_two_chips_take_the_time_of_one_chip_with_half_the_bytes_and_flops():
    hw = replace(BASELINE, sram_capacity=256 * MiB)
    step = decode_step(LLAMA3_8B, 32768, 64, INT2_KIVI, QuestSparsity(token_budget=2048))
    half = replace(
        step,
        flops_dense=step.flops_dense / 2,
        flops_attn=step.flops_attn / 2,
        ops_dequant=step.ops_dequant / 2,
        weight_bytes=step.weight_bytes / 2,
        kv_footprint_bytes=step.kv_footprint_bytes / 2,
        kv_traffic_bytes=step.kv_traffic_bytes / 2,
    )
    two = evaluate(step, replace(hw, n_chips=2))
    one = evaluate(half, hw)
    for field in ("t_compute", "t_sram", "t_hbm", "t_summed", "t_overlapped", "sram_resident_fraction"):
        assert getattr(two, field) == pytest.approx(getattr(one, field))
    assert two.limiter == one.limiter


def test_n_chips_scale_every_resource_by_n():
    step = decode_step(LLAMA3_8B, 32768, 16)
    hw = replace(BASELINE, sram_capacity=256 * MiB)
    big = replace(
        hw,
        n_chips=1,
        peak_flops=3 * hw.peak_flops,
        hbm_bandwidth=3 * hw.hbm_bandwidth,
        hbm_capacity=3 * hw.hbm_capacity,
        sram_capacity=3 * hw.sram_capacity,
        sram_bandwidth=3 * hw.sram_bandwidth,
    )
    three, single = evaluate(step, replace(hw, n_chips=3)), evaluate(step, big)
    for field in ("t_compute", "t_sram", "t_hbm", "t_summed", "sram_resident_fraction", "sram_kv_bytes", "hbm_kv_bytes"):
        assert getattr(three, field) == pytest.approx(getattr(single, field))
    assert three.feasible == single.feasible


def test_compute_bound_step_scales_with_chips():
    step = decode_step(LLAMA3_70B, 128, 1024)
    one = evaluate(step, BASELINE)
    two = evaluate(step, replace(BASELINE, n_chips=2))
    assert one.limiter == two.limiter == "compute"
    assert two.t_summed == pytest.approx(one.t_summed / 2)
