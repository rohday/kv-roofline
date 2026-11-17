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
    kv_weight_crossover,
)

# Singh (2026) uses a nominal 70B parameters (140 GB of BF16 weights) for Llama-3-70B.
SINGH_70B = replace(LLAMA3_70B, n_params=70e9)

H100_PEAK_FLOPS = 989e12
H100_HBM_BW = 3.35e12


@pytest.mark.parametrize(
    "model, batch, expected",
    [
        (LLAMA3_8B, 1, 122.5e3),
        (LLAMA3_8B, 8, 15.3e3),
        (LLAMA3_8B, 32, 3.8e3),
        (LLAMA3_8B, 128, 957),
        (LLAMA3_8B, 256, 479),
        (SINGH_70B, 1, 427.2e3),
        (SINGH_70B, 8, 53.4e3),
        (SINGH_70B, 32, 13.4e3),
        (SINGH_70B, 128, 3.3e3),
        (SINGH_70B, 256, 1.7e3),
    ],
)
def test_crossover_reproduces_singh_table_4(model, batch, expected):
    # Table values are rounded to two or three significant figures; 2% covers the rounding.
    assert kv_weight_crossover(model, batch) == pytest.approx(expected, rel=0.02)


def test_kv_traffic_equals_weight_traffic_at_crossover():
    batch = 32
    context = kv_weight_crossover(LLAMA3_70B, batch)
    step = decode_step(LLAMA3_70B, context, batch)
    assert step.kv_traffic_bytes == pytest.approx(step.weight_bytes)


def test_quantized_crossover_moves_to_longer_context():
    assert kv_weight_crossover(LLAMA3_70B, 32, INT2_KIVI) > 4 * kv_weight_crossover(LLAMA3_70B, 32)


@pytest.mark.parametrize(
    "model, capacity, expected",
    [(LLAMA3_8B, 80e9, 488e3), (SINGH_70B, 192e9, 159e3)],
)
def test_capacity_limit_reproduces_singh(model, capacity, expected):
    # Singh (2026), Section 3, Eq. (13).
    assert hbm_capacity_context(model, capacity) == pytest.approx(expected, rel=0.01)


def test_70b_bf16_does_not_fit_on_80gb():
    assert hbm_capacity_context(SINGH_70B, 80e9) is None


def test_dense_flops_and_batch1_intensity():
    step = decode_step(LLAMA3_70B, 2048, 1)
    assert step.flops_dense == 2 * LLAMA3_70B.n_params
    # Batch 1, short context, BF16: about 2 FLOPs per 2-byte weight, so AI is close to 1.
    assert step.arithmetic_intensity == pytest.approx(1.0, rel=0.05)


def test_intensity_grows_with_batch_at_short_context():
    ai = [decode_step(LLAMA3_70B, 2048, b).arithmetic_intensity for b in (1, 16, 256)]
    assert ai[0] < ai[1] < ai[2]


def test_bf16_has_no_dequant_ops():
    assert decode_step(LLAMA3_8B, 32768, 4).ops_dequant == 0


def test_dequant_ops_count_quantized_elements_read():
    context, batch = 32768, 4
    step = decode_step(LLAMA3_8B, context, batch, INT4)
    expected = 2 * batch * LLAMA3_8B.kv_elems_per_token * (context - 128)
    assert step.ops_dequant == expected


def test_sparsity_cuts_traffic_not_footprint():
    dense = decode_step(LLAMA3_70B, 65536, 4)
    sparse = decode_step(LLAMA3_70B, 65536, 4, sparsity=QuestSparsity(token_budget=4096))
    assert sparse.kv_footprint_bytes == dense.kv_footprint_bytes
    assert sparse.kv_traffic_bytes < 0.2 * dense.kv_traffic_bytes
    assert sparse.flops_attn < dense.flops_attn


def test_flat_roofline_is_memory_bound_for_decode():
    step = decode_step(LLAMA3_8B, 32768, 1)
    t = flat_roofline_time(step, H100_PEAK_FLOPS, H100_HBM_BW)
    assert t == pytest.approx(step.hbm_bytes / H100_HBM_BW)
    assert step.arithmetic_intensity < H100_PEAK_FLOPS / H100_HBM_BW
