import pytest

from kvroofline.workload import BF16, INT2_KIVI, INT4, INT8, LLAMA3_8B, LLAMA3_70B, QuestSparsity

KiB = 2**10
GiB = 2**30


@pytest.mark.parametrize("model, expected", [(LLAMA3_8B, 128 * KiB), (LLAMA3_70B, 320 * KiB)])
def test_bf16_kv_bytes_per_token(model, expected):
    assert BF16.footprint_bytes(model.kv_elems_per_token, 1) == expected


@pytest.mark.parametrize(
    "model, context, expected",
    [(LLAMA3_8B, 128 * KiB, 16 * GiB), (LLAMA3_70B, 128 * KiB, 40 * GiB), (LLAMA3_70B, 8 * KiB, 2.5 * GiB)],
)
def test_bf16_footprint_matches_spec_table(model, context, expected):
    # Baseline spec, Section 2.2 (context in tokens; 128K = 131072).
    assert BF16.footprint_bytes(model.kv_elems_per_token, context) == expected


@pytest.mark.parametrize("fmt, expected", [(BF16, 16), (INT8, 9), (INT4, 5), (INT2_KIVI, 3)])
def test_effective_bits_include_group_metadata(fmt, expected):
    assert fmt.effective_bits == expected


def test_quantized_footprint_counts_residual_window():
    kv = LLAMA3_8B.kv_elems_per_token
    context = 32768
    expected = kv * (128 * 2 + (context - 128) * 3 / 8)
    assert INT2_KIVI.footprint_bytes(kv, context) == expected


def test_quantized_footprint_within_window_is_full_precision():
    kv = LLAMA3_8B.kv_elems_per_token
    assert INT2_KIVI.footprint_bytes(kv, 100) == BF16.footprint_bytes(kv, 100)


def test_long_context_compression_approaches_effective_bits_ratio():
    kv = LLAMA3_70B.kv_elems_per_token
    ratio = INT2_KIVI.footprint_bytes(kv, 256 * KiB) / BF16.footprint_bytes(kv, 256 * KiB)
    assert ratio == pytest.approx(3 / 16, rel=0.01)


def test_quest_layer_fraction_at_32k():
    # Spec, Section 6 example: 1/16 + 4096/32768 = 0.1875.
    assert QuestSparsity(token_budget=4096).layer_fraction(32768) == pytest.approx(0.1875)


def test_quest_fraction_capped_at_one_for_short_context():
    assert QuestSparsity(token_budget=4096).layer_fraction(2048) == 1.0


def test_quest_dense_layers_raise_whole_cache_fraction():
    q = QuestSparsity(token_budget=4096)
    rho = q.read_fraction(LLAMA3_70B.n_layers, 32768)
    assert rho == pytest.approx((2 + 78 * 0.1875) / 80)
    assert rho > q.layer_fraction(32768)
