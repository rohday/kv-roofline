import pytest

from kvroofline.evidence.compression_range import EVIDENCE, FAMILIES, LABELS, published_range_label
from kvroofline.workload import BF16, INT2_KIVI, INT4, INT8, LLAMA3_8B, LLAMA3_70B, QuestSparsity
from kvroofline.dse import SweepGrid, sweep_workload

K = 1024
SMALL_GRID = SweepGrid(
    models=(LLAMA3_70B,),
    contexts=(32 * K,),
    batches=(1,),
    sram_bandwidths=(5.5e12,),
    kv_formats=(BF16, INT4, INT2_KIVI),
    sparsity_budgets=(None, 1024, 4096),
    sram_mib=(37.5,),
    hbm_bandwidths=(3.35e12,),
)


@pytest.fixture(scope="module")
def rows_70b_32k():
    return sweep_workload(LLAMA3_70B, 32 * K, 1, SMALL_GRID)


def _row(rows, kv_format, budget):
    (row,) = [r for r in rows if r["kv_format"] == kv_format and r["sparsity_budget"] == budget]
    return row


def test_bf16_dense_descriptors(rows_70b_32k):
    row = _row(rows_70b_32k, "BF16", 0)
    assert (row["kv_bits_effective"], row["kv_read_fraction"]) == (16, 1.0)
    assert row["published_range"] == "uncompressed"


def test_kivi2_effective_bits_include_metadata(rows_70b_32k):
    assert _row(rows_70b_32k, "INT2-KIVI", 0)["kv_bits_effective"] == pytest.approx(3.0)
    assert _row(rows_70b_32k, "INT4", 0)["kv_bits_effective"] == pytest.approx(5.0)


@pytest.mark.parametrize("model", [LLAMA3_8B, LLAMA3_70B])
def test_quest_read_fraction_matches_the_model(model):
    rows = sweep_workload(model, 32 * K, 1, SMALL_GRID)
    expected = QuestSparsity(token_budget=4096).read_fraction(model.n_layers, 32 * K)
    assert _row(rows, "BF16", 4096)["kv_read_fraction"] == pytest.approx(expected)
    assert _row(rows, "INT2-KIVI", 4096)["kv_read_fraction"] == pytest.approx(expected)
    assert expected > 0.1875  # dense first layers raise it above the sparse-layer fraction


def test_labels_are_known_values(rows_70b_32k):
    assert {r["published_range"] for r in rows_70b_32k} <= set(LABELS)


def test_uncompressed_is_independent_of_family():
    assert all(published_range_label(BF16, None, 8 * K, family=f) == "uncompressed" for f in FAMILIES)


def test_kivi4_at_8k_is_within():
    assert published_range_label(INT4, None, 8 * K) == "within"


def test_quantization_beyond_evidence_context():
    # No published point at 5 stored bits or fewer reaches 0.98 beyond 32K.
    assert published_range_label(INT4, None, 128 * K) == "beyond-context"


def test_combined_design_outside_published_result_is_untested():
    sparsity = QuestSparsity(token_budget=4096)
    assert published_range_label(INT2_KIVI, sparsity, 128 * K) == "untested-combination"
    assert published_range_label(INT2_KIVI, QuestSparsity(token_budget=1024), 32 * K) == "untested-combination"


def test_combined_design_inside_published_result_is_within():
    # 2-bit K/V with 7.5 % of the tokens (2,458) at 32K: 4,096 tokens at 3 stored bits is less aggressive.
    assert published_range_label(INT2_KIVI, QuestSparsity(token_budget=4096), 32 * K) == "within"


def test_sparsity_that_reads_the_whole_cache_is_not_a_combination():
    sparsity = QuestSparsity(token_budget=4096)  # layer fraction is capped at 1 at 2K
    assert sparsity.layer_fraction(2048) == 1.0
    assert published_range_label(BF16, sparsity, 2048) == "uncompressed"
    assert published_range_label(INT4, sparsity, 2048) == published_range_label(INT4, None, 2048)


def test_sparsity_labels():
    assert published_range_label(BF16, QuestSparsity(token_budget=4096), 8 * K) == "within"
    assert published_range_label(BF16, QuestSparsity(token_budget=4096), 256 * K) == "beyond-context"
    assert published_range_label(BF16, QuestSparsity(token_budget=512), 8 * K) == "no-evidence"
    assert published_range_label(BF16, QuestSparsity(token_budget=1024), 64 * K) == "beyond-context"


def test_family_changes_the_label():
    assert published_range_label(INT4, None, 8 * K) == "within"
    assert published_range_label(INT4, None, 8 * K, family="qwen-like") == "beyond-context"
    assert published_range_label(INT8, None, 32 * K, family="qwen-like") == "within"  # FP8 on Qwen3-8B (FlagRot)
    assert published_range_label(INT8, None, 64 * K, family="qwen-like") == "beyond-context"


def test_looser_threshold_never_removes_coverage():
    order = {"no-evidence": 0, "beyond-context": 1, "within": 2}
    for fmt in (INT8, INT4, INT2_KIVI):
        for context in (4 * K, 16 * K, 64 * K):
            strict = published_range_label(fmt, None, context, min_retention=0.98)
            loose = published_range_label(fmt, None, context, min_retention=0.95)
            assert order[loose] >= order[strict]


@pytest.mark.parametrize("kwargs", [{"family": "other"}, {"min_retention": 0.9}])
def test_unsupported_arguments_are_rejected(kwargs):
    with pytest.raises(ValueError):
        published_range_label(INT4, None, 8 * K, **kwargs)


def test_evidence_is_well_formed():
    for p in EVIDENCE:
        assert p.family in FAMILIES
        assert (p.bits_effective is None) == (p.kind == "sparse")
        assert (p.token_budget is None) == (p.kind == "quant")
        for ext in (p.at_098, p.at_095):
            assert ext.max_context is None or ext.lowest is not None
        if p.at_098.max_context is not None:  # a stricter threshold cannot reach further than a looser one
            assert p.at_095.max_context is not None and p.at_095.max_context >= p.at_098.max_context
