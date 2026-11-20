"""Accuracy evidence of the Phase 2 model families and of FP8 KV caches (Phase 2 plan, Section 6)."""

import pytest

from kvroofline.evidence import compression_range as cr
from kvroofline.evidence.compression_range import EVIDENCE, FAMILIES, published_range_label
from kvroofline.workload import BF16, FP8, INT2_KIVI, INT4, INT8, KV_FORMATS, QuestSparsity

K = 1024
CONTEXTS = tuple(2048 * 2**k for k in range(8))  # the sweep grid, 2K to 256K
PHASE2_FAMILIES = ("mla", "moe", "local-global", "hybrid")


def label(kv_format, budget, context, family, score_kept=0.98):
    sparsity = QuestSparsity(budget) if budget else None
    return published_range_label(kv_format, sparsity, context, family, score_kept)


def test_every_family_has_evidence():
    assert set(FAMILIES) == {"llama-like", "qwen-like", *PHASE2_FAMILIES}
    for family in FAMILIES:
        assert any(p.family == family for p in EVIDENCE)


def test_fp8_points_are_eight_stored_bits():
    fp8 = [p for p in EVIDENCE if p.method == "FP8"]
    assert {p.family for p in fp8} == {"llama-like", "qwen-like", "hybrid"}
    assert all(p.kind == "quant" and p.bits_effective == FP8.effective_bits == 8.0 for p in fp8)


def test_latent_attention():
    assert label(INT4, None, 8 * K, "mla") == "within"  # RoLaQ, 4.0 stored bits, Moonlight 8K
    assert label(INT4, None, 16 * K, "mla") == "beyond-context"  # DeepSeek-V2-Lite at 16K loses (0.870)
    assert label(FP8, None, 8 * K, "mla") == "within"
    assert label(INT2_KIVI, None, 4 * K, "mla") == "no-evidence"  # 3 bits < the 4.0 bits of the evidence
    for budget in (1024, 2048, 4096):
        assert label(BF16, budget, 8 * K, "mla") == "no-evidence"  # no token-budget evidence on MLA


def test_mixture_of_experts():
    assert label(INT4, None, 8 * K, "moe") == "within"  # INT4, 4.5 bits, gpt-oss-20b NIAH-8K
    assert label(INT4, None, 16 * K, "moe") == "beyond-context"
    assert label(INT2_KIVI, None, 8 * K, "moe") == "no-evidence"
    assert label(BF16, 2048, 64 * K, "moe") == "within"  # Quest-1536, gpt-oss-120b BABILong 64K
    assert label(BF16, 2048, 128 * K, "moe") == "beyond-context"
    assert label(BF16, 4096, 128 * K, "moe") == "beyond-context"  # PQ-HSA-T-2752 reaches only 0.973
    assert label(BF16, 4096, 128 * K, "moe", 0.95) == "within"
    assert label(BF16, 1024, 8 * K, "moe") == "no-evidence"


def test_local_global():
    for kv_format in (FP8, INT8, INT4, INT2_KIVI):
        assert label(kv_format, None, 4 * K, "local-global") == "no-evidence"
    assert label(BF16, 2048, 64 * K, "local-global") == "within"  # Quest-1536, Gemma-4-31B BABILong 64K
    assert label(BF16, 2048, 128 * K, "local-global") == "beyond-context"


def test_hybrid():
    assert label(FP8, None, 32 * K, "hybrid") == "within"  # FP8, Qwen3.8-27B RULER 32K
    assert label(INT8, None, 32 * K, "hybrid") == "within"
    assert label(FP8, None, 64 * K, "hybrid") == "beyond-context"
    assert label(INT4, None, 4 * K, "hybrid") == "no-evidence"
    assert label(BF16, 4096, 64 * K, "hybrid") == "within"  # Quest-1536, Qwen3.5 BABILong 64K


def test_combinations_need_combined_evidence():
    for family in PHASE2_FAMILIES:
        assert label(FP8, 2048, 8 * K, family) == "untested-combination"


def test_every_point_names_its_models():
    for p in EVIDENCE:
        assert p.models and len(set(p.models)) == len(p.models)


def test_transfer_is_the_default():
    for name in ("Llama-3-70B", "Gemma-3-27B", "DeepSeek-V3", "gpt-oss-120b"):
        family = cr.model_family(name)
        for kv_format, budget in ((INT4, None), (FP8, None), (BF16, 2048)):
            sparsity = QuestSparsity(budget) if budget else None
            assert cr.published_range_label_for_model(kv_format, sparsity, 8 * K, name) == label(kv_format, budget, 8 * K, family)


def direct(kv_format, budget, context, name, score_kept=0.98):
    sparsity = QuestSparsity(budget) if budget else None
    return cr.published_range_label_for_model(kv_format, sparsity, context, name, score_kept, transfer=False)


def test_direct_evidence_counts_only_the_model_itself():
    assert direct(INT4, None, 8 * K, "Llama-3-8B") == "within"  # KIVI-4 on Llama-3-8B-Instruct
    assert direct(INT4, None, 8 * K, "Llama-3-70B") == "no-evidence"  # every llama-like point is on 7-8B models
    assert direct(INT4, None, 8 * K, "Qwen2.5-14B") == "beyond-context"  # KIVI-4 on Qwen2.5-14B reaches only 4K
    assert direct(BF16, 2048, 64 * K, "gpt-oss-120b") == "within"  # Quest-1536 measured on gpt-oss-120b
    assert direct(INT4, None, 8 * K, "gpt-oss-120b") == "no-evidence"  # INT4 was measured on gpt-oss-20b
    assert direct(BF16, 4096, 128 * K, "Qwen3-30B-A3B", 0.95) == "within"  # PQ-HSA-T-2752
    for name in ("DeepSeek-V3", "Gemma-3-27B", "Mixtral-8x7B", "Jamba-v0.1", "Qwen3-Next-80B-A3B"):
        for kv_format, budget in ((FP8, None), (INT4, None), (BF16, 2048), (BF16, 4096)):
            assert direct(kv_format, budget, 8 * K, name) == "no-evidence"
    assert direct(BF16, None, 8 * K, "DeepSeek-V3") == "uncompressed"


def test_direct_evidence_never_adds_coverage():
    order = {"no-evidence": 0, "untested-combination": 0, "beyond-context": 1, "within": 2, "uncompressed": 3}
    for name in cr.MODEL_FAMILIES:
        for kv_format in (FP8, INT8, INT4, INT2_KIVI, BF16):
            for budget in (None, 1024, 4096):
                for context in (8 * K, 64 * K):
                    sparsity = QuestSparsity(budget) if budget else None
                    loose = cr.published_range_label_for_model(kv_format, sparsity, context, name)
                    assert order[direct(kv_format, budget, context, name)] <= order[loose]


@pytest.fixture
def phase1_evidence(monkeypatch):
    """Labels from the evidence before Phase 2 (no FP8 points, no Phase 2 families)."""
    before = tuple(p for p in EVIDENCE if p.family in ("llama-like", "qwen-like") and p.method != "FP8")
    monkeypatch.setattr(cr, "EVIDENCE", before)


def _phase1_labels():
    return {
        (f.name, b, c, family, s): label(f, b, c, family, s)
        for f in KV_FORMATS.values()
        for b in (None, 1024, 2048, 4096)
        for c in CONTEXTS
        for family in ("llama-like", "qwen-like")
        for s in (0.98, 0.95)
    }


def test_phase1_labels_change_only_where_fp8_evidence_adds_coverage(phase1_evidence, monkeypatch):
    before = _phase1_labels()
    monkeypatch.undo()
    after = _phase1_labels()
    changed = {k: (before[k], after[k]) for k in before if before[k] != after[k]}
    # Llama-like: FP8 reaches 0.98 only to 32K (already covered), 0.95 to 128K, so INT8 gains 128K at 0.95.
    assert changed[("INT8", None, 128 * K, "llama-like", 0.95)] == ("beyond-context", "within")
    # Qwen-like: FP8 at 32K extends INT8 from 4K to 32K.
    for c in (8 * K, 16 * K, 32 * K):
        for s in (0.98, 0.95):
            assert changed[("INT8", None, c, "qwen-like", s)] == ("beyond-context", "within")
    assert len(changed) == 7
    assert all(k[0] == "INT8" and k[1] is None for k in changed)
