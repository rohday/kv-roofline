"""Per-class record of a decode step (Phase 2 plan, Section 4, item 9; plan Section 8, check 7)."""

import pytest

from kvroofline.workload import BF16, INT2_KIVI, INT8, KV_FORMATS, LLAMA3_8B, QuestSparsity, decode_step
from kvroofline.workload.analytical_decode import (
    DATA_CLASSES,
    EXPERTS_ACTIVE,
    EXPERTS_INACTIVE,
    KV_GLOBAL,
    KV_LATENT,
    KV_WINDOW,
    RECURRENT_STATE,
    WEIGHTS,
)
from kvroofline.workload.model_zoo import PHASE2_MODELS, ZOO


def names(step):
    return [r.name for r in step.data_classes]


@pytest.mark.parametrize("name", PHASE2_MODELS)
def test_classes_sum_to_the_step_totals(name):
    """Plan Section 8, check 7: per-class bytes read and footprints sum to the step totals."""
    m = ZOO[name]
    for fmt in KV_FORMATS.values():
        for sparsity in (None, QuestSparsity(1024)):
            for context, batch in ((64, 1), (4096, 16), (262144, 4)):
                s = decode_step(m, context, batch, fmt, sparsity)
                read = sum(r.bytes_read for r in s.data_classes)
                stored = sum(r.footprint_bytes for r in s.data_classes)
                assert read == pytest.approx(s.weight_bytes + s.kv_traffic_bytes + s.state_footprint_bytes, rel=1e-12)
                assert stored == pytest.approx(s.weight_capacity_bytes + s.kv_footprint_bytes + s.state_footprint_bytes, rel=1e-12)
                assert names(s) == [n for n in DATA_CLASSES if n in names(s)]  # reporting order
                assert all(r.granularity_bytes > 0 for r in s.data_classes)  # Phase 3: filled for every class


def test_classes_present_per_architecture():
    at = {n: names(decode_step(ZOO[n], 8192, 4)) for n in PHASE2_MODELS}
    assert at["Llama-3-8B"] == at["Llama-2-7B"] == [WEIGHTS, KV_GLOBAL]
    assert at["Mistral-7B-v0.1"] == [WEIGHTS, KV_WINDOW]
    assert at["Gemma-3-27B"] == at["Gemma-2-9B"] == [WEIGHTS, KV_GLOBAL, KV_WINDOW]
    assert at["Mixtral-8x7B"] == at["Qwen3-30B-A3B"] == [WEIGHTS, EXPERTS_ACTIVE, EXPERTS_INACTIVE, KV_GLOBAL]
    assert at["gpt-oss-120b"] == [WEIGHTS, EXPERTS_ACTIVE, EXPERTS_INACTIVE, KV_GLOBAL, KV_WINDOW]
    assert at["DeepSeek-V3"] == [WEIGHTS, EXPERTS_ACTIVE, EXPERTS_INACTIVE, KV_LATENT]
    assert at["Jamba-v0.1"] == at["Qwen3-Next-80B-A3B"] == [WEIGHTS, EXPERTS_ACTIVE, EXPERTS_INACTIVE, KV_GLOBAL, RECURRENT_STATE]
    assert decode_step(LLAMA3_8B, 8192, 4).data_class(RECURRENT_STATE) is None


def test_kv_bytes_written_for_the_new_token():
    elems = 2 * 32 * 8 * 128  # Llama-3-8B cached elements per token
    assert decode_step(LLAMA3_8B, 8192, 16).data_class(KV_GLOBAL).bytes_written == 16 * elems * 2
    # 2-bit KIVI: the new token in BF16 plus, past the 128-token window, one older token quantized at 3 bits (2 + 32/32)
    assert decode_step(LLAMA3_8B, 8192, 16, INT2_KIVI).data_class(KV_GLOBAL).bytes_written == 16 * elems * (2 + 3 / 8)
    assert decode_step(LLAMA3_8B, 100, 16, INT2_KIVI).data_class(KV_GLOBAL).bytes_written == 16 * elems * 2
    assert decode_step(LLAMA3_8B, 8192, 16, INT8).data_class(KV_GLOBAL).bytes_written == 16 * elems * (2 + 9 / 8)


def test_dense_bf16_writes_one_token_and_reads_the_context():
    for context in (2048, 131072):
        kv = decode_step(LLAMA3_8B, context, 8).data_class(KV_GLOBAL)
        assert kv.bytes_read == kv.footprint_bytes == context * kv.bytes_written
    sparse = decode_step(LLAMA3_8B, 131072, 8, BF16, QuestSparsity(1024)).data_class(KV_GLOBAL)
    assert sparse.bytes_read < sparse.footprint_bytes and sparse.bytes_written == kv.bytes_written


def test_windowed_kv_stops_growing_but_keeps_being_written():
    short, long = (decode_step(ZOO["Mistral-7B-v0.1"], c, 2).data_class(KV_WINDOW) for c in (4096, 65536))
    assert long.footprint_bytes == short.footprint_bytes and long.bytes_read == short.bytes_read
    assert long.bytes_written == short.bytes_written > 0


def test_experts_split_into_read_and_stored_only():
    m = ZOO["Mixtral-8x7B"]
    one = decode_step(m, 4096, 1)
    active, inactive = one.data_class(EXPERTS_ACTIVE), one.data_class(EXPERTS_INACTIVE)
    assert active.bytes_read == active.footprint_bytes == pytest.approx(2 * 2 * m.moe.expert_params)  # top-2 of 8
    assert inactive.bytes_read == 0 and inactive.footprint_bytes == pytest.approx(6 * 2 * m.moe.expert_params)
    assert one.data_class(WEIGHTS).bytes_read == 2 * m.shared_params
    big = decode_step(m, 4096, 256)
    assert big.data_class(EXPERTS_INACTIVE).footprint_bytes < 1e-6 * big.data_class(EXPERTS_ACTIVE).footprint_bytes


def test_recurrent_state_is_read_and_written_in_full_every_step():
    for context in (2048, 262144):
        s = decode_step(ZOO["Jamba-v0.1"], context, 4)
        st = s.data_class(RECURRENT_STATE)
        assert st.bytes_read == st.bytes_written == st.footprint_bytes == s.state_footprint_bytes > 0
    assert decode_step(ZOO["Jamba-v0.1"], 2048, 4, INT2_KIVI).data_class(RECURRENT_STATE) == st  # never compressed


def test_latent_cache_is_quantized_and_sparse_read():
    bf16 = decode_step(ZOO["DeepSeek-V3"], 65536, 1).data_class(KV_LATENT)
    kivi = decode_step(ZOO["DeepSeek-V3"], 65536, 1, INT2_KIVI, QuestSparsity(1024)).data_class(KV_LATENT)
    assert kivi.footprint_bytes < bf16.footprint_bytes / 4 and kivi.bytes_read < kivi.footprint_bytes / 4
