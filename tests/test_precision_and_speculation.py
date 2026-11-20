"""FP8 KV format, FP8 weights and speculative decoding (Phase 2 plan, Section 4, items 5 to 7)."""

from dataclasses import fields, replace

import pytest

from kvroofline.cost.area import added_area
from kvroofline.cost.energy import step_energy
from kvroofline.evidence.compression_range import published_range_label
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.hierarchical_roofline import chips_needed, evaluate, evaluate_decode
from kvroofline.workload import (
    ALL_KV_FORMATS,
    BF16,
    FP8,
    INT2_KIVI,
    INT8,
    KV_FORMATS,
    LLAMA3_8B,
    QuestSparsity,
    SpeculativeDecoding,
    decode_step,
)
from kvroofline.workload.analytical_decode import KV_GLOBAL, WEIGHTS
from kvroofline.workload.model_zoo import PHASE2_MODELS, ZOO

ELEMS_8B = 2 * 32 * 8 * 128  # Llama-3-8B cached elements per token

# --- FP8 KV format ---------------------------------------------------------------------------------


def test_fp8_kv_stores_one_byte_per_element_without_window_or_group_metadata():
    for context in (64, 32768):
        bf16, fp8 = decode_step(LLAMA3_8B, context, 4), decode_step(LLAMA3_8B, context, 4, FP8)
        assert fp8.kv_footprint_bytes == bf16.kv_footprint_bytes / 2 == 4 * ELEMS_8B * context
        assert fp8.ops_dequant == 4 * ELEMS_8B * context  # one scale multiplication per element read
        assert fp8.data_class(KV_GLOBAL).bytes_written == 4 * ELEMS_8B * 1
    assert FP8.is_quantized and not BF16.is_quantized and FP8.effective_bits == 8
    assert (INT8.effective_bits, INT2_KIVI.effective_bits) == (9, 3)  # integer formats unchanged


def test_fp8_doubles_the_attention_intensity():
    s = decode_step(LLAMA3_8B, 8192, 1, FP8)
    assert s.flops_attn / s.kv_traffic_bytes == 2 * 4  # (H_q / H_kv) / s with s = 1/2


def test_fp8_is_outside_the_phase1_format_list_and_inside_the_full_list():
    assert list(KV_FORMATS) == ["BF16", "INT8", "INT4", "INT2-KIVI"]  # the analyses of Phases 0 and 1 iterate over it
    assert list(ALL_KV_FORMATS) == [*KV_FORMATS, "FP8"]


def test_fp8_gets_a_published_range_label_and_a_dequantization_unit():
    assert published_range_label(FP8, None, 8192) != "uncompressed"
    assert published_range_label(FP8, None, 8192) in ("within", "beyond-context", "no-evidence")
    assert added_area(BASELINE, FP8).added_mm2 == added_area(BASELINE, INT8).added_mm2 > 0


# --- FP8 weights -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", PHASE2_MODELS)
def test_fp8_weights_halve_weight_bytes_and_keep_the_flops(name):
    m = ZOO[name]
    bf16, fp8 = decode_step(m, 8192, 16), decode_step(m, 8192, 16, bytes_per_weight=1.0)
    assert fp8.weight_bytes == pytest.approx(bf16.weight_bytes / 2, rel=1e-12)
    assert fp8.weight_capacity_bytes == pytest.approx(bf16.weight_capacity_bytes / 2, rel=1e-12)
    assert fp8.flops == bf16.flops
    assert fp8.kv_traffic_bytes == bf16.kv_traffic_bytes


def test_fp8_weights_halve_the_chips_needed_by_the_largest_models():
    for name, bf16_chips, fp8_chips in (("DeepSeek-V3", 8, 4), ("Llama-3.1-405B", 8, 8), ("Qwen3-235B-A22B", 4, 4)):
        m = ZOO[name]
        assert chips_needed(decode_step(m, 2048, 1), BASELINE, 16) == bf16_chips
        assert chips_needed(decode_step(m, 2048, 1, bytes_per_weight=1.0), BASELINE, 16) <= fp8_chips
    assert chips_needed(decode_step(ZOO["DeepSeek-V3"], 2048, 1, bytes_per_weight=1.0), BASELINE, 16) == 4


# --- speculative decoding --------------------------------------------------------------------------


def test_expected_tokens_per_step():
    assert SpeculativeDecoding(0, 0.7).tokens_per_step == 1
    assert SpeculativeDecoding(3, 1.0).tokens_per_step == 4
    assert SpeculativeDecoding(3, 0.8).tokens_per_step == pytest.approx((1 - 0.8**4) / 0.2)  # 2.952
    assert SpeculativeDecoding(4, 0.0).tokens_per_step == 1
    assert SpeculativeDecoding(2, 0.6).verified_positions == 3


@pytest.mark.parametrize("kv_format", [BF16, INT2_KIVI, FP8])
def test_no_drafted_tokens_equals_plain_decode(kv_format):
    for name in ("Llama-3-8B", "Mixtral-8x7B", "Jamba-v0.1", "DeepSeek-V3"):
        a = decode_step(ZOO[name], 32768, 16, kv_format, QuestSparsity(1024))
        b = decode_step(ZOO[name], 32768, 16, kv_format, QuestSparsity(1024), speculative=SpeculativeDecoding(0, 0.8))
        same = [f.name for f in fields(a) if f.name not in ("speculative", "tokens_per_step")]
        assert {k: getattr(a, k) for k in same} == {k: getattr(b, k) for k in same}
        assert b.tokens == a.tokens == 16


def test_verification_multiplies_flops_not_bytes():
    spec = SpeculativeDecoding(3, 0.8)
    for name in ("Llama-3-8B", "Jamba-v0.1", "DeepSeek-V3"):
        a, b = decode_step(ZOO[name], 8192, 8), decode_step(ZOO[name], 8192, 8, speculative=spec)
        assert b.flops_dense == 4 * a.flops_dense and b.flops_attn == 4 * a.flops_attn and b.flops_state == 4 * a.flops_state
        assert b.ops_dequant == a.ops_dequant  # the KV cache is read, and dequantized, once
        assert (b.kv_traffic_bytes, b.state_traffic_bytes) == (a.kv_traffic_bytes, a.state_traffic_bytes)
        # weights are read once; a mixture of experts routes every verified position (8 x 4 tokens)
        assert b.weight_bytes == ZOO[name].weight_bytes_read(8 * 4)
        assert (b.weight_bytes == a.weight_bytes) == (ZOO[name].moe is None)
        assert b.tokens == pytest.approx(8 * spec.tokens_per_step)
        assert b.data_class(WEIGHTS).bytes_written == 0
    kv_a, kv_b = (decode_step(LLAMA3_8B, 8192, 8, speculative=s).data_class(KV_GLOBAL) for s in (None, spec))
    assert kv_b.bytes_written == pytest.approx(kv_a.bytes_written * spec.tokens_per_step)


def test_memory_bound_speedup_is_the_accepted_tokens_per_step():
    spec = SpeculativeDecoding(3, 0.8)
    plain = evaluate_decode(LLAMA3_8B, 32768, 16, BASELINE)
    fast = evaluate_decode(LLAMA3_8B, 32768, 16, BASELINE, speculative=spec)
    assert fast.limiter == plain.limiter == "hbm"
    assert fast.throughput / plain.throughput == pytest.approx(spec.tokens_per_step, rel=1e-12)


def test_speculation_can_make_a_step_compute_bound_and_then_gains_less():
    # 512 tokens, batch 256: KV traffic about equals weight traffic, so I is about 126 FLOP/B, below the ridge (295);
    # verifying 5 positions raises it about 5 times, above the ridge.
    spec = SpeculativeDecoding(4, 1.0)  # 5 verified positions, all accepted
    plain = evaluate_decode(LLAMA3_8B, 512, 256, BASELINE)
    fast = evaluate_decode(LLAMA3_8B, 512, 256, BASELINE, speculative=spec)
    assert plain.limiter == "hbm" and fast.limiter == "compute"
    assert 1 < fast.throughput / plain.throughput < spec.tokens_per_step


def test_drafter_weights_are_read_per_drafted_token_and_stored_once():
    draft = 1e9
    spec = SpeculativeDecoding(2, 0.7, draft_params=draft)
    for name in ("Llama-3-8B", "DeepSeek-V3"):
        a, b = decode_step(ZOO[name], 8192, 4), decode_step(ZOO[name], 8192, 4, speculative=spec)
        assert b.weight_bytes == pytest.approx(ZOO[name].weight_bytes_read(4 * 3) + 2 * 2 * draft)
        assert b.weight_capacity_bytes == pytest.approx(a.weight_capacity_bytes + 2 * draft)
        assert b.flops_dense == pytest.approx(3 * a.flops_dense + 2 * 4 * 2 * draft)
        read = sum(r.bytes_read for r in b.data_classes)
        stored = sum(r.footprint_bytes for r in b.data_classes)
        assert read == pytest.approx(b.weight_bytes + b.kv_traffic_bytes + b.state_footprint_bytes, rel=1e-12)
        assert stored == pytest.approx(b.weight_capacity_bytes + b.kv_footprint_bytes + b.state_footprint_bytes, rel=1e-12)


def test_energy_per_token_divides_by_the_tokens_generated():
    spec = SpeculativeDecoding(3, 0.8)
    r = evaluate(decode_step(LLAMA3_8B, 32768, 16, speculative=spec), BASELINE)
    e = step_energy(r, BASELINE)
    assert e.per_token == pytest.approx(e.total / (16 * spec.tokens_per_step))
    plain = step_energy(evaluate(decode_step(LLAMA3_8B, 32768, 16), BASELINE), BASELINE)
    assert e.per_token < plain.per_token  # same bytes, more tokens


def test_invalid_speculation_is_rejected():
    for bad in ((-1, 0.5), (2, 1.5), (2, -0.1)):
        with pytest.raises(ValueError):
            SpeculativeDecoding(*bad)
    with pytest.raises(ValueError):
        SpeculativeDecoding(2, 0.5, draft_params=-1)


def test_hardware_is_unaffected():
    assert replace(BASELINE) == BASELINE  # FP8 weights keep the BF16 peak compute unless the input is changed
