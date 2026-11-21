"""Phase 3 step 2: granularity and lifetime in the per-class record, the requirements and the endurance and
retention fit (Phase 3 plan, Sections 2.2, 4 items 1-2, 5.5 and 8 check 3)."""

import dataclasses
import math
from pathlib import Path

import pytest

from kvroofline.memory.requirements import (
    HOLDS,
    REFRESH,
    REWRITE,
    fit,
    kv_min_context,
    requirements,
    step_rate,
)
from kvroofline.memory.requirements_report import render
from kvroofline.memory.technologies import BY_KEY, YEAR_S
from kvroofline.workload import BF16, INT2_KIVI, KV_FORMATS, LLAMA3_8B, QuestSparsity, decode_step
from kvroofline.workload.analytical_decode import (
    EXPERTS_ACTIVE,
    EXPERTS_INACTIVE,
    KV_GLOBAL,
    KV_LATENT,
    KV_WINDOW,
    RECURRENT_STATE,
    WEIGHTS,
)
from kvroofline.workload.model_zoo import PHASE2_MODELS, ZOO
from kvroofline.workload.speculative import SpeculativeDecoding

ROOT = Path(__file__).resolve().parents[1]
Y5 = 5 * YEAR_S


def by_name(reqs):
    return {r.name: r for r in reqs}


# Granularity and lifetime (plan, Section 4, item 1)


def test_kv_granularity_follows_the_layout():
    """Dense reads: a page of all KV heads of a layer per key or value block (or the whole layer cache unpaged);
    Quest: a page of one head."""
    block = 8 * 128 * 2  # Llama-3-8B: 8 KV heads x 128 x BF16, one token of one layer, keys or values
    assert decode_step(LLAMA3_8B, 8192, 4).data_class(KV_GLOBAL).granularity_bytes == 8192 * block
    assert decode_step(LLAMA3_8B, 8192, 4, page_tokens=16).data_class(KV_GLOBAL).granularity_bytes == 16 * block
    assert decode_step(LLAMA3_8B, 8, 4, page_tokens=16).data_class(KV_GLOBAL).granularity_bytes == 8 * block
    # Quest selects pages per head: 16 tokens of one head of 2-bit KIVI at 2 + 32/32 bits per element
    quest = decode_step(LLAMA3_8B, 8192, 4, INT2_KIVI, QuestSparsity(1024), page_tokens=64)
    assert quest.data_class(KV_GLOBAL).granularity_bytes == 16 * 128 * 3 / 8
    latent = (512 + 64) * 2
    assert decode_step(ZOO["DeepSeek-V3"], 8192, 4, page_tokens=64).data_class(KV_LATENT).granularity_bytes == 64 * latent
    assert decode_step(ZOO["DeepSeek-V3"], 8192, 4, BF16, QuestSparsity(1024)).data_class(KV_LATENT).granularity_bytes == 16 * latent
    # the window holds at most C_w tokens
    w = decode_step(ZOO["gpt-oss-120b"], 65536, 1).data_class(KV_WINDOW)
    g = next(x for x in ZOO["gpt-oss-120b"].layer_groups if x.window is not None)
    assert w.granularity_bytes == g.window * g.n_kv_heads * g.head_dim * 2


def test_other_granularities():
    m = ZOO["Qwen3-Next-80B-A3B"]
    s = decode_step(m, 8192, 4)
    rec = next(g for g in m.layer_groups if not g.caches_tokens)
    assert s.data_class(RECURRENT_STATE).granularity_bytes == rec.state_elems * rec.state_bytes_per_elem
    assert s.data_class(WEIGHTS).granularity_bytes == m.d_model**2 * 2
    assert s.data_class(EXPERTS_ACTIVE).granularity_bytes == pytest.approx(m.moe.expert_params * 2 / (3 * m.n_layers))
    assert s.data_class(EXPERTS_INACTIVE).granularity_bytes == s.data_class(EXPERTS_ACTIVE).granularity_bytes
    # a Quest page of one head is far smaller than a weight matrix
    sparse = decode_step(m, 8192, 4, BF16, QuestSparsity(1024))
    assert sparse.data_class(KV_GLOBAL).granularity_bytes < 1e-3 * sparse.data_class(WEIGHTS).granularity_bytes


def test_lifetimes():
    s = decode_step(ZOO["gpt-oss-120b"], 65536, 2, output_tokens=1024)
    assert math.isinf(s.data_class(WEIGHTS).lifetime_steps) and math.isinf(s.data_class(EXPERTS_INACTIVE).lifetime_steps)
    assert s.data_class(KV_GLOBAL).lifetime_steps == 1024
    assert s.data_class(KV_WINDOW).lifetime_steps == 128  # the window
    assert decode_step(ZOO["gpt-oss-120b"], 65536, 2, output_tokens=64).data_class(KV_WINDOW).lifetime_steps == 64
    assert decode_step(ZOO["gpt-oss-120b"], 65536, 2).data_class(KV_GLOBAL).lifetime_steps is None
    assert decode_step(ZOO["Jamba-v0.1"], 4096, 2, output_tokens=256).data_class(RECURRENT_STATE).lifetime_steps == 1
    spec = SpeculativeDecoding(n_draft=3, acceptance=1.0)  # four tokens accepted per step
    assert decode_step(LLAMA3_8B, 4096, 2, speculative=spec, output_tokens=1024).data_class(KV_GLOBAL).lifetime_steps == 256


@pytest.mark.parametrize("name", PHASE2_MODELS)
def test_output_length_and_page_change_nothing_else(name):
    """Regression: the new inputs only fill the two new fields of the record."""
    m = ZOO[name]
    for fmt in (BF16, INT2_KIVI):
        base = decode_step(m, 32768, 8, fmt)
        new = decode_step(m, 32768, 8, fmt, output_tokens=4096, page_tokens=16)
        strip = lambda s: dataclasses.replace(s, data_classes=tuple(dataclasses.replace(r, granularity_bytes=None, lifetime_steps=None) for r in s.data_classes))
        assert strip(base) == strip(new)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        decode_step(LLAMA3_8B, 4096, 1, output_tokens=0)
    with pytest.raises(ValueError):
        decode_step(LLAMA3_8B, 4096, 1, page_tokens=0)
    s = decode_step(LLAMA3_8B, 4096, 1)
    with pytest.raises(ValueError):
        requirements(s, 0)
    with pytest.raises(ValueError):
        requirements(s, 50, 0)


# Requirements (plan, Section 2.2; Section 8, check 3)


@pytest.mark.parametrize("name", PHASE2_MODELS)
def test_requirements_sum_to_the_step_totals(name):
    m = ZOO[name]
    spec = SpeculativeDecoding(n_draft=2, acceptance=0.7)
    for fmt in KV_FORMATS.values():
        for kwargs in ({}, {"sparsity": QuestSparsity(1024)}, {"speculative": spec}):
            s = decode_step(m, 32768, 8, fmt, output_tokens=1024, **kwargs)
            rate = step_rate(s, 20)
            reqs = requirements(s, 20)
            assert sum(r.read_bandwidth for r in reqs) == pytest.approx(s.hbm_bytes * rate - s.state_footprint_bytes * rate, rel=1e-12)
            assert sum(r.capacity_bytes for r in reqs) == pytest.approx(
                s.weight_capacity_bytes + s.kv_footprint_bytes + s.state_footprint_bytes, rel=1e-12
            )
            assert sum(r.write_bandwidth for r in reqs) == pytest.approx(sum(c.bytes_written for c in s.data_classes) * rate)


def test_step_rate_divides_by_accepted_tokens():
    assert step_rate(decode_step(LLAMA3_8B, 4096, 4), 50) == 50
    spec = SpeculativeDecoding(n_draft=3, acceptance=1.0)
    assert step_rate(decode_step(LLAMA3_8B, 4096, 4, speculative=spec), 50) == pytest.approx(12.5)


def test_writes_per_cell_closed_forms():
    """Plan, Section 5.1: Y T/(tau C) for dense BF16 KV, Y T/(tau C_w) for windowed KV, Y T/tau for recurrent state."""
    for context in (1024, 32768, 131072):
        for model, kv in (("Llama-3-8B", KV_GLOBAL), ("DeepSeek-V3", KV_LATENT)):
            r = by_name(requirements(decode_step(ZOO[model], context, 3, output_tokens=512), 50))[kv]
            assert r.writes_per_cell == pytest.approx(Y5 * 50 / context, rel=1e-12)
    r = by_name(requirements(decode_step(ZOO["gpt-oss-120b"], 65536, 1), 20))[KV_WINDOW]
    assert r.writes_per_cell == pytest.approx(Y5 * 20 / 128, rel=1e-12)
    spec = SpeculativeDecoding(n_draft=1, acceptance=1.0)
    r = by_name(requirements(decode_step(ZOO["Jamba-v0.1"], 8192, 2, speculative=spec), 50, 7))[RECURRENT_STATE]
    assert r.writes_per_cell == pytest.approx(7 * YEAR_S * 50 / 2, rel=1e-12)


def test_retention_requirement():
    s = decode_step(ZOO["gpt-oss-120b"], 8192, 2, output_tokens=2048)
    r = by_name(requirements(s, 20))
    assert r[KV_GLOBAL].retention_s == pytest.approx(2048 / 20)
    assert r[KV_WINDOW].retention_s == pytest.approx(128 / 20)
    assert r[WEIGHTS].retention_s == Y5  # the deployment, capped at the device lifetime
    assert by_name(requirements(decode_step(LLAMA3_8B, 8192, 2), 20))[KV_GLOBAL].retention_s is None
    assert by_name(requirements(decode_step(ZOO["Jamba-v0.1"], 8192, 2), 50))[RECURRENT_STATE].retention_s == 0.02


def test_weights_have_no_decode_writes():
    r = by_name(requirements(decode_step(ZOO["Mixtral-8x7B"], 8192, 2), 50))
    assert r[WEIGHTS].writes_per_cell == r[EXPERTS_ACTIVE].writes_per_cell == r[EXPERTS_INACTIVE].writes_per_cell == 0


# Fit (plan, Section 5.5)


def kv_req(context=4096, speed=50, output=1024):
    return by_name(requirements(decode_step(LLAMA3_8B, context, 1, output_tokens=output), speed))[KV_GLOBAL]


def test_fit_outcomes():
    req = kv_req()
    sram = fit(BY_KEY["sram"], req)
    assert sram.retention == HOLDS and math.isinf(sram.endurance_margin) and sram.survives
    hbm = fit(BY_KEY["hbm3"], req)
    assert hbm.retention == REFRESH and hbm.refresh_writes_per_cell == 0 and hbm.survives
    stt = fit(BY_KEY["stt-mram"], req)
    assert stt.retention == HOLDS and stt.endurance_margin == pytest.approx(1e6 / req.writes_per_cell)
    weights = by_name(requirements(decode_step(LLAMA3_8B, 4096, 1), 50))[WEIGHTS]
    ssd = fit(BY_KEY["ssd"], weights)
    retention = BY_KEY["ssd"].retention_s.nominal
    assert ssd.retention == REWRITE and ssd.refresh_writes_per_cell == pytest.approx(Y5 / retention)
    assert ssd.endurance_margin == pytest.approx(BY_KEY["ssd"].endurance_cycles.nominal * retention / Y5)


def test_min_context_is_where_the_endurance_margin_is_one():
    for key in ("stt-mram", "pcm", "hbf"):
        e = BY_KEY[key].endurance_cycles.nominal
        c = kv_min_context(e, 50)
        req = kv_req(context=round(c))
        assert fit(BY_KEY[key], req).endurance_margin == pytest.approx(1.0, rel=1e-3)
        assert fit(BY_KEY[key], kv_req(context=round(2 * c))).survives
        assert not fit(BY_KEY[key], kv_req(context=round(c / 2))).survives


def test_recurrent_state_excludes_limited_endurance():
    req = by_name(requirements(decode_step(ZOO["Jamba-v0.1"], 8192, 2), 50))[RECURRENT_STATE]
    survive = {k for k, t in BY_KEY.items() if fit(t, req).survives}
    assert survive == {"sram", "sram-3d", "edram-si", "edram-os", "sot-mram", "hbm3", "hbm3e", "hbm4", "lpddr5x", "cxl-ddr5"}


def test_document_is_current():
    """Regenerate with: python scripts/requirements/report.py"""
    doc = (ROOT / "docs" / "phase3-requirements.md").read_text(encoding="utf-8")
    assert doc == render()
