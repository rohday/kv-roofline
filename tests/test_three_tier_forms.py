"""Phase 3 step 5: closed forms of the three-tier model (Phase 3 plan, Section 5) and their verification (Section 8)."""

import math
from dataclasses import replace
from pathlib import Path

import pytest

from kvroofline.analysis import three_tier_forms as tf
from kvroofline.analysis.general_ceilings import sram_gain_ceiling
from kvroofline.analysis.general import general_ratios
from kvroofline.analysis.phase3 import render
from kvroofline.cost.energy import GiB
from kvroofline.cost.hbm import BASELINE_HBM
from kvroofline.dse import verify_phase3
from kvroofline.memory import three_tier as tt
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.technologies import YEAR_S
from kvroofline.workload import BF16, INT4, QuestSparsity, decode_step
from kvroofline.workload.model_zoo import ZOO

ROOT = Path(__file__).resolve().parents[1]


def test_traffic_matches_the_decode_step():
    for name in ("Llama-3-8B", "gpt-oss-120b", "DeepSeek-V3", "Qwen3-Next-80B-A3B", "Gemma-3-27B"):
        for fmt, sp in ((BF16, None), (INT4, QuestSparsity(2048))):
            step = decode_step(ZOO[name], 65536, 16, fmt, sp)
            t = tf.traffic(ZOO[name], 65536, 16, fmt, sp)
            assert t.weights_read == pytest.approx(step.weight_bytes, rel=1e-12)
            assert t.kv_read == pytest.approx(step.kv_traffic_bytes, rel=1e-12)
            assert t.kv_stored == pytest.approx(step.kv_footprint_bytes, rel=1e-12)
            assert 2 * t.state == pytest.approx(step.state_traffic_bytes, rel=1e-12)
            assert t.flops == pytest.approx(step.flops, rel=1e-12)


def test_writes_per_cell():
    assert tf.kv_writes_per_cell(4096, 50, 5) == pytest.approx(5 * YEAR_S * 50 / 4096)
    assert tf.state_writes_per_cell(50, 5) == pytest.approx(5 * YEAR_S * 50)
    assert tf.kv_writes_per_cell(4096, 50, 5) == pytest.approx(1.93e6, rel=0.01)  # the step-2 number


def test_on_chip_ceiling_is_the_phase2_sram_ceiling_for_equal_q():
    r = general_ratios(ZOO["Llama-3-8B"], 4096, 16)
    q = 5.5e12 / BASELINE.hbm_bandwidth
    x, x0 = GiB / r.weight_read, BASELINE.sram_capacity / r.weight_read
    assert tf.on_chip_gain_ceiling(x, q, x0, q) == pytest.approx(sram_gain_ceiling(r, GiB, BASELINE.sram_capacity, q))


def test_inverse_forms():
    for g in (1.05, 1.2, 1.5):
        x = tf.on_chip_x_for_gain(g, 2.0, 0.002, 1.6, 0.03)
        assert tf.on_chip_gain_ceiling(x, 2.0, 0.002, 1.6, 0.03) == pytest.approx(g)
        h = tf.hot_kv_share_for_gain(g, 5.0, 0.1, 2.0)
        assert tf.hot_kv_gain(h, 5.0, 0.1, 2.0) == pytest.approx(g)
    assert tf.on_chip_x_for_gain(2.0, 1.9, 0.0, 1.6) is None  # no size reaches g >= q
    assert tf.hot_kv_share_for_gain(1.2, 5.0, 0.0, 0.9) is None  # a slower tier never helps
    assert tf.hot_kv_share_for_gain(3.0, 5.0, 0.0, 2.0) is None  # above the ceiling (1 + rho) / (1 + rho / q)


def test_capacity_tier_forms():
    m1, k2, bw1 = 3e9, 1e9, 3e12
    assert tf.capacity_bandwidth_prefetch(m1, k2, bw1) == pytest.approx(1e12)
    # the serial budget approaches BW_1 as the budget vanishes, and the slowdown it gives is the budget
    assert tf.capacity_bandwidth_budget(m1, k2, bw1, 1e-12) == pytest.approx(bw1)
    bw2 = tf.capacity_bandwidth_budget(m1, k2, bw1, 0.1)
    assert tf.serial_slowdown(m1, k2, bw1, bw2) == pytest.approx(0.1)
    bw2 = tf.capacity_bandwidth_prefetch_budget(m1, k2, bw1, 0.1)
    assert max(m1 / bw1, k2 / bw2) == pytest.approx(1.1 * (m1 + k2) / bw1)
    assert tf.capacity_bandwidth_prefetch(m1, 0.0, bw1) == tf.capacity_bandwidth_budget(m1, 0.0, bw1, 0.1) == 0.0


def test_capacity_wall_grows_with_the_capacity_tier():
    m = ZOO["Llama-3-8B"]
    c2 = tf.capacity_wall(m, 16, 192e9)
    c2_new = tf.capacity_wall(m, 16, 192e9 + tt.capacity_tier("lpddr5x", 4).capacity)
    assert c2 < c2_new
    t = tf.traffic(m, c2_new * 0.999, 16)
    assert t.capacity_bytes <= 192e9 + 64e9


def test_request_bytes_for_share_matches_the_tier():
    tier = tt.main_tier(BASELINE_HBM)
    for s in (0.5, 0.9):
        g = tf.request_bytes_for_share(s, tier.row_miss_k0, tier.stripe_bytes, tier.read_bandwidth, tier.latency_s,
                                       tier.outstanding, tier.access_bytes)
        assert tier.effective_bandwidth(tier.read_bandwidth, g) >= s * tier.read_bandwidth * (1 - 1e-9)
        assert tier.effective_bandwidth(tier.read_bandwidth, 0.99 * g) < s * tier.read_bandwidth
    # 90 % of the five HBM3 stacks of the baseline: 9 k0 stripes (docs/phase3-ramulator.md)
    g = tf.request_bytes_for_share(0.9, tier.row_miss_k0, tier.stripe_bytes, tier.read_bandwidth, tier.latency_s,
                                   tier.outstanding, tier.access_bytes)
    assert g == pytest.approx(math.ceil(9 * tier.row_miss_k0 * tier.stripe_bytes / 32 - 1e-9) * 32)
    flash = tt.capacity_tier("hbf", 1)
    assert tf.request_bytes_for_share(0.5, 0, 0, flash.read_bandwidth, flash.latency_s, flash.outstanding, 4096) == 4096
    assert tf.request_bytes_for_share(1.0, 0, 0, 1, 0, 1) is None


def test_refresh_condition():
    assert tf.longest_output_without_refresh(100.0, 50.0) == 5000.0
    assert tf.refresh_skipped(100, 0.02, 2.0) and not tf.refresh_skipped(101, 0.02, 2.0)
    assert not tf.refresh_skipped(None, 0.02, 2.0)


def test_closed_forms_reproduce_the_model_on_a_workload():
    """One worked case of each placement (the full grid is `python -m kvroofline.dse.verify_phase3`)."""
    m = ZOO["gpt-oss-120b"]
    step = decode_step(m, 262144, 16)
    t = tf.traffic(m, 262144, 16)
    t0 = verify_phase3.ideal(tt.on_chip_tier("sram-3d", capacity=GiB))
    t1 = verify_phase3.ideal(tt.main_tier(BASELINE_HBM))
    t2 = verify_phase3.ideal(tt.capacity_tier("lpddr5x", 4))
    d = tt.Design("d", t1, BASELINE.peak_flops, t0, t2, n_chips=2)
    for pl in tt.PLACEMENTS:
        r = tt.evaluate_three_tier(step, d, pl, moe=m.moe, writes=False)
        f = verify_phase3.form_times(t, pl, t0, t1, t2, 2)
        assert [u.time for u in r.tiers] == pytest.approx(list(f), rel=1e-12, abs=1e-18)


def test_verification_passes():
    """The verification script on two models (one dense, one MoE with windows); all checks pass."""
    assert verify_phase3.main(["--models", "Llama-3-8B", "gpt-oss-120b", "--check"]) == 0


def test_document_is_current():
    """Regenerate with: python scripts/closed_forms/report.py"""
    assert (ROOT / "docs" / "phase3-closed-forms.md").read_text(encoding="utf-8") == render()
