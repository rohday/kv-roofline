"""Page reuse: the read-set cache bound of `kvroofline.analysis.three_tier_forms` and the measured overlap in `data/measurements`."""

import csv
from dataclasses import replace
from pathlib import Path

import pytest

from kvroofline.analysis import three_tier_forms as tf
from kvroofline.cost.hbm import BASELINE_HBM
from kvroofline.memory import three_tier as tt
from kvroofline.memory.hardware import BASELINE
from kvroofline.workload import BF16, INT4, QuestSparsity, decode_step
from kvroofline.workload.model_zoo import ZOO

ROOT = Path(__file__).resolve().parents[1]
GIB = 2**30
MODEL, CONTEXT, BATCH, BUDGET = "Llama-3-8B", 32768, 16, 2048  # the workload of F4


def peak(tier: tt.Tier) -> tt.Tier:
    """The tier at its peak bandwidth, as the closed forms state it."""
    return replace(tier, row_miss_k0=0.0, latency_s=0.0, outstanding=float("inf"), access_bytes=0.0)


def case(name=MODEL, context=CONTEXT, batch=BATCH, kv_format=BF16, budget=BUDGET, tech="sram-3d"):
    model, sparsity = ZOO[name], QuestSparsity(budget)
    reads = tf.quest_reads(model, context, batch, kv_format, sparsity)
    t = tf.traffic(model, context, batch, kv_format, sparsity)
    main, tier0 = peak(tt.main_tier(BASELINE_HBM)), peak(tt.on_chip_tier(tech, capacity=GIB))
    q = tier0.read_bandwidth / main.read_bandwidth
    return model, decode_step(model, context, batch, kv_format, sparsity, 2.0, None, 1024, 16), reads, t, main, q


def bound(reads, t, q, cap, o):
    return tf.read_set_cache_bound(reads, o, cap, q, t.rho_kv, t.rho_rec)


# --- the split of the KV reads ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["Llama-3-8B", "gpt-oss-120b", "Gemma-3-27B", "DeepSeek-V3", "Qwen3-Next-80B-A3B"])
def test_reads_split_adds_up_to_the_kv_reads(name):
    for fmt, sparsity in ((BF16, QuestSparsity(2048)), (INT4, QuestSparsity(1024)), (BF16, None)):
        reads = tf.quest_reads(ZOO[name], 65536, 16, fmt, sparsity)
        assert reads.total == pytest.approx(tf.traffic(ZOO[name], 65536, 16, fmt, sparsity).kv_read, rel=1e-12)


def test_reads_split_of_llama_3_8b():
    _, _, reads, t, _, _ = case()
    assert reads.window == 0.0
    assert reads.dense / GIB == pytest.approx(4.0)  # 2 of 32 layers, 64 GiB of KV
    assert reads.metadata / reads.selected == pytest.approx(32768 / 16 / 2048)  # 1 / page size against budget / context
    assert reads.total / GIB == pytest.approx(11.5)
    assert t.kv_read == pytest.approx(reads.total)


# --- the bound -------------------------------------------------------------------------------------------------------


def test_zero_capacity_gives_no_gain():
    _, _, reads, t, _, q = case()
    for o in (0.0, 0.7, 1.0):
        b = bound(reads, t, q, 0.0, o)
        assert b.share == 0.0 and b.gain == 1.0


def test_full_footprint_with_full_overlap_is_the_hot_kv_evaluation():
    for name, context, batch, fmt, budget in (("Llama-3-8B", 32768, 16, BF16, 2048), ("Llama-3-8B", 131072, 4, INT4, 1024), ("Qwen3-30B-A3B", 65536, 16, BF16, 2048)):
        model, step, reads, t, main, q = case(name, context, batch, fmt, budget)
        tier0 = peak(tt.on_chip_tier("sram-3d", capacity=2 * step.kv_footprint_bytes))
        t_none = tt.evaluate_three_tier(step, tt.Design("none", main, BASELINE.peak_flops, None), tt.BASELINE, moe=model.moe, writes=False).t_summed
        t_hot = tt.evaluate_three_tier(step, tt.Design("hot", main, BASELINE.peak_flops, tier0), tt.HOT_KV, moe=model.moe, writes=False).t_summed
        b = tf.read_set_cache_bound(reads, 1.0, tier0.capacity, tier0.read_bandwidth / main.read_bandwidth, t.rho_kv, t.rho_rec)
        assert b.share == pytest.approx(1.0)
        assert b.gain == pytest.approx(t_none / t_hot, abs=1e-4)


def test_gain_is_monotone_in_capacity_and_overlap():
    _, _, reads, t, _, q = case()
    caps = [GIB * 2 ** (i / 4) / 16 for i in range(0, 41)]  # 64 MiB to 16 GiB
    for o in (0.0, 0.3, 0.7, 1.0):
        gains = [bound(reads, t, q, c, o).gain for c in caps]
        assert all(b >= a for a, b in zip(gains, gains[1:]))
    for c in caps:
        gains = [bound(reads, t, q, c, o).gain for o in (0.0, 0.25, 0.5, 0.75, 1.0)]
        assert all(b >= a for a, b in zip(gains, gains[1:]))


def test_share_never_exceeds_the_capacity_bound():
    _, _, reads, t, _, q = case()
    for c in [GIB * 2 ** (i / 4) / 16 for i in range(0, 41)]:
        for o in (0.0, 0.7, 1.0):
            assert bound(reads, t, q, c, o).share <= min(1.0, c / reads.total) + 1e-12


def test_four_gib_case_is_the_capacity_bound_and_does_not_depend_on_overlap():
    _, _, reads, t, _, q = case()
    expected = tf.hot_kv_gain(4 * GIB / reads.total, t.rho_kv, t.rho_rec, q)
    for o in (0.0, 0.7, 1.0):
        b = bound(reads, t, q, 4 * GIB, o)
        assert b.share == pytest.approx(4 * GIB / reads.total)  # Cap / K
        assert b.gain == pytest.approx(expected)
        assert b.hits.selected == 0.0 and b.hits.dense == pytest.approx(4 * GIB)  # the tier holds the dense layers only
    assert bound(reads, t, q, 4 * GIB, 0.0).gain == bound(reads, t, q, 4 * GIB, 1.0).gain


def test_overlap_matters_only_above_the_dense_layers_and_the_metadata():
    _, _, reads, t, _, q = case()
    fixed = reads.dense + reads.metadata
    assert bound(reads, t, q, fixed, 1.0).gain == bound(reads, t, q, fixed, 0.0).gain
    assert bound(reads, t, q, fixed + GIB, 0.7).gain > bound(reads, t, q, fixed + GIB, 0.0).gain
    assert bound(reads, t, q, 2 * reads.total, 0.7).share == pytest.approx((fixed + 0.7 * reads.selected) / reads.total)


def test_llama_3_8b_32k_batch_16_with_4_gib_of_3d_sram_gains_1_079():
    _, _, reads, t, _, q = case()
    assert q == pytest.approx(1.9346, abs=1e-4)
    assert bound(reads, t, q, 4 * GIB, 0.7).gain == pytest.approx(1.079, abs=5e-4)


def test_overlap_for_gain_inverts_the_bound():
    _, _, reads, t, _, q = case()
    cap = 16 * GIB
    assert tf.read_set_cache_overlap_for_gain(1.10, reads, cap, q, t.rho_kv, t.rho_rec) == 0.0  # D + M alone give 1.16
    for g in (1.20, 1.25):
        o = tf.read_set_cache_overlap_for_gain(g, reads, cap, q, t.rho_kv, t.rho_rec)
        assert 0.0 < o < 1.0
        assert bound(reads, t, q, cap, o).gain == pytest.approx(g)
        assert bound(reads, t, q, cap, o - 0.01).gain < g
    assert tf.read_set_cache_overlap_for_gain(1.02, reads, 4 * GIB, q, t.rho_kv, t.rho_rec) == 0.0  # the dense layers are enough
    assert tf.read_set_cache_overlap_for_gain(1.20, reads, 4 * GIB, q, t.rho_kv, t.rho_rec) is None  # the capacity is below h(g) K
    assert tf.read_set_cache_overlap_for_gain(1.30, reads, 64 * GIB, q, t.rho_kv, t.rho_rec) is None  # above the ceiling of the tier


# --- the measured data -----------------------------------------------------------------------------------------------


def read_rows(name):
    with (ROOT / "data" / "measurements" / name).open(newline="") as f:
        return list(csv.DictReader(f))


def test_page_overlap_csv():
    rows = read_rows("page_overlap.csv")
    assert len(rows) == 2 * 2 * 3 * 2 * 3  # models, contexts, budgets, views, n
    for r in rows:
        assert 0.0 < float(r["ci_low"]) <= float(r["mean_o"]) <= float(r["ci_high"]) < 1.0
        assert float(r["head_p10"]) <= float(r["head_p50"]) <= float(r["head_p90"])
        assert float(r["layer_median_min"]) <= float(r["layer_median_max"])
        assert r["flags"].startswith("layers_0_1_excluded")
    headline = [r for r in rows if r["headline"] == "True"]
    assert len(headline) == 8 and {r["budget"] for r in headline} == {"2048"} and {r["n"] for r in headline} == {"1"}
    assert all(0.64 <= float(r["mean_o"]) <= 0.79 for r in headline)
    by_n = {n: sum(float(r["mean_o"]) for r in rows if r["n"] == str(n)) for n in (1, 2, 4)}
    assert by_n[1] < by_n[2] < by_n[4]  # a union of more earlier selections contains more of the current one


def test_attention_concentration_csv():
    rows = read_rows("attention_concentration.csv")
    assert len(rows) == 4
    for r in rows:
        assert 0.0 < float(r["missed_token_1k_median_pct"]) < 5.0
        assert float(r["missed_token_2k_median_pct"]) <= float(r["missed_token_1k_median_pct"])
        assert float(r["missed_page_1k_median_pct"]) >= float(r["missed_token_1k_median_pct"])  # pages of 16 tokens are a coarser selection
        assert 0.0 <= float(r["share_alpha_ge_1_61"]) <= float(r["share_alpha_ge_1_43"]) <= 1.0
