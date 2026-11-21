"""Phase 3 step 3: the three-tier roofline (Phase 3 plan, Section 4, items 3-7; Section 8, check 2)."""

import math
from dataclasses import replace

import pytest

from kvroofline.cost.energy import GiB, MiB, sram_read_pj_per_bit, step_energy
from kvroofline.cost.hbm import BASELINE_HBM, HBM_GENERATIONS, HBMConfig, hbm_config
from kvroofline.cost.params import NOMINAL, SENSITIVITY_RANGES
from kvroofline.memory import BASELINE as HW
from kvroofline.memory import evaluate
from kvroofline.memory.technologies import BY_KEY
from kvroofline.memory.three_tier import (
    BASELINE,
    COLD_KV,
    EXPERT_OFFLOAD,
    HOT_KV,
    PLACEMENTS,
    QUEUE_DEPTH,
    ROW_LOCALITY,
    Design,
    Tier,
    capacity_tier,
    design_from_hardware,
    evaluate_three_tier,
    main_tier,
    on_chip_tier,
    three_tier_energy,
)
from kvroofline.workload import BF16, INT2_KIVI, KV_FORMATS, LLAMA3_8B, LLAMA3_70B, QuestSparsity, decode_step
from kvroofline.workload.analytical_decode import EXPERTS_ACTIVE, KV_GLOBAL, KV_WINDOW, flat_roofline_time
from kvroofline.workload.attention import AttentionShape
from kvroofline.workload.model_zoo import PHASE2_MODELS, ZOO
from kvroofline.workload.speculative import SpeculativeDecoding

REL = 1e-12


def same(a, b):
    return a == pytest.approx(b, rel=REL, abs=1e-30)


# Limiting case: the two-tier model of Phases 0 to 2 (plan, Section 8, check 2)


@pytest.mark.parametrize("name", PHASE2_MODELS)
def test_reproduces_the_two_tier_model(name):
    """design_from_hardware + BASELINE + writes=False gives the step time, traffic, feasibility and energy of
    `evaluate` and `step_energy` for every model, KV format, sparsity, chip count and parameter variant."""
    m = ZOO[name]
    spec = SpeculativeDecoding(n_draft=2, acceptance=0.7, draft_params=1e8)
    for fmt in (BF16, INT2_KIVI):
        for sparsity in (None, QuestSparsity(1024)):
            for context, batch, chips in ((4096, 1, 1), (32768, 32, 2), (262144, 4, 8)):
                for speculative in (None, spec):
                    hw = replace(HW, n_chips=chips)
                    step = decode_step(m, context, batch, fmt, sparsity, speculative=speculative)
                    a = evaluate(step, hw)
                    d = design_from_hardware(hw)
                    r = evaluate_three_tier(step, d, writes=False)
                    assert same(r.t_summed, a.t_summed) and same(r.t_overlapped, a.t_overlapped)
                    assert same(r.tiers[0].time, a.t_sram) and same(r.tiers[1].time, a.t_hbm) and r.tiers[2].time == 0
                    assert same(r.tiers[0].read_bytes, a.sram_kv_bytes)
                    assert same(r.tiers[1].read_bytes, a.hbm_bytes)
                    assert r.feasible == a.feasible
                    assert same(three_tier_energy(r, d).total, step_energy(a, hw).total)


def test_reproduces_the_two_tier_model_with_attention_shapes():
    """The attention-shape SRAM share of the two-tier model (uniform models with Quest)."""
    shapes = (AttentionShape(4, 0.2, 256, 0.3, 1.0), AttentionShape(0, 0.0, 64, 0.1, 0.5))
    for model in (LLAMA3_8B, LLAMA3_70B):
        for shape in shapes:
            for sram in (HW.sram_capacity, 1 * GiB):
                hw = replace(HW, sram_capacity=sram)
                step = decode_step(model, 131072, 4, INT2_KIVI, QuestSparsity(2048))
                a = evaluate(step, hw, shape)
                d = design_from_hardware(hw)
                r = evaluate_three_tier(step, d, attention=shape, writes=False)
                assert same(r.t_summed, a.t_summed) and same(r.tiers[0].read_bytes, a.sram_kv_bytes)
                assert same(three_tier_energy(r, d).total, step_energy(a, hw).total)


@pytest.mark.parametrize("field,value", [(f, v) for f, (lo, hi) in SENSITIVITY_RANGES.items() for v in (lo, hi)])
def test_energy_matches_for_every_cost_parameter_variant(field, value):
    params = replace(NOMINAL, **{field: value})
    for hbm in (BASELINE_HBM, HBMConfig(HBM_GENERATIONS[2], 6)):
        hw = replace(HW, hbm_bandwidth=hbm.bandwidth, sram_capacity=256 * MiB)
        step = decode_step(LLAMA3_8B, 65536, 16, INT2_KIVI)
        a = evaluate(step, hw)
        d = design_from_hardware(hw, params, hbm)
        r = evaluate_three_tier(step, d, writes=False)
        assert same(three_tier_energy(r, d, params).total, step_energy(a, hw, params, hbm).total)


def test_single_tier_is_the_flat_roofline():
    """A design without tier 0 or tier 2: every class in tier 1 (plan, Section 8, check 2)."""
    for name in ("Llama-3-70B", "Qwen3-Next-80B-A3B", "DeepSeek-V3"):
        step = decode_step(ZOO[name], 16384, 8)
        d = replace(design_from_hardware(HW), on_chip=None)
        r = evaluate_three_tier(step, d, writes=False)
        assert same(r.t_summed, flat_roofline_time(step, HW.peak_flops, HW.hbm_bandwidth))


def test_sram_technology_tier_is_the_two_tier_sram():
    """An on-chip tier of the planar-SRAM technology at the two-tier SRAM's capacity, without ECC, and a main tier of
    the baseline HBM, without ECC and without the latency limit, give the two-tier results (plan, Section 8,
    check 2)."""
    for cap in (HW.sram_capacity, 256 * MiB, 2 * GiB):
        hw = replace(HW, sram_capacity=cap)
        tech = Design(
            "tech",
            replace(main_tier(BASELINE_HBM, ecc=False), latency_s=0.0, row_miss_k0=0.0, write_pj_per_bit=3.9),
            HW.peak_flops,
            on_chip_tier("sram", capacity=cap, ecc=False),
        )
        legacy = design_from_hardware(hw)
        for name in ("Llama-3-8B", "gpt-oss-120b"):
            step = decode_step(ZOO[name], 65536, 4)
            a, b = evaluate_three_tier(step, legacy, writes=False), evaluate_three_tier(step, tech, writes=False)
            assert same(a.t_summed, b.t_summed)
            assert same(three_tier_energy(a, legacy).total, three_tier_energy(b, tech).total)


# Little's law and access size (plan, Section 4, item 5)


def test_infinite_concurrency_gives_the_plateau():
    """With unlimited requests in flight (or no latency) a tier serves at its plateau eta(g) peak; without the
    row-locality efficiency as well, at its peak (plan, Section 8, check 2)."""
    hbm = main_tier(hbm_config(4e12, (HBM_GENERATIONS[2],)))
    step = decode_step(ZOO["gpt-oss-120b"], 65536, 16, BF16, QuestSparsity(1024))  # per-head pages of 2 KiB
    t = [
        evaluate_three_tier(step, Design("d", x, HW.peak_flops), writes=False).tiers[1].time
        for x in (hbm, replace(hbm, outstanding=math.inf), replace(hbm, latency_s=0.0),
                  replace(hbm, outstanding=math.inf, row_miss_k0=0.0))
    ]
    assert t[1] == t[2] <= t[0] and t[3] < t[1]
    peak_only = sum(ld.read for ld in evaluate_three_tier(step, Design("d", hbm, HW.peak_flops), writes=False).loads) / hbm.read_bandwidth
    assert t[3] == pytest.approx(peak_only)


def test_effective_bandwidth_formula():
    """Formula C of docs/phase3-ramulator.md: min(eta(g) P, N g / (L + g/P)), eta(g) = k / (k + k0)."""
    t = main_tier(BASELINE_HBM)
    k0, stripe = ROW_LOCALITY["hbm3"]
    assert t.outstanding == 32 * 5 * QUEUE_DEPTH and t.stripe_bytes == 5 * stripe and t.row_miss_k0 == k0
    p = t.read_bandwidth
    for g in (64, 256, 2048, 2**20):
        k = max(1.0, g / t.stripe_bytes)
        expected = min(k / (k + t.row_miss_k0) * p, t.outstanding * g / (t.latency_s + g / p))
        assert t.effective_bandwidth(p, g) == pytest.approx(expected)
        assert t.effective_bandwidth(p, g, 4) == pytest.approx(4 * expected)
    assert t.effective_bandwidth(p, 2**30) == pytest.approx(p, rel=1e-4)  # very large reads reach the peak
    assert t.efficiency(256) == pytest.approx(1 / (1 + t.row_miss_k0))  # one transaction per channel or fewer
    assert on_chip_tier("sram", capacity=MiB).efficiency(64) == 1.0  # no row buffers on chip


def test_row_miss_constants_match_the_ramulator_fit():
    from kvroofline.memory.ramulator_check import APPLIES_TO, fit, load

    points = load()
    for standard, keys in APPLIES_TO.items():
        k0 = fit(points, standard).k0
        for key in keys:
            assert ROW_LOCALITY[key][0] == pytest.approx(k0, abs=0.005)
            assert ROW_LOCALITY[key][1] == fit(points, standard).stripe_bytes
    assert capacity_tier("cxl-ddr5", 3).stripe_bytes == 3 * ROW_LOCALITY["cxl-ddr5"][1]
    assert capacity_tier("ssd", 1).row_miss_k0 == 0


def test_reads_round_up_to_the_access_size():
    ssd = capacity_tier("ssd", 1)
    assert ssd.bytes_moved(512, 512) == 4096  # a KV row from a 4 KiB flash page
    assert ssd.bytes_moved(8192, 8192) == 8192
    assert ssd.bytes_moved(3 * 6144, 6144) == 3 * 8192
    assert main_tier(BASELINE_HBM).bytes_moved(512, 512) == 512


# Tier builders


def test_on_chip_tier_ecc_and_area():
    t = BY_KEY["stt-mram"]
    e = t.ecc_overhead.nominal
    tier = on_chip_tier("stt-mram", area_mm2=100.0)
    assert tier.capacity == pytest.approx(100 * t.density_mib_per_mm2.nominal * MiB / (1 + e))
    assert tier.area_mm2 == pytest.approx(100.0)
    assert tier.read_bandwidth == pytest.approx(t.read_bandwidth_gb_s.nominal * 1e9 / (1 + e))
    raw = on_chip_tier("stt-mram", area_mm2=100.0, ecc=False)
    assert raw.capacity == pytest.approx(tier.capacity * (1 + e))
    # energy scales with capacity as the SRAM fit; planar SRAM at 128 MiB has its quoted 0.917 pJ/bit
    assert on_chip_tier("sram", capacity=128 * MiB, ecc=False).read_pj_per_bit == pytest.approx(0.917)
    big = on_chip_tier("sram", capacity=1024 * MiB, ecc=False)
    assert big.read_pj_per_bit == pytest.approx(sram_read_pj_per_bit(1024 * MiB))
    with pytest.raises(ValueError):
        on_chip_tier("sram")
    with pytest.raises(ValueError):
        on_chip_tier("hbm3", capacity=1)


def test_main_and_capacity_tiers():
    t = main_tier(BASELINE_HBM)
    assert t.read_bandwidth == BASELINE_HBM.bandwidth and t.capacity == 192e9
    assert t.read_pj_per_bit == pytest.approx(3.9 * 1.0625)  # side-band ECC adds energy, not capacity
    lp = capacity_tier("lpddr5x", 4)
    assert lp.capacity == 64e9 and lp.read_bandwidth == pytest.approx(4 * 76.8e9)
    assert capacity_tier("lpddr5x", 32).read_bandwidth == pytest.approx(450e9)  # the shared NVLink-C2C
    cxl = capacity_tier("cxl-ddr5", 4)
    assert cxl.read_bandwidth == pytest.approx(4 * 52e9)  # each expander has its own link
    ssd = capacity_tier("ssd", 2)
    assert ssd.read_bandwidth == pytest.approx(2 * 14e9) and ssd.read_pj_per_bit == pytest.approx(219.64285714285717 + 6.0)
    with pytest.raises(ValueError):
        capacity_tier("sram", 1)
    with pytest.raises(ValueError):
        capacity_tier("ssd", 0)


# Placements (plan, Section 4, item 4)


def tech_design(on_chip="sram", cap=256 * MiB, t2=("lpddr5x", 8), hbm_capacity=192e9):
    return Design(
        "tech",
        main_tier(BASELINE_HBM, capacity=hbm_capacity),
        HW.peak_flops,
        on_chip_tier(on_chip, capacity=cap) if on_chip else None,
        capacity_tier(*t2) if t2 else None,
    )


@pytest.mark.parametrize("name", PHASE2_MODELS)
def test_reads_sum_to_the_step_totals(name):
    """Every placement serves every byte read once (plan, Section 8, check 3), without access rounding."""
    m = ZOO[name]
    d = tech_design(hbm_capacity=60e9)
    d = replace(d, main=replace(d.main, access_bytes=0.0), capacity=replace(d.capacity, access_bytes=0.0))
    for sparsity in (None, QuestSparsity(1024)):
        step = decode_step(m, 131072, 4, BF16, sparsity, output_tokens=1024)
        for placement in PLACEMENTS:
            if placement == EXPERT_OFFLOAD and m.moe is None:
                continue
            r = evaluate_three_tier(step, d, placement, moe=m.moe)
            reads = sum(ld.read for ld in r.loads)
            # COLD_KV with an offloaded share also reads the token that moves from tier 1 to tier 2
            extra = sum(c.bytes_written for c in step.data_classes if c.name in (KV_GLOBAL, "kv_latent")) if r.kv_offloaded_share > 0 else 0.0
            expected = step.weight_bytes + step.kv_traffic_bytes + step.state_footprint_bytes + extra
            assert reads == pytest.approx(expected, rel=1e-12), placement


def test_hot_kv_equals_uniform_for_dense_global_reads():
    step = decode_step(LLAMA3_8B, 65536, 4, output_tokens=1024)
    d = tech_design()
    a, b = evaluate_three_tier(step, d, BASELINE), evaluate_three_tier(step, d, HOT_KV)
    assert same(a.tiers[0].read_bytes, b.tiers[0].read_bytes)
    assert b.tiers[0].write_bytes > a.tiers[0].write_bytes  # every new token enters tier 0


def test_hot_kv_holds_the_window_first():
    m = ZOO["gpt-oss-120b"]
    step = decode_step(m, 131072, 8)
    window = step.data_class(KV_WINDOW)
    d = tech_design(cap=window.footprint_bytes * 1.5)
    r = evaluate_three_tier(step, d, HOT_KV)
    t0 = {ld.data_class: ld.read for ld in r.loads if ld.tier == 0}
    assert t0[KV_WINDOW] == pytest.approx(window.bytes_read)  # the whole window
    glob = step.data_class(KV_GLOBAL)
    assert t0[KV_GLOBAL] == pytest.approx(0.5 * window.footprint_bytes / glob.footprint_bytes * glob.bytes_read)
    # dense reads: every stored byte is read once, so window first serves as much as a uniform share
    assert r.tiers[0].read_bytes == pytest.approx(evaluate_three_tier(step, d, BASELINE).tiers[0].read_bytes)
    # with Quest the global KV is read sparsely and the window in full, so holding the window serves more
    sparse = decode_step(m, 131072, 8, BF16, QuestSparsity(1024))
    hot, base = evaluate_three_tier(sparse, d, HOT_KV), evaluate_three_tier(sparse, d, BASELINE)
    assert hot.tiers[0].read_bytes > base.tiers[0].read_bytes


def test_hot_kv_with_quest_reads_the_held_tokens():
    sp = QuestSparsity(1024)
    step = decode_step(LLAMA3_8B, 131072, 1, BF16, sp)
    kv = step.data_class(KV_GLOBAL)
    per_token = kv.footprint_bytes / 131072
    d = tech_design(cap=512 * per_token)  # holds the 512 most recent tokens
    r = evaluate_three_tier(step, d, HOT_KV)
    t0 = sum(ld.read for ld in r.loads if ld.tier == 0)
    held = 512 / 131072
    dense, sparse = 2, 30
    expected = kv.footprint_bytes / 32 * (dense * held + sparse * (held / 16 + held))
    assert t0 == pytest.approx(expected)
    assert t0 > evaluate_three_tier(step, d, BASELINE).tiers[0].read_bytes


def test_cold_kv_offloads_only_what_does_not_fit():
    step = decode_step(LLAMA3_8B, 131072, 16)  # 16 GB of weights, 275 GB of KV
    roomy = tech_design(hbm_capacity=1e15)
    assert evaluate_three_tier(step, roomy, COLD_KV).kv_offloaded_share == 0
    assert same(evaluate_three_tier(step, roomy, COLD_KV).t_summed, evaluate_three_tier(step, roomy, BASELINE).t_summed)
    d = tech_design(t2=("lpddr5x", 32))
    base, cold = evaluate_three_tier(step, d, BASELINE), evaluate_three_tier(step, d, COLD_KV)
    assert not base.feasible and cold.feasible
    free = 192e9 - step.weight_capacity_bytes
    share = (step.kv_footprint_bytes - free) / step.kv_footprint_bytes
    assert cold.kv_offloaded_share == pytest.approx(share)
    assert cold.tiers[2].read_bytes == pytest.approx(share * step.kv_traffic_bytes)
    moved = step.data_class(KV_GLOBAL).bytes_written  # the oldest token moves to tier 2 every step
    assert cold.tiers[2].write_bytes == pytest.approx(moved)
    # large blocks: the row-locality efficiency of LPDDR5X is within 1e-4 of 1
    assert cold.tiers[2].time == pytest.approx((share * step.kv_traffic_bytes + moved) / 450e9, rel=1e-4)
    assert cold.tiers[1].stored_bytes == pytest.approx(192e9)


def test_expert_offload_keeps_the_popular_experts():
    m = ZOO["Mixtral-8x7B"]
    step = decode_step(m, 4096, 1)
    roomy = tech_design()
    r = evaluate_three_tier(step, roomy, EXPERT_OFFLOAD, moe=m.moe)
    assert r.experts_resident == m.moe.n_experts and r.tiers[2].read_bytes == 0
    expert = 2 * m.moe.expert_params
    hbm = step.weight_capacity_bytes - 5 * expert + step.kv_footprint_bytes + 1.0  # room for 3 of 8 experts
    r = evaluate_three_tier(step, tech_design(hbm_capacity=hbm), EXPERT_OFFLOAD, moe=m.moe)
    assert r.experts_resident == 3 and r.feasible
    assert r.tiers[2].stored_bytes == pytest.approx(5 * expert)
    # uniform routing, top-2 of 8, one token: each expert is read with probability 1/4
    assert r.tiers[2].read_bytes == pytest.approx(5 * 0.25 * expert)
    skew = replace(m.moe, routing_skew=1.0)
    rs = evaluate_three_tier(decode_step(replace(m, moe=skew), 4096, 1), tech_design(hbm_capacity=hbm), EXPERT_OFFLOAD, moe=skew)
    assert rs.tiers[2].read_bytes < r.tiers[2].read_bytes  # the popular experts stay in tier 1
    with pytest.raises(ValueError):
        evaluate_three_tier(step, roomy, EXPERT_OFFLOAD)


def test_offload_without_a_capacity_tier_is_an_error():
    step = decode_step(LLAMA3_8B, 131072, 16)
    with pytest.raises(ValueError):
        evaluate_three_tier(step, tech_design(t2=None), COLD_KV)
    with pytest.raises(ValueError):
        evaluate_three_tier(step, tech_design(), "nowhere")


# Energy (plan, Section 4, item 6)


def test_writes_add_time_and_energy():
    step = decode_step(LLAMA3_8B, 8192, 16, output_tokens=1024)
    d = tech_design()
    a, b = evaluate_three_tier(step, d, writes=False), evaluate_three_tier(step, d)
    assert b.t_summed > a.t_summed
    ea, eb = three_tier_energy(a, d), three_tier_energy(b, d)
    kv = step.data_class(KV_GLOBAL).bytes_written
    alpha = d.on_chip.capacity / step.kv_footprint_bytes  # uniform share: tier 0 copies alpha of the new tokens
    assert eb.write[1] == pytest.approx(kv * 8 * d.main.write_pj_per_bit * 1e-12)
    assert eb.write[0] == pytest.approx(alpha * kv * 8 * d.on_chip.write_pj_per_bit * 1e-12)
    assert eb.total > ea.total


def test_gain_cells_refresh_only_when_data_outlives_retention():
    step = decode_step(LLAMA3_8B, 65536, 1, output_tokens=1024)
    for key, refreshed in (("edram-si", True), ("edram-os", False)):  # 27 us against 100 s; KV lives ~1024 steps
        d = tech_design(on_chip=key)
        r = evaluate_three_tier(step, d)
        e = three_tier_energy(r, d)
        assert e.refreshed[0] is refreshed
        assert (e.static[0] > 0) is (refreshed and d.on_chip.static_w > 0)
    unknown = decode_step(LLAMA3_8B, 65536, 1)  # no output length: lifetime unknown, refresh charged
    d = tech_design(on_chip="edram-os")
    assert three_tier_energy(evaluate_three_tier(unknown, d), d).refreshed[0]


def test_capacity_tier_link_energy():
    step = decode_step(LLAMA3_8B, 131072, 16)
    d = tech_design(t2=("cxl-ddr5", 4), hbm_capacity=100e9)
    r = evaluate_three_tier(step, d, COLD_KV)
    e = three_tier_energy(r, d)
    assert e.read[2] == pytest.approx(r.tiers[2].read_bytes * 8 * (22.0 * 1.25 + 6.0) * 1e-12)


# Step-time bounds (plan, Section 11, item 1)


def test_prefetch_bound_lies_between_the_serialized_and_overlapped_bounds():
    step = decode_step(LLAMA3_8B, 131072, 16)
    d = tech_design(t2=("lpddr5x", 32))
    r = evaluate_three_tier(step, d, COLD_KV)
    t0, t1, t2 = (u.time for u in r.tiers)
    assert t2 > 0
    assert r.t_prefetch == pytest.approx(max(r.t_compute, t0 + t1, t2) / r.efficiency)
    assert r.t_overlapped <= r.t_prefetch <= r.t_summed
    assert r.t_prefetch < r.t_summed  # tier 2 hides behind tiers 0 and 1, or the reverse
    # without tier-2 traffic the prefetch bound is the serialized bound
    base = evaluate_three_tier(decode_step(LLAMA3_8B, 8192, 4), d)
    assert base.tiers[2].time == 0 and base.t_prefetch == base.t_summed


def test_ssd_concurrency_reproduces_its_datasheet():
    """The SSD keeps its rated random-read IOPS x read latency reads in flight (Little's law on the PM1743 datasheet):
    4 KiB reads reach the rated random-read bandwidth (2,500K IOPS x 4 KiB), large reads the sequential peak."""
    ssd = capacity_tier("ssd", 1)
    assert ssd.outstanding == pytest.approx(2.5e6 * 90e-6)
    assert ssd.effective_bandwidth(ssd.read_bandwidth, 4096) == pytest.approx(2.5e6 * 4096, rel=0.01)
    assert ssd.effective_bandwidth(ssd.read_bandwidth, 2**20) == pytest.approx(ssd.read_bandwidth, rel=0.05)
    assert capacity_tier("ssd", 3).outstanding == 3 * ssd.outstanding
    assert capacity_tier("lpddr5x", 4).outstanding == 4 * 4 * QUEUE_DEPTH  # channels x the controller queue
