from dataclasses import replace

import pytest

from kvroofline.workload import BF16, INT2_KIVI, LLAMA3_8B, LLAMA3_70B
from kvroofline.memory import BASELINE, evaluate_decode
from kvroofline.cost import (
    NOMINAL,
    SENSITIVITY_RANGES,
    added_area,
    hbm_config,
    sram_read_pj_per_bit,
    step_energy,
)

MiB = 2**20
GiB = 2**30


# --- HBM realization (D4) ---


@pytest.mark.parametrize(
    "bandwidth, generation, stacks",
    [
        (1.5e12, "HBM3", 3),
        (2.5e12, "HBM3", 4),
        (3.35e12, "HBM3", 5),
        (4.8e12, "HBM3E", 5),
        (6.0e12, "HBM3E", 6),
        (10e12, "HBM4", 5),
    ],
)
def test_hbm_config_matches_spec_table(bandwidth, generation, stacks):
    cfg = hbm_config(bandwidth)
    assert (cfg.generation.name, cfg.stacks) == (generation, stacks)


def test_hbm_beyond_six_hbm4_stacks_is_rejected():
    with pytest.raises(ValueError):
        hbm_config(13e12)


# --- Area ---


def test_baseline_adds_no_area():
    a = added_area(BASELINE, BF16)
    assert a.added_mm2 == 0
    assert a.compute_die_mm2 == 814
    assert a.fits_reticle


def test_one_gib_of_sram_costs_about_369_mm2():
    assert 1024 * NOMINAL.sram_area_mm2_per_mib == pytest.approx(368.64)
    a = added_area(replace(BASELINE, sram_capacity=1 * GiB), BF16)
    assert a.sram_mm2 == pytest.approx((1024 - 37.5) * 0.36)


def test_quantized_formats_add_dequant_area():
    assert added_area(BASELINE, INT2_KIVI).dequant_mm2 == NOMINAL.dequant_area_mm2
    assert added_area(BASELINE, BF16).dequant_mm2 == 0


@pytest.mark.parametrize("bandwidth, expected", [(6.0e12, 16.2), (4.8e12, 0.0), (1.5e12, -2 * 16.2)])
def test_hbm_area_counts_stacks_relative_to_baseline(bandwidth, expected):
    a = added_area(replace(BASELINE, hbm_bandwidth=bandwidth), BF16)
    assert a.hbm_mm2 == pytest.approx(expected)


def test_stacked_sram_is_exempt_from_reticle():
    a = added_area(replace(BASELINE, sram_capacity=1 * GiB), BF16)
    assert a.fits_reticle
    assert a.compute_die_mm2 == 814


@pytest.mark.parametrize("extra_mib, fits", [(100, True), (150, False), (1024, False)])
def test_planar_sram_hits_reticle_limit(extra_mib, fits):
    # Reticle headroom is 44 mm², about 122 MiB at 0.36 mm²/MiB.
    params = replace(NOMINAL, sram_stacked=False)
    hw = replace(BASELINE, sram_capacity=BASELINE.sram_capacity + extra_mib * MiB)
    assert added_area(hw, BF16, params).fits_reticle is fits


# --- SRAM read energy ---


def test_sram_energy_passes_through_llmet_points():
    assert sram_read_pj_per_bit(128 * MiB) == pytest.approx(0.917)
    assert sram_read_pj_per_bit(1 * GiB) == pytest.approx(2.42)


def test_sram_energy_at_baseline_l2_close_to_llmet_40mb():
    # LLMET reports 0.495 pJ/bit for a 40 MB 7 nm L2; the 3 nm fit gives a similar value at 37.5 MiB.
    assert 0.4 < sram_read_pj_per_bit(37.5 * MiB) < 0.6


def test_sram_energy_grows_with_capacity():
    e = [sram_read_pj_per_bit(s * MiB) for s in (32, 128, 512, 1024)]
    assert e == sorted(e)


# --- Energy per token ---


def _energy(model, context, batch, hw=BASELINE, fmt=BF16, params=NOMINAL):
    r = evaluate_decode(model, context, batch, hw, fmt)
    return step_energy(r, hw, params), r


def test_compute_is_about_two_percent_of_decode_energy():
    e, _ = _energy(LLAMA3_70B, 2048, 1)
    assert 0.01 < e.compute / e.total < 0.03


def test_hbm_reads_dominate_decode_energy():
    e, _ = _energy(LLAMA3_70B, 2048, 1)
    assert e.hbm_read / e.total > 0.8


def test_hbm_read_energy_matches_hand_count():
    e, r = _energy(LLAMA3_8B, 2048, 1)
    assert e.hbm_read == pytest.approx(8 * r.hbm_bytes * 3.9e-12)


def test_power_is_energy_over_time():
    e, r = _energy(LLAMA3_8B, 8192, 4)
    assert e.power == pytest.approx(e.total / r.t_summed)
    assert e.per_token == pytest.approx(e.total / 4)


def test_no_sram_means_no_sram_energy():
    e, _ = _energy(LLAMA3_8B, 8192, 1, hw=replace(BASELINE, sram_capacity=0))
    assert e.sram_read == 0
    assert e.sram_leakage == 0


def test_quantization_cuts_hbm_energy_and_adds_dequant_energy():
    bf16, _ = _energy(LLAMA3_8B, 65536, 8, fmt=BF16)
    int2, _ = _energy(LLAMA3_8B, 65536, 8, fmt=INT2_KIVI)
    assert int2.hbm_read < 0.5 * bf16.hbm_read
    assert bf16.dequant == 0 < int2.dequant
    assert int2.per_token < bf16.per_token


def test_faster_hbm_generation_lowers_energy_per_byte():
    e3, r3 = _energy(LLAMA3_8B, 8192, 1, hw=BASELINE)
    e3e, r3e = _energy(LLAMA3_8B, 8192, 1, hw=replace(BASELINE, hbm_bandwidth=4.8e12))
    assert e3e.hbm_read / r3e.hbm_bytes < e3.hbm_read / r3.hbm_bytes


def test_large_sram_leaks_more():
    small, _ = _energy(LLAMA3_8B, 8192, 1)
    large, _ = _energy(LLAMA3_8B, 8192, 1, hw=replace(BASELINE, sram_capacity=1 * GiB))
    assert large.sram_leakage > 20 * small.sram_leakage


def test_static_power_terms_can_be_switched_off():
    params = replace(NOMINAL, include_sram_leakage=False, include_hbm_background=False)
    e, _ = _energy(LLAMA3_8B, 8192, 1, params=params)
    assert e.sram_leakage == 0
    assert e.hbm_background == 0


def test_sensitivity_ranges_bracket_nominal():
    for name, (low, high) in SENSITIVITY_RANGES.items():
        nominal = getattr(NOMINAL, name)
        if isinstance(nominal, float):
            assert low <= nominal <= high, name
        replace(NOMINAL, **{name: low})  # every range value must be a valid parameter


# --- Energy per token by term ---


def test_energy_terms_sum_to_energy_per_token():
    e, _ = _energy(LLAMA3_8B, 32768, 16, fmt=INT2_KIVI)
    assert sum(e.terms_per_token().values()) == pytest.approx(e.per_token)


def test_weight_term_falls_with_batch_and_kv_and_compute_terms_do_not():
    no_sram = replace(BASELINE, sram_capacity=0)
    small = _energy(LLAMA3_8B, 8192, 1, hw=no_sram)[0].terms_per_token()
    large = _energy(LLAMA3_8B, 8192, 64, hw=no_sram)[0].terms_per_token()
    assert large["weights"] == pytest.approx(small["weights"] / 64)
    assert large["kv"] == pytest.approx(small["kv"])
    assert large["compute"] == pytest.approx(small["compute"])
    assert small["static"] / 64 < large["static"] < small["static"]


def test_dominant_energy_term_by_regime():
    assert _energy(LLAMA3_70B, 2048, 1)[0].dominant_term == "weights"
    assert _energy(LLAMA3_8B, 32768, 16)[0].dominant_term == "kv"
    assert _energy(LLAMA3_8B, 2048, 256)[0].dominant_term == "compute"


def test_hbm_read_energy_scale_scales_hbm_terms_only():
    base, _ = _energy(LLAMA3_8B, 8192, 4)
    high, _ = _energy(LLAMA3_8B, 8192, 4, params=replace(NOMINAL, hbm_read_energy_scale=1.5))
    assert high.hbm_read == pytest.approx(1.5 * base.hbm_read)
    assert high.compute == base.compute


# --- More than one chip: static terms scale with the chip count, per-byte and per-FLOP energy do not ---


def test_chip_count_scales_static_terms_only():
    hw1 = replace(BASELINE, sram_capacity=256 * MiB)
    hw2 = replace(hw1, n_chips=2)
    e1, _ = _energy(LLAMA3_8B, 32768, 64, hw=hw1, fmt=INT2_KIVI)
    e2, r2 = _energy(LLAMA3_8B, 32768, 64, hw=hw2, fmt=INT2_KIVI)
    t = r2.t_summed
    assert e2.hbm_background == pytest.approx(NOMINAL.hbm_bg_w_per_gib * 2 * 192e9 / GiB * t)
    assert e2.sram_leakage == pytest.approx(NOMINAL.sram_leak_w_per_gib * 2 * 256 * MiB / GiB * t)
    assert e2.hbm_read_weights == e1.hbm_read_weights  # same bytes at the same energy per byte
    assert e2.compute == e1.compute
    assert e2.dequant == e1.dequant
    assert e2.power == pytest.approx(e2.total / t)


def test_chip_count_does_not_change_per_chip_area_or_generation():
    hw = replace(BASELINE, hbm_bandwidth=10e12, sram_capacity=256 * MiB)
    assert added_area(replace(hw, n_chips=4), INT2_KIVI) == added_area(hw, INT2_KIVI)
    # The energy per byte follows the per-chip bandwidth, so 4 chips at 10 TB/s each stay on HBM4.
    e1, r1 = _energy(LLAMA3_8B, 8192, 1, hw=hw)
    e4, r4 = _energy(LLAMA3_8B, 8192, 1, hw=replace(hw, n_chips=4))
    assert e4.hbm_read_weights == e1.hbm_read_weights
    assert e4.hbm_read_weights == pytest.approx(8 * r4.step.weight_bytes * 2.2e-12)
