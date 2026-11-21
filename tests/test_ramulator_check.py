"""Phase 3 step 4: effective bandwidth against Ramulator 2.1 (Phase 3 plan, Section 8, check 5)."""

import statistics
from pathlib import Path

from kvroofline.memory.ramulator_check import (
    DATA,
    DEFAULT_DATA,
    NOMINAL_GB_S,
    SIMULATED,
    errors,
    fit,
    load,
    plateau,
    regime,
    render,
)

ROOT = Path(__file__).resolve().parents[1]
POINTS = load()
DEFAULT = load(DEFAULT_DATA)


def test_sweeps_cover_every_size_and_concurrency():
    """Every request size from the transaction size up, every N from 1 up to 8 MiB in flight (scripts/ramulator/sweep.py),
    for the configuration used and for Ramulator's default controller."""
    for points in (POINTS, DEFAULT):
        for s in SIMULATED:
            mine = {(p.request_bytes, p.in_flight) for p in points if p.standard == s}
            tx = next(p.tx_bytes for p in points if p.standard == s)
            sizes = {g for g, _ in mine}
            assert min(sizes) <= 2 * tx and max(sizes) == 65536
            for g in sizes:
                ns = {n for gg, n in mine if gg == g}
                expected = {n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024) if n * g <= 8 * 2**20}
                assert ns == expected, (s, g)
    assert {p.read_buffer for p in DEFAULT} == {32}
    assert {(p.standard, p.read_buffer) for p in POINTS} == {("HBM3", 128), ("HBM4", 128), ("DDR5", 64), ("LPDDR5", 64)}


def test_transfer_time_improves_the_latency_bound_regime():
    """Formula B (unloaded latency plus the request's transfer time) is no worse than A below the knee; both miss the
    latency growth with load (docs/phase3-ramulator.md, Reading)."""
    for s in SIMULATED:
        f = fit(POINTS, s)
        lat = [p for p in POINTS if p.standard == s and regime(f, p) == "latency"]
        b = statistics.median(abs(x) for x in errors(f, lat, "B"))
        assert b <= statistics.median(abs(x) for x in errors(f, lat, "A"))
        assert b < LATENCY_B_MEDIAN
        single = [p for p in lat if p.in_flight == 1]  # no contention: only the transfer time is added
        assert max(abs(x) for x in errors(f, single, "B")) < SINGLE_B_MAX


def test_row_locality_efficiency_fits_the_sweep():
    for s in SIMULATED:
        f = fit(POINTS, s)
        mine = [p for p in POINTS if p.standard == s]
        c = statistics.median(abs(x) for x in errors(f, mine, "C"))
        assert c < ALL_C_MEDIAN
        assert c < statistics.median(abs(x) for x in errors(f, mine, "B"))
        assert 0 < f.k0 < 5
        assert f.efficiency(16 * f.stripe_bytes) > f.efficiency(f.tx_bytes)


def test_plateau_rises_with_request_size():
    """With the configuration used, a larger request never reaches much less than a smaller one and the largest
    reaches the peak (the shape eta(g) assumes); with Ramulator's default controller, HBM3's largest requests reach
    clearly less than 4 KiB ones (docs/phase3-ramulator.md, Controller configuration)."""
    for s in SIMULATED:
        mine = [p for p in POINTS if p.standard == s]
        sizes = sorted({p.request_bytes for p in mine})
        best = 0.0
        for g in sizes:
            assert plateau(mine, g) > 0.85 * best, (s, g)
            best = max(best, plateau(mine, g))
        assert plateau(mine, sizes[-1]) > 0.95 * best
    hbm3 = [p for p in DEFAULT if p.standard == "HBM3"]
    assert plateau(hbm3, 65536) < 0.9 * plateau(hbm3, 4096)


def test_controller_configuration_reaches_more_of_the_pins():
    for s in ("HBM3", "HBM4"):
        default = max(p.bandwidth for p in DEFAULT if p.standard == s)
        assert default < 0.6 * NOMINAL_GB_S[s]  # Ramulator's default: about half of the pins
        assert fit(POINTS, s).peak_gb_s > 1.3 * default
    for s in SIMULATED:
        assert fit(POINTS, s).peak_gb_s <= NOMINAL_GB_S[s]


def test_fitted_parameters_are_physical():
    for s in SIMULATED:
        f = fit(POINTS, s)
        assert 10 < f.l0_ns < 200  # unloaded DRAM latency
        assert f.stripe_bytes == f.channels * f.tx_bytes
    # wider and faster parts stream more: HBM4 > HBM3 > LPDDR5, DDR5
    peak = {s: fit(POINTS, s).peak_gb_s for s in SIMULATED}
    assert peak["HBM4"] > peak["HBM3"] > max(peak["LPDDR5"], peak["DDR5"])


def test_document_is_current():
    """Regenerate with: python scripts/ramulator/report.py"""
    assert DATA.exists() and DEFAULT_DATA.exists()
    assert (ROOT / "docs" / "phase3-ramulator.md").read_text(encoding="utf-8") == render()


# Thresholds: the observed errors (docs/phase3-ramulator.md) rounded up, so a regression of the formulas or the data
# is caught.
LATENCY_B_MEDIAN = 0.30
SINGLE_B_MAX = 0.40
ALL_C_MEDIAN = 0.25
