"""Memory technologies of Phase 3 (Phase 3 plan, Section 3; docs/phase3-technologies.md)."""

import math
import re
from pathlib import Path

import pytest

from kvroofline.cost.hbm import HBM_GENERATIONS
from kvroofline.cost.params import NOMINAL, SENSITIVITY_RANGES
from kvroofline.memory.hardware import H100_SXM
from kvroofline.memory.technologies import (
    BY_KEY,
    KINDS,
    PAPER_FILES,
    MEASURES,
    SOURCES,
    TECHNOLOGIES,
    TIERS,
    UNITS,
    Technology,
    Value,
    by_tier,
)
from kvroofline.memory.technology_report import fmt, fmt_time, render, splice_references

ROOT = Path(__file__).resolve().parents[1]
ALL_VALUES = [(t.key, name, val) for t in TECHNOLOGIES for name, val in t.values().items()]
IDS = [f"{k}.{n}" for k, n, _ in ALL_VALUES]


def test_selection_matches_plan():
    """Plan Section 3.1: the technologies of each tier."""
    assert [t.key for t in by_tier("on-chip")] == ["sram", "sram-3d", "edram-si", "edram-os", "stt-mram", "sot-mram"]
    assert [t.key for t in by_tier("main")] == ["hbm3", "hbm3e", "hbm4"]
    assert [t.key for t in by_tier("capacity")] == ["lpddr5x", "cxl-ddr5", "hbf", "ssd"]
    assert [t.key for t in by_tier("reference")] == ["reram", "pcm"]
    assert len(BY_KEY) == len(TECHNOLOGIES)
    with pytest.raises(ValueError):
        by_tier("cache")


@pytest.mark.parametrize("key,name,val", ALL_VALUES, ids=IDS)
def test_value_is_ordered_and_sourced(key, name, val):
    assert isinstance(val, Value)
    assert val.low <= val.nominal <= val.high
    assert val.low >= 0
    assert val.kind in KINDS
    assert name in UNITS
    if val.source:
        assert val.source in SOURCES
    # An assumption or a property states its reason; anything else names its source.
    if val.kind in ("assumption", "property"):
        assert val.source or val.note
    else:
        assert val.source
    # A value re-read in its source has a source to re-read.
    if val.checked:
        assert val.source
    # Infinity only for the properties of volatile or wear-free storage.
    if math.isinf(val.high):
        assert val.kind == "property" and name in ("retention_s", "endurance_cycles")


def test_every_technology_covers_the_seven_measures():
    """Plan Section 3.2: each technology is described on every measure where the class allows it."""
    assert list(MEASURES) == ["Latency", "Bandwidth", "Density", "Energy per bit", "Retention", "Endurance", "Error rate"]
    for t in TECHNOLOGIES:
        assert t.tier in TIERS
        assert t.read_latency_ns is not None
        assert t.retention_s is not None and t.endurance_cycles is not None
        assert (t.density_mib_per_mm2 is None) != (t.capacity_gb is None) or t.tier == "reference"
        if t.tier != "reference":
            assert t.read_bandwidth_gb_s is not None and t.write_bandwidth_gb_s is not None
            assert t.read_energy_pj_per_bit is not None and t.write_energy_pj_per_bit is not None
            assert t.ecc_overhead is not None
        if t.tier == "on-chip":
            assert t.density_mib_per_mm2 is not None
        if t.tier in ("main", "capacity"):
            assert t.capacity_gb is not None and t.access_bytes is not None


def test_every_source_is_used():
    """Each source key is cited by a value or named in a note (no stale entries)."""
    text = " ".join(
        " ".join([val.source, val.note, t.note, t.basis]) for t in TECHNOLOGIES for val in t.values().values()
    ) + " " + " ".join(t.note for t in TECHNOLOGIES)
    for k in SOURCES:
        assert re.search(rf"\b{re.escape(k)}\b", text), k


def test_existing_sram_values_unchanged():
    sram = BY_KEY["sram"]
    assert sram.density_mib_per_mm2.nominal == pytest.approx(1 / NOMINAL.sram_area_mm2_per_mib)
    assert sram.static_w_per_gib.nominal == NOMINAL.sram_leak_w_per_gib
    assert (sram.static_w_per_gib.low, sram.static_w_per_gib.high) == SENSITIVITY_RANGES["sram_leak_w_per_gib"]
    assert sram.read_bandwidth_gb_s.nominal * 1e9 == H100_SXM.sram_bandwidth
    # 0.917 pJ/bit is the 128 MiB point of the capacity-dependent SRAM energy.
    assert dict(NOMINAL.sram_read_ref_pj_per_bit)[128.0] == sram.read_energy_pj_per_bit.nominal
    assert sram.read_energy_pj_per_bit.low == SENSITIVITY_RANGES["sram_read_ref_pj_per_bit"][0][0][1]
    assert sram.read_energy_pj_per_bit.high == SENSITIVITY_RANGES["sram_read_ref_pj_per_bit"][1][1][1]


@pytest.mark.parametrize("gen", HBM_GENERATIONS, ids=[g.name for g in HBM_GENERATIONS])
def test_existing_hbm_values_unchanged(gen):
    t = BY_KEY[gen.name.lower()]
    assert t.read_bandwidth_gb_s.nominal * 1e9 == pytest.approx(gen.stack_bandwidth)
    assert t.read_energy_pj_per_bit.nominal == gen.read_pj_per_bit
    assert t.static_w_per_gib.nominal == NOMINAL.hbm_bg_w_per_gib


def test_derived_values():
    # Gain cell: 11 uA x 0.8 V per 512 kb at 25 °C, scaled by 147/27 to 85 °C; bound at 26 + 16 fC per bit per 27 us.
    gc = BY_KEY["edram-si"]
    assert gc.static_w_per_gib.low == pytest.approx(0.1442, rel=1e-3)
    assert gc.static_w_per_gib.nominal == pytest.approx(0.1442 * 147 / 27, rel=1e-3)
    assert gc.static_w_per_gib.high == pytest.approx(42e-15 * 0.8 * 2**33 / 27e-6)
    assert gc.density_mib_per_mm2.nominal == pytest.approx(11.9e6 / 8 / 2**20, rel=2e-3)  # 0.084 µm² per bit
    assert gc.read_energy_pj_per_bit.low == pytest.approx(0.0208, rel=1e-2)  # 21.3 µW/MHz / 1024 bits
    # 3D V-Cache: 64 MiB on 41 mm².
    assert BY_KEY["sram-3d"].density_mib_per_mm2.nominal == pytest.approx(1.561, rel=1e-3)
    # SSD: 24.6 W / 14 GB/s; 1 DWPD for 5 years; PM1743's 28,032 TBW over 15.36 TB.
    ssd = BY_KEY["ssd"]
    assert ssd.read_energy_pj_per_bit.nominal == pytest.approx(219.6, rel=1e-3)
    assert ssd.endurance_cycles.nominal == 365 * 5
    assert 28032 / 15.36 == pytest.approx(ssd.endurance_cycles.nominal)
    # Optane: 410 PBW over 512 GB; 15 W over 7.45 GB/s.
    pcm = BY_KEY["pcm"]
    assert pcm.endurance_cycles.nominal == pytest.approx(8.0e5, rel=1e-2)
    assert pcm.read_energy_pj_per_bit.nominal == pytest.approx(251.7, rel=1e-3)
    # HBF: <80 W at 1638 GB/s bounds the read energy.
    assert BY_KEY["hbf"].read_energy_pj_per_bit.high == pytest.approx(80 / (1638e9 * 8) * 1e12, abs=0.01)
    # DRAM refresh window: 8192 x 3.9 us.
    assert BY_KEY["hbm3"].retention_s.nominal == pytest.approx(8192 * 3.9e-6, rel=2e-3)  # 32 ms window


def test_trade_offs_recorded():
    """The ranges carry the trade-offs the requirements step will test."""
    stt = BY_KEY["stt-mram"]
    assert stt.endurance_cycles.high == 1e12 and stt.retention_s.low == 60.0
    assert BY_KEY["edram-si"].retention_s.nominal < 1e-3  # refresh-bound
    assert BY_KEY["hbf"].endurance_cycles.nominal <= 1e5
    for key in ("sram", "sram-3d", "hbm3", "hbm3e", "hbm4", "lpddr5x", "cxl-ddr5"):
        assert math.isinf(BY_KEY[key].endurance_cycles.nominal)


def test_formatting():
    assert fmt(math.inf) == "∞"
    assert fmt(1e11) == "1e11"
    assert fmt(5500) == "5,500"
    assert fmt(0.917) == "0.917"
    assert fmt_time(27e-6) == "27 µs"
    assert fmt_time(0.032) == "32 ms"
    assert fmt_time(20 * 365.25 * 86400) == "20 yr"


def test_document_is_current():
    """docs/phase3-technologies.md and Section 3 of docs/references.md are the output of scripts/technologies/report.py."""
    doc = (ROOT / "docs" / "phase3-technologies.md").read_text(encoding="utf-8")
    assert doc == render(), "regenerate with: python scripts/technologies/report.py"
    refs = (ROOT / "docs" / "references.md").read_text(encoding="utf-8")
    assert refs == splice_references(refs), "regenerate with: python scripts/technologies/report.py"
    for t in TECHNOLOGIES:
        assert f"(`{t.key}`)" in doc


def test_technology_values_listing():
    t = Technology(key="x", name="X", tier="main", unit="u", basis="b", read_latency_ns=Value(1, 1, 1))
    assert list(t.values()) == ["read_latency_ns"]


def test_paper_files():
    """Each kept PDF is a known source; where the papers/ folder is present, the file exists."""
    assert set(PAPER_FILES) <= set(SOURCES)
    papers = ROOT.parent / "papers"
    if not papers.is_dir():
        pytest.skip("papers/ folder not present")
    for k, name in PAPER_FILES.items():
        assert (papers / name).is_file(), (k, name)
