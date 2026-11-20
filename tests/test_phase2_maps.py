"""Sweep and regime maps of the Phase 2 models (Phase 2 plan, Section 7)."""

from dataclasses import replace

import pytest

from kvroofline.dse.grid import DEFAULT_GRID, EXTENDED_GRID
from kvroofline.dse.maps import Selection
from kvroofline.dse.phase2 import CONSTRAINT_SETS, PHASE2_GRID, chip_counts, model_maps, run, weight_chip_count
from kvroofline.dse.sweep import sweep_workload
from kvroofline.evidence.compression_range import (
    MODEL_FAMILIES,
    model_family,
    published_range_label,
    published_range_label_for_model,
)
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.hierarchical_roofline import evaluate
from kvroofline.workload import BF16, FP8, INT4, KV_FORMATS, QuestSparsity, SpeculativeDecoding, decode_step
from kvroofline.workload.model_zoo import PHASE2_MODELS, ZOO

SMALL = replace(PHASE2_GRID, contexts=(2048, 65536), batches=(1, 64))


# --- accuracy labels by evidence family -------------------------------------------------------------------------


def test_existing_models_keep_their_labels():
    for kv_format in (*KV_FORMATS.values(), FP8):
        for sparsity in (None, QuestSparsity(1024), QuestSparsity(4096)):
            for context in (2048, 32768, 262144):
                for name in ("Llama-3-8B", "Llama-3-70B"):
                    assert published_range_label_for_model(kv_format, sparsity, context, name) == published_range_label(kv_format, sparsity, context)


def test_families_of_the_phase2_models():
    assert model_family("Qwen2.5-14B") == "qwen-like" and model_family("Llama-2-7B") == "llama-like"
    expected = {"DeepSeek-V3": "mla", "Mixtral-8x7B": "moe", "gpt-oss-120b": "moe", "Gemma-3-27B": "local-global", "Jamba-v0.1": "hybrid", "Qwen3-Next-80B-A3B": "hybrid"}
    for name, family in expected.items():
        assert model_family(name) == family
    for name in ("Phi-3-mini-128K", "an unknown model"):
        assert model_family(name) is None
    assert set(MODEL_FAMILIES) <= set(PHASE2_MODELS) | {"Llama-3.1-8B", "Llama-3.1-70B"}
    assert set(PHASE2_MODELS) - set(MODEL_FAMILIES) == {"Phi-3-mini-128K"}
    assert published_range_label_for_model(BF16, QuestSparsity(1024), 8192, "Qwen2.5-14B") == published_range_label(BF16, QuestSparsity(1024), 8192, "qwen-like")


def test_models_without_a_family_have_no_compressed_design_in_range():
    name = "Phi-3-mini-128K"
    assert published_range_label_for_model(BF16, None, 8192, name) == "uncompressed"
    assert published_range_label_for_model(BF16, QuestSparsity(8192), 4096, name) == "uncompressed"  # reads everything
    for kv_format, sparsity in ((FP8, None), (BF16, QuestSparsity(1024))):
        assert published_range_label_for_model(kv_format, sparsity, 8192, name) == "no-evidence"


# --- grids and workload settings ---------------------------------------------------------------------------------


def test_earlier_grids_are_unchanged():
    for grid in (DEFAULT_GRID, EXTENDED_GRID):
        assert [m.name for m in grid.models] == ["Llama-3-8B", "Llama-3-70B"]
        assert [f.name for f in grid.kv_formats] == ["BF16", "INT8", "INT4", "INT2-KIVI"]
        assert grid.bytes_per_weight == 2.0 and grid.speculative is None
    assert [f.name for f in PHASE2_GRID.kv_formats] == ["BF16", "FP8", "INT8", "INT4", "INT2-KIVI"]
    assert PHASE2_GRID.hbm_configs == EXTENDED_GRID.hbm_configs


def test_sweep_uses_the_grids_weight_precision_and_speculation():
    m, spec = ZOO["Llama-3.2-1B"], SpeculativeDecoding(3, 0.8)
    grid = replace(PHASE2_GRID, kv_formats=(BF16,), sparsity_budgets=(None,), sram_mib=(37.5,), sram_bandwidths=(5.5e12,))
    for setting in ({"bytes_per_weight": 1.0}, {"speculative": spec}):
        rows = sweep_workload(m, 4096, 4, replace(grid, **setting))
        base = next(r for r in rows if r["hbm_stacks"] == 5 and r["hbm_generation"] == "HBM3")
        step = decode_step(m, 4096, 4, BF16, None, setting.get("bytes_per_weight", 2.0), setting.get("speculative"))
        assert base["throughput"] == pytest.approx(evaluate(step, BASELINE).throughput, rel=1e-12)
        assert base["throughput"] > sweep_workload(m, 4096, 4, grid)[rows.index(base)]["throughput"]


def test_sweep_labels_with_direct_evidence():
    grid = replace(SMALL, kv_formats=(BF16, INT4), sparsity_budgets=(None, 2048), sram_mib=(37.5,), sram_bandwidths=(5.5e12,))
    m = ZOO["Gemma-3-27B"]
    family = {(r["kv_format"], r["sparsity_budget"]): r["published_range"] for r in sweep_workload(m, 65536, 1, grid)}
    direct = {(r["kv_format"], r["sparsity_budget"]): r["published_range"] for r in sweep_workload(m, 65536, 1, replace(grid, evidence_transfer=False))}
    assert family[("BF16", 2048)] == "within" and direct[("BF16", 2048)] == "no-evidence"
    assert family[("BF16", 0)] == direct[("BF16", 0)] == "uncompressed"  # budget 0: no sparsity
    assert DEFAULT_GRID.evidence_transfer and PHASE2_GRID.evidence_transfer


def test_chip_counts_hold_the_weights():
    expected = {"Llama-3-8B": 1, "Llama-3-70B": 1, "gpt-oss-120b": 2, "Qwen3-235B-A22B": 4, "Llama-3.1-405B": 8, "DeepSeek-V3": 8}
    for name, n in expected.items():
        assert weight_chip_count(ZOO[name]) == n
    assert weight_chip_count(ZOO["DeepSeek-V3"], 1.0) == 4 and weight_chip_count(ZOO["Qwen3-235B-A22B"], 1.0) == 2
    assert chip_counts(ZOO["DeepSeek-V3"]) == (1, 8) and chip_counts(ZOO["Llama-3-8B"]) == (1,)


# --- maps and summary --------------------------------------------------------------------------------------------


def test_summary_counts_add_up():
    rows = run(("Llama-3.2-1B", "gpt-oss-120b"), (Selection(), Selection(published_range=True)), SMALL, log=lambda _: None)
    assert len(rows) == len(CONSTRAINT_SETS) * 2 + len(CONSTRAINT_SETS) * 2 * 2  # gpt-oss on 1 and 2 chips
    for r in rows:
        winners = r["won_hbm"] + r["won_kv"] + r["won_sram"] + r["won_combined_or_baseline"]
        assert winners + r["forced_to_compress"] + r["does_not_fit"] + r["none_within_range"] == r["workloads"] == 4
        assert r["none_within_range"] == 0 or r["published_range_only"]


def test_model_without_evidence_wins_only_with_uncompressed_designs_in_range():
    maps = model_maps(ZOO["Phi-3-mini-128K"], (Selection(published_range=True),), SMALL, {"up to HBM4": CONSTRAINT_SETS["up to HBM4"]})
    (m,) = maps[("up to HBM4", 1)].values()
    for cell in m.cells.values():
        if cell.design is not None:
            assert cell.design["published_range"] == "uncompressed" and cell.winner != "kv"


def test_maps_hold_one_chip_count_each():
    maps = model_maps(ZOO["gpt-oss-120b"], (Selection(),), SMALL, {"up to HBM3E": CONSTRAINT_SETS["up to HBM3E"]})
    assert set(maps) == {("up to HBM3E", 1), ("up to HBM3E", 2)}
    one, two = (next(iter(maps[("up to HBM3E", n)].values())) for n in (1, 2))
    assert all(c.reason == "does not fit" or c.design["n_chips"] == 1 for c in one.cells.values())
    assert all(c.design is None or c.design["n_chips"] == 2 for c in two.cells.values())
