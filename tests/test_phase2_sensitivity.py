"""MoE routing skew, the sensitivity runs and the closed-form tables of Phase 2 (plan Sections 4.8, 7.3 and 9.4)."""

from dataclasses import replace

import pytest

from kvroofline.analysis import phase2 as tables
from kvroofline.analysis.general import general_ratios
from kvroofline.dse import phase2_sensitivity as sens
from kvroofline.dse.maps import Selection
from kvroofline.dse.phase2 import PHASE2_GRID, run, weight_chip_count
from kvroofline.workload import LLAMA3_8B, SpeculativeDecoding, decode_step
from kvroofline.workload.model_params import MoESpec, with_routing_skew
from kvroofline.workload.model_zoo import PHASE2_MODELS, ZOO

# --- routing skew ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("E,k", [(8, 2), (128, 8), (256, 8), (64, 6)])
def test_zero_skew_is_uniform_routing(E, k):
    uniform, zero = MoESpec(E, k, 1.0), MoESpec(E, k, 1.0, routing_skew=0.0)
    for batch in (1, 3, 16, 256):
        assert zero.active_experts(batch) == uniform.active_experts(batch) == pytest.approx(E * (1 - (1 - k / E) ** batch))


@pytest.mark.parametrize("skew", [0.5, 1.0, 2.0, 5.0])
def test_selection_probabilities_sum_to_k_and_stay_at_most_one(skew):
    for E, k in ((8, 2), (128, 8), (256, 8)):
        q = MoESpec(E, k, 1.0, routing_skew=skew).selection_probabilities()
        assert sum(q) == pytest.approx(k) and all(0 < x <= 1 for x in q)
        assert q == sorted(q, reverse=True)


def test_skew_reads_fewer_experts_and_one_token_reads_k():
    for name in ("Qwen3-30B-A3B", "DeepSeek-V3", "gpt-oss-120b"):
        m = ZOO[name]
        uniform, skewed = m.moe, with_routing_skew(m, 1.0).moe
        assert skewed.active_experts(1) == pytest.approx(m.moe.top_k)
        for batch in (4, 16, 64):
            assert skewed.active_experts(batch) < uniform.active_experts(batch)
        assert with_routing_skew(m, 2.0).moe.active_experts(16) < skewed.active_experts(16)
    assert with_routing_skew(LLAMA3_8B, 1.0) is LLAMA3_8B
    with pytest.raises(ValueError):
        MoESpec(8, 2, 1.0, routing_skew=-1)


def test_skew_changes_only_the_expert_bytes_read():
    m, s = ZOO["DeepSeek-V3"], with_routing_skew(ZOO["DeepSeek-V3"], 1.0)
    a, b = decode_step(m, 8192, 16), decode_step(s, 8192, 16)
    assert b.weight_bytes < a.weight_bytes and b.weight_capacity_bytes == a.weight_capacity_bytes
    assert (b.kv_traffic_bytes, b.flops_dense) == (a.kv_traffic_bytes, a.flops_dense)
    assert b.weight_bytes == pytest.approx(s.weight_bytes_read(16))
    assert general_ratios(s, 8192, 16).weight_read == pytest.approx(b.weight_bytes)


# --- sensitivity runs ----------------------------------------------------------------------------------------------


def test_cases():
    assert [len(sens.runs(c)) for c in sens.CASES] == [1, 1, 16, 3, 1]
    assert {(r["n_draft"], r["acceptance"]) for r in sens.runs("speculative")} == {(n, a) for n in (1, 2, 3, 4) for a in (0.6, 0.7, 0.8, 0.9)}
    moe = sens.runs("moe-skew")[0]["models"]
    assert set(moe) == {n for n in PHASE2_MODELS if ZOO[n].moe is not None} and "DeepSeek-V3" in moe and "Llama-3-8B" not in moe
    assert all(ZOO[n] for n in sens.REFERENCE_MODELS) and ZOO["Qwen3-30B-A3B"].moe is not None
    (rank,) = sens.runs("rankings")
    assert len(rank["selections"]) == 6 and rank["models"] == PHASE2_MODELS
    with pytest.raises(ValueError):
        sens.runs("unknown")


def test_skewed_maps_use_the_transformed_model():
    small = replace(PHASE2_GRID, contexts=(8192,), batches=(16,))
    sel = (Selection(),)
    plain = run(("Qwen3-30B-A3B",), sel, small, log=lambda _: None)
    same = run(("Qwen3-30B-A3B",), sel, small, log=lambda _: None, transform=lambda m: with_routing_skew(m, 0.0))
    assert plain == same


# --- closed-form tables ----------------------------------------------------------------------------------------------


def test_weight_chips_match_the_maps():
    for name in PHASE2_MODELS:
        for bpw in (2.0, 1.0):
            assert tables.weight_chips(ZOO[name], bpw) == weight_chip_count(ZOO[name], bpw)


def test_tables_reproduce_phase1_values_for_llama_3_8b():
    (b1,) = [r for r in tables.boundary_rows([LLAMA3_8B]) if r["weights"] == "BF16" and r["batch"] == 1]
    assert (b1["C1"], b1["C2"], b1["chips"]) == ("122528", "1342316", 1)  # results.md, Section 4.7
    assert b1["compute_bound_baseline"] == "none"
    sram = [r for r in tables.sram_rows([LLAMA3_8B]) if r["weights"] == "BF16"]
    assert all(r["G_max_16TBs"] == pytest.approx(1.0502, abs=1e-4) for r in sram)  # 1.05 in Phase 1


def test_speculative_table():
    rows = {(r["model"], r["batch"]): r for r in tables.speculative_rows([LLAMA3_8B, ZOO["DeepSeek-V3"]])}
    llama = rows[("Llama-3-8B", 1)]
    for n in (1, 2, 3, 4):  # dense and memory-bound: the speedup is the accepted tokens per step
        assert llama[f"speedup_n{n}_a0.8"] == pytest.approx(SpeculativeDecoding(n, 0.8).tokens_per_step, abs=1e-3)
    a = llama["acceptance_to_beat_HBM_12TBs"]
    assert SpeculativeDecoding(4, a).tokens_per_step == pytest.approx(llama["speedup_HBM_12TBs"], rel=1e-3)
    v3 = rows[("DeepSeek-V3", 1)]  # MoE: verification reads more experts, so speculation gains far less than tau
    assert v3["speedup_n4_a0.9"] < 0.5 * SpeculativeDecoding(4, 0.9).tokens_per_step
    assert v3["acceptance_to_beat_HBM_12TBs"] == "never"


def test_configuration_table():
    (v3,) = tables.configuration_rows([ZOO["DeepSeek-V3"]])
    assert v3["family"] == "mla" and v3["kv_bytes_per_token_32K"] == 61 * 576 * 2
    assert v3["weights_read_B1_GB"] < v3["weights_read_B256_GB"] <= v3["weights_stored_GB"]
    assert (v3["chips_BF16"], v3["chips_FP8"]) == (8, 4)
