"""Real traffic against the decision boundary: classes, the crossing batch and the table of `kvroofline.dse.real_traffic`."""

import pytest

from kvroofline.analysis.phase2 import published_context
from kvroofline.dse import real_traffic as R
from kvroofline.dse import regime_config as rc
from kvroofline.memory.efficiency import CALIBRATED_EFFICIENCY
from kvroofline.workload import request_trace as rt
from kvroofline.workload.kv_formats import FP8
from kvroofline.workload.model_zoo import ZOO

MODEL, SET = "Llama-3-8B", "up to HBM3E"


@pytest.fixture(scope="module")
def means():
    return {"conversation": rt.step_weighted_mean(rt.load("conversation")), "code": rt.step_weighted_mean(rt.load("code"))}


def test_the_step_weighted_means_of_the_azure_traces(means):
    assert round(means["conversation"]) == 1226 and round(means["code"]) == 2130


@pytest.mark.parametrize("trace, in_range, expected", [("conversation", True, 158), ("conversation", False, 146), ("code", True, 81), ("code", False, 61)])
def test_llama3_8b_crossing_batch_on_the_azure_traces(means, trace, in_range, expected):
    c = R.crossing_batch("throughput", MODEL, means[trace], SET, in_range)
    assert c.b_star == expected and c.limit == ""
    assert c.b_star_clear is not None and c.b_star_clear >= c.b_star  # the first win outside the 2% near tie comes at or after B*


def test_calibrated_efficiency_lowers_the_unrestricted_crossing_batch(means):
    # the KV bytes count 1 / 0.65 against 1 / 0.70 for the weights, so compression pays at a smaller batch
    assert R.crossing_batch("throughput", MODEL, means["conversation"], SET, False, CALIBRATED_EFFICIENCY).b_star == 135
    assert R.crossing_batch("energy", MODEL, means["conversation"], SET, False).b_star < 146 / 2  # energy crosses at a much smaller batch


def test_the_class_flips_at_the_crossing_batch(means):
    mean = means["conversation"]
    c = R.crossing_batch("throughput", MODEL, mean, SET, True)
    before = max(b for b in R.BATCH_GRID if b < c.b_star)
    assert all(R.classify("throughput", MODEL, mean, b, SET, True) == "H" for b in R.BATCH_GRID if b < c.b_star)
    assert R.classify("throughput", MODEL, mean, c.b_star, SET, True) == "K"
    assert before < c.b_star


def test_beyond_the_capacity_cap_the_class_is_the_wall():
    mean = 20000.0
    c = R.crossing_batch("throughput", MODEL, mean, SET, False)
    assert c.b_star is not None and c.b_star <= c.b_cap < R.BATCH_GRID[-1]
    assert R.classify("throughput", MODEL, mean, c.b_cap, SET, False) == "K"
    assert R.classify("throughput", MODEL, mean, c.b_cap + 1, SET, False) == "W"
    assert all(R.classify(r, MODEL, mean, c.b_cap + 1, SET, False) == "W" for r in R.RANKING_NAMES)
    # a context that does not fit at batch 1 has no cap and no crossing
    too_long = 2_000_000.0
    assert R.batch_cap(MODEL, too_long) == 0
    assert R.crossing_batch("throughput", MODEL, too_long, SET, False).b_star is None


def test_the_crossing_batch_is_consistent_with_the_decision_context(means):
    mean = means["conversation"]
    n = R.weight_chip_count(ZOO[MODEL], 2.0)
    c = R.crossing_batch("throughput", MODEL, mean, SET, False)
    grid = list(R.BATCH_GRID)
    before = grid[grid.index(c.b_star) - 1]
    c_star = lambda b: rc.decision_context("throughput", MODEL, b, n, SET, 2.0, False)  # noqa: E731
    assert c_star(c.b_star) <= mean < c_star(before)


def test_the_published_scope_gives_hbm_beyond_c3():
    c3 = published_context(ZOO[MODEL], FP8, None)
    context = 2 * c3
    assert R.fits(MODEL, context, 16)
    assert R.classify("throughput", MODEL, context, 16, SET, True) == "H"
    assert R.classify("throughput", MODEL, context, 16, SET, False) == "K"  # the unrestricted grid still has a design that wins
    published = R.crossing_batch("throughput", MODEL, context, SET, True)
    assert published.b_star is None and published.limit == "none up to B_cap"
    assert R.crossing_batch("throughput", MODEL, context, SET, False).b_star is not None


def test_a_model_without_a_crossing_has_none(means):
    c = R.crossing_batch("throughput", "Llama-3-70B", means["conversation"], SET, False)
    assert c.b_star is None and c.b_star_clear is None and c.near_tie is None and c.limit


def test_the_rows_of_the_table(means):
    traffic = [{"trace": "azure-code", "kind": "real", "step_weighted_mean": means["code"]}]
    rows = R.model_rows(MODEL, traffic, None, ("throughput",))
    assert len(rows) == len(rc.CONSTRAINT_SETS) * len(rc.SCOPES)
    row = next(r for r in rows if (r["constraint_set"], r["scope"]) == (SET, "published range"))
    assert row["B_star"] == 81 and row["efficiency"] == "nominal" and row["chips"] == 1
    assert row["class_B16"] == "H" and row["class_B64"] == "H" and row["class_B256"] == "K"


def test_the_trace_rows_give_the_step_weighted_mean_and_the_batch_mean_spread():
    rows = R.trace_rows({"azure-code": R.TRACES["azure-code"]}, {"scenario": 67900.0}, n=200)
    code, scenario = rows
    assert round(code["step_weighted_mean"]) == 2130 and code["requests"] == 8819
    assert code["batch_mean_p5_B256"] < code["batch_mean_p50_B256"] < code["batch_mean_p95_B256"]
    spread = lambda b: code[f"batch_mean_p95_B{b}"] - code[f"batch_mean_p5_B{b}"]  # noqa: E731
    assert spread(256) < spread(64) < spread(16)
    assert scenario["step_weighted_mean"] == 67900.0 and "scenario" in scenario["kind"]
