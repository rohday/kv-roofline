"""Azure LLM inference traces: the check of the Phase 3 output-length grid."""

from kvroofline.workload import request_trace as rt


def test_traces_load():
    code, conv = rt.load("code"), rt.load("conversation")
    assert len(code) == 8819 and len(conv) == 19366
    assert len(code.context_tokens) == len(code)
    assert min(code.generated_tokens) > 0 and min(conv.generated_tokens) > 0


def test_quantiles_and_shares():
    v = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    assert rt.quantile(v, 0.5) == 5 and rt.quantile(v, 0.9) == 9 and rt.quantile(v, 1.0) == 10
    assert rt.share_at_most(v, 3) == 0.3
    conv = rt.load("conversation")
    assert max(conv.generated_tokens) == 1000  # the longest conversation output
    assert rt.share_at_most(conv.generated_tokens, 1024) == 1.0
