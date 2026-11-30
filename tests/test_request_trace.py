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


# --- step weighting, batch means and the Mooncake loader ------------------------------------------------------------------


def toy() -> rt.Trace:
    """Request 1: prompt 100, one output token (one step at context 100). Request 2: prompt 200, three output tokens (contexts 200, 201, 202)."""
    return rt.Trace("toy", (100, 200), (1, 3))


def test_step_weighted_mean_of_a_toy_trace():
    assert rt.step_weighted_mean(toy()) == (100 + 200 + 201 + 202) / 4 == 175.75
    assert rt.step_weighted_mean(rt.Trace("one", (500,), (5,))) == 502  # contexts 500 to 504


def test_sampler_draws_the_steps_of_the_trace_and_converges_to_the_exact_mean():
    draws = rt.step_sampler(toy(), 1)(40000)
    assert set(draws) == {100, 200, 201, 202}
    assert abs(sum(draws) / len(draws) - 175.75) < 1.0
    assert rt.step_sampler(toy(), 1)(10) == rt.step_sampler(toy(), 1)(10)  # seeded
    conv = rt.load("conversation")
    mean = rt.step_weighted_mean(conv)
    assert abs(sum(rt.step_sampler(conv, 2)(200000)) / 200000 / mean - 1) < 0.01


def closed_simulation(trace: rt.Trace, batch: int, steps: int, seed: int, every: int = 10, warmup: int = 5000) -> list[float]:
    """Continuous batching with `batch` slots, each refilled at once by a uniformly drawn request (no prefill, no queue): the mean
    context of the slots in every `every`-th step."""
    import random

    rng = random.Random(seed)
    n = len(trace)
    new = lambda: (trace.context_tokens[(i := rng.randrange(n))], trace.generated_tokens[i])  # noqa: E731
    slots = [list(new()) for _ in range(batch)]
    out = []
    for t in range(steps):
        if t >= warmup and t % every == 0:
            out.append(sum(s[0] for s in slots) / batch)
        for s in slots:
            s[0] += 1
            s[1] -= 1
            if s[1] == 0:
                s[:] = new()
    return out


def test_bootstrap_batch_mean_quantiles_match_a_closed_batching_simulation():
    import random

    rng = random.Random(7)
    trace = rt.Trace("random", tuple(rng.randrange(100, 3000) for _ in range(3000)), tuple(1 + int(rng.expovariate(1 / 60)) for _ in range(3000)))
    for batch in (16, 64):
        sim = sorted(closed_simulation(trace, batch, 250000, 11))
        want = [sim[int(q * len(sim))] for q in (0.05, 0.5, 0.95)]
        got = rt.batch_mean_quantiles(trace, batch, 3000, 3)
        assert all(abs(g / w - 1) < 0.03 for g, w in zip(got, want)), (batch, got, want)
        assert got[0] < got[1] < got[2]
    # the spread of the batch mean narrows with the batch
    narrow, wide = rt.batch_mean_quantiles(trace, 256, 500, 3), rt.batch_mean_quantiles(trace, 4, 500, 3)
    assert narrow[2] - narrow[0] < wide[2] - wide[0]


def test_mooncake_loader_reads_the_fields_of_a_two_line_trace(tmp_path):
    (tmp_path / "conversation_trace.jsonl").write_text(
        '{"timestamp": 500, "input_length": 6758, "output_length": 500, "hash_ids": [0, 1]}\n'
        '{"timestamp": 2000, "input_length": 7322, "output_length": 490, "hash_ids": [0, 2]}\n')
    t = rt.load_mooncake("conversation", tmp_path)
    assert (t.service, t.context_tokens, t.generated_tokens, t.arrival_s) == ("mooncake-conversation", (6758, 7322), (500, 490), (0.0, 1.5))
    assert len(t) == 2


def test_mooncake_traces_load():
    sizes = {"conversation": 12031, "toolagent": 23608, "synthetic": 3993}
    for service, n in sizes.items():
        t = rt.load_mooncake(service)
        assert len(t) == n and min(t.generated_tokens) > 0 and len(t.arrival_s) == n
    assert round(rt.step_weighted_mean(rt.load_mooncake("conversation"))) == 13125
    assert round(rt.step_weighted_mean(rt.load_mooncake("toolagent"))) == 12776


def test_littles_law_concurrency():
    t = rt.Trace("steady", (10,) * 11, (100,) * 11, tuple(float(i) for i in range(11)))  # one request per second, 100 tokens each
    assert rt.mean_concurrency(t, 0.05) == 5.0
    assert round(rt.mean_concurrency(rt.load("conversation"), 0.025)) == 29
