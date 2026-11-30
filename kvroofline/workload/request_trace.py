"""Request lengths of the Azure LLM inference traces (2023), the check of the Phase 3 output-length grid (plan, Sections
2.3 and 10).

The traces (data/azure_traces/, CC-BY 4.0, from github.com/Azure/AzurePublicDataset; Patel et al., 'Splitwise', ISCA
2024) give, for every request of a code-completion and a conversation service sampled over one hour on 16 November
2023 (the dataset description says 11 November; the timestamps say the 16th), the context (prompt) tokens and the
generated tokens.

The Mooncake traces (data/mooncake_traces/, Apache-2.0, from github.com/kvcache-ai/Mooncake, FAST25-release/traces; Qin et
al., 'Mooncake', FAST 2025) give, for the requests of a conversation and a tool-and-agent service of Kimi and for a synthetic
workload, the arrival time, the input length and the output length.

Step weighting. One decode step of a continuous batch takes one token from each of its B members, so the batch the step sees is
made of requests in proportion to their number of decode steps, not of their number. A request of C prompt tokens and G generated
tokens contributes G steps at contexts C, C + 1, ..., C + G - 1. `step_weighted_mean` is the mean context over all decode steps,
`step_sampler` draws contexts from that distribution, and `batch_mean_quantiles` gives the spread of the mean context of B
concurrent members, which is the context the roofline ratio of a step depends on (the KV bytes of the step are B times it).
"""

from __future__ import annotations

import csv
import json
import random
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime
from itertools import accumulate
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "azure_traces"
SERVICES = {"code": "AzureLLMInferenceTrace_code.csv", "conversation": "AzureLLMInferenceTrace_conv.csv"}
MOONCAKE_DATA = Path(__file__).resolve().parents[2] / "data" / "mooncake_traces"
MOONCAKE_SERVICES = {"conversation": "conversation_trace.jsonl", "toolagent": "toolagent_trace.jsonl", "synthetic": "synthetic_trace.jsonl"}


@dataclass(frozen=True)
class Trace:
    service: str
    context_tokens: tuple[int, ...]
    generated_tokens: tuple[int, ...]
    arrival_s: tuple[float, ...] = ()  # arrival times in seconds from the first request; empty if the loader gives none

    def __len__(self) -> int:
        return len(self.generated_tokens)


def load(service: str, data: Path = DATA) -> Trace:
    with (data / SERVICES[service]).open(newline="") as f:
        rows = list(csv.DictReader(f))
    t = [datetime.fromisoformat(r["TIMESTAMP"][:26] + "+00:00").timestamp() for r in rows]  # 7 fractional digits in the file
    t0 = min(t)
    return Trace(service, tuple(int(r["ContextTokens"]) for r in rows), tuple(int(r["GeneratedTokens"]) for r in rows),
                 tuple(x - t0 for x in t))


def load_mooncake(service: str, data: Path = MOONCAKE_DATA) -> Trace:
    """A Mooncake trace (JSON lines with `timestamp` in ms, `input_length`, `output_length` and `hash_ids`); the service is
    `conversation`, `toolagent` or `synthetic`. The input length is the whole prompt, including the prefix served from the cache."""
    with (data / MOONCAKE_SERVICES[service]).open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    t0 = min(r["timestamp"] for r in rows)
    return Trace(f"mooncake-{service}", tuple(r["input_length"] for r in rows), tuple(r["output_length"] for r in rows),
                 tuple((r["timestamp"] - t0) / 1000 for r in rows))


def step_weighted_mean(trace: Trace) -> float:
    """Mean context over all decode steps: sum over requests of G (C + (G - 1) / 2), divided by the sum of G."""
    total = sum(trace.generated_tokens)
    return sum(g * (c + (g - 1) / 2) for c, g in zip(trace.context_tokens, trace.generated_tokens)) / total


def step_sampler(trace: Trace, seed: int):
    """A function `draw(n)` returning n contexts of decode steps drawn independently: a request with probability proportional to its
    generated tokens G, then a step uniformly among its G steps, at context C + j for j = 0, ..., G - 1."""
    rng = random.Random(seed)
    cumulative = list(accumulate(trace.generated_tokens))

    def draw(n: int) -> list[int]:
        picks = rng.choices(range(len(cumulative)), cum_weights=cumulative, k=n)
        return [trace.context_tokens[i] + int(rng.random() * trace.generated_tokens[i]) for i in picks]

    return draw


def batch_mean_quantiles(trace: Trace, batch: int, n: int, seed: int, qs: tuple[float, ...] = (0.05, 0.5, 0.95)) -> tuple[float, ...]:
    """Quantiles of the mean context of `batch` concurrent requests, over `n` batches of independently drawn step contexts. The members
    of a real batch are not independent over time (a long request stays in the batch), which this ignores; a closed simulation of
    continuous batching gives the same quantiles (tests)."""
    draw = step_sampler(trace, seed)
    means = sorted(sum(draw(batch)) / batch for _ in range(n))
    return tuple(means[min(n - 1, int(q * n))] for q in qs)


def mean_concurrency(trace: Trace, seconds_per_token: float) -> float:
    """Little's law: the mean number of requests in decode if the whole trace is served by one replica at a fixed time per output
    token, arrival rate times mean generated tokens times `seconds_per_token`. An upper bound on the batch of one replica."""
    span = max(trace.arrival_s) - min(trace.arrival_s)
    return (len(trace) - 1) / span * sum(trace.generated_tokens) / len(trace) * seconds_per_token


def quantile(values: tuple[int, ...], q: float) -> int:
    """The value at rank ceil(q n) of the sorted values (q in (0, 1]); the largest value for q = 1."""
    v = sorted(values)
    k = max(1, -(-int(round(q * len(v) * 1e9)) // 10**9))  # ceil(q n) without float noise
    return v[min(k, len(v)) - 1]


def share_at_most(values: tuple[int, ...], limit: float) -> float:
    return sum(1 for x in values if x <= limit) / len(values)
