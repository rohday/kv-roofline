"""Request lengths of the Azure LLM inference traces (2023), the check of the Phase 3 output-length grid (plan, Sections
2.3 and 10).

The traces (data/azure_traces/, CC-BY 4.0, from github.com/Azure/AzurePublicDataset; Patel et al., 'Splitwise', ISCA
2024) give, for every request of a code-completion and a conversation service sampled over one hour on 16 November
2023 (the dataset description says 11 November; the timestamps say the 16th), the context (prompt) tokens and the
generated tokens.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "azure_traces"
SERVICES = {"code": "AzureLLMInferenceTrace_code.csv", "conversation": "AzureLLMInferenceTrace_conv.csv"}


@dataclass(frozen=True)
class Trace:
    service: str
    context_tokens: tuple[int, ...]
    generated_tokens: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.generated_tokens)


def load(service: str, data: Path = DATA) -> Trace:
    with (data / SERVICES[service]).open(newline="") as f:
        rows = list(csv.DictReader(f))
    return Trace(service, tuple(int(r["ContextTokens"]) for r in rows), tuple(int(r["GeneratedTokens"]) for r in rows))


def quantile(values: tuple[int, ...], q: float) -> int:
    """The value at rank ceil(q n) of the sorted values (q in (0, 1]); the largest value for q = 1."""
    v = sorted(values)
    k = max(1, -(-int(round(q * len(v) * 1e9)) // 10**9))  # ceil(q n) without float noise
    return v[min(k, len(v)) - 1]


def share_at_most(values: tuple[int, ...], limit: float) -> float:
    return sum(1 for x in values if x <= limit) / len(values)
