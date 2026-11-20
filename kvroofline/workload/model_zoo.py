"""The models of Phase 2 (Phase 2 plan, Section 2.1), built from the sourced config.json files.

The configurations are in `data/model_configs/` (sources in `_sources.json`, fetched by
`scripts/model_configs/fetch.py`). Llama-3-8B and Llama-3-70B are the objects of
`model_params`, whose rounded parameter counts (8.03B and 70.6B, from the model cards) every
Phase 0 and Phase 1 result uses; the counts computed from their configurations differ by less
than 0.1%.

    from kvroofline.workload.model_zoo import ZOO, load_model
    ZOO["DeepSeek-V3"]            # every Phase 2 model, by name
    load_model("Llama-3.1-8B")    # any configuration in data/model_configs/
"""

import json
from functools import cache
from pathlib import Path

from kvroofline.workload.hf_config import model_from_hf_config
from kvroofline.workload.model_params import LLAMA3_8B, LLAMA3_70B, ModelConfig

CONFIG_DIR = Path(__file__).resolve().parents[2] / "data" / "model_configs"

# Phase 2 plan, Section 2.1, in the order of the plan
PHASE2_MODELS = (
    "Llama-3.2-1B", "Llama-3.2-3B", "Llama-3-8B", "Llama-3-70B", "Llama-3.1-405B", "Qwen2.5-14B",
    "Llama-2-7B", "Phi-3-mini-128K",
    "Mistral-7B-v0.1", "Gemma-2-9B", "Gemma-3-4B", "Gemma-3-27B",
    "Mixtral-8x7B", "Qwen3-30B-A3B", "Qwen3-235B-A22B", "gpt-oss-120b",
    "DeepSeek-V2-Lite", "DeepSeek-V3",
    "Jamba-v0.1", "Qwen3-Next-80B-A3B",
)
EXISTING = {LLAMA3_8B.name: LLAMA3_8B, LLAMA3_70B.name: LLAMA3_70B}


def config_path(name: str) -> Path:
    return CONFIG_DIR / f"{name}.json"


def read_config(name: str) -> dict:
    path = config_path(name)
    if not path.exists():
        raise KeyError(f"no configuration {path.name} in {CONFIG_DIR}")
    return json.loads(path.read_text(encoding="utf-8"))


@cache
def load_model(name: str, state_bytes_per_elem: float = 2.0) -> ModelConfig:
    """The model of `name`, built from its config.json (the existing object for Llama-3-8B and Llama-3-70B)."""
    if name in EXISTING:
        return EXISTING[name]
    return model_from_hf_config(name, read_config(name), state_bytes_per_elem)


class _Zoo(dict):
    """Name -> ModelConfig for the Phase 2 models, built on first access."""

    def __missing__(self, name: str) -> ModelConfig:
        if name not in PHASE2_MODELS:
            raise KeyError(f"{name!r} is not a Phase 2 model; use load_model for other configurations")
        model = self[name] = load_model(name)
        return model

    def all(self) -> dict[str, ModelConfig]:
        return {n: self[n] for n in PHASE2_MODELS}


ZOO = _Zoo()
