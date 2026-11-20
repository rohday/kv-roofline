"""Download config.json and the safetensors parameter totals for the Phase 2 models.

For each model, candidate repositories are tried in order (official first, then ungated
mirrors); the first one that serves config.json is used and recorded in _sources.json.

Usage: python scripts/model_configs/fetch.py [OUTDIR]   (default: data/model_configs)
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data" / "model_configs"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "Llama-3.2-1B": ["meta-llama/Llama-3.2-1B", "unsloth/Llama-3.2-1B"],
    "Llama-3.2-3B": ["meta-llama/Llama-3.2-3B", "unsloth/Llama-3.2-3B"],
    "Llama-3-8B": ["meta-llama/Meta-Llama-3-8B", "unsloth/llama-3-8b", "NousResearch/Meta-Llama-3-8B"],
    "Llama-3.1-8B": ["meta-llama/Llama-3.1-8B", "unsloth/Meta-Llama-3.1-8B", "NousResearch/Meta-Llama-3.1-8B"],
    "Llama-3-70B": ["meta-llama/Meta-Llama-3-70B", "unsloth/llama-3-70b", "NousResearch/Meta-Llama-3-70B"],
    "Llama-3.1-70B": ["meta-llama/Llama-3.1-70B", "unsloth/Meta-Llama-3.1-70B", "NousResearch/Meta-Llama-3.1-70B"],
    "Llama-3.1-405B": ["meta-llama/Llama-3.1-405B", "unsloth/Meta-Llama-3.1-405B-Instruct", "NousResearch/Hermes-3-Llama-3.1-405B"],
    "Qwen2.5-14B": ["Qwen/Qwen2.5-14B"],
    "Llama-2-7B": ["meta-llama/Llama-2-7b-hf", "NousResearch/Llama-2-7b-hf"],
    "Phi-3-mini-128K": ["microsoft/Phi-3-mini-128k-instruct"],
    "Mistral-7B-v0.1": ["mistralai/Mistral-7B-v0.1", "unsloth/mistral-7b"],
    "Gemma-2-9B": ["google/gemma-2-9b", "unsloth/gemma-2-9b"],
    "Gemma-3-4B": ["google/gemma-3-4b-pt", "unsloth/gemma-3-4b-pt"],
    "Gemma-3-27B": ["google/gemma-3-27b-pt", "unsloth/gemma-3-27b-pt"],
    "Mixtral-8x7B": ["mistralai/Mixtral-8x7B-v0.1", "unsloth/Mixtral-8x7B-v0.1", "NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO"],
    "Qwen3-30B-A3B": ["Qwen/Qwen3-30B-A3B"],
    "Qwen3-235B-A22B": ["Qwen/Qwen3-235B-A22B"],
    "gpt-oss-120b": ["openai/gpt-oss-120b"],
    "DeepSeek-V2-Lite": ["deepseek-ai/DeepSeek-V2-Lite"],
    "DeepSeek-V3": ["deepseek-ai/DeepSeek-V3"],
    "Jamba-v0.1": ["ai21labs/AI21-Jamba-Mini-1.5", "ai21labs/AI21-Jamba-1.5-Mini", "ai21labs/Jamba-v0.1"],
    "Qwen3-Next-80B-A3B": ["Qwen/Qwen3-Next-80B-A3B-Instruct", "Qwen/Qwen3-Next-80B-A3B-Thinking"],
}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "kv-roofline-config-fetch"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


index = {}
for name, repos in MODELS.items():
    rec = {"tried": []}
    for repo in repos:
        try:
            cfg = json.loads(get(f"https://huggingface.co/{repo}/resolve/main/config.json"))
        except (urllib.error.HTTPError, urllib.error.URLError) as e:
            rec["tried"].append(f"{repo}: {getattr(e, 'code', e)}")
            continue
        rec["repo"] = repo
        try:
            meta = json.loads(get(f"https://huggingface.co/api/models/{repo}?expand[]=safetensors"))
            rec["safetensors"] = meta.get("safetensors")
        except Exception as e:  # noqa: BLE001
            rec["safetensors"] = None
            rec["tried"].append(f"api {repo}: {e}")
        (OUT / f"{name}.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        break
    index[name] = rec
    st = (rec.get("safetensors") or {}).get("total")
    print(f"{name:20s} {rec.get('repo', 'NOT FOUND'):45s} safetensors={st}  tried={rec['tried']}", flush=True)
(OUT / "_sources.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
