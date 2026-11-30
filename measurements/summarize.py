"""Write `data/measurements/page_overlap.csv` and `data/measurements/attention_concentration.csv` from the arrays of
`page_overlap.py` and `analyze_attention.py`.

    python summarize.py OVERLAP_DIR ANALYSIS_DIR [OUT_DIR]

OVERLAP_DIR holds `overlap_<model>_<context>.npz` and ANALYSIS_DIR `results_<model>_<context>.npz` for the models llama
(unsloth/Llama-3.2-3B-Instruct) and qwen3 (Qwen/Qwen3-4B) at 8,192 and 32,768 tokens; OUT_DIR defaults to
`data/measurements` of the repository. Needs numpy only; the raw captures are not read.

Selection of the values (columns of `page_overlap.csv`):
- Layers 0 and 1, which Quest leaves dense, are left out; heads are the query heads ("qh") or the KV heads ("kv").
- `mean_o` is the mean over the used steps, layers and heads; `ci_low` and `ci_high` the 2.5th and 97.5th percentiles of
  2,000 bootstrap resamples (seed 0) of the used steps; `head_p10`, `head_p50` and `head_p90` the percentiles over (layer, head)
  of the mean over steps; `layer_median_min` and `layer_median_max` the smallest and largest per-layer median of that mean.
- The steps are those whose input token is part of the answer: Llama emits an end-of-turn token after 10 tokens and then
  repeats a header token, whose selections repeat, so its steps from the first special token on are dropped (9 of 15 steps
  for n = 1); Qwen3 emits none, so all steps are used. `flags` says which.
- `headline` marks the rows the figure and the text quote: the Quest token budget of 2,048, n = 1, both views and contexts.
"""

import csv
import sys
from pathlib import Path

import numpy as np

MODELS = {"llama": "unsloth/Llama-3.2-3B-Instruct", "qwen3": "Qwen/Qwen3-4B"}
CONTEXTS = (8192, 32768)
BUDGETS = (1024, 2048, 4096)
VIEWS = ("qh", "kv")
BACK = (1, 2, 4)
HEADLINE_BUDGET = 2048
DENSE_LAYERS = 2
SPECIAL_TOKENS = {128001, 128006, 128007, 128009, 151645}  # Llama 3 end-of-text, header start, header end, end-of-turn; Qwen3 <|im_end|>
BOOTSTRAP = 2000
ALPHA_THRESHOLDS = (1.43, 1.61)  # alpha at which the Phase 0 attention model misses 1% at 1K tokens


def answer_steps(gen_ids: np.ndarray, n_back: int, n_entries: int) -> list[int]:
    """Entries of an overlap array whose current step has an input token before the first special token: entry j is the
    step j + n_back."""
    special = [i for i, t in enumerate(gen_ids) if int(t) in SPECIAL_TOKENS]
    first = special[0] if special else len(gen_ids)
    return [j for j in range(n_entries) if j + n_back < first]


def overlap_rows(overlap_dir: Path) -> list[dict]:
    rng = np.random.default_rng(0)
    rows = []
    for model, hf_id in MODELS.items():
        for context in CONTEXTS:
            z = np.load(overlap_dir / f"overlap_{model}_{context}.npz")
            for budget in BUDGETS:
                for view in VIEWS:
                    for n in BACK:
                        o = z[f"o_{view}_{budget}_n{n}"][:, DENSE_LAYERS:, :]  # [steps, layers, heads]
                        keep = answer_steps(z["gen_ids"], n, o.shape[0])
                        restricted = len(keep) < o.shape[0]
                        o = o[keep]
                        per_head = o.mean(0)  # [layers, heads]
                        per_step = o.reshape(len(keep), -1).mean(1)
                        boot = [rng.choice(per_step, len(per_step)).mean() for _ in range(BOOTSTRAP)]
                        p10, p50, p90 = np.percentile(per_head.ravel(), [10, 50, 90])
                        layer_median = np.median(per_head, axis=1)
                        rows.append({
                            "model": hf_id, "context": context, "budget": budget, "view": view, "n": n, "steps": len(keep),
                            "mean_o": o.mean(), "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                            "head_p10": p10, "head_p50": p50, "head_p90": p90,
                            "layer_median_min": layer_median.min(), "layer_median_max": layer_median.max(),
                            "headline": n == 1 and budget == HEADLINE_BUDGET,
                            "flags": "layers_0_1_excluded;" + ("answer_steps_only" if restricted else "all_steps"),
                        })
    return rows


def concentration_rows(analysis_dir: Path) -> list[dict]:
    rows = []
    for model, hf_id in MODELS.items():
        for context in CONTEXTS:
            z = np.load(analysis_dir / f"results_{model}_{context}.npz")

            def heads(key):
                return z[key][DENSE_LAYERS:].ravel()

            row = {"model": hf_id, "context": context}
            for kind, prefix in (("token", "oracle"), ("page", "quest")):
                for k in (1024, 2048):
                    missed = heads(f"{prefix}_{k}") * 100
                    row[f"missed_{kind}_{k // 1024}k_median_pct"] = np.median(missed)
                    row[f"missed_{kind}_{k // 1024}k_p90_pct"] = np.percentile(missed, 90)
            alpha = heads("alpha_implied")
            row["alpha_implied_median"] = np.median(alpha)
            for t in ALPHA_THRESHOLDS:
                row[f"share_alpha_ge_{str(t).replace('.', '_')}"] = np.mean(alpha >= t)
            row["share_alpha_at_grid_limit"] = np.mean(heads("alpha_implied_cliphi") > 0)
            row["neff_median"] = np.median(heads("neff"))
            row["sink4_median"] = np.median(heads("sink4"))
            row["rec64_median"] = np.median(heads("rec64"))
            row["flags"] = "layers_0_1_excluded;all_steps"
            rows.append(row)
    return rows


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    print(f"wrote {path} ({len(rows)} rows)")


def main(overlap_dir: str, analysis_dir: str, out_dir: str | None = None) -> None:
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "data" / "measurements"
    write(out / "page_overlap.csv", overlap_rows(Path(overlap_dir)))
    write(out / "attention_concentration.csv", concentration_rows(Path(analysis_dir)))


if __name__ == "__main__":
    if not 3 <= len(sys.argv) <= 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
