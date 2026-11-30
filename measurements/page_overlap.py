"""Overlap of the oracle page selections of consecutive decode steps, from the attention captured by `capture_attention.py`.

For each decode step the attention mass of every 16-token page is summed per query head ("qh" view) and, over the query
heads that share a KV head, per KV head ("kv" view). The selection S_t is the set of the K/16 pages of largest mass, for K =
1,024, 2,048 and 4,096 tokens (the oracle top-K pages, not the min/max rule of Quest). The overlap with the last n steps is

    o_n(t) = |S_t intersect (S_(t-1) union ... union S_(t-n))| / |S_t|,   n = 1, 2, 4.

The output file holds, per view, budget and n, the array o of shape [steps with n predecessors, layers, heads], and the token
ids the model generated (`gen_ids`), which `summarize.py` needs to keep the answer steps. Layers 0 and 1 are kept in the
arrays; `summarize.py` leaves them out. Runs on the CPU, under a minute per capture.

    python page_overlap.py attn_llama_32768.npz overlap_llama_32768.npz

Arguments: the capture written by `capture_attention.py` and the file to write.
"""

import sys
import time

import numpy as np

PAGE = 16  # tokens per page
KV_HEADS = 8  # both captured models
BUDGETS = (1024, 2048, 4096)  # tokens
BACK = (1, 2, 4)  # number of earlier steps in the union


def main(capture: str, out: str) -> None:
    z = np.load(capture)
    steps = sorted(k for k in z.files if k.startswith("step"))
    ctx = int(z[steps[0]].shape[-1]) - 1  # the first decode step sees the prompt and its own token
    max_pages = (ctx + len(steps) + PAGE - 1) // PAGE + 1
    history = {}  # (view, budget) -> selections of the last steps, [layers, heads, max_pages] booleans, newest last
    overlap = {}
    t0 = time.time()
    for key in steps:
        w = z[key].astype(np.float32)  # [layers, query heads, tokens]
        n_layers, n_heads, n_tokens = w.shape
        w = np.concatenate([w, np.zeros((n_layers, n_heads, -n_tokens % PAGE), np.float32)], -1)
        mass = w.reshape(n_layers, n_heads, -1, PAGE).sum(-1)  # [layers, query heads, pages]
        n_pages = mass.shape[-1]
        views = {"qh": mass, "kv": mass.reshape(n_layers, KV_HEADS, n_heads // KV_HEADS, n_pages).sum(2)}
        for view, m in views.items():
            for budget in BUDGETS:
                k = budget // PAGE
                chosen = np.argpartition(-m, k - 1, axis=-1)[..., :k]
                selected = np.zeros(m.shape[:2] + (max_pages,), bool)
                np.put_along_axis(selected, chosen, True, -1)
                past = history.setdefault((view, budget), [])
                for n in BACK:
                    if len(past) >= n:
                        earlier = np.zeros_like(selected)
                        for s in past[-n:]:
                            earlier |= s
                        overlap.setdefault(f"o_{view}_{budget}_n{n}", []).append((selected & earlier).sum(-1) / k)
                past.append(selected)
                del past[:-max(BACK)]
        print(capture, key, f"{time.time() - t0:.0f} s", flush=True)
    arrays = {name: np.stack(v) for name, v in overlap.items()}
    np.savez(out, gen_ids=z["gen_ids"], **arrays)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
