"""Concentration of the attention captured by `capture_attention.py`, per layer and head, averaged over the decode steps.

Per step: the attention mass that the oracle top-K tokens (K = 64 to 4,096) and the top-K/16 pages of 16 tokens miss; the
effective number of tokens 1 / sum(w^2); the mass on the first 4 tokens (sinks) and the last 64 and 128 tokens; the
mass on the needle; the power-law exponent alpha of the middle tokens (least squares of log weight on log rank, over linear
and logarithmic ranks); alpha_implied, the exponent at which the analytical shape (4 sinks, 64 recent tokens and middle
tokens with weight ~ rank^-alpha, `kvroofline.workload.attention`) misses as much as the oracle top-1,024 tokens; the mass
missed by the top-K tokens of a KV head chosen on the group-summed attention (`gqa_K`); and the Jaccard similarity of the
top-1,024 tokens and the top-64 pages of consecutive steps. The arrays of the output are [layers, query heads] means over
the steps, except `needle_span`.

    python analyze_attention.py MODEL CONTEXT [ATTN_DIR [OUT_DIR]]

MODEL is the model type of the capture (llama or qwen3), ATTN_DIR the directory of the captures (default attn) and OUT_DIR the
directory of `results_<model>_<context>.npz` (default analysis). CPU only, about 25 s to 2 min per capture.
"""
import sys, os, time
import numpy as np

model, ctx = sys.argv[1], int(sys.argv[2])
ATTN_DIR = sys.argv[3] if len(sys.argv) > 3 else "attn"
OUT_DIR = sys.argv[4] if len(sys.argv) > 4 else "analysis"
z = np.load(f"{ATTN_DIR}/attn_{model}_{ctx}.npz")
ns, ne = [int(x) for x in z["needle_span"]]
steps = sorted(k for k in z.files if k.startswith("step"))
KS = [64, 256, 1024, 2048, 4096]
P = 16
NS, NR = 4, 64
RMAX = 10000
L, H, _ = z["step00"].shape
HKV = 8
G = H // HKV
ALPHA_GRID = np.arange(0.0, 8.0001, 0.01)
RLOG_N = 200


def page_sum(a):                       # a [L,H,T] -> [L,H,ceil(T/P)]
    T = a.shape[-1]
    pad = (-T) % P
    if pad:
        a = np.concatenate([a, np.zeros(a.shape[:-1] + (pad,), a.dtype)], -1)
    return a.reshape(a.shape[:-1] + (-1, P)).sum(-1)


def topk_mask(idx_sorted, k, T):       # idx_sorted [L,H,T] desc order -> bool mask of top-k
    m = np.zeros(idx_sorted.shape[:2] + (T,), bool)
    np.put_along_axis(m, idx_sorted[..., :k], True, -1)
    return m


def jacc(m1, m2):
    inter = (m1 & m2).sum(-1)
    return inter / (m1.sum(-1) + m2.sum(-1) - inter)


def shape_missed_grid(T, s_sink, s_recent, k):
    """Missed mass of the analytical shape (4 sinks uniform, 64 recent uniform, middle
    ~ rank^-alpha) over ALPHA_GRID; top-k by merging groups (all-or-none by group, k >= 68).
    Returns [A, L*H]."""
    M = T - NS - NR
    logr = np.log(np.arange(1, M + 1, dtype=np.float64))
    cum = {}
    def Hj(j):
        j = min(j, M)
        return np.array([np.exp(-a * logr[:j]).sum() for a in ALPHA_GRID])
    HM = Hj(M)
    mid = 1.0 - s_sink - s_recent                                    # [LH]
    best = None
    for a_in in (0, 1):
        for b_in in (0, 1):
            j = k - NS * a_in - NR * b_in
            frac = (Hj(j) / HM)[:, None]                             # [A,1]
            tot = a_in * s_sink[None] + b_in * s_recent[None] + mid[None] * frac
            best = tot if best is None else np.maximum(best, tot)
    return 1.0 - best


out = {}
def acc(name, v):
    out.setdefault(name, []).append(v)

t0 = time.time()
prev = None
for si, key in enumerate(steps):
    W = z[key].astype(np.float64)
    T = W.shape[-1]
    W /= W.sum(-1, keepdims=True)
    idx = np.argsort(-W, axis=-1)                                    # desc
    S = np.take_along_axis(W, idx, -1)
    cs = np.cumsum(S, -1)
    # 1. oracle missed mass (tail sum, accurate for tiny values)
    tail = S[..., ::-1].cumsum(-1)[..., ::-1]                        # tail[..., i] = sum S[i:]
    for k in KS:
        acc(f"oracle_{k}", tail[..., k])
    # Quest-like (page mass)
    PM = page_sum(W)
    pidx = np.argsort(-PM, axis=-1)
    PS = np.take_along_axis(PM, pidx, -1)
    ptail = PS[..., ::-1].cumsum(-1)[..., ::-1]
    for k in KS:
        acc(f"quest_{k}", ptail[..., k // P])
    # 2. N_eff
    acc("neff", 1.0 / (W ** 2).sum(-1))
    # 3. shares
    acc("sink4", W[..., :4].sum(-1))
    acc("rec64", W[..., -64:].sum(-1))
    acc("rec128", W[..., -128:].sum(-1))
    acc("needle", W[..., ns:ne].sum(-1))
    # 4. shape fit
    s_sink = W[..., :NS].sum(-1)
    s_rec = W[..., -NR:].sum(-1)
    mid = W[..., NS:T - NR]
    M = mid.shape[-1]
    ms = -np.sort(-mid, axis=-1)
    R = min(M, RMAX)
    def fit(ranks):
        y = ms[..., ranks - 1]
        valid = y > 0
        x = np.log(ranks.astype(np.float64))[None, None, :] * np.ones_like(y)
        ly = np.log(np.where(valid, y, 1.0))
        n = valid.sum(-1)
        mx = (x * valid).sum(-1) / n; my = (ly * valid).sum(-1) / n
        sxx = (((x - mx[..., None]) ** 2) * valid).sum(-1)
        sxy = (((x - mx[..., None]) * (ly - my[..., None])) * valid).sum(-1)
        syy = (((ly - my[..., None]) ** 2) * valid).sum(-1)
        slope = sxy / sxx
        r2 = sxy ** 2 / (sxx * syy)
        return -slope, r2, 1.0 - n / len(ranks)
    ranks_lin = np.arange(1, R + 1)
    ranks_log = np.unique(np.round(np.logspace(0, np.log10(R), RLOG_N)).astype(int))
    a_lin, r2_lin, z_lin = fit(ranks_lin)
    a_log, r2_log, z_log = fit(ranks_log)
    acc("alpha_lin", a_lin); acc("r2_lin", r2_lin); acc("zerofrac_lin", z_lin)
    acc("alpha_log", a_log); acc("r2_log", r2_log)
    # implied alpha from oracle missed at k=1024
    target = tail[..., 1024].reshape(-1)
    grid = shape_missed_grid(T, s_sink.reshape(-1), s_rec.reshape(-1), 1024)   # [A, LH]
    cond = grid <= target[None]
    ok = cond.any(0)
    first = np.where(ok, np.argmax(cond, axis=0), len(ALPHA_GRID) - 1)
    f1 = np.clip(first, 1, None)
    cols = np.arange(grid.shape[1])
    g0 = grid[f1 - 1, cols]; g1 = grid[f1, cols]
    w = np.clip((g0 - target) / np.maximum(g0 - g1, 1e-18), 0, 1)
    a_imp = ALPHA_GRID[f1 - 1] + w * (ALPHA_GRID[f1] - ALPHA_GRID[f1 - 1])
    a_imp = np.where(first == 0, 0.0, a_imp)
    acc("alpha_implied", a_imp.reshape(L, H))
    acc("alpha_implied_cliphi", (~ok).reshape(L, H).astype(float))
    acc("alpha_implied_cliplo", (first == 0).reshape(L, H).astype(float))
    # shape-model missed mass at the fitted (LSQ) alpha, for comparison with measured
    # (computed from the same grid by nearest alpha)
    gi = np.clip(np.round(a_lin.reshape(-1) / 0.01).astype(int), 0, len(ALPHA_GRID) - 1)
    acc("model_missed1024_at_alpha_lin", grid[gi, cols].reshape(L, H))
    # 6. grouped (GQA) view
    Wg = W.reshape(L, HKV, G, T)
    gsum = Wg.sum(2)                                                 # [L,HKV,T]
    gidx = np.argsort(-gsum, axis=-1)
    for k in KS:
        sel = np.zeros((L, HKV, T), bool)
        np.put_along_axis(sel, gidx[..., :k], True, -1)
        cov = (Wg * sel[:, :, None, :]).sum(-1)                      # [L,HKV,G]
        acc(f"gqa_{k}", (1.0 - cov).reshape(L, H))
    # 5. stability
    m_tok = topk_mask(idx, 1024, T)
    m_pg = topk_mask(pidx, 64, PM.shape[-1])
    if prev is not None:
        pt, pp = prev
        pt2 = np.concatenate([pt, np.zeros(pt.shape[:2] + (1,), bool)], -1)
        acc("jac_tok1024", jacc(pt2, m_tok))
        pp2 = np.zeros_like(m_pg); pp2[..., :pp.shape[-1]] = pp
        acc("jac_page64", jacc(pp2, m_pg))
    prev = (m_tok, m_pg)
    print(f"{model} {ctx} {key} T={T} t={time.time()-t0:.0f}s", flush=True)

res = {k: np.mean(np.stack(v), 0).reshape(L, H) for k, v in out.items()}
for k in ("oracle_1024", "quest_1024", "alpha_lin", "neff"):
    res["stepmedian_" + k] = np.array([np.median(x) for x in out[k]])
res["needle_span"] = np.array([ns, ne])
os.makedirs(OUT_DIR, exist_ok=True)
np.savez(f"{OUT_DIR}/results_{model}_{ctx}.npz", **res)
print("done", time.time() - t0)
