"""Published KV-compression range, used to label designs (not to predict accuracy).

Accuracy is an input range. Each design is labelled by whether its KV compression lies inside the
range that published methods reach with a small accuracy loss. Nothing is fitted or extrapolated
beyond the monotonicity assumption stated below.

Framing. The range is a frontier over methods: the best compression that ANY published method
reaches at a given context. A label says that some published method reaches that compression at
that context with small loss; it does not say that the method named in the design (KIVI-style
quantization, Quest-style sparsity) does. For example, INT2-KIVI (3 stored bits) can be "within"
because KVQuant reaches 2.33 stored bits, although KIVI-2 itself loses more on some benchmarks.

Evidence. `EVIDENCE` holds the points derived from the extracted accuracy tables (published
KIVI, Quest, Yuan et al., Zheng et al. rows and 13 further sources), and the Phase 2 points (FP8
KV caches and the architecture families; Phase 2 plan, Section 6). Derivation rule:

1. Rows with a retention value (score / full-precision score), a long-context benchmark (LongBench,
   needle and passkey retrieval, RULER, InfiniteBench, SCBench; BABILong for the Phase 2 points)
   and a model of a family in `FAMILIES` are kept. The families: llama-like (Llama, Mistral,
   LongChat), qwen-like (dense Qwen), mla (multi-head latent attention: DeepSeek, Moonlight), moe
   (mixture of experts with grouped-query attention: Mixtral, Qwen MoE, gpt-oss), local-global
   (interleaved sliding-window and global layers: Gemma) and hybrid (attention mixed with recurrent
   or linear-attention layers: the Qwen3.5 and Qwen3-Next layout, Jamba).
2. The context is the stated length; aggregated ranges use their minimum; rows whose length is only
   a truncation cap, unknown, or a range without a stated minimum are dropped. It is rounded down to
   the sweep grid 2048 * 2**k (5 % tolerance, so that 2000 maps to 2048).
3. A setting is (method, nominal bits) for quantization and (method, token budget) for sparsity.
   Quantization is described by stored bits per element including group metadata (KIVI group 32:
   bits + 1; KVQuant, CommVQ and QJL as printed in their tables). Sparsity is described by the
   number of attended tokens, as published; exact top-k (oracle), RocketKV (permanent eviction) and
   MagicPIG (no token budget) are not counted.
4. The loss measure is the benchmark average, for every setting. For each source, benchmark and
   model, the source's own average row is used where it prints one (RULER average, LongBench
   average, SCBench AVG, InfiniteBench average). Otherwise: needle and passkey retrieval give one
   value per context length (mean of the rows in a context bucket), and per-task benchmarks give the
   mean retention over their tasks, placed at the smallest context bucket among those tasks. Tasks
   are never ranked individually.
5. Per (setting, family, context bucket) the lowest benchmark average over sources, models and
   benchmarks is taken. `Extent.max_context` is the largest bucket whose lowest average is at least
   the threshold (0.98 or 0.95); `lowest` and `median` summarize the averages in that bucket. Buckets
   below the extent may fail (noted in the comments), so the extent is not a guarantee at shorter
   contexts.

Matching. A design is covered by evidence at the same or a MORE aggressive setting (stored bits at
most the design's; token budget at most the design's) at an evidence context at least the design's.
This assumes that a less aggressive setting loses no more accuracy than a more aggressive one, which
is not guaranteed across methods or models. Published token budgets are compared with the design's
token budget, not with `kv_read_fraction`, which also counts Quest page metadata and dense layers.

Phase 2 points. Each was checked against the arXiv HTML of its source (table values, context,
setting). Rows found but not used: DeepSeek Sparse Attention (DeepSeek-V3.2, arXiv 2512.02556; no
long-context score pair), LongCat sparse attention (arXiv 2608.01662; no context length), SANTA++
(arXiv 2609.35629; per-head budgets whose union reads 56-102 % of the cache), MHA2MLA (arXiv
2502.14837; MHA models converted to MLA, 2K-4K, stored bits not stated), BitDecoding FP8 rows
(arXiv 2611.09825; no context length), Minima-KV (arXiv 2608.23834; aggregate bits not tied to the
evaluated configuration, baseline KV precision not stated), eviction results stated as a kept
fraction (SnapKV on Mixtral, LaProx, MoEZip and others), LongBench rows with only a truncation cap,
and token budgets far above the sweep's (Coarse Semantic Blocks, arXiv 2611.04313: L/16 tokens).
Lossy Phase 2 settings not listed: every 2-bit method on gpt-oss-20b (NOVA-KV 2.41 bits: 0.94 at
8K to 0.67 at 128K; scalar INT3 0.84 at 8K), RTN, QuaRot, KVarN and OSCAR 2-bit on the MLA latent
(0.36 to 0.80 at 16K on DeepSeek-V2-Lite) and Quest-2752 on Qwen3-30B-A3B (0.82 at 128K). A family
is an architecture class: evidence on one member (gpt-oss-20b, Gemma-4-31B, Qwen3.5) stands for
the others (gpt-oss-120b and Mixtral, Gemma-2 and Gemma-3, Qwen3-Next and Jamba). This is a
transfer assumption, like llama-like evidence on 7-8B models standing for Llama-3-70B. The
direct-evidence sensitivity case (`transfer=False`; `python -m kvroofline.dse.phase2
--direct-evidence`) counts only evidence measured on the design's model itself (`EvidencePoint.models`).

Limitations. The tables were transcribed from fetched page text and were not checked against the
PDFs. KIVI Tables 8-10 and Yuan et al. Tables 6-8 describe the same models and settings and are not
independent (all their LongBench rows are cap-only and dropped here). Benchmark averages hide task
variation: the combined result has a worst task of 0.831 (Llama-3.1-8B-Instruct) and 0.921
(Qwen2.5-14B-1M). Retention depends on model and benchmark (KVQuant reports KIVI-2 at 0.68-0.76 on
Llama-2-7B-32K passkey, while the KIVI paper reports 1.0 on Llama-3-8B-Instruct needle retrieval).
Almost all evidence is for 7-14B models; 70B-class evidence is limited to Llama-2-70B-32K passkey
(KVQuant). Settings that were tested and never reached 0.95 at any context are not listed: KIVI-2 on
Qwen-like models (0.74 at 16K), TurboQuant 3 and 4 bits (0.86, 0.87 at 2K), CommVQ, VQLLM, KIVI-1
and 1-bit KVQuant at 128K (0.05 to 0.88), Quest-256 and Quest-512, SparQ with 1024 tokens or fewer,
Quest-2458 and DoubleSparse-2458 on Llama-like models (0.93, 0.92 at 32K), Quest-2000 at 128K (0.77)
and RetrievalAttention-2640 at 128K (0.80).
"""

from dataclasses import dataclass
from typing import NamedTuple

from kvroofline.workload.kv_formats import KVFormat
from kvroofline.workload.sparsity import QuestSparsity

FAMILIES = ("llama-like", "qwen-like", "mla", "moe", "local-global", "hybrid")
DEFAULT_FAMILY = "llama-like"
MIN_RETENTIONS = (0.98, 0.95)
DEFAULT_MIN_RETENTION = 0.98
LABELS = ("uncompressed", "within", "beyond-context", "untested-combination", "no-evidence")


class Extent(NamedTuple):
    """Largest evidence context (tokens) at a retention threshold, with the retention seen there."""

    max_context: int | None
    lowest: float | None  # lowest benchmark average in that context bucket
    median: float | None


@dataclass(frozen=True)
class EvidencePoint:
    kind: str  # "quant", "sparse" or "combined"
    method: str
    setting: str
    bits_effective: float | None  # stored bits per element incl. metadata; None for sparsity
    token_budget: int | None  # attended tokens; None for quantization
    family: str
    at_098: Extent
    at_095: Extent
    # Models the point was measured on, by base model: an instruct or long-context fine-tune counts as its base
    # (Llama-3-8B-1M as Llama-3-8B, LongChat-7B-v1.5-32K as Llama-2-7B); a separate release does not (Mistral-7B-v0.2
    # is not Mistral-7B-v0.1). Used by the direct-evidence sensitivity case (`transfer=False`).
    models: tuple[str, ...] = ()

    def extent(self, min_retention: float) -> Extent:
        return self.at_098 if min_retention == 0.98 else self.at_095


# Derived from accuracy-split/data/published_points.csv and data/review/kv_points.csv.
# Token budgets of the Self-Indexing points are 7.5 % of 32,768 tokens (2,458) and the ShadowKV
# budget is 1.56 % of 131,072 tokens (2,045); the papers print the percentages.
EVIDENCE: tuple[EvidencePoint, ...] = (
    # SelfIndex-2bit+2458 [llama-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Llama-3.1-8B-Instruct
    #   benchmarks: RULER; sources: Self-Indexing KVCache (arXiv 2603.14224) Table 2
    EvidencePoint("combined", "SelfIndex-2bit", "SelfIndex-2bit+2458", 2.0, 2458, "llama-like",
                  Extent(32768, 0.982, 0.982), Extent(32768, 0.982, 0.982),
                  ("Llama-3.1-8B",)),
    # SelfIndex-2bit+2458 [qwen-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Qwen2.5-14B-1M
    #   benchmarks: RULER; sources: Self-Indexing KVCache (arXiv 2603.14224) Table 2
    EvidencePoint("combined", "SelfIndex-2bit", "SelfIndex-2bit+2458", 2.0, 2458, "qwen-like",
                  Extent(32768, 0.987, 0.987), Extent(32768, 0.987, 0.987),
                  ("Qwen2.5-14B",)),
    # KIVI-2 [llama-like]: limiting bucket 65536 tokens, n=1 benchmark averages, models: Llama-3-8B-ProLong-512k-Instruct
    #   benchmarks: RULER; sources: Outlier Tokens Tracing (arXiv 2505.10938) Table 5
    #   buckets below the extent that fail: 0.98 -> [], 0.95 -> [2048, 4096, 8192, 16384, 32768]
    EvidencePoint("quant", "KIVI", "KIVI-2", 3.0, None, "llama-like",
                  Extent(None, None, None), Extent(65536, 0.959, 0.959),
                  ("Llama-3-8B",)),
    # KIVI-3 [llama-like]: limiting bucket 4096 tokens, n=2 benchmark averages, models: Llama-3.1-8B, Llama-3.2-3B
    #   benchmarks: RULER-MV; sources: Zheng et al. (ICCAD 2026) Section 4.2
    EvidencePoint("quant", "KIVI", "KIVI-3", 4.0, None, "llama-like",
                  Extent(None, None, None), Extent(4096, 0.955, 0.974),
                  ("Llama-3.1-8B", "Llama-3.2-3B")),
    # KIVI-3 [qwen-like]: limiting bucket 4096 tokens, n=1 benchmark averages, models: Qwen2.5-14B
    #   benchmarks: RULER-MV; sources: Zheng et al. (ICCAD 2026) Section 4.2
    EvidencePoint("quant", "KIVI", "KIVI-3", 4.0, None, "qwen-like",
                  Extent(4096, 0.992, 0.992), Extent(4096, 0.992, 0.992),
                  ("Qwen2.5-14B",)),
    # KIVI-4 [llama-like]: limiting bucket 16384 tokens, n=2 benchmark averages, models: Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.2
    #   benchmarks: NIAH; sources: KIVI (Liu et al., ICML 2024) Figure 4
    EvidencePoint("quant", "KIVI", "KIVI-4", 5.0, None, "llama-like",
                  Extent(16384, 1.000, 1.000), Extent(16384, 1.000, 1.000),
                  ("Llama-3-8B", "Mistral-7B-v0.2")),
    # KIVI-4 [qwen-like]: limiting bucket 4096 tokens, n=1 benchmark averages, models: Qwen2.5-14B
    #   benchmarks: RULER-MV; sources: Zheng et al. (ICCAD 2026) Table 2
    EvidencePoint("quant", "KIVI", "KIVI-4", 5.0, None, "qwen-like",
                  Extent(4096, 0.994, 0.994), Extent(4096, 0.994, 0.994),
                  ("Qwen2.5-14B",)),
    # KVQuant-nuq2 [llama-like]: limiting bucket 16384 tokens, n=2 benchmark averages, models: Llama-2-70B-32K, Llama-2-7B-32K
    #   benchmarks: passkey; sources: KVQuant (arXiv 2401.18079) Table 2
    #   buckets below the extent that fail: 0.98 -> [8192], 0.95 -> []
    EvidencePoint("quant", "KVQuant", "KVQuant-nuq2", 2.33, None, "llama-like",
                  Extent(16384, 1.000, 1.000), Extent(16384, 1.000, 1.000),
                  ("Llama-2-7B", "Llama-2-70B")),
    # KVQuant-nuq3 [llama-like]: limiting bucket 32768 tokens, n=2 benchmark averages, models: Llama-2-70B-32K, Llama-2-7B-32K
    #   benchmarks: passkey; sources: KVQuant (arXiv 2401.18079) Table 2
    EvidencePoint("quant", "KVQuant", "KVQuant-nuq3", 3.33, None, "llama-like",
                  Extent(32768, 1.000, 1.000), Extent(32768, 1.000, 1.000),
                  ("Llama-2-7B", "Llama-2-70B")),
    # KVQuant-nuq4 [llama-like]: limiting bucket 32768 tokens, n=2 benchmark averages, models: Llama-2-70B-32K, Llama-2-7B-32K
    #   benchmarks: passkey; sources: KVQuant (arXiv 2401.18079) Table 2
    EvidencePoint("quant", "KVQuant", "KVQuant-nuq4", 4.33, None, "llama-like",
                  Extent(32768, 1.000, 1.000), Extent(32768, 1.000, 1.000),
                  ("Llama-2-7B", "Llama-2-70B")),
    # OTT-2 [llama-like]: limiting bucket 65536 tokens, n=1 benchmark averages, models: Llama-3-8B-ProLong-512k-Instruct
    #   benchmarks: RULER; sources: Outlier Tokens Tracing (arXiv 2505.10938) Table 5
    EvidencePoint("quant", "OTT", "OTT-2", 3.0, None, "llama-like",
                  Extent(None, None, None), Extent(65536, 0.972, 0.972),
                  ("Llama-3-8B",)),
    # DoubleSparse-2458 [qwen-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Qwen2.5-14B-1M
    #   benchmarks: RULER; sources: Self-Indexing KVCache (arXiv 2603.14224) Table 2
    EvidencePoint("sparse", "DoubleSparse", "DoubleSparse-2458", None, 2458, "qwen-like",
                  Extent(32768, 0.981, 0.981), Extent(32768, 0.981, 0.981),
                  ("Qwen2.5-14B",)),
    # Quest-1024 [llama-like]: limiting bucket 4096 tokens, n=1 benchmark averages, models: LongChat-7B-v1.5-32K
    #   benchmarks: LongBench; sources: Quest (Tang et al., ICML 2024) Figure 7
    EvidencePoint("sparse", "Quest", "Quest-1024", None, 1024, "llama-like",
                  Extent(4096, 0.984, 0.984), Extent(4096, 0.984, 0.984),
                  ("Llama-2-7B",)),
    # Quest-2048 [llama-like]: limiting bucket 4096 tokens, n=1 benchmark averages, models: LongChat-7B-v1.5-32K
    #   benchmarks: LongBench; sources: Quest (Tang et al., ICML 2024) Figure 7
    EvidencePoint("sparse", "Quest", "Quest-2048", None, 2048, "llama-like",
                  Extent(4096, 1.023, 1.023), Extent(4096, 1.023, 1.023),
                  ("Llama-2-7B",)),
    # Quest-2458 [qwen-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Qwen2.5-14B-1M
    #   benchmarks: RULER; sources: Self-Indexing KVCache (arXiv 2603.14224) Table 2
    EvidencePoint("sparse", "Quest", "Quest-2458", None, 2458, "qwen-like",
                  Extent(32768, 0.985, 0.985), Extent(32768, 0.985, 0.985),
                  ("Qwen2.5-14B",)),
    # Quest-4096 [llama-like]: limiting bucket 8192 tokens, n=1 benchmark averages, models: Llama-3.1-8B-Instruct
    #   benchmarks: RULER; sources: RaBitQCache (arXiv 2606.31519) Appendix E.3
    EvidencePoint("sparse", "Quest", "Quest-4096", None, 4096, "llama-like",
                  Extent(8192, 0.997, 0.997), Extent(16384, 0.972, 0.986),
                  ("Llama-3.1-8B",)),
    # RetrievalAttention-740 [llama-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Llama-3-8B-262K
    #   benchmarks: RULER; sources: RetrievalAttention (arXiv 2409.10516) Table 3
    #   buckets below the extent that fail: 0.98 -> [8192, 16384], 0.95 -> []
    EvidencePoint("sparse", "RetrievalAttention", "RetrievalAttention-740", None, 740, "llama-like",
                  Extent(32768, 0.996, 0.996), Extent(65536, 0.976, 0.976),
                  ("Llama-3-8B",)),
    # SelfIndex-16bit-2458 [llama-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Llama-3.1-8B-Instruct
    #   benchmarks: RULER; sources: Self-Indexing KVCache (arXiv 2603.14224) Table 2
    EvidencePoint("sparse", "SelfIndex-16bit", "SelfIndex-16bit-2458", None, 2458, "llama-like",
                  Extent(32768, 0.985, 0.985), Extent(32768, 0.985, 0.985),
                  ("Llama-3.1-8B",)),
    # SelfIndex-16bit-2458 [qwen-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Qwen2.5-14B-1M
    #   benchmarks: RULER; sources: Self-Indexing KVCache (arXiv 2603.14224) Table 2
    EvidencePoint("sparse", "SelfIndex-16bit", "SelfIndex-16bit-2458", None, 2458, "qwen-like",
                  Extent(32768, 0.999, 0.999), Extent(32768, 0.999, 0.999),
                  ("Qwen2.5-14B",)),
    # ShadowKV-2045 [llama-like]: limiting bucket 131072 tokens, n=2 benchmark averages, models: Llama-3-8B-1M, Llama-3.1-8B
    #   benchmarks: RULER; sources: ShadowKV (arXiv 2410.21465) Table 1
    EvidencePoint("sparse", "ShadowKV", "ShadowKV-2045", None, 2045, "llama-like",
                  Extent(None, None, None), Extent(131072, 0.977, 0.990),
                  ("Llama-3-8B", "Llama-3.1-8B")),
    # SparQ-2048 [llama-like]: limiting bucket 16384 tokens, n=1 benchmark averages, models: Llama-3.1-8B-Instruct
    #   benchmarks: RULER; sources: RocketKV (arXiv 2502.14051) RULER table (Llama3.1-8B-Ins, 16K)
    EvidencePoint("sparse", "SparQ", "SparQ-2048", None, 2048, "llama-like",
                  Extent(16384, 1.008, 1.008), Extent(16384, 1.008, 1.008),
                  ("Llama-3.1-8B",)),
    # SparQ-4096 [llama-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Llama-3.1-8B-Instruct
    #   benchmarks: RULER; sources: RocketKV (arXiv 2502.14051) RULER table (Llama3.1-8B-Ins, 32K)
    EvidencePoint("sparse", "SparQ", "SparQ-4096", None, 4096, "llama-like",
                  Extent(32768, 1.004, 1.004), Extent(32768, 1.004, 1.004),
                  ("Llama-3.1-8B",)),
    # --- Phase 2 points (Phase 2 plan, Section 6) ----------------------------------------------------------------------
    # FP8-KV [llama-like]: n=2 benchmark averages, models: Llama-3.1-8B-Instruct, Llama-3-8B-1M
    #   RULER 32K: 86.1 BF16, -1.2 FP8 (0.986); FlagRot (arXiv 2611.03992) Table 22, vLLM FP8 cache (per-tensor scale)
    #   RULER 128K: 84.94 FP8 E5M2 vs 86.68 BF16 (0.9799, below 0.98); ShadowKV (arXiv 2410.21465v2) Table 9 vs
    #   Table 1; the FP8 run also used FP8 weights, so the retention of the cache alone is at least this
    EvidencePoint("quant", "FP8", "FP8-KV", 8.0, None, "llama-like",
                  Extent(32768, 0.986, 0.986), Extent(131072, 0.980, 0.980),
                  ("Llama-3.1-8B", "Llama-3-8B")),
    # FP8-KV [qwen-like]: n=1, models: Qwen3-8B
    #   RULER 32K: 73.2 BF16, +0.7 FP8 (1.010); FlagRot (arXiv 2611.03992) Table 22
    EvidencePoint("quant", "FP8", "FP8-KV", 8.0, None, "qwen-like",
                  Extent(32768, 1.010, 1.010), Extent(32768, 1.010, 1.010),
                  ("Qwen3-8B",)),
    # FP8-KV [hybrid]: n=1, models: Qwen3.8-27B (KV cache in 16 of 64 layers, the others linear attention)
    #   RULER 32K: 88.2 BF16, -0.6 FP8 (0.993); FlagRot (arXiv 2611.03992) Table 22
    EvidencePoint("quant", "FP8", "FP8-KV", 8.0, None, "hybrid",
                  Extent(32768, 0.993, 0.993), Extent(32768, 0.993, 0.993),
                  ("Qwen3.8-27B",)),
    # RoLaQ-2 [mla]: limiting bucket 8192 tokens, n=1, models: Moonlight-16B-A3B
    #   RULER, 8 retrieval tasks, task mean: 8K Moonlight 94.8 vs 96.2 BF16 (0.985); RoLaQ (arXiv 2610.20686) Table 2
    #   fails above the extent: 16K DeepSeek-V2-Lite 73.7 vs 84.7 (0.870)
    #   stored bits: 2-bit content latent (512 dims, groups of 128 with their statistics, about 2.5 bits) and the
    #   64-dim RoPE key kept in BF16: (512 * 2.5 + 64 * 16) / 576 = 4.0 bits per stored element; 4 sink and 16 recent
    #   tokens in BF16
    EvidencePoint("quant", "RoLaQ", "RoLaQ-2", 4.0, None, "mla",
                  Extent(8192, 0.985, 0.985), Extent(8192, 0.985, 0.985),
                  ("Moonlight-16B-A3B",)),
    # INT4-minmax [moe]: n=1, models: gpt-oss-20b (only the 12 global-attention layers quantized; the 128-token
    #   window layers stay BF16)
    #   RULER NIAH-8K, 200-prompt subset, single greedy rollout: 98.3 vs 99.0 BF16 (0.993); 4 bits with one BF16 scale
    #   and zero-point per 64-element row = 4.5 bits; NOVA-KV (arXiv 2608.04074) Table 22
    EvidencePoint("quant", "INT4-minmax", "INT4-minmax", 4.5, None, "moe",
                  Extent(8192, 0.993, 0.993), Extent(8192, 0.993, 0.993),
                  ("gpt-oss-20b",)),
    # PQ-HSA-T-2752 [moe]: n=1, models: Qwen3-30B-A3B
    #   RULER ext-4 + single needle at 128K, 25 prompts per task: 0.889 vs 0.914 dense (0.973); top-k truncation on
    #   IVF-PQ scores, 2,752 attended tokens (4 sink + 128 local + retrieved); PQ-HSA (arXiv 2609.33746) Table 4
    EvidencePoint("sparse", "PQ-HSA-T", "PQ-HSA-T-2752", None, 2752, "moe",
                  Extent(None, None, None), Extent(131072, 0.973, 0.973),
                  ("Qwen3-30B-A3B",)),
    # Quest-1536 [moe]: n=1, models: gpt-oss-120b
    #   BABILong qa1-qa5 at 64K, mean retention over the five tasks: 1.002; Quest (pages of 32) on the full-attention
    #   layers only, 1,024 selected + 256 window + 256 pinned = 1,536 attended tokens, re-selected every step (R1);
    #   arXiv 2611.06133 Table 5
    EvidencePoint("sparse", "Quest", "Quest-1536", None, 1536, "moe",
                  Extent(65536, 1.002, 1.002), Extent(65536, 1.002, 1.002),
                  ("gpt-oss-120b",)),
    # Quest-1536 [local-global]: n=1, models: Gemma-4-31B (sliding window 1,024)
    #   BABILong qa1-qa5 at 64K: 0.996; same setting and source (arXiv 2611.06133 Table 5)
    EvidencePoint("sparse", "Quest", "Quest-1536", None, 1536, "local-global",
                  Extent(65536, 0.996, 0.996), Extent(65536, 0.996, 0.996),
                  ("Gemma-4-31B",)),
    # Quest-1536 [hybrid]: n=3, models: Qwen3.5-4B, Qwen3.5-27B, Qwen3.5-122B-A10B (Gated DeltaNet + attention, the
    #   Qwen3-Next layout)
    #   BABILong qa1-qa5 at 64K: 0.997, 1.002, 1.000; same setting and source (arXiv 2611.06133 Table 5)
    EvidencePoint("sparse", "Quest", "Quest-1536", None, 1536, "hybrid",
                  Extent(65536, 0.997, 1.000), Extent(65536, 0.997, 1.000),
                  ("Qwen3.5-4B", "Qwen3.5-27B", "Qwen3.5-122B-A10B")),
)


# Evidence family of each model (Phase 2 plan, Section 6). Dense Llama and Mistral models are llama-like, dense Qwen
# models qwen-like; the other models take the family of their architecture class (mla, moe, local-global, hybrid). A
# model not listed (Phi-3) has no family, and its compressed designs are labelled "no-evidence".
MODEL_FAMILIES = {
    "Llama-3-8B": "llama-like",
    "Llama-3-70B": "llama-like",
    "Llama-3.1-8B": "llama-like",
    "Llama-3.1-70B": "llama-like",
    "Llama-3.1-405B": "llama-like",
    "Llama-3.2-1B": "llama-like",
    "Llama-3.2-3B": "llama-like",
    "Llama-2-7B": "llama-like",
    "Mistral-7B-v0.1": "llama-like",
    "Qwen2.5-14B": "qwen-like",
    "DeepSeek-V2-Lite": "mla",
    "DeepSeek-V3": "mla",
    "Mixtral-8x7B": "moe",
    "Qwen3-30B-A3B": "moe",
    "Qwen3-235B-A22B": "moe",
    "gpt-oss-120b": "moe",
    "Gemma-2-9B": "local-global",
    "Gemma-3-4B": "local-global",
    "Gemma-3-27B": "local-global",
    "Jamba-v0.1": "hybrid",
    "Qwen3-Next-80B-A3B": "hybrid",
}


def model_family(model_name: str) -> str | None:
    """Evidence family of a model, or None if no evidence in this set covers its architecture."""
    return MODEL_FAMILIES.get(model_name)


def _coverage(points: list[EvidencePoint], context: int, min_retention: float) -> str:
    extents = [p.extent(min_retention).max_context for p in points]
    extents = [c for c in extents if c is not None]
    if not extents:
        return "no-evidence"
    return "within" if max(extents) >= context else "beyond-context"


def published_range_label(
    kv_format: KVFormat,
    sparsity: QuestSparsity | None,
    context: int,
    family: str = DEFAULT_FAMILY,
    min_retention: float = DEFAULT_MIN_RETENTION,
    model: str | None = None,
) -> str:
    """Where a design's KV compression lies relative to the published range.

    With `model`, only evidence measured on that model counts (direct evidence); without it, all evidence of the
    family counts (evidence transferred within the family, the default).

    uncompressed          dense BF16 KV cache (sparsity that reads the whole cache counts as dense)
    within                some published method reaches this setting or a more aggressive one, at
                          least up to this context, with benchmark-average retention >=
                          `min_retention` (not necessarily the method the design is named after:
                          the range is a frontier over methods)
    beyond-context        evidence exists at this setting or a more aggressive one, but only at
                          shorter contexts
    untested-combination  quantization with sparsity, except where the published combined result
                          (2-bit K/V, 7.5 % of tokens, 32K) covers it
    no-evidence           no published method reaches `min_retention` at this setting or a more
                          aggressive one (tested and lossy settings are included)
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
    if min_retention not in MIN_RETENTIONS:
        raise ValueError(f"min_retention must be one of {MIN_RETENTIONS}; got {min_retention!r}")
    quantized = kv_format.is_quantized
    sparse = sparsity is not None and sparsity.layer_fraction(context) < 1.0
    if not quantized and not sparse:
        return "uncompressed"
    bits = kv_format.effective_bits
    pool = [p for p in EVIDENCE if p.family == family and (model is None or model in p.models)]
    if quantized and sparse:
        combined = [
            p
            for p in pool
            if p.kind == "combined" and p.bits_effective <= bits and p.token_budget <= sparsity.token_budget
        ]
        return "within" if _coverage(combined, context, min_retention) == "within" else "untested-combination"
    if quantized:
        return _coverage(
            [p for p in pool if p.kind == "quant" and p.bits_effective <= bits], context, min_retention
        )
    return _coverage(
        [p for p in pool if p.kind == "sparse" and p.token_budget <= sparsity.token_budget], context, min_retention
    )


def published_range_label_for_model(
    kv_format: KVFormat,
    sparsity: QuestSparsity | None,
    context: int,
    model_name: str,
    min_retention: float = DEFAULT_MIN_RETENTION,
    transfer: bool = True,
) -> str:
    """`published_range_label` with the evidence family of the model; "no-evidence" for every compressed
    design of a model without a family. With `transfer=False` only evidence measured on the model itself counts
    (sensitivity case of the family-transfer assumption)."""
    family = model_family(model_name)
    if family is not None:
        return published_range_label(kv_format, sparsity, context, family, min_retention, None if transfer else model_name)
    compressed = kv_format.is_quantized or (sparsity is not None and sparsity.layer_fraction(context) < 1.0)
    return "no-evidence" if compressed else "uncompressed"
