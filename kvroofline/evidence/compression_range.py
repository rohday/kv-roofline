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
KIVI, Quest, Yuan et al., Zheng et al. rows and 13 further sources). Derivation rule:

1. Rows with a retention value (score / full-precision score), a long-context benchmark (LongBench,
   needle and passkey retrieval, RULER, InfiniteBench, SCBench) and a model in the llama-like
   (Llama, Mistral, LongChat) or qwen-like (Qwen) family are kept.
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

FAMILIES = ("llama-like", "qwen-like")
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

    def extent(self, min_retention: float) -> Extent:
        return self.at_098 if min_retention == 0.98 else self.at_095


# Derived from accuracy-split/data/published_points.csv and data/review/kv_points.csv.
# Token budgets of the Self-Indexing points are 7.5 % of 32,768 tokens (2,458) and the ShadowKV
# budget is 1.56 % of 131,072 tokens (2,045); the papers print the percentages.
EVIDENCE: tuple[EvidencePoint, ...] = (
    # SelfIndex-2bit+2458 [llama-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Llama-3.1-8B-Instruct
    #   benchmarks: RULER; sources: Self-Indexing KVCache (arXiv 2603.14224) Table 2
    EvidencePoint("combined", "SelfIndex-2bit", "SelfIndex-2bit+2458", 2.0, 2458, "llama-like",
                  Extent(32768, 0.982, 0.982), Extent(32768, 0.982, 0.982)),
    # SelfIndex-2bit+2458 [qwen-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Qwen2.5-14B-1M
    #   benchmarks: RULER; sources: Self-Indexing KVCache (arXiv 2603.14224) Table 2
    EvidencePoint("combined", "SelfIndex-2bit", "SelfIndex-2bit+2458", 2.0, 2458, "qwen-like",
                  Extent(32768, 0.987, 0.987), Extent(32768, 0.987, 0.987)),
    # KIVI-2 [llama-like]: limiting bucket 65536 tokens, n=1 benchmark averages, models: Llama-3-8B-ProLong-512k-Instruct
    #   benchmarks: RULER; sources: Outlier Tokens Tracing (arXiv 2505.10938) Table 5
    #   buckets below the extent that fail: 0.98 -> [], 0.95 -> [2048, 4096, 8192, 16384, 32768]
    EvidencePoint("quant", "KIVI", "KIVI-2", 3.0, None, "llama-like",
                  Extent(None, None, None), Extent(65536, 0.959, 0.959)),
    # KIVI-3 [llama-like]: limiting bucket 4096 tokens, n=2 benchmark averages, models: Llama-3.1-8B, Llama-3.2-3B
    #   benchmarks: RULER-MV; sources: Zheng et al. (ICCAD 2026) Section 4.2
    EvidencePoint("quant", "KIVI", "KIVI-3", 4.0, None, "llama-like",
                  Extent(None, None, None), Extent(4096, 0.955, 0.974)),
    # KIVI-3 [qwen-like]: limiting bucket 4096 tokens, n=1 benchmark averages, models: Qwen2.5-14B
    #   benchmarks: RULER-MV; sources: Zheng et al. (ICCAD 2026) Section 4.2
    EvidencePoint("quant", "KIVI", "KIVI-3", 4.0, None, "qwen-like",
                  Extent(4096, 0.992, 0.992), Extent(4096, 0.992, 0.992)),
    # KIVI-4 [llama-like]: limiting bucket 16384 tokens, n=2 benchmark averages, models: Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.2
    #   benchmarks: NIAH; sources: KIVI (Liu et al., ICML 2024) Figure 4
    EvidencePoint("quant", "KIVI", "KIVI-4", 5.0, None, "llama-like",
                  Extent(16384, 1.000, 1.000), Extent(16384, 1.000, 1.000)),
    # KIVI-4 [qwen-like]: limiting bucket 4096 tokens, n=1 benchmark averages, models: Qwen2.5-14B
    #   benchmarks: RULER-MV; sources: Zheng et al. (ICCAD 2026) Table 2
    EvidencePoint("quant", "KIVI", "KIVI-4", 5.0, None, "qwen-like",
                  Extent(4096, 0.994, 0.994), Extent(4096, 0.994, 0.994)),
    # KVQuant-nuq2 [llama-like]: limiting bucket 16384 tokens, n=2 benchmark averages, models: Llama-2-70B-32K, Llama-2-7B-32K
    #   benchmarks: passkey; sources: KVQuant (arXiv 2401.18079) Table 2
    #   buckets below the extent that fail: 0.98 -> [8192], 0.95 -> []
    EvidencePoint("quant", "KVQuant", "KVQuant-nuq2", 2.33, None, "llama-like",
                  Extent(16384, 1.000, 1.000), Extent(16384, 1.000, 1.000)),
    # KVQuant-nuq3 [llama-like]: limiting bucket 32768 tokens, n=2 benchmark averages, models: Llama-2-70B-32K, Llama-2-7B-32K
    #   benchmarks: passkey; sources: KVQuant (arXiv 2401.18079) Table 2
    EvidencePoint("quant", "KVQuant", "KVQuant-nuq3", 3.33, None, "llama-like",
                  Extent(32768, 1.000, 1.000), Extent(32768, 1.000, 1.000)),
    # KVQuant-nuq4 [llama-like]: limiting bucket 32768 tokens, n=2 benchmark averages, models: Llama-2-70B-32K, Llama-2-7B-32K
    #   benchmarks: passkey; sources: KVQuant (arXiv 2401.18079) Table 2
    EvidencePoint("quant", "KVQuant", "KVQuant-nuq4", 4.33, None, "llama-like",
                  Extent(32768, 1.000, 1.000), Extent(32768, 1.000, 1.000)),
    # OTT-2 [llama-like]: limiting bucket 65536 tokens, n=1 benchmark averages, models: Llama-3-8B-ProLong-512k-Instruct
    #   benchmarks: RULER; sources: Outlier Tokens Tracing (arXiv 2505.10938) Table 5
    EvidencePoint("quant", "OTT", "OTT-2", 3.0, None, "llama-like",
                  Extent(None, None, None), Extent(65536, 0.972, 0.972)),
    # DoubleSparse-2458 [qwen-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Qwen2.5-14B-1M
    #   benchmarks: RULER; sources: Self-Indexing KVCache (arXiv 2603.14224) Table 2
    EvidencePoint("sparse", "DoubleSparse", "DoubleSparse-2458", None, 2458, "qwen-like",
                  Extent(32768, 0.981, 0.981), Extent(32768, 0.981, 0.981)),
    # Quest-1024 [llama-like]: limiting bucket 4096 tokens, n=1 benchmark averages, models: LongChat-7B-v1.5-32K
    #   benchmarks: LongBench; sources: Quest (Tang et al., ICML 2024) Figure 7
    EvidencePoint("sparse", "Quest", "Quest-1024", None, 1024, "llama-like",
                  Extent(4096, 0.984, 0.984), Extent(4096, 0.984, 0.984)),
    # Quest-2048 [llama-like]: limiting bucket 4096 tokens, n=1 benchmark averages, models: LongChat-7B-v1.5-32K
    #   benchmarks: LongBench; sources: Quest (Tang et al., ICML 2024) Figure 7
    EvidencePoint("sparse", "Quest", "Quest-2048", None, 2048, "llama-like",
                  Extent(4096, 1.023, 1.023), Extent(4096, 1.023, 1.023)),
    # Quest-2458 [qwen-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Qwen2.5-14B-1M
    #   benchmarks: RULER; sources: Self-Indexing KVCache (arXiv 2603.14224) Table 2
    EvidencePoint("sparse", "Quest", "Quest-2458", None, 2458, "qwen-like",
                  Extent(32768, 0.985, 0.985), Extent(32768, 0.985, 0.985)),
    # Quest-4096 [llama-like]: limiting bucket 8192 tokens, n=1 benchmark averages, models: Llama-3.1-8B-Instruct
    #   benchmarks: RULER; sources: RaBitQCache (arXiv 2606.31519) Appendix E.3
    EvidencePoint("sparse", "Quest", "Quest-4096", None, 4096, "llama-like",
                  Extent(8192, 0.997, 0.997), Extent(16384, 0.972, 0.986)),
    # RetrievalAttention-740 [llama-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Llama-3-8B-262K
    #   benchmarks: RULER; sources: RetrievalAttention (arXiv 2409.10516) Table 3
    #   buckets below the extent that fail: 0.98 -> [8192, 16384], 0.95 -> []
    EvidencePoint("sparse", "RetrievalAttention", "RetrievalAttention-740", None, 740, "llama-like",
                  Extent(32768, 0.996, 0.996), Extent(65536, 0.976, 0.976)),
    # SelfIndex-16bit-2458 [llama-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Llama-3.1-8B-Instruct
    #   benchmarks: RULER; sources: Self-Indexing KVCache (arXiv 2603.14224) Table 2
    EvidencePoint("sparse", "SelfIndex-16bit", "SelfIndex-16bit-2458", None, 2458, "llama-like",
                  Extent(32768, 0.985, 0.985), Extent(32768, 0.985, 0.985)),
    # SelfIndex-16bit-2458 [qwen-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Qwen2.5-14B-1M
    #   benchmarks: RULER; sources: Self-Indexing KVCache (arXiv 2603.14224) Table 2
    EvidencePoint("sparse", "SelfIndex-16bit", "SelfIndex-16bit-2458", None, 2458, "qwen-like",
                  Extent(32768, 0.999, 0.999), Extent(32768, 0.999, 0.999)),
    # ShadowKV-2045 [llama-like]: limiting bucket 131072 tokens, n=2 benchmark averages, models: Llama-3-8B-1M, Llama-3.1-8B
    #   benchmarks: RULER; sources: ShadowKV (arXiv 2410.21465) Table 1
    EvidencePoint("sparse", "ShadowKV", "ShadowKV-2045", None, 2045, "llama-like",
                  Extent(None, None, None), Extent(131072, 0.977, 0.990)),
    # SparQ-2048 [llama-like]: limiting bucket 16384 tokens, n=1 benchmark averages, models: Llama-3.1-8B-Instruct
    #   benchmarks: RULER; sources: RocketKV (arXiv 2502.14051) RULER table (Llama3.1-8B-Ins, 16K)
    EvidencePoint("sparse", "SparQ", "SparQ-2048", None, 2048, "llama-like",
                  Extent(16384, 1.008, 1.008), Extent(16384, 1.008, 1.008)),
    # SparQ-4096 [llama-like]: limiting bucket 32768 tokens, n=1 benchmark averages, models: Llama-3.1-8B-Instruct
    #   benchmarks: RULER; sources: RocketKV (arXiv 2502.14051) RULER table (Llama3.1-8B-Ins, 32K)
    EvidencePoint("sparse", "SparQ", "SparQ-4096", None, 4096, "llama-like",
                  Extent(32768, 1.004, 1.004), Extent(32768, 1.004, 1.004)),
)


# Evidence family of each model (Phase 2 plan, Section 6). The families are those of the evidence points: Llama,
# Mistral and LongChat models are llama-like, Qwen models qwen-like. Models of an architecture without published
# evidence in this set (MoE, latent attention, local-global and hybrid models, Phi-3) have no family, and their
# compressed designs are labelled "no-evidence" until evidence for them is added. A model not listed has no family.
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
) -> str:
    """Where a design's KV compression lies relative to the published range.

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
    pool = [p for p in EVIDENCE if p.family == family]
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
) -> str:
    """`published_range_label` with the evidence family of the model; "no-evidence" for every compressed
    design of a model without a family."""
    family = model_family(model_name)
    if family is not None:
        return published_range_label(kv_format, sparsity, context, family, min_retention)
    compressed = kv_format.is_quantized or (sparsity is not None and sparsity.layer_fraction(context) < 1.0)
    return "no-evidence" if compressed else "uncompressed"
