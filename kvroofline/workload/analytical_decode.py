"""Per-step FLOPs and memory traffic of autoregressive decode (review, Section 7).

This module gives the HBM-only limit of the model: all KV traffic is served
from HBM. The SRAM tier is added in the hierarchy module.
"""

from dataclasses import dataclass

from kvroofline.workload.kv_formats import BF16, FULL_PRECISION_BYTES, KVFormat
from kvroofline.workload.model_params import ModelConfig
from kvroofline.workload.sparsity import QuestSparsity


@dataclass(frozen=True)
class DecodeStep:
    model: str
    kv_format: str
    context: int
    batch: int
    kv_read_fraction: float  # rho
    flops_dense: float
    flops_attn: float
    ops_dequant: float
    weight_bytes: float
    kv_footprint_bytes: float  # resident KV cache, all requests
    kv_traffic_bytes: float  # KV bytes read this step, all requests
    sparsity: QuestSparsity | None = None
    n_layers: int = 0

    @property
    def flops(self) -> float:
        return self.flops_dense + self.flops_attn + self.ops_dequant

    @property
    def hbm_bytes(self) -> float:
        return self.weight_bytes + self.kv_traffic_bytes

    @property
    def arithmetic_intensity(self) -> float:
        """FLOPs per HBM byte (spec, Section 8.1)."""
        return self.flops / self.hbm_bytes


def decode_step(
    model: ModelConfig,
    context: int,
    batch: int,
    kv_format: KVFormat = BF16,
    sparsity: QuestSparsity | None = None,
    bytes_per_weight: float = 2.0,
) -> DecodeStep:
    """FLOPs and bytes for one decode step of `batch` requests at `context` tokens each."""
    rho = 1.0 if sparsity is None else sparsity.read_fraction(model.n_layers, context)
    footprint = batch * kv_format.footprint_bytes(model.kv_elems_per_token, context)
    quantized_elems_read = (
        rho * batch * model.kv_elems_per_token * kv_format.quantized_tokens(context)
    )
    return DecodeStep(
        model=model.name,
        kv_format=kv_format.name,
        context=context,
        batch=batch,
        kv_read_fraction=rho,
        flops_dense=2 * batch * model.n_params,
        # Sparse attention scores only the tokens it reads, so this term scales with rho.
        flops_attn=4 * batch * model.n_layers * model.attn_width * context * rho,
        ops_dequant=kv_format.dequant_ops_per_elem * quantized_elems_read,
        weight_bytes=model.weight_bytes(bytes_per_weight),
        kv_footprint_bytes=footprint,
        kv_traffic_bytes=rho * footprint,
        sparsity=sparsity,
        n_layers=model.n_layers,
    )


def flat_roofline_time(step: DecodeStep, peak_flops: float, hbm_bandwidth: float) -> float:
    """Single-tier roofline bound on step time in seconds: max(compute, HBM traffic)."""
    return max(step.flops / peak_flops, step.hbm_bytes / hbm_bandwidth)


def _context_for_kv_bytes(
    model: ModelConfig, kv_format: KVFormat, batch: int, kv_bytes: float
) -> float:
    """Context length at which the KV cache of `batch` dense requests reaches `kv_bytes`."""
    per_request = kv_bytes / batch
    full_token_bytes = model.kv_elems_per_token * FULL_PRECISION_BYTES
    if not kv_format.is_quantized:
        return per_request / (model.kv_elems_per_token * kv_format.bits / 8)
    window_bytes = kv_format.residual_tokens * full_token_bytes
    if per_request <= window_bytes:
        return per_request / full_token_bytes
    quantized_token_bytes = model.kv_elems_per_token * kv_format.effective_bits / 8
    return kv_format.residual_tokens + (per_request - window_bytes) / quantized_token_bytes


def kv_weight_crossover(
    model: ModelConfig,
    batch: int,
    kv_format: KVFormat = BF16,
    bytes_per_weight: float = 2.0,
) -> float:
    """Context length at which dense per-step KV traffic equals weight traffic (Singh, 2026, Eq. 12)."""
    return _context_for_kv_bytes(model, kv_format, batch, model.weight_bytes(bytes_per_weight))


def hbm_capacity_context(
    model: ModelConfig,
    hbm_capacity_bytes: float,
    batch: int = 1,
    kv_format: KVFormat = BF16,
    bytes_per_weight: float = 2.0,
) -> float | None:
    """Longest context whose KV cache fits in HBM beside the weights (Singh, 2026, Eq. 13).

    Returns None when the weights alone do not fit.
    """
    free_bytes = hbm_capacity_bytes - model.weight_bytes(bytes_per_weight)
    if free_bytes <= 0:
        return None
    return _context_for_kv_bytes(model, kv_format, batch, free_bytes)
