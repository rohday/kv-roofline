"""Governing ratios of a decode step in closed form (phase 1 plan, Sections 2 and 4.1).

The model quantities enter through five numbers: the weight bytes W, the KV bytes per
token in BF16 b, the stored-size factor s and read fraction f of the KV format, and the
GQA ratio g = H_q / H_kv. Everything else is a ratio of these. The functions here
re-derive the quantities of `decode_step` from the model configuration without calling it, but
they reuse `ModelConfig`, `KVFormat` and `QuestSparsity.read_fraction` for the inputs (the Quest
read fraction, f, is the model's own function, not a second derivation).

Definitions of s and f, chosen so that the closed forms equal the model exactly:

- s(C) is the stored KV bytes of a request divided by its BF16 bytes: for a quantized
  format, `(min(R, C) * 16 + max(0, C - R) * b_eff) / (16 * C)`, where b_eff is the stored
  bits per element including group metadata and R is the full-precision residual window.
  The simple approximation is the nominal `bits / 16`.
- f(C) is the fraction of the stored KV cache read per step. For Quest it is
  `(d + (L - d) * min(1, 1/page + budget / C)) / L` with `d` dense layers, which includes
  the dense layers and the page metadata. The simple approximation is `budget / C`.

With these, K = B * C * b * s * f equals the KV traffic of the model.
"""

from dataclasses import dataclass

from kvroofline.memory.hardware import BASELINE, HardwareConfig
from kvroofline.workload.kv_formats import BF16, FULL_PRECISION_BYTES, KVFormat
from kvroofline.workload.model_params import ModelConfig
from kvroofline.workload.sparsity import QuestSparsity

BF16_BITS = 8 * FULL_PRECISION_BYTES


def kv_bytes_per_token(model: ModelConfig) -> float:
    """b: KV bytes per token over all layers in BF16."""
    return model.kv_elems_per_token * FULL_PRECISION_BYTES


def gqa_ratio(model: ModelConfig) -> float:
    """g = query heads per KV head."""
    model.require_uniform("gqa_ratio")
    return model.n_heads / model.n_kv_heads


def stored_size_factor(kv_format: KVFormat, context: int) -> float:
    """s(C): stored KV bytes relative to BF16, with group metadata and the full-precision residual window."""
    if not kv_format.is_quantized:
        return kv_format.bits / BF16_BITS
    window = min(kv_format.residual_tokens, context)
    return (window * BF16_BITS + (context - window) * kv_format.effective_bits) / (BF16_BITS * context)


def nominal_stored_size(kv_format: KVFormat) -> float:
    """Simple approximation of s: bits / 16."""
    return kv_format.bits / BF16_BITS


def read_fraction(model: ModelConfig, sparsity: QuestSparsity | None, context: int) -> float:
    """f(C): fraction of the stored KV cache read per step, including Quest dense layers and page metadata."""
    model.require_uniform("read_fraction")
    return 1.0 if sparsity is None else sparsity.read_fraction(model.n_layers, context)


def nominal_read_fraction(sparsity: QuestSparsity | None, context: int) -> float:
    """Simple approximation of f: budget / C, capped at 1."""
    return 1.0 if sparsity is None else min(1.0, sparsity.token_budget / context)


def dequant_intensity(kv_format: KVFormat, context: int, s: float) -> float:
    """FLOP per KV byte read spent on dequantization: d * (1 - R/C) / (2 s)."""
    if not kv_format.is_quantized:
        return 0.0
    quantized_share = kv_format.quantized_tokens(context) / context
    return kv_format.dequant_ops_per_elem * quantized_share / (2 * s)


@dataclass(frozen=True)
class Ratios:
    """Governing ratios of one decode step on `hw` (per chip: capacity and bandwidth scale by n_chips)."""

    model: str
    context: int
    batch: int
    hw: HardwareConfig
    weight_bytes: float  # W
    kv_footprint_bytes: float  # F = B C b s
    kv_traffic_bytes: float  # K = F f
    stored_size: float  # s
    read_fraction: float  # f
    attn_intensity: float  # g / s, FLOP per KV byte
    dequant_intensity: float  # FLOP per KV byte

    @property
    def kv_intensity(self) -> float:
        """I_kv: FLOP per KV byte read, attention scores and values plus dequantization."""
        return self.attn_intensity + self.dequant_intensity

    @property
    def traffic_ratio(self) -> float:
        """rho = K / W."""
        return self.kv_traffic_bytes / self.weight_bytes

    @property
    def capacity_ratio(self) -> float:
        """phi = (W + F) / (n Cap)."""
        return (self.weight_bytes + self.kv_footprint_bytes) / (self.hw.hbm_capacity * self.hw.n_chips)

    @property
    def intensity(self) -> float:
        """I = (B + I_kv rho) / (1 + rho): FLOP per byte of the whole step, all KV bytes counted as HBM bytes."""
        rho = self.traffic_ratio
        return (self.batch + self.kv_intensity * rho) / (1 + rho)

    @property
    def ridge_point(self) -> float:
        """R = P / BW (per chip; the chip count cancels)."""
        return self.hw.peak_flops / self.hw.hbm_bandwidth

    @property
    def intensity_over_ridge(self) -> float:
        """I / R with all KV bytes counted as HBM bytes (`efficiency.hbm_intensity_over_ridge` excludes the SRAM-served bytes)."""
        return self.intensity / self.ridge_point

    @property
    def compute_bound(self) -> bool:
        """I >= R with all KV bytes counted as HBM bytes (the SRAM hit share is not applied)."""
        return self.intensity >= self.ridge_point

    @property
    def fits(self) -> bool:
        return self.capacity_ratio <= 1


def ratios(
    model: ModelConfig,
    context: int,
    batch: int,
    kv_format: KVFormat = BF16,
    sparsity: QuestSparsity | None = None,
    hw: HardwareConfig = BASELINE,
) -> Ratios:
    """Governing ratios of a decode step with BF16 weights (the sweep's convention: W = 2N, weight FLOPs = B W).

    Uniform dense models only; the ratios of layer groups and experts are Phase 2, Section 5.1.
    """
    model.require_uniform("ratios")
    s = stored_size_factor(kv_format, context)
    f = read_fraction(model, sparsity, context)
    footprint = batch * context * kv_bytes_per_token(model) * s
    return Ratios(
        model=model.name,
        context=context,
        batch=batch,
        hw=hw,
        weight_bytes=model.weight_bytes(),
        kv_footprint_bytes=footprint,
        kv_traffic_bytes=footprint * f,
        stored_size=s,
        read_fraction=f,
        attn_intensity=gqa_ratio(model) / s,
        dequant_intensity=dequant_intensity(kv_format, context, s),
    )
