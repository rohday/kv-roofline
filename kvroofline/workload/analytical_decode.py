"""Per-step FLOPs and memory traffic of autoregressive decode (review, Section 7; Phase 2 plan, Section 4).

This module gives the HBM-only limit of the model: all KV traffic is served
from HBM. The SRAM tier is added in the hierarchy module.

The step is built per layer group (`ModelConfig.layer_groups`):

- attention and latent groups cache one entry per token (windowed groups at most
  the window); KV quantization applies to every cached element, including the
  latent; Quest sparse reads apply to global groups only (a windowed layer
  already reads at most its window);
- recurrent groups hold a fixed state per request, read and written once per
  step and never compressed.

Weights: a dense model reads every weight once per step; an MoE model reads its
shared parameters and the distinct routed experts selected by the batch, while
HBM must still store every expert.

Per-class record (Phase 2 plan, Section 4, item 9; MAIN.md, Section 5): every step
also reports, for each data class, the bytes read, the bytes written and the
footprint, for the KV requirements of Phase 3. Access granularity and data lifetime
are left empty for Phase 3. The record is a report: step time and energy use the
totals above, and the bytes written for the new token (at most 1/C of the KV bytes
read) are not added to them.
"""

from dataclasses import dataclass

from kvroofline.workload.kv_formats import BF16, FULL_PRECISION_BYTES, KVFormat
from kvroofline.workload.model_params import ATTENTION, LATENT, ModelConfig
from kvroofline.workload.sparsity import QuestSparsity

# Data classes of the per-class record, in reporting order
WEIGHTS = "weights"  # dense and shared parameters, read for every token
EXPERTS_ACTIVE = "experts_active"  # routed experts read by the batch this step
EXPERTS_INACTIVE = "experts_inactive"  # routed experts stored but not read this step
KV_GLOBAL = "kv_global"  # KV cache of global attention layers
KV_WINDOW = "kv_window"  # KV cache of windowed attention layers
KV_LATENT = "kv_latent"  # MLA latent and RoPE key
RECURRENT_STATE = "recurrent_state"  # state of linear-attention and state-space layers
DATA_CLASSES = (WEIGHTS, EXPERTS_ACTIVE, EXPERTS_INACTIVE, KV_GLOBAL, KV_WINDOW, KV_LATENT, RECURRENT_STATE)


@dataclass(frozen=True)
class DataClassRecord:
    """One data class of a decode step, all requests of the batch together."""

    name: str
    bytes_read: float
    bytes_written: float
    footprint_bytes: float
    granularity_bytes: float | None = None  # access granularity: filled in Phase 3
    lifetime_steps: float | None = None  # data lifetime: filled in Phase 3


@dataclass(frozen=True)
class DecodeStep:
    model: str
    kv_format: str
    context: int
    batch: int
    kv_read_fraction: float  # rho: KV bytes read over KV bytes stored
    flops_dense: float
    flops_attn: float
    ops_dequant: float
    weight_bytes: float  # weight bytes read this step
    kv_footprint_bytes: float  # resident KV cache, all requests
    kv_traffic_bytes: float  # KV bytes read this step, all requests
    sparsity: QuestSparsity | None = None
    n_layers: int = 0
    weight_stored_bytes: float | None = None  # all weights, for the capacity check; None: equal to weight_bytes
    state_footprint_bytes: float = 0.0  # recurrent state, all requests
    state_traffic_bytes: float = 0.0  # recurrent state read and written this step, all requests
    flops_state: float = 0.0  # recurrent-layer FLOPs this step
    uniform: bool = True  # built from a uniform model (one attention group, dense feed-forward)
    data_classes: tuple[DataClassRecord, ...] = ()  # per-class record, the classes present in the model

    def data_class(self, name: str) -> DataClassRecord | None:
        """The record of class `name`, or None if the model has no data of that class."""
        return next((r for r in self.data_classes if r.name == name), None)

    @property
    def flops(self) -> float:
        return self.flops_dense + self.flops_attn + self.ops_dequant + self.flops_state

    @property
    def weight_capacity_bytes(self) -> float:
        """Weight bytes HBM must hold."""
        return self.weight_bytes if self.weight_stored_bytes is None else self.weight_stored_bytes

    @property
    def hbm_bytes(self) -> float:
        return self.weight_bytes + self.kv_traffic_bytes + self.state_traffic_bytes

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
    """FLOPs and bytes for one decode step of `batch` requests at `context` tokens each.

    For a uniform model every term is computed with the same operations, in the same
    order, as before layer groups were introduced, so its results are unchanged.
    """
    footprint = traffic = quantized_elems_read = flops_attn = 0.0
    state_footprint = state_traffic = flops_state = 0.0
    read_fractions = []
    classes: dict[str, list[float]] = {}  # name -> [bytes read, bytes written, footprint]

    def record(name: str, read: float, written: float, stored: float) -> None:
        totals = classes.setdefault(name, [0.0, 0.0, 0.0])
        totals[0] += read
        totals[1] += written
        totals[2] += stored

    for g in model.layer_groups:
        if not g.caches_tokens:
            state = batch * g.n_layers * g.state_elems * g.state_bytes_per_elem
            state_footprint += state
            state_traffic += 2 * state  # read and written once per step
            flops_state += batch * g.n_layers * g.state_flops_per_token
            record(RECURRENT_STATE, state, state, state)
            continue
        c = g.cached_tokens(context)
        rho = 1.0 if sparsity is None or not g.is_global else sparsity.read_fraction(g.n_layers, c)
        read_fractions.append(rho)
        group_footprint = batch * kv_format.footprint_bytes(g.kv_elems_per_token, c)
        footprint += group_footprint
        traffic += rho * group_footprint
        kv_class = KV_LATENT if g.kind == LATENT else KV_GLOBAL if g.window is None else KV_WINDOW
        record(kv_class, rho * group_footprint, batch * g.kv_elems_per_token * kv_format.bytes_written_per_elem(c), group_footprint)
        quantized_elems_read += rho * batch * g.kv_elems_per_token * kv_format.quantized_tokens(c)
        # Sparse attention scores only the tokens it reads, so this term scales with rho.
        if g.kind == ATTENTION:
            flops_attn += 4 * batch * g.n_layers * g.attn_width * c * rho
        else:
            flops_attn += batch * g.n_layers * g.latent_flops_per_token * c * rho
    if len(read_fractions) == 1:
        kv_read_fraction = read_fractions[0]
    else:
        kv_read_fraction = traffic / footprint if footprint else 1.0
    weight_read = model.weight_bytes_read(batch, bytes_per_weight)
    weight_stored = model.weight_bytes(bytes_per_weight)
    if model.moe is None:
        record(WEIGHTS, weight_read, 0.0, weight_stored)
    else:
        shared = model.shared_params * bytes_per_weight
        active = model.moe.active_experts(batch)
        record(WEIGHTS, shared, 0.0, shared)
        record(EXPERTS_ACTIVE, model.moe.expert_params * active * bytes_per_weight, 0.0, model.moe.expert_params * active * bytes_per_weight)
        record(EXPERTS_INACTIVE, 0.0, 0.0, model.moe.expert_params * (model.moe.n_experts - active) * bytes_per_weight)
    data_classes = tuple(DataClassRecord(n, *classes[n]) for n in DATA_CLASSES if n in classes)
    return DecodeStep(
        model=model.name,
        kv_format=kv_format.name,
        context=context,
        batch=batch,
        kv_read_fraction=kv_read_fraction,
        flops_dense=2 * batch * model.n_params_active,
        flops_attn=flops_attn,
        ops_dequant=kv_format.dequant_ops_per_elem * quantized_elems_read,
        weight_bytes=weight_read,
        kv_footprint_bytes=footprint,
        kv_traffic_bytes=traffic,
        sparsity=sparsity,
        n_layers=model.n_layers,
        weight_stored_bytes=None if weight_stored == weight_read else weight_stored,
        state_footprint_bytes=state_footprint,
        state_traffic_bytes=state_traffic,
        flops_state=flops_state,
        uniform=model.is_uniform,
        data_classes=data_classes,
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
    """Context length at which dense per-step KV traffic equals weight traffic (Singh, 2026, Eq. 12). Uniform models only."""
    model.require_uniform("kv_weight_crossover")
    return _context_for_kv_bytes(model, kv_format, batch, model.weight_bytes(bytes_per_weight))


def hbm_capacity_context(
    model: ModelConfig,
    hbm_capacity_bytes: float,
    batch: int = 1,
    kv_format: KVFormat = BF16,
    bytes_per_weight: float = 2.0,
) -> float | None:
    """Longest context whose KV cache fits in HBM beside the weights (Singh, 2026, Eq. 13).

    Returns None when the weights alone do not fit. Uniform models only.
    """
    model.require_uniform("hbm_capacity_context")
    free_bytes = hbm_capacity_bytes - model.weight_bytes(bytes_per_weight)
    if free_bytes <= 0:
        return None
    return _context_for_kv_bytes(model, kv_format, batch, free_bytes)
