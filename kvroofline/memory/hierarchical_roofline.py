"""Two-tier (SRAM + HBM) roofline bound on decode step time (review, Section 7).

The SRAM-resident fraction alpha is computed from the KV footprint, not the
traffic: sparsity changes how much of the cache is read, not how much of it
fits on chip. KV accesses are assumed uniform over the cache, so a fraction
alpha of KV reads is served from SRAM. Weights and the state of recurrent layers
are always streamed from HBM. The capacity check counts every stored weight (all
experts of an MoE model), the KV cache and the recurrent state.
An optional attention shape, or a mix of shapes averaged over heads, replaces
the uniform assumption for steps that use Quest sparsity (see
`kvroofline.workload.attention`).

With `HardwareConfig.n_chips` greater than one, the HBM capacity, HBM
bandwidth, SRAM capacity, SRAM bandwidth and peak compute of the step are the
per-chip values times the chip count. Communication between chips is not
modelled, so multi-chip times are lower bounds and speeds are upper bounds.
"""

from dataclasses import dataclass, replace

from kvroofline.workload.analytical_decode import DecodeStep, decode_step
from kvroofline.workload.attention import AttentionMix, AttentionShape, sram_hit_fraction, sram_hit_fraction_mix
from kvroofline.memory.hardware import HardwareConfig
from kvroofline.workload.kv_formats import BF16, KVFormat
from kvroofline.workload.model_params import ModelConfig
from kvroofline.workload.sparsity import QuestSparsity
from kvroofline.workload.speculative import SpeculativeDecoding


@dataclass(frozen=True)
class RooflineResult:
    step: DecodeStep
    hardware: str
    sram_resident_fraction: float  # alpha
    sram_kv_bytes: float
    hbm_kv_bytes: float
    t_compute: float  # s, before efficiency scaling
    t_sram: float
    t_hbm: float
    efficiency: float
    feasible: bool  # weights and KV cache fit in HBM

    @property
    def hbm_bytes(self) -> float:
        return self.step.weight_bytes + self.hbm_kv_bytes + self.step.state_traffic_bytes

    @property
    def arithmetic_intensity(self) -> float:
        """FLOPs per HBM byte, counting only KV reads that miss SRAM (spec, Section 8.1)."""
        return self.step.flops / self.hbm_bytes

    @property
    def t_summed(self) -> float:
        """Step time with SRAM and HBM transfers serialized."""
        return max(self.t_compute, self.t_sram + self.t_hbm) / self.efficiency

    @property
    def t_overlapped(self) -> float:
        """Step time with SRAM and HBM transfers fully concurrent."""
        return max(self.t_compute, self.t_sram, self.t_hbm) / self.efficiency

    @property
    def throughput(self) -> float:
        """Tokens per second for the whole batch, from the summed bound (accepted tokens with speculative decoding)."""
        return self.step.tokens / self.t_summed

    @property
    def limiter(self) -> str:
        """Resource that sets the summed bound: 'compute', 'hbm' or 'sram'."""
        if self.t_compute >= self.t_sram + self.t_hbm:
            return "compute"
        return "hbm" if self.t_hbm >= self.t_sram else "sram"


def _sparse_sram_share(step: DecodeStep, attention: AttentionShape | AttentionMix, alpha: float) -> float:
    """Share of the KV traffic of a Quest step served from SRAM, given the attention shape.

    Dense layers and the per-page metadata are read in full, so SRAM serves the
    fraction alpha of them. The selected tokens of a sparse layer are served
    according to the attention shape, for an SRAM that holds alpha * context
    tokens per request. For a mix, the hit fraction is averaged over its heads
    outside the step's dense layers.
    """
    if not step.uniform:
        raise NotImplementedError(f"the sparse-read SRAM mode supports uniform dense models only; {step.model} has layer groups or experts")
    sp, context = step.sparsity, step.context
    layer_fraction = sp.layer_fraction(context)
    if layer_fraction >= 1.0:
        return alpha
    dense = min(sp.dense_layers, step.n_layers)
    sparse = step.n_layers - dense
    if isinstance(attention, AttentionMix):
        hit = sram_hit_fraction_mix(attention.with_dense_layers(range(sp.dense_layers)), context, alpha * context, sp.token_budget)
    else:
        hit = sram_hit_fraction(attention, context, alpha * context, sp.token_budget)
    sram = dense * alpha + sparse * (alpha / sp.page_size + sp.token_budget / context * hit)
    return sram / (dense + sparse * layer_fraction)


def fits_in_hbm(step: DecodeStep, hw: HardwareConfig) -> bool:
    """Weights (all experts of an MoE model), KV cache and recurrent state fit in the HBM of all `hw.n_chips` chips."""
    # The SRAM holds a copy of part of the cache, so HBM must still hold all of it.
    return step.weight_capacity_bytes + step.kv_footprint_bytes + step.state_footprint_bytes <= hw.hbm_capacity * hw.n_chips


def chips_needed(step: DecodeStep, hw: HardwareConfig, max_chips: int) -> int | None:
    """Smallest power-of-two chip count up to `max_chips` whose HBM holds the step, or None if none does.

    Chip counts are powers of two because tensor parallelism splits the attention
    heads evenly across chips.
    """
    n = 1
    while n <= max_chips:
        if fits_in_hbm(step, replace(hw, n_chips=n)):
            return n
        n *= 2
    return None


def evaluate(
    step: DecodeStep, hw: HardwareConfig, attention: AttentionShape | AttentionMix | None = None
) -> RooflineResult:
    footprint = step.kv_footprint_bytes
    n = hw.n_chips
    alpha = 1.0 if footprint == 0 else min(1.0, hw.sram_capacity * n / footprint)
    share = alpha if attention is None or step.sparsity is None else _sparse_sram_share(step, attention, alpha)
    sram_kv = share * step.kv_traffic_bytes
    hbm_kv = step.kv_traffic_bytes - sram_kv
    return RooflineResult(
        step=step,
        hardware=hw.name,
        sram_resident_fraction=alpha,
        sram_kv_bytes=sram_kv,
        hbm_kv_bytes=hbm_kv,
        t_compute=step.flops / (hw.peak_flops * n),
        t_sram=sram_kv / (hw.sram_bandwidth * n),
        t_hbm=(step.weight_bytes + hbm_kv + step.state_traffic_bytes) / (hw.hbm_bandwidth * n),
        efficiency=hw.efficiency,
        feasible=fits_in_hbm(step, hw),
    )


def evaluate_decode(
    model: ModelConfig,
    context: int,
    batch: int,
    hw: HardwareConfig,
    kv_format: KVFormat = BF16,
    sparsity: QuestSparsity | None = None,
    bytes_per_weight: float = 2.0,
    attention: AttentionShape | AttentionMix | None = None,
    speculative: SpeculativeDecoding | None = None,
) -> RooflineResult:
    """Build the decode step for a workload and evaluate it on `hw`."""
    step = decode_step(model, context, batch, kv_format, sparsity, bytes_per_weight, speculative)
    return evaluate(step, hw, attention)
