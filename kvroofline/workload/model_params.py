"""Transformer configurations used in the study (baseline spec, Section 2.1; Phase 2 plan, Section 4).

Values are taken from each model's Hugging Face config.json; parameter counts
are from the model cards.

A model is either uniform (every layer the same grouped-query or multi-head
attention, dense feed-forward: the models of Phases 0 and 1) or described by
layer groups and an optional mixture of experts:

- `LayerGroup`: a set of layers with the same kind. "attention" is grouped-query or
  multi-head attention, optionally with a sliding window; "latent" is multi-head
  latent attention (MLA), which caches one latent and a decoupled RoPE key per
  token and layer; "recurrent" is a linear-attention or state-space layer with a
  fixed-size state per request.
- `MoESpec`: routed experts. The parameters not in routed experts (attention,
  embeddings, dense layers, shared experts) are always active.

The uniform case is the single group built from the model's own head fields, so
the models of Phases 0 and 1 are unchanged.
"""

from dataclasses import dataclass, field, replace

ATTENTION, LATENT, RECURRENT = "attention", "latent", "recurrent"
LAYER_KINDS = (ATTENTION, LATENT, RECURRENT)


@dataclass(frozen=True)
class LayerGroup:
    """Layers that share one attention kind and shape."""

    n_layers: int
    kind: str = ATTENTION
    n_heads: int = 0  # query heads (attention and latent)
    n_kv_heads: int = 0  # attention only
    head_dim: int = 0  # attention only
    window: int | None = None  # attention only: sliding window in tokens, None for global attention
    latent_dim: int = 0  # latent only: d_c
    rope_dim: int = 0  # latent only: d_r, the decoupled RoPE key
    state_elems: int = 0  # recurrent only: state elements per request per layer, incl. the convolution state
    state_bytes_per_elem: float = 2.0  # recurrent only: bytes per state element (released precision)
    state_flops_per_token: float = 0.0  # recurrent only: FLOPs per layer per request per step

    def __post_init__(self):
        if self.kind not in LAYER_KINDS:
            raise ValueError(f"unknown layer kind {self.kind!r}; expected one of {LAYER_KINDS}")
        if self.n_layers <= 0:
            raise ValueError("a layer group needs at least one layer")
        if self.window is not None and (self.kind != ATTENTION or self.window <= 0):
            raise ValueError("only attention layers have a window, and it must be positive")

    @property
    def caches_tokens(self) -> bool:
        """Attention and latent layers keep one cache entry per token; recurrent layers keep a fixed state."""
        return self.kind != RECURRENT

    @property
    def is_global(self) -> bool:
        """Attends to the whole context: attention without a window, or latent attention."""
        return self.caches_tokens and self.window is None

    @property
    def kv_elems_per_layer(self) -> int:
        """Cached elements per token per layer: 2 H_kv D_h (keys and values), or d_c + d_r for latent attention."""
        if self.kind == ATTENTION:
            return 2 * self.n_kv_heads * self.head_dim
        if self.kind == LATENT:
            return self.latent_dim + self.rope_dim
        return 0

    @property
    def kv_elems_per_token(self) -> int:
        """Cached elements per token over the layers of the group."""
        return self.n_layers * self.kv_elems_per_layer

    @property
    def attn_width(self) -> int:
        """H_Q D_h of an attention group: its attention FLOPs per cached token and layer are 4 times this."""
        return self.n_heads * self.head_dim

    @property
    def latent_flops_per_token(self) -> int:
        """Attention FLOPs per cached token and layer of latent attention with weight absorption: H (4 d_c + 2 d_r).

        Scores read the latent and the RoPE key (2 (d_c + d_r) per head), the value sum reads the latent (2 d_c per head).
        """
        return self.n_heads * (4 * self.latent_dim + 2 * self.rope_dim)

    def cached_tokens(self, context: int) -> int:
        """Tokens held per request: the context, capped at the window for windowed layers."""
        return context if self.window is None else min(context, self.window)


@dataclass(frozen=True)
class MoESpec:
    """Routed experts of a mixture-of-experts model.

    `expert_params` is the parameter count of one routed expert summed over all
    MoE layers (each layer routes independently, so the expected number of
    distinct experts read per layer applies to this sum).
    """

    n_experts: int
    top_k: int
    expert_params: float
    # Zipf exponent of expert popularity (Phase 2 plan, Section 4, item 8): expert i (1-based) is chosen with a
    # probability proportional to i^-s. 0 is uniform routing (the default); s > 0 is the skewed sensitivity case.
    routing_skew: float = 0.0

    def __post_init__(self):
        if not 0 < self.top_k <= self.n_experts:
            raise ValueError("top_k must be between 1 and n_experts")
        if self.routing_skew < 0:
            raise ValueError("routing_skew must be non-negative")

    def selection_probabilities(self) -> list[float]:
        """Probability that one token selects each expert, summing to k: q_i = min(1, c p_i) with p_i proportional
        to i^-s and c set so that the q_i sum to k (an expert cannot be chosen twice by one token)."""
        E, k = self.n_experts, self.top_k
        if self.routing_skew == 0:
            return [k / E] * E
        weights = [(i + 1) ** -self.routing_skew for i in range(E)]
        capped, q = 0, [0.0] * E  # the most popular experts saturate at 1 first
        while True:
            rest = sum(weights[capped:])
            c = (k - capped) / rest
            if capped == E or weights[capped] * c <= 1:
                break
            capped += 1
        for i in range(E):
            q[i] = 1.0 if i < capped else weights[i] * c
        return q

    def active_experts(self, batch: int) -> float:
        """Expected distinct experts read per layer by `batch` tokens under independent routing:
        sum_i 1 - (1 - q_i)^B, which is E (1 - (1 - k/E)^B) for uniform routing."""
        if self.routing_skew == 0:
            return self.n_experts * (1 - (1 - self.top_k / self.n_experts) ** batch)
        return sum(1 - (1 - q) ** batch for q in self.selection_probabilities())


@dataclass(frozen=True)
class ModelConfig:
    """A decoder-only model.

    For a uniform model (`groups` empty, `moe` None) the head fields describe every
    layer. For other models `groups` describes the layers and the head fields only
    summarize the main attention; `n_layers` is the total layer count.
    """

    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    n_params: float
    groups: tuple[LayerGroup, ...] = field(default=())
    moe: MoESpec | None = None
    native_context: int | None = None  # trained context length (Phase 2 plan, Section 2.2); None if not recorded

    def __post_init__(self):
        if self.groups and sum(g.n_layers for g in self.groups) != self.n_layers:
            raise ValueError(f"{self.name}: layer groups hold {sum(g.n_layers for g in self.groups)} layers, n_layers is {self.n_layers}")
        if self.moe is not None and self.moe.n_experts * self.moe.expert_params >= self.n_params:
            raise ValueError(f"{self.name}: routed experts exceed the total parameter count")

    @property
    def is_uniform(self) -> bool:
        """One grouped-query or multi-head attention shape on every layer, dense feed-forward (the Phase 0 and 1 models)."""
        return not self.groups and self.moe is None

    def require_uniform(self, what: str) -> None:
        """Raise for a model that `what` does not support: the closed forms of Phase 1 assume a uniform model."""
        if not self.is_uniform:
            raise NotImplementedError(f"{what} supports uniform dense models only; {self.name} has layer groups or experts")

    @property
    def layer_groups(self) -> tuple[LayerGroup, ...]:
        """The model's layer groups; for a uniform model, one attention group built from the head fields."""
        if self.groups:
            return self.groups
        return (LayerGroup(self.n_layers, ATTENTION, self.n_heads, self.n_kv_heads, self.head_dim),)

    @property
    def kv_elems_per_token(self) -> int:
        """Key and value elements stored per token across all layers: 2 * L * H_kv * D_h (uniform models only)."""
        self.require_uniform("kv_elems_per_token")
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim

    @property
    def attn_width(self) -> int:
        """Query width H_Q * D_h, the D in the attention FLOP count 4 * B * L * D * C (uniform models only)."""
        self.require_uniform("attn_width")
        return self.n_heads * self.head_dim

    def kv_elems_per_token_at(self, context: int) -> float:
        """Cached elements per token, averaged over `context` tokens: windowed layers hold at most their window."""
        return sum(g.kv_elems_per_token * g.cached_tokens(context) for g in self.layer_groups if g.caches_tokens) / context

    @property
    def shared_params(self) -> float:
        """Parameters read for every token: all parameters outside the routed experts."""
        if self.moe is None:
            return self.n_params
        return self.n_params - self.moe.n_experts * self.moe.expert_params

    @property
    def n_params_active(self) -> float:
        """Parameters used per token: the shared parameters plus top_k routed experts."""
        if self.moe is None:
            return self.n_params
        return self.shared_params + self.moe.top_k * self.moe.expert_params

    def weight_bytes(self, bytes_per_weight: float = 2.0) -> float:
        """Bytes of all stored weights: the capacity term."""
        return self.n_params * bytes_per_weight

    def weight_bytes_read(self, batch: int, bytes_per_weight: float = 2.0) -> float:
        """Weight bytes read by one decode step of `batch` requests.

        Dense models read every weight once (W = 2N in BF16, the convention of Phases 0 and 1,
        which counts the whole input embedding table). MoE models read the shared parameters
        and the distinct routed experts selected by the batch.
        """
        if self.moe is None:
            return self.weight_bytes(bytes_per_weight)
        return (self.shared_params + self.moe.expert_params * self.moe.active_experts(batch)) * bytes_per_weight


def with_routing_skew(model: "ModelConfig", skew: float) -> "ModelConfig":
    """The same model with Zipf-skewed expert routing (exponent `skew`); a model without experts is returned unchanged.
    The name is kept, so the evidence family and the configuration stay those of the model."""
    if model.moe is None:
        return model
    return replace(model, moe=replace(model.moe, routing_skew=skew))


LLAMA3_8B = ModelConfig(
    name="Llama-3-8B",
    n_layers=32,
    d_model=4096,
    n_heads=32,
    n_kv_heads=8,
    head_dim=128,
    n_params=8.03e9,
)

LLAMA3_70B = ModelConfig(
    name="Llama-3-70B",
    n_layers=80,
    d_model=8192,
    n_heads=64,
    n_kv_heads=8,
    head_dim=128,
    n_params=70.6e9,
)

MODELS = {m.name: m for m in (LLAMA3_8B, LLAMA3_70B)}
