"""How model architecture moves the governing ratios (phase 1 plan, Section 4.7). Relations only; Phase 2 applies them.

Each function returns the quantity that replaces one input of the ratios of `ratios.py`. The step
intensity with a weight FLOP rate nu (FLOP per weight byte per request; 1 for a dense BF16 model) is

    I = (B nu + I_kv rho) / (1 + rho).

No model configuration is added here: the arguments are architecture parameters. The relations, by move:

- Grouped-query attention: b is proportional to H_KV, and I_attn = (H_Q / H_KV) / s.
- Multi-head latent attention: b = L (d_c + d_r) * 2 B, and I_attn = H (4 d_c + 2 d_r) / ((d_c + d_r) * 2 B).
- Mixture of experts: W(B) = 2 (N_dense + N_e E (1 - (1 - k / E)^B)) for independent uniform routing, and
  nu = 2 (N_dense + k N_e) / W(B).
- Sliding window: b is multiplied by (1 - w) + w min(1, C_w / C) for a windowed share w of the layers, and
  rho from those layers is at most B C_w b_w / W.
- Speculative decoding with n drafted tokens: I is multiplied by n + 1 (a step verifies the last
  accepted token and the n drafted tokens, n + 1 positions per request), and the expected tokens per step are (1 - p^(n+1)) / (1 - p).
"""

from kvroofline.workload.kv_formats import FULL_PRECISION_BYTES
from kvroofline.workload.model_params import ModelConfig


def gqa_kv_bytes_per_token(model: ModelConfig, n_kv_heads: int) -> float:
    """Grouped-query attention: b is proportional to the number of KV heads at fixed query heads."""
    model.require_uniform("gqa_kv_bytes_per_token")
    return 2 * model.n_layers * n_kv_heads * model.head_dim * FULL_PRECISION_BYTES


def gqa_attn_intensity(n_heads: int, n_kv_heads: int, stored_size: float = 1.0) -> float:
    """I_kv = (H_q / H_kv) / s: raises the compute boundary's reach (smaller R - I_kv) as H_kv falls."""
    return n_heads / n_kv_heads / stored_size


def mla_kv_bytes_per_token(n_layers: int, latent_dim: int, rope_dim: int, bytes_per_value: float = FULL_PRECISION_BYTES) -> float:
    """Multi-head latent attention: one shared latent of `latent_dim` plus a decoupled key of `rope_dim` per layer."""
    return n_layers * (latent_dim + rope_dim) * bytes_per_value


def mla_attn_intensity(n_heads: int, latent_dim: int, rope_dim: int, bytes_per_value: float = FULL_PRECISION_BYTES) -> float:
    """FLOP per KV byte of MLA with weight absorption: H (4 d_c + 2 d_r) / ((d_c + d_r) bytes).

    All heads read the same latent, so intensity rises with the head count: b falls by about
    an order of magnitude (rho and phi fall with it) and I_kv rises toward R.
    """
    return n_heads * (4 * latent_dim + 2 * rope_dim) / ((latent_dim + rope_dim) * bytes_per_value)


def moe_active_experts(n_experts: int, top_k: int, batch: int) -> float:
    """Expected number of distinct experts read in one step with independent uniform routing: E (1 - (1 - k / E)^B)."""
    return n_experts * (1 - (1 - top_k / n_experts) ** batch)


def moe_weight_bytes(dense_params: float, params_per_expert: float, n_experts: int, top_k: int, batch: int,
                     bytes_per_weight: float = FULL_PRECISION_BYTES) -> float:
    """W of a step: the dense parameters plus the experts read by the batch. Below the full model for small B, so rho is higher."""
    return bytes_per_weight * (dense_params + params_per_expert * moe_active_experts(n_experts, top_k, batch))


def moe_weight_flop_rate(dense_params: float, params_per_expert: float, top_k: int, weight_bytes: float) -> float:
    """nu: weight FLOP per weight byte read, per request: 2 (dense + top_k experts) / W. Below 1 when W is the whole model."""
    return 2 * (dense_params + params_per_expert * top_k) / weight_bytes


def sliding_window_kv_factor(context: int, window: int, windowed_layer_share: float) -> float:
    """Factor on b (and so on K and F): the windowed layers store min(C, window) tokens. Tends to 1 - share as C grows."""
    return (1 - windowed_layer_share) + windowed_layer_share * min(1.0, window / context)


def sliding_window_traffic_cap(batch: int, window: int, bytes_per_token_windowed: float, weight_bytes: float) -> float:
    """Upper bound on rho contributed by the windowed layers: B window b_windowed / W, whatever the context."""
    return batch * window * bytes_per_token_windowed / weight_bytes


def speculative_intensity(intensity: float, n_draft: int) -> float:
    """I of a step that verifies the last accepted token and `n_draft` drafted tokens, (n_draft + 1) positions: (n_draft + 1) I.

    Weights and KV are read once, the FLOPs are n_draft + 1 times larger.
    """
    return (n_draft + 1) * intensity


def speculative_tokens_per_step(acceptance: float, n_draft: int) -> float:
    """Expected tokens per step for per-token acceptance probability p and `n_draft` drafted tokens: (1 - p^(n_draft + 1)) / (1 - p)."""
    return float(n_draft + 1) if acceptance == 1 else (1 - acceptance ** (n_draft + 1)) / (1 - acceptance)
