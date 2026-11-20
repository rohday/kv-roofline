"""Workload side of the decode model: model configurations, KV formats, sparse reads, attention, per-step FLOPs and traffic."""

from kvroofline.workload.analytical_decode import (
    DATA_CLASSES,
    DataClassRecord,
    DecodeStep,
    decode_step,
    flat_roofline_time,
    hbm_capacity_context,
    kv_weight_crossover,
)
from kvroofline.workload.attention import AttentionMix, AttentionShape
from kvroofline.workload.kv_formats import ALL_KV_FORMATS, BF16, FP8, INT2_KIVI, INT4, INT8, KV_FORMATS, KVFormat
from kvroofline.workload.model_params import (
    ATTENTION,
    LATENT,
    LLAMA3_8B,
    LLAMA3_70B,
    MODELS,
    RECURRENT,
    LayerGroup,
    ModelConfig,
    MoESpec,
)
from kvroofline.workload.sparsity import QuestSparsity
from kvroofline.workload.speculative import SpeculativeDecoding

__all__ = [
    "ALL_KV_FORMATS",
    "ATTENTION",
    "BF16",
    "DATA_CLASSES",
    "FP8",
    "INT2_KIVI",
    "INT4",
    "INT8",
    "KV_FORMATS",
    "LATENT",
    "LLAMA3_8B",
    "LLAMA3_70B",
    "MODELS",
    "RECURRENT",
    "AttentionMix",
    "AttentionShape",
    "DataClassRecord",
    "DecodeStep",
    "KVFormat",
    "LayerGroup",
    "ModelConfig",
    "MoESpec",
    "QuestSparsity",
    "SpeculativeDecoding",
    "decode_step",
    "flat_roofline_time",
    "hbm_capacity_context",
    "kv_weight_crossover",
]
