"""Closed-form analysis of the decode model: governing ratios, boundaries, ceilings, energy floor and model-side moves.

The package namespace exports the entry points; the formulas are in the submodules (`ratios`, `step`, `boundaries`,
`ceilings`, `energy`, `sequence`, `efficiency`, `design`, `model_moves`).
"""

from kvroofline.analysis.design import Design, Metrics, metrics
from kvroofline.analysis.efficiency import Improvement, improvement
from kvroofline.analysis.energy import EnergyTerms, energy_floor, energy_per_token
from kvroofline.analysis.ratios import Ratios, ratios
from kvroofline.analysis.sequence import BottleneckSequence, bottleneck_sequence
from kvroofline.analysis.step import step_time, throughput

__all__ = [
    "BottleneckSequence",
    "Design",
    "EnergyTerms",
    "Improvement",
    "Metrics",
    "Ratios",
    "bottleneck_sequence",
    "energy_floor",
    "energy_per_token",
    "improvement",
    "metrics",
    "ratios",
    "step_time",
    "throughput",
]
