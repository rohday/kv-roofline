"""Phase 3 fit matrix: data class × technology on every measure (`kvroofline.memory.fit_matrix`)."""

import math

import pytest

from kvroofline.cost.hbm import HBM_GENERATIONS, HBMConfig
from kvroofline.memory import fit_matrix as fm
from kvroofline.memory import three_tier as tt
from kvroofline.memory.requirements_report import OPERATING_POINTS, REFERENCE_MODELS
from kvroofline.memory.technologies import BY_KEY
from kvroofline.workload import decode_step
from kvroofline.workload.model_zoo import ZOO

WORST, CELLS = fm.matrix(REFERENCE_MODELS, OPERATING_POINTS, 50.0, 1024, 5.0)


def test_chip_counts_follow_the_weights():
    assert fm.weight_chips("Llama-3-8B") == 1 and fm.weight_chips("Llama-3-70B") == 1
    assert fm.weight_chips("DeepSeek-V3") == 8


def test_weight_read_requirement_is_the_largest_model_per_chip():
    # Llama-3-70B on one chip at 50 steps per second (weights do not depend on the batch)
    step = decode_step(ZOO["Llama-3-70B"], 4096, 1)
    assert WORST["weights"].read == pytest.approx(step.data_class("weights").bytes_read * 50, rel=1e-9)
    hbm4 = tt.main_tier(HBMConfig(HBM_GENERATIONS[2], 6))
    assert CELLS[("weights", "hbm4")][fm.READ].margin == pytest.approx(hbm4.read_bandwidth / WORST["weights"].read)
    assert CELLS[("weights", "hbm4")][fm.READ].passed and not CELLS[("weights", "hbm3")][fm.READ].passed


def test_granularity_is_the_effective_bandwidth_share():
    t, _ = fm.tier(BY_KEY["hbm3"])
    g = WORST["kv_global"].granularity
    share = CELLS[("kv_global", "hbm3")][fm.GRANULARITY].margin
    assert share == pytest.approx(t.effective_bandwidth(t.read_bandwidth, g) / t.read_bandwidth)
    assert share < fm.GRANULARITY_SHARE  # 16-token pages miss 90 % of HBM's peak (step 4)


def test_endurance_and_errors():
    assert not CELLS[("recurrent_state", "stt-mram")][fm.ENDURANCE].passed
    assert math.isinf(CELLS[("recurrent_state", "hbm3")][fm.ENDURANCE].margin)
    assert CELLS[("kv_global", "ssd")][fm.ERRORS].passed  # flash relies on its own ECC
    assert CELLS[("kv_global", "stt-mram")][fm.ERRORS].passed is None  # inside the tolerated range: Phase 4
    assert CELLS[("kv_global", "sram")][fm.ERRORS].passed


def test_reram_has_no_bandwidth_values():
    assert CELLS[("weights", "reram")][fm.READ].passed is None
