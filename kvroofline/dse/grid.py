"""Design-space grid and area budgets (baseline spec, Sections 3 and 8.3).

Workload axes (model, context, batch) and the SRAM-bandwidth scenario are
held fixed while designs are compared; the remaining axes are the
interventions being compared.
"""

from dataclasses import dataclass

from kvroofline.workload.kv_formats import BF16, INT2_KIVI, INT4, INT8, KVFormat
from kvroofline.workload.model_params import LLAMA3_8B, LLAMA3_70B, ModelConfig


@dataclass(frozen=True)
class SweepGrid:
    # Workload
    models: tuple[ModelConfig, ...] = (LLAMA3_8B, LLAMA3_70B)
    contexts: tuple[int, ...] = tuple(2048 * 2**k for k in range(8))  # 2K to 256K
    batches: tuple[int, ...] = (1, 4, 16, 64, 256)

    # Scenario (D3): SRAM bandwidth costs no area in the model, so designs are compared at a fixed value
    sram_bandwidths: tuple[float, ...] = (3.8e12, 5.5e12, 8e12, 16e12)

    # Interventions
    kv_formats: tuple[KVFormat, ...] = (BF16, INT8, INT4, INT2_KIVI)
    sparsity_budgets: tuple[int | None, ...] = (None, 1024, 2048, 4096)  # D6; None = dense
    sram_mib: tuple[float, ...] = (32, 37.5, 64, 128, 256, 512, 1024)  # 37.5 = baseline
    hbm_bandwidths: tuple[float, ...] = (1.5e12, 2.5e12, 3.35e12, 4.8e12, 6.0e12)

    @property
    def designs_per_workload(self) -> int:
        return (
            len(self.sram_bandwidths)
            * len(self.kv_formats)
            * len(self.sparsity_budgets)
            * len(self.sram_mib)
            * len(self.hbm_bandwidths)
        )

    @property
    def size(self) -> int:
        return len(self.models) * len(self.contexts) * len(self.batches) * self.designs_per_workload


DEFAULT_GRID = SweepGrid()

AREA_BUDGETS_MM2 = (50.0, 100.0, 200.0, 400.0)  # D5
