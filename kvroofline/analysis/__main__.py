"""Print the tables of the closed-form analysis (bottleneck sequence, ratios and ceilings, switch points, compute boundary, improvement per mm2 and per W).

Run from the repository root:

    python -m kvroofline.analysis          # compact tables as in results.md
    python -m kvroofline.analysis --full   # bottleneck sequence of all KV formats and budgets, as CSV
"""

import argparse
import math
from dataclasses import replace

from kvroofline.analysis.boundaries import (
    best_byte_reduction,
    capacity_context,
    compute_boundary_context,
    compute_context_limit,
    compute_context_limit_fitting,
    kv_over_hbm_switch_ratio,
    traffic_ratio_at_wall,
)
from kvroofline.analysis.ceilings import (
    compression_ceiling,
    compression_speedup,
    hbm_ceiling,
    sram_bandwidth_ratio_for_gain,
    sram_ceiling,
    sram_gain_from_capacity,
    sram_hit_share_for_gain,
    speedup,
)
from kvroofline.analysis.design import Design
from kvroofline.analysis.efficiency import improvement
from kvroofline.analysis.energy import compression_energy_reduction, energy_floor, energy_per_token
from kvroofline.analysis.ratios import ratios
from kvroofline.analysis.sequence import BottleneckSequence, bottleneck_sequence
from kvroofline.analysis.step import bandwidth_ratio, hit_share
from kvroofline.cost.params import NOMINAL
from kvroofline.memory.hardware import BASELINE
from kvroofline.workload import BF16, INT2_KIVI, INT4, INT8, LLAMA3_8B, LLAMA3_70B, QuestSparsity

MiB = 2**20
GiB = 2**30
MODELS = (LLAMA3_8B, LLAMA3_70B)
BATCHES = (1, 4, 16, 64, 256)
COMPACT_BATCHES = (1, 16, 256)
FORMATS = (BF16, INT8, INT4, INT2_KIVI)
COMPACT_FORMATS = (BF16, INT2_KIVI)
BUDGETS = (None, 1024, 2048, 4096)
REFERENCE_WORKLOADS = ((LLAMA3_8B, 8192, 1), (LLAMA3_8B, 32768, 16), (LLAMA3_70B, 32768, 4))
HBM_BASE = BASELINE.hbm_bandwidth
HBM_ORIGINAL_TOP, HBM_TOP = 6e12, 12e12  # top of the original grid and the stack limit (6 HBM4 stacks)
K_ORIGINAL, K_TOP = HBM_ORIGINAL_TOP / HBM_BASE, HBM_TOP / HBM_BASE
SRAM_BANDWIDTHS = (3.8e12, 5.5e12, 8e12, 16e12)


def tokens(value: float | None) -> str:
    if value is None:
        return "none"
    if math.isinf(value):
        return "-"
    return f"{value:,.0f}"


def fmt(value: float | None, spec: str = ".3g") -> str:
    return "none" if value is None else format(value, spec)


def hw(**kwargs):
    return replace(BASELINE, name="design", **kwargs)


def sequence_cell(seq: BottleneckSequence) -> str:
    return f"{tokens(seq.c1)} / {tokens(seq.c2)} / {tokens(seq.c3_score_kept_098)} : {'<'.join(seq.order())}"


def print_sequence_tables() -> None:
    print("Bottleneck sequence, dense reads: C1 / C2 (one chip) / C3 (score kept 0.98), in tokens, then the order of the three. '-' means no accuracy limit (uncompressed).")
    for model in MODELS:
        print(f"\n{model.name}\n")
        print("| Batch | " + " | ".join(f.name for f in COMPACT_FORMATS) + " |")
        print("|---|" + "---|" * len(COMPACT_FORMATS))
        for batch in COMPACT_BATCHES:
            print(f"| {batch} | " + " | ".join(sequence_cell(bottleneck_sequence(model, batch, f)) for f in COMPACT_FORMATS) + " |")


def print_full_sequence() -> None:
    print("model,batch,kv_format,budget,c1,c2,c3_score_kept_098,c3_score_kept_095,order_098,order_095")
    for model in MODELS:
        for batch in BATCHES:
            for f in FORMATS:
                for budget in BUDGETS:
                    s = bottleneck_sequence(model, batch, f, None if budget is None else QuestSparsity(budget))
                    print(
                        f"{model.name},{batch},{f.name},{budget or 0},{s.c1:.0f},{s.c2:.0f},{s.c3_score_kept_098},{s.c3_score_kept_095},"
                        f"{'<'.join(s.order())},{'<'.join(s.order(0.95))}"
                    )


def print_ratio_table() -> None:
    print(f"\nGoverning ratios and ceilings of the baseline (BF16, dense reads), SRAM bandwidth {BASELINE.sram_bandwidth / 1e12} TB/s, HBM bandwidth factor k = {K_TOP:.3f}\n")
    print("| Workload | rho | phi | I | I / R | ceiling of KV compression (1 + rho) | ceiling of higher HBM bandwidth min(k, tau_0 / tau_c) | ceiling of larger SRAM (h = 1) |")
    print("|---|---|---|---|---|---|---|---|")
    for model, context, batch in REFERENCE_WORKLOADS:
        r = ratios(model, context, batch)
        print(
            f"| {model.name}, {context // 1024}K, B={batch} | {r.traffic_ratio:.3f} | {r.capacity_ratio:.3f} | {r.intensity:.2f} | {r.intensity_over_ridge:.4f} "
            f"| {compression_ceiling(r.traffic_ratio):.3f} | {hbm_ceiling(r, K_TOP):.3f} "
            f"| {sram_ceiling(r.traffic_ratio, bandwidth_ratio(r), hit_share(r)):.4f} |"
        )
    print("\nTraffic ratio at the capacity wall on one chip (any batch size; the traffic ratio of a dense-read workload that just fits)\n")
    for model in MODELS:
        print(f"- {model.name}: rho = {traffic_ratio_at_wall(model):.3f}")


def print_capacity_table() -> None:
    print("\nCapacity wall C2 by chip count (batch 16; 192 GB per chip), in tokens\n")
    print("| Model | KV format | 1 chip | 2 chips | 4 chips | 8 chips |")
    print("|---|---|---|---|---|---|")
    for model in MODELS:
        for f in COMPACT_FORMATS:
            print(f"| {model.name} | {f.name} | " + " | ".join(tokens(capacity_context(model, 16, f, BASELINE, n)) for n in (1, 2, 4, 8)) + " |")


def print_sram_requirements() -> None:
    print("\nLarger SRAM: hit share h and bandwidth ratio q needed for a summed-bound gain G over a baseline without SRAM (x0 = 0). q is against the baseline HBM bandwidth.\n")
    print("| Workload | rho | G | h at q = 1.64 (5.5 TB/s) | h at q = 4.78 (16 TB/s) | h at q = 20 | q needed at h = 1 | SRAM size for h at q = 4.78 |")
    print("|---|---|---|---|---|---|---|---|")
    for model, context, batch in REFERENCE_WORKLOADS[1:]:
        r = ratios(model, context, batch)
        for gain in (1.2, 2.0):
            hs = [sram_hit_share_for_gain(r.traffic_ratio, q, gain) for q in (5.5e12 / HBM_BASE, 16e12 / HBM_BASE, 20.0)]
            q_need = sram_bandwidth_ratio_for_gain(r.traffic_ratio, gain)
            size = None if hs[1] is None else hs[1] * r.kv_footprint_bytes / GiB
            print(
                f"| {model.name}, {context // 1024}K, B={batch} | {r.traffic_ratio:.2f} | {gain} | {fmt(hs[0], '.2f')} | {fmt(hs[1], '.2f')} | {fmt(hs[2], '.2f')} "
                f"| {fmt(q_need, '.2f')} | {'none' if size is None else format(size, '.1f') + ' GiB'} |"
            )
    print("\nLargest gain of 1 GiB of SRAM (at F = S_SRAM, dense reads) by SRAM bandwidth, and q against the baseline and against 12 TB/s HBM\n")
    print("| SRAM bandwidth (TB/s) | q (3.35 TB/s HBM) | q (12 TB/s HBM) | Llama-3-8B | Llama-3-70B |")
    print("|---|---|---|---|---|")
    for bw in SRAM_BANDWIDTHS:
        q = bw / HBM_BASE
        gains = []
        for model in MODELS:
            w = model.weight_bytes()
            gains.append(sram_gain_from_capacity(GiB / w, GiB / w, BASELINE.sram_capacity / w, q))
        print(f"| {bw / 1e12} | {q:.2f} | {bw / HBM_TOP:.2f} | {gains[0]:.4f} | {gains[1]:.4f} |")
    q = SRAM_BANDWIDTHS[-1] / HBM_BASE
    for model in MODELS[:1]:
        w = model.weight_bytes()
        gain = sram_gain_from_capacity(1.0, 1.0, 0.0, q)
        area = w / MiB * NOMINAL.sram_area_mm2_per_mib
        print(f"\nS_SRAM = W (x = 1) at q = {q:.2f}: gain {gain:.3f} at rho = 1; {model.name}: S_SRAM = {w / 1e9:.1f} GB, {area:,.0f} mm2 at {NOMINAL.sram_area_mm2_per_mib} mm2 per MiB")
    r = ratios(LLAMA3_8B, 32768, 16)
    print(f"Whole KV cache in SRAM, {LLAMA3_8B.name} 32K B=16 (rho = {r.traffic_ratio:.2f}), (1 + rho) / (1 + rho / q): "
          f"{sram_ceiling(r.traffic_ratio, q):.3f} at q = {q:.2f}, {sram_ceiling(r.traffic_ratio, 5.5e12 / HBM_BASE):.3f} at q = 1.64")


def print_switch_tables() -> None:
    print(f"\nSwitch point rho* = (k - 1) / (1 - k / r) as a function of r, for k = {K_ORIGINAL:.2f} (6 TB/s) and k = {K_TOP:.2f} (12 TB/s); 'none' for r <= k\n")
    print("| r | rho* (k = 1.79) | rho* (k = 3.58) |")
    print("|---|---|---|")
    for r in (2, 4, 6, 8, 16, 40, math.inf):
        print(f"| {r} | " + " | ".join(fmt(kv_over_hbm_switch_ratio(k, r) if not math.isinf(r) else k - 1, ".2f") for k in (K_ORIGINAL, K_TOP)) + " |")
    print("\nLlama-3-8B: best byte reduction r of the grid at a context, inside the published accuracy range (score kept 0.98) and without the restriction, and rho* for each\n")
    print("| Context | r (in range) | rho* (k = 1.79) | rho* (k = 3.58) | r (unrestricted) | rho* (k = 1.79) | rho* (k = 3.58) |")
    print("|---|---|---|---|---|---|---|")
    for context in (2048 * 2**i for i in range(8)):
        cells = []
        for score_kept in (0.98, None):
            r = best_byte_reduction(LLAMA3_8B, context, FORMATS, BUDGETS[1:], score_kept)
            cells += [f"{r:.2f}", *(fmt(kv_over_hbm_switch_ratio(k, r), ".2f") for k in (K_ORIGINAL, K_TOP))]
        print(f"| {context:,} | " + " | ".join(cells) + " |")


def print_energy_table() -> None:
    print("\nEnergy per token (mJ) at B = 1, 256 and the floor B -> infinity, baseline hardware (HBM3 3.9 pJ/bit; HBM4 2.2 pJ/bit at 12 TB/s)\n")
    print("| Workload | Design | B=1 | B=256 | Floor | Weights | KV | Compute | Static |")
    print("|---|---|---|---|---|---|---|---|---|")
    for model, context in ((LLAMA3_8B, 131072), (LLAMA3_70B, 32768)):
        for name, f, sp, bw in (("BF16", BF16, None, HBM_BASE), ("2-bit KIVI", INT2_KIVI, None, HBM_BASE),
                                ("BF16 + Quest 1K", BF16, QuestSparsity(1024), HBM_BASE), ("BF16, 12 TB/s HBM4", BF16, None, HBM_TOP)):
            h = hw(hbm_bandwidth=bw)
            e1, e256 = (energy_per_token(ratios(model, context, b, f, sp, h)).total * 1e3 for b in (1, 256))
            fl = energy_floor(ratios(model, context, 1, f, sp, h))
            print(f"| {model.name}, {context // 1024}K | {name} | {e1:.1f} | {e256:.1f} | {fl.total * 1e3:.1f} | {fl.weights * 1e3:.0f} | {fl.kv * 1e3:.1f} | {fl.compute * 1e3:.1f} | {fl.static * 1e3:.1f} |")
    print("\nEnergy reduction of 2-bit KIVI against the speedup, no SRAM (Amdahl forms, memory-bound)\n")
    print("| Workload | rho | r = 1 / (s f) | Speedup (1 + rho) / (1 + rho / r) | Energy reduction, closed form | Energy reduction, exact |")
    print("|---|---|---|---|---|---|")
    for model, context, batch in ((LLAMA3_8B, 131072, 4), (LLAMA3_8B, 32768, 16), (LLAMA3_70B, 32768, 4)):
        base = ratios(model, context, batch, hw=hw(sram_capacity=0))
        design = ratios(model, context, batch, INT2_KIVI, hw=hw(sram_capacity=0))
        r = 1 / (design.stored_size * design.read_fraction)
        print(
            f"| {model.name}, {context // 1024}K, B={batch} | {base.traffic_ratio:.2f} | {r:.2f} | {compression_speedup(base.traffic_ratio, r):.3f} "
            f"| {compression_energy_reduction(base, design):.3f} | {energy_per_token(base).total / energy_per_token(design).total:.3f} |"
        )


def print_compute_boundary() -> None:
    fast = hw(hbm_bandwidth=HBM_TOP)
    print("\nCompute boundary C_comp at B = 256 (BF16, dense reads) by HBM bandwidth, in tokens ('none': B <= R)\n")
    print("| Model | " + " | ".join(f"{bw} TB/s (R = {BASELINE.peak_flops / (bw * 1e12):.0f})" for bw in (4.8, 6, 8, 10, 12)) + " |")
    print("|---|" + "---|" * 5)
    for model in MODELS:
        cells = [tokens(compute_boundary_context(model, 256, BASELINE.peak_flops / (bw * 1e12))) for bw in (4.8, 6, 8, 10, 12)]
        print(f"| {model.name} | " + " | ".join(cells) + " |")
    print(f"\nContext limit C_inf above which no batch size is compute-bound (12 TB/s, R = {fast.peak_flops / fast.hbm_bandwidth:.1f}), and the largest context at which the smallest compute-bound batch fits in HBM on 1 and on 8 chips, in tokens\n")
    print("| Model | KV format | C_inf | fits 8 chips | fits 1 chip |")
    print("|---|---|---|---|---|")
    for model in MODELS:
        for name, f, sp in (("BF16", BF16, None), ("2-bit KIVI", INT2_KIVI, None), ("BF16 + Quest 1K", BF16, QuestSparsity(1024)), ("2-bit KIVI + Quest 1K", INT2_KIVI, QuestSparsity(1024))):
            c_inf = compute_context_limit(model, fast.peak_flops / fast.hbm_bandwidth, f, sp)
            on8, on1 = (compute_context_limit_fitting(model, replace(fast, n_chips=n), f, sp) for n in (8, 1))
            print(f"| {model.name} | {name} | {tokens(c_inf)} | {tokens(on8)} | {tokens(on1)} |")


def intervention_designs() -> list[tuple[str, str, Design]]:
    return [
        ("HBM", "4.8 TB/s (5 HBM3E)", Design(hw=hw(hbm_bandwidth=4.8e12))),
        ("HBM", "6 TB/s (6 HBM3E)", Design(hw=hw(hbm_bandwidth=6e12))),
        ("HBM", "8 TB/s (4 HBM4)", Design(hw=hw(hbm_bandwidth=8e12))),
        ("HBM", "12 TB/s (6 HBM4)", Design(hw=hw(hbm_bandwidth=12e12))),
        ("KV", "INT4", Design(INT4)),
        ("KV", "2-bit KIVI", Design(INT2_KIVI)),
        ("KV", "Quest 1K", Design(BF16, QuestSparsity(1024))),
        ("KV", "2-bit KIVI + Quest 1K", Design(INT2_KIVI, QuestSparsity(1024))),
        ("SRAM", "+256 MiB", Design(hw=hw(sram_capacity=256 * MiB))),
        ("SRAM", "+1 GiB", Design(hw=hw(sram_capacity=1024 * MiB))),
    ]


def print_efficiency_table() -> None:
    model, context, batch = REFERENCE_WORKLOADS[1]
    print(f"\nImprovement per added mm2 and per added W over the baseline, {model.name}, {context // 1024}K, B={batch} (SRAM bandwidth {BASELINE.sram_bandwidth / 1e12} TB/s).")
    print("'none': the design adds no area (or power), or removes some, so a quotient per added unit is undefined.")
    print("iota = I_hbm / R (KV bytes served by SRAM excluded); S is the speedup; dA and dP are the added area and the change in average power; dE is the change in energy per token in mJ.\n")
    print("| Intervention | Design | S | iota gain | dA (mm2) | dP (W) | (S - 1) per mm2 | d(iota) per mm2 | dE per mm2 (mJ) | d(iota) per W |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for kind, name, design in intervention_designs():
        imp = improvement(model, context, batch, Design(), design)
        print(
            f"| {kind} | {name} | {imp.speedup:.3f} | {imp.intensity_gain:.3f} | {imp.added_area_mm2:.1f} | {imp.added_power_w:.1f} "
            f"| {fmt(imp.speedup_gain_per_mm2)} | {fmt(imp.d_iota_per_mm2)} | {fmt(imp.d_energy_per_mm2)} | {fmt(imp.d_iota_per_w)} |"
        )


def print_derived_quantities() -> None:
    print("\nDerived quantities\n")
    quest = QuestSparsity(1024)
    for model in MODELS:
        floor = ratios(model, 10**9, 1, BF16, quest).read_fraction
        i_kv = max((ratios(model, 2048 * 2**j, 1, f).kv_intensity, f.name, 2048 * 2**j) for f in FORMATS[1:] for j in range(8))
        print(f"- {model.name}: W = {model.weight_bytes() / 1e9:.2f} GB, f floor of Quest 1K = {floor:.3f}, largest I_kv over the grid contexts = {i_kv[0]:.1f} FLOP/B ({i_kv[1]}, {i_kv[2]:,} tokens)")
    w_ratio = LLAMA3_70B.weight_bytes() / LLAMA3_8B.weight_bytes()
    b_ratio = LLAMA3_70B.kv_elems_per_token / LLAMA3_8B.kv_elems_per_token
    print(f"- Llama-3-70B over Llama-3-8B: W {w_ratio:.2f}, b {b_ratio:.2f}, rho at equal C * B {b_ratio / w_ratio:.3f}")
    r = ratios(LLAMA3_8B, 131072, 1, INT2_KIVI)
    print(f"- Llama-3-8B, 128K, 2-bit KIVI: I_dq = {r.dequant_intensity:.2f} FLOP/B, I_attn = {r.attn_intensity:.2f} FLOP/B")
    r = ratios(LLAMA3_8B, 131072, 1)
    print(f"- Llama-3-8B, 128K, BF16: attention FLOP over weight FLOP = {r.attn_intensity * r.kv_traffic_bytes / (r.batch * r.weight_bytes):.2f}")
    r = ratios(LLAMA3_8B, 131072, 256)
    print(f"- Llama-3-8B, 128K, B=256, BF16: KV cache {r.kv_footprint_bytes / 2**40:.2f} TiB; HBM of 8 chips {8 * BASELINE.hbm_capacity / 2**40:.2f} TiB")
    print(f"- Ridge point: baseline {BASELINE.peak_flops / HBM_BASE:.1f}, at 12 TB/s {BASELINE.peak_flops / HBM_TOP:.1f} FLOP/B")
    print("- Speedup of higher HBM bandwidth (12 TB/s), of 2-bit KIVI + Quest 1K, and of both, with their product (closed forms):")
    kv, fast = Design(INT2_KIVI, quest), Design(hw=hw(hbm_bandwidth=HBM_TOP))
    both = Design(INT2_KIVI, quest, hw(hbm_bandwidth=HBM_TOP))
    for model, context, batch in ((LLAMA3_8B, 32768, 16), (LLAMA3_8B, 2048, 256)):
        s_kv, s_fast, s_both = (speedup(model, context, batch, Design(), d) for d in (kv, fast, both))
        print(f"  {model.name}, {context // 1024}K, B={batch}: {s_fast:.3f}, {s_kv:.3f}, both {s_both:.3f}, product {s_kv * s_fast:.3f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="print the bottleneck sequence of every KV format and budget as CSV")
    args = parser.parse_args(argv)
    if args.full:
        print_full_sequence()
        return
    print_sequence_tables()
    print_ratio_table()
    print_capacity_table()
    print_sram_requirements()
    print_switch_tables()
    print_energy_table()
    print_compute_boundary()
    print_efficiency_table()
    print_derived_quantities()


main()
