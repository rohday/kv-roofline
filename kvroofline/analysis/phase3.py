"""Closed-form tables of Phase 3 (Phase 3 plan, Sections 5 and 9 item 4), for the reference subset of models.

`render()` returns docs/phase3-closed-forms.md; scripts/closed_forms/report.py writes it, and a test checks it is current.
Every value is a closed form of `kvroofline/analysis/three_tier_forms.py` (verified against the three-tier model by
`python -m kvroofline.dse.verify_phase3`), at each tier's peak bandwidth unless a table says otherwise.
"""

from __future__ import annotations

import math

from kvroofline.analysis import three_tier_forms as tf
from kvroofline.cost.energy import GiB, MiB
from kvroofline.cost.hbm import BASELINE_HBM, HBM_GENERATIONS, HBMConfig
from kvroofline.analysis.phase2 import weight_chips
from kvroofline.memory import three_tier as tt
from kvroofline.memory.hardware import BASELINE
from kvroofline.memory.requirements import SPEED_TARGETS
from kvroofline.memory.technologies import BY_KEY
from kvroofline.workload.model_zoo import ZOO

# Reference subset (plan, Section 7 item 3; Section 11 item 3): two dense models, one MoE model, the MLA model and a hybrid
REFERENCE = ("Llama-3-8B", "Llama-3-70B", "Qwen3-30B-A3B", "DeepSeek-V3", "Qwen3-Next-80B-A3B")
MAINS = {"5x HBM3": BASELINE_HBM, "6x HBM4": HBMConfig(HBM_GENERATIONS[2], 6)}
ON_CHIP = ("sram", "sram-3d", "edram-si", "edram-os", "stt-mram", "sot-mram")
CAPACITY = {"4x LPDDR5X": ("lpddr5x", 4), "4x CXL DDR5": ("cxl-ddr5", 4), "1x HBF": ("hbf", 1), "4x SSD": ("ssd", 4)}
LABELS = {"sram": "Planar SRAM", "sram-3d": "3D SRAM", "edram-si": "Gain cell (Si)", "edram-os": "Gain cell (IGZO)",
          "stt-mram": "STT-MRAM", "sot-mram": "SOT-MRAM"}
GAINS = (1.2, 2.0)
EPS = (0.10, 0.25)
RETICLE_MM2 = 858.0


def _chips(name: str) -> int:
    return weight_chips(ZOO[name], 2.0) or 8


def _num(x: float | None, fmt: str = "{:,.3g}") -> str:
    return "—" if x is None else fmt.format(x)


def _area(key: str, capacity: float) -> float:
    """mm² of on-chip technology `key` holding `capacity` data bytes (raw density, ECC overhead)."""
    t = BY_KEY[key]
    e = t.ecc_overhead.nominal if t.ecc_overhead else 0.0
    return capacity * (1 + e) / (t.density_mib_per_mm2.nominal * MiB)


def _q(key: str, main: tt.Tier) -> float:
    return tt.on_chip_tier(key, capacity=GiB).read_bandwidth / main.read_bandwidth


def on_chip_table() -> list[str]:
    base = tt.on_chip_tier("sram", capacity=BASELINE.sram_capacity)
    out = []
    for g in GAINS:
        out += [f"On-chip area per chip (mm²) for a gain of {g} over the baseline SRAM (37.5 MiB, 5.5 TB/s), at the "
                "context where the KV just fits on chip; '—' where no size reaches it (gain ≥ q):", "",
                "| Model | Chips | Batch | Main tier | " + " | ".join(LABELS[k] for k in ON_CHIP) + " |",
                "|---|---|---|---|" + "---|" * len(ON_CHIP)]
        for name in REFERENCE:
            n = _chips(name)
            for b in (1, 16):
                tr = tf.traffic(ZOO[name], 4096, b)
                for label, hbm in MAINS.items():
                    main = tt.main_tier(hbm)
                    q0 = base.read_bandwidth / main.read_bandwidth
                    x0 = n * base.capacity / tr.weights_read
                    cells = []
                    for key in ON_CHIP:
                        x = tf.on_chip_x_for_gain(g, _q(key, main), x0, q0, tr.rho_rec)
                        cells.append("—" if x is None else f"{_area(key, x * tr.weights_read / n):,.0f}")
                    out.append(f"| {name} | {n} | {b} | {label} | " + " | ".join(cells) + " |")
        out.append("")
    out += ["Bandwidth ratio q of each on-chip technology (data bandwidth after ECC) to the main tier:", "",
            "| Main tier | " + " | ".join(LABELS[k] for k in ON_CHIP) + " |", "|---|" + "---|" * len(ON_CHIP)]
    for label, hbm in MAINS.items():
        main = tt.main_tier(hbm)
        out.append(f"| {label} ({main.read_bandwidth / 1e12:.2f} TB/s) | " + " | ".join(f"{_q(k, main):.2f}" for k in ON_CHIP) + " |")
    return out + [""]


def hot_kv_table() -> list[str]:
    out = ["Hot KV on chip (dense reads): share h of the KV reads tier 0 must serve for a gain over no tier 0, and the "
           "gain ceiling at h = 1, for planar and 3D-stacked SRAM (the only technologies faster than HBM3; none is faster "
           "than six HBM4 stacks). 'Uniform' is the share 1 GiB per chip would serve without concentration (Cap_0 / F):", "",
           "| Model | Chips | Context | Batch | ρ_kv | ρ_rec | Technology | q | Ceiling | h for 1.2 | h for 2 | Uniform, 1 GiB |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    main = tt.main_tier(BASELINE_HBM)
    for name in REFERENCE:
        n = _chips(name)
        for c in (32768, 131072):
            tr = tf.traffic(ZOO[name], c, 16)
            for key in ("sram", "sram-3d"):
                q = _q(key, main)
                ceil = tf.hot_kv_gain(1.0, tr.rho_kv, tr.rho_rec, q)
                h = [tf.hot_kv_share_for_gain(g, tr.rho_kv, tr.rho_rec, q) for g in GAINS]
                uni = min(1.0, n * GiB / tr.kv_stored)
                out.append(f"| {name} | {n} | {c // 1024}K | 16 | {tr.rho_kv:.2f} | {tr.rho_rec:.3f} | "
                           f"{LABELS[key]} | {q:.2f} | {ceil:.2f} | {_num(h[0], '{:.0%}')} | {_num(h[1], '{:.0%}')} | {uni:.1%} |")
    return out + ["", "Main tier: five HBM3 stacks (3.35 TB/s). 'h for g' is '—' above the ceiling.", ""]


def _regime(tr: tf.Traffic, n: int, bw1: float) -> str:
    tc = tr.flops / (BASELINE.peak_flops * n)
    if tc >= tr.memory_bytes / bw1:
        return "compute"
    return "KV-traffic" if tr.rho_kv + tr.rho_rec > 1 else "weight-traffic"


def capacity_table() -> list[str]:
    main = tt.main_tier(BASELINE_HBM)
    out = ["Cold KV offload beyond the capacity wall (main tier: five HBM3 stacks, 192 GB per chip; dense reads). s is "
           "the share of the global KV in tier 2 and K_2 / M the share of the step's bytes it serves. Required tier-2 "
           "bandwidth (all chips): under the prefetch bound for no added time, and under the serial bound for a slowdown "
           "of 10 % and 25 % over an unlimited main tier, and under the prefetch bound for 10 % over the same reference "
           "(the prefetch bound can be faster than the reference, since tier 1 then reads fewer bytes). Regime: of the "
           "workload with an unlimited main tier.", "",
           "| Model | Chips | Batch | Context | C₂ | Regime | s | K₂ / M | Prefetch, no added time (TB/s) | Prefetch 10 % (TB/s) | Serial 10 % (TB/s) | Serial 25 % (TB/s) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for name in REFERENCE:
        m, n = ZOO[name], _chips(name)
        bw1, cap1 = main.read_bandwidth * n, main.capacity * n
        for b in (16, 128):
            wall = tf.capacity_wall(m, b, main.capacity, n)
            for c in (131072, 1048576):
                tr = tf.traffic(m, c, b)
                m1, k2 = tf.cold_kv_bytes(tr, cap1)
                if not k2:
                    continue
                rows.append((name, n, b, c, tr, m1, k2))
                out.append(f"| {name} | {n} | {b} | {c // 1024}K | {_num(wall, '{:,.0f}')} | {_regime(tr, n, bw1)} | "
                           f"{tf.cold_kv_share(tr, cap1):.2f} | {k2 / (m1 + k2):.2f} | "
                           f"{tf.capacity_bandwidth_prefetch(m1, k2, bw1) / 1e12:.2f} | "
                           f"{tf.capacity_bandwidth_prefetch_budget(m1, k2, bw1, 0.10) / 1e12:.2f} | "
                           + " | ".join(f"{tf.capacity_bandwidth_budget(m1, k2, bw1, e) / 1e12:.2f}" for e in EPS) + " |")
    out += ["", "Step memory time over that of an unlimited main tier with each capacity tier (peak bandwidth of all chips), "
            "serial bound / prefetch bound; '(over)' where the tier does not hold the offloaded KV:", "",
            "| Model | Batch | Context | " + " | ".join(f"{k} ({_cap_bw(v) / 1e9:,.0f} GB/s per chip)" for k, v in CAPACITY.items()) + " |",
            "|---|---|---|" + "---|" * len(CAPACITY)]
    for name, n, b, c, tr, m1, k2 in rows:
        cells = []
        bw1 = main.read_bandwidth * n
        t_ref = (m1 + k2) / bw1
        for key, units in CAPACITY.values():
            t2 = tt.capacity_tier(key, units)
            bw2 = t2.read_bandwidth * n
            serial = (m1 / bw1 + k2 / bw2) / t_ref
            prefetch = max(m1 / bw1, k2 / bw2) / t_ref
            over = " (over)" if tf.cold_kv_share(tr, main.capacity * n) * tr.kv_global_stored > t2.capacity * n else ""
            cells.append(f"{serial:.2f} / {prefetch:.2f}{over}")
        out.append(f"| {name} | {b} | {c // 1024}K | " + " | ".join(cells) + " |")
    out += ["", "The new capacity wall with each capacity tier (context in tokens, batch 16):", "",
            "| Model | Chips | C₂ (main only) | " + " | ".join(CAPACITY) + " |", "|---|---|---|" + "---|" * len(CAPACITY)]
    for name in REFERENCE:
        m, n = ZOO[name], _chips(name)
        walls = [tf.capacity_wall(m, 16, main.capacity + tt.capacity_tier(k, u).capacity, n) for k, u in CAPACITY.values()]
        out.append(f"| {name} | {n} | {_num(tf.capacity_wall(m, 16, main.capacity, n), '{:,.0f}')} | "
                   + " | ".join(_num(w, "{:,.0f}") if w is not None else "all" for w in walls) + " |")
    return out + [""]


def _cap_bw(spec) -> float:
    return tt.capacity_tier(*spec).read_bandwidth


def expert_table() -> list[str]:
    main = tt.main_tier(BASELINE_HBM)
    m = ZOO["DeepSeek-V3"]
    out = ["Expert offload for DeepSeek-V3 on fewer chips than hold its weights (8 in BF16), context 32K: routed experts "
           "resident in tier 1 (of 256, the most popular first; uniform routing), share of the step's bytes from tier 2, "
           "and the tier-2 bandwidth (all chips) for no added time (prefetch) and for 10 % slowdown (serial):", "",
           "| Chips | Batch | Resident experts | K₂ / M | Prefetch (TB/s) | Serial 10 % (TB/s) | 4x LPDDR5X per chip: serial / prefetch | 1x HBF per chip: serial / prefetch |",
           "|---|---|---|---|---|---|---|---|"]
    for n in (2, 4):
        for b in (1, 16, 128):
            tr = tf.traffic(m, 32768, b)
            bw1, cap1 = main.read_bandwidth * n, main.capacity * n
            m1, k2 = tf.expert_offload_bytes(tr, cap1)
            cells = []
            for key, units in (("lpddr5x", 4), ("hbf", 1)):
                bw2 = tt.capacity_tier(key, units).read_bandwidth * n
                t_ref = (m1 + k2) / bw1
                cells.append(f"{(m1 / bw1 + k2 / bw2) / t_ref:.2f} / {max(m1 / bw1, k2 / bw2) / t_ref:.2f}")
            out.append(f"| {n} | {b} | {tf.experts_resident(tr, cap1)} | {k2 / (m1 + k2):.2f} | "
                       f"{tf.capacity_bandwidth_prefetch(m1, k2, bw1) / 1e12:.2f} | "
                       f"{tf.capacity_bandwidth_budget(m1, k2, bw1, 0.10) / 1e12:.2f} | " + " | ".join(cells) + " |")
    return out + ["", "Times are memory times over that of an unlimited main tier (the step may be compute-bound at large batch).", ""]


def page_table() -> list[str]:
    out = ["Request size (bytes moved) at which each tier reaches 50 % and 90 % of its peak (real tiers: row locality, "
           "Little's law with 64 requests per independent channel, access size), and the share a Quest page of one head "
           "(16 tokens × 128 × 2 B = 4 KiB in BF16) and a dense 16-token page of Llama-3-8B (8 KV heads, 32 KiB) reach:", "",
           "| Tier | Peak (GB/s per chip) | k₀ | Stripe (B) | Latency (ns) | Requests in flight | Access (B) | 50 % at | 90 % at | Quest 4 KiB | Dense 32 KiB |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, tier in (("5x HBM3", tt.main_tier(BASELINE_HBM)), ("6x HBM4", tt.main_tier(MAINS["6x HBM4"])),
                        ("4x LPDDR5X", tt.capacity_tier("lpddr5x", 4)), ("4x CXL DDR5", tt.capacity_tier("cxl-ddr5", 4)),
                        ("1x HBF", tt.capacity_tier("hbf", 1)), ("4x SSD", tt.capacity_tier("ssd", 4))):
        sizes = [tf.request_bytes_for_share(s, tier.row_miss_k0, tier.stripe_bytes, tier.read_bandwidth, tier.latency_s,
                                            tier.outstanding, tier.access_bytes) for s in (0.5, 0.9)]
        share = [tier.effective_bandwidth(tier.read_bandwidth, g) / tier.read_bandwidth for g in (4096, 32768)]
        out.append(f"| {label} | {tier.read_bandwidth / 1e9:,.0f} | {tier.row_miss_k0:.2f} | {tier.stripe_bytes:,.0f} | "
                   f"{tier.latency_s * 1e9:,.0f} | {'—' if math.isinf(tier.outstanding) else f'{tier.outstanding:,.0f}'} | {tier.access_bytes:,.0f} | "
                   + " | ".join(_bytes(g) for g in sizes) + " | " + " | ".join(f"{s:.0%}" for s in share) + " |")
    return out + ["", "Reads smaller than the access size move a whole access: a 4 KiB flash page per read. The SSD keeps 225 "
                  "reads in flight per drive (its rated random-read IOPS times its read latency), so 4 KiB reads reach the "
                  "rated random-read bandwidth (73 % of the sequential peak) and larger reads the peak.", ""]


def _bytes(g: float | None) -> str:
    if g is None:
        return "—"
    return f"{g:,.0f} B" if g < 1024 else f"{g / 1024:,.3g} KiB"


def refresh_table() -> list[str]:
    out = ["Gain cells skip refresh when the KV they hold lives no longer than their retention: L_out ≤ retention × T. "
           "Longest output (tokens) without refresh:", "",
           "| Technology | Retention (s) | " + " | ".join(f"T = {t:.0f} tok/s" for t in SPEED_TARGETS) + " |",
           "|---|---|" + "---|" * len(SPEED_TARGETS)]
    for key in ("edram-si", "edram-os"):
        t = BY_KEY[key]
        ret = t.retention_s.nominal
        cells = []
        for s in SPEED_TARGETS:
            lout = tf.longest_output_without_refresh(ret, s)
            cells.append("none (always refreshed)" if lout < 1 else f"{lout:,.0f}")
        out.append(f"| {t.name} | {ret:.3g} | " + " | ".join(cells) + " |")
    return out + [""]


def render() -> str:
    out = [
        "# Phase 3 closed forms: tables",
        "",
        "**Generated** by `scripts/closed_forms/report.py` from `kvroofline/analysis/phase3.py` and the closed forms of "
        "`kvroofline/analysis/three_tier_forms.py` (plan, Section 5; verified against the three-tier model by "
        "`python -m kvroofline.dse.verify_phase3`). Do not edit this document.",
        "",
        "Reference subset (plan, Section 7 item 3): " + ", ".join(REFERENCE) + "; each on the chips that hold its BF16 "
        "weights (Phase 2). BF16 weights and KV, plain decoding. Bandwidths are peak values unless stated (the closed "
        "forms leave out the row-locality efficiency and Little's law, which the last tables show); memory-bound forms "
        "unless stated.",
        "",
        "## 5.2 On-chip tier: area for a gain",
        "",
        "G_max = (1 + ρ_rec + x − x₀ (1 − 1/q₀)) / (1 + ρ_rec + x/q), x = Cap₀ / W_r; the capacity for a gain g is "
        "x(g) W_r with x(g) = ((g − 1)(1 + ρ_rec) + x₀ (1 − 1/q₀)) / (1 − g/q), and the area adds the ECC overhead "
        f"over the raw density. For scale: the reticle limit is {RETICLE_MM2:.0f} mm².",
        "",
        *on_chip_table(),
        "## 5.2 On-chip tier: hot KV",
        "",
        "G_hot = (1 + ρ) / (1 + ρ − h ρ_kv (1 − 1/q)); h(g) = (1 + ρ)(1 − 1/g) / (ρ_kv (1 − 1/q)).",
        "",
        *hot_kv_table(),
        "## 5.3 Capacity tier: cold KV",
        "",
        "Prefetch bound: BW₂ ≥ BW₁ K₂ / M₁. Serial bound with slowdown ε: BW₂ ≥ BW₁ K₂ / (K₂ + ε (M₁ + K₂)). Offloading "
        "is free under the serial bound only for BW₂ ≥ BW₁.",
        "",
        *capacity_table(),
        "## 5.3 Capacity tier: expert offload",
        "",
        *expert_table(),
        "## 5.4 Effective bandwidth: request size for a share of the peak",
        "",
        "g ≥ max(s k₀ S / (1 − s), s P L / (N − s)), rounded up to the access size.",
        "",
        *page_table(),
        "## 5.5 Retention: refresh of gain cells",
        "",
        *refresh_table(),
    ]
    return "\n".join(out)
