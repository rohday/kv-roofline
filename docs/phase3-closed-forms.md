# Phase 3 closed forms: tables

**Generated** by `scripts/closed_forms/report.py` from `kvroofline/analysis/phase3.py` and the closed forms of `kvroofline/analysis/three_tier_forms.py` (plan, Section 5; verified against the three-tier model by `python -m kvroofline.dse.verify_phase3`). Do not edit this document.

Reference subset (plan, Section 7 item 3): Llama-3-8B, Llama-3-70B, Qwen3-30B-A3B, DeepSeek-V3, Qwen3-Next-80B-A3B; each on the chips that hold its BF16 weights (Phase 2). BF16 weights and KV, plain decoding. Bandwidths are peak values unless stated (the closed forms leave out the row-locality efficiency and Little's law, which the last tables show); memory-bound forms unless stated.

## 5.2 On-chip tier: area for a gain

G_max = (1 + ρ_rec + x − x₀ (1 − 1/q₀)) / (1 + ρ_rec + x/q), x = Cap₀ / W_r; the capacity for a gain g is x(g) W_r with x(g) = ((g − 1)(1 + ρ_rec) + x₀ (1 − 1/q₀)) / (1 − g/q), and the area adds the ECC overhead over the raw density. For scale: the reticle limit is 858 mm².

On-chip area per chip (mm²) for a gain of 1.2 over the baseline SRAM (37.5 MiB, 5.5 TB/s), at the context where the KV just fits on chip; '—' where no size reaches it (gain ≥ q):

| Model | Chips | Batch | Main tier | Planar SRAM | 3D SRAM | Gain cell (Si) | Gain cell (IGZO) | STT-MRAM | SOT-MRAM |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3-8B | 1 | 1 | 5x HBM3 | 7,007 | 6,404 | 13,716 | — | — | — |
| Llama-3-8B | 1 | 1 | 6x HBM4 | — | — | — | — | — | — |
| Llama-3-8B | 1 | 16 | 5x HBM3 | 7,007 | 6,404 | 13,716 | — | — | — |
| Llama-3-8B | 1 | 16 | 6x HBM4 | — | — | — | — | — | — |
| Llama-3-70B | 1 | 1 | 5x HBM3 | 61,398 | 56,109 | 120,177 | — | — | — |
| Llama-3-70B | 1 | 1 | 6x HBM4 | — | — | — | — | — | — |
| Llama-3-70B | 1 | 16 | 5x HBM3 | 61,398 | 56,109 | 120,177 | — | — | — |
| Llama-3-70B | 1 | 16 | 6x HBM4 | — | — | — | — | — | — |
| Qwen3-30B-A3B | 1 | 1 | 5x HBM3 | 2,942 | 2,688 | 5,758 | — | — | — |
| Qwen3-30B-A3B | 1 | 1 | 6x HBM4 | — | — | — | — | — | — |
| Qwen3-30B-A3B | 1 | 16 | 5x HBM3 | 17,594 | 16,079 | 34,438 | — | — | — |
| Qwen3-30B-A3B | 1 | 16 | 6x HBM4 | — | — | — | — | — | — |
| DeepSeek-V3 | 8 | 1 | 5x HBM3 | 4,107 | 3,754 | 8,039 | — | — | — |
| DeepSeek-V3 | 8 | 1 | 6x HBM4 | — | — | — | — | — | — |
| DeepSeek-V3 | 8 | 16 | 5x HBM3 | 30,187 | 27,587 | 59,086 | — | — | — |
| DeepSeek-V3 | 8 | 16 | 6x HBM4 | — | — | — | — | — | — |
| Qwen3-Next-80B-A3B | 1 | 1 | 5x HBM3 | 3,430 | 3,134 | 6,713 | — | — | — |
| Qwen3-Next-80B-A3B | 1 | 1 | 6x HBM4 | — | — | — | — | — | — |
| Qwen3-Next-80B-A3B | 1 | 16 | 5x HBM3 | 20,821 | 19,027 | 40,753 | — | — | — |
| Qwen3-Next-80B-A3B | 1 | 16 | 6x HBM4 | — | — | — | — | — | — |

On-chip area per chip (mm²) for a gain of 2.0 over the baseline SRAM (37.5 MiB, 5.5 TB/s), at the context where the KV just fits on chip; '—' where no size reaches it (gain ≥ q):

| Model | Chips | Batch | Main tier | Planar SRAM | 3D SRAM | Gain cell (Si) | Gain cell (IGZO) | STT-MRAM | SOT-MRAM |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3-8B | 1 | 1 | 5x HBM3 | — | — | — | — | — | — |
| Llama-3-8B | 1 | 1 | 6x HBM4 | — | — | — | — | — | — |
| Llama-3-8B | 1 | 16 | 5x HBM3 | — | — | — | — | — | — |
| Llama-3-8B | 1 | 16 | 6x HBM4 | — | — | — | — | — | — |
| Llama-3-70B | 1 | 1 | 5x HBM3 | — | — | — | — | — | — |
| Llama-3-70B | 1 | 1 | 6x HBM4 | — | — | — | — | — | — |
| Llama-3-70B | 1 | 16 | 5x HBM3 | — | — | — | — | — | — |
| Llama-3-70B | 1 | 16 | 6x HBM4 | — | — | — | — | — | — |
| Qwen3-30B-A3B | 1 | 1 | 5x HBM3 | — | — | — | — | — | — |
| Qwen3-30B-A3B | 1 | 1 | 6x HBM4 | — | — | — | — | — | — |
| Qwen3-30B-A3B | 1 | 16 | 5x HBM3 | — | — | — | — | — | — |
| Qwen3-30B-A3B | 1 | 16 | 6x HBM4 | — | — | — | — | — | — |
| DeepSeek-V3 | 8 | 1 | 5x HBM3 | — | — | — | — | — | — |
| DeepSeek-V3 | 8 | 1 | 6x HBM4 | — | — | — | — | — | — |
| DeepSeek-V3 | 8 | 16 | 5x HBM3 | — | — | — | — | — | — |
| DeepSeek-V3 | 8 | 16 | 6x HBM4 | — | — | — | — | — | — |
| Qwen3-Next-80B-A3B | 1 | 1 | 5x HBM3 | — | — | — | — | — | — |
| Qwen3-Next-80B-A3B | 1 | 1 | 6x HBM4 | — | — | — | — | — | — |
| Qwen3-Next-80B-A3B | 1 | 16 | 5x HBM3 | — | — | — | — | — | — |
| Qwen3-Next-80B-A3B | 1 | 16 | 6x HBM4 | — | — | — | — | — | — |

Bandwidth ratio q of each on-chip technology (data bandwidth after ECC) to the main tier:

| Main tier | Planar SRAM | 3D SRAM | Gain cell (Si) | Gain cell (IGZO) | STT-MRAM | SOT-MRAM |
|---|---|---|---|---|---|---|
| 5x HBM3 (3.35 TB/s) | 1.46 | 1.93 | 1.46 | 0.44 | 0.33 | 0.67 |
| 6x HBM4 (12.00 TB/s) | 0.41 | 0.54 | 0.41 | 0.12 | 0.09 | 0.19 |

## 5.2 On-chip tier: hot KV

G_hot = (1 + ρ) / (1 + ρ − h ρ_kv (1 − 1/q)); h(g) = (1 + ρ)(1 − 1/g) / (ρ_kv (1 − 1/q)).

Hot KV on chip (dense reads): share h of the KV reads tier 0 must serve for a gain over no tier 0, and the gain ceiling at h = 1, for planar and 3D-stacked SRAM (the only technologies faster than HBM3; none is faster than six HBM4 stacks). 'Uniform' is the share 1 GiB per chip would serve without concentration (Cap_0 / F):

| Model | Chips | Context | Batch | ρ_kv | ρ_rec | Technology | q | Ceiling | h for 1.2 | h for 2 | Uniform, 1 GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama-3-8B | 1 | 32K | 16 | 4.28 | 0.000 | Planar SRAM | 1.46 | 1.34 | 65% | — | 1.6% |
| Llama-3-8B | 1 | 32K | 16 | 4.28 | 0.000 | 3D SRAM | 1.93 | 1.64 | 43% | — | 1.6% |
| Llama-3-8B | 1 | 128K | 16 | 17.12 | 0.000 | Planar SRAM | 1.46 | 1.42 | 56% | — | 0.4% |
| Llama-3-8B | 1 | 128K | 16 | 17.12 | 0.000 | 3D SRAM | 1.93 | 1.84 | 37% | — | 0.4% |
| Llama-3-70B | 1 | 32K | 16 | 1.22 | 0.000 | Planar SRAM | 1.46 | 1.21 | 96% | — | 0.6% |
| Llama-3-70B | 1 | 32K | 16 | 1.22 | 0.000 | 3D SRAM | 1.93 | 1.36 | 63% | — | 0.6% |
| Llama-3-70B | 1 | 128K | 16 | 4.87 | 0.000 | Planar SRAM | 1.46 | 1.35 | 64% | — | 0.2% |
| Llama-3-70B | 1 | 128K | 16 | 4.87 | 0.000 | 3D SRAM | 1.93 | 1.67 | 42% | — | 0.2% |
| Qwen3-30B-A3B | 1 | 32K | 16 | 1.28 | 0.000 | Planar SRAM | 1.46 | 1.21 | 94% | — | 2.1% |
| Qwen3-30B-A3B | 1 | 32K | 16 | 1.28 | 0.000 | 3D SRAM | 1.93 | 1.37 | 62% | — | 2.1% |
| Qwen3-30B-A3B | 1 | 128K | 16 | 5.10 | 0.000 | Planar SRAM | 1.46 | 1.36 | 63% | — | 0.5% |
| Qwen3-30B-A3B | 1 | 128K | 16 | 5.10 | 0.000 | 3D SRAM | 1.93 | 1.68 | 41% | — | 0.5% |
| DeepSeek-V3 | 8 | 32K | 16 | 0.07 | 0.000 | Planar SRAM | 1.46 | 1.02 | — | — | 23.3% |
| DeepSeek-V3 | 8 | 32K | 16 | 0.07 | 0.000 | 3D SRAM | 1.93 | 1.03 | — | — | 23.3% |
| DeepSeek-V3 | 8 | 128K | 16 | 0.27 | 0.000 | Planar SRAM | 1.46 | 1.07 | — | — | 5.8% |
| DeepSeek-V3 | 8 | 128K | 16 | 0.27 | 0.000 | 3D SRAM | 1.93 | 1.11 | — | — | 5.8% |
| Qwen3-Next-80B-A3B | 1 | 32K | 16 | 0.28 | 0.027 | Planar SRAM | 1.46 | 1.07 | — | — | 8.3% |
| Qwen3-Next-80B-A3B | 1 | 32K | 16 | 0.28 | 0.027 | 3D SRAM | 1.93 | 1.11 | — | — | 8.3% |
| Qwen3-Next-80B-A3B | 1 | 128K | 16 | 1.11 | 0.027 | Planar SRAM | 1.46 | 1.20 | — | — | 2.1% |
| Qwen3-Next-80B-A3B | 1 | 128K | 16 | 1.11 | 0.027 | 3D SRAM | 1.93 | 1.33 | 67% | — | 2.1% |

Main tier: five HBM3 stacks (3.35 TB/s). 'h for g' is '—' above the ceiling.

## 5.3 Capacity tier: cold KV

Prefetch bound: BW₂ ≥ BW₁ K₂ / M₁. Serial bound with slowdown ε: BW₂ ≥ BW₁ K₂ / (K₂ + ε (M₁ + K₂)). Offloading is free under the serial bound only for BW₂ ≥ BW₁.

Cold KV offload beyond the capacity wall (main tier: five HBM3 stacks, 192 GB per chip; dense reads). s is the share of the global KV in tier 2 and K_2 / M the share of the step's bytes it serves. Required tier-2 bandwidth (all chips): under the prefetch bound for no added time, and under the serial bound for a slowdown of 10 % and 25 % over an unlimited main tier, and under the prefetch bound for 10 % over the same reference (the prefetch bound can be faster than the reference, since tier 1 then reads fewer bytes). Regime: of the workload with an unlimited main tier.

| Model | Chips | Batch | Context | C₂ | Regime | s | K₂ / M | Prefetch, no added time (TB/s) | Prefetch 10 % (TB/s) | Serial 10 % (TB/s) | Serial 25 % (TB/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama-3-8B | 1 | 16 | 128K | 83,895 | KV-traffic | 0.36 | 0.34 | 1.73 | 1.04 | 2.59 | 1.93 |
| Llama-3-8B | 1 | 16 | 1024K | 83,895 | KV-traffic | 0.92 | 0.91 | 35.30 | 2.78 | 3.02 | 2.63 |
| Llama-3-8B | 1 | 128 | 128K | 10,487 | KV-traffic | 0.92 | 0.91 | 35.30 | 2.78 | 3.02 | 2.63 |
| Llama-3-8B | 1 | 128 | 1024K | 10,487 | KV-traffic | 0.99 | 0.99 | 303.88 | 3.01 | 3.04 | 2.67 |
| Llama-3-70B | 1 | 16 | 128K | 9,689 | KV-traffic | 0.93 | 0.77 | 11.10 | 2.34 | 2.96 | 2.53 |
| Llama-3-70B | 1 | 16 | 1024K | 9,689 | KV-traffic | 0.99 | 0.97 | 95.03 | 2.94 | 3.04 | 2.66 |
| Llama-3-70B | 1 | 128 | 128K | 1,211 | KV-traffic | 0.99 | 0.97 | 95.03 | 2.94 | 3.04 | 2.66 |
| Llama-3-70B | 1 | 128 | 1024K | 1,211 | KV-traffic | 1.00 | 1.00 | 766.48 | 3.03 | 3.04 | 2.68 |
| Qwen3-30B-A3B | 1 | 16 | 128K | 83,247 | KV-traffic | 0.36 | 0.31 | 1.47 | 0.93 | 2.52 | 1.84 |
| Qwen3-30B-A3B | 1 | 16 | 1024K | 83,247 | KV-traffic | 0.92 | 0.90 | 29.68 | 2.74 | 3.01 | 2.62 |
| Qwen3-30B-A3B | 1 | 128 | 128K | 10,406 | KV-traffic | 0.92 | 0.89 | 26.49 | 2.70 | 3.01 | 2.61 |
| Qwen3-30B-A3B | 1 | 128 | 1024K | 10,406 | KV-traffic | 0.99 | 0.99 | 227.94 | 3.00 | 3.04 | 2.67 |
| DeepSeek-V3 | 8 | 16 | 1024K | 172,497 | KV-traffic | 0.84 | 0.57 | 35.24 | 13.84 | 22.79 | 18.61 |
| DeepSeek-V3 | 8 | 128 | 128K | 21,562 | weight-traffic | 0.84 | 0.39 | 17.44 | 9.61 | 21.38 | 16.40 |
| DeepSeek-V3 | 8 | 128 | 1024K | 21,562 | KV-traffic | 0.98 | 0.86 | 163.57 | 20.93 | 24.01 | 20.76 |
| Qwen3-Next-80B-A3B | 1 | 16 | 128K | 81,428 | KV-traffic | 0.38 | 0.20 | 0.82 | 0.60 | 2.22 | 1.47 |
| Qwen3-Next-80B-A3B | 1 | 16 | 1024K | 81,428 | KV-traffic | 0.92 | 0.83 | 15.95 | 2.52 | 2.99 | 2.57 |
| Qwen3-Next-80B-A3B | 1 | 128 | 128K | 8,772 | KV-traffic | 0.93 | 0.68 | 6.98 | 2.06 | 2.92 | 2.45 |
| Qwen3-Next-80B-A3B | 1 | 128 | 1024K | 8,772 | KV-traffic | 0.99 | 0.95 | 59.33 | 2.88 | 3.03 | 2.65 |

Step memory time over that of an unlimited main tier with each capacity tier (peak bandwidth of all chips), serial bound / prefetch bound; '(over)' where the tier does not hold the offloaded KV:

| Model | Batch | Context | 4x LPDDR5X (307 GB/s per chip) | 4x CXL DDR5 (208 GB/s per chip) | 1x HBF (1,638 GB/s per chip) | 4x SSD (56 GB/s per chip) |
|---|---|---|---|---|---|---|
| Llama-3-8B | 16 | 128K | 4.37 / 3.71 (over) | 6.14 / 5.48 | 1.36 / 0.70 | 21.00 / 20.34 |
| Llama-3-8B | 16 | 1024K | 10.05 / 9.96 (over) | 14.80 / 14.71 (over) | 1.95 / 1.87 (over) | 54.72 / 54.64 |
| Llama-3-8B | 128 | 128K | 10.05 / 9.96 (over) | 14.80 / 14.71 (over) | 1.95 / 1.87 (over) | 54.72 / 54.64 |
| Llama-3-8B | 128 | 1024K | 10.80 / 10.79 (over) | 15.94 / 15.93 (over) | 2.03 / 2.02 (over) | 59.18 / 59.17 |
| Llama-3-70B | 16 | 128K | 8.61 / 8.38 (over) | 12.60 / 12.37 (over) | 1.80 / 1.57 (over) | 46.19 / 45.96 |
| Llama-3-70B | 16 | 1024K | 10.57 / 10.53 (over) | 15.59 / 15.56 (over) | 2.01 / 1.98 (over) | 57.82 / 57.78 |
| Llama-3-70B | 128 | 128K | 10.57 / 10.53 (over) | 15.59 / 15.56 (over) | 2.01 / 1.98 (over) | 57.82 / 57.78 |
| Llama-3-70B | 128 | 1024K | 10.86 / 10.86 (over) | 16.04 / 16.04 (over) | 2.04 / 2.04 (over) | 59.57 / 59.56 |
| Qwen3-30B-A3B | 16 | 128K | 4.02 / 3.33 (over) | 5.61 / 4.91 | 1.32 / 0.69 | 18.94 / 18.25 |
| Qwen3-30B-A3B | 16 | 1024K | 9.90 / 9.80 (over) | 14.57 / 14.47 (over) | 1.94 / 1.84 (over) | 53.86 / 53.75 |
| Qwen3-30B-A3B | 128 | 128K | 9.79 / 9.68 (over) | 14.41 / 14.30 (over) | 1.93 / 1.82 (over) | 53.22 / 53.11 |
| Qwen3-30B-A3B | 128 | 1024K | 10.76 / 10.75 (over) | 15.89 / 15.87 (over) | 2.03 / 2.02 (over) | 58.97 / 58.95 |
| DeepSeek-V3 | 16 | 1024K | 6.63 / 6.19 (over) | 9.58 / 9.15 | 1.59 / 1.16 | 34.41 / 33.98 |
| DeepSeek-V3 | 128 | 128K | 4.90 / 4.30 (over) | 6.96 / 6.35 | 1.41 / 0.81 | 24.19 / 23.58 |
| DeepSeek-V3 | 128 | 1024K | 9.51 / 9.37 (over) | 13.98 / 13.84 (over) | 1.90 / 1.76 (over) | 51.54 / 51.40 |
| Qwen3-Next-80B-A3B | 16 | 128K | 2.95 / 2.14 | 3.97 / 3.16 | 1.21 / 0.80 | 12.55 / 11.75 |
| Qwen3-Next-80B-A3B | 16 | 1024K | 9.19 / 9.01 (over) | 13.48 / 13.31 | 1.86 / 1.69 | 49.61 / 49.44 |
| Qwen3-Next-80B-A3B | 128 | 128K | 7.69 / 7.37 (over) | 11.21 / 10.88 | 1.71 / 1.38 | 40.74 / 40.42 |
| Qwen3-Next-80B-A3B | 128 | 1024K | 10.38 / 10.32 (over) | 15.30 / 15.25 (over) | 1.99 / 1.94 (over) | 56.68 / 56.62 |

The new capacity wall with each capacity tier (context in tokens, batch 16):

| Model | Chips | C₂ (main only) | 4x LPDDR5X | 4x CXL DDR5 | 1x HBF | 4x SSD |
|---|---|---|---|---|---|---|
| Llama-3-8B | 1 | 83,895 | 114,412 | 328,035 | 328,035 | 29,380,770 |
| Llama-3-70B | 1 | 9,689 | 21,896 | 107,346 | 107,346 | 11,728,439 |
| Qwen3-30B-A3B | 1 | 83,247 | 123,937 | 408,768 | 408,768 | 39,145,747 |
| DeepSeek-V3 | 8 | 172,497 | 627,870 | 3,815,484 | 3,815,484 | 437,330,967 |
| Qwen3-Next-80B-A3B | 1 | 81,428 | 244,189 | 1,383,512 | 1,383,512 | 156,331,428 |

## 5.3 Capacity tier: expert offload

Expert offload for DeepSeek-V3 on fewer chips than hold its weights (8 in BF16), context 32K: routed experts resident in tier 1 (of 256, the most popular first; uniform routing), share of the step's bytes from tier 2, and the tier-2 bandwidth (all chips) for no added time (prefetch) and for 10 % slowdown (serial):

| Chips | Batch | Resident experts | K₂ / M | Prefetch (TB/s) | Serial 10 % (TB/s) | 4x LPDDR5X per chip: serial / prefetch | 1x HBF per chip: serial / prefetch |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 68 | 0.39 | 4.24 | 5.33 | 4.84 / 4.23 | 1.41 / 0.79 |
| 2 | 16 | 61 | 0.67 | 13.62 | 5.83 | 7.64 / 7.31 | 1.70 / 1.37 |
| 2 | 128 | 10 | 0.77 | 21.82 | 5.93 | 8.58 / 8.34 | 1.80 / 1.56 |
| 4 | 1 | 143 | 0.23 | 4.07 | 9.38 | 3.31 / 2.54 | 1.24 / 0.77 |
| 4 | 16 | 136 | 0.41 | 9.41 | 10.79 | 5.09 / 4.50 | 1.43 / 0.84 |
| 4 | 128 | 85 | 0.53 | 15.22 | 11.28 | 6.27 / 5.80 | 1.56 / 1.09 |

Times are memory times over that of an unlimited main tier (the step may be compute-bound at large batch).

## 5.4 Effective bandwidth: request size for a share of the peak

g ≥ max(s k₀ S / (1 − s), s P L / (N − s)), rounded up to the access size.

Request size (bytes moved) at which each tier reaches 50 % and 90 % of its peak (real tiers: row locality, Little's law with 64 requests per independent channel, access size), and the share a Quest page of one head (16 tokens × 128 × 2 B = 4 KiB in BF16) and a dense 16-token page of Llama-3-8B (8 KV heads, 32 KiB) reach:

| Tier | Peak (GB/s per chip) | k₀ | Stripe (B) | Latency (ns) | Requests in flight | Access (B) | 50 % at | 90 % at | Quest 4 KiB | Dense 32 KiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 5x HBM3 | 3,350 | 1.85 | 2,560 | 344 | 10,240 | 32 | 4.62 KiB | 41.6 KiB | 46% | 87% |
| 6x HBM4 | 12,000 | 1.64 | 6,144 | 344 | 24,576 | 32 | 9.84 KiB | 88.6 KiB | 38% | 76% |
| 4x LPDDR5X | 307 | 1.42 | 512 | 170 | 1,024 | 32 | 736 B | 6.41 KiB | 85% | 98% |
| 4x CXL DDR5 | 208 | 0.03 | 512 | 239 | 512 | 64 | 64 B | 128 B | 100% | 100% |
| 1x HBF | 1,638 | 0.00 | 0 | 1,000 | 1,024 | 4,096 | 4 KiB | 4 KiB | 100% | 100% |
| 4x SSD | 56 | 0.00 | 0 | 90,000 | 900 | 4,096 | 4 KiB | 8 KiB | 73% | 100% |

Reads smaller than the access size move a whole access: a 4 KiB flash page per read. The SSD keeps 225 reads in flight per drive (its rated random-read IOPS times its read latency), so 4 KiB reads reach the rated random-read bandwidth (73 % of the sequential peak) and larger reads the peak.

## 5.5 Retention: refresh of gain cells

Gain cells skip refresh when the KV they hold lives no longer than their retention: L_out ≤ retention × T. Longest output (tokens) without refresh:

| Technology | Retention (s) | T = 10 tok/s | T = 20 tok/s | T = 50 tok/s | T = 100 tok/s |
|---|---|---|---|---|---|
| Gain-cell eDRAM (Si, 3T) | 2.7e-05 | none (always refreshed) | none (always refreshed) | none (always refreshed) | none (always refreshed) |
| Gain-cell eDRAM (oxide semiconductor, IGZO) | 100 | 1,000 | 2,000 | 5,000 | 10,000 |
