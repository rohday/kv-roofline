# Phase 3 requirements of the decode data classes

**Generated** by `scripts/requirements/report.py` from `kvroofline/memory/requirements.py`, the per-class record of `kvroofline/workload/analytical_decode.py` and the technologies of `kvroofline/memory/technologies.py` (`docs/phase3-technologies.md`). Do not edit this document; regenerate it.

This is step 2 of the Phase 3 plan (`docs/phase3-plan.md`, Sections 2.2, 4 item 2 and 5.5): what each data class of a decode step requires from a memory, and which technologies meet the requirements on endurance and retention. Bandwidth, energy, ECC and placement are the three-tier model of step 3.

## Definitions

For a speed target T (tokens per second per request) and τ tokens accepted per request per step (1 without speculative decoding), the step rate is T/τ. Per class c, with R_c, W_c and F_c the bytes read, the bytes written and the footprint of one step (all requests):

- **Read and write bandwidth:** R_c T/τ and W_c T/τ.
- **Capacity:** F_c.
- **Granularity:** contiguous bytes per access, from the memory layout (plan, Section 11, item 2). KV read densely: keys and values in separate blocks holding a page of P tokens for all KV heads of a layer (P H_kv D_h s), or the layer's whole cache without paging, as in the tables below; latent: (d_c + d_r) s per token. With Quest: a page of one head (16 D_h s), since Quest selects pages per head. Recurrent state: the state of one request and layer; weights: a d_model × d_model matrix; experts: one matrix of one expert in one layer.
- **Lifetime:** steps an entry must be held. Weights and experts: the deployment. Global KV and latent: the KV of the prompt is held for the whole decode, L_out/τ steps. Windowed KV: min(C_w, L_out)/τ steps. Recurrent state: one step.
- **Retention:** the lifetime in seconds, λ_c τ/T, at most the device lifetime Y.
- **Writes per cell:** N_w = W_c (T/τ) Y / F_c over the device lifetime (Y = 5 years; 3, 5, 7 as sensitivity), with uniform wear levelling over the class's footprint. For dense BF16 KV, W_c/F_c = 1/C, so N_w = Y T/(τ C): KV cells are rewritten about once per request, as the request's context turns over.
- **Tolerated bit-error rate:** 1e-15 to 1e-6 per bit after ECC, an input range until Phase 4 measures it. It does not enter the tables below; ECC is part of step 3.

Weights and experts are written once, when the model is loaded, so their decode writes are zero. Expert offload, which rewrites experts in the main tier, is evaluated with the placements of step 3.

## Requirements per model (T = 50 tok/s, L_out = 1,024 tokens, BF16, dense reads)

Operating points: one short request (C = 4,096, B = 1), a large batch (C = 8,192, B = 64) and a long context (C = 131,072, B = 4). Bandwidths scale linearly with T; writes per cell with T and Y. Each point is labelled with its regime on the chips that hold the model's BF16 weights: capacity-bound if weights, KV and state do not fit in their main memory (192 GB per chip), otherwise KV-traffic-bound if ρ = (K + 2S)/W_r ≥ 1 and weight-traffic-bound if not.

### Llama-3-8B

C = 4,096, B = 1 (weight-traffic-bound, ρ = 0.033):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 803 | 0 | 16.06 | 32 MiB | deployment | 5 yr | 0 |
| Global KV | 26.84 | 0.006554 | 0.5369 | 8 MiB | 1,024 | 20.5 s | 1.93e6 |

C = 8,192, B = 64 (KV-traffic-bound, ρ = 4.3):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 803 | 0 | 16.06 | 32 MiB | deployment | 5 yr | 0 |
| Global KV | 3,436.0 | 0.4194 | 68.72 | 16 MiB | 1,024 | 20.5 s | 9.63e5 |

C = 1.31e5, B = 4 (KV-traffic-bound, ρ = 4.3):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 803 | 0 | 16.06 | 32 MiB | deployment | 5 yr | 0 |
| Global KV | 3,436.0 | 0.02621 | 68.72 | 256 MiB | 1,024 | 20.5 s | 60,191.3 |

### Llama-3-70B

C = 4,096, B = 1 (weight-traffic-bound, ρ = 0.0095):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 7,060 | 0 | 141.2 | 128 MiB | deployment | 5 yr | 0 |
| Global KV | 67.11 | 0.01638 | 1.342 | 8 MiB | 1,024 | 20.5 s | 1.93e6 |

C = 8,192, B = 64 (capacity-bound on 1 chip):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 7,060 | 0 | 141.2 | 128 MiB | deployment | 5 yr | 0 |
| Global KV | 8,589.9 | 1.049 | 171.8 | 16 MiB | 1,024 | 20.5 s | 9.63e5 |

C = 1.31e5, B = 4 (capacity-bound on 1 chip):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 7,060 | 0 | 141.2 | 128 MiB | deployment | 5 yr | 0 |
| Global KV | 8,589.9 | 0.06554 | 171.8 | 256 MiB | 1,024 | 20.5 s | 60,191.3 |

### gpt-oss-120b

C = 4,096, B = 1 (weight-traffic-bound, ρ = 0.014):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 212.8 | 0 | 4.255 | 15.8 MiB | deployment | 5 yr | 0 |
| Active experts | 358.4 | 0 | 7.169 | 15.8 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 222.2 | 15.8 MiB | deployment | 5 yr | 0 |
| Global KV | 7.55 | 0.001843 | 0.151 | 4 MiB | 1,024 | 20.5 s | 1.93e6 |
| Windowed KV | 0.2359 | 0.001843 | 0.004719 | 128 KiB | 128 | 2.56 s | 6.16e7 |

C = 8,192, B = 64 (weight-traffic-bound, ρ = 0.096):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 212.8 | 0 | 4.255 | 15.8 MiB | deployment | 5 yr | 0 |
| Active experts | 9,966.6 | 0 | 199.3 | 15.8 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 30.07 | 15.8 MiB | deployment | 5 yr | 0 |
| Global KV | 966.4 | 0.118 | 19.33 | 8 MiB | 1,024 | 20.5 s | 9.63e5 |
| Windowed KV | 15.1 | 0.118 | 0.302 | 128 KiB | 128 | 2.56 s | 6.16e7 |

C = 1.31e5, B = 4 (weight-traffic-bound, ρ = 0.61):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 212.8 | 0 | 4.255 | 15.8 MiB | deployment | 5 yr | 0 |
| Active experts | 1,368.0 | 0 | 27.36 | 15.8 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 202.0 | 15.8 MiB | deployment | 5 yr | 0 |
| Global KV | 966.4 | 0.007373 | 19.33 | 128 MiB | 1,024 | 20.5 s | 60,191.3 |
| Windowed KV | 0.9437 | 0.007373 | 0.01887 | 128 KiB | 128 | 2.56 s | 6.16e7 |

### DeepSeek-V3

C = 4,096, B = 1 (weight-traffic-bound, ρ = 0.0038):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 1,711.8 | 0 | 34.24 | 98 MiB | deployment | 5 yr | 0 |
| Active experts | 2,043.5 | 0 | 40.87 | 26.6 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 1,266.9 | 26.6 MiB | deployment | 5 yr | 0 |
| MLA latent | 14.39 | 0.003514 | 0.2878 | 4.5 MiB | 1,024 | 20.5 s | 1.93e6 |

C = 8,192, B = 64 (weight-traffic-bound, ρ = 0.031):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 1,711.8 | 0 | 34.24 | 98 MiB | deployment | 5 yr | 0 |
| Active experts | 56,819.2 | 0 | 1,136.4 | 26.6 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 171.4 | 26.6 MiB | deployment | 5 yr | 0 |
| MLA latent | 1,842.1 | 0.2249 | 36.84 | 9 MiB | 1,024 | 20.5 s | 9.63e5 |

C = 1.31e5, B = 4 (weight-traffic-bound, ρ = 0.19):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 1,711.8 | 0 | 34.24 | 98 MiB | deployment | 5 yr | 0 |
| Active experts | 7,798.6 | 0 | 156.0 | 26.6 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 1,151.8 | 26.6 MiB | deployment | 5 yr | 0 |
| MLA latent | 1,842.1 | 0.01405 | 36.84 | 144 MiB | 1,024 | 20.5 s | 60,191.3 |

### Qwen3-Next-80B-A3B

C = 4,096, B = 1 (weight-traffic-bound, ρ = 0.023):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 236.5 | 0 | 4.73 | 8 MiB | deployment | 5 yr | 0 |
| Active experts | 151.0 | 0 | 3.02 | 2 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 151.6 | 2 MiB | deployment | 5 yr | 0 |
| Global KV | 5.033 | 0.001229 | 0.1007 | 4 MiB | 1,024 | 20.5 s | 1.93e6 |
| Recurrent state | 1.976 | 1.976 | 0.03952 | 1.05 MiB | 1 | 20 ms | 7.89e9 |

C = 8,192, B = 64 (weight-traffic-bound, ρ = 0.16):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 236.5 | 0 | 4.73 | 8 MiB | deployment | 5 yr | 0 |
| Active experts | 5,543.2 | 0 | 110.9 | 2 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 43.75 | 2 MiB | deployment | 5 yr | 0 |
| Global KV | 644.2 | 0.07864 | 12.88 | 8 MiB | 1,024 | 20.5 s | 9.63e5 |
| Recurrent state | 126.5 | 126.5 | 2.529 | 1.05 MiB | 1 | 20 ms | 7.89e9 |

C = 1.31e5, B = 4 (weight-traffic-bound, ρ = 0.8):

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 236.5 | 0 | 4.73 | 8 MiB | deployment | 5 yr | 0 |
| Active experts | 586.5 | 0 | 11.73 | 2 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 142.9 | 2 MiB | deployment | 5 yr | 0 |
| Global KV | 644.2 | 0.004915 | 12.88 | 128 MiB | 1,024 | 20.5 s | 60,191.3 |
| Recurrent state | 7.904 | 7.904 | 0.1581 | 1.05 MiB | 1 | 20 ms | 7.89e9 |

## Retention

Retention needed by the global KV and the latent (the prompt's KV is held for the whole decode): L_out/T, by output length and speed target. Windowed KV needs min(C_w, L_out)/T; recurrent state one step, 1/T (last row).

| Output tokens | 10 tok/s | 20 tok/s | 50 tok/s | 100 tok/s |
|---|---|---|---|---|
| 256 | 25.6 s | 12.8 s | 5.12 s | 2.56 s |
| 1,024 | 102 s | 51.2 s | 20.5 s | 10.2 s |
| 4,096 | 410 s | 205 s | 81.9 s | 41 s |
| 16,384 | 1.64e+03 s | 819 s | 328 s | 164 s |
| Recurrent state (one step) | 100 ms | 50 ms | 20 ms | 10 ms |

Planar and 3D SRAM hold data while powered. Silicon gain cells (27 µs) refresh for every class. DRAM (32 ms) refreshes for every class except the recurrent state at 50 and 100 tok/s, which is rewritten before it decays. Oxide-semiconductor gain cells (100 s nominal) hold the KV of requests of up to 100 T output tokens, and STT-MRAM at its relaxed-retention low value (60 s) up to 60 T.

## Writes per cell

Writes per KV cell over 5 years, one request, by context and speed target. The count depends on the context, not on the model, for dense BF16 KV (Y T / C).

Llama-3-8B, BF16:

| Context | 10 tok/s | 20 tok/s | 50 tok/s | 100 tok/s |
|---|---|---|---|---|
| 1,024 | 1.54e6 | 3.08e6 | 7.7e6 | 1.54e7 |
| 4,096 | 3.85e5 | 7.7e5 | 1.93e6 | 3.85e6 |
| 32,768 | 48,153.1 | 96,306.2 | 2.41e5 | 4.82e5 |
| 1.31e5 | 12,038.3 | 24,076.5 | 60,191.3 | 1.2e5 |

Llama-3-8B, INT2-KIVI. The new token is written in BF16 and requantized after leaving the 128-token window, while the footprint shrinks about 5×, so each cell is written several times more often:

| Context | 10 tok/s | 20 tok/s | 50 tok/s | 100 tok/s |
|---|---|---|---|---|
| 1,024 | 6.33e6 | 1.27e7 | 3.17e7 | 6.33e7 |
| 4,096 | 2.15e6 | 4.3e6 | 1.07e7 | 2.15e7 |
| 32,768 | 3e5 | 6e5 | 1.5e6 | 3e6 |
| 1.31e5 | 75,921.1 | 1.52e5 | 3.8e5 | 7.59e5 |

DeepSeek-V3 (MLA latent), BF16:

| Context | 10 tok/s | 20 tok/s | 50 tok/s | 100 tok/s |
|---|---|---|---|---|
| 1,024 | 1.54e6 | 3.08e6 | 7.7e6 | 1.54e7 |
| 4,096 | 3.85e5 | 7.7e5 | 1.93e6 | 3.85e6 |
| 32,768 | 48,153.1 | 96,306.2 | 2.41e5 | 4.82e5 |
| 1.31e5 | 12,038.3 | 24,076.5 | 60,191.3 | 1.2e5 |

Windowed KV is rewritten once per window: N_w = Y T/(τ C_w), independent of the context (6.16e7 writes per cell for gpt-oss-120b's 128-token window at 50 tok/s).

Recurrent state is rewritten every step: N_w = Y T/τ, 7.89e9 writes per cell at 50 tok/s over 5 years.

### Smallest context that a technology's endurance allows

For dense BF16 global KV, N_w ≤ E gives C ≥ Y T/(τ E). Smallest context in tokens, Y = 5 years, nominal endurance (low endurance in brackets); technologies without wear-out are not listed. A context above the model's trained length (128K–1M tokens) means the technology cannot hold this KV. Quantized KV needs several times more (the INT2-KIVI table above).

| Technology | Endurance | 10 tok/s | 20 tok/s | 50 tok/s | 100 tok/s |
|---|---|---|---|---|---|
| Gain-cell eDRAM (oxide semiconductor, IGZO) | 1e11 (1e11) | < 1 (< 1) | < 1 (< 1) | < 1 (< 1) | < 1 (< 1) |
| STT-MRAM | 1e6 (1e5) | 1,578 (15,779) | 3,156 (31,558) | 7,890 (78,894) | 15,779 (1.58e5) |
| SOT-MRAM | 1e12 (1e12) | < 1 (< 1) | < 1 (< 1) | < 1 (< 1) | < 1 (< 1) |
| High-bandwidth flash (HBF) | 1e5 (1,000) | 15,779 (1.58e6) | 31,558 (3.16e6) | 78,894 (7.89e6) | 1.58e5 (1.58e7) |
| NAND SSD (PCIe 5.0, TLC) | 1,825 (1,825) | 8.65e5 (8.65e5) | 1.73e6 (1.73e6) | 4.32e6 (4.32e6) | 8.65e6 (8.65e6) |
| ReRAM | 1e5 (10,000) | 15,779 (1.58e5) | 31,558 (3.16e5) | 78,894 (7.89e5) | 1.58e5 (1.58e6) |
| PCM (Optane-class) | 8.01e5 (2.01e5) | 1,971 (7,844) | 3,941 (15,687) | 9,853 (39,218) | 19,705 (78,435) |

## Fit on endurance and retention, reference case (T = 50 tok/s, L_out = 1,024, Y = 5 years)

Per class, the most demanding requirement over the reference models and operating points (most writes per cell, then longest retention). Each cell gives the retention outcome and the endurance margin (endurance over decode writes plus refresh writes):

- *holds*: retention at least the requirement;
- *refresh*: refreshed in place, without wear (cxl-ddr5, edram-os, edram-si, hbm3, hbm3e, hbm4, lpddr5x); the cost is static power, charged in the energy model of step 3;
- *rewrite*: a non-volatile technology with shorter retention, rewritten once per retention interval, which adds Y / retention writes per cell;
- *no wear*: no endurance limit; *fails*: the nominal endurance is below the writes.

| Class (retention, writes per cell) | sram | sram-3d | edram-si | edram-os | stt-mram | sot-mram | hbm3 | hbm3e | hbm4 | lpddr5x | cxl-ddr5 | hbf | ssd | reram | pcm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense and shared weights (5 yr, 0) | holds; no wear | holds; no wear | refresh; no wear | refresh; no wear | holds; no wear | holds; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | rewrite; 5,000× | rewrite; 91.25× | holds; no wear | holds; no wear |
| Active experts (5 yr, 0) | holds; no wear | holds; no wear | refresh; no wear | refresh; no wear | holds; no wear | holds; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | rewrite; 5,000× | rewrite; 91.25× | holds; no wear | holds; no wear |
| Inactive experts (5 yr, 0) | holds; no wear | holds; no wear | refresh; no wear | refresh; no wear | holds; no wear | holds; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | rewrite; 5,000× | rewrite; 91.25× | holds; no wear | holds; no wear |
| Global KV (20.5 s, 1.93e6) | holds; no wear | holds; no wear | refresh; no wear | holds; 51,917.8× | holds; fails 0.5192× | holds; 5.19e5× | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | holds; fails 0.05192× | holds; fails 0.000947× | holds; fails 0.05192× | holds; fails 0.4157× |
| Windowed KV (2.56 s, 6.16e7) | holds; no wear | holds; no wear | refresh; no wear | holds; 1,622.4× | holds; fails 0.01622× | holds; 16,224.3× | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | holds; fails 0.001622× | holds; fails 2.96e-5× | holds; fails 0.001622× | holds; fails 0.01299× |
| MLA latent (20.5 s, 1.93e6) | holds; no wear | holds; no wear | refresh; no wear | holds; 51,917.8× | holds; fails 0.5192× | holds; 5.19e5× | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | holds; fails 0.05192× | holds; fails 0.000947× | holds; fails 0.05192× | holds; fails 0.4157× |
| Recurrent state (20 ms, 7.89e9) | holds; no wear | holds; no wear | refresh; no wear | holds; 12.68× | holds; fails 0.000127× | holds; 126.8× | holds; no wear | holds; no wear | holds; no wear | holds; no wear | holds; no wear | holds; fails 1.27e-5× | holds; fails 2.31e-7× | holds; fails 1.27e-5× | holds; fails 0.000102× |

Endurance:

- **Dense and shared weights**: fails on endurance: none.
- **Active experts**: fails on endurance: none.
- **Inactive experts**: fails on endurance: none.
- **Global KV**: fails on endurance: stt-mram, hbf, ssd, reram, pcm.
- **Windowed KV**: fails on endurance: stt-mram, hbf, ssd, reram, pcm.
- **MLA latent**: fails on endurance: stt-mram, hbf, ssd, reram, pcm.
- **Recurrent state**: fails on endurance: stt-mram, hbf, ssd, reram, pcm.

## Fit on endurance and retention, stress case (T = 100 tok/s, L_out = 16,384, Y = 7 years)

Per class, the most demanding requirement over the reference models and operating points (most writes per cell, then longest retention). Each cell gives the retention outcome and the endurance margin (endurance over decode writes plus refresh writes):

- *holds*: retention at least the requirement;
- *refresh*: refreshed in place, without wear (cxl-ddr5, edram-os, edram-si, hbm3, hbm3e, hbm4, lpddr5x); the cost is static power, charged in the energy model of step 3;
- *rewrite*: a non-volatile technology with shorter retention, rewritten once per retention interval, which adds Y / retention writes per cell;
- *no wear*: no endurance limit; *fails*: the nominal endurance is below the writes.

| Class (retention, writes per cell) | sram | sram-3d | edram-si | edram-os | stt-mram | sot-mram | hbm3 | hbm3e | hbm4 | lpddr5x | cxl-ddr5 | hbf | ssd | reram | pcm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense and shared weights (7 yr, 0) | holds; no wear | holds; no wear | refresh; no wear | refresh; no wear | holds; no wear | holds; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | rewrite; 3,571.4× | rewrite; 65.18× | holds; no wear | holds; no wear |
| Active experts (7 yr, 0) | holds; no wear | holds; no wear | refresh; no wear | refresh; no wear | holds; no wear | holds; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | rewrite; 3,571.4× | rewrite; 65.18× | holds; no wear | holds; no wear |
| Inactive experts (7 yr, 0) | holds; no wear | holds; no wear | refresh; no wear | refresh; no wear | holds; no wear | holds; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | rewrite; 3,571.4× | rewrite; 65.18× | holds; no wear | holds; no wear |
| Global KV (164 s, 5.39e6) | holds; no wear | holds; no wear | refresh; no wear | refresh; 18,542.1× | holds; fails 0.1854× | holds; 1.85e5× | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | holds; fails 0.01854× | holds; fails 0.000338× | holds; fails 0.01854× | holds; fails 0.1485× |
| Windowed KV (1.28 s, 1.73e8) | holds; no wear | holds; no wear | refresh; no wear | holds; 579.4× | holds; fails 0.005794× | holds; 5,794.4× | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | holds; fails 0.000579× | holds; fails 1.06e-5× | holds; fails 0.000579× | holds; fails 0.00464× |
| MLA latent (164 s, 5.39e6) | holds; no wear | holds; no wear | refresh; no wear | refresh; 18,542.1× | holds; fails 0.1854× | holds; 1.85e5× | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | refresh; no wear | holds; fails 0.01854× | holds; fails 0.000338× | holds; fails 0.01854× | holds; fails 0.1485× |
| Recurrent state (10 ms, 2.21e10) | holds; no wear | holds; no wear | refresh; no wear | holds; 4.527× | holds; fails 4.53e-5× | holds; 45.27× | holds; no wear | holds; no wear | holds; no wear | holds; no wear | holds; no wear | holds; fails 4.53e-6× | holds; fails 8.26e-8× | holds; fails 4.53e-6× | holds; fails 3.63e-5× |

Endurance:

- **Dense and shared weights**: fails on endurance: none.
- **Active experts**: fails on endurance: none.
- **Inactive experts**: fails on endurance: none.
- **Global KV**: fails on endurance: stt-mram, hbf, ssd, reram, pcm.
- **Windowed KV**: fails on endurance: stt-mram, hbf, ssd, reram, pcm.
- **MLA latent**: fails on endurance: stt-mram, hbf, ssd, reram, pcm.
- **Recurrent state**: fails on endurance: stt-mram, hbf, ssd, reram, pcm.

Device lifetime: the technologies that fail on endurance, per class, at 3, 5, 7 years (T = 50 tok/s, L_out = 1,024):

- **Dense and shared weights**: none (every lifetime)
- **Active experts**: none (every lifetime)
- **Inactive experts**: none (every lifetime)
- **Global KV**: stt-mram, hbf, ssd, reram, pcm (every lifetime)
- **Windowed KV**: stt-mram, hbf, ssd, reram, pcm (every lifetime)
- **MLA latent**: stt-mram, hbf, ssd, reram, pcm (every lifetime)
- **Recurrent state**: stt-mram, hbf, ssd, reram, pcm (every lifetime)

The same technologies fail at every lifetime: writes per cell scale linearly with Y (0.6× at 3 years, 1.4× at 7 years against 5), and no endurance margin crosses 1 within that range (the closest is STT-MRAM for KV, which fails by about 2× at 5 years and by 1.16× at 3 years), so the lifetime changes no conclusion.

## Fit on every measure, reference case (T = 50 tok/s, L_out = 1,024, Y = 5 years)

Per class, the most demanding requirement over the reference models and operating points on each measure, per chip: the system requirement divided by the smallest chip count that holds the model's BF16 weights (`kvroofline/memory/fit_matrix.py`). Each technology is one tier per chip in the largest configuration of the Phase 3 maps, with ECC: sram 100 mm², sram-3d 100 mm², edram-si 100 mm², edram-os 100 mm², stt-mram 100 mm², sot-mram 100 mm², hbm3 6 stacks, hbm3e 6 stacks, hbm4 6 stacks, lpddr5x 32 packages, cxl-ddr5 8 expanders, hbf 2 stacks, ssd 4 drives, pcm 1 DIMM; reram has no bandwidth or capacity values. Bandwidths assume the class alone is served by the tier at the speed target; dense KV is read in 16-token pages.

| Class | Read bandwidth | Write bandwidth | Capacity | Smallest access | Retention | Writes per cell |
|---|---|---|---|---|---|---|
| Dense and shared weights | 7,060 GB/s | 0 GB/s | 141.2 GB | 8 MiB | 5 yr | 0 |
| Global KV | 8,589.9 GB/s | 1.049 GB/s | 171.8 GB | 16 KiB | 20.5 s | 1.93e6 |
| Active experts | 7,102.4 GB/s | 0 GB/s | 142.0 GB | 2 MiB | 5 yr | 0 |
| Inactive experts | 0 GB/s | 0 GB/s | 158.4 GB | 2 MiB | 5 yr | 0 |
| Windowed KV | 7.55 GB/s | 0.05898 GB/s | 0.151 GB | 16 KiB | 2.56 s | 6.16e7 |
| MLA latent | 230.3 GB/s | 0.02811 GB/s | 4.605 GB | 18 KiB | 20.5 s | 1.93e6 |
| Recurrent state | 126.5 GB/s | 126.5 GB/s | 2.529 GB | 1.05 MiB | 20 ms | 7.89e9 |

Measures that fail (read and write bandwidth, capacity, granularity below 90 % of peak, endurance); 'BER?' marks a raw bit-error rate inside the tolerated range, which passes or fails with the tolerance Phase 4 measures; '—' passes every measure. Retention never fails on its own: a shorter retention costs refresh energy (DRAM, gain cells) or rewrites, which count in the endurance.

| Class | sram | sram-3d | edram-si | edram-os | stt-mram | sot-mram | hbm3 | hbm3e | hbm4 | lpddr5x | cxl-ddr5 | hbf | ssd | reram | pcm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense and shared weights | read, capacity | read, capacity | read, capacity | read, capacity | read, capacity, BER? | read, capacity, BER? | read | read | — | read | read | read | read | no values | read, BER? |
| Global KV | read, capacity | read, capacity | read, capacity | read, capacity | read, capacity, endurance, BER? | read, capacity, BER? | read, granularity | read, granularity | granularity | read, granularity | read | read, endurance | read, endurance | no values; endurance | read, endurance, BER? |
| Active experts | read, capacity | read, capacity | read, capacity | read, capacity | read, capacity, BER? | read, capacity, BER? | read | read | — | read | read | read | read | no values | read, BER? |
| Inactive experts | capacity | capacity | capacity | capacity | capacity, BER? | capacity, BER? | — | — | — | — | — | — | — | no values | BER? |
| Windowed KV | — | capacity | capacity | — | endurance, BER? | capacity, BER? | granularity | granularity | granularity | granularity | — | endurance | endurance | no values; endurance | read, endurance, BER? |
| MLA latent | capacity | capacity | capacity | capacity | capacity, endurance, BER? | capacity, BER? | granularity | granularity | granularity | granularity | — | endurance | read, endurance | no values; endurance | read, endurance, BER? |
| Recurrent state | capacity | capacity | capacity | capacity | write, capacity, endurance, BER? | capacity, BER? | — | — | — | — | — | write, endurance | read, write, endurance | no values; endurance | read, write, endurance, BER? |

Read-bandwidth margin:

| Class | sram | sram-3d | edram-si | edram-os | stt-mram | sot-mram | hbm3 | hbm3e | hbm4 | lpddr5x | cxl-ddr5 | hbf | ssd | reram | pcm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense and shared weights | fails 0.6925× | fails 0.918× | fails 0.6925× | fails 0.2077× | fails 0.1578× | fails 0.3156× | fails 0.5694× | fails 0.8499× | 1.7× | fails 0.06374× | fails 0.05892× | fails 0.464× | fails 0.007932× | no value | fails 0.001055× |
| Global KV | fails 0.5691× | fails 0.7545× | fails 0.5691× | fails 0.1707× | fails 0.1297× | fails 0.2594× | fails 0.468× | fails 0.6985× | 1.397× | fails 0.05239× | fails 0.04843× | fails 0.3814× | fails 0.006519× | no value | fails 0.000867× |
| Active experts | fails 0.6883× | fails 0.9125× | fails 0.6883× | fails 0.2065× | fails 0.1568× | fails 0.3137× | fails 0.566× | fails 0.8448× | 1.69× | fails 0.06336× | fails 0.05857× | fails 0.4613× | fails 0.007885× | no value | fails 0.001049× |
| Inactive experts | no need | no need | no need | no need | no need | no need | no need | no need | no need | no need | no need | no need | no need | no value | no need |
| Windowed KV | 647.6× | 858.4× | 647.6× | 194.3× | 147.5× | 295.1× | 532.5× | 794.7× | 1,589.5× | 59.6× | 55.1× | 433.9× | 7.417× | no value | fails 0.9868× |
| MLA latent | 21.23× | 28.15× | 21.23× | 6.369× | 4.838× | 9.675× | 17.46× | 26.06× | 52.11× | 1.954× | 1.807× | 14.23× | fails 0.2432× | no value | fails 0.03235× |
| Recurrent state | 38.66× | 51.25× | 38.66× | 11.6× | 8.809× | 17.62× | 31.79× | 47.45× | 94.89× | 3.558× | 3.29× | 25.91× | fails 0.4428× | no value | fails 0.05891× |

Capacity margin:

| Class | sram | sram-3d | edram-si | edram-os | stt-mram | sot-mram | hbm3 | hbm3e | hbm4 | lpddr5x | cxl-ddr5 | hbf | ssd | reram | pcm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense and shared weights | fails 0.001834× | fails 0.000939× | fails 0.000937× | fails 0.005501× | fails 0.001361× | fails 0.000681× | 1.36× | 1.36× | 1.36× | 3.626× | 7.252× | 7.252× | 435.1× | no value | 3.626× |
| Global KV | fails 0.001507× | fails 0.000772× | fails 0.00077× | fails 0.004521× | fails 0.001119× | fails 0.000559× | 1.118× | 1.118× | 1.118× | 2.98× | 5.96× | 5.96× | 357.6× | no value | 2.98× |
| Active experts | fails 0.001823× | fails 0.000933× | fails 0.000931× | fails 0.005468× | fails 0.001353× | fails 0.000677× | 1.352× | 1.352× | 1.352× | 3.604× | 7.209× | 7.209× | 432.5× | no value | 3.604× |
| Inactive experts | fails 0.001635× | fails 0.000837× | fails 0.000835× | fails 0.004905× | fails 0.001214× | fails 0.000607× | 1.212× | 1.212× | 1.212× | 3.233× | 6.466× | 6.466× | 388.0× | no value | 3.233× |
| Windowed KV | 1.715× | fails 0.8782× | fails 0.876× | 5.144× | 1.273× | fails 0.6364× | 1,271.6× | 1,271.6× | 1,271.6× | 3,390.8× | 6,781.7× | 6,781.7× | 4.07e5× | no value | 3,390.8× |
| MLA latent | fails 0.05622× | fails 0.02879× | fails 0.02872× | fails 0.1687× | fails 0.04173× | fails 0.02087× | 41.69× | 41.69× | 41.69× | 111.2× | 222.4× | 222.4× | 13,341.0× | no value | 111.2× |
| Recurrent state | fails 0.1024× | fails 0.05243× | fails 0.0523× | fails 0.3071× | fails 0.07599× | fails 0.038× | 75.91× | 75.91× | 75.91× | 202.4× | 404.9× | 404.9× | 24,292.6× | no value | 202.4× |

Share of the tier's peak reached at the class's smallest access (fails below 90 %):

| Class | sram | sram-3d | edram-si | edram-os | stt-mram | sot-mram | hbm3 | hbm3e | hbm4 | lpddr5x | cxl-ddr5 | hbf | ssd | reram | pcm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense and shared weights | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | no value | 100 % |
| Global KV | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | fails 74 % | fails 74 % | fails 62 % | fails 74 % | 100 % | 100 % | 100 % | no value | 100 % |
| Active experts | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | no value | 100 % |
| Inactive experts | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | no value | 100 % |
| Windowed KV | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | fails 74 % | fails 74 % | fails 62 % | fails 74 % | 100 % | 100 % | 100 % | no value | 100 % |
| MLA latent | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | fails 76 % | fails 76 % | fails 65 % | fails 76 % | 100 % | 100 % | 100 % | no value | 100 % |
| Recurrent state | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 99 % | 99 % | 99 % | 99 % | 100 % | 100 % | 100 % | no value | 100 % |

Error rate: raw bit-error rate stt-mram 1e-8; sot-mram 1e-6; hbf 0.001; ssd 0.001; pcm 1e-8 against 1e-15 to 1e-6 tolerated after ECC. NAND flash (high-bandwidth flash, SSD) is above the range and relies on its controller's ECC, part of the product's data figures; the MRAMs and PCM fall inside it, so whether they need more than their standard ECC is a Phase 4 result. The other technologies give no raw rate and are taken as passing with their standard ECC.

## Output lengths against the Azure traces

The Azure LLM inference traces of 2023 (`data/azure_traces/`, CC-BY 4.0; Patel et al., Splitwise, ISCA 2024; `kvroofline/workload/request_trace.py`): every request of a code-completion and a conversation service over one hour (16 November 2023, 18:15 to 19:14). Share of requests with at most each output length of the grid:

| Service | Requests | Generated tokens: median | 90th pct | 99th pct | max | ≤ 256 | ≤ 1,024 | ≤ 4,096 | ≤ 16,384 | Context tokens: median | 99th pct | max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| code | 8,819 | 13 | 55 | 252 | 1,899 | 99.06 % | 99.98 % | 100.00 % | 100.00 % | 1,469 | 7,436 | 7,437 |
| conversation | 19,366 | 129 | 424 | 601 | 1,000 | 66.28 % | 100.00 % | 100.00 % | 100.00 % | 1,020 | 4,142 | 14,050 |

The longest traced request generates 1,899 tokens; the reference output length (1,024 tokens) covers all but 2 of the 28,185 requests, and the grid's lowest value (256) covers most; 4,096 and 16,384 lie beyond these 2023 services and stand for long-output (reasoning) workloads, as stress cases. The output length sets only the KV lifetime, so the retention requirement and the refresh of gain cells: shorter outputs make retention easier, and the Phase 3 maps do not change between 256 and 16,384 tokens (`docs/phase3-maps.md`, sensitivity). The traced contexts are short too (99 % below 7,436 tokens); the long-context cells of the maps describe other workloads (long documents, agents, retrieval), for which no public trace with lengths was used.

## Reading

- **KV is written about once per request per cell.** N_w = Y T/(τ C): at 50 tok/s over 5 years, 1.93e6 writes per cell at C = 4,096 and 60,191.3 at C = 131,072. With finite endurance, KV from 4K tokens fits in: Gain-cell eDRAM (oxide semiconductor, IGZO), SOT-MRAM; only at longer contexts (up to 128K): STT-MRAM, High-bandwidth flash (HBF), ReRAM, PCM (Optane-class); not even at 128K: NAND SSD (PCIe 5.0, TLC). STT-MRAM needs C ≥ 7,890 at its nominal endurance and 78,894 at its low endurance.
- **Quantized KV is written more per cell**: INT2-KIVI 4.108–6.307× BF16 over the contexts above, because the write includes the full-precision window and the footprint shrinks.
- **Windowed KV is write-heavy**: rewritten once per window, 6.16e7 writes per cell for a 128-token window, which only technologies without wear-out and those above 10⁸ cycles survive.
- **Recurrent state rules out most technologies with finite endurance**: 7.89e9 writes per cell; of those with finite endurance only Gain-cell eDRAM (oxide semiconductor, IGZO), SOT-MRAM survive.
- **Retention is short.** KV must be held seconds to minutes (L_out/T), the recurrent state one step. DRAM and silicon gain cells refresh; oxide-semiconductor gain cells and relaxed-retention STT-MRAM hold most requests without refresh. Weights and experts in flash are rewritten about every three months, a negligible wear.
