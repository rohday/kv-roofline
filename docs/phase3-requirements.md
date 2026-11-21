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

Operating points: one short request (C = 4,096, B = 1), a large batch (C = 8,192, B = 64) and a long context (C = 131,072, B = 4). Bandwidths scale linearly with T; writes per cell with T and Y.

### Llama-3-8B

C = 4,096, B = 1:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 803 | 0 | 16.06 | 32 MiB | deployment | 5 yr | 0 |
| Global KV | 26.84 | 0.006554 | 0.5369 | 8 MiB | 1,024 | 20.5 s | 1.93e6 |

C = 8,192, B = 64:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 803 | 0 | 16.06 | 32 MiB | deployment | 5 yr | 0 |
| Global KV | 3,436.0 | 0.4194 | 68.72 | 16 MiB | 1,024 | 20.5 s | 9.63e5 |

C = 1.31e5, B = 4:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 803 | 0 | 16.06 | 32 MiB | deployment | 5 yr | 0 |
| Global KV | 3,436.0 | 0.02621 | 68.72 | 256 MiB | 1,024 | 20.5 s | 60,191.3 |

### Llama-3-70B

C = 4,096, B = 1:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 7,060 | 0 | 141.2 | 128 MiB | deployment | 5 yr | 0 |
| Global KV | 67.11 | 0.01638 | 1.342 | 8 MiB | 1,024 | 20.5 s | 1.93e6 |

C = 8,192, B = 64:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 7,060 | 0 | 141.2 | 128 MiB | deployment | 5 yr | 0 |
| Global KV | 8,589.9 | 1.049 | 171.8 | 16 MiB | 1,024 | 20.5 s | 9.63e5 |

C = 1.31e5, B = 4:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 7,060 | 0 | 141.2 | 128 MiB | deployment | 5 yr | 0 |
| Global KV | 8,589.9 | 0.06554 | 171.8 | 256 MiB | 1,024 | 20.5 s | 60,191.3 |

### gpt-oss-120b

C = 4,096, B = 1:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 212.8 | 0 | 4.255 | 15.8 MiB | deployment | 5 yr | 0 |
| Active experts | 358.4 | 0 | 7.169 | 15.8 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 222.2 | 15.8 MiB | deployment | 5 yr | 0 |
| Global KV | 7.55 | 0.001843 | 0.151 | 4 MiB | 1,024 | 20.5 s | 1.93e6 |
| Windowed KV | 0.2359 | 0.001843 | 0.004719 | 128 KiB | 128 | 2.56 s | 6.16e7 |

C = 8,192, B = 64:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 212.8 | 0 | 4.255 | 15.8 MiB | deployment | 5 yr | 0 |
| Active experts | 9,966.6 | 0 | 199.3 | 15.8 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 30.07 | 15.8 MiB | deployment | 5 yr | 0 |
| Global KV | 966.4 | 0.118 | 19.33 | 8 MiB | 1,024 | 20.5 s | 9.63e5 |
| Windowed KV | 15.1 | 0.118 | 0.302 | 128 KiB | 128 | 2.56 s | 6.16e7 |

C = 1.31e5, B = 4:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 212.8 | 0 | 4.255 | 15.8 MiB | deployment | 5 yr | 0 |
| Active experts | 1,368.0 | 0 | 27.36 | 15.8 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 202.0 | 15.8 MiB | deployment | 5 yr | 0 |
| Global KV | 966.4 | 0.007373 | 19.33 | 128 MiB | 1,024 | 20.5 s | 60,191.3 |
| Windowed KV | 0.9437 | 0.007373 | 0.01887 | 128 KiB | 128 | 2.56 s | 6.16e7 |

### DeepSeek-V3

C = 4,096, B = 1:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 1,711.8 | 0 | 34.24 | 98 MiB | deployment | 5 yr | 0 |
| Active experts | 2,043.5 | 0 | 40.87 | 26.6 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 1,266.9 | 26.6 MiB | deployment | 5 yr | 0 |
| MLA latent | 14.39 | 0.003514 | 0.2878 | 4.5 MiB | 1,024 | 20.5 s | 1.93e6 |

C = 8,192, B = 64:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 1,711.8 | 0 | 34.24 | 98 MiB | deployment | 5 yr | 0 |
| Active experts | 56,819.2 | 0 | 1,136.4 | 26.6 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 171.4 | 26.6 MiB | deployment | 5 yr | 0 |
| MLA latent | 1,842.1 | 0.2249 | 36.84 | 9 MiB | 1,024 | 20.5 s | 9.63e5 |

C = 1.31e5, B = 4:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 1,711.8 | 0 | 34.24 | 98 MiB | deployment | 5 yr | 0 |
| Active experts | 7,798.6 | 0 | 156.0 | 26.6 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 1,151.8 | 26.6 MiB | deployment | 5 yr | 0 |
| MLA latent | 1,842.1 | 0.01405 | 36.84 | 144 MiB | 1,024 | 20.5 s | 60,191.3 |

### Qwen3-Next-80B-A3B

C = 4,096, B = 1:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 236.5 | 0 | 4.73 | 8 MiB | deployment | 5 yr | 0 |
| Active experts | 151.0 | 0 | 3.02 | 2 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 151.6 | 2 MiB | deployment | 5 yr | 0 |
| Global KV | 5.033 | 0.001229 | 0.1007 | 4 MiB | 1,024 | 20.5 s | 1.93e6 |
| Recurrent state | 1.976 | 1.976 | 0.03952 | 1.05 MiB | 1 | 20 ms | 7.89e9 |

C = 8,192, B = 64:

| Class | Read (GB/s) | Write (GB/s) | Capacity (GB) | Granularity | Lifetime (steps) | Retention | Writes per cell |
|---|---|---|---|---|---|---|---|
| Dense and shared weights | 236.5 | 0 | 4.73 | 8 MiB | deployment | 5 yr | 0 |
| Active experts | 5,543.2 | 0 | 110.9 | 2 MiB | deployment | 5 yr | 0 |
| Inactive experts | 0 | 0 | 43.75 | 2 MiB | deployment | 5 yr | 0 |
| Global KV | 644.2 | 0.07864 | 12.88 | 8 MiB | 1,024 | 20.5 s | 9.63e5 |
| Recurrent state | 126.5 | 126.5 | 2.529 | 1.05 MiB | 1 | 20 ms | 7.89e9 |

C = 1.31e5, B = 4:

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

## Reading

- **KV is written about once per request per cell.** N_w = Y T/(τ C): at 50 tok/s over 5 years, 1.93e6 writes per cell at C = 4,096 and 60,191.3 at C = 131,072. With finite endurance, KV from 4K tokens fits in: Gain-cell eDRAM (oxide semiconductor, IGZO), SOT-MRAM; only at longer contexts (up to 128K): STT-MRAM, High-bandwidth flash (HBF), ReRAM, PCM (Optane-class); not even at 128K: NAND SSD (PCIe 5.0, TLC). STT-MRAM needs C ≥ 7,890 at its nominal endurance and 78,894 at its low endurance.
- **Quantized KV is written more per cell**: INT2-KIVI 4.108–6.307× BF16 over the contexts above, because the write includes the full-precision window and the footprint shrinks.
- **Windowed KV is write-heavy**: rewritten once per window, 6.16e7 writes per cell for a 128-token window, which only technologies without wear-out and those above 10⁸ cycles survive.
- **Recurrent state rules out most technologies with finite endurance**: 7.89e9 writes per cell; of those with finite endurance only Gain-cell eDRAM (oxide semiconductor, IGZO), SOT-MRAM survive.
- **Retention is short.** KV must be held seconds to minutes (L_out/T), the recurrent state one step. DRAM and silicon gain cells refresh; oxide-semiconductor gain cells and relaxed-retention STT-MRAM hold most requests without refresh. Weights and experts in flash are rewritten about every three months, a negligible wear.
