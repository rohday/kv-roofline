# Phase 3 effective bandwidth against Ramulator 2.1

**Generated** by `scripts/ramulator/report.py` from `data/ramulator/closed_loop.csv` and `data/ramulator/closed_loop_default.csv` (written by `scripts/ramulator/sweep.py`) and `kvroofline/memory/ramulator_check.py`. Do not edit this document.

Check 5 of the Phase 3 plan (Section 8): the effective bandwidth of the three-tier model (Little's law, Section 4 item 5) against a cycle-level DRAM simulator. A closed-loop frontend (`scripts/ramulator/closed_loop.cpp`) keeps N read requests of g bytes in flight; each request is split into the memory's transactions at consecutive addresses, the base addresses are random and aligned to g, and a new request starts when one completes. Each channel has its own controller (FR-FCFS scheduling, open-row policy, all-bank refresh), and consecutive transactions go to consecutive channels. Within a channel, addresses are mapped with MOP4CLXOR (four consecutive transactions in one row, then the next pseudo-channel, bank group and bank, with the bank bits XORed with the row), and each controller queues 64 reads per independent channel (128 for an HBM channel of two pseudo-channels). Why this configuration and not Ramulator's default: see *Controller configuration* below and the plan, Section 11, item 2.

## Configurations

| Standard | Configuration | Transaction (B) | Stripe (B) | Read queue | L0 (ns) | Peak (GB/s) | Pin bandwidth (GB/s) | Peak / pin | k0 | Applied to |
|---|---|---|---|---|---|---|---|---|---|---|
| HBM3 | One stack: 16 channels (2 pseudo-channels each), HBM3_16Gb_8hi, HBM3_6400Mbps, HBM34 controller | 32 | 512 | 128 | 38.6 | 679.4 | 819.2 | 83% | 1.85 | hbm3, hbm3e |
| HBM4 | One stack: 32 channels (2 pseudo-channels each), HBM4_32Gb_8Hi, HBM4_8000Mbps, HBM34 controller | 32 | 1024 | 128 | 36.2 | 1258.5 | 2048.0 | 61% | 1.64 | hbm4 |
| DDR5 | One DIMM: two 32-bit subchannels, DDR5_16Gb_x8, DDR5_4800AN, GenericDDR controller | 64 | 128 | 64 | 42.2 | 36.6 | 38.4 | 95% | 0.03 | cxl-ddr5 |
| LPDDR5 | One x64 package: four x16 channels, LPDDR5_16Gb_x16, LPDDR5_6400, LPDDR5 controller | 32 | 128 | 64 | 56.1 | 45.5 | 51.2 | 89% | 1.42 | lpddr5x |

L0 is the latency of one transaction with nothing else in flight; the peak is the highest bandwidth of the sweep; the pin bandwidth is the data bus width times the data rate. The stripe is the bytes a request spans to place one transaction in every channel (channels × transaction bytes). The read queue is per controller (one per channel). Ramulator 2.1, commit 7bead6c. Combinations with more than 8 MiB in flight are not simulated (deep in the queue-overflow regime).

The fits stand for the technologies of the model as listed: HBM3 for HBM3 and HBM3E, HBM4 for HBM4, DDR5 for DDR5 behind CXL and LPDDR5 for LPDDR5X (the same LPDDR5 core at a higher data rate). Some HBM3 core timings of Ramulator 2.1 are its own estimates (marked as such in its preset). The check concerns the form of the formula, with L0 and the peak taken from the simulation itself; the model keeps the product peak of each technology, and the share of it that is sustained belongs to the efficiency factor η of Phases 0 to 2.

## Controller configuration

The same sweep with Ramulator's default controller (address mapping RoBaRaCoCh, 32 reads queued per controller; `sweep.py --default-controller`):

| Standard | Peak, default (GB/s) | Peak / pin, default | Peak, used (GB/s) | Peak / pin, used | Largest request, default: plateau (GB/s) |
|---|---|---|---|---|---|
| HBM3 | 380.3 | 46% | 679.4 | 83% | 64 KiB: 332.2 |
| HBM4 | 798.5 | 39% | 1258.5 | 61% | 64 KiB: 633.0 |
| DDR5 | 36.6 | 95% | 36.6 | 95% | 64 KiB: 33.4 |
| LPDDR5 | 41.8 | 82% | 45.5 | 89% | 64 KiB: 39.6 |

With RoBaRaCoCh, the transactions of a contiguous request that fall in one channel are columns of one row of one bank and one pseudo-channel, so a stream uses half of an HBM channel's data bus and is paced by the same-bank column-to-column time; with 32 queued reads per controller, Little's law caps an HBM3 channel at about 32 × 32 B per loaded latency, about half of its 51.2 GB/s. Larger requests then reach less of the peak than 4 KiB ones, a shape no row-locality efficiency can represent. Real controllers interleave banks and pseudo-channels below the row and hold more reads per channel; the configuration used does both.

## Formulas

- **A** (plan, Section 4 item 5): BW = min(P, N g / L0).
- **B**: BW = min(P, N g / (L0 + g/P)), Little's law for N requests that each take the unloaded latency plus their own transfer time. A is its limit for g ≪ P L0.
- **C**: B with the row-locality efficiency of the plateau, BW = min(η(g) P, N g / (L0 + g/P)), η(g) = k / (k + k0), k = max(1, g / (channels × transaction bytes)). A random request opens a new row in each channel it touches, and a row miss costs k0 transaction times; k0 is fitted to the plateau of each request size, the highest bandwidth it reaches over N.

## Errors

Median and largest |predicted / simulated − 1| by regime. *Latency*: demand N g / (L0 + g/P) below half the peak; *bandwidth*: above twice the peak; *knee*: between; *overflow*: more transactions per channel in flight than its controller queues, at N above 64.

| Standard | Regime | Points | A median | A max | B median | B max | C median | C max |
|---|---|---|---|---|---|---|---|---|
| HBM3 | latency | 34 | 29% | 106% | 26% | 60% | 26% | 60% |
| HBM3 | knee | 12 | 92% | 180% | 77% | 180% | 18% | 58% |
| HBM3 | bandwidth | 14 | 1.7% | 178% | 1.7% | 178% | 3.0% | 44% |
| HBM3 | overflow | 24 | 177% | 185% | 177% | 185% | 43% | 170% |
| HBM3 | all | 84 | 47% | 185% | 42% | 185% | 22% | 170% |
| HBM4 | latency | 38 | 25% | 87% | 24% | 70% | 24% | 70% |
| HBM4 | knee | 11 | 108% | 164% | 91% | 164% | 20% | 90% |
| HBM4 | bandwidth | 12 | 1.8% | 163% | 1.8% | 163% | 6.4% | 86% |
| HBM4 | overflow | 23 | 162% | 172% | 162% | 172% | 12% | 144% |
| HBM4 | all | 84 | 48% | 172% | 42% | 172% | 19% | 144% |
| DDR5 | latency | 9 | 24% | 75% | 5.6% | 19% | 5.6% | 19% |
| DDR5 | knee | 14 | 22% | 59% | 13% | 34% | 12% | 34% |
| DDR5 | bandwidth | 26 | 4.2% | 8.0% | 4.2% | 8.0% | 3.9% | 4.9% |
| DDR5 | overflow | 24 | 4.5% | 14% | 4.5% | 14% | 3.4% | 14% |
| DDR5 | all | 73 | 4.6% | 75% | 4.3% | 34% | 4.2% | 34% |
| LPDDR5 | latency | 17 | 36% | 64% | 22% | 61% | 22% | 61% |
| LPDDR5 | knee | 15 | 77% | 120% | 52% | 118% | 12% | 82% |
| LPDDR5 | bandwidth | 24 | 5.9% | 107% | 5.9% | 107% | 1.4% | 53% |
| LPDDR5 | overflow | 28 | 106% | 112% | 106% | 112% | 52% | 101% |
| LPDDR5 | all | 84 | 63% | 120% | 50% | 118% | 17% | 101% |

## Plateau by request size (highest bandwidth over N)

| Standard | Request (B) | Transactions per channel k | Simulated (GB/s) | Share of peak | η(g) P (GB/s) |
|---|---|---|---|---|---|
| HBM3 | 32 | 1 | 270.3 | 40% | 238.4 |
| HBM3 | 64 | 1 | 269.0 | 40% | 238.4 |
| HBM3 | 256 | 1 | 244.6 | 36% | 238.4 |
| HBM3 | 512 | 1 | 244.4 | 36% | 238.4 |
| HBM3 | 1024 | 2 | 245.2 | 36% | 352.9 |
| HBM3 | 4096 | 8 | 486.0 | 72% | 551.8 |
| HBM3 | 16384 | 32 | 669.7 | 99% | 642.2 |
| HBM3 | 65536 | 128 | 679.4 | 100% | 669.7 |
| HBM4 | 32 | 1 | 480.3 | 38% | 476.7 |
| HBM4 | 64 | 1 | 541.8 | 43% | 476.7 |
| HBM4 | 256 | 1 | 541.7 | 43% | 476.7 |
| HBM4 | 512 | 1 | 478.5 | 38% | 476.7 |
| HBM4 | 1024 | 1 | 480.7 | 38% | 476.7 |
| HBM4 | 4096 | 4 | 481.9 | 38% | 892.5 |
| HBM4 | 16384 | 16 | 1258.5 | 100% | 1141.5 |
| HBM4 | 65536 | 64 | 1252.9 | 100% | 1227.0 |
| DDR5 | 64 | 1 | 36.6 | 100% | 35.5 |
| DDR5 | 256 | 2 | 35.4 | 97% | 36.1 |
| DDR5 | 512 | 4 | 35.2 | 96% | 36.3 |
| DDR5 | 1024 | 8 | 35.2 | 96% | 36.5 |
| DDR5 | 4096 | 32 | 35.1 | 96% | 36.6 |
| DDR5 | 16384 | 128 | 36.5 | 100% | 36.6 |
| DDR5 | 65536 | 512 | 35.2 | 96% | 36.6 |
| LPDDR5 | 32 | 1 | 22.6 | 50% | 18.8 |
| LPDDR5 | 64 | 1 | 22.0 | 48% | 18.8 |
| LPDDR5 | 256 | 2 | 22.1 | 49% | 26.6 |
| LPDDR5 | 512 | 4 | 22.2 | 49% | 33.6 |
| LPDDR5 | 1024 | 8 | 34.9 | 77% | 38.6 |
| LPDDR5 | 4096 | 32 | 43.1 | 95% | 43.5 |
| LPDDR5 | 16384 | 128 | 45.2 | 99% | 45.0 |
| LPDDR5 | 65536 | 512 | 45.5 | 100% | 45.4 |

## Simulated bandwidth (GB/s) by requests in flight

HBM3:

| g (B) | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 | N=512 | N=1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.8 | 1.6 | 3.1 | 6.0 | 11.1 | 21.4 | 42.1 | 81.3 | 149.7 | 237.7 | 270.3 |
| 64 | 1.6 | 3.2 | 6.0 | 11.2 | 20.8 | 39.8 | 78.7 | 145.6 | 232.2 | 265.4 | 269.0 |
| 256 | 6.0 | 11.2 | 20.8 | 38.6 | 73.1 | 131.4 | 215.4 | 243.7 | 244.6 | 244.3 | 244.5 |
| 512 | 11.2 | 20.9 | 39.0 | 73.4 | 132.9 | 218.3 | 242.6 | 244.4 | 244.4 | 244.1 | 244.1 |
| 1024 | 20.4 | 38.2 | 71.7 | 132.6 | 223.5 | 245.1 | 245.2 | 245.2 | 244.6 | 245.1 | 243.7 |
| 4096 | 68.3 | 129.0 | 239.5 | 394.7 | 486.0 | 481.8 | 484.0 | 251.8 | 247.4 | 242.1 | 240.8 |
| 16384 | 206.2 | 337.0 | 510.3 | 653.8 | 669.7 | 669.7 | 666.3 | 262.3 | 240.0 | 238.0 | — |
| 65536 | 438.0 | 628.7 | 678.9 | 679.4 | 679.4 | 679.4 | 677.0 | 291.5 | — | — | — |

HBM4:

| g (B) | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 | N=512 | N=1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.9 | 1.7 | 3.4 | 6.6 | 12.7 | 23.9 | 48.1 | 94.3 | 179.0 | 324.5 | 480.3 |
| 64 | 1.7 | 3.4 | 6.6 | 12.5 | 23.6 | 44.3 | 88.5 | 170.3 | 311.4 | 482.1 | 541.8 |
| 256 | 6.6 | 12.4 | 23.2 | 42.5 | 79.6 | 153.2 | 298.0 | 470.4 | 538.4 | 541.7 | 541.7 |
| 512 | 12.5 | 23.1 | 42.8 | 78.5 | 148.9 | 263.2 | 426.9 | 477.0 | 478.3 | 478.5 | 478.4 |
| 1024 | 23.3 | 43.0 | 79.0 | 149.6 | 264.8 | 437.5 | 477.1 | 478.9 | 478.9 | 480.4 | 480.7 |
| 4096 | 75.9 | 146.5 | 263.4 | 435.9 | 481.9 | 481.3 | 480.8 | 473.5 | 479.9 | 477.4 | 463.2 |
| 16384 | 242.2 | 433.0 | 730.7 | 1035.5 | 1252.1 | 1244.5 | 1258.5 | 515.5 | 476.7 | 467.4 | — |
| 65536 | 620.4 | 879.5 | 1173.4 | 1252.9 | 1252.9 | 1252.9 | 1228.6 | 528.4 | — | — | — |

DDR5:

| g (B) | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 | N=512 | N=1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 1.5 | 2.8 | 5.3 | 9.8 | 17.5 | 29.1 | 33.9 | 36.6 | 36.6 | 34.9 | 34.9 |
| 256 | 5.1 | 9.5 | 17.2 | 28.9 | 34.9 | 34.9 | 34.9 | 34.9 | 35.0 | 35.3 | 35.4 |
| 512 | 8.6 | 16.2 | 27.2 | 34.7 | 35.1 | 35.1 | 35.1 | 35.0 | 35.1 | 35.1 | 35.2 |
| 1024 | 13.9 | 23.0 | 31.0 | 35.1 | 35.2 | 35.2 | 35.2 | 35.0 | 35.1 | 34.8 | 34.4 |
| 4096 | 25.5 | 34.1 | 35.1 | 35.1 | 35.1 | 35.1 | 35.0 | 33.7 | 32.6 | 32.0 | 33.2 |
| 16384 | 32.1 | 35.1 | 35.1 | 35.1 | 35.1 | 35.1 | 35.1 | 36.4 | 36.5 | 36.2 | — |
| 65536 | 34.4 | 35.2 | 35.2 | 35.2 | 35.2 | 35.2 | 35.2 | 34.9 | — | — | — |

LPDDR5:

| g (B) | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 | N=512 | N=1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.6 | 1.1 | 2.0 | 3.7 | 6.6 | 11.2 | 16.6 | 21.5 | 22.6 | 22.6 | 22.6 |
| 64 | 1.1 | 2.0 | 3.7 | 6.7 | 11.3 | 16.8 | 21.2 | 22.0 | 22.0 | 22.0 | 22.0 |
| 256 | 3.6 | 6.7 | 11.3 | 16.7 | 21.2 | 22.0 | 22.0 | 22.0 | 22.0 | 21.9 | 22.1 |
| 512 | 6.2 | 11.2 | 16.7 | 20.9 | 22.0 | 22.0 | 22.0 | 22.0 | 21.9 | 21.9 | 22.2 |
| 1024 | 11.5 | 20.6 | 29.9 | 34.3 | 34.9 | 34.9 | 34.9 | 22.1 | 22.1 | 22.0 | 21.9 |
| 4096 | 26.4 | 41.0 | 43.1 | 43.0 | 43.0 | 43.0 | 42.6 | 22.5 | 22.2 | 22.3 | 21.7 |
| 16384 | 39.2 | 45.2 | 45.2 | 45.2 | 45.2 | 45.2 | 45.2 | 29.0 | 27.5 | 27.0 | — |
| 65536 | 44.1 | 45.5 | 45.5 | 45.5 | 45.5 | 45.5 | 45.5 | 36.0 | — | — | — |

## Latency (ns) by requests in flight, smallest request

HBM3, g = 32 B:

| N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 | N=512 | N=1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| 38.6 | 39.5 | 40.7 | 42.6 | 46.2 | 47.8 | 48.7 | 50.3 | 54.4 | 69.1 | 121.0 |

HBM4, g = 32 B:

| N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 | N=512 | N=1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| 36.2 | 36.7 | 37.6 | 39.0 | 40.2 | 42.7 | 42.5 | 43.2 | 45.3 | 50.0 | 67.8 |

DDR5, g = 64 B:

| N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 | N=512 | N=1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| 42.2 | 45.3 | 48.5 | 52.4 | 57.8 | 70.3 | 119.4 | 223.8 | 446.4 | 676.9 | 1465.8 |

LPDDR5, g = 32 B:

| N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 | N=512 | N=1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| 56.1 | 59.9 | 64.6 | 69.5 | 77.0 | 91.4 | 123.7 | 190.9 | 361.2 | 708.0 | 1181.8 |

## Reading

- **Latency-bound regime.** B predicts the simulated bandwidth within a median of 26% (HBM3), 24% (HBM4), 5.6% (DDR5), 22% (LPDDR5) (largest 70%); A, which leaves out the transfer time of the request, is off by up to 106%. B takes the unloaded latency L0, while the simulated latency grows with the requests in flight well before the peak (bank conflicts between random requests and queueing; table above), so B overestimates the bandwidth as N grows toward the knee. C keeps this error, since it changes only the plateau.
- **Plateau.** The bandwidth a request size reaches depends on row locality: a request no larger than the stripe places at most one transaction in each channel and opens a new row for it. Share of the peak reached at the stripe, and the request size at which η(g) reaches 90% (9 k0 stripes):

| Standard | Stripe (B) | Simulated at the stripe | η = 90% at |
|---|---|---|---|
| HBM3 | 512 | 36% | 8.33 KiB |
| HBM4 | 1024 | 38% | 14.8 KiB |
| DDR5 | 128 | 100% | 35 B |
| LPDDR5 | 128 | 48% | 1.6 KiB |

- **Queue depth.** The knee lies at N g ≈ P L0, that is HBM3 51 (queue 128), HBM4 45 (queue 128), DDR5 12 (queue 64), LPDDR5 20 (queue 64) transactions per channel. The model keeps 64 requests in flight per independent channel (`QUEUE_DEPTH` in `kvroofline/memory/three_tier.py`, the queue simulated here), which reaches the plateau where the knee lies below the queue.
- **Overflow.** With many more transactions in flight than the queues hold, a request's transactions wait behind those of others in every channel, and the bandwidth can fall below the plateau; the model, which keeps a fixed number of requests in flight, does not represent this.
