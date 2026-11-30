# References

Every source the project uses, for citation in the report. Each entry has a key, the full citation and, where the PDF is kept, its file name in the project's `papers/` folder (outside the repository; not committed).

- **Sections 1, 2 and 4** are maintained by hand. Add a source here when it is first used.
- **Section 3** (memory technologies) is generated from `SOURCES` in `kvroofline/memory/technologies.py` by `scripts/technologies/report.py`. Edit the parameter file, not this section.
- `tests/test_technologies.py` checks that Section 3 is current, and `tests/test_references.py` that every arXiv identifier cited in the code and documents appears in this file.

## 1. Decode model, parameters and validation (Phases 0 and 1)

| Key | Reference | Used for | PDF in `papers/` |
|---|---|---|---|
| `singh26` | T. Singh, "The KV Cache Is the New Memory Wall," arXiv:2609.30854, 2026. | Validation of the decode model: Table 4 crossovers, Eq. 13 capacity limits (`results.md`, Section 2) | |
| `memexplorer` | H. Wu et al., "MemExplorer: Navigating the Heterogeneous Memory Design Space for Agentic Inference NPUs," arXiv:2604.16007, 2026. | Table II: memory latency, bandwidth, background power and energy; reticle limit (Section II-A) | `MemExplorer.pdf` |
| `llmet` | M.-Y. Lee et al., "LLMET: Enabling Cross-Layer Evaluation of Emerging M3D Memories for Energy-Efficient LLM Serving," arXiv:2607.26491, 2026. | Table 2: SRAM and HBM3E energy; Fig. 4: SRAM area with routing | `LLMET.pdf` |
| `llmcompass` | H. Zhang et al., "LLMCompass: Enabling Efficient Hardware Design for Large Language Model Inference," ISCA 2024, arXiv:2312.03134, doi:10.1109/ISCA59077.2024.00082. | Table II: HBM PHY and controller area | |
| `preserve` | A. C. Yüzügüler et al., "PRESERVE: Prefetching Model Weights and KV-Cache in Distributed LLM Serving," arXiv:2501.08192, 2025. | 7 nm SRAM area (0.36 mm²/MiB) | |
| `kivi` | Z. Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache," ICML 2024, arXiv:2402.02750. | KV quantization model (Section 4.1, Table 3); accuracy evidence | `KIVI.pdf` |
| `quest` | J. Tang et al., "Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference," ICML 2024, arXiv:2406.10774. | Sparse-read model (Sections 3.4, 4); accuracy evidence | `Quest.pdf` |
| `titanus` | P. Chen and X. Yang, "Titanus: Enabling KV Cache Pruning and Quantization On-the-Fly for LLM Acceleration," GLSVLSI 2025, arXiv:2505.17787, doi:10.1145/3716368.3735145. | Dequantization unit area (Table 2) | |
| `hikv` | C. Fang, J. Yin, M. Shi and M. Verhelst, "HiKV: Hierarchical Importance-Aware KV Cache with Hardware Acceleration for LLM Decoding," IEEE Trans. Circuits Syst. I, vol. 73, no. 10, Oct. 2026, arXiv:2607.22389. | HBM read energy (3.9 pJ/bit; an HBM2 value, Section V); added-logic area | `2607.22389v1.pdf` |
| `chen26` | J. Chen, "Memory-Bound but Not Bandwidth-Limited: The Physical AI Inference Gap in Batch-1 LLM Decode," arXiv:2605.30571, 2026. | Decode efficiency η (calibration, Phase 4) | |
| `slim` | P. G. Recasens et al., "SLIM: Saturation-Aware Lightweight Performance Modeling for LLM Serving," arXiv:2607.29575, 2026. | Decode efficiency η (calibration, Phase 4) | `SLIM.pdf` |
| `flashdecoding` | K. Hong et al., "FlashDecoding++: Faster Large Language Model Inference on GPUs," MLSys 2024, arXiv:2311.01282. | Decode efficiency η (calibration, Phase 4) | `FlashDecoding++.pdf` |
| `recasens25` | P. G. Recasens et al., "Mind the Memory Gap: Unveiling GPU Bottlenecks in Large-Batch LLM Inference," arXiv:2503.08311, 2025. | Decode efficiency η (calibration, Phase 4): KV-bound points (Tables I and II, low confidence) | |
| `yuan24` | Z. Yuan et al., "LLM Inference Unveiled: Survey and Roofline Model Insights," arXiv:2402.16363, 2024. | Roofline framing; accuracy evidence (Tables 6-8) | `LLM Inference Unveiled Survey and Roofline Model Insights.pdf` |
| `erdil25` | E. Erdil, "Inference Economics of Language Models," arXiv:2506.04645, 2025. | Background (literature review) | `inference_economics_of_language_models.pdf` |
| `luo24` | W. Luo et al., "Benchmarking and Dissecting the Nvidia Hopper GPU Architecture," IPDPS 2024, arXiv:2402.13499. | H100 L2 bandwidth (Table V); HBM latency | |
| `chipsandcheese_h100` | Chips and Cheese, "Nvidia's H100: Funny L2, and Tons of Bandwidth," https://chipsandcheese.com/p/nvidias-h100-funny-l2-and-tons-of-bandwidth | H100 L2 size and bandwidth, die area | |
| `h100` | NVIDIA, H100 Tensor Core GPU datasheet (H100 SXM: 80 GB HBM3, 3.35 TB/s, 989 TFLOP/s BF16 dense). | Hardware baseline | |

The other papers of the literature review are listed in `submission-1-lit-survey/` (References).

## 2. Accuracy evidence (Phases 1 and 2)

Sources of the published KV-compression range in `kvroofline/evidence/compression_range.py`.

| Key | Reference | Used for |
|---|---|---|
| `kivi`, `quest`, `yuan24` | Section 1 | Phase 1 evidence rows |
| `zheng26` | J. Zheng et al., "Interface-Aware KV Cache Quantization for Dense On-Chip NVM in Long-Context LLM Decoding," ICCAD 2026, arXiv:2609.05764. | Phase 1 evidence (Table 2, Section 4.2) |
| `kvquant` | C. Hooper et al., "KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization," NeurIPS 2024, arXiv:2401.18079. | Evidence (Table 2) |
| `outlier_tokens` | Y. Su et al., "Accurate KV Cache Quantization with Outlier Tokens Tracing," arXiv:2505.10938, 2025. | Evidence (Table 5) |
| `self_indexing` | X. Yang et al., "Self-Indexing KVCache: Predicting Sparse Attention from Compressed Keys," arXiv:2603.14224, 2026. | Evidence (Table 2) |
| `rabitqcache` | W. Li et al., "RaBitQCache: Rotated Binary Quantization for KVCache in Long Context LLM Inference," arXiv:2606.31519, 2026. | Evidence (Appendix E.3) |
| `retrievalattention` | D. Liu et al., "RetrievalAttention: Accelerating Long-Context LLM Inference via Vector Retrieval," arXiv:2409.10516, 2024. | Evidence (Table 3) |
| `shadowkv` | H. Sun et al., "ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference," ICML 2025, arXiv:2410.21465. | Evidence (Tables 1 and 9) |
| `rocketkv` | P. Behnam et al., "RocketKV: Accelerating Long-Context LLM Inference via Two-Stage KV Cache Compression," arXiv:2502.14051, 2025. | Evidence (RULER table) |
| `flagrot` | K. Shao et al., "FlagRot: Selective Rotation for Low-Bit KV Caches," arXiv:2611.03992, 2026. | Phase 2 FP8-KV points (Table 22) |
| `rolaq` | S. Ji et al., "RoLaQ: Joint Rotation and Range Calibration for 2-Bit KV Caches in Multi-Head Latent Attention," arXiv:2610.20686, 2026. | Phase 2 MLA point (Table 2) |
| `nova_kv` | S. Fernández-Menduiña et al., "Spend Bits Where Queries Look: KV Cache Vector Quantization with Attention-Preserving Transforms" (NOVA-KV), arXiv:2608.04074, 2026. | Phase 2 MoE point (Table 22) |
| `pq_hsa` | K. Shao et al., "PQ-HSA: Reusing Product-Quantized Scores for Hybrid Sparse-Approximate Attention," arXiv:2609.33746, 2026. | Phase 2 MoE point (Table 4) |
| `batista26` | J. E. Batista et al., "Accelerating Long-Context Decoding in Large-Scale Hybrid LLMs Without Retraining," arXiv:2611.06133, 2026. | Phase 2 Quest points (Table 5) |
| `deepseek_v32` | DeepSeek-AI, "DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models," arXiv:2512.02556, 2025. | Checked, not used |
| `longcat_sa` | W. Zan et al., "LongCat Sparse Attention: Taming the Lightning via Streaming-aware Hierarchical Cross-Layer Indexing," arXiv:2608.01662, 2026. | Checked, not used |
| `santa_pp` | K. Lee et al., "SANTA++: Sampling Attention through Representative Keys," arXiv:2609.35629, 2026. | Checked, not used |
| `mha2mla` | T. Ji et al., "Towards Economical Inference: Enabling DeepSeek's Multi-Head Latent Attention in Any Transformer-based LLMs" (MHA2MLA), arXiv:2502.14837, 2025. | Checked, not used |
| `bitdecoding_fp4` | D. Du et al., "BitDecoding-FP4: Native FP4 KV Cache Decoding via Algorithm-System Co-Design," arXiv:2611.09825, 2026. | Checked, not used |
| `minima_kv` | S. Kozyrev and D. Maiboroda, "Minima-KV: Retention-Preserving KV Cache Compression with Mixed-Format Paged Attention," arXiv:2608.23834, 2026. | Checked, not used |
| `coarse_blocks` | S. Kobayashi et al., "Coarse Semantic Blocks for Efficient Training-Free Sparse Attention," arXiv:2611.04313, 2026. | Checked, not used |

The Phase 1 evidence also draws on further sources transcribed in the Phase 1 extraction ("13 further sources" in the module docstring) that the module does not name one by one; they are not listed here.

The Phase 2 model configurations come from the Hugging Face repositories listed in `data/model_configs/_sources.json` and `docs/phase2-model-configs.md`.

## 3. Memory technologies (Phase 3)

<!-- BEGIN technologies (generated by scripts/technologies/report.py) -->

Sources of `kvroofline/memory/technologies.py`; the value, location and kind of each are in `docs/phase3-technologies.md`.

| Key | Reference | Cited by | PDF in `papers/` |
|---|---|---|---|
| `baseline_spec` | docs/baseline_spec.md, Section 4: measured H100 L2 bandwidth (3.8 and 5.5 TB/s), from Chips and Cheese and Luo et al. (arXiv 2402.13499) | sram read bandwidth |  |
| `cai17` | Y. Cai et al., 'Error Characterization, Mitigation, and Recovery in Flash-Memory-Based Solid-State Drives', Proc. IEEE 105(9), 2017, arXiv 1706.08642 | hbf bit-error rate, ssd bit-error rate |  |
| `cui25` | S. Cui et al., 'Story of Two GPUs: Characterizing the Resilience of Hopper H100 and Ampere A100 GPUs', arXiv 2503.11901, 2025 | notes and ranges |  |
| `fusco24` | L. Fusco et al., 'Understanding Data Movement in Tightly Coupled Heterogeneous Systems: A Case Study with the Grace Hopper Superchip', arXiv 2408.11556, 2024 | hbm3 read latency, hbm3e read latency, hbm4 read latency, lpddr5x read latency |  |
| `gc_esserc25` | A. Yigit, A. Avcioglu, R. Giterman et al. (RAAAM), 'A 512 kb 0.069 µm² Logic 3T GCRAM with 27 µs Retention Time at 85°C in 16 nm FinFET', ESSERC 2025, doi:10.1109/ESSERC66193.2025.11214105 | edram-si read latency, edram-si density, edram-si read energy, edram-si write energy, edram-si static power, edram-si retention, edram-os static power | A_512_kb_0.069_m2_Logic_3T_GCRAM_with_27_s_Retention_Time_at_85C_in_16_nm_FinFET.pdf |
| `h100` | Full entry above | hbm3 read bandwidth, hbm3 capacity | |
| `hikv` | Full entry above | hbm3 read energy | |
| `hsiao70` | M. Y. Hsiao, 'A Class of Optimal Minimum Odd-weight-column SEC-DED Codes', IBM J. Res. Dev. 14(4), 1970: (72,64) SEC-DED | sram ecc overhead, edram-si ecc overhead, edram-os ecc overhead |  |
| `igzo_belmonte20` | A. Belmonte et al. (imec), 'Capacitor-less, Long-Retention (>400s) DRAM Cell Paving the Way towards Low-Power and High-Density Monolithic 3D DRAM', IEDM 2020, doi:10.1109/IEDM13553.2020.9371900 | edram-os write latency, edram-os retention | Capacitor-less_Long-Retention_gt400s_DRAM_Cell_Paving_the_Way_towards_Low-Power_and_High-Density_Monolithic_3D_DRAM.pdf |
| `igzo_imec` | imec IEDM 2021 and Hu et al. IEDM 2022 results, as summarized on imec's pages on capacitor-less IGZO DRAM | edram-os endurance |  |
| `izraelevitz19` | J. Izraelevitz et al., 'Basic Performance Measurements of the Intel Optane DC Persistent Memory Module', arXiv 1903.05714, 2019 | pcm read latency, pcm write latency, pcm access size |  |
| `jedec_hbm3` | JEDEC press release, JESD238 HBM3, 27 Jan 2022 | hbm3 channels, hbm3e channels |  |
| `jedec_hbm4` | JEDEC press release, JESD270-4 HBM4, 16 Apr 2025 | hbm4 channels |  |
| `jesd218_oracle` | JEDEC JESD218 SSD endurance classes, as restated in Oracle's 1.6 TB NVMe SSD guide (specifications) | ssd retention |  |
| `jouppi21` | N. P. Jouppi et al., 'Ten Lessons From Three Generations Shaped Google's TPUv4i', ISCA 2021 | notes and ranges |  |
| `lee09_pcm` | B. C. Lee et al., 'Architecting Phase Change Memory as a Scalable DRAM Alternative', ISCA 2009, Table 2 | notes and ranges |  |
| `liu24_cxl` | J. Liu et al., 'Dissecting CXL Memory Performance at Scale: Analysis, Modeling, and Optimization', arXiv 2409.14317, 2024 | cxl-ddr5 read latency, cxl-ddr5 read bandwidth, cxl-ddr5 capacity |  |
| `llmet` | Full entry above | sram read energy | |
| `ma_patterson26` | X. Ma and D. Patterson, 'Challenges and Research Directions for Large Language Model Inference Hardware', arXiv 2601.05047, 2026, Table 3 | hbf read bandwidth, hbf access size |  |
| `memexplorer` | Full entry above | sram read latency, sram write energy, sram static power, sram-3d read latency, sram-3d read bandwidth, sram-3d read energy, sram-3d static power, hbm3 write energy, hbm3 static power, hbm3e read bandwidth, hbm3e capacity, hbm3e read energy, hbm3e write energy, hbm3e static power, hbm4 read bandwidth, hbm4 capacity, hbm4 read energy, hbm4 write energy, hbm4 static power, lpddr5x read bandwidth, lpddr5x capacity, lpddr5x read energy, lpddr5x write energy, lpddr5x static power, cxl-ddr5 static power, hbf read latency, hbf read energy, hbf write energy, hbf static power | |
| `micron9550` | Micron 9550 NVMe SSD product brief (2024) | notes and ranges |  |
| `nvidia_grace` | NVIDIA, 'Grace Hopper Superchip Architecture In-Depth' (developer blog) and Grace Performance Tuning Guide | lpddr5x link bandwidth, lpddr5x link energy |  |
| `nvmexplorer` | L. Pentecost et al., 'NVMExplorer: A Framework for Cross-Stack Comparisons of Embedded Non-Volatile Memories', HPCA 2022, arXiv 2109.01188, Table I (cell-level survey ranges) | reram write energy |  |
| `oconnor17` | M. O'Connor et al., 'Fine-Grained DRAM: Energy-Efficient DRAM for Extreme Bandwidth Systems', MICRO 2017, Section 2 | notes and ranges |  |
| `olgun26` | A. Olgun et al., 'Understanding the Power Consumption of Modern High Bandwidth Memory: Experimental Analysis and Modeling Using Real HBM2 DRAM Chips', arXiv 2610.14244, 2026 | notes and ranges |  |
| `os_liu25` | S. Liu et al. (Stanford, with NVIDIA), hybrid oxide-semiconductor/Si gain cell, IEDM 2025, paper 29-5, slides 7-8 | edram-os density |  |
| `pcie` | PCIe 5.0 x16 at 32 GT/s gives 64 GB/s (Sun et al., Section 2); PCIe 4.0 link energy about 6 pJ/bit (Sun et al., Section 1, citing others) | cxl-ddr5 link bandwidth, cxl-ddr5 link energy, ssd link bandwidth, ssd link energy |  |
| `pcm_arnaud18` | F. Arnaud et al. (STMicroelectronics), 'Truly Innovative 28nm FDSOI Technology for Automotive Micro-Controller Applications embedding 16MB Phase Change Memory', IEDM 2018, doi:10.1109/IEDM.2018.8614595 | pcm retention, pcm bit-error rate | Truly_Innovative_28nm_FDSOI_Technology_for_Automotive_Micro-Controller_Applications_embedding_16MB_Phase_Change_Memory.pdf |
| `pm1743` | Samsung PM1743 (PCIe 5.0 NVMe), Lenovo Press LP1712 specification table | ssd read latency, ssd write latency, ssd read bandwidth, ssd write bandwidth, ssd capacity, ssd read energy, ssd write energy, ssd endurance, ssd access size, ssd requests in flight |  |
| `pmem200` | Intel Optane Persistent Memory 200 series product brief (cdrdv2 754277), specification table | pcm read bandwidth, pcm write bandwidth, pcm capacity, pcm read energy, pcm write energy, pcm endurance |  |
| `preserve` | Full entry above | sram density | |
| `ramulator2` | Full entry above | hbm3 retention, hbm3 access size, hbm3e retention, hbm3e access size, hbm4 retention, lpddr5x retention | |
| `reram_intel_isscc19` | P. Jain et al. (Intel), 'A 3.6Mb 10.1Mb/mm² Embedded Non-Volatile ReRAM Macro in 22nm FinFET Technology with Adaptive Forming/Set/Reset Schemes Yielding Down to 0.5V with Sensing Time of 5ns at 0.7V', ISSCC 2019, paper 13.2, doi:10.1109/ISSCC.2019.8662393 | reram density, reram ecc overhead | 13.2_A_3.6Mb_10.1Mb_mm2_Embedded_Non-Volatile_ReRAM_Macro_in_22nm_FinFET_Technology_with_Adaptive_Forming_Set_Reset_Schemes_Yielding_D.pdf |
| `samsung_lp5x` | Samsung newsroom, 10.7 Gb/s LPDDR5X, 17 Apr 2024 (up to 32 GB per package) | notes and ranges |  |
| `sandisk_hbf` | Sandisk, 'HBF Fact Sheet' (tech brief), July 2025 | hbf capacity, hbf channels |  |
| `skhynix_hbm3e` | SK hynix newsroom, 12-layer HBM3E volume production, Sep 2024 (9.6 Gb/s per pin) | notes and ranges |  |
| `skhynix_hbm4` | SK hynix newsroom, HBM4 development complete, Sep 2025 (>10 Gb/s per pin) | notes and ranges |  |
| `solidigm_p5336` | Solidigm D5-P5336 product brief (61.44 TB QLC) | notes and ranges |  |
| `son26_hbf` | D. Son et al., 'Exploring High-Bandwidth Flash for Modern LLM Inference: Opportunities and Challenges', arXiv 2608.13868, 2026 | hbf write bandwidth, hbf endurance |  |
| `sot_date26` | 40 nm 4 Kb SOT-MRAM macro, <3 ns read, DATE 2026 (search snippet only) | sot-mram read latency |  |
| `sot_imec` | imec, SOT-MRAM device results (articles 'bringing SOT-MRAM ...' and 'novel SOT-MRAM architecture ...'; IEDM 2023) | sot-mram write energy, sot-mram endurance |  |
| `sot_nguyen24` | V. D. Nguyen et al. (imec), 'Achieving 1ppm Write-Error Rate in SOT-MRAM with Synthetic Antiferromagnetic Free Layer', IEDM 2024, doi:10.1109/IEDM50854.2024.10873509 | sot-mram write latency, sot-mram bit-error rate | Achieving_1ppm_Write-Error_Rate_in_SOT-MRAM_with_Synthetic_Antiferromagnetic_Free_Layer.pdf |
| `sram_isscc25_n2` | T.-Y. J. Chang et al. (TSMC), 'A 38.1Mb/mm² SRAM in a 2nm-CMOS-Nanosheet Technology for High-Density and Energy-Efficient Compute', ISSCC 2025, paper 29.1, doi:10.1109/ISSCC49661.2025.10904759 | notes and ranges | A_38.1Mb_mm2_SRAM_in_a_2nm-CMOS-Nanosheet_Technology_for_High-Density_and_Energy-Efficient_Compute.pdf |
| `sram_vlsi20` | 'A 29.2 Mb/mm² Ultra High Density SRAM Macro using 7nm FinFET Technology ...', Symp. VLSI Circuits 2020, doi:10.1109/VLSICircuits18222.2020.9162985 (title only) | notes and ranges |  |
| `stt_gf22` | GlobalFoundries 22FDX eMRAM, 32 Mb code-storage macro (as reported by the on-chip search) | notes and ranges |  |
| `stt_intel_isscc19` | Intel 22FFL STT-MRAM, ISSCC 2019, doi:10.1109/ISSCC.2019.8662444 (title only) | notes and ranges |  |
| `stt_isscc24` | K.-F. Lin, H. Noguchi et al. (TSMC), 'A 16nm 16Mb Embedded STT-MRAM with a 20ns Write Time, a 10^12 Write Endurance and Integrated Margin-Expansion Schemes', ISSCC 2024, paper 15.9, doi:10.1109/ISSCC49657.2024.10454339 | notes and ranges | 15.9_A_16nm_16Mb_Embedded_STT-MRAM_with_a_20ns_Write_Time_a_1012_Write_Endurance_and_Integrated_Margin-Expansion_Schemes.pdf |
| `stt_samsung_vlsi23` | G. Kang et al. (Samsung), 'A 14nm 128Mb Embedded MRAM Macro achieved the Best Figure-Of-Merit with 80MHz Read operation and 18.1Mb/mm² implementation at 0.64V', Symp. VLSI 2023, doi:10.23919/VLSITechnologyandCir57934.2023.10185352 | stt-mram density | A_14nm_128Mb_Embedded_MRAM_Macro_achieved_the_Best_Figure-Of-Merit_with_80MHz_Read_operation_and_18.1Mb_mm_implementation_at_0.64V.pdf |
| `stt_tsmc_isscc23` | P.-H. Lee et al. (TSMC), 'A 16nm 32Mb Embedded STT-MRAM with a 6ns Read-Access Time, a 1M-Cycle Write Endurance, 20-Year Retention at 150°C and MTJ-OTP Solutions for Magnetic Immunity', ISSCC 2023, paper 33.1, doi:10.1109/ISSCC42615.2023.10067837 | stt-mram read latency, stt-mram write latency, stt-mram retention, stt-mram endurance, stt-mram bit-error rate, stt-mram ecc overhead, sot-mram ecc overhead | 33.1_A_16nm_32Mb_Embedded_STT-MRAM_with_a_6ns_Read-Access_Time_a_1M-Cycle_Write_Endurance_20-Year_Retention_at_150C_and_MTJ-OTP_Soluti.pdf |
| `sun23_cxl` | Y. Sun et al., 'Demystifying CXL Memory with Genuine CXL-Ready Systems and Devices', MICRO 2023, arXiv 2303.15375 | cxl-ddr5 read energy |  |
| `synopsys_emram` | Synopsys, 'eMRAM for Low-Power SoCs in Advanced Process Nodes' (vendor article), Table 1 | stt-mram write energy |  |
| `synopsys_hbm3` | Synopsys, 'What Designers Need to Know About HBM3' (IP vendor article) | hbm3 ecc overhead, hbm3e ecc overhead, hbm4 ecc overhead |  |
| `vcache_isscc22` | J. Wuu et al. (AMD), '3D V-Cache: the Implementation of a Hybrid-Bonded 64MB Stacked Cache for a 7nm x86-64 CPU', ISSCC 2022, paper 26.4, doi:10.1109/ISSCC42614.2022.9731565 (slides) | sram-3d density, sram-3d ecc overhead | 3D V-Cache _ PPTX(was a presentation only paper, no actual paper available).pdf |
| `weebit` | Weebit Nano, ReRAM in SkyWater 130 nm (256 Kb) product brief, Oct 2025, p. 2 | reram read latency, reram retention, reram endurance |  |
| `wikichip_vcache` | WikiChip, AMD 3D V-Cache die size (36 mm²) | notes and ranges |  |

<!-- END technologies -->

## 4. Software, data and other sources

| Key | Reference | Used for |
|---|---|---|
| `ramulator2` | H. Luo et al., "Ramulator 2.0: A Modern, Modular, and Extensible DRAM Simulator," IEEE Computer Architecture Letters, 2023; source at github.com/CMU-SAFARI/ramulator2. The effective-bandwidth check uses Ramulator 2.1 (commit 7bead6c), its successor in the same repository. | Effective-bandwidth check (Phase 3, `docs/phase3-ramulator.md`): closed-loop sweep of HBM3, HBM4, DDR5 and LPDDR5, row-locality fit of the three-tier model; DRAM refresh timings (Ramulator 2.0 sources) |
| `azure_traces` | Azure LLM inference traces 2023 (Microsoft, github.com/Azure/AzurePublicDataset, `data/`; CC-BY 4.0), described in P. Patel, E. Choukse, C. Zhang, A. Shah, Í. Goiri, S. Maleki and R. Bianchini, "Splitwise: Efficient generative LLM inference using phase splitting," in Proc. ISCA 2024. Copied unchanged to `data/azure_traces/` (attribution in `SOURCE.md`). | Output-length check (Phase 3, `docs/phase3-requirements.md`): context and generated tokens of every request of a code and a conversation service over one hour (8,819 and 19,366 requests); outputs at most 1,899 tokens |
| `mooncake` | R. Qin, Z. Li, W. He, M. Zhang, Y. Wu, W. Zheng and X. Xu, "Mooncake: Trading More Storage for Less Computation, A KVCache-centric Architecture for Serving LLM Chatbot," in Proc. 23rd USENIX Conference on File and Storage Technologies (FAST), 2025, arXiv:2407.00079. Traces: github.com/kvcache-ai/Mooncake, `FAST25-release/traces/` (Apache-2.0), copied unchanged to `data/mooncake_traces/` (attribution in `SOURCE.md`). | Real traffic (Phase 5, `kvroofline/dse/real_traffic.py`): arrival time, input length and output length of every request of a conversation (12,031) and a tool-and-agent (23,608) workload and of a synthetic workload (3,993); the step-weighted mean context sets the crossing batch |
| `infinigen` | W. Lee, J. Lee, J. Seo and J. Sim, "InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management," in Proc. 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI), 2024, arXiv:2406.19707. PDF: `papers/osdi24-lee.pdf`. | Prefetch bound of the three-tier model (Phase 3 plan, Section 11; with `shadowkv`, Section 2): KV in host memory, the tokens layer i needs speculated at layer i−1 and prefetched over PCIe (Sections 4.1, 4.3); prefetch hides the transfer only up to the overlapped work (Section 3, Fig. 3c); FFN fully overlapped with the transfer (Section 5, Fig. 18). Fetches under 10% of the KV on average, at most 20% per layer (Section 5): a selection share for the offload sweep |
