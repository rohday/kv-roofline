# Taxonomy of Existing Approaches

Categories refer to the `category` column of `papers.csv`. Identifiers are those of `papers.csv`.

## A. Analytical and roofline performance models

Closed-form or semi-analytical models that bound decode time by compute and memory traffic.

- Roofline frameworks for LLM inference: P001 (layer-wise roofline), P020 (edge roofline benchmark), P018 (roofline-based evaluator).
- Saturation and throughput models: P002 (constant attention arithmetic intensity, DRAM saturation).
- Cluster-level and economic models: P003 (cost per token versus serial speed), P009 (partitioning model for TPU slices).
- Closed-form decode regime analysis: P032 (arithmetic intensity versus context and batch, crossover context lengths, compression-domain rules).
- Trend and empirical validation: P017 (bandwidth scaling gap), P019 (measured batch-1 decode versus analytic floor).

## B. Hardware evaluation frameworks and memory design-space exploration

Simulators and search tools that expose hardware parameters.

- Chip-level with memory-hierarchy traffic: P014 (area-based cost, fixed tiling), P004 (cache-aware mapping, energy and area, L2 capacity sweeps).
- Memory-technology synthesis: P005 (heterogeneous memory tiers and NPU parameters under area and power constraints).
- Platform-level analytical tools: P015 (aggregate capacity and bandwidth).
- Serving-level simulators: P016 (scheduling and throughput, no chip memory model).
- On-chip capacity and SRAM sweeps: P033 (SRAM size and frequency), P035 (ultra-large M3D on-chip memory with packing-prefetch scheduling), P036 (L2 size exploration with weight and KV prefetching).
- Accelerator exploration and benchmarks: P025 (wafer-scale), P026 (cross-chip benchmark).

## C. KV-cache management

Methods that reduce KV-cache traffic or footprint, usually evaluated on GPUs.

- Quantization: P006, P028, P029, P030.
- Sparsity and eviction: P007 (query-aware page selection), P011 (heavy-hitter eviction).
- Offloading, low-rank storage and paging: P010 (paging), P012 (low-rank keys, value offload), P023 (offload beyond HBM with prefetching).
- Empirical comparison: P013.

## D. KV-aware accelerator co-design

Dedicated hardware with a compression algorithm and reported area or energy.

- Compression accelerators: P021 (two-stage importance compression, about 8% area), P022 (pruning plus quantization on CIM).
- Processing-in-memory: P024.
- Edge and long-context decode accelerators: P037 (FPGA, 4-bit KV cache), P038 (sparsity-aware accelerator with performance model).
- Precision and hardware co-search: P031 (KV and activation precision with array parameters under area and latency objectives).
- Memory-interface co-design: P034 (KV quantization for dense on-chip NVM).

## E. Decode kernels

- P008 (asynchronized softmax, flat GEMM, dataflow).

## F. Surveys

- P027 (accelerator survey), P039 (KV-cache management survey by memory hierarchy).

## Axes used for comparison

| Axis | Values observed |
|---|---|
| Memory model | single-tier bandwidth (A); aggregate capacity and bandwidth (P015); hierarchical traffic (P004, P014); tiered technologies (P005) |
| Hardware parameters varied | none (A, C); L2 capacity and technology (P004); memory tier and NPU parameters (P005); compute and memory type (P014) |
| KV treatment | not modeled or negligible (P003); fixed MX-INT4 (P005); algorithmic only (C); hardware-integrated (D) |
| Cost metrics | none (A, C); area and cost (P014); energy and area (P004); power and area (P005); energy and area share (P021, P022) |
| Phase emphasis | decode (P002, P019); prefill-dominated headline results (P004); both (P005) |
