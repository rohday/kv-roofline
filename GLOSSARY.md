# KV-Roofline Glossary

Terms used across the code, results and documents of this project. Each concept has one name; the words listed under _Avoid_ are not used for it.

## Workloads and designs

**Workload**:
A model together with a context length and a batch size.
_Avoid_: scenario, case, cell (except when referring to a cell of a regime map)

**Memory configuration**:
The hardware part of a design: SRAM size, HBM bandwidth and stack count, HBM capacity, and dequantization support.
_Avoid_: hardware design, memory design, configuration (alone)

**KV format**:
How the KV cache is stored and read: its precision (BF16, INT8, INT4, 2-bit KIVI) and its sparse-read budget.
_Avoid_: compression setting, representation

**Design**:
A memory configuration combined with a KV format; one point of the sweep.
_Avoid_: config, design point, option

**Baseline**:
The reference design: an H100-class chip with 192 GB of HBM, its existing on-chip SRAM, and BF16 KV with dense reads.
_Avoid_: default chip, reference hardware

## Interventions

**Intervention**:
One of the three kinds of departure from the baseline that the project compares: larger SRAM, higher HBM bandwidth, or KV compression.
_Avoid_: change, technique, optimization

**Larger SRAM**:
The intervention that increases on-chip SRAM available to the KV cache.
_Avoid_: more SRAM, bigger cache

**Higher HBM bandwidth**:
The intervention that increases the bandwidth of the main memory.
_Avoid_: faster HBM, more bandwidth

**KV compression**:
The intervention that reduces the bytes of KV cache read per step, through quantization, sparse reads, or both.
_Avoid_: KV reduction, cache compression

**Quantization**:
Storing KV values with fewer bits per value.
_Avoid_: low-precision KV

**Sparse reads**:
Reading only a selected subset of past tokens' KV at each decode step.
_Avoid_: sparsity (alone), token pruning, eviction

## Analysis

**Traffic ratio (ρ)**:
KV bytes read per decode step divided by weight bytes read per decode step.
_Avoid_: KV share, KV fraction

**Capacity ratio (φ)**:
The memory footprint of weights and KV cache divided by the memory capacity.
_Avoid_: occupancy, fill ratio

**Ridge point (R)**:
Peak compute divided by memory bandwidth; the arithmetic intensity at which a step stops being memory-bound.
_Avoid_: balance point, machine balance

**Ceiling**:
The largest speedup an intervention can give for a workload, stated in closed form.
_Avoid_: upper limit, max gain

**Regime**:
The class of workloads in which the same limit binds: weight-traffic-bound (ρ < 1), KV-traffic-bound (ρ ≥ 1 and the workload fits), or capacity-bound (the workload does not fit without KV compression). For a given model and batch size, each regime is an interval of context length.
_Avoid_: short/medium/long context (except as informal labels for these intervals), zone

**Binding limit**:
The resource or condition that determines the outcome for a workload: weight traffic, KV traffic, compute, memory capacity, a constraint, or the published accuracy range.
_Avoid_: bottleneck (except in "bottleneck sequence"), limiting factor, deciding limit

**Bottleneck sequence**:
The order in which binding limits take over as context length grows, for a given model, batch size and KV format.
_Avoid_: limit order, regime sequence

**Constraint**:
A user-specified limit on the designs that may be selected: on-chip area budget, maximum HBM stacks per chip, allowed HBM generations, maximum chip count, power cap per chip, or peak chip compute.
_Avoid_: budget (except "area budget"), cost

**Speed target**:
An optional minimum decode speed per request, in tokens per second, that a design must reach to be selected.
_Avoid_: SLO, latency target, throughput target

**Regime recommendation**:
One memory configuration per regime that performs closest to the best design across all workloads in the regime, under given constraints, with the KV formats it should support.
_Avoid_: best design, optimal configuration

## Accuracy

**Published accuracy range**:
The KV formats and context lengths at which published methods keep at least a given share of the uncompressed benchmark score.
_Avoid_: accuracy model, accuracy prediction, evidence range

**Score kept**:
The benchmark average of a compressed design divided by that of the uncompressed model.
_Avoid_: retention, accuracy retention
