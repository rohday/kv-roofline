# KV-Roofline Glossary

Terms used across the code, results and documents of this project. Each concept has one name; the words listed under _Avoid_ are not used for it.

## Workloads and designs

**Workload**:
A model together with a context length and a batch size.
_Avoid_: scenario, case, cell (except when referring to a cell of a regime map)

**Memory configuration**:
The hardware part of a design: SRAM size, HBM generation and stack count (hence HBM bandwidth), HBM capacity, and dequantization support.
_Avoid_: hardware design, memory design, configuration (alone)

**KV format**:
How the KV cache is stored and read: its precision (BF16, INT8, INT4, 2-bit KIVI) and its sparse-read budget.
_Avoid_: compression setting, representation

**Design**:
A memory configuration combined with a KV format; one point of the sweep.
_Avoid_: config, design point, option

**Baseline**:
The reference design: an H100-class chip with 192 GB of HBM (five HBM3 stacks, 3.35 TB/s), its existing on-chip SRAM, and BF16 KV with dense reads, on the chosen chip count. Speedups and ratios are taken against the baseline on the same chip count.
_Avoid_: default chip, reference hardware

## Interventions

**Intervention**:
One of the three kinds of departure from the baseline that the project compares: larger SRAM, higher HBM bandwidth, or KV compression.
_Avoid_: change, technique, optimization

**Larger SRAM**:
The intervention that increases on-chip SRAM available to the KV cache.
_Avoid_: more SRAM, bigger cache

**Higher HBM bandwidth**:
The intervention that changes the HBM of the baseline: any HBM generation and stack count other than five HBM3 stacks on the extended grid, a bandwidth above 3.35 TB/s on the original grid. A design with a bandwidth below 3.35 TB/s is below baseline.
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

**Switch point (ρ\*)**:
The traffic ratio above which KV compression gives more speedup than higher HBM bandwidth, for a given bandwidth factor k and byte reduction r: ρ\* = (k − 1) / (1 − k / r).
_Avoid_: break-even point, crossover (reserved for the context at which the traffic ratio is 1)

**Regime**:
The class of workloads in which the same limit binds: weight-traffic-bound (ρ < 1), KV-traffic-bound (ρ ≥ 1 and the workload fits), or capacity-bound (the workload does not fit without KV compression). For a given model and batch size, each regime is an interval of context length.
_Avoid_: short/medium/long context (except as informal labels for these intervals), zone

**Regime map**:
For a set of constraints, the table over workloads (model, context length, batch size) that gives the winning design and its binding limit.
_Avoid_: heatmap, decision map

**Binding limit**:
The resource or condition that determines the outcome for a workload. In a regime map it is named by one of: HBM bandwidth, SRAM, compute, capacity, accuracy evidence (the published accuracy range), a constraint (area budget, HBM stacks, HBM generations, power cap), or, for the energy and energy-delay rankings, the largest energy term (energy: weights, KV, compute or static).
_Avoid_: bottleneck (except in "bottleneck sequence"), limiting factor, deciding limit

**Bottleneck sequence**:
The order in which binding limits take over as context length grows, for a given model, batch size and KV format.
_Avoid_: limit order, regime sequence

**Constraint set**:
A named combination of constraints for which a regime map is computed, named by what it allows (for example "HBM3 only", "up to HBM3E", "up to HBM4").
_Avoid_: scenario, roadmap names (current, next-generation)

**Constraint**:
A user-specified limit on the designs that may be selected: on-chip area budget, maximum HBM stacks per chip, allowed HBM generations, chip count (a fixed system size), power cap per chip, or peak chip compute.
_Avoid_: budget (except "area budget"), cost

**Speed target**:
An optional minimum decode speed per request, in tokens per second, that a design must reach to be selected.
_Avoid_: SLO, latency target, throughput target

**Winner (class winner)**:
The best design of one class of interventions (KV compression, larger SRAM or higher HBM bandwidth) under a ranking and a constraint set; the winning class is the class of the best single-class design.
_Avoid_: best design (reserved for the best combined design)

**Best combined design**:
The best design over all classes together under the same ranking and constraint set; it may exceed the class winner because it combines interventions.
_Avoid_: optimum, best design (alone)

**Below baseline**:
A design whose HBM bandwidth (below 3.35 TB/s) or SRAM (below 37.5 MiB) is below that of the baseline. A regime map lets a design with less HBM bandwidth compete only under a power cap or where the baseline's HBM is not allowed, never admits one that is below only in SRAM, and marks a cell won by one.

**Energy-delay product (EDP)**:
Energy per token multiplied by the time per token (step time divided by batch size); a ranking of designs alongside throughput and energy per token.
_Avoid_: ED product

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
