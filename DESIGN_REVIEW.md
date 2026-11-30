# LowResCross on the GPU: memory and step-time review

Date: 2026-11-30. Machine: Apple M2 Max (38 GPU cores), 64 GB unified memory.

## How it was measured

`lowrescross_bench --mem <batch> [M=12|32|64] [seconds]` runs only the GPU
training step (step_batch + sgd). It prints:
- step time and examples per second;
- Metal allocated bytes (`zf::apple::allocated_bytes()`);
- the process's peak footprint (`ri_lifetime_max_phys_footprint`).

The bench geometry: rows 426 wide, state 208, 11 queries, 4 levels,
4 heads × 16, FFN 128, M = 32 memory rows unless stated. This is narrower
than zdog's 592-wide rows.

Desktop apps keep the GPU utilization counter at 85–95% when idle, so
timings are noisy. The before and after binaries were run alternately, two
rounds. The first round overlapped a build and is discarded. Numbers below
are from the clean round.

## Changes

1. **Residual writes built with concat instead of pad** (`add_into` in
   `lowrescross_graph.h`, also used by FocusCross). The row is assembled
   from slices of x plus the updated piece, with no padded full-width
   update tensor. The maths is unchanged.
2. **Id embeddings: pad kept.** Concat here cost +197 MB at batch 1024 for
   about 5% speed, because the slices get materialized. A comment in the
   code records this.
3. **Fused projections on the GPU** (`apply_fused`). The Q/K/V weights are
   concatenated on axis 0 and run as one linear, then sliced. This applies
   to the self side, the memory-side K/V, and FocusCross's three sets.
4. **Fused projections on the CPU** (`lowrescross_cpu.h`).
   - The facade keeps three separate Linears, so model files are unchanged.
   - The implementation holds a stacked `Linear<kStream, 3·HD>` and
     `Linear<kStream, 2·HD>`, rebuilt when the weights version moves.
     Gradients are added back into the facade's Linears.
   - `attend` / `attend_back` take row strides (`ldq`, `ldkv`), so
     attention reads Q, K and V in place inside the fused output.
5. **`weights_changed()`** on the facade. Code that writes weights through
   a `visit_layers` reference and then runs the model before the visit ends
   must call it. Only finite-difference tests do this; save, load and SGD
   use separate visits.

## Results

GPU training step, M = 32:

| batch | before | concat writes | concat + fused |
|---|---|---|---|
| 256 | 29.2 ms, 391 MB | 25.5 ms, 362 MB | 24.8 ms, 364 MB |
| 512 | 55.4 ms, 754 MB | 46.8 ms, 699 MB | 46.0 ms, 706 MB |
| 1024 | 105 ms, 1482 MB | 87 ms, 1386 MB | 86 ms, 1386 MB |

At batch 1024 the peak footprint went from 1709 MB to 1602 MB. Overall the
step is about 18% faster and uses about 6.5% less memory.

- Nearly all of the gain is from the concat writes. MPSGraph already fused
  pad + add, so this isn't a removed copy; the concat form simply schedules
  better.
- GPU fusion gives 1–3% more speed and no memory change. MPSGraph already
  shared the input reads.
- CPU fusion: forward + backward is 2–6% faster on the existing bench cases.

## Where the memory goes

Memory is linear in batch, so it is activations, not weights.

At batch 1024:

| M | memory | step |
|---|---|---|
| 12 | 1052 MB | 65 ms |
| 32 | 1386 MB | 88 ms |
| 64 | 2746 MB | 140 ms |

- From M12 to M32 the cost is about 16 KB per memory row.
- The query side is about 850 MB, about 75 KB per query row across 4
  levels. The memory rows take about 540 MB.
- M64 grows faster than linear in M. The cause is not yet found.
- The masked-norm intermediates on the memory side are the likely largest
  consumer: the memory rows are normalized again at every level.

## Is the step compute- or bandwidth-bound?

Rough figures for batch 1024:

- **Compute:** about 100 GFLOP in 86 ms, so about 1.2 TFLOPS against
  roughly 13.6 TFLOPS fp32 peak (about 9%).
- **Bandwidth:** an estimated 3–4 GB of traffic in 86 ms, so 40–50 GB/s
  against about 400 GB/s (about 10%).
- **Capacity:** 1.4 GB of 64 GB.

The step is bound by none of these. The time goes into many small kernels
and narrow matmuls (64 columns wide). Throughput plateaus near
11.9K examples/s.

## Mixed precision

- The GPU path is fp32 only: every placeholder, constant and buffer in
  `apple/graph.mm` is `MPSDataTypeFloat32`. Only the CPU Linear can store
  bf16.
- M2 has no native bf16, so on this machine the choice would be fp16, with
  norms, softmax, the loss, accumulation and the master weights kept in
  fp32.
- It would roughly halve activation memory, but memory isn't the limit.
  With the step at about 10% of peak FLOPs and bandwidth, fp16 is unlikely
  to give anything near 2×.
- A cheap test: cast only the matmul inputs to fp16 inside `linear()`
  (`castTensor` exists) and measure.

## Activation checkpointing

Not worth doing now.

- It trades compute for memory capacity. Recomputing the forward re-reads
  the same inputs and rebuilds the same intermediates, so memory traffic
  stays the same or rises. It does nothing for a bandwidth limit.
- It costs roughly 25–35% more compute per step.
- It pays only when activations keep a needed batch size from fitting.
  Even M = 64 at batch 8K would be about 22 GB, which fits.
- MPSGraph has no built-in checkpointing. The step would have to be split
  into per-layer runs, which adds dispatch overhead, the thing that already
  dominates.

## Next steps, in order

1. **Normalize the memory rows once, not once per level.** They are the
   same at every level, and the CPU path already does this. The change is
   exact, removes 3 of the 4 norm passes over the largest tensors, and
   targets the memory side's ~540 MB.
2. **Fold each norm's gamma and beta into the next projection's weights.**
   This removes a few full-width element-wise ops per level.
3. **Optional fp16 matmul experiment** in `linear()`, to confirm or rule
   out an ALU limit.
4. Find why memory is superlinear in M at M = 64.
