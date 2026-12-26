# What calibrate measures

This page explains every figure `calibrate watch` reports, where it comes
from, and how far to trust it.

## MFU (Model FLOP Utilization)

`MFU = achieved model FLOP/s ÷ peak FLOP/s of the GPUs in use`.

calibrate picks the best available source and labels it (`mfu.source` in
JSON, the gauge label in the TUI):

| `source` | Computation | Trust |
|---|---|---|
| `instrumented` | Σ over processes of (FLOPs ÷ step time) from the [Python hook](hook.md), ÷ Σ peak | Exact, provided the declared FLOPs are model FLOPs (`6N` + attention for training). |
| `tensor_active` | mean over GPUs of tensor-pipe activity × (SM clock ÷ boost clock), peak-weighted | Hardware estimate. Counts recomputation and padding, so it sits between MFU and HFU; typically within a few points of MFU for dense BF16 transformer training. Validate on your hardware with `scripts/gpu-validation.sh`. |
| `kernel_busy` | NVML `utilization.gpu` × clock ratio | **Upper bound** (`mfu.upper_bound = true`). "Busy" only means some kernel ran during the sample period. |
| `unavailable` | no GPU data | `mfu_pct` is `null`, never 0. |

Tensor-active is used only when *every* GPU sample in the window has it, so a
figure never mixes two kinds of measurement. Percentiles and the session peak
are kept for the best source seen: when the hook's first steps arrive they
restart, so seconds of busy-time readings at start-up never pollute measured
MFU statistics.

Instrumented MFU covers the training steps only; see
[wall-clock time](#wall-clock-time) for the rest. It means what the declared FLOPs
mean: counting padding raises MFU but not throughput, see
[hook.md](hook.md#count-real-tokens-not-padding). Declared FLOPs above the GPUs'
peak are impossible, so they are ignored with a warning and MFU comes from counters.

**Clock ratio.** Peak TFLOPS are specified at the boost clock, so activity at a
lower clock delivers proportionally less. calibrate divides by the spec
database's boost clock (falling back to NVML's max clock for unknown GPUs) and
caps the ratio at 1.25.

**Peak TFLOPS** come from `assets/fallback_specs.json`: dense (no sparsity)
BF16/FP16 tensor throughput **with FP32 accumulation** at boost clock. GeForce
cards run FP32-accumulate tensor math at half their FP16-accumulate rate; the
table uses the FP32-accumulate figure because that is what mixed-precision
training uses. Unknown GPUs get no peak (TFLOPS shown as unknown) rather than
an invented one; `calibrate diagnose` flags them.

## Target MFU

The target decides what counts as "below target" and as waste. Set it with
`--target-mfu` or in the config file; `target_mfu_source` is then `user`.
Otherwise it is two thirds of what a healthy card holds in a pure BF16 matrix
multiply, and at most 45 %. When that lowers it, `target_mfu_source` is `gpu`.

Cards differ this much because most cannot hold their boost clock within their
power limit. No training job beats a pure matrix multiply, so a fixed 45 % would
report waste on some cards that nobody can remove.

| GPU | Peak TFLOPS | Sustained | Share | Default target |
|---|---|---|---|---|
| T4 | 65 | 17.5 ² | 27 % | 18 % |
| L4 | 121 | 53 ² | 44 % | 29 % |
| L40S | 362 | 170 ¹ | 47 % | 31 % |
| H100 PCIe | 756 | 360 ² | 48 % | 32 % |
| A10G | 125 | 68.5 ² | 55 % | 37 % |
| H200 | 989 | 660 ¹ | 67 % | 44 % |
| H100 SXM | 989 | 680 ¹ | 69 % | 45 % |
| A40 | 149.7 | 107 ¹ | 71 % | 45 % |
| A100 PCIe | 312 | 225 ² | 72 % | 45 % |
| A100 SXM | 312 | 260 ¹ | 83 % | 45 % |
| RTX 4090 | 165.2 | 160 ¹ | 97 % | 45 % |
| RTX 5090 | 209.5 | 205 ¹ | 98 % | 45 % |

¹ [tokenwatt-check](https://github.com/tokenwatt/tokenwatt-check), measured on
one to three machines where it gives the number. ² Midpoint of the lowest and
highest reading in [Slynko et al., GPGPU
'26](https://doi.org/10.1145/3818671.3818674), 254 to 1,170 readings each
(FP16). A100 PCIe is the 80 GB model; the 40 GB one was about 15 % slower there
and shares the entry. Where both have a card (H100 SXM, H200, A100 SXM), they
agree within 3 %. Results depend on the test: [another
one](https://github.com/stas00/ml-engineering/tree/master/compute/accelerator)
sustains 786 TFLOPS on an H100 SXM. The study's H100 NVL readings are not used:
they come from one provider and are below its H100 PCIe ones, although the NVL
is the faster card. GPUs that are not listed keep 45 %. Jobs on several kinds of
GPU get the average, weighted by peak.

## Time breakdown

| `breakdown.source` | Meaning |
|---|---|
| `instrumented` | Exact shares of step wall time from the hook: `data_wait` (gap before the step), `compute` (forward+backward), `optimizer`, `other`. Phase split requires `sync="phases"`. |
| `heuristic` | Each GPU sample is classified from GPU busy %, process-tree CPU % and memory-controller load. Sampling (seconds) is far slower than a training step (milliseconds), so this shows tendencies, not phase timings. |
| `unavailable` | Required inputs missing (no GPU data, or no CPU data in `--gpus` mode). |

Heuristic classes (thresholds are deliberately coarse):

| Class | Rule |
|---|---|
| `memory_bound` | DRAM activity ≥ 60 % while tensor cores are < 30 % active (GPM/DCGM), or busy ≤ 60 % with memory activity > 80 % |
| `compute` | otherwise, busy > 60 % |
| `data_wait` | busy < 15 % and process-tree CPU > 30 % of a core |
| `sync_stall` | busy < 15 % and CPU < 10 % |
| `other` | everything else (partial GPU use) |

"Busy" is SM activity when profiling counters exist, else kernel-busy time.
CPU is summed over the **whole process tree**, so DataLoader workers count.
About 80 % DRAM activity is the most a GPU can reach in practice
([NVIDIA DCGM guide](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)),
so 60 % is three quarters of the real ceiling.

An idle GPU with a busy CPU usually waits for data, but offloading weights to CPU
memory or disk looks the same. Without the hook, calibrate therefore calls the
input pipeline the *likely* bottleneck and quotes no gain.

## Wall-clock time

`wall_clock` (hook only) says how much of the session went into training steps:
`in_steps_pct`, `checkpoint_pct` (saving between steps) and `other_pct`
(evaluation, sample generation, logging). It is measured from the first to the
last step seen, over the whole session, and is `null` before 10 steps and 30 s.

This matters because MFU, step time and throughput leave that time out: a job at
50 % MFU that trains for a fifth of the time uses the GPU far less than 50 %
suggests. `cost` follows MFU, so it leaves that time out as well. Progress lost
to crashes and restarts is not included.

## Bottlenecks

Checked in this order. The first match is reported, with one recommendation:

| | Finding | When |
|---|---|---|
| 1 | `no_gpu_metrics` | no GPU can be read |
| 2 | `warming_up` | fewer than 3 samples |
| 3 | `no_gpu_activity` | the job holds no GPU |
| 4 | `thermal_throttle` | clocks reduced for temperature |
| 5 | `power_capped` | clock < 90 % of boost with a power cap that is not normal, see [power limit](#power-limit) |
| 6 | `hardware_slowdown` | the GPU signals a hardware slowdown |
| 7 | `gpu_imbalance` | busy time differs by more than 20 points between GPUs |
| 8 | `time_outside_steps` | > 20 % of wall-clock time, and more than data wait |
| 9 | `data_loader` | data wait > 15 % |
| 10 | `sync_stall` | GPU and CPU both idle > 10 % |
| 11 | `memory_bound` | > 15 %, or on average with the hook |
| 12 | `idle_in_steps` | hook only: GPU busy < 50 % although batches arrive on time |
| 13 | `optimizer_heavy` | hook only: optimizer > 20 % |
| 14 | `clock_underspeed` | busy > 50 %, clock < 85 % of boost, no throttle reason |
| 15 | `power_capped` | a lowered power limit is in effect, clock still fine |
| 16 | `erratic_steps` | see [other signals](#other-signals) |
| 17 | `below_target_mfu` | MFU below the [target](#target-mfu) |
| 18 | `unverified` | only a busy-time bound, and it is above the target |
| 19 | `none` | |

Expected MFU gains are only quoted where they follow from measurement: removing
a measured input-pipeline wait of fraction *w* raises throughput by 1/(1−*w*).

## Power limit

Heavy work pulls every healthy card to its power limit, and its clock well below
boost: an H100 SXM holds about 1,360 of 1,830 MHz in a pure matrix multiply. A
power cap is therefore only a finding when

* the limit in force is more than 5 % below the card's default
  (`power_limit_w` and `power_limit_default_w`), which the owner of a rented
  machine can do without telling you, or
* the clock is more than 15 % below what a healthy card holds in that test (below
  40 % of boost for cards without a measurement), or
* the driver does not report the default limit, so it cannot be judged.

A lowered limit is also listed in `warnings`, whatever the main finding is. It
does not always cost much: the loss depends on how close the job gets to the
limit.

## Other signals

* **Memory growth** (`gpus[].vram_growing`): 30 consecutive samples that never
  decrease, at least half of them increasing, growing by ≥ 2 % of device memory
  (≥ 64 MiB), after the first minute (allocator warm-up is excluded).
* **GPU divergence** (`gpu_divergence_ppt`): spread of mean busy % across the
  job's GPUs over the window.
* **Cost** (`cost`): `waste_ratio = max(0, target − MFU) / target`; spend and
  waste are integrated over the session. With a busy-time upper bound the waste
  is a lower bound (`is_lower_bound`). A GPU the job holds but does not use
  counts as 100 % waste.
* **Steps** (`steps`, hook only): mean/p50/p95 step time, steps/s, tokens/s
  and samples/s summed over ranks. The first 10 steps of a run (by step number)
  are excluded as warm-up: model load and kernel compilation can make step 1
  fifty times slower than step 100. Steps are **erratic** when, over at least
  10 settled steps, the robust spread (1.4826 · MAD / median) exceeds 0.3, or
  occasional long steps take more than 20 % of step time. A single slow step
  does not count. When tokens per step are constant, the advice says sequence
  length is not the cause.
* **Throttle reasons** are `null` where the platform cannot report them
  (macOS), and shown as N/A rather than "none".

## Platform notes

* **Linux / NVIDIA:** per-process GPU attribution from NVML's compute and
  graphics process lists across the whole process tree. Inside containers NVML
  reports host PIDs; use `--gpus` (device mode) or run with `hostPID`.
* **macOS:** IOKit exposes **system-wide** GPU utilization and memory only, so
  other apps are included (`target.scope = "system"`). Temperature and power
  need root (`powermetrics`) and are reported as N/A. The GPU memory budget is
  Metal's `recommendedMaxWorkingSetSize`.
