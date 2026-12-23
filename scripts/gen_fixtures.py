#!/usr/bin/env python3
"""Generate the synthetic traces in tests/fixtures/.

Each trace is in the exact `calibrate watch --record-raw` format, so real
traces recorded on GPU machines can be added next to these and replayed by
the same tests. Deterministic (fixed seed) so fixtures are reproducible:

    python3 scripts/gen_fixtures.py && git diff --stat tests/fixtures
"""

import json
import os
import random

OUT = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures")
T0 = 1_760_000_000_000
rnd = random.Random(42)


def header(source="nvml-gpm", scope="process"):
    return {"calibrate_trace": 1, "calibrate_version": "0.2.0", "backend": "nvml",
            "metrics_source": source, "scope": scope, "interval_secs": 2.0}


def gpu(index=0, name="NVIDIA H100 80GB HBM3", util=95.0, tensor=None, sm=None,
        clock=1830, vram=60000, total=81559, temp=62.0, power=550.0, limit=700.0,
        mem=40.0, throttle=None, default_limit=None):
    prof = None
    if tensor is not None or sm is not None:
        prof = {"source": "gpm", "sm_active_pct": sm, "sm_occupancy_pct": 35.0,
                "tensor_active_pct": tensor, "dram_active_pct": mem}
    # Traces from before calibrate read the default limit do not have it.
    default = {} if default_limit is None else {"power_limit_default_w": default_limit}
    return {"index": index, "name": name, "util_pct": util, "prof": prof,
            "sm_clock_mhz": clock, "sm_clock_max_mhz": 1980, "vram_used_mib": vram,
            "vram_total_mib": total, "mem_util_pct": mem, "temperature_c": temp,
            "power_w": power, "power_limit_w": limit, **default,
            "throttle": throttle or {"hw_thermal": False, "sw_thermal": False,
                                     "power_cap": False, "hw_slowdown": False}}


def tick(i, gpus, cpu=150.0, steps=None, peers=None):
    return {"timestamp_ms": T0 + i * 2000, "scope": "process", "gpus": gpus,
            "cpu_pct": cpu, "process_count": 5, "steps": steps or [],
            "hook_peers": peers or []}


def jitter(v, pct=0.05):
    return max(0.0, v * (1 + rnd.uniform(-pct, pct)))


def write(name, hdr, ticks):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(json.dumps(hdr) + "\n")
        for t in ticks:
            f.write(json.dumps(t) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)

    # Healthy H100 job: 55 % tensor-core activity.
    write("healthy_h100_gpm.jsonl", header(), [
        tick(i, [gpu(util=jitter(98, .01), tensor=jitter(55), sm=jitter(92, .02))])
        for i in range(40)])

    # Input-pipeline bound: GPU idle while the DataLoader workers are busy.
    write("dataloader_bound.jsonl", header(), [
        tick(i, [gpu(util=4.0 if i % 2 else 85.0, tensor=1.0 if i % 2 else 40.0,
                     sm=5.0 if i % 2 else 85.0)], cpu=380.0)
        for i in range(40)])

    # Thermal throttling with depressed clocks.
    hot = {"hw_thermal": True, "sw_thermal": True, "power_cap": False, "hw_slowdown": False}
    write("thermal_throttle.jsonl", header(), [
        tick(i, [gpu(util=97, tensor=30, sm=90, clock=1300, temp=88, throttle=hot)])
        for i in range(30)])

    # 4-GPU DDP job with a straggler on GPU 2.
    write("multi_gpu_straggler.jsonl", header(), [
        tick(i, [gpu(index=g, util=95 if g != 2 else 45, tensor=50 if g != 2 else 20,
                     sm=90 if g != 2 else 45) for g in range(4)])
        for i in range(30)])

    # Only NVML available (A10G, no GPM/DCGM): busy-time upper bound only.
    write("kernel_busy_only_a10g.jsonl", header(source="nvml"), [
        tick(i, [gpu(name="NVIDIA A10G", util=jitter(98, .01), clock=1695, total=23028,
                     vram=20000, power=280, limit=300)])
        for i in range(40)])

    # Steady VRAM growth after warm-up (leak).
    write("vram_leak.jsonl", header(), [
        tick(i, [gpu(util=95, tensor=50, sm=90, vram=40000 + max(0, i - 10) * 300)])
        for i in range(80)])

    # Hooked job: measured FLOPs. 8 steps/tick, 0.25 s each, 20 % data wait,
    # 2.0e14 FLOPs/step → 800 TFLOP/s achieved of 989 peak... scaled to 40 %:
    steps_per_tick, step_s = 8, 0.25
    flops = 0.40 * 989e12 * step_s
    ticks = []
    for i in range(30):
        steps = [{"pid": 4242, "rank": 0, "step": i * steps_per_tick + k,
                  "t_end_ms": T0 + i * 2000 + k * 250, "step_s": step_s,
                  "data_s": 0.05, "compute_s": 0.17, "optimizer_s": 0.03,
                  "tokens": 65536, "flops": flops} for k in range(steps_per_tick)]
        ticks.append(tick(i, [gpu(util=80, tensor=38, sm=75)], steps=steps,
                          peers=[{"pid": 4242, "rank": 0, "world_size": 1,
                                  "framework": "pytorch", "device": "cuda:0"}]))
    write("hooked_instrumented.jsonl", header(), ticks)

    # CPU-only fallback (no NVML): no GPU data at all.
    no_gpu = header(source="none", scope="none")
    no_gpu["backend"] = "none"
    write("cpu_only.jsonl", no_gpu, [
        {**tick(i, [], cpu=120.0), "scope": "none"} for i in range(10)])

    def hooked(i, steps, **g):
        return tick(i, [gpu(**g)], steps=steps,
                    peers=[{"pid": 4242, "rank": 0, "world_size": 1,
                            "framework": "pytorch", "device": "cuda:0"}])

    def step(n, end_ms, step_s, data_s, mfu, **extra):
        return {"pid": 4242, "rank": 0, "step": n, "t_end_ms": end_ms, "step_s": step_s,
                "data_s": data_s, "tokens": 65536, "samples": 32,
                "flops": mfu * 989e12 * step_s, **extra}

    # Memory bandwidth saturated, tensor cores idle, GPU "99 % busy".
    write("memory_bound.jsonl", header(), [
        tick(i, [gpu(util=99, tensor=12, sm=95, mem=75)]) for i in range(40)])

    # Offloaded model: batches are ready, but the GPU waits for transfers.
    write("offloaded_hooked.jsonl", header(), [
        hooked(i, [step(20 + i, T0 + i * 2000, 2.0, 0.01, 0.03)],
               util=8, tensor=3, sm=8, mem=5)
        for i in range(40)])

    # In every 2 s: a 0.4 s step at 50 % MFU, 0.6 s of saving, 1 s of evaluation.
    write("time_outside_steps.jsonl", header(), [
        hooked(i, [step(20 + i, T0 + i * 2000, 0.4, None, 0.5, checkpoint_s=0.6)],
               util=70, tensor=30, sm=65)
        for i in range(40)])

    # Mixture-of-experts model declared as dense: twice what the GPU can do.
    write("overdeclared_flops.jsonl", header(), [
        hooked(i, [step(20 + i, T0 + i * 2000, 2.0, 0.01, 2.0)],
               util=95, tensor=20, sm=90)
        for i in range(40)])

    capped = {"hw_thermal": False, "sw_thermal": False, "power_cap": True, "hw_slowdown": False}

    # Healthy H100 under heavy load: at its own power limit, clock below boost.
    write("healthy_at_power_limit.jsonl", header(), [
        tick(i, [gpu(util=99, tensor=85, sm=97, clock=1360, power=699, default_limit=700.0,
                     throttle=capped)])
        for i in range(40)])

    # The host lowered the power limit to 525 W. The clock is still fine.
    write("power_limit_lowered.jsonl", header(), [
        tick(i, [gpu(util=99, tensor=55, sm=95, clock=1812, power=511, limit=525.0,
                     default_limit=700.0, throttle=capped)])
        for i in range(40)])

    # A good job on an L40S, which cannot reach 45 % of its peak in training.
    write("good_job_l40s.jsonl", header(source="dcgm"), [
        tick(i, [gpu(name="NVIDIA L40S", util=98, tensor=40, sm=92, clock=2200, total=46068,
                     vram=30000, power=330, limit=350.0, default_limit=350.0)])
        for i in range(40)])

    print("wrote fixtures to", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
