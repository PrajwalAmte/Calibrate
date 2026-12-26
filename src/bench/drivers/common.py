# Prepended to every driver. A driver defines `load()`, which returns the model,
# and `prepare(model)`, which returns a function that runs one batch and waits
# until it is done, and then calls `bench(load, prepare)`.
#
# The result is one JSON line on stdout: {"Ok": {...}} or {"Err": "message"}.

import json
import resource
import sys
import time

MODEL = sys.argv[1]
BATCH_SIZE, WARMUP, ITERATIONS, SEQ_LEN = (int(arg) for arg in sys.argv[2:6])
THROUGHPUT_WINDOW_S = float(sys.argv[6])
# The input dimensions after the batch dimension, or None to infer them.
INPUT_SHAPE = [int(d) for d in sys.argv[7].split(",")] if sys.argv[7] else None
SEED = 0xCAFEBABE


def report(result):
    print(json.dumps(result), flush=True)


sys.excepthook = lambda kind, error, _: report({"Err": f"{kind.__name__}: {error}"})


def torch_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def torch_wait(device):
    import torch

    if device != "cpu":
        getattr(torch, device).synchronize()


def device_memory_mib():
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    device = torch_device()
    if device == "cuda" and torch.cuda.is_initialized():
        return torch.cuda.max_memory_allocated() / 2**20
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return None


def bench(load, prepare):
    start = time.perf_counter()
    model = load()
    load_ms = int((time.perf_counter() - start) * 1000)

    run = prepare(model)
    for _ in range(WARMUP):
        run()

    latencies_us = []
    for _ in range(ITERATIONS):
        start = time.perf_counter()
        run()
        latencies_us.append(int((time.perf_counter() - start) * 1_000_000))

    batches = 0
    start = time.perf_counter()
    while (elapsed := time.perf_counter() - start) < THROUGHPUT_WINDOW_S:
        run()
        batches += 1

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report({"Ok": {
        "load_ms": load_ms,
        "latencies_us": latencies_us,
        "throughput_rps": batches / elapsed,
        # Bytes on macOS, KiB on Linux.
        "host_mib": rss / 2**20 if sys.platform == "darwin" else rss / 2**10,
        "device_mib": device_memory_mib(),
    }})
