# calibrate

Shows how much of a GPU's peak a training job really uses, where the time goes,
and the one change most likely to help. For NVIDIA GPUs and Apple Silicon, on
Linux and macOS.

```bash
calibrate run -- python train.py
```

In your browser, with nothing to install: **[see demo reports](https://prajwalamte.github.io/Calibrate/#reports)**,
**[plan a fine-tuning run](https://prajwalamte.github.io/Calibrate/plan/)** or
**[open a recording](https://prajwalamte.github.io/Calibrate/viewer/)**.

| Command | What it does |
|---|---|
| [`run`](#run-measure-a-job) | Start a training command and measure it, with no code changes |
| [`watch`](#watch-measure-a-running-job) | Measure a job that is already running, or whole GPUs |
| [`report`](#report-and-compare) | Turn a recorded session into an HTML report |
| [`compare`](#report-and-compare) | Compare two recorded sessions, and optionally fail on a slowdown |
| [`plan`](#plan-price-a-fine-tuning-run) | Estimate the memory, time and cost of a fine-tuning run on cloud GPUs |
| [`prices`](docs/configuration.md#prices-file) | Save current cloud GPU prices to a file for `plan` |
| [`bench`](#bench-compare-inference-runtimes) | Compare the speed and memory of inference runtimes on one model |
| `diagnose` | Check drivers, profiling support, process access, config and network |
| `probe` | Print raw samples as JSON, to check collection on a new machine |

`calibrate <command> --help` lists every option.

## What the numbers mean

MFU (Model FLOP Utilization) is the share of the GPU's peak that goes into the
model's own work. calibrate always says how it got the figure:

| Source | Taken from | Available | Shown as |
|---|---|---|---|
| **Measured** | FLOPs and step times from the training process | `calibrate run`, or the [Python hook](docs/hook.md) | `MFU` |
| **Estimated** | tensor-core activity × clock | Hopper and newer; A100, L4, L40S and others with DCGM | `MFU (est., tensor-core activity)` |
| **Upper bound** | GPU busy time × clock | everywhere | `MFU upper bound (GPU busy time)` |

GPU monitors show busy time, which only says that *some* work was running: a GPU
can be 100% busy at 30% MFU. So calibrate never calls a job efficient on busy time
alone. What a platform cannot report is shown as N/A, never as 0. On macOS, GPU
figures cover the whole machine, not only your job.
[How each metric works](docs/metrics.md).

**Example.** A real fine-tuning job on a MacBook Air M1 kept the GPU about 95% busy
at 7.9% MFU, with no time spent waiting for data. The trainer is written in Rust
and reports its steps through the [hook protocol](docs/hook.md#protocol-v1).
[Full write-up](evidence/calibrate/README.md).

![calibrate watch during that run](evidence/calibrate/screenshots/watch-live.png)

(Recorded with v0.2.0. The write-up lists the bugs this run found, since fixed.)

## Install

**Release binary**, for Linux (x86-64 and ARM64, glibc 2.17 or newer) and macOS:

```bash
VERSION=v0.4.0 TARGET=x86_64-unknown-linux-gnu   # or aarch64-unknown-linux-gnu, {aarch64,x86_64}-apple-darwin
curl -LO https://github.com/PrajwalAmte/Calibrate/releases/download/$VERSION/calibrate-$VERSION-$TARGET.tar.gz
curl -LO https://github.com/PrajwalAmte/Calibrate/releases/download/$VERSION/SHA256SUMS
sha256sum -c SHA256SUMS --ignore-missing
tar xzf calibrate-$VERSION-$TARGET.tar.gz && sudo mv calibrate-$VERSION-$TARGET/calibrate /usr/local/bin/
```

Every file has a signed build attestation:
`gh attestation verify <file> --repo PrajwalAmte/Calibrate`.

**Container**, for amd64 and arm64:

```bash
docker run --rm --gpus all ghcr.io/prajwalamte/calibrate:0.4.0 diagnose
```

**From source**, with Rust 1.88 or newer:

```bash
cargo install --git https://github.com/PrajwalAmte/Calibrate --locked
```

On Linux the binary needs the NVIDIA driver to read GPUs, but not to start, and it
does not depend on OpenSSL. Windows is not supported.

## run: measure a job

```bash
calibrate run -- python train.py --lr 3e-4
calibrate run --cost-per-hour 2.49 --report run.html -- torchrun --nproc-per-node=8 train.py
```

PyTorch 2.2 or newer is measured automatically: plain loops, Hugging Face Trainer,
Lightning, `torchrun` and `torch.compile`. Your job keeps its terminal and its exit
code. calibrate writes only to stderr: a status line each minute and a summary at
the end.

| Measured | How |
|---|---|
| Step time and data wait | from `optimizer.step()` and the model's forward calls |
| Tokens | non-padding positions of `attention_mask`, else every input position |
| MFU | `6N` FLOPs per token (`4N` for LoRA) plus attention, for dense transformers on a GPU |

It does not guess. Other architectures and mixture-of-experts models still get step
times, but their MFU comes from GPU counters, and so does everything for programs
that do not use PyTorch. A script that already uses the [hook](docs/hook.md) keeps
its own numbers.

## watch: measure a running job

```bash
calibrate watch --auto                                # find the training job
calibrate watch --pid 38291 --cost-per-hour 2.49      # child processes are included
calibrate watch --process-name "train\.py" --output json
calibrate watch --gpus all --output none --prometheus-listen 0.0.0.0:9400   # a whole node
```

The dashboard shows MFU and its source, where the time goes, each GPU, throttling,
growing memory, and one recommendation.

For measured MFU, start the job with `calibrate run` or add
[the hook](docs/hook.md) to the training loop:

```python
import calibrate_hook     # pip install ./python, from a checkout

hook = calibrate_hook.start(model=model, seq_len=2048)
for batch in loader:
    with hook.step(tokens=int(batch["attention_mask"].sum()), samples=len(batch["input_ids"])):
        ...  # forward, backward, optimizer step
```

To export metrics or run it as a service, see [deployment](docs/deployment.md)
(Prometheus, OpenTelemetry, Kubernetes, systemd). Defaults can be set in a
[config file](docs/configuration.md), and the [JSON output](docs/json-schema.md) is
versioned.

## report and compare

Record a session, change something, record again, and compare:

```bash
calibrate run --record before.jsonl -- python train.py
calibrate run --record after.jsonl -- python train.py
calibrate compare before.jsonl after.jsonl
```

A real pair, from a small PyTorch job on a MacBook Air M1 before and after removing
a 120 ms input delay added on purpose:

```text
                         baseline      current      change
Samples/s                    44.3          131     +196.6%  better
Tokens/s                     2126         6306     +196.6%  better
MFU                          1.7%         5.2%    +3.5 pts  better
Step time (p50)            181 ms      58.7 ms      -67.6%
Data wait                   64.4%        16.1%   -48.3 pts  better
```

`calibrate report before.jsonl` makes one HTML file to share, which loads nothing
from the network. It shows the script's name but not its arguments or the hostname.
The [viewer](https://prajwalamte.github.io/Calibrate/viewer/) makes the same page in
your browser, without uploading the recording.

To block slowdowns in pull requests, use the [GitHub Action](docs/ci.md):

```yaml
- uses: PrajwalAmte/Calibrate@v0.4.0
  with:
    command: python train.py --max-steps 300
    baseline: perf/baseline.jsonl
```

## plan: price a fine-tuning run

```bash
calibrate plan --model meta-llama/Llama-3.1-8B --method qlora --dataset-rows 50000
```

Lists the GPUs that fit at current prices from RunPod, Lambda and Vast.ai, and
recommends the cheapest.

* **Size** comes from the Hugging Face Hub or from local files. Set `HF_TOKEN` for
  the exact architecture of gated models.
* **Memory** is per GPU: weights, gradients, optimizer state, activations, loss and
  CUDA overhead.
* **Time** is the FLOPs of the whole run divided by the share of the GPU's peak you
  expect to use. That is 30% unless you pass `--mfu`, ideally with the figure
  `calibrate watch` shows for a similar job.
* **Prices** are cached for 15 minutes. Lambda needs `LAMBDA_API_KEY`. For your own
  prices or machines, use a [prices file](docs/configuration.md#prices-file).
  Sold-out GPUs are listed but never recommended.

## bench: compare inference runtimes

```bash
calibrate bench --model ./my-model --batch-sizes 1,8 --save base.json
calibrate bench --model ./my-model --batch-sizes 1,8 --compare base.json
```

Measures latency, throughput and peak memory with every installed runtime that can
run the model, and recommends one for `--optimize-for latency`, `throughput` or
`memory`.

| Model | Runtimes |
|---|---|
| Hugging Face directory | `transformers` |
| `.pt`, `.pth` (TorchScript) | `torchscript` |
| `.onnx` | `onnxruntime`, `tensorrt` |
| `.gguf` | `llamacpp` (memory is not measured) |

Each runtime runs in its own process with a time limit. `metal-gemv`, on macOS, is a
synthetic GPU test that runs only when named and is never recommended.

## Development

```bash
cargo test --workspace              # unit and command-line tests, offline
(cd python && python3 -m unittest discover -s tests)
./scripts/test-all.sh               # smoke test of the release binary
./scripts/build-site.sh             # the website, into target/site
./scripts/gpu-validation.sh         # on an NVIDIA machine: check the estimates, record real traces
```

| Folder | Contents |
|---|---|
| `src` | the command line: collection, exporters, terminal output |
| `crates/core` | analysis, reports, planner and GPU table, with no I/O |
| `crates/web` | the same code as WebAssembly, for the website's planner and viewer |
| `python` | the training hook |
| `site` | the website; its demo reports are made from `tests/fixtures` |

To turn a problem seen in the field into a test, record it with `--record-raw` and
replay it with `watch --replay`.

## License

MIT
