# The calibrate training hook

`calibrate_hook` (in `python/`) turns estimates into measurements: real step
times, the time spent waiting for data, and MFU from declared FLOPs. It has no
dependencies, and an error inside it never reaches your training.

**You may not need it.** `calibrate run -- python train.py` loads this hook and
instruments PyTorch for you, see
[automatic instrumentation](#automatic-instrumentation). Add it yourself to declare
tokens or FLOPs precisely, or to measure a job that calibrate did not start.

```bash
pip install ./python
```

## Plain PyTorch

```python
import calibrate_hook

hook = calibrate_hook.start(model=model, seq_len=2048)   # mode="lora" for LoRA/QLoRA
for batch in loader:                                     # time here = data wait
    with hook.step(tokens=int(batch["attention_mask"].sum()), samples=len(batch["input_ids"])):
        with hook.phase("compute"):
            loss = model(**batch).loss
            loss.backward()
        with hook.phase("optimizer"):
            optimizer.step()
            optimizer.zero_grad()
```

### Count real tokens, not padding

MFU means what the declared FLOPs mean. Pass `tokens=` as the **non-padding**
tokens of the batch (`attention_mask.sum()`), not `input_ids.numel()`: the GPU
computes padding too, so declaring it raises MFU without any useful work. In a real
run, padding every example to a fixed length raised MFU by about 60% while samples
per second stayed flat.

Also pass `samples=`. Samples per second is the figure to compare between
configurations, because padding cannot inflate it.

### How FLOPs are derived

`start(model=...)` uses `6N + 12·L·H·S` FLOPs per token (PaLM appendix B; `4N` for
`mode="lora"`): the parameter count `N` and, for Hugging Face models, the layers
`L` and width `H` from the config with your `seq_len` as `S`. Pass
`flops_per_token=`, or `flops=` per step, to declare them yourself.

`N` leaves out embedding tables, because looking up a row costs no FLOPs. A
table that is also the output layer (tied weights) is counted once. Tying is
recognised when both layers hold the same parameter. If your `forward` instead
multiplies by `embedding.weight` directly, that work is not seen and MFU reads
too low: pass `flops_per_token=`.

**Mixture-of-experts models** do work with only a few of their parameters per
token, so nothing is derived from their size: `start(model=...)` warns, and MFU
comes from GPU counters unless you declare it from the *active* parameters:

```python
flops = calibrate_hook.transformer_flops_per_token(3e9, layers, hidden, seq_len)
hook = calibrate_hook.start(flops_per_token=flops)
```

If declared FLOPs exceed what the GPUs can do, calibrate ignores them and says
so, instead of showing 100 %.

### Checkpoints and evaluation

Time between two steps counts as waiting for data. Wrap checkpoints so they are
reported as such, and call `reset_gap()` after an evaluation:

```python
with hook.checkpoint():
    torch.save(model.state_dict(), path)

evaluate(model)
hook.reset_gap()
```

## Hugging Face Trainer / Lightning

```python
from calibrate_hook.integrations import hf_callback, lightning_callback

Trainer(..., callbacks=[hf_callback(seq_len=2048)],
        args=TrainingArguments(..., include_num_input_tokens_seen=True))

L.Trainer(callbacks=[lightning_callback(tokens_fn=lambda b: int(b["attention_mask"].sum()))])
```

Evaluation and checkpointing are not counted as data wait. With gradient
accumulation, one step is one optimizer step, so data loading between micro-batches
counts as compute.

## Automatic instrumentation

`calibrate run` writes this package to a temporary directory, puts it first on
`PYTHONPATH`, and instruments PyTorch as the script imports it:

| | Rule |
|---|---|
| Step ends | after `torch.optim.Optimizer.step()` (global optimizer hooks, PyTorch ≥ 2.2) |
| Step begins | first gradient-enabled forward of the model since the previous step |
| Model | outermost module owning at least half of the optimized parameters |
| Tokens | non-zero positions of `attention_mask` when it matches the input ids, else all positions |
| FLOPs | [as `start(model=...)`](#how-flops-are-derived), with the observed sequence length; `4N` when under half the parameters are trainable |
| No FLOPs | model not on a GPU, mixture-of-experts, or no attention layers and no transformer config |

Gradient accumulation counts as one step. Evaluation and generation (forwards under
`torch.no_grad()`) and checkpointing (`torch.save`, safetensors' `save_file`) between
steps are not data wait: they appear as time
[outside training steps](metrics.md#wall-clock-time). `--sync phases` times the
optimizer separately. Nothing is attached to your model, so saved checkpoints do not
depend on calibrate.

The first lines it prints name the model it found and how it counts tokens. Limits:

* Labels masked with `-100` but not in `attention_mask` count as real tokens.
* When only rank 0 saves a checkpoint, the other ranks' wait for it is not
  recognised as checkpointing.
* Encoder-decoder models count encoder tokens only.
* Training that never calls an optimizer through `torch.optim` (for example
  hand-written updates) is not detected.
* Interpreters started with `-I`, `-E` or `-S` ignore `PYTHONPATH`.

## Synchronisation modes

CUDA and MPS execute asynchronously, so CPU-side timestamps alone can be
wrong. `start(sync=...)`:

| Mode | Behaviour | Use when |
|---|---|---|
| `"step"` (default) | one device synchronise at each step end | always, unless steps are < ~20 ms |
| `"phases"` | also after each `phase()` block → exact compute/optimizer split | diagnosing; costs some throughput |
| `"none"` | never synchronise; data wait may overlap GPU work | you cannot afford any sync |

## Discovery and multi-process jobs

Each process with the hook listens on
`$CALIBRATE_HOOK_DIR/calibrate-hook-<pid>.sock` (default `/tmp`, mode `0600`).
`calibrate watch` connects to the sockets of every process in the target tree,
so with `torchrun` each rank that calls `start()` is picked up; MFU sums FLOPs
over ranks and divides by the combined peak of their GPUs. Rank and world
size come from `RANK`/`LOCAL_RANK`/`WORLD_SIZE`.

The socket is owner-only: run calibrate as the same user (or root). In
Kubernetes, share an `emptyDir` between trainer and sidecar and run both with
the same UID — see `deploy/kubernetes/sidecar-example.yaml`.

Forked DataLoader workers inherit the hook object but never publish or remove
the parent's socket. The last 64 events are replayed to a newly connected
watcher, so attaching mid-run shows data immediately. A watcher that cannot
keep up is disconnected rather than ever blocking the training loop.

## Protocol (v1)

Newline-delimited JSON over a Unix stream socket, server → client only.

```json
{"v":1,"type":"hello","pid":4242,"rank":0,"world_size":8,"framework":"pytorch",
 "device":"cuda:0","sync":"step","hook_version":"0.4.0"}
{"v":1,"type":"step","pid":4242,"rank":0,"step":17,"t_end_ms":1760000000000,
 "step_s":0.412,"data_s":0.051,"compute_s":0.301,"optimizer_s":0.042,
 "tokens":65536,"samples":32,"flops":3.1e15}
```

| Field | Meaning |
|---|---|
| `step_s` | wall time from the previous step's end to this step's end (includes data wait, not checkpointing or evaluation) |
| `data_s` | gap between the previous step's end and this step's start |
| `checkpoint_s` | time spent saving a checkpoint before this step; not part of `step_s` or `data_s` |
| `compute_s`, `optimizer_s` | phase times (only with `sync="phases"`) |
| `flops` | model FLOPs performed in this step |

Readers ignore unknown fields and message types, and messages with a newer `v`.

Any program that speaks this protocol works with calibrate; a Rust trainer (Burn on
Metal) does. Send `"framework"` in the hello message, so that calibrate does not
suggest PyTorch settings to it.
