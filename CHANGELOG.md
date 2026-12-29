# Changelog

All notable changes are documented here. The JSON output formats are
versioned separately (see `docs/json-schema.md`).

## [Unreleased]

### Added

- `calibrate load` tests a running model server (vLLM, SGLang, llama.cpp, Ollama or
  anything else with an OpenAI-compatible API) at several numbers of requests at once.
  It measures the time to the first token, the time per token, throughput and cost,
  and names what limits the server, from the replies, the GPU's counters and the
  server's own figures. See `docs/load.md`.
- `report`, `compare` and the website's viewer open saved load tests, and the GitHub
  Action can run one with its new `load` input.
- A website with demo reports: https://prajwalamte.github.io/Calibrate/.
- A web planner: `calibrate plan` in the browser, at
  https://prajwalamte.github.io/Calibrate/plan/. It runs the same code as the
  command line. Its prices are a list refreshed every six hours.
- A report viewer: open a recording in the browser, at
  https://prajwalamte.github.io/Calibrate/viewer/, and get the same page as
  `calibrate report`. The file is not uploaded.
- `calibrate prices` saves current cloud GPU prices to a file for
  `plan --prices-file`.

### Changed

- `--help` is shorter and groups the options: target, recording and exporting,
  and the global ones.
- `bench` lists only the runtimes that can run the model, unless you name others.
  A runtime that fails shows the reason instead of only its name.
- `bench` stops with an error when it does not know the model's format, and
  before it measures anything when the `--compare` file cannot be read.
- `bench` no longer shows a memory figure for llama.cpp. The old one was read after
  the process had ended.
- The message of a failed `compare --fail-on-regression` says that a figure got worse,
  because it can now be a latency.

### Fixed

- `bench --compare` called it an improvement when a runtime newly ran out of memory.
  It is a regression now.
- `bench --runtimes metal-gemv` ignored `--timeout` and reported 0 MiB.
- `plan` ignored the weights next to a `config.json` given by its path, and
  estimated the model's size instead.
- `plan` did not explain the `low-rel` mark in its table.
- A `--record` file that could no longer be written was not mentioned. Now there is
  a warning.
- `plan` recommended Vast.ai machines that had failed Vast.ai's own tests, such
  as an RTX 4090 at $0.07 per hour running at a tenth of its speed. Only verified
  machines are listed now.
- `plan` never listed large GPUs from Vast.ai, because a reply holds only the 64
  cheapest offers. It now asks for each class of card, so A100, H100 and H200
  offers appear.
- `plan` listed RunPod cards that cannot be rented, often at a placeholder price
  of $0.50 per hour, and sometimes recommended one. RunPod sends a price for both
  of its clouds even when only one sells the card.
- `plan` recommended RunPod cards that were sold out. They are still listed,
  marked as unavailable, but no longer recommended. `--availability now` hides
  them.
- `plan --budget` recommended a GPU of unknown speed when everything with an
  estimate was over budget. It now says that nothing fits.
- Charts in reports were empty, with "NaN" on the axis, when their highest value
  was just below a power of ten, such as 9.7 GiB or 97 samples per second.

## [0.4.0]

### Changed

- The default MFU target fits the GPU: two thirds of what a healthy card holds in
  a pure matrix multiply, at most 45 %. It is lower on T4 (18 %), L4 (29 %), L40S
  (31 %), H100 PCIe (32 %), A10G (37 %) and H200 (44 %), and unchanged elsewhere.
  45 % was out of reach for a T4, so a perfect job still showed at least a third
  of its cost as waste. Reported waste drops on these cards; `--target-mfu 45`
  brings the old figures back. JSON adds `target_mfu_source`.

### Added

- A power limit below the card's default is reported, as a warning and, when
  nothing worse is found, as the main finding. A rented H100 limited to 525 W of
  700 W used to show no problem at all. JSON adds `gpus[].power_limit_default_w`,
  metrics add `calibrate_gpu_power_limit_default_watts`.

### Fixed

- Healthy cards were reported as "power capped" under heavy load, which pulls
  every card to its power limit. It is now a finding only when the limit was
  lowered or the clock drops further than on a healthy card.

## [0.3.2]

### Fixed

- Measured MFU was too high for models whose embedding table is not also their
  output layer, because the table was counted as if it were multiplied. Checked
  against PyTorch's own FLOP counter: 2.05x too high for a MiniLM-shaped
  classifier, 1.27x for a BERT-base-shaped one. Models with tied weights, such
  as GPT-2, change by about 1 % or less. MFU recorded with earlier versions is
  not comparable for the affected models.
- `examples/train_with_hook.py`, the reference for `scripts/gpu-validation.sh`,
  made the same mistake and left out attention.

## [0.3.1]

Fixes wrong or misleading findings, mostly for checkpointing, evaluation,
mixture-of-experts models, offloading and multi-GPU Trainer runs. The JSON
schemas only gain fields and two `bottleneck` values.

### Changed

- `calibrate compare` no longer judges throughput between runs on a different
  GPU type or GPU count. The table is still shown, but `--fail-on-regression`
  (and the GitHub Action) fails with a clear message instead of passing or
  failing on numbers from different hardware. The JSON output adds
  `gate_skipped` with the reason.
- Declared FLOPs above the GPUs' peak are ignored with a warning, and MFU comes
  from GPU counters. They used to be capped and shown as a measured 100 %.
- Without the hook, the input pipeline is called the *likely* bottleneck and no
  gain is quoted: offloading to CPU memory or disk looks the same to counters.

### Added

- Wall-clock time (hook only): how much of the session went into training
  steps, checkpointing and other work, in the live view, summary, report,
  `compare`, JSON (`wall_clock`) and metrics (`calibrate_wall_clock_ratio`).
  A new finding, `time_outside_steps`, is raised above 20 %. Evaluation and
  generation used to be left out without a word.
- Finding `idle_in_steps`: batches arrive on time but the GPU is mostly idle
  within each step, as with offloaded models.
- Memory bandwidth in the live view, summary, report and `compare`.
- Hook: `hook.checkpoint()` and the `checkpoint_s` field.

### Fixed

- Saving a checkpoint was reported as waiting for data, with advice to add
  DataLoader workers. `calibrate run` now times `torch.save` and safetensors'
  `save_file`; the Trainer and Lightning callbacks no longer count saving or
  evaluation as data wait.
- `calibrate_hook.start(model=...)` counted every expert of a mixture-of-experts
  model, about 10× the real work for a 35B model with 3B active. It now warns and
  derives nothing. `calibrate run` also recognises more of these models.
- With several GPUs, the Trainer callback reported the tokens of all processes
  from each one, multiplying throughput and MFU by their number. After resuming
  from a checkpoint, its first step claimed all earlier tokens.
- A GPU over 60 % busy was never reported as limited by memory bandwidth.
- `compare` printed "better" or "worse" next to figures it said were not judged
  because the GPUs differ. Cost per token is still judged.

### Internal

- Rate limits (the `run` status line, OTLP pushes and OTLP failure warnings)
  share one `Throttle` helper that takes the time as an argument, so they are
  tested without sleeping.

## [0.3.0]

Measure a training job without changing its code, share the result, and catch
slowdowns in CI. The `watch` and `plan` JSON schemas are unchanged.

### Added
- `calibrate run -- <command>`: measured step times and MFU with no training
  code changes (plain PyTorch, Hugging Face Trainer, Lightning, `torchrun`,
  `torch.compile`). Passes through the job's output, signals and exit code, and
  prints a summary when it ends.
- `calibrate report`: a self-contained HTML report of a recorded session
  (also `calibrate run --report FILE`).
- `calibrate compare`: two sessions side by side, as text, Markdown or JSON,
  with `--fail-on-regression PCT` (exit status 3).
- A GitHub Action that fails a build when training throughput regresses
  (`docs/ci.md`).

### Fixed
- Attaching to a job that had been running for a while could disconnect the
  watcher (macOS sockets hold only 8 KiB) and then re-count the same steps.
- Hook events are read continuously, so fast steps cannot overflow the socket
  and a job's last steps are no longer lost when it exits.
- The end-of-session summary shows the measured time split.

### Security
- `serde_json` 1.0.157 (RUSTSEC-2026-0649, RUSTSEC-2026-0650). Released
  binaries were not affected: both need the `raw_value` feature, which
  calibrate does not enable.

## [0.2.2]

Security and maintenance release: no new features, and the JSON schemas are
unchanged. The 0.2.1 binaries contain the dependency versions listed below.

### Security
- `url` 2.5.9: RUSTSEC-2026-0592, a stack overflow in `Url::origin()` on
  crafted nested `blob:` URLs.
- `tokio` 1.54.1: RUSTSEC-2026-0386, `AsyncFd` I/O-safety unsoundness.
- `hyper` 1.12 and later no longer depend on the unmaintained `pin-utils`
  (RUSTSEC-2026-0441).
- `chrono` (RUSTSEC-2026-0543, unmaintained, no fix) was replaced by `jiff`.

### Changed
- `chrono` was replaced by `jiff` for report timestamps. JSON stays RFC 3339
  (`...Z`), and baselines saved by `bench --save` in older versions still load.
- Removed the direct `parking_lot` and `crossterm` dependencies (the standard
  library mutex is used; the terminal comes through `ratatui::crossterm`, so its
  version always matches ratatui's). `parking_lot` 0.13 needs Rust 1.95, above
  our 1.88 minimum.
- `libloading` 0.8 → 0.9 and all other compatible dependency updates. Cargo now
  prefers versions that fit the supported Rust version.
- The `calibrate-hook` package declares its license as an SPDX expression and
  ships the license file (the old table form stops working in 2027).

### CI and release
- Security advisories are checked daily and on dependency changes
  (`advisories.yml`) instead of blocking every pull request.
- GitHub Actions updated to current majors (Node 24 runtime): checkout 7,
  upload-/download-artifact 7/8, attest-build-provenance 4 (storage records
  disabled: they need an extra permission), action-gh-release 3,
  build-push 7, login 4, setup-buildx 4, setup-qemu 4, metadata-action 6,
  setup-python 7, rust-cache 2.9, cargo-deny-action 2.1.4. Dependabot now
  groups Actions into one PR.
- macOS jobs moved from the deprecated `macos-14` runner to `macos-15`; the
  Python 3.9 hook job is pinned to Ubuntu 24.04 (3.9 is unavailable on 26.04),
  and no matrix cancels its siblings when one job fails.

## [0.2.1]

Found by running calibrate on a real fine-tuning job (`evidence/calibrate/`).

### Fixed
- MFU percentiles and the session peak mixed busy-time readings from before the
  hook's first steps with measured MFU (a run measuring 7.8% showed "peak 54.1%,
  p95 29%"). Statistics now restart when a better source appears and ignore
  worse ones.
- "Erratic steps" fired on steady jobs because the first, slow warm-up step
  dominated the coefficient of variation (CV 1.28 on a fixed-length job with
  45 ms steps). Warm-up steps are excluded, and erratic now uses a robust spread
  plus the share of time lost to long steps.
- Erratic-step advice listed variable sequence lengths even when tokens per
  step were constant; it now says so and names the measured cause.
- PyTorch- and CUDA-specific advice (e.g. `PYTORCH_CUDA_ALLOC_CONF`) was shown
  on Apple GPUs and to non-PyTorch jobs. Advice now follows the device and the
  framework the hook reports.
- "Throttle: none" was shown (and exported as 0) on macOS, which cannot report
  throttling. Throttle is now `null` / N/A when unknown, also when NVML fails.
- The live view said "measured by the Python hook" for any hook; it now says
  "training hook". The header's "source" became "GPU counters" so it is not
  confused with the MFU source, which now reads "MFU (measured)".
- The optimizer bar used dark blue, unreadable on dark terminals.
- The session summary broke words at the terminal edge; it now wraps on words.
- `plan` printed "0.00B tokens" and "0.02B parameters" for small jobs; counts
  now use K/M/B. Apple GPU listings no longer include the 0.75 GiB CUDA context,
  and the overhead row is labelled "Runtime + allocator".

### Added
- Samples/s in the live view, the padding-proof throughput figure.
- Docs: count non-padding tokens for meaningful MFU; plan for a local machine
  with a `--prices-file`.

### Schema notes
- `gpus[].throttle` may now be `null` (it was always an object). This brings it
  in line with the documented "unavailable is null" rule; `schema_version` stays 1.
- New `steps` fields: `robust_cv`, `stall_time_pct`, `tokens_cv`.

## [0.2.0]

### Fixed
- `watch --pid` could not be combined with any option (`--cost-per-hour`,
  `--interval`, `--output`, …); the README's own examples failed.
- The live TUI could not be quit: raw mode swallowed Ctrl+C and all keys were
  discarded. `q`, `Esc` and Ctrl+C now quit; the terminal is restored on panic.
- `plan` ignored sequence length (one token per row), reporting minutes and
  `$0.00` for multi-hour jobs. It now uses `--seq-len`, recomputation-aware
  FLOPs and multi-GPU scaling.
- Parameter counts used `12·L·h²`, ignoring GQA, gated MLPs and embeddings
  (Qwen2.5-7B came out as 4.3B). Exact counts now come from Hub/safetensors
  metadata, with an architecture-aware formula (including MoE) as fallback.
- Gated Hugging Face models failed (no token support); 401 was reported as
  "not found". `HF_TOKEN` is supported and gated repos still resolve.
- Multi-GPU listings summed VRAM across GPUs and priced 8-GPU instances
  against one GPU's speed. Fit is now per GPU (sharded only with DeepSpeed);
  speed scales with GPU count.
- macOS reported CPU as 0, which classified idle GPUs as "100 % CUDA sync" and
  recommended removing `.item()` calls. macOS now has real process CPU and
  missing metrics are N/A.
- The GPU spec database URL was a placeholder, and the fetch was blocking with
  no timeout. It now has a 3 s timeout, back-off, offline mode, validation and
  merges with the built-in table.
- A command line with a multi-byte character at byte 80 crashed discovery.
- Ordinary Linux login sessions were detected as containers.
- Idle GPUs counted as zero waste; they now count as full waste.
- Multi-GPU samples were mixed in one window (MFU, leak detection and "step
  time" were wrong); "step time" was actually the sampling interval.
- NVML's real H100 name ("H100 80GB HBM3") was not recognised, and an RTX 3090 Ti or an
  A100 could match the 3090 or A10 spec. RTX 30-series peaks were FP32 numbers
  (half the tensor rate).
- Clock ratio used max clock instead of the spec's boost clock.
- `bench` subprocesses ignored `--warmup`/`--iterations`, had no timeout,
  classified any CUDA error as OOM, reported calibrate's own RSS as model
  memory, and llama.cpp results were 100 copies of an average.
- Watching an exited (zombie) process continued indefinitely on macOS.

### Changed
- MFU is labelled by source: measured (hook), tensor-core activity
  (GPM/DCGM) or a busy-time upper bound. A busy GPU is never called "well
  optimized".
- The time breakdown is labelled measured or inferred; heuristic classes were
  renamed to what they actually detect.
- Recommendations quote expected gains only where they follow from data.
- The `candle` bench runtime was removed: it did not run the model. The Metal
  GEMV kernel test is opt-in (`--runtimes metal-gemv`) and labelled synthetic.
- RunPod Community Cloud listings are no longer mislabelled as spot.
- TLS via rustls (no OpenSSL); MSRV corrected to 1.88; `Cargo.lock` committed.

### Added
- Process-tree support: DataLoader workers and torchrun/DeepSpeed ranks.
- NVML GPM and DCGM profiling sources (`--metrics-source`).
- Python training hook (`python/`) with HF Trainer and Lightning callbacks.
- Device mode (`--gpus`), `--duration`, `--record`, `--record-raw`,
  `--replay`, `--target-mfu`, `--output none`, SIGTERM handling.
- Prometheus endpoint and OTLP/HTTP exporter.
- Versioned JSON schemas, structured logs (`--log-format json`).
- Config file, offline mode, proxy support, price cache, `--prices-file`.
- `transformers` bench runtime; `--input-shape`, `--seq-len`, `--timeout`.
- GPU imbalance (straggler) and optimizer-heavy bottlenecks; leak detection
  requires sustained, significant growth.
- New GPUs: L4, L40, L40S, H100 NVL, H200, GH200, B200, RTX 5090/5080,
  RTX 3090 Ti, 4080/4070 Super, RTX A4500, RTX 4000 Ada (+SFF).
- CI on Linux x86-64/ARM64 and macOS, MSRV check, cargo-deny, Python tests,
  strict smoke test; releases with glibc 2.17 builds, checksums, provenance
  attestations and a multi-arch container image.
- Kubernetes DaemonSet, sidecar and PodMonitor manifests; Dockerfile.
- Binary-level tests, replayable trace fixtures, and a real-GPU validation
  script.

## [0.1.0]
- Initial release: `watch`, `probe`, `bench`, `plan`, `diagnose`.
