# Catching performance regressions in CI

A change that makes training 20% slower rarely fails a unit test. This check
does: it runs a short training job under `calibrate run` and compares it with a
recording you committed.

It needs a runner with the GPU you care about (usually self-hosted).

```yaml
name: training performance
on: [pull_request]
permissions:
  contents: read

jobs:
  performance:
    runs-on: [self-hosted, gpu]
    steps:
      - uses: actions/checkout@v7
      - uses: PrajwalAmte/Calibrate@v0.4.0
        with:
          command: python train.py --max-steps 300
          baseline: perf/baseline.jsonl
          max-regression: "10"
          cost-per-hour: "2.49"
```

> **Self-hosted runners run the pull request's code on your machine.** Do not
> use them for pull requests from forks of a public repository.

The job summary shows the comparison table, and the artifact holds the HTML
report and the new recording.

**First run.** With no baseline file the check records and passes. Download
`current.jsonl` from the artifact and commit it as your baseline. Recordings
contain the runner's hostname; remove it first if your repository is public.

**What is compared.** Samples per second, because padding cannot inflate it;
tokens per second if samples are not reported; MFU only if neither is, and
never between different kinds of MFU. Runs on a different GPU type or GPU
count are never judged against each other: the table is still shown, but the
check fails and asks for a baseline from the same hardware. If nothing is
comparable the check fails instead of passing silently.

**Keeping it stable.**

* Run at least 60 seconds, and at least a few hundred steps: the first steps
  include compilation.
* Fix the seed, the batch size and the data, and use a dedicated GPU.
* Start with `max-regression: "10"` and tighten it once you have seen how much
  your runs vary.
* Re-record the baseline when the hardware, driver or model changes.

## A model server

The check can also load-test a server that an earlier step started. Give it the
options of [`calibrate load`](load.md) instead of a command:

```yaml
      - run: ./start-server.sh          # returns when the server is ready
      - uses: PrajwalAmte/Calibrate@v0.5.0
        with:
          load: --url http://localhost:8000/v1 --concurrency 1,8,32
          baseline: perf/load.json
```

The baseline is `current.json` from the artifact. It holds the server's address in
`url`; remove that field first if your repository is public. [What is compared](load.md#comparing-two-runs).

## Without GitHub Actions

```bash
calibrate run --record current.jsonl -- python train.py --max-steps 300
calibrate compare perf/baseline.jsonl current.jsonl --fail-on-regression 10
```

| Exit status | Meaning |
|---|---|
| 0 | within the limit |
| 3 | slower than allowed |
| 1 | could not compare (missing file, nothing comparable) |
