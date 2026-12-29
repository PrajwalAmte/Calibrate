# Load tests

`calibrate load` keeps a fixed number of requests running on a model server, measures
the replies, and names what limits the server. It works with any server that has an
OpenAI-compatible API, such as vLLM, SGLang, llama.cpp or Ollama.

```bash
calibrate load --url http://localhost:8000/v1 --concurrency 1,8,32
```

Only test servers that you may put under load. If the server needs a key, put it in
the `CALIBRATE_API_KEY` environment variable.

## What is measured

| Figure | Meaning |
|---|---|
| First token (`ttft`) | from sending a request until its first text arrives |
| Time per token (`itl`) | mean time between tokens after the first, per request |
| Tokens/s | tokens of all replies together, per second |
| $/1M tokens | `--cost-per-hour` divided by the tokens per hour. Counts reply tokens only |
| GPU | busy time, memory, power, and with GPM or DCGM the tensor cores and memory bandwidth |
| Server | requests running and waiting, and KV cache in use, from the server's `/metrics` page |

GPUs are read when the server runs on the same machine. Those that stay idle during
the test are left out; choose them yourself with `--gpus`. The server's own figures are
available from vLLM, SGLang, and llama.cpp started with `--metrics`.

The **best level** is the fewest requests at once that reach 95% of the best
throughput, within the error of the measurement. More load than that mostly makes each request slower.

## How the test is kept honest

* **No prompt is sent twice.** Prompts are random words that differ from the first
  word on. Servers remember the beginnings of earlier prompts, so repeated ones would
  look faster than new ones.
* **Prompts have the length you asked for,** as counted by the server. Two short
  requests before the test show how many tokens its chat template adds.
* **Requests do not run in step.** Before each level is measured, every user sends one
  request with a reply of a different length. Otherwise all new prompts would reach
  the server at the same moments.
* **The load stays constant until the last measured request is finished.** The
  requests still running then are cut off.
* **Tokens are counted by the server,** because one piece of a stream can hold several.
  A server that does not count is reported as such.
* **p95 needs at least 20 requests.** With fewer it is marked `~`.

## What limits the server

The first cause that applies is reported:

| Finding | Seen from | Fix |
|---|---|---|
| Requests fail | more than 1% of them | the server's log, or less load |
| GPU too hot, power-capped or faulty | throttle reasons for half of the highest level | cooling, power limit, another machine |
| KV cache is full | cache at 95% or more while requests wait | more memory for the cache, quantized weights, another GPU |
| Reading prompts keeps the server busy | prompts read one by one would fill 80% of the time | prefix cache, shorter prompts, another GPU |
| Requests wait in line | the server's queue, or else a first token that takes 3 times as long and 30% of the request | the server's limit, or another server |
| No limit reached | throughput still rose by 10% at the last level | test higher levels |
| Memory bandwidth limits the GPU | memory busy, tensor cores idle (needs GPM or DCGM) | quantized weights, a GPU with faster memory |
| The GPU waits for the server software | throughput stopped rising with the GPU less than 60% busy | the server's CPU use |
| The GPU, or the server, is at its limit | throughput stopped rising, and nothing above applies | a smaller model, another GPU |

## Limits of the test

* Every request has the same length, and there is always the same number of them. Real
  users come and go, so expect slower first tokens at the same throughput.
* The test runs from one machine, and opens a new connection for every request, as
  separate users would. Over a network, both are part of every first token. calibrate
  says how much that is when it matters.
* Models that think before they answer need the default `--api chat`: in the other API
  some servers, such as Ollama, hide the thoughts, so nothing can be timed.
* Servers without `ignore_eos` can end a reply early. calibrate says so
  when it happens; do not compare such a run with one of full-length replies.
* On macOS, GPU figures cover the whole machine, not only the server.

## Comparing two runs

```bash
calibrate load --url http://localhost:8000/v1 --save before.json
# change the model, the runtime or a setting
calibrate load --url http://localhost:8000/v1 --save after.json
calibrate compare before.json after.json --fail-on-regression 10
calibrate report after.json
```

The gate looks at tokens per second, first token and time per token (medians), and
answered requests, at every level that both runs have. The worst change counts. A
difference counts only when it is larger than the noise within the two runs (their 95%
confidence intervals do not overlap). Runs with other request lengths or on other GPUs
are shown but not judged, and the gate fails.
