# Project outcomes and evidence roadmap

Updated 2026-12-07. Owner: [Saiprathap](https://github.com/Saiprathap123).

These are the six target outcomes specified by the project owner. They are not a list of already completed accomplishments. A result becomes a portfolio claim only when its corresponding implementation, tests and evidence exist.

## Target outcomes

| Target | Required evidence | Current position |
| --- | --- | --- |
| Study and extend the full runtime, from prompt ingestion through tokenization, prefill, decode, scheduling and GPU execution | Source-linked architecture explanation, an executed model smoke run and a traced runtime example | Architecture mapped; CPU exercises executed; full GPU model validation pending |
| Run hands-on experiments with continuous batching, scheduling, KV-block allocation, request admission and preemption | Tests and traces showing state transitions, capacity checks, sharing and preemption/resume | Six CPU tests and one saved three-request trace exist; GPU behavior still to observe |
| Benchmark TTFT, ITL, end-to-end latency, throughput, concurrency, cache behavior and GPU memory | Validated observers, raw request/step records, JSON/CSV aggregates and an environment manifest | Benchmark suite pending; no measured inference numbers |
| Compare single-request, concurrent, mixed-length, long-context and shared-prefix workloads | Frozen workload definitions, actual token counts, arrival policy, cold/warm cache policy, repeated run artifacts | Workload classes planned; GPU capacity limits and configurations not yet validated |
| Explain behavior under increasing concurrency and KV pressure | Scheduler/cache traces aligned with per-class latency, throughput, allocation, reuse and preemption observations | CPU mechanisms exercised; load-dependent GPU evidence pending |
| Implement and evaluate a scheduler optimization using reproducible before/after workloads | Three-option comparison, selected hypothesis and guardrails, tests, minimal policy change and identical-workload results | Optimization not selected until the baseline exists |

## Next deliverable: validated T4 execution

Use the existing [T4 compatibility branch](https://github.com/Saiprathap123/nano-vllm-inference-lab/tree/feature/t4-compatibility) and its [Colab validation procedure](https://github.com/Saiprathap123/nano-vllm-inference-lab/blob/feature/t4-compatibility/docs/colab-t4.md). Local test evidence at `2327ac3`: 18 passing tests, including CPU attention comparisons, a tiny-model weight-loading/reference check, and smoke-run failure reporting. This is not a claim that Qwen3-0.6B ran on the T4.

Completion evidence: a retained smoke JSON recording the actual GPU and software environment, pinned model revision, FP16 attention/reference checks, chunked/shared-prefix behavior, nonempty bounded completion and clean teardown. Review the generated response for coherence. Any failing test remains a failure to investigate.

The T4 compatibility path uses a different execution backend from upstream. It is preparation for the systems project and does not count as the final scheduler optimization. Later comparisons must keep that backend and dtype fixed.

## Then: a trustworthy benchmark driver

Build the first slice around one request before adding load. Observe token production around the engine's existing single control loop rather than using the final `generate()` return as a first-token timestamp. Keep references to requests after they finish so completion timing is retained.

Acceptance criteria:

- TTFT includes queue waiting; ITL is derived from successive token-production observations; end-to-end timing has an explicit completion boundary. State whether tokenization and text decoding are included.
- Throughput numerators use actual completed requests and generated output tokens over a defined wall-clock interval. Percentile method, sample count and workload class are recorded.
- Raw per-request and per-step evidence reconciles with aggregate JSON/CSV. Missing observations are unavailable with a reason; failed, rejected or incomplete requests remain visible.

Record startup separately. Test timestamp/count/percentile logic and check observer overhead before treating the output as a baseline.

## Workloads and pressure study

Start small, then increase concurrency and context within verified capacity. Save exact tokenized inputs, requested output bounds, random seeds, arrival schedules, engine budgets and actual generated lengths.

| Workload | Question |
| --- | --- |
| One interactive request | What are warm first-token, decode-gap and completion costs without competing requests? |
| Concurrent short requests | How do batching and queue waiting change throughput and per-request latency? |
| Concurrent long prompts / long context | How do prefill cost, attention context and KV occupancy affect active decode requests? |
| Shared-prefix requests | How much exact prefix state is reused, and how do cold/warm runs differ? |
| Mixed short and long requests | Which request classes bear the latency cost, and how does that trade against aggregate throughput? |

Align scheduler decisions with queue sizes, prefill/decode phase, scheduled tokens, used/free/shared blocks, initial prompt reuse and preemption/recomputation. Define the cache-hit denominator before exporting a rate. A count of queued requests is not the same as GPU batch membership or an arrival-rate specification.

Deliver `docs/scheduler-and-kv-cache.md` from observed traces, including head-of-line behavior, prefill priority and pressure-induced preemption. Distinguish what the source permits from what the workload actually triggered.

## Select and evaluate one scheduler change

Compare three candidate changes only after identifying a measured problem. Each comparison must name existing behavior, intended benefit, likely downside, implementation difficulty and a proving workload. Possible areas remain priority-aware scheduling, admission/backpressure, and cache-aware scheduling; none is selected here.

Predeclare the target request class/metric, workload, required improvement and acceptable throughput/regression bound. Do not choose numerical thresholds by looking at a modified engine's results.

Implement the selected policy with failing tests first. Preserve a runnable baseline commit and identical observers. Compare baseline and modified engines under the same model, runtime, dtype, backend, GPU and saved workloads, with repeated runs and a controlled execution order.

Deliver `docs/results.md` with methodology, hardware, model/configuration, artifact links, before/after measurements, variability, per-class tradeoffs, limitations and negative results. No speedup is claimed if the evidence does not support it.

## Repository presentation and provenance

The default README presents this lab's work and status. Upstream engine authorship, MIT attribution and baseline revision remain explicit. Future commits should use the owner's GitHub identity; inherited history is retained as provenance rather than rewritten to imply the original engine was built here.

The project remains in progress until execution, benchmark and optimization evidence support the target outcomes above. See [the detailed plan](../tasks/plan.md) and [task checklist](../tasks/todo.md).
