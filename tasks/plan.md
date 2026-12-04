# Learning and implementation plan

Date: 2026-12-02. Source requirements: the user's supplied portfolio-project brief. Task tracking: [todo.md](todo.md).

## Scope and current state

The authorized first task is inspection, prerequisites, architecture/lifecycle explanation and an initial plan. It is complete with [architecture.md](../docs/architecture.md) and [environment-and-setup.md](../docs/environment-and-setup.md). All later work below is planned, not implemented. Core inference files and upstream examples/benchmark remain unchanged. No timings or optimization outcomes have been measured.

Update 2026-12-03: the user authorized a CPU-side scheduler/cache exercise after the conceptual walkthrough. It is implemented and executed with six passing tests; see [the CPU lab](../docs/cpu-scheduler-lab.md). This supplements step 1 below without requiring a GPU. The GPU setup, inference baseline and optimization stages remain pending.

Keep upstream MIT attribution and repository identity. The portfolio contribution will be a reproducible investigation and one measured improvement, selected after the baseline.

## Sequence and decision gates

Approved addition, 2026-12-03: implement [the T4 compatibility specification](../SPEC-t4-compatibility.md) on `feature/t4-compatibility` before GPU baseline work. In order: (1) independent attention/cache tests and an opt-in backend, (2) FP16/eager/single-GPU configuration guards and regression tests, (3) pinned Colab setup plus a smoke/reference validation entry point. Local verification uses recorded CPU PyTorch; actual T4 checks are explicitly pending until the user runs the supplied entry point. Scheduling policy remains unchanged. Compare this execution path only with itself in later performance experiments.

1. **Learn the request path.** Read `Sequence`, `LLMEngine.add_request/step`, `Scheduler.schedule/postprocess`, then the model runner and attention. Follow one prompt through prefill, first output, decode and finish. Acceptance: explain the lifecycle and distinguish token IDs from computed KV positions. Existing architecture notes support this exercise.
2. **Establish a viable execution host.** Current host has AMD integrated graphics; use a compatible Linux NVIDIA GPU host. Verify one-GPU CUDA/NCCL/BF16 visibility before resolving packages. No cloud resource is provisioned by this plan.
3. **Pin and smoke-test the stack.** Create validated exact dependency/build pins and an immutable model revision. Reproduce a coherent eager-mode completion from a fresh environment. Record setup failures as evidence. Do not change scheduler/cache behavior to complete setup.
4. **Build the smallest trustworthy benchmark.** Start with the single-request workload in the setup notes. Use a driver around existing engine methods, not a rewrite of the engine. Verify metric boundaries, first-token detection, actual counts, percentile computation, cache state and JSON/CSV output before adding load.
5. **Expand the baseline.** Add short concurrent, long-prompt concurrent, shared-prefix and mixed workloads. Save exact prompt IDs, sampling settings/seeds, arrival times, engine budgets and cold/warm policy. Distinguish number submitted, number queued, number running and concurrency cap; a batch size alone does not describe an arrival process. Test graph mode separately, then freeze the execution mode used for comparisons. Record failures and unavailable metrics explicitly.
6. **Study scheduling and KV behavior.** Trace queue lengths, prefill/decode decisions, scheduled tokens, block allocation/reuse, preemption and release. Use read-only observers first; add minimal instrumentation only if required and quantify its overhead. Write `docs/scheduler-and-kv-cache.md` from traces. Add focused scheduler/cache tests before changing behavior.
7. **Compare three candidate improvements.** Only after baseline evidence, compare three alternatives with problem, existing behavior, benefit, downside, difficulty and a proving workload. Potential areas are priority scheduling, admission/backpressure, and cache-aware scheduling; these are areas for later evaluation, not selected features. Choose one feature and predeclare its hypothesis, throughput/latency tradeoff threshold, correctness invariants and success benchmark before implementation.
8. **Implement one minimal change.** Add failing focused tests first, preserve defaults unless intentionally changed, and keep a baseline revision runnable. Add integration checks on the GPU host.
9. **Compare and report.** Run identical frozen workloads against baseline and modified commits on the same GPU/software/model, with repeated runs and a controlled run order. Write `docs/results.md`: methodology, hardware, model, configuration, raw artifact links, before/after, variability, interpretation, limitations and negative results. Preserve the raw observations even if the hypothesis fails.

Gates: a verified host precedes a supported dependency lock; correct metric capture precedes baseline claims; measured baseline and scheduler/cache traces precede feature comparison; feature comparison and selection precede implementation. The user's first-task boundary ends before step 2 execution. There is no selected optimization yet.

## Benchmark contract for the later suite

Every run needs an ID, source commit/dirty diff, hardware and software manifest, model/tokenizer revisions, resolved engine/sampling config, seeds, exact input workload, mode (eager/graphs), warmup policy, cache state, arrival policy and timing boundaries. Keep raw per-request timestamps and aggregate JSON/CSV. Use actual generated tokens and completed requests for throughput numerators; define the common measurement interval. Distinguish startup time from warm runtime.

Required fields: requests/sec, output tokens/sec, TTFT, end-to-end latency, p50/p95 latency (label TTFT vs end-to-end), prompt/generated counts, concurrency, device/PyTorch GPU memory and cache reuse where observable. Missing observations must be null/unavailable with a reason, not invented zeros. Failed or rejected requests must remain in artifacts and be counted explicitly. Record percentile method, number of repetitions and observer overhead.

| Workload | Purpose | Initial shape to refine after memory checks |
| --- | --- | --- |
| Single interactive | Verify latency/counters | 128 prompt / 64 output tokens, concurrency 1 |
| Concurrent short | Batching throughput and queue delay | 128 / 64, sweep concurrency 1, 4, 8, 16 |
| Concurrent long prompt | Prefill cost and decode interference | 2048 / 128, after raising/validating context and token budgets |
| Shared prefix | Exact full-block reuse | At least 512 identical prefix token IDs, fixed suffix lengths; separately cold, warmed and simultaneous arrivals |
| Mixed short/long | Head-of-line delay and preemption | Explicit seeded mix and arrival schedule; report per-class tail latency as well as aggregate throughput |

All these shapes are proposed experiments, not measured capacities. Long workloads require prompt-plus-output limits and allocated-block checks; do not run them using the 1024-context diagnostic config unchanged.

## Risks and unresolved decisions

| Risk | Implication | Next evidence needed |
| --- | --- | --- |
| Current host lacks detected NVIDIA GPU | Inference blocked locally | Access to a compatible GPU host; no instance purchase required for current task |
| Unpinned compiled dependencies | Install/runtime incompatibility | One tested stack, exact locks, build provenance, clean reproduction |
| Warmup and KV pool consume substantial memory | Startup OOM or too few usable blocks | Peak memory and allocated block count under chosen budgets |
| No upstream tests or complete latency API | Silent measurement/correctness errors | Counter/timestamp checks and focused tests around existing behavior |
| Graph padding/buffer bounds and context validation | Configuration-specific failures | Separate eager/graph smoke tests and boundary tests |
| Prefix state persists within process | Biased baseline/comparison | Explicit cold/warm policy and reuse counters |
| Offline batch and real arrivals differ | Invalid interactive latency claims | Single control-loop arrival driver and documented clock boundaries |
| Instrumentation distorts small-model runtime | Apparent feature benefit may be observer cost | Observer-on/off comparison and identical instrumentation across variants |

Next practical step: arrange access to the execution host, record its inventory, then perform the pinned setup and eager smoke run. No dependency version tuple, absolute minimum VRAM, benchmark result or optimization benefit is claimed as validated today.
