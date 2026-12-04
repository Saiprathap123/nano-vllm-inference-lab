# Task checklist

Status as of 2026-12-02. Subsequent phases are a plan, not authorization to bypass the user's current inspection-only scope.

Update 2026-12-03: the user authorized execution of the CPU scheduler/cache exercise. This expands the initial scope to that exercise; GPU inference and the final engine improvement remain pending.

- [x] Inspect upstream at a recorded commit, map all modules and request lifecycle.
- [x] Document inference vocabulary, prerequisites, local hardware and viable model/GPU target.
- [x] Create a staged plan and identify unknowns without changing core logic.
- [x] Run the real CPU scheduler/cache logic with synthetic tokens; verify batching, chunking, admission capacity, shared references and preemption/resume with six tests. Save the trace and reproduction instructions.

## Approved T4 compatibility checkpoint (2026-12-04)

- [x] Implement an opt-in PyTorch attention backend, explicit FP16/eager/single-GPU guards, and a Colab smoke/reference validation runner on `feature/t4-compatibility`.
- [x] Exercise attention and tiny-model numerical comparisons on CPU; retain the original scheduler/cache tests. Document precision tolerances and local test limitations.
- [ ] Execute the FP16 attention tests and pinned Qwen3-0.6B smoke/reference checks on the user's Colab T4. Save the resulting JSON before claiming GPU validation or collecting an inference baseline.

## Task 1: Verify a GPU execution host

Dependencies: initial inspection. Scope: small; future files `docs/environment-and-setup.md`, an environment manifest.

- [ ] Acceptance: identify supported NVIDIA hardware and verify CUDA, BF16 and NCCL availability on Linux.
- [ ] Verification: save GPU/driver, OS, RAM and software inventory; document any failure before continuing.

## Task 2: Establish pinned setup

Dependencies: Task 1. Scope: medium; exact dependency constraints/lock, environment manifest, setup notes.

- [ ] Acceptance: pin dependencies/build sources and immutable Qwen3-0.6B model/tokenizer revision; generate a coherent eager-mode completion and cleanly exit.
- [ ] Verification: `pip check`, API import checks, real model smoke run and fresh-environment reproduction.

## Checkpoint: Execution works

- [ ] Host evidence and a reproducible smoke run exist before benchmark construction.

## Task 3: Single-request measurement

Dependencies: Task 2. Scope: medium; benchmark driver, single-request config, focused metric tests.

- [ ] Acceptance: record true first-token/completion timestamps, actual token counts and memory in JSON/CSV with an environment/config manifest.
- [ ] Verification: focused tests for timing/count/percentile logic; GPU run confirms first-token timing follows final prefill, including a chunked-prefill case.

## Task 4: Complete baseline workloads

Dependencies: Task 3. Scope: medium; workload definitions, driver extensions, baseline artifacts.

- [ ] Acceptance: all five workload classes, explicit arrivals/cache policy, eager/graph checks, required metrics or explicit unavailable reasons, repeated runs.
- [ ] Verification: saved workloads and manifests reproduce counts/config; inspect raw request rows against aggregates and compare observer overhead.

## Checkpoint: Baseline trustworthy

- [ ] Correctness and measurement boundaries reviewed; raw artifacts retained; no scheduling behavior changed.

## Task 5: Trace scheduler and KV cache

Dependencies: Task 4. Scope: medium; observers, focused scheduler/cache tests, `docs/scheduler-and-kv-cache.md`.

- [ ] Acceptance: trace admissions, chunking, block reuse, decode/preemption/release and identify evidence-backed bottlenecks.
- [ ] Verification: tests cover queue order, block/refcount invariants and representative chunk/reuse/preemption boundaries; GPU trace matches documented lifecycle.

## Task 6: Compare and select one feature

Dependencies: Task 5. Scope: small; a feature comparison/specification document.

- [ ] Acceptance: compare three alternatives with all requested tradeoffs and proving benchmarks; select one with a measurable hypothesis and agreed throughput guardrail.
- [ ] Verification: tie each problem to baseline evidence; complete comparison and selection before behavior changes.

## Checkpoint: Feature selected

- [ ] Selected change, correctness invariants, hypothesis and benchmark are explicit and reviewable.

## Task 7: Implement the selected improvement

Dependencies: Task 6. Scope: target medium; exact files depend on selection; split further if more than five files.

- [ ] Acceptance: minimal implementation, explicit default behavior, focused unit/integration coverage.
- [ ] Verification: reproduce a failing feature test before changes; pass focused tests and GPU integration checks; inspect the diff for unrelated edits.

## Task 8: Compare baseline and modified engine

Dependencies: Task 7. Scope: medium; frozen run configurations, result artifacts, `docs/results.md`.

- [ ] Acceptance: identical-workload comparison, environment/model/commit provenance, per-class and aggregate metrics, tradeoffs and negative results.
- [ ] Verification: repeat controlled runs, recompute aggregates from raw data, assess predeclared hypothesis without moving its threshold.

## Checkpoint: Portfolio result reviewable

- [ ] Documentation distinguishes measured facts, estimates and hypotheses; claims trace to retained artifacts and limitations.
