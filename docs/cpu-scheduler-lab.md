# First executable exercise: scheduler and KV-block bookkeeping

Executed on 2026-12-03 using Windows / Python 3.10.0, NumPy 2.2.6 and xxhash 3.5.0. All six CPU tests passed. The observed trace is saved in [cpu-scheduler-trace.json](../artifacts/cpu-scheduler-trace.json), including exact source-file hashes and environment information.

This exercise executes the existing `Scheduler`, `Sequence`, `SamplingParams` and `BlockManager` source. It supplies synthetic prompt/output token IDs. It does **not** run a tokenizer, load a model, calculate attention, allocate GPU KV tensors, or measure inference performance. The KV blocks here are the real block manager's CPU metadata objects.

## Reproduce

From the repository root in PowerShell:

```powershell
python -m venv .venv-cpu
.\.venv-cpu\Scripts\python.exe -m pip install -r requirements-cpu-lab.txt
.\.venv-cpu\Scripts\python.exe -m unittest discover -s tests -p test_cpu_scheduler_lab.py -v
.\.venv-cpu\Scripts\python.exe -m tools.cpu_scheduler_lab --json artifacts/cpu-scheduler-trace.json
.\.venv-cpu\Scripts\python.exe -m pip check
```

The environment is isolated and ignored by Git. Only the two CPU dependencies are needed; `unittest` is part of Python. On Linux, the equivalent interpreter path is `.venv-cpu/bin/python`. These pins are for the CPU exercise, not a validated GPU inference stack.

## Why a separate loader is needed

`nanovllm/__init__.py` imports `LLM`, which imports GPU execution dependencies. The lab temporarily installs package namespaces pointing at the real source directories, then imports just the CPU components. It substitutes a simple settings object for the GPU/model-oriented `Config` import, which the scheduler uses only as an annotation. Scheduler and block-manager implementations are unchanged. The original package namespace is restored afterward; this mechanism is for the single-threaded lab, not a production API or a pickling/worker solution.

## Three-request trace

All three requests are queued before step 1. Each prompt has 128 tokens, with distinct synthetic prompt IDs. A requests 3 output tokens, B requests 5, and C requests 2. EOS stopping is disabled. Settings: at most 2 requests per step, 256 prefill tokens per step, 10 KV blocks of 256 positions each. There is no reusable prefix in these short prompts.

Observed state **after postprocessing each step**:

| Step | Phase | Selected | Waiting | Running | Free blocks |
| --- | --- | --- | --- | --- | --- |
| 1 | Prefill | A, B | C | A, B | 8 |
| 2 | Prefill | C | none | A, B, C | 7 |
| 3 | Decode | A, B | none | A, B, C | 7 |
| 4 | Decode | A, B | none | B, C | 8 |
| 5 | Decode | B, C | none | B | 9 |
| 6 | Decode | B | none | none | 10 |

Step 1 consumes the full prefill budget: 128 + 128 = 256. Each selected request reserves one KV block and receives one synthetic output token after prefill. C stays waiting because the batch is full.

Step 2 demonstrates prefill priority: C is selected instead of decoding A/B. The running queue now contains three requests even though the per-step selection limit is two. These are separate quantities.

Steps 3 and 4 select A/B; C waits in the running queue. A finishes on step 4 and releases its block reference. B/C then decode together, C finishes, and finally B finishes. The requests receive exactly 3, 5 and 2 synthetic output tokens. Block ownership and reference counts are checked after every step.

## Additional tested behavior

- **Chunking:** a 2,000-token prompt reserves eight blocks, processes 1,024 then 976 positions, and appends its first output token only after the second chunk.
- **Admission capacity:** seven free blocks cannot admit that uncached 2,000-token prompt. This test calls `can_allocate` directly; it does not imply a graceful rejection API for impossible requests.
- **Prefix sharing:** a second 512-token identical prompt reuses the first 256-token block and schedules the remaining 256 positions. Its shared block stays occupied until both references are released.
- **Preemption and resume:** two distinct 256-token prompts fill a two-block pool. After prefill, each has its first output token. When the first request needs a new block for decode, the tail request is preempted. Its IDs survive; after capacity is released it rebuilds missing state, continues without resampling previous IDs, and finishes. Both blocks return to the pool.
- **Import isolation:** loading CPU components preserves existing `nanovllm` module entries and does not introduce PyTorch imports.

Passing these tests establishes the exercised CPU state transitions, not GPU numerical correctness, real cache contents, throughput or latency. The next learning step is to inspect the trace alongside `Scheduler.schedule` and `postprocess`. The next inference milestone still requires a compatible Linux/NVIDIA host and a validated dependency/model setup.
