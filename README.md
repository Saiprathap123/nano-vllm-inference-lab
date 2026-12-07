# nano-vLLM Inference Lab

**LLM scheduling, KV-cache memory management, and latency-throughput experiments.**

A systems engineering project maintained by [Saiprathap](https://github.com/Saiprathap123), built on [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm). The project follows a request from prompt ingestion to token generation, builds reproducible experiments around scheduling and cache pressure, and aims to implement and evaluate one scheduler-level improvement.

**Current stage:** CPU scheduler/cache experiments are runnable. An experimental T4 compatibility implementation has passed local tests on its feature branch. GPU model validation, the inference benchmark suite, and the scheduler optimization are still pending. There are no project GPU performance results yet.

## Engineering question

How do continuous batching and KV-cache pressure affect first-token latency, pauses between tokens, and aggregate throughput? Can a focused scheduler change improve a chosen latency metric without an unacceptable throughput cost?

The optimization and its numerical success threshold will be selected after observing the baseline. A compatibility change that makes the engine run on available hardware is a separate prerequisite.

## Project contributions and evidence

| Work | Evidence | Status |
| --- | --- | --- |
| Trace tokenization, prefill, decode, scheduling and GPU execution paths | [Architecture and lifecycle](docs/architecture.md), linked to source classes/functions | Documented from code; full GPU runtime trace pending |
| Exercise continuous batching, chunked prefill, KV-block admission, sharing and preemption/resume | [CPU lab](docs/cpu-scheduler-lab.md), [six tests](tests/test_cpu_scheduler_lab.py), [observed trace](artifacts/cpu-scheduler-trace.json) | Executed on CPU using real scheduler/cache metadata and synthetic token IDs |
| Add an opt-in T4 execution path with numerical attention and tiny-model reference checks | [T4 branch](https://github.com/Saiprathap123/nano-vllm-inference-lab/tree/feature/t4-compatibility), [validation procedure](https://github.com/Saiprathap123/nano-vllm-inference-lab/blob/feature/t4-compatibility/docs/colab-t4.md) | 18 local tests passed at commit `2327ac3`; Colab GPU validation pending |
| Measure TTFT, ITL, end-to-end latency, throughput, concurrency, cache behavior and GPU memory | Planned benchmark driver and raw JSON/CSV artifacts | Not implemented or measured yet |
| Analyze mixed workloads and increasing concurrency/cache pressure | Planned per-workload results and scheduler/cache traces | Pending GPU baseline |
| Implement and evaluate one scheduler-level optimization | Planned candidate comparison, tests and identical before/after workloads | Not selected or implemented yet |

The [delivery roadmap](docs/project-roadmap.md) maps each intended portfolio outcome to the evidence required to support it. Completed work and intended outcomes are kept distinct.

## Runtime path under study

```mermaid
flowchart LR
    A[Prompt] --> B[Token IDs]
    B --> C[Waiting queue]
    C --> D[Scheduler and KV blocks]
    D --> E[Prefill or decode]
    E --> F[Model and GPU execution]
    F --> G[Vocabulary logits and sampling]
    G --> H[Append token]
    H --> D
    H --> I[Finish and release references]
```

The [architecture guide](docs/architecture.md) explains the components and the distinction between submitting a request, scheduling work, computing KV state, and generating output tokens.

## Run the CPU scheduler/cache lab

Python 3.10-3.12; no model weights or GPU required. From the repository root in PowerShell:

```powershell
python -m venv .venv-cpu
.\.venv-cpu\Scripts\python.exe -m pip install -r requirements-cpu-lab.txt
.\.venv-cpu\Scripts\python.exe -m unittest discover -s tests -p test_cpu_scheduler_lab.py -v
.\.venv-cpu\Scripts\python.exe -m tools.cpu_scheduler_lab
```

The exercise runs the actual scheduler and block manager, supplies synthetic output IDs, and checks block ownership after each step. It does not compute model attention or produce inference timing results. See [the lab explanation](docs/cpu-scheduler-lab.md) for the six-step trace and boundary tests.

## GPU execution status

Free Colab T4 access has been confirmed by the user. The default upstream FlashAttention path is not assumed to work on that GPU. The separate [`feature/t4-compatibility`](https://github.com/Saiprathap123/nano-vllm-inference-lab/tree/feature/t4-compatibility) branch adds a PyTorch attention path with explicit FP16, eager and single-GPU requirements.

Follow [the branch's Colab instructions](https://github.com/Saiprathap123/nano-vllm-inference-lab/blob/feature/t4-compatibility/docs/colab-t4.md) to run the attention checks and a pinned Qwen3-0.6B smoke/reference comparison. A GPU result JSON has not yet been supplied. Local CPU test success does not establish T4 numerical correctness or speed.

Future baseline and modified-engine comparisons must use the same validated backend, model revision, dtype, hardware and workloads. T4 fallback results will not be labeled as upstream FlashAttention results.

## Evaluation plan

Workloads: single interactive request, concurrent short requests, concurrent long-prompt requests, shared prefixes, and mixed short/long requests. Long-context limits and KV-block capacity will be checked before load is increased.

Measurements: submission-to-first-token time, inter-token gaps, submission-to-completion latency, labeled p50/p95 distributions, actual output tokens/sec and requests/sec, submitted/queued/running counts, cache reuse and preemption, and GPU allocated/reserved/device memory. Raw timestamps, counters and failures will be retained alongside aggregates.

The methodology will distinguish cold and warm cache state, startup and steady execution, and prompt/output length classes. A feature comparison will precede any scheduler policy change; negative results and regressions will be reported alongside improvements.

## Repository guide

| Location | Role |
| --- | --- |
| `nanovllm/` | Engine source inherited from nano-vLLM; compatibility changes are isolated on the T4 branch |
| `tools/` | Project experiment and validation entry points |
| `tests/` | Project scheduler/cache tests; numerical tests also available on the T4 branch |
| `artifacts/` | Saved experiment evidence; the current CPU trace is not a GPU benchmark |
| `docs/` | Architecture, environment notes, experiment explanations and delivery roadmap |
| `tasks/` | Detailed implementation plan and completion checklist |

## Upstream attribution

The inference engine originates from [nano-vLLM by Xingkai Yu / GeeeekExplorer](https://github.com/GeeeekExplorer/nano-vllm), inspected at commit [`bb823b3`](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8). Its MIT license and original history are retained; see [LICENSE](LICENSE). The upstream [usage guide and benchmark](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/README.md) describe the original project's experiments.

This repository's contribution is the documented investigation, executable experiments, tests, compatibility work, and planned benchmark-driven scheduler extension. It does not claim authorship of the original inference engine.
