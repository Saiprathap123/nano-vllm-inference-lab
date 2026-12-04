# nano-vLLM Inference Lab

A learning and systems engineering project built on [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm). The goal is to understand the engine, establish a reproducible baseline, and implement one improvement supported by measurements. The upstream engine and MIT attribution are preserved below.

## Start here

1. Read the [architecture and request lifecycle](docs/architecture.md).
2. Review [hardware requirements and setup](docs/environment-and-setup.md).
3. Follow the [project plan](tasks/plan.md) and [task checklist](tasks/todo.md).

Current status: architecture inspection, planning and the first CPU scheduler/cache exercise are complete. Six CPU tests pass; see the [exercise and run instructions](docs/cpu-scheduler-lab.md). GPU inference has not been run, inference dependencies have not been locked, and there are no project inference benchmark results yet. The inspected upstream baseline is `bb823b3e06983d71485a8e1f23715ebd87d98ef8`.

The next milestone is a reproducible single-GPU smoke run with Qwen3-0.6B on a compatible Linux/NVIDIA host. The inspected development laptop has AMD integrated graphics, so inference needs a separate compatible GPU host. After the smoke run, build and validate the benchmark suite before selecting an optimization.

## Upstream project

On `feature/t4-compatibility`, an experimental opt-in PyTorch attention backend and a [Colab T4 validation procedure](docs/colab-t4.md) are available. GPU validation is pending; this is compatibility work, not the selected systems optimization or an inference performance result.

The following is the original project's documentation. Its performance figures describe upstream experiments, not results measured for this portfolio project.

<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)
