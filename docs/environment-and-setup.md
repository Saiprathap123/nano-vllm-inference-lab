# Environment and initial run requirements

Inspection date: 2026-12-02. Checkout: `bb823b3e06983d71485a8e1f23715ebd87d98ef8`.
No dependency installation, model download, GPU provisioning or inference benchmark was performed.

## Observed local environment

| Check | Observation |
| --- | --- |
| Host | Windows / PowerShell |
| Python on host | 3.10.0; inside the project's declared range |
| Host physical RAM | 6,354,694,144 bytes, approximately 5.9 GiB |
| Windows video-controller inventory | AMD Radeon(TM) RX Vega 10 Graphics; reported AdapterRAM 2 GiB (not a reliable dedicated VRAM capacity measurement for integrated graphics) |
| NVIDIA tools | `nvidia-smi` not found in Windows PATH or the inspected Ubuntu shell; `nvcc` not found in Windows PATH |
| WSL | Ubuntu and docker-desktop installed, both WSL2; Ubuntu running |
| Ubuntu | Linux 6.18.58.1-microsoft-standard-WSL2; `free -h` reports 3.8 GiB RAM and 2.0 GiB swap |
| GPU bridge | `/dev/dxg` exists; this alone does not establish CUDA availability |

Initial sandbox checks denied access to WSL/CIM; subsequent authorized read-only checks produced the inventory above. No NVIDIA GPU was detected. The detected AMD integrated GPU is not a viable target for this unchanged CUDA/NCCL engine. WSL installation does not supply NVIDIA hardware.

Use this laptop for reading code and later CPU-only scheduler/cache tests with isolated imports or suitable test scaffolding. Use a separate compatible Linux NVIDIA machine for inference. Do not undertake a backend port as the portfolio improvement.

## Requirements grounded in the source

- [`pyproject.toml`](../pyproject.toml) declares Python `>=3.10,<3.13`, PyTorch `>=2.4.0`, Triton `>=3.0.0`, Transformers `>=4.51.0`, `flash-attn` and `xxhash`. There is no exact dependency lock.
- Source also imports NumPy, tqdm and safetensors, currently obtained transitively. Capture/pin these too for reproducibility.
- [`ModelRunner.__init__`](../nanovllm/engine/model_runner.py) unconditionally selects CUDA and initializes the NCCL backend, including at tensor parallel size one. This is not a CPU fallback engine. Official [PyTorch distributed documentation](https://docs.pytorch.org/docs/2.15/distributed.html) describes backend/platform support; native Windows lacks NCCL support.
- Prefer Linux for the execution host. [Triton's supported platforms](https://github.com/triton-lang/triton#compatibility) list Linux and NVIDIA compute capability 8.0+ for its current NVIDIA path. An older pinned release still needs its own compatibility check.
- The existing `flash_attn` imports use the FlashAttention-2 API. Its [official requirements](https://github.com/Dao-AILab/flash-attention#installation-and-features) specify Linux as the established route; CUDA support requires CUDA 12+ and lists Ampere, Ada and Hopper, with fp16/bf16. Check the selected release rather than assuming a different FlashAttention generation is interchangeable.
- A CUDA-capable PyTorch build, compatible NVIDIA driver, and matching FlashAttention binary/build are required. If compiling FlashAttention, provide a compatible CUDA toolkit (`nvcc`), C++ compiler, packaging and ninja. Limit build parallelism on hosts with little RAM. Do not independently pick the newest versions of every component.
- [`Config.__post_init__`](../nanovllm/config.py) expects an existing local model directory. [`load_model`](../nanovllm/utils/loader.py) reads local `*.safetensors`; include configuration, tokenizer/chat-template files and all weight shards. No GGUF or quantized loader is implemented.
- The runner directly constructs `Qwen3ForCausalLM`. `AutoConfig` loading does not imply support for arbitrary Hugging Face model architectures.
- Start with one GPU, one engine process, `tensor_parallel_size=1`. Multi-GPU has head/vocabulary divisibility constraints, shared-memory commands and a fixed rendezvous port `localhost:2333`. Avoid simultaneous engines until those resource conflicts are addressed.

## Minimum viable model and GPU target

Start with **Qwen/Qwen3-0.6B**, unquantized, using its declared BF16 dtype and a pinned model revision. This is the small model used by upstream examples; it is not a claim that every smaller compatible checkpoint has been ruled out. The upstream [README](../README.md) reports running it on an RTX 4070 Laptop with 8 GB. Those are upstream results, not measurements from this project.

The smallest evidenced starting target is therefore **one supported NVIDIA GPU with 8 GB VRAM**, such as that upstream configuration, with reduced sequence/token budgets for initial diagnosis. This is an evidenced workable capacity class, not a proven absolute VRAM minimum. For a separate machine, 12-16 GB VRAM provides useful experimental headroom; this is an engineering recommendation, not a requirement established by a local run. Recommend at least 16 GB system RAM and roughly 20 GB free disk for weights, environment and compiler caches; allow more if building dependencies. These host-memory/disk budgets are planning estimates.

Memory sanity check, not a fit guarantee: the published [Qwen3-0.6B config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) has 28 layers, 8 KV heads and head dimension 128. At BF16 (2 bytes), one GPU stores:

```text
KV bytes per token = 2 (K and V) * 28 * 8 * 128 * 2 = 114,688 = 112 KiB
KV bytes per 256-token block = 28 MiB
KV bytes for 1,024 computed token positions = 112 MiB per sequence
Approximate weight bytes = 0.6 billion parameters * 2 bytes = 1.2 GB
```

The last line is a rough parameter-based estimate. All figures exclude activations, workspaces, graphs, allocator/runtime overhead and block rounding. Actual allocated KV storage is a device-wide pool sized by `allocate_kv_cache`, not merely the number of tokens currently used. Never infer that a small weight file makes a 2 GB GPU viable.

## Proposed setup sequence on the chosen GPU host

This is the next-stage recipe; it has not been executed or validated here. Exact package pins must be resolved for the actual host before recording a baseline.

1. Record OS/kernel, CPU/RAM, GPU name/VRAM/compute capability, driver, available disk, and existing GPU processes. Run `nvidia-smi`; after installing the chosen PyTorch build verify CUDA visibility, BF16 support and `torch.distributed.is_nccl_available()`.
2. Use Python 3.11 in an isolated environment as a starting choice (3.10-3.12 are allowed). Select a compatible PyTorch CUDA build, its Triton dependency, a Transformers release exposing the config fields this checkout uses, and a FlashAttention-2 release with both imported functions. Verify official release/build compatibility. Record exact versions, wheel sources/hashes or image digest, CUDA toolkit and compiler versions. Do not label untested pins as supported.
3. Install that selected stack, then install this checkout editable without allowing dependencies to drift. Use an exact constraints/lock file for rebuilds, run `pip check`, and explicitly test imports of `flash_attn_varlen_func` and `flash_attn_with_kvcache`. An import check alone is insufficient: the first model run must exercise their block-table paths.
4. Download a full Qwen3-0.6B snapshot at an immutable model commit. Record model/tokenizer revision and hashes, resolved dtype, and local path; inspect `AutoConfig` and tokenizer first.
5. Run the existing `example.py` with its model directory available (it expects `~/huggingface/Qwen3-0.6B/`). If default startup budgets exceed available memory, use the reduced diagnostic configuration below in a separate caller. Do not patch model execution to get a green setup check.
6. Confirm coherent output, requested token limits and clean process exit. Capture the exact environment after success, then reproduce from it. Only then treat the dependency lock as validated.

Suggested diagnostic constructor settings for a later runner:

```python
LLM(
    model_path,
    tensor_parallel_size=1,
    enforce_eager=True,
    max_model_len=1024,
    max_num_batched_tokens=1024,
    max_num_seqs=1,
    gpu_memory_utilization=0.8,
)
```

Use nonempty prompts and keep prompt plus requested output within 1024 tokens. `enforce_eager=True` avoids graph setup during initial diagnosis; it does not disable `torch.compile` decorators. Do not copy `max_num_seqs=1` directly into graph-enabled experiments without testing graph capture sizes. This configuration is proposed, not measured or committed as a benchmark configuration.

## Suggested first benchmark

After a correctness smoke run, use one fixed, nonempty **128-token prompt, 64 generated tokens, concurrency 1**, `temperature=0.6`, `ignore_eos=True`, the diagnostic engine settings above, and a recorded seed. Use fixed token IDs after verifying the tokenizer or store the exact tokenized prompt. This short prompt also avoids full-block prefix reuse in this implementation.

Perform one untimed workload warmup, then 30 sequential measured requests. Record initialization separately. Measure request latency with a monotonic clock from submission until final token production; state separately whether tokenization/text decoding are included. Record actual output lengths, rather than assuming they equal targets. For the GPU host, collect synchronized timing boundaries and memory telemetry with its method documented; per-step synchronization can perturb results and must not silently differ between variants.

Report requests/sec, actual output tokens/sec, per-request end-to-end latency and p50/p95, prompt/output counts, concurrency, peak allocated/reserved PyTorch memory and sampled device memory (including sampling interval). Thirty runs are a diagnostic start, not strong tail-latency evidence.

**TTFT is not available from `generate()`'s returned results.** In Phase 1 a benchmark driver can use the existing single-threaded `add_request`/`step` interface and inspect sequence completion-length changes after steps to timestamp first-token production and completion. Preserve references to sequences, since finished requests leave the scheduler. This measures engine-level token availability, not network-visible streaming latency. Verify the observer on chunked prefill so intermediate chunks are not counted as first-token events. Until implemented and validated, mark TTFT unavailable; never substitute total time divided by output length.

There is no exported cache-hit rate. A later observer should count prompt tokens reused at initial block allocation divided by submitted prompt tokens, with raw counts and exclusion of preemption recovery. Report unavailable until observed; this workload is expected to have zero reusable prompt blocks by construction, not by measurement.

The upstream `bench.py` is useful as a later cross-check, but its 256-request throughput test, graph mode and budgets differ from this diagnostic benchmark. It does not provide the full baseline suite requested for Phase 1.
