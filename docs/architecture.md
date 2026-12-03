# nano-vLLM architecture: first reading

Inspected on 2026-12-02 at upstream commit `bb823b3e06983d71485a8e1f23715ebd87d98ef8`.
Source: [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8).
This is a static code inspection, not a successful inference run. No inference logic has been changed.

## What this project provides

nano-vLLM is an offline, synchronous Python inference library. It has a CPU control path that decides which sequences run and a GPU execution path that computes their next tokens. It implements its own Qwen3 model rather than delegating model execution to Transformers. Transformers supplies configuration and tokenization.

There is no HTTP server, streaming endpoint, background admission loop, priority API, or persistent cache store in this checkout. `LLM` is just a subclass of `LLMEngine`. `generate()` enqueues its entire input list, runs steps until everything finishes, then returns dictionaries containing text and token IDs. Its `list[str]` return annotation does not match those dictionaries.

## Architecture diagram

```mermaid
flowchart TD
    U[Python caller: example.py or bench.py] --> API[LLM / LLMEngine.generate]
    API --> A[add_request: tokenize and create Sequence]
    A --> W[Scheduler.waiting]
    W --> S[Scheduler.schedule]
    R[Scheduler.running] --> S
    S <--> B[BlockManager: hashes, references, free blocks]
    S --> STEP[LLMEngine.step]
    STEP --> M[ModelRunner.run]
    M --> P[prepare_prefill or prepare_decode]
    P --> C[Context: positions, slots, block tables]
    P --> Q[Qwen3ForCausalLM]
    Q --> AT[Attention: Triton cache writes and FlashAttention]
    AT <--> KV[GPU KV tensor pool]
    C --> AT
    Q --> L[ParallelLMHead: vocabulary logits]
    L --> SAM[Sampler: one next token per sequence]
    SAM --> POST[Scheduler.postprocess]
    POST --> R
    POST --> DONE[Finished: release block references]
    DONE --> OUT[generate: decode token IDs and return]
```

Each `step()` schedules either a prefill batch or a decode batch. It does not mix both kinds in one forward pass. Multi-GPU execution adds one model-runner process per GPU, shared-memory commands, and NCCL collectives.

## Repository map

All 26 upstream tracked files were inventoried; all 21 Python source files and textual project files were read. `assets/logo.png` is a branding asset with no execution role. There are no upstream tests, CI definitions, dependency locks, or agent instruction files in the inspected tree.

| File | Classes/functions and responsibility |
| --- | --- |
| [`nanovllm/__init__.py`](../nanovllm/__init__.py), [`llm.py`](../nanovllm/llm.py) | Export `LLM`, `SamplingParams`; `LLM(LLMEngine)` adds no behavior. |
| [`config.py`](../nanovllm/config.py) | `Config`, `__post_init__`: local model path, config loading, budgets, parallelism, graph mode. |
| [`sampling_params.py`](../nanovllm/sampling_params.py) | `SamplingParams`: temperature, output limit, EOS handling. Temperature zero is rejected. |
| [`engine/llm_engine.py`](../nanovllm/engine/llm_engine.py) | `LLMEngine.__init__`, `add_request`, `step`, `generate`, `exit`: public orchestration, tokenizer, worker lifecycle. |
| [`engine/sequence.py`](../nanovllm/engine/sequence.py) | `Sequence`, `SequenceStatus`: prompt/completion IDs, state, computed/scheduled token counts, physical block table; worker serialization. |
| [`engine/scheduler.py`](../nanovllm/engine/scheduler.py) | `Scheduler.add`, `schedule`, `preempt`, `postprocess`: waiting/running deques, batches, stop conditions. |
| [`engine/block_manager.py`](../nanovllm/engine/block_manager.py) | `Block`, `BlockManager`: `can_allocate`, `allocate`, `hash_blocks`, `can_append`, `may_append`, `deallocate`; CPU metadata for the GPU cache. |
| [`engine/model_runner.py`](../nanovllm/engine/model_runner.py) | `ModelRunner`: model loading, warmup, cache sizing, tensor preparation, forward/sampling, CUDA graph capture/replay, worker communication. |
| [`models/qwen3.py`](../nanovllm/models/qwen3.py) | `Qwen3ForCausalLM`, `Qwen3Model`, `Qwen3DecoderLayer`, `Qwen3Attention`, `Qwen3MLP`: transformer implementation, packed projections, tied embedding/head weights. |
| [`layers/attention.py`](../nanovllm/layers/attention.py) | `store_kvcache_kernel`, `store_kvcache`, `Attention.forward`: Triton cache writes, FlashAttention prefill and decode. |
| [`layers/linear.py`](../nanovllm/layers/linear.py) | Replicated, column/row parallel, merged and QKV projections; shard loading and `all_reduce`. |
| [`layers/embed_head.py`](../nanovllm/layers/embed_head.py) | `VocabParallelEmbedding`, `ParallelLMHead`: token embeddings, prefill last-position selection, vocabulary logits, distributed gathering. |
| [`layers/sampler.py`](../nanovllm/layers/sampler.py) | `Sampler.forward`: temperature, softmax, exponential-noise categorical sampling. |
| [`layers/activation.py`](../nanovllm/layers/activation.py) | `SiluAndMul.forward`: gated MLP activation. |
| [`layers/layernorm.py`](../nanovllm/layers/layernorm.py) | `RMSNorm`: normalization and fused residual addition. |
| [`layers/rotary_embedding.py`](../nanovllm/layers/rotary_embedding.py) | `RotaryEmbedding`, `apply_rotary_emb`, `get_rope`: position-dependent rotation of queries and keys; cached position tables. |
| [`utils/context.py`](../nanovllm/utils/context.py) | `Context`, `set_context`, `get_context`, `reset_context`: process-local metadata consumed by attention and output head. |
| [`utils/loader.py`](../nanovllm/utils/loader.py) | `load_model`, `default_weight_loader`: load local `*.safetensors`; dispatch packed/sharded weight loaders. |
| [`example.py`](../example.py) | Chat template, eager-mode example using a local Qwen3-0.6B directory. |
| [`bench.py`](../bench.py) | Seeded synthetic offline batch, one warmup, total output-token throughput. No per-request timing or structured output. |
| [`pyproject.toml`](../pyproject.toml) | Packaging, Python range and dependency lower bounds. |
| [`README.md`](../README.md), [`LICENSE`](../LICENSE), [`.gitignore`](../.gitignore) | Upstream usage/results, MIT attribution, generated-file exclusions. |

## Request lifecycle, in engineering language

1. **Start the engine.** `LLMEngine.__init__` creates `Config` and GPU workers. `ModelRunner.__init__` initializes NCCL even with one GPU, selects the CUDA device, creates `Qwen3ForCausalLM`, loads weights, warms the model, allocates KV storage, and optionally captures CUDA graphs. This startup cost must be measured separately from warm request latency.
2. **Accept a prompt.** `LLMEngine.add_request` tokenizes text with `AutoTokenizer.encode`, or accepts supplied token IDs. It creates a `Sequence`, whose state starts as `WAITING`, and calls `Scheduler.add`. Chat formatting is the caller's responsibility; `example.py` applies the template first.
3. **Schedule prompt work.** `Scheduler.schedule` examines the front of `waiting`. It checks block availability and reusable prefixes, then assigns uncached prompt tokens up to the prefill token budget. This is **prefill**: processing known input tokens to build the attention state. Long input can span multiple steps; only the first sequence in a prefill batch may be split into a chunk.
4. **Build GPU inputs.** `ModelRunner.prepare_prefill` flattens the scheduled prompt portions, creates position IDs, cumulative sequence lengths and cache write slots. For cached/chunked prefixes, block tables locate earlier keys and values. Unrelated prompts remain separated by sequence metadata and causal attention.
5. **Compute the first output token.** `Qwen3Model.forward` embeds tokens and passes them through decoder layers. Each `Qwen3Attention.forward` produces queries, keys and values, normalizes/rotates queries and keys, then calls `Attention.forward`. Keys and values are stored in GPU cache slots. The output head computes vocabulary scores (logits) from the final scheduled position per sequence. `Sampler.forward` selects a token. During intermediate prefill chunks a sample is computed but `Scheduler.postprocess` discards it; an output token is appended only after prefill reaches the sequence end.
6. **Decode repeatedly.** Once prompt processing completes, the sequence is in `running`. On a decode step, `ModelRunner.prepare_decode` feeds only the latest token, at position `len(seq)-1`, while attention reads its prior KV state. The model produces one more token per scheduled sequence. Autoregressive means that each newly sampled token becomes input to a later step. The first output token comes from prefill, not from a separate initial decode step.
7. **Finish and release.** `Scheduler.postprocess` appends generated IDs and checks EOS (unless ignored) or `max_tokens`. It marks the sequence `FINISHED`, releases block references, and removes it from `running`. `LLMEngine.step` returns completed sequence IDs and completion tokens; `generate` accumulates them, sorts by ID, decodes text and returns only when all work finishes.

The latest sampled token has not yet had its own K/V computed: it is processed in the next forward pass. `num_cached_tokens` therefore counts computed token positions, not simply the number of IDs in the sequence.

## KV cache and prefix reuse

**What it stores.** Every attention layer projects token hidden states into query, key and value vectors. Keys help determine which earlier positions matter; values supply the information combined from those positions. The KV cache retains earlier positions' keys and values so later decode steps can reuse them. It does not store answers, all intermediate activations, or a vector-search index. In this code, keys are cached after their normalization/position rotation, in `Attention.forward`.

**Why it matters.** Without retained KV state, subsequent steps would need to recompute earlier token projections. Reuse reduces repeated work, but decoding still reads previous keys/values and cache memory grows with computed context. More concurrent sequences compete for the same finite cache pool.

**Where it lives.** `ModelRunner.allocate_kv_cache` allocates one tensor with shape:

```text
[2, num_layers, num_blocks, block_size, num_kv_heads_per_rank, head_dim]
```

The leading two entries are K and V. Each attention module receives views of its layer's cache. `BlockManager` holds CPU reference counts, token hashes and free IDs; it does not allocate a separate GPU tensor per request. `Sequence.block_table` maps logical token blocks to physical pool blocks. `slot_mapping` gives individual token write locations.

**Prefix caching.** `BlockManager.hash_blocks` registers completed blocks using a hash chained to the preceding block. `can_allocate` finds matching blocks from the start of a new sequence and verifies their token IDs. `allocate` shares referenced blocks or reactivates free cached blocks, then updates `num_cached_tokens`. Only exact token prefixes match; similar wording or a shared substring later in a prompt does not qualify.

Default blocks contain 256 tokens. The lookup iterates through `seq.num_blocks - 1`, deliberately leaving the final block for computation, even if it is full. A 128-token repeated prompt cannot demonstrate reuse here. A 512-token identical prompt can reuse its first 256 tokens. Build a later prefix workload with at least 512 identical leading token IDs and controlled suffixes.

On completion, reference counts decrease, but freed blocks keep hash metadata and GPU contents until reused. `_allocate_block` takes IDs from the front of the free deque, removes the prior hash mapping when applicable, and resets the block metadata. This is a free-deque reuse policy, not an explicit LRU policy. Cache survives between calls within an engine process, not across engine restarts.

## Batching, scheduling and memory pressure

`Scheduler` uses waiting and running deques. Prefill tries waiting requests in queue order, stopping at resource/budget limits rather than skipping an oversized head request. If it schedules any prefill work, it returns immediately. Decode runs only when no prefill was selected. Continued admissions can therefore delay decode; the latency impact is a hypothesis to measure, not an observed result.

Prefill is bounded by `max_num_seqs` and `max_num_batched_tokens`. `BlockManager.allocate` reserves blocks for the entire current sequence even if prefill computes only a chunk. Chunked computation does not imply allocating only one chunk's memory. Decode selects at most `max_num_seqs`, one token each; that branch does not check `max_num_batched_tokens`.

This is continuous batching at the engine-step level: membership changes as sequences finish or are admitted between steps, rather than keeping a fixed batch alive until its longest request ends. `generate()` itself admits all inputs up front. A future arrival-time benchmark must drive `add_request` and `step` from one control loop; the process-global `Context` and mutable queues do not establish thread safety.

When a decode sequence needs another block and none is free, `Scheduler.schedule` preempts from the tail of `running`, or preempts that sequence itself as a last resort. `preempt` deallocates its blocks, preserves token IDs, resets it to prefill, and puts it at the front of `waiting`. It later recomputes uncached state, potentially reusing retained blocks. There is no CPU KV swap/offload implementation.

## GPU memory and CUDA graphs

GPU memory contains model weights, the KV pool, temporary activations and attention workspaces, logits/sampling buffers, rotary tables, CUDA/NCCL state, allocator reserves, and optional graph buffers/pools. There are no training optimizer states in this inference path.

`warmup_model` exercises the configured maximum prefill shape. `allocate_kv_cache` estimates remaining capacity from device free/total memory and PyTorch peak/current allocations, using `gpu_memory_utilization` (default 0.9). It fills the estimated budget with a block pool. Device memory after startup can thus be high even for one short request. Freeing a request returns blocks to the pool rather than releasing the pool to the driver.

`ModelRunner.capture_cudagraph` records model forward execution for selected decode batch sizes, using persistent input/output/context buffers. `run_model` copies current decode inputs into those buffers and replays a suitable graph. Prefill, eager mode, and decode batches above 512 use the direct model path. Logit projection and sampling run outside the captured model-forward graph.

CUDA graphs reduce repeated CPU launch overhead; they do not change model weights or eliminate attention work. `enforce_eager=True` disables graph capture/replay, but several layer methods and the sampler still use `torch.compile`. Treat compilation warmup and graph warmup as separate effects. Small graph batch configurations need explicit testing because `graph_bs` always starts with `[1, 2, 4, 8]` even when `max_num_seqs` is smaller.

## Learning order and glossary

Read the lifecycle first, then follow these concepts in order:

| Term | Meaning and code anchor |
| --- | --- |
| Token / tokenizer | Integer representation of a text piece; `LLMEngine.add_request`. Token counts differ from word counts. |
| Autoregressive generation | Predict a token, append it, repeat; `step`, `Scheduler.postprocess`. |
| Prefill | Compute state for known prompt/context tokens, possibly in chunks; `prepare_prefill`. |
| Decode | Process the latest token using retained state and predict another; `prepare_decode`. |
| Logits / sampling | Vocabulary scores and selection of the next ID; `ParallelLMHead`, `Sampler.forward`. |
| Attention / QKV | Compare query vectors with keys and combine values; `Qwen3Attention`, `Attention`. |
| KV cache | Retained per-layer keys/values for computed token positions; `allocate_kv_cache`. |
| Block / block table | Fixed-size token storage unit and per-sequence physical mapping; `BlockManager`, `Sequence`. |
| Continuous batching | Change active batch membership between engine steps; `Scheduler.schedule`. |
| Prefix cache | Reuse exact leading token blocks across sequences; `can_allocate`, `hash_blocks`. |
| Preemption | Release an active sequence's blocks and queue it for prefill/recomputation; `Scheduler.preempt`. |
| TTFT | Time from a defined request submission boundary to its first generated token. Must include queue time for an admitted-request latency measurement. |
| End-to-end latency | Submission to completion; specify whether tokenization and final text decoding are included. |
| Throughput | Completed requests or generated tokens divided by measurement wall time; `bench.py` measures only output-token throughput. |
| CUDA graph | Recorded GPU work replayed with persistent buffers; `capture_cudagraph`, `run_model`. |
| Tensor parallelism | Split a model's tensors across GPUs for one inference pass; `linear.py`, `embed_head.py`, worker code in `ModelRunner`. Learn after the single-GPU baseline. |
| RMSNorm / RoPE / gated MLP | Normalization, position encoding and feed-forward transformations; corresponding `layers/` files and `Qwen3DecoderLayer`. Useful second-pass model details. |

## Questions for investigation

- Which exact Python/PyTorch/Transformers/Triton/FlashAttention versions pass startup and inference together? Lower bounds in packaging are not a tested lock. In particular, verify `hf_config.dtype` availability and dtype conversion for the chosen Transformers version.
- How much memory do warmup, the KV pool and CUDA graphs consume on the selected hardware? What request capacity follows from the actual allocated block count?
- What happens when the head waiting sequence can never fit? The code can reach `assert scheduled_seqs` if neither branch makes progress; no admission rejection policy is apparent. Confirm with focused tests later.
- How should prompt plus output length be validated? `max_model_len` sizes warmup/graph buffers but is not an explicit admission-time total-length check. Keep initial workloads within it.
- How do prefill priority, chunk size and preemption affect interactive p95 under measured arrivals?
- How many prefix blocks are reused in cold, warm and memory-pressure runs? There is no exported cache-hit metric. Define a denominator before adding one, and distinguish prompt reuse from preemption recovery.
- Can a benchmark observe first-token production through sequence length changes around `step()` with acceptable overhead? `step` exposes only finished outputs; it is not a streaming API.
- What correctness checks are needed for block reference counts, chunk boundaries, token-budget exhaustion, and graph batch-size selection? No upstream test suite establishes those guarantees.

These are static observations and open questions, not benchmark findings or implemented fixes. See [environment and setup](environment-and-setup.md) and [the staged plan](../tasks/plan.md).
