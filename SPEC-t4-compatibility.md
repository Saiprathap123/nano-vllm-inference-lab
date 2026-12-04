# Spec delta: experimental Colab T4 execution, V1

Status: approved by the user on 2026-12-03; implementation available on `feature/t4-compatibility`; GPU model validation pending.
Date: 2026-12-03.
Extends the execution-host stage in [the project plan](tasks/plan.md), following the completed [CPU scheduler exercise](docs/cpu-scheduler-lab.md).

## Objective and assumptions

Enable a small Qwen3-0.6B inference smoke run on the user's free Colab Tesla T4, without a payment method. Treat compatibility as preparation for the portfolio project, not as its selected systems optimization. No cloud account, paid compute, billing configuration or remote access tunnel is required.

The user reported Python 3.12.13, PyTorch 2.11.0+cu128, CUDA available, and a Tesla T4 after selecting Colab runtime 2026.07. Earlier GPU inspection showed compute capability 7.5 and 15,360 MiB device memory. These are user-reported observations, not a GPU environment directly accessible from the local workspace. The local machine has PyTorch 2.8.0+cpu and no available CUDA GPU.

Assumptions: one GPU, small prompts, eager execution, FP16 model/KV tensors, opt-in compatibility mode, and no performance claims until measured on the actual GPU. Colab sessions and hardware availability remain limited.

## Current behavior and reason for change

The default engine imports `flash_attn` and uses a Triton KV-write kernel. It uses the model config's dtype, including BF16 for Qwen3-0.6B, and compiles selected layer/sampling methods. Its graph switch does not disable those compilation decorators. The engine's declared Python range is 3.10-3.12.

The standard FlashAttention-2 NVIDIA path targets newer architectures. The separate Turing implementation linked by upstream explicitly lists KV cache as unsupported, so installing it is not a verified replacement for this engine's cached decode API.

## Proposed execution path

- Add an explicit opt-in PyTorch attention backend; keep the existing FlashAttention backend as the default. Avoid importing or executing FlashAttention/Triton kernels on the selected fallback path.
- Preserve the existing cache pool layout, sequence block tables, slot mapping, queue policy, chunking, prefix sharing and preemption behavior. Implement fallback cache writes and block gathering with ordinary PyTorch operations.
- Use PyTorch scaled dot-product attention with zero dropout and its math backend for an initial correctness-oriented implementation. Process variable-length sequences independently and support grouped-query attention.
- Construct an explicit causal mask in absolute sequence positions. For a scheduled query suffix of length Q within a computed context of length K, query row i may attend through key position K-Q+i. Do not apply an upper-left triangular mask to cached decode or chunked/prefix prefill.
- Provide an explicit FP16 override without editing or misrepresenting the upstream model revision. Record the resolved dtype. Disable `torch.compile` for this experimental run, use `enforce_eager=True`, and reject unsupported graph/multi-GPU combinations for this backend rather than silently changing settings.
- Start with context and prefill budgets of 512 tokens, at most two selected requests, and a conservative GPU cache utilization. Validate actual memory headroom on the T4; these values are proposed startup settings, not measured capacities.
- Supply a reproducible Colab entry point with pinned non-runtime dependencies, an immutable model/tokenizer revision, and an environment/config manifest. Record preinstalled PyTorch/CUDA exactly and fail clearly on incompatible versions rather than silently replacing the Colab stack.

## Success criteria and verification

1. Unit tests compare fallback outputs with an independent dense attention reference: unequal-length batched prefill, noncontiguous physical blocks, cached decode, chunked/prefix prefill and grouped-query heads. Verify future positions cannot affect an earlier query, requests do not attend across boundaries, and cache writes honor slot mappings, including padding slots where applicable.
2. Existing six scheduler/cache tests pass unchanged. Default backend selection remains unchanged. Fallback imports and CPU numerical tests work without FlashAttention/Triton installed. Test invalid backend/settings explicitly.
3. In a fresh Colab process, verify FP16 GPU operations and NCCL; run the attention tests on the T4 with documented numerical tolerances; then load a pinned Qwen3-0.6B snapshot and produce a finite, nonempty completion within requested bounds. Check deterministic next-token logits against the same model revision in a reference implementation with the same dtype/config and document numerical tolerance. Include a cached/chunked-prefix case before calling the path validated.
4. Save environment, model revision, engine configuration, validation outcome and errors in machine-readable form. Preserve baseline/default backend identity separately. No TTFT, throughput or correctness result is invented or inferred from a CPU pass.

Existing test command: `python -m unittest discover -s tests -v`.
The CPU-only scheduler suite currently runs with `.venv-cpu/Scripts/python.exe -m unittest discover -s tests -v`; numerical attention tests need a separate environment containing a recorded PyTorch build. Do not add PyTorch to the lightweight CPU exercise environment implicitly.

Implementation will add focused test commands and a Colab smoke-run command alongside their actual entry points; no not-yet-existing command is presented as runnable here. The remote smoke run requires the user to execute supplied notebook cells because this agent does not control their Colab session.

## Scope boundaries and limitations

- Work on a separate compatibility branch. No changes to scheduling policy, cache eviction policy or model architecture, and no automatic fallback that hides which backend ran.
- No full GPU benchmark suite, optimized attention kernels, tensor-parallel support, CUDA-graph support or replacement of the project's final one-feature comparison in this version.
- Per-sequence loops, block gathering, explicit masks and math attention can be much slower or use more temporary memory than FlashAttention. This is a testable execution path, not a claim to retain upstream throughput.
- A successful fallback baseline supports later comparisons only with the same backend/dtype/runtime/workloads. It does not reproduce upstream FlashAttention benchmark numbers.
- If T4 validation fails, preserve diagnostics and reconsider scope instead of weakening tests or claiming success. No dependency matrix is validated yet.

## Sources and open checks

- [PyTorch 2.11 scaled dot-product attention](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html): explicit boolean masks, scale, grouped-query semantics and non-square causal alignment.
- [PyTorch 2.11 SDPA backend selection](https://docs.pytorch.org/docs/2.11/generated/torch.nn.attention.sdpa_kernel.html): select the math backend for the initial compatibility path.
- [PyTorch compiler stance](https://docs.pytorch.org/docs/2.11/generated/torch.compiler.set_stance.html): `force_eager` ignores compile directives; verify the launcher applies it before model execution.
- [Turing attention feature list](https://github.com/ssiu/flash-attention-turing#features): KV cache unsupported.
- [Colab past runtimes](https://research.google.com/colaboratory/runtime-version-faq.html): 2026.07 provides Python 3.12.13.

Open checks: actual T4 math-attention/NCCL behavior, tested non-runtime dependency pins and model revision, FP16 reference tolerance, startup memory, and whether generation/logit validation passes on the user's assigned session. These checks require execution; documentation alone cannot establish them.
