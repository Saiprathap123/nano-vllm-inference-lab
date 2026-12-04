# Experimental free Colab T4 compatibility path

This branch adds an opt-in execution path for the user's free Tesla T4. Local CPU correctness tests are separate from GPU validation. A successful Colab smoke run is still required before this backend is called validated. No inference throughput or latency baseline has been measured.

## Environment and design

The user reported Colab runtime 2026.07: Python 3.12.13, PyTorch 2.11.0+cu128, CUDA available, Tesla T4 with compute capability 7.5 and 15,360 MiB VRAM. This environment is checked by the smoke launcher; it does not silently replace PyTorch. The non-runtime package pins in `requirements-colab-t4.txt` are candidates based on the locally used Transformers 4.56.0 stack, not a GPU-validated lock yet. The launcher records the complete installed package versions.

Set `NANOVLLM_ATTENTION_BACKEND=torch` **before constructing the engine**, and explicitly request `dtype='float16'`, `enforce_eager=True`, `tensor_parallel_size=1`. Invalid combinations fail in `Config`. Without the environment setting, the default remains FlashAttention; there is no automatic fallback.

The fallback uses ordinary PyTorch cache writes, gathers physical blocks into logical order and calls math-backend scaled dot-product attention per sequence. The mask uses absolute positions for suffix queries: cached decode can see the full computed history, while chunked prefill cannot see future positions. Grouped-query heads are explicitly expanded. Compiler directives are bypassed inside `ModelRunner.run` using the documented `force_eager` stance. Scheduler and block-manager policies are unchanged.

This code is for small correctness workloads. Python loops, device synchronization, gathering cache blocks, head expansion and explicit masks can cost substantial time and temporary memory. A result from it cannot be presented as upstream FlashAttention performance. Graph and multi-GPU execution are deliberately rejected on this path.

## Colab: run without GitHub credentials

Because the repository is private, upload the prepared source archive rather than making the repository public or placing a GitHub token in notebook cells. The archive contains tracked source, tests and docs, without `.git`, environments, credentials or downloaded weights. A notebook that is shared with source/output may reveal those uploaded files; keep the notebook private if the code should remain private.

Use a new notebook or runtime with **T4 GPU** and **Runtime Version 2026.07**. Save anything needed before replacing a previous runtime. Run each cell in order and inspect any error before continuing.

Cell 1: upload `t4-compatibility-source.zip`, then extract source.

```python
from google.colab import files
import zipfile

uploaded = files.upload()
archive = 't4-compatibility-source.zip'
assert archive in uploaded, 'Upload t4-compatibility-source.zip'
with zipfile.ZipFile(archive) as source:
    source.extractall('/content/nano-vllm-inference-lab')
```

Cell 2: select the extracted checkout and install the pinned non-runtime packages. Do not run `pip install -e .`: the upstream package metadata still requires FlashAttention/Triton for the default backend. Source execution here intentionally avoids installing that default GPU stack.

```python
%cd /content/nano-vllm-inference-lab
!python -m pip install --disable-pip-version-check -r requirements-colab-t4.txt
```

Cell 3: execute in a fresh Python subprocess so any libraries previously imported into the notebook kernel cannot mask changed dependency versions.

```python
!python -m tools.t4_smoke --output /content/t4-smoke.json
```

Cell 4: download the evidence even if validation fails.

```python
from google.colab import files
files.download('/content/t4-smoke.json')
```

Do not add a payment method, upgrade the account, expose a web service or configure SSH for this exercise. It uses the assigned free notebook session; availability and quotas are controlled by Colab. Stop the GPU session after saving the results.

## What the smoke run verifies

1. Exact Python/PyTorch runtime family, available CUDA/NCCL, T4 compute capability and a real FP16 GPU matrix multiplication.
2. Attention/config tests run on CUDA FP16. Numerical attention uses `rtol=0.002, atol=0.002` (approximately two FP16 epsilons in absolute scale); cache/reference and configuration assertions also run. Unsupported GPU execution fails tests instead of being skipped.
3. Download the public Qwen3-0.6B model/tokenizer at immutable revision `c1899de289a04d12100db370d81485cdf75e47ca`, using [Hub revision pinning](https://huggingface.co/docs/huggingface_hub/guides/download). No Hugging Face access token is needed for this ungated snapshot.
4. Produce reference FP16 logits using Transformers eager attention, then release that reference model before loading nano-vLLM. Verify nano-vLLM's actual NCCL initialization, KV-block allocation, and logits for a short chat prompt, a 384-token prompt requiring two prefill chunks, and a second prompt reusing one full prefix block. The latter two prompts use synthetic repeated input IDs as numerical probes, not semantic quality examples.
5. Compare full last-position vocabulary logits with fixed `rtol=0.02, atol=0.1`; record maximum absolute error, RMSE and top-1 agreement. These are initial FP16 correctness thresholds for the full model, not bitwise equivalence. Failed comparisons remain failed; do not widen tolerances after a failed run to get a pass.
6. Generate up to 32 tokens for the chat prompt, enforce nonempty text and token bounds, and cleanly tear down the engine. Inspect the actual response yourself for coherence; a nonempty string alone does not prove semantic quality.

The JSON contains status, errors, environment/packages, model revision, source hashes, exact tokenized probes, engine settings and numerical checks. A reported peak memory value includes the reference-model phase and is diagnostic, not a nano-vLLM baseline measurement. No TTFT, ITL or throughput is reported by this launcher.

## Local tests and limits

With PyTorch, the pinned Transformers stack and CPU lab dependencies installed:

```text
python -m unittest discover -s tests -v
```

For the original lightweight environment without PyTorch, run only its six scheduler tests:

```text
.venv-cpu/Scripts/python.exe -m unittest discover -s tests -p test_cpu_scheduler_lab.py -v
```

Numerical attention tests load source without the package's GPU imports. Tiny-model integration tests load saved random weights through the real loader and compare nano-vLLM with Transformers across split prefill and decode, including top-1 agreement. They supply only rank/world-size queries for a single process; they do not test distributed communication. One test keeps a strict high-precision threshold (`rtol=0.0001, atol=0.00001`); a separate FP16 test uses the declared half-precision threshold (`0.002, 0.002`).

During development, the initial FP32 tiny-model test exposed an existing assumption: RMSNorm's in-place operations can alias residual storage when `.float()` does not make a copy. That is outside this FP16-only path; no normalization fix is bundled here. An initial Gloo attempt was unavailable on the local Windows environment, so actual NCCL remains an explicit Colab check rather than a claimed local result.

Sources: [SDPA masks and scale](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html), [math backend selection](https://docs.pytorch.org/docs/2.11/generated/torch.nn.attention.sdpa_kernel.html), [compiler stance](https://docs.pytorch.org/docs/2.11/generated/torch.compiler.set_stance.html), [Turing attention limitations](https://github.com/ssiu/flash-attention-turing#features), [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html).
