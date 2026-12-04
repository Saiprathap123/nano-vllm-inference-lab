"""Experimental T4 validation. Writes evidence; does not measure performance."""
import argparse
import atexit
import gc
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback


MODEL_ID = 'Qwen/Qwen3-0.6B'
MODEL_REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
ROOT = Path(__file__).resolve().parents[1]


def validate_runtime(torch):
    if sys.version_info[:2] != (3, 12) or torch.__version__ != '2.11.0+cu128':
        raise RuntimeError('Use Colab runtime 2026.07: Python 3.12 / torch 2.11.0+cu128')
    if not torch.cuda.is_available() or not torch.distributed.is_nccl_available():
        raise RuntimeError('CUDA and NCCL must both be available')
    if torch.cuda.get_device_capability(0) != (7, 5):
        raise RuntimeError('This validation configuration targets the T4 (compute capability 7.5)')
    product = torch.ones(16, 16, device='cuda', dtype=torch.float16) @ torch.ones(
        16, 16, device='cuda', dtype=torch.float16)
    torch.testing.assert_close(product, torch.full_like(product, 16))
    torch.cuda.synchronize()


def run_checks(report):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    report['environment'].update(
        torch=torch.__version__, cuda_build=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
    )
    validate_runtime(torch)
    report['environment'].update(gpu=torch.cuda.get_device_name(0),
                                 capability=list(torch.cuda.get_device_capability(0)),
                                 gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
    report['fp16_matmul_passed'] = True
    os.environ['NANOVLLM_ATTENTION_BACKEND'] = 'torch'
    numerical_env = dict(os.environ, NANOVLLM_TEST_DEVICE='cuda', NANOVLLM_TEST_DTYPE='float16')
    numerical = subprocess.run(
        [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests',
         '-p', 'test_torch_attention.py', '-v'],
        cwd=ROOT, env=numerical_env, text=True, capture_output=True,
    )
    report['gpu_attention_tests'] = {'returncode': numerical.returncode,
                                    'stdout': numerical.stdout, 'stderr': numerical.stderr}
    print(numerical.stdout, numerical.stderr, flush=True)
    numerical.check_returncode()
    path = snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                             allow_patterns=['*.json', '*.safetensors', '*.txt', 'LICENSE'])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prompt = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': 'Explain KV caching in one short sentence.'}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    short_ids = tokenizer.encode(prompt)
    repeated_id = tokenizer.encode('Hello', add_special_tokens=False)[0]
    long_ids = [repeated_id] * 384
    shared_ids = long_ids[:-1] + tokenizer.encode(' world', add_special_tokens=False)[:1]
    cases = [('short', short_ids), ('chunked', long_ids), ('shared_prefix', shared_ids)]
    if not short_ids or len(short_ids) + 32 > 512 or len(shared_ids) != 384:
        raise RuntimeError('Smoke prompts do not fit the declared workload')
    report['workloads'] = {name: ids for name, ids in cases}
    torch.manual_seed(0)
    reference = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float16, attn_implementation='eager', local_files_only=True,
    ).to('cuda').eval()
    expected = {}
    with torch.inference_mode():
        for name, ids in cases:
            inputs = torch.tensor([ids], device='cuda')
            expected[name] = reference(inputs, use_cache=False).logits[0, -1].float().cpu()
    del reference, inputs
    gc.collect()
    torch.cuda.empty_cache()

    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.sequence import Sequence
    settings = dict(dtype='float16', enforce_eager=True, tensor_parallel_size=1,
                    max_model_len=512, max_num_batched_tokens=256, max_num_seqs=2,
                    gpu_memory_utilization=0.45)
    report['engine_settings'] = settings
    engine = LLM(path, **settings)
    report['nccl_initialized'] = torch.distributed.is_initialized()
    report['kv_blocks'] = engine.model_runner.config.num_kvcache_blocks
    report['logit_checks'] = []
    try:
        for name, ids in cases:
            params = SamplingParams(temperature=0.6, max_tokens=1, ignore_eos=True)
            reusable = engine.scheduler.block_manager.can_allocate(Sequence(ids, params))
            captured = []

            def capture_logits(module, args):
                captured.append(args[0].detach().float().cpu())

            hook = engine.model_runner.sampler.register_forward_pre_hook(capture_logits)
            try:
                output = engine.generate([ids], params, use_tqdm=False)
            finally:
                hook.remove()
            actual = captured[-1][0]
            delta = actual - expected[name]
            report['logit_checks'].append({
                'case': name, 'prefill_chunks': len(captured),
                'reusable_blocks_before': reusable,
                'max_abs_error': delta.abs().max().item(),
                'rmse': delta.square().mean().sqrt().item(),
                'top1_equal': actual.argmax().item() == expected[name].argmax().item(),
                'rtol': 0.02, 'atol': 0.1,
            })
            if not torch.isfinite(actual).all().item():
                raise RuntimeError(f'Nonfinite logits in {name}')
            torch.testing.assert_close(actual, expected[name], rtol=0.02, atol=0.1)
            if len(output[0]['token_ids']) != 1:
                raise RuntimeError(f'Wrong output token count in {name}')
            if name == 'chunked' and len(captured) != 2:
                raise RuntimeError('Chunked validation did not execute two prefill chunks')
            if name == 'shared_prefix' and reusable != 1:
                raise RuntimeError('Prefix validation did not reuse exactly one full block')
        output = engine.generate([short_ids], SamplingParams(temperature=0.6, max_tokens=32),
                                 use_tqdm=False)[0]
        if not output['text'].strip() or not 0 < len(output['token_ids']) <= 32:
            raise RuntimeError('Completion is empty or outside requested bounds')
        report['completion'] = output
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        print('\nCompletion:', output['text'], flush=True)
    finally:
        atexit.unregister(engine.exit)
        engine.exit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('artifacts/t4-smoke.json'))
    args = parser.parse_args()
    report = {
        'kind': 'experimental_t4_correctness_smoke', 'status': 'failed',
        'performance_benchmark': False, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
        'environment': {'python': platform.python_version(), 'platform': platform.platform()},
        'packages': dict(sorted((dist.metadata['Name'], dist.version)
                                for dist in metadata.distributions() if dist.metadata['Name'])),
        'source_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted((ROOT / 'nanovllm').rglob('*.py'))},
    }
    try:
        run_checks(report)
        report['status'] = 'passed'
    except Exception:
        report['error'] = traceback.format_exc()
        print(report['error'], file=sys.stderr)
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(f"\nValidation {report['status']}; evidence saved to {args.output}", flush=True)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
