"""Run the existing scheduler with synthetic tokens, without GPU model execution."""

import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import platform
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy
import xxhash


ROOT = Path(__file__).resolve().parents[1]


def load_cpu_components():
    """Load real CPU modules while bypassing GPU imports in nanovllm.__init__.

    Config is only a type annotation in Scheduler; the exercise supplies explicit
    settings instead of loading a Hugging Face model config. No scheduler, block
    manager, sequence, or hash implementation is replaced. The temporary package
    namespace is restored on exit. Use this loader only in the single-threaded lab.
    """
    package = ModuleType('nanovllm')
    package.__path__ = [str(ROOT / 'nanovllm')]
    engine = ModuleType('nanovllm.engine')
    engine.__path__ = [str(ROOT / 'nanovllm' / 'engine')]
    config = ModuleType('nanovllm.config')
    config.Config = SimpleNamespace
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name == 'nanovllm' or name.startswith('nanovllm.'):
                del sys.modules[name]
        sys.modules.update({'nanovllm': package, 'nanovllm.engine': engine,
                            'nanovllm.config': config})
        scheduler = importlib.import_module('nanovllm.engine.scheduler')
        sequence = importlib.import_module('nanovllm.engine.sequence')
        sampling = importlib.import_module('nanovllm.sampling_params')
        return SimpleNamespace(Scheduler=scheduler.Scheduler, Sequence=sequence.Sequence,
                               SamplingParams=sampling.SamplingParams)


def make_scheduler(components, *, blocks=10, token_budget=256, max_seqs=2):
    settings = SimpleNamespace(
        max_num_seqs=max_seqs, max_num_batched_tokens=token_budget,
        eos=-1, kvcache_block_size=256, num_kvcache_blocks=blocks,
    )
    return components.Scheduler(settings)


def check_block_accounting(scheduler, sequences):
    manager = scheduler.block_manager
    references = Counter(block for seq in sequences for block in seq.block_table)
    free = set(manager.free_block_ids)
    all_blocks = set(range(len(manager.blocks)))
    if (len(free) != len(manager.free_block_ids)
            or free & manager.used_block_ids
            or free | manager.used_block_ids != all_blocks
            or set(references) != manager.used_block_ids):
        raise RuntimeError('KV block partition does not match sequence ownership')
    for block in manager.blocks:
        if block.ref_count != references[block.block_id]:
            raise RuntimeError('KV block reference count does not match ownership')


def run_three_requests(components):
    scheduler = make_scheduler(components)
    requests = {
        label: components.Sequence(
            [prompt_id] * 128,
            components.SamplingParams(max_tokens=output_tokens, ignore_eos=True),
        )
        for label, prompt_id, output_tokens in [('A', 11, 3), ('B', 22, 5), ('C', 33, 2)]
    }
    labels = {seq.seq_id: label for label, seq in requests.items()}

    def names(seqs):
        return [labels[seq.seq_id] for seq in seqs]

    for seq in requests.values():
        scheduler.add(seq)
    trace = []
    while not scheduler.is_finished():
        if len(trace) >= 20:
            raise RuntimeError('Exercise did not finish within its expected step bound')
        row = {'step': len(trace) + 1,
               'waiting_before': names(scheduler.waiting),
               'running_before': names(scheduler.running)}
        selected, prefill = scheduler.schedule()
        row.update(phase='prefill' if prefill else 'decode', selected=names(selected),
                   scheduled_tokens={labels[seq.seq_id]: seq.num_scheduled_tokens
                                     for seq in selected})
        # Stand in for sampled IDs. No model, logits, attention or GPU KV tensors.
        scheduler.postprocess(selected, [10000 + row['step']] * len(selected), prefill)
        check_block_accounting(scheduler, requests.values())
        row.update(waiting_after=names(scheduler.waiting),
                   running_after=names(scheduler.running),
                   completion_tokens={label: seq.num_completion_tokens
                                      for label, seq in requests.items()},
                   free_blocks_after=len(scheduler.block_manager.free_block_ids))
        trace.append(row)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path, help='Save the observed metadata trace')
    args = parser.parse_args()
    trace = run_three_requests(load_cpu_components())
    print('CPU scheduler exercise: synthetic tokens, real scheduler/cache metadata.')
    print('No model inference, GPU KV tensors, or performance measurements.\n')
    print('step  phase    selected  waiting after  running after  free blocks')
    for row in trace:
        print(f"{row['step']:>4}  {row['phase']:<7}  {','.join(row['selected']):<8}  "
              f"{','.join(row['waiting_after']) or '-':<13}  "
              f"{','.join(row['running_after']) or '-':<13}  {row['free_blocks_after']}")
    if args.json:
        source_paths = ['nanovllm/engine/scheduler.py', 'nanovllm/engine/sequence.py',
                        'nanovllm/engine/block_manager.py', 'nanovllm/sampling_params.py']
        result = {
            'kind': 'cpu_scheduler_metadata_exercise', 'model_inference': False,
            'synthetic_tokens': True, 'performance_measurements': False,
            'environment': {'python': platform.python_version(),
                            'platform': platform.platform(),
                            'numpy': numpy.__version__, 'xxhash': xxhash.VERSION},
            'config': {'max_num_seqs': 2, 'max_num_batched_tokens': 256,
                       'kvcache_block_size': 256, 'num_kvcache_blocks': 10},
            'requests': [{'label': label, 'prompt_tokens': 128, 'max_tokens': limit,
                          'prompt_token_id': token, 'ignore_eos': True}
                         for label, token, limit in [('A', 11, 3), ('B', 22, 5), ('C', 33, 2)]],
            'source_sha256': {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                              for path in source_paths},
            'steps': trace,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(f'\nSaved trace: {args.json}')


if __name__ == '__main__':
    main()
