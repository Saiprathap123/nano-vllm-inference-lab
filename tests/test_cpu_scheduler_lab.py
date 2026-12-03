import sys
import unittest

from tools.cpu_scheduler_lab import load_cpu_components, make_scheduler, run_three_requests


class CpuSchedulerLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.components = load_cpu_components()

    def sequence(self, tokens, output_tokens=3):
        return self.components.Sequence(
            tokens,
            self.components.SamplingParams(max_tokens=output_tokens, ignore_eos=True),
        )

    def complete_step(self, scheduler):
        selected, prefill = scheduler.schedule()
        scheduler.postprocess(selected, [9000] * len(selected), prefill)
        return selected, prefill

    def test_three_requests_follow_prefill_priority_and_release_all_blocks(self):
        trace = run_three_requests(self.components)
        self.assertEqual(
            [(row['phase'], row['selected']) for row in trace],
            [('prefill', ['A', 'B']), ('prefill', ['C']),
             ('decode', ['A', 'B']), ('decode', ['A', 'B']),
             ('decode', ['B', 'C']), ('decode', ['B'])],
        )
        self.assertEqual(trace[0]['waiting_after'], ['C'])
        self.assertEqual(trace[1]['running_after'], ['A', 'B', 'C'])
        self.assertEqual([row['free_blocks_after'] for row in trace], [8, 7, 7, 8, 9, 10])
        self.assertEqual(trace[-1]['completion_tokens'], {'A': 3, 'B': 5, 'C': 2})
        self.assertEqual(trace[-1]['running_after'], [])

    def test_chunked_prefill_reserves_whole_prompt_without_emitting_early_token(self):
        scheduler = make_scheduler(self.components, token_budget=1024)
        seq = self.sequence([11] * 2000)
        scheduler.add(seq)
        self.complete_step(scheduler)
        self.assertEqual(seq.num_cached_tokens, 1024)
        self.assertEqual(seq.num_completion_tokens, 0)
        self.assertEqual(len(seq.block_table), 8)
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 2)
        self.assertEqual(list(scheduler.waiting), [seq])
        self.complete_step(scheduler)
        self.assertEqual(seq.num_cached_tokens, 2000)
        self.assertEqual(seq.num_completion_tokens, 1)
        self.assertEqual(list(scheduler.running), [seq])

    def test_seven_blocks_cannot_admit_2000_token_uncached_prompt(self):
        scheduler = make_scheduler(self.components, blocks=7, token_budget=1024)
        seq = self.sequence([11] * 2000)
        self.assertEqual(scheduler.block_manager.can_allocate(seq), -1)
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 7)
        self.assertEqual(seq.block_table, [])

    def test_prefix_blocks_are_shared_until_last_reference_released(self):
        scheduler = make_scheduler(self.components, token_budget=1024)
        first = self.sequence([11] * 512)
        scheduler.add(first)
        self.complete_step(scheduler)
        second = self.sequence([11] * 512)
        self.assertEqual(scheduler.block_manager.can_allocate(second), 1)
        scheduler.add(second)
        selected, prefill = scheduler.schedule()
        self.assertTrue(prefill)
        self.assertEqual(selected, [second])
        self.assertEqual(second.num_cached_tokens, 256)
        self.assertEqual(second.num_scheduled_tokens, 256)
        shared = first.block_table[0]
        self.assertEqual(second.block_table[0], shared)
        self.assertEqual(scheduler.block_manager.blocks[shared].ref_count, 2)
        scheduler.block_manager.deallocate(first)
        self.assertEqual(scheduler.block_manager.blocks[shared].ref_count, 1)
        self.assertNotIn(shared, scheduler.block_manager.free_block_ids)
        scheduler.block_manager.deallocate(second)
        self.assertEqual(scheduler.block_manager.blocks[shared].ref_count, 0)
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 10)

    def test_memory_pressure_preempts_tail_but_preserves_generated_ids(self):
        scheduler = make_scheduler(self.components, blocks=2, token_budget=512)
        first = self.sequence([11] * 256)
        second = self.sequence([22] * 256)
        scheduler.add(first)
        scheduler.add(second)
        self.complete_step(scheduler)
        saved_ids = second.token_ids.copy()
        selected, prefill = scheduler.schedule()
        self.assertFalse(prefill)
        self.assertEqual(selected, [first])
        self.assertEqual(list(scheduler.waiting), [second])
        self.assertEqual(second.token_ids, saved_ids)
        self.assertEqual(second.num_completion_tokens, 1)
        self.assertEqual(second.block_table, [])
        self.assertEqual(second.num_cached_tokens, 0)
        self.assertEqual(len(first.block_table), 2)
        scheduler.postprocess(selected, [9001], prefill)
        self.complete_step(scheduler)  # First finishes; second still cannot fit beforehand.
        selected, prefill = scheduler.schedule()
        self.assertTrue(prefill)
        self.assertEqual(selected, [second])
        scheduler.postprocess(selected, [9002], prefill)
        self.assertEqual(second.token_ids[:len(saved_ids)], saved_ids)
        self.assertEqual(second.num_completion_tokens, 2)
        self.complete_step(scheduler)
        self.assertTrue(scheduler.is_finished())
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 2)

    def test_loader_restores_package_namespace_and_avoids_gpu_imports(self):
        before = {key: value for key, value in sys.modules.items()
                  if key == 'nanovllm' or key.startswith('nanovllm.')}
        gpu_before = {key for key in sys.modules if key == 'torch' or key.startswith('torch.')}
        load_cpu_components()
        after = {key: value for key, value in sys.modules.items()
                 if key == 'nanovllm' or key.startswith('nanovllm.')}
        self.assertEqual(before, after)
        self.assertEqual(gpu_before, {key for key in sys.modules
                                    if key == 'torch' or key.startswith('torch.')})


if __name__ == '__main__':
    unittest.main()
