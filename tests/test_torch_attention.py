"""Numerical tests: requires PyTorch, but no CUDA, Triton or FlashAttention."""
import importlib
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_attention_modules():
    # Load source without the package's GPU engine initialization imports.
    package = ModuleType('nanovllm')
    package.__path__ = [str(ROOT / 'nanovllm')]
    with patch.dict(sys.modules):
        for key in list(sys.modules):
            if key == 'nanovllm' or key.startswith('nanovllm.'):
                del sys.modules[key]
        sys.modules['nanovllm'] = package
        context = importlib.import_module('nanovllm.utils.context')
        attention = importlib.import_module('nanovllm.layers.torch_attention')
        backend = importlib.import_module('nanovllm.layers.attention_backend')
        config = importlib.import_module('nanovllm.config')
        return context, attention, backend, config


def dense_reference(q, k, v, scale):
    """Independent per-query/per-head reference with suffix-aligned causality."""
    outputs = torch.empty_like(q)
    for i in range(len(q)):
        limit = len(k) - len(q) + i + 1
        for head in range(q.shape[1]):
            kv_head = head // (q.shape[1] // k.shape[1])
            scores = k[:limit, kv_head].float() @ q[i, head].float() * scale
            outputs[i, head] = scores.softmax(0) @ v[:limit, kv_head].float()
    return outputs


class TorchAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context, cls.attention, cls.backend, cls.config = load_attention_modules()

    def setUp(self):
        self.previous_device = torch.get_default_device()
        self.previous_dtype = torch.get_default_dtype()
        torch.set_default_device(os.environ.get('NANOVLLM_TEST_DEVICE', 'cpu'))
        torch.set_default_dtype(getattr(torch, os.environ.get('NANOVLLM_TEST_DTYPE', 'float32')))
        self.rtol, self.atol = (2e-3, 2e-3) if torch.get_default_dtype() == torch.float16 else (1e-5, 1e-6)
        torch.manual_seed(7)
        self.context.reset_context()
        self.layer = self.attention.TorchAttention(4, 8, 0.31, 2)

    def tearDown(self):
        self.context.reset_context()
        torch.set_default_device(self.previous_device)
        torch.set_default_dtype(self.previous_dtype)

    def tensors(self, length):
        return (torch.randn(length, 4, 8), torch.randn(length, 2, 8),
                torch.randn(length, 2, 8))

    def test_varlen_prefill_matches_dense_reference_without_cross_request_attention(self):
        q, k, v = self.tensors(5)
        self.context.set_context(True, torch.tensor([0, 2, 5]), torch.tensor([0, 2, 5]))
        actual = self.layer(q, k, v)
        expected = torch.cat([dense_reference(q[:2], k[:2], v[:2], 0.31),
                              dense_reference(q[2:], k[2:], v[2:], 0.31)])
        torch.testing.assert_close(actual, expected, rtol=self.rtol, atol=self.atol)
        k[2:] *= 100
        v[2:] *= 100
        torch.testing.assert_close(self.layer(q, k, v)[:2], actual[:2])

    def test_causal_prefill_cannot_see_future_values(self):
        q, k, v = self.tensors(3)
        self.context.set_context(True, torch.tensor([0, 3]), torch.tensor([0, 3]))
        before = self.layer(q, k, v)
        v[-1] += 1000
        after = self.layer(q, k, v)
        torch.testing.assert_close(before[:-1], after[:-1])

    def test_chunked_prefix_prefill_reads_noncontiguous_blocks_with_offset_mask(self):
        q, k, v = self.tensors(5)
        self.layer.k_cache = torch.zeros(4, 2, 2, 8)
        self.layer.v_cache = torch.zeros_like(self.layer.k_cache)
        # Logical blocks map to physical IDs 2, 0, 3; first three slots already computed.
        slots = torch.tensor([4, 5, 0, 1, 6])
        self.layer.k_cache.view(-1, 2, 8)[slots[:3]] = k[:3]
        self.layer.v_cache.view(-1, 2, 8)[slots[:3]] = v[:3]
        self.context.set_context(True, torch.tensor([0, 2]), torch.tensor([0, 5]),
                                 slot_mapping=slots[3:], block_tables=torch.tensor([[2, 0, 3]]))
        actual = self.layer(q[3:], k[3:], v[3:])
        expected = dense_reference(q[3:], k, v, 0.31)
        torch.testing.assert_close(actual, expected, rtol=self.rtol, atol=self.atol)
        torch.testing.assert_close(self.layer.k_cache.view(-1, 2, 8)[slots], k)

    def test_cached_decode_attends_entire_history_for_each_request(self):
        q, k, v = self.tensors(5)
        self.layer.k_cache = torch.zeros(4, 2, 2, 8)
        self.layer.v_cache = torch.zeros_like(self.layer.k_cache)
        slots = torch.tensor([4, 5, 0, 6, 7])
        self.layer.k_cache.view(-1, 2, 8)[slots] = k
        self.layer.v_cache.view(-1, 2, 8)[slots] = v
        self.context.set_context(False, slot_mapping=slots[[2, 4]],
                                 context_lens=torch.tensor([3, 2]),
                                 block_tables=torch.tensor([[2, 0], [3, -1]]))
        actual = self.layer(q[[2, 4]], k[[2, 4]], v[[2, 4]])
        expected = torch.stack([dense_reference(q[2:3], k[:3], v[:3], 0.31)[0],
                                dense_reference(q[4:5], k[3:], v[3:], 0.31)[0]])
        torch.testing.assert_close(actual.squeeze(1), expected, rtol=self.rtol, atol=self.atol)

    def test_padding_slots_are_not_written_and_invalid_slots_raise(self):
        _, k, v = self.tensors(2)
        kc, vc = torch.zeros(2, 2, 2, 8), torch.zeros(2, 2, 2, 8)
        self.attention.store_kvcache_torch(k, v, kc, vc, torch.tensor([1, -1]))
        torch.testing.assert_close(kc.view(-1, 2, 8)[1], k[0])
        self.assertEqual(torch.count_nonzero(kc.view(-1, 2, 8)[-1]).item(), 0)
        with self.assertRaises(ValueError):
            self.attention.store_kvcache_torch(k, v, kc, vc, torch.tensor([1, 4]))

    def test_backend_is_explicit_and_flashattn_remains_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.backend.get_attention_backend(), 'flashattn')
        with patch.dict(os.environ, {'NANOVLLM_ATTENTION_BACKEND': 'torch'}):
            self.assertEqual(self.backend.get_attention_backend(), 'torch')
        with patch.dict(os.environ, {'NANOVLLM_ATTENTION_BACKEND': 'typo'}):
            with self.assertRaises(ValueError):
                self.backend.get_attention_backend()

    def test_torch_configuration_requires_fp16_eager_and_single_gpu(self):
        hf = SimpleNamespace(dtype=torch.bfloat16, max_position_embeddings=4096)
        with patch.dict(os.environ, {'NANOVLLM_ATTENTION_BACKEND': 'torch'}), \
                patch.object(self.config.AutoConfig, 'from_pretrained', return_value=hf):
            with self.assertRaises(ValueError):
                self.config.Config(str(ROOT), enforce_eager=True)
            with self.assertRaises(ValueError):
                self.config.Config(str(ROOT), dtype='float16')
            with self.assertRaises(ValueError):
                self.config.Config(str(ROOT), dtype='float16', enforce_eager=True,
                                   tensor_parallel_size=2)
            config = self.config.Config(str(ROOT), dtype='float16', enforce_eager=True)
            self.assertEqual(config.hf_config.dtype, torch.float16)

    def test_default_configuration_preserves_model_dtype(self):
        hf = SimpleNamespace(dtype=torch.bfloat16, max_position_embeddings=4096)
        with patch.dict(os.environ, {'NANOVLLM_ATTENTION_BACKEND': 'flashattn'}), \
                patch.object(self.config.AutoConfig, 'from_pretrained', return_value=hf):
            config = self.config.Config(str(ROOT))
            self.assertEqual(config.hf_config.dtype, torch.bfloat16)
            with self.assertRaises(ValueError):
                self.config.Config(str(ROOT), dtype='typo')


if __name__ == '__main__':
    unittest.main()
