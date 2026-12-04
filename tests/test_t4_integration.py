"""Offline tiny-model validation; no downloaded weights or GPU required."""
import os
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist


class TinyModelCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.previous_dtype = torch.get_default_dtype()

    def tearDown(self):
        torch.set_default_dtype(self.previous_dtype)

    def test_loaded_weights_match_transformers_through_chunked_prefill_and_decode(self):
        self.check_model(torch.float64, rtol=1e-4, atol=1e-5)

    def test_fp16_model_matches_reference_with_half_precision_tolerance(self):
        # Two FP16 epsilons, matching the predeclared GPU attention tolerance.
        # Keep the stricter high-precision comparison as a separate test.
        self.check_model(torch.float16, rtol=2e-3, atol=2e-3)

    def check_model(self, dtype, rtol, atol):
        # FP32 is excluded: existing in-place normalization can alias FP32
        # residual storage. The compatibility runner explicitly requires FP16.
        torch.set_default_dtype(dtype)
        from transformers import Qwen3Config, Qwen3ForCausalLM as ReferenceModel

        with patch.dict(os.environ, {'NANOVLLM_ATTENTION_BACKEND': 'torch'}):
            from nanovllm.models.qwen3 import Qwen3ForCausalLM
            from nanovllm.utils.context import set_context, reset_context
            from nanovllm.utils.loader import load_model

            config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                                 num_hidden_layers=2, num_attention_heads=4,
                                 num_key_value_heads=2, head_dim=8,
                                 max_position_embeddings=64, tie_word_embeddings=True,
                                 attention_bias=False)
            config._attn_implementation = 'eager'
            torch.manual_seed(42)
            reference = ReferenceModel(config).eval()
            with tempfile.TemporaryDirectory() as directory:
                reference.save_pretrained(directory)
                # Only the single-rank topology queries are supplied here. No
                # distributed communication is exercised by this CPU math test;
                # the Colab smoke runner checks real NCCL initialization.
                rank = patch.object(dist, 'get_rank', return_value=0)
                world_size = patch.object(dist, 'get_world_size', return_value=1)
                rank.start()
                world_size.start()
                try:
                    model = Qwen3ForCausalLM(config).eval()
                    load_model(model, directory)
                    for module in model.modules():
                        if hasattr(module, 'k_cache'):
                            module.k_cache = torch.zeros(2, 4, 2, 8)
                            module.v_cache = torch.zeros_like(module.k_cache)
                    tokens = torch.tensor([4, 8, 12, 16, 20, 6])
                    slots = torch.tensor([4, 5, 6, 7, 0, 1])
                    with torch.inference_mode(), torch.compiler.set_stance('force_eager'):
                        for start, end, prefill in [(0, 3, True), (3, 5, True), (5, 6, False)]:
                            if prefill:
                                set_context(True, torch.tensor([0, end - start]),
                                            torch.tensor([0, end]), slot_mapping=slots[start:end],
                                            block_tables=torch.tensor([[1, 0]]) if start else None)
                            else:
                                set_context(False, slot_mapping=slots[start:end],
                                            context_lens=torch.tensor([end]),
                                            block_tables=torch.tensor([[1, 0]]))
                            actual = model.compute_logits(model(tokens[start:end], torch.arange(start, end)))
                            expected = reference(tokens[:end].unsqueeze(0), use_cache=False).logits[:, -1]
                            with self.subTest(start=start, end=end):
                                torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
                                self.assertEqual(actual.argmax().item(), expected.argmax().item())
                finally:
                    reset_context()
                    world_size.stop()
                    rank.stop()


if __name__ == '__main__':
    unittest.main()
