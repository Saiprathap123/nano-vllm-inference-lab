"""Correctness-oriented eager attention for small compatibility workloads."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanovllm.utils.context import get_context


def store_kvcache_torch(key, value, k_cache, v_cache, slot_mapping):
    if slot_mapping is None or slot_mapping.numel() != len(key):
        raise ValueError('One cache slot is required per new key/value position')
    slots = slot_mapping.long()
    capacity = k_cache.shape[0] * k_cache.shape[1]
    if ((slots < -1) | (slots >= capacity)).any().item():
        raise ValueError('Cache slot outside allocated storage')
    valid = slots >= 0
    k_cache.view(-1, *key.shape[1:])[slots[valid]] = key[valid]
    v_cache.view(-1, *value.shape[1:])[slots[valid]] = value[valid]


class TorchAttention(nn.Module):
    def __init__(self, num_heads, head_dim, scale, num_kv_heads):
        super().__init__()
        if num_heads % num_kv_heads:
            raise ValueError('Query heads must be divisible by KV heads')
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.head_dim, self.scale = head_dim, scale
        self.k_cache = self.v_cache = torch.tensor([])

    def _gather(self, cache, block_table, length):
        count = (length + cache.shape[1] - 1) // cache.shape[1]
        blocks = block_table[:count].long()
        if len(blocks) != count or ((blocks < 0) | (blocks >= len(cache))).any().item():
            raise ValueError('Block table does not cover the computed context')
        return cache[blocks].flatten(0, 1)[:length]

    def _attend(self, q, k, v):
        query_len, key_len = len(q), len(k)
        if not 0 < query_len <= key_len:
            raise ValueError('Queries must be a nonempty suffix of the computed context')
        # SDPA's non-square is_causal mask is upper-left aligned. Cached suffix
        # queries need absolute positions instead: row i can see through K-Q+i.
        # https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html
        positions = torch.arange(query_len, device=q.device) + key_len - query_len
        mask = torch.arange(key_len, device=q.device)[None, :] <= positions[:, None]
        repeats = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            output = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0), attn_mask=mask,
                dropout_p=0.0, is_causal=False, scale=self.scale,
            )
        return output.squeeze(0).transpose(0, 1).contiguous()

    def forward(self, q, k, v):
        context = get_context()
        if self.k_cache.numel():
            store_kvcache_torch(k, v, self.k_cache, self.v_cache, context.slot_mapping)
        outputs = []
        if context.is_prefill:
            query_offsets = context.cu_seqlens_q.tolist()
            key_offsets = context.cu_seqlens_k.tolist()
            for i, (start, end) in enumerate(zip(query_offsets, query_offsets[1:])):
                if context.block_tables is None:
                    keys = k[key_offsets[i]:key_offsets[i + 1]]
                    values = v[key_offsets[i]:key_offsets[i + 1]]
                else:
                    length = key_offsets[i + 1] - key_offsets[i]
                    keys = self._gather(self.k_cache, context.block_tables[i], length)
                    values = self._gather(self.v_cache, context.block_tables[i], length)
                outputs.append(self._attend(q[start:end], keys, values))
            return torch.cat(outputs)
        for i, length in enumerate(context.context_lens.tolist()):
            keys = self._gather(self.k_cache, context.block_tables[i], length)
            values = self._gather(self.v_cache, context.block_tables[i], length)
            outputs.append(self._attend(q[i:i + 1], keys, values))
        return torch.cat(outputs).unsqueeze(1)
