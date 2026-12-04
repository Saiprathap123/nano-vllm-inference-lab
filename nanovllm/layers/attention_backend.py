"""Explicit backend selection; the default never silently falls back."""
import os


def get_attention_backend():
    backend = os.environ.get('NANOVLLM_ATTENTION_BACKEND', 'flashattn')
    if backend not in ('flashattn', 'torch'):
        raise ValueError('NANOVLLM_ATTENTION_BACKEND must be flashattn or torch')
    return backend


def get_attention_class():
    if get_attention_backend() == 'torch':
        from nanovllm.layers.torch_attention import TorchAttention
        return TorchAttention
    from nanovllm.layers.attention import Attention
    return Attention
