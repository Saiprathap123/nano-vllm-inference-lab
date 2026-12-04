import os
from dataclasses import dataclass
import torch
from transformers import AutoConfig
from nanovllm.layers.attention_backend import get_attention_backend


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    dtype: str | None = None

    def __post_init__(self):
        if self.dtype not in (None, 'float16', 'bfloat16', 'float32'):
            raise ValueError('dtype must be float16, bfloat16, float32, or None')
        if get_attention_backend() == 'torch':
            if not self.enforce_eager or self.tensor_parallel_size != 1:
                raise ValueError('The torch attention backend requires eager, single-GPU execution')
            if self.dtype != 'float16':
                raise ValueError('The experimental T4 backend requires explicit dtype="float16"')
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        if self.dtype is not None:
            self.hf_config.dtype = getattr(torch, self.dtype)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
