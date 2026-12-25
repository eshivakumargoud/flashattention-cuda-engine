import torch
from . import _C

def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = False) -> torch.Tensor:
    assert q.is_cuda and k.is_cuda and v.is_cuda
    return _C.flash_attention_forward(q, k, v, is_causal)

def naive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = False) -> torch.Tensor:
    assert q.is_cuda and k.is_cuda and v.is_cuda
    return _C.naive_attention_forward(q, k, v, is_causal)
