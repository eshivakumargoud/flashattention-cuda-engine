import torch
import torch.nn.functional as F
from flash_attn_engine import flash_attention

def test_variable_seq_lengths():
    torch.manual_seed(123)
    device = "cuda"
    configs = [
        (2, 4, 64, 64, False),
        (2, 4, 128, 64, True),
        (1, 8, 333, 64, False),   # Non-multiple of tile size 32
        (2, 4, 517, 128, True),   # Non-multiple + causal + D=128
        (1, 4, 1024, 64, True),
    ]
    for B, H, N, D, causal in configs:
        q = torch.randn(B, H, N, D, device=device, dtype=torch.float32)
        k = torch.randn(B, H, N, D, device=device, dtype=torch.float32)
        v = torch.randn(B, H, N, D, device=device, dtype=torch.float32)

        out = flash_attention(q, k, v, is_causal=causal)
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)

        max_err = (out - ref).abs().max().item()
        assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4), f"Mismatch for N={N}, causal={causal}: {max_err}"
        print(f"[PASS] B={B}, H={H}, N={N:4d}, D={D:3d}, causal={str(causal):5s} | max_err={max_err:.2e}")

if __name__ == "__main__":
    test_variable_seq_lengths()
