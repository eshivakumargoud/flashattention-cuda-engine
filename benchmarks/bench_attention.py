import torch
from flash_attn_engine import flash_attention, naive_attention

def profile_fn(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()

    avg_ms = start.elapsed_time(end) / iters
    peak_extra_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 ** 2)
    return avg_ms, peak_extra_mb

def main():
    B, H, D = 4, 12, 64
    seq_lens = [512, 1024, 2048, 4096]
    print(f"{'SeqLen':>6} | {'Naive (ms)':>10} | {'Flash (ms)':>10} | {'Speedup':>7} | {'Naive Mem(MB)':>13} | {'Flash Mem(MB)':>13} | {'Flash TFLOPS':>12}")
    print("-" * 88)

    for N in seq_lens:
        q = torch.randn(B, H, N, D, device="cuda", dtype=torch.float32)
        k = torch.randn(B, H, N, D, device="cuda", dtype=torch.float32)
        v = torch.randn(B, H, N, D, device="cuda", dtype=torch.float32)

        t_naive, m_naive = profile_fn(lambda: naive_attention(q, k, v, is_causal=True))
        t_flash, m_flash = profile_fn(lambda: flash_attention(q, k, v, is_causal=True))

        # Causal attention FLOPs ~ 2 * B * H * N^2 * D
        flops = 2.0 * B * H * (N ** 2) * D
        tflops = (flops / 1e12) / (t_flash / 1e3)
        print(f"{N:6d} | {t_naive:10.3f} | {t_flash:10.3f} | {t_naive/t_flash:6.2f}x | {m_naive:13.2f} | {m_flash:13.2f} | {tflops:12.2f}")

if __name__ == "__main__":
    main()
