# FlashAttention-Inspired CUDA Attention Engine

Tiled, IO-aware exact Scaled Dot-Product Attention implemented in CUDA C++ with PyTorch bindings.

## Architecture & Algorithm
Standard attention materializes the $O(N^2)$ attention score matrix $S = QK^T / \sqrt{d}$ and probability matrix $P = \text{softmax}(S)$ in High Bandwidth Memory (HBM), creating severe memory bandwidth bottlenecks.

This engine implements the **FlashAttention forward pass**:
1. **Tiling ($B_r \times B_c$)**: Splits $Q$ into blocks of size $B_r$ and $K, V$ into blocks of size $B_c$ loaded into on-chip SRAM (`__shared__` memory).
2. **Online Softmax Rescaling**: Maintains per-row running maximum $m_i$ and exponential sum $\ell_i$ across key-value tiles:
   $$m_i^{\text{new}} = \max(m_i, \tilde{m}_{ij}), \quad \ell_i^{\text{new}} = e^{m_i - m_i^{\text{new}}}\ell_i + e^{\tilde{m}_{ij} - m_i^{\text{new}}}\tilde{\ell}_{ij}$$
   $$O_i^{\text{new}} = \text{diag}(\ell_i^{\text{new}})^{-1} \left( \text{diag}(\ell_i) e^{m_i - m_i^{\text{new}}} O_i + e^{\tilde{m}_{ij} - m_i^{\text{new}}} \tilde{P}_{ij} V_j \right)$$
3. **Causal Masking & Variable Sequence Lengths**: Supports autoregressive causal masking (`is_causal=True`) with early tile skipping when $j_{\text{start}} > i_{\text{end}}$, plus arbitrary sequence lengths not divisible by tile dimensions.
4. **Baseline Comparison**: Includes both a **Naive 3-Pass Attention** implementation and the **Tiled FlashAttention** kernel to benchmark latency, TFLOPS, and peak HBM footprint (`torch.cuda.max_memory_allocated()`).

## Build & Run
```bash
pip install -e . --no-build-isolation
python tests/test_attention.py
python benchmarks/bench_attention.py
```
