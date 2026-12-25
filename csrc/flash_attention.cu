#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cmath>
#include "attention.h"

constexpr int BR = 32;
constexpr int BC = 32;
constexpr int MAX_D = 128;

// Tiled IO-aware FlashAttention Forward Kernel
// Q, K, V: [B, H, N, D]
__global__ void flash_attention_fwd_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int B, int H, int N, int D,
    float scale,
    bool is_causal) {

    // Shared memory tiles for Q_i [BR x D], K_j [BC x D], V_j [BC x D], and S_ij [BR x BC]
    __shared__ float sQ[BR][MAX_D + 1];
    __shared__ float sK[BC][MAX_D + 1];
    __shared__ float sV[BC][MAX_D + 1];
    __shared__ float sS[BR][BC + 1];

    int bh = blockIdx.y;
    int q_tile_idx = blockIdx.x;

    int q_start = q_tile_idx * BR;
    if (q_start >= N) return;

    int tid = threadIdx.x; // 0 .. BR*BC - 1 (32 * 32 = 1024 threads)
    int row = tid / BC;    // 0 .. BR - 1
    int col = tid % BC;    // 0 .. BC - 1

    int batch_head_offset = bh * N * D;
    const float* Q_bh = Q + batch_head_offset;
    const float* K_bh = K + batch_head_offset;
    const float* V_bh = V + batch_head_offset;
    float* O_bh       = O + batch_head_offset;

    // Load Q_i tile into SRAM and initialize output accumulator in registers
    int global_q_row = q_start + row;
    for (int d = col; d < D; d += BC) {
        sQ[row][d] = (global_q_row < N) ? Q_bh[global_q_row * D + d] : 0.0f;
    }

    // Each row's online softmax statistics (maintained by threads with col == 0, broadcast via sS)
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    // Register accumulator for O_i[row][d] distributed across col threads
    float acc_o[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // supports D up to 128 (4 * 32)
    __syncthreads();

    int num_kv_tiles = (N + BC - 1) / BC;
    for (int j = 0; j < num_kv_tiles; ++j) {
        int kv_start = j * BC;

        // Causal early-exit optimization: entire K_j block is strictly in the future
        if (is_causal && kv_start > (q_start + BR - 1)) {
            break;
        }

        // Cooperatively load K_j and V_j tiles into SRAM
        int global_kv_row = kv_start + row;
        for (int d = col; d < D; d += BC) {
            if (global_kv_row < N) {
                sK[row][d] = K_bh[global_kv_row * D + d];
                sV[row][d] = V_bh[global_kv_row * D + d];
            } else {
                sK[row][d] = 0.0f;
                sV[row][d] = 0.0f;
            }
        }
        __syncthreads();

        // Compute S_ij[row][col] = scale * dot(sQ[row], sK[col])
        float score = -FLT_MAX;
        if (global_q_row < N && (kv_start + col) < N) {
            if (!is_causal || (kv_start + col) <= global_q_row) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    dot = fmaf(sQ[row][d], sK[col][d], dot);
                }
                score = dot * scale;
            }
        }
        sS[row][col] = score;
        __syncthreads();

        // Row-wise online softmax update across BC=32 columns
        float row_max = -FLT_MAX;
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            row_max = fmaxf(row_max, sS[row][c]);
        }

        float m_new = fmaxf(m_i, row_max);
        float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);

        float p_val = (score == -FLT_MAX) ? 0.0f : expf(score - m_new);
        sS[row][col] = p_val;
        __syncthreads();

        float row_sum = 0.0f;
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            row_sum += sS[row][c];
        }

        float l_new = alpha * l_i + row_sum;

        // Rescale previous O_i accumulator and accumulate P_ij * V_j
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int d = col + step * BC;
            if (d < D) {
                float pv = 0.0f;
                #pragma unroll
                for (int c = 0; c < BC; ++c) {
                    pv = fmaf(sS[row][c], sV[c][d], pv);
                }
                acc_o[step] = acc_o[step] * alpha + pv;
            }
        }

        m_i = m_new;
        l_i = l_new;
        __syncthreads();
    }

    // Final normalization by l_i and write back to HBM
    if (global_q_row < N) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int d = col + step * BC;
            if (d < D) {
                O_bh[global_q_row * D + d] = acc_o[step] * inv_l;
            }
        }
    }
}

torch::Tensor launch_flash_attention_forward(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool is_causal) {

    TORCH_CHECK(Q.dim() == 4, "Expected 4D tensor [B, H, N, D]");
    int B = Q.size(0);
    int H = Q.size(1);
    int N = Q.size(2);
    int D = Q.size(3);
    TORCH_CHECK(D <= MAX_D, "head_dim must be <= 128");

    auto orig_dtype = Q.scalar_type();
    auto Qf = Q.to(torch::kFloat32).contiguous();
    auto Kf = K.to(torch::kFloat32).contiguous();
    auto Vf = V.to(torch::kFloat32).contiguous();
    auto Of = torch::empty_like(Qf);

    float scale = 1.0f / std::sqrt(static_cast<float>(D));
    dim3 grid((N + BR - 1) / BR, B * H);
    dim3 block(BR * BC); // 1024 threads

    flash_attention_fwd_kernel<<<grid, block>>>(
        Qf.data_ptr<float>(),
        Kf.data_ptr<float>(),
        Vf.data_ptr<float>(),
        Of.data_ptr<float>(),
        B, H, N, D, scale, is_causal);

    return Of.to(orig_dtype);
}
