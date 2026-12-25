#include <torch/extension.h>
#include "attention.h"

// Materializes full [B, H, N, N] attention matrix in HBM for memory & latency comparison
torch::Tensor launch_naive_attention_forward(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool is_causal) {

    int N = Q.size(2);
    int D = Q.size(3);
    float scale = 1.0f / std::sqrt(static_cast<float>(D));

    auto scores = torch::matmul(Q, K.transpose(-2, -1)) * scale;
    if (is_causal) {
        auto mask = torch::ones({N, N}, Q.options().dtype(torch::kBool)).triu(1);
        scores = scores.masked_fill(mask, -std::numeric_limits<float>::infinity());
    }
    auto probs = torch::softmax(scores, -1);
    return torch::matmul(probs, V);
}
