#pragma once
#include <torch/extension.h>

torch::Tensor launch_flash_attention_forward(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool is_causal);

torch::Tensor launch_naive_attention_forward(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool is_causal);
