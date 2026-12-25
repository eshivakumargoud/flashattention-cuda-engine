#include <torch/extension.h>
#include "attention.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flash_attention_forward", &launch_flash_attention_forward, "Tiled FlashAttention Forward");
    m.def("naive_attention_forward", &launch_naive_attention_forward, "Naive Materialized Attention Forward");
}
