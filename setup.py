import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="flash_attn_engine",
    version="0.1.0",
    description="FlashAttention-Inspired Tiled CUDA Attention Engine",
    packages=["flash_attn_engine"],
    ext_modules=[
        CUDAExtension(
            name="flash_attn_engine._C",
            sources=[
                "csrc/bindings.cpp",
                "csrc/flash_attention.cu",
                "csrc/naive_attention.cu",
            ],
            include_dirs=[os.path.abspath("csrc/include")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "-std=c++17", "--use_fast_math"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
