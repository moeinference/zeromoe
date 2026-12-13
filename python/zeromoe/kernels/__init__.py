"""Zero-Permutation Progressive `2+2` Bit-Plane Kernels (Apple Metal & CUDA Triton)."""

from zeromoe.kernels.apple_metal_arena_moe import metal_moe_2plus2_arena_forward
from zeromoe.kernels.apple_metal_moe import (
    HAS_MLX,
    Metal2Plus2LayerBank,
    build_metal_bank_from_numpy,
    metal_gdn_recurrent_scan,
    metal_moe_2plus2_forward,
)
from zeromoe.kernels.cuda_triton_moe import (
    HAS_TORCH,
    HAS_TRITON,
    Cuda2Plus2LayerBank,
    CudaTwoStreamMoERunner,
    get_uva_tensor_view,
    reference_2plus2_moe_pytorch,
    triton_gdn_recurrent_scan,
    triton_int4_g64_matmul,
)
from zeromoe.kernels.q1_shadow_lm_head import (
    Q1ShadowLmHead,
    triton_q1_shortlist_and_exact_int4_lm_head,
)

__all__ = [
    "HAS_MLX",
    "HAS_TORCH",
    "HAS_TRITON",
    "Cuda2Plus2LayerBank",
    "CudaTwoStreamMoERunner",
    "Metal2Plus2LayerBank",
    "Q1ShadowLmHead",
    "build_metal_bank_from_numpy",
    "get_uva_tensor_view",
    "metal_gdn_recurrent_scan",
    "metal_moe_2plus2_arena_forward",
    "metal_moe_2plus2_forward",
    "reference_2plus2_moe_pytorch",
    "triton_gdn_recurrent_scan",
    "triton_int4_g64_matmul",
    "triton_q1_shortlist_and_exact_int4_lm_head",
]
