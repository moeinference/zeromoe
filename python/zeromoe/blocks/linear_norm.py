"""Backend-Agnostic Quantized Dense Linear Layers, RMSNorm, RoPE, and `SequenceMixer` ABC."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from zeromoe.checkpoints import PrepackedInt4Weight, PrepackedInt8Weight, pack_matrix_int4_g64
from zeromoe.kernels import HAS_MLX, HAS_TORCH, HAS_TRITON, triton_int4_g64_matmul

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch

try:
    from zeromoe.kernels.cuda_fused_ops import HAS_FUSED_TRITON, triton_batch_invariant_linear, triton_rmsnorm
except ImportError:  # pragma: no cover
    HAS_FUSED_TRITON = False


def preferred_torch_dtype(device: Any = None) -> Any:
    """Return `torch.bfloat16` on CUDA `sm_80+` (prevents 400B FP16 overflow at 0 speed cost), else `float16`."""
    if not HAS_TORCH:
        return None
    if device is not None and str(device).startswith("cuda") and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8:
            return torch.bfloat16
    return torch.float16


_MLX_DENSE_DETERMINISTIC: bool = False


def set_mlx_dense_deterministic(enabled: bool = True) -> bool:
    """Force row-invariant `M=1` GEMV dispatch for `1 < M <= 16` on MLX under deterministic mode."""
    global _MLX_DENSE_DETERMINISTIC
    val = bool(enabled)
    changed = _MLX_DENSE_DETERMINISTIC != val
    _MLX_DENSE_DETERMINISTIC = val
    return changed


class MLXDenseLinear:
    """Fast MLX linear layer auto-using 4-bit `mx.quantized_matmul` on real models (`in_dim >= 512`)."""

    def __init__(
        self,
        weight: np.ndarray | PrepackedInt4Weight | PrepackedInt8Weight | None = None,
        *,
        prepacked: tuple[Any, Any, Any] | None = None,
        group_size: int = 64,
        bits: int = 4,
    ) -> None:
        self.group_size = int(group_size)
        self.bits = int(bits)
        if prepacked is not None:
            self.is_quant = True
            self.qw, self.scales, self.biases = prepacked
            self.wt = None
            return
        if isinstance(weight, PrepackedInt4Weight):
            self.is_quant = True
            self.group_size = 64
            self.bits = 4
            self.qw = mx.array(weight.qweight)
            self.scales = mx.array(weight.scales)
            self.biases = mx.array(weight.biases)
            mx.eval(self.qw, self.scales, self.biases)
            self.wt = None
            return
        if isinstance(weight, PrepackedInt8Weight):
            out_d, in_d = weight.shape
            if in_d >= 64 and (in_d % 32 == 0) and out_d >= 64:
                self.is_quant = True
                self.group_size = 32
                self.bits = 8
                self.qw = mx.array(np.ascontiguousarray(weight.qweight_i8).view(np.uint32))
                self.scales = mx.array(weight.scales)
                self.biases = mx.array(weight.biases)
                mx.eval(self.qw, self.scales, self.biases)
                self.wt = None
            else:
                arr = weight.dequantize_f32()
                self.is_quant = False
                self.wt = mx.array(arr.T.astype(np.float16))
                self.qw = self.scales = self.biases = None
            return
        assert weight is not None
        out_d, in_d = weight.shape
        if in_d >= 512 and (in_d % 64 == 0) and out_d >= 64:
            self.is_quant = True
            w_mx = mx.array(weight.astype(np.float16))
            self.qw, self.scales, self.biases = mx.quantize(w_mx, group_size=64, bits=4)
            mx.eval(self.qw, self.scales, self.biases)
            self.wt = None
        else:
            self.is_quant = False
            self.wt = mx.array(weight.T.astype(np.float16))
            self.qw = self.scales = self.biases = None

    def __call__(self, x: Any) -> Any:
        if _MLX_DENSE_DETERMINISTIC and x.ndim >= 2:
            x_2d = x.reshape(-1, x.shape[-1])
            m = int(x_2d.shape[0])
            if 1 < m <= 16:
                rows = [self._forward_raw(x_2d[i : i + 1]) for i in range(m)]
                return mx.concatenate(rows, axis=0).reshape(*x.shape[:-1], rows[0].shape[-1])
        return self._forward_raw(x)

    def _forward_raw(self, x: Any) -> Any:
        if self.is_quant:
            return mx.quantized_matmul(
                x,
                self.qw,
                self.scales,
                self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
        return mx.matmul(x, self.wt)

    def take_rows(self, row_ids: Any) -> MLXDenseLinear:
        if self.is_quant:
            sub_q = mx.take(self.qw, row_ids, axis=0)
            sub_s = mx.take(self.scales, row_ids, axis=0)
            sub_b = mx.take(self.biases, row_ids, axis=0)
            mx.eval(sub_q, sub_s, sub_b)
            return MLXDenseLinear(prepacked=(sub_q, sub_s, sub_b), group_size=self.group_size, bits=self.bits)
        sub_wt = mx.take(self.wt, row_ids, axis=1)
        mx.eval(sub_wt)
        inst = MLXDenseLinear.__new__(MLXDenseLinear)
        inst.is_quant = False
        inst.wt = sub_wt
        inst.qw = inst.scales = inst.biases = None
        return inst


class TorchDenseLinear:
    """Fast CUDA/PyTorch linear layer backed by Group-64 INT4 Triton (`M=1` GEMV + `M>=2` Tensor-Core GEMM)."""

    def __init__(
        self,
        weight: np.ndarray | PrepackedInt4Weight | PrepackedInt8Weight | None = None,
        *,
        device: Any = None,
        prepacked: tuple[Any, Any, Any] | None = None,
        prepacked_i8: tuple[Any, Any, Any] | None = None,
        allow_auto_int4: bool = True,
    ) -> None:
        self.device = device
        self._i8_tuple: tuple[Any, Any, Any] | None = prepacked_i8
        use_cuda_int4 = (
            HAS_TORCH
            and HAS_TRITON
            and device is not None
            and str(device).startswith("cuda")
            and torch.cuda.is_available()
        )
        if prepacked is not None:
            self.is_quant = True
            self.qw, self.scales, self.biases = prepacked
            self.wt = None
            self.wt_nk: Any = None
            self.prepacked_int4: PrepackedInt4Weight | None = None
            return
        if prepacked_i8 is not None:
            self.is_quant = False
            self.qw = self.scales = self.biases = None
            self.wt = None
            self.wt_nk = None
            return
        if isinstance(weight, PrepackedInt8Weight):
            arr = weight.dequantize_f32()
            self.is_quant = False
            dt = preferred_torch_dtype(device)
            self.wt = torch.as_tensor(arr.T, device=device, dtype=dt).contiguous()
            self.wt_nk = (
                torch.as_tensor(arr, device=device, dtype=dt).contiguous() if str(device).startswith("cuda") else None
            )
            self.qw = self.scales = self.biases = None
            return
        if isinstance(weight, PrepackedInt4Weight):
            self.prepacked_int4 = weight
            if use_cuda_int4:
                self.is_quant = True
                self.qw = torch.as_tensor(weight.qweight.view(np.int32), device=device, dtype=torch.int32).contiguous()
                self.scales = torch.as_tensor(weight.scales, device=device, dtype=torch.float16).contiguous()
                self.biases = torch.as_tensor(weight.biases, device=device, dtype=torch.float16).contiguous()
                self.wt = None
                self.wt_nk = None
                return
            arr = weight.dequantize_f32()
            self.is_quant = False
            dt = preferred_torch_dtype(device)
            self.wt = torch.as_tensor(arr.T, device=device, dtype=dt).contiguous()
            self.wt_nk = (
                torch.as_tensor(arr, device=device, dtype=dt).contiguous() if str(device).startswith("cuda") else None
            )
            self.qw = self.scales = self.biases = None
            return

        self.prepacked_int4 = None

        assert weight is not None
        out_d, in_d = weight.shape
        if use_cuda_int4 and allow_auto_int4 and in_d >= 512 and (in_d % 64 == 0) and out_d >= 64:
            p4 = pack_matrix_int4_g64(weight)
            self.is_quant = True
            self.qw = torch.as_tensor(p4.qweight.view(np.int32), device=device, dtype=torch.int32).contiguous()
            self.scales = torch.as_tensor(p4.scales, device=device, dtype=torch.float16).contiguous()
            self.biases = torch.as_tensor(p4.biases, device=device, dtype=torch.float16).contiguous()
            self.wt = None
            self.wt_nk = None
        else:
            self.is_quant = False
            dt = preferred_torch_dtype(device)
            self.wt = torch.as_tensor(weight.T, device=device, dtype=dt).contiguous()
            self.wt_nk = (
                torch.as_tensor(weight, device=device, dtype=dt).contiguous()
                if str(device).startswith("cuda")
                else None
            )
            self.qw = self.scales = self.biases = None

    def __call__(self, x: Any) -> Any:
        if self._i8_tuple is not None:
            eq_u8, es, eb = self._i8_tuple
            out_d, in_d = int(eq_u8.shape[0]), int(eq_u8.shape[1])
            n_grp = in_d // 32
            x_f = x.to(torch.float32)
            orig_shp = x_f.shape[:-1]
            x_2d = x_f.reshape(-1, in_d)
            chunks: list[Any] = []
            step = 16384
            for s0 in range(0, out_d, step):
                s1 = min(out_d, s0 + step)
                w_blk = (
                    eb[s0:s1].to(torch.float32).unsqueeze(-1)
                    + es[s0:s1].to(torch.float32).unsqueeze(-1)
                    * eq_u8[s0:s1].reshape(s1 - s0, n_grp, 32).to(torch.float32)
                ).reshape(s1 - s0, in_d)
                chunks.append(x_2d @ w_blk.t())
            return torch.cat(chunks, dim=-1).reshape(*orig_shp, out_d).to(x.dtype)
        if self.is_quant:
            return triton_int4_g64_matmul(x, self.qw, self.scales, self.biases)
        if HAS_FUSED_TRITON and x.is_cuda:
            if getattr(self, "wt_nk", None) is None:
                self.wt_nk = self.wt.t().contiguous()
            m_tok = int(x.numel() // int(x.shape[-1]))
            if 1 <= m_tok <= 16:
                return triton_batch_invariant_linear(x, self.wt_nk)
        if HAS_TORCH and (not x.is_cuda):
            from zeromoe.kernels import cuda_dense_int4

            if cuda_dense_int4._DENSE_DETERMINISTIC_FP32 and x.ndim >= 2:
                k_d = int(x.shape[-1])
                x_2d = x.reshape(-1, k_d)
                m_tok = int(x_2d.shape[0])
                if 1 < m_tok <= 16:
                    rows = [x_2d[i : i + 1] @ self.wt for i in range(m_tok)]
                    return torch.cat(rows, dim=0).reshape(*x.shape[:-1], int(self.wt.shape[1]))
        return x @ self.wt

    def take_rows(self, row_ids: Any) -> TorchDenseLinear:
        if self._i8_tuple is not None:
            eq_u8, es, eb = self._i8_tuple
            return TorchDenseLinear(
                prepacked_i8=(
                    eq_u8.index_select(0, row_ids),
                    es.index_select(0, row_ids),
                    eb.index_select(0, row_ids),
                ),
                device=self.device,
            )
        if self.is_quant:
            return TorchDenseLinear(
                prepacked=(
                    self.qw.index_select(0, row_ids),
                    self.scales.index_select(0, row_ids),
                    self.biases.index_select(0, row_ids),
                ),
                device=self.device,
            )
        inst = TorchDenseLinear.__new__(TorchDenseLinear)
        inst.device = self.device
        inst.is_quant = False
        inst._i8_tuple = None
        inst.wt = self.wt.index_select(1, row_ids)
        inst.wt_nk = inst.wt.t().contiguous() if inst.wt.is_cuda else None
        inst.qw = inst.scales = inst.biases = None
        inst.prepacked_int4 = None
        return inst


class RMSNorm:
    """Backend-agnostic RMSNorm supporting standard (`w * norm(x)`) and Qwen (`(1 + w) * norm(x)`)."""

    def __init__(
        self,
        weight: np.ndarray,
        *,
        eps: float = 1e-6,
        unit_offset: bool = False,
        force_unit_offset: bool = False,
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        self.eps = float(eps)
        self.unit_offset = unit_offset or force_unit_offset
        self.backend = backend
        w_f32 = weight.astype(np.float32)
        if force_unit_offset or (unit_offset and float(np.mean(w_f32)) < 0.35):
            w_f32 = w_f32 + 1.0
        self.weight_np = w_f32
        if backend == "mlx":
            self.weight = mx.array(w_f32.astype(np.float16))
        else:
            self.weight = torch.as_tensor(w_f32, device=device, dtype=preferred_torch_dtype(device))

    def __call__(self, x: Any) -> Any:
        if self.backend == "mlx":
            return mx.fast.rms_norm(x, self.weight, self.eps)
        if HAS_FUSED_TRITON and x.is_cuda and int(x.shape[-1]) <= 8192:
            return triton_rmsnorm(x, self.weight, self.eps)
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        normed = xf * torch.rsqrt(var + self.eps)
        return normed.to(x.dtype) * self.weight


def _apply_rope_1d_mlx(
    x: Any,
    positions: Any,
    head_dim: int,
    theta: float = 1000000.0,
    rotary_dim: int | None = None,
) -> Any:
    """Apply 1D RoPE to `[T, H, D]` in MLX (supports partial rotary_dim <= head_dim)."""
    r_dim = head_dim if rotary_dim is None else int(rotary_dim)
    half = r_dim // 2
    freqs = mx.exp(-math.log(theta) * (mx.arange(0, half, dtype=mx.float32) / float(half)))
    angles = positions[:, None].astype(mx.float32) * freqs[None, :]  # [T, half]
    cos = mx.cos(angles)[:, None, :].astype(x.dtype)
    sin = mx.sin(angles)[:, None, :].astype(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    out_rot = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    if 2 * half < head_dim:
        return mx.concatenate([out_rot, x[..., 2 * half :]], axis=-1)
    return out_rot


def _apply_rope_1d_torch(
    x: Any,
    positions: Any,
    head_dim: int,
    theta: float = 1000000.0,
    rotary_dim: int | None = None,
) -> Any:
    """Apply 1D RoPE to `[T, H, D]` in PyTorch (supports partial rotary_dim <= head_dim)."""
    r_dim = head_dim if rotary_dim is None else int(rotary_dim)
    half = r_dim // 2
    inv_freq = torch.exp(
        -math.log(theta) * (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half))
    )
    angles = positions[:, None].to(torch.float32) * inv_freq[None, :]
    cos = torch.cos(angles)[:, None, :].to(x.dtype)
    sin = torch.sin(angles)[:, None, :].to(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    out_rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    if 2 * half < head_dim:
        return torch.cat([out_rot, x[..., 2 * half :]], dim=-1)
    return out_rot


class SequenceMixer(ABC):
    """Abstract base interface for `GatedDeltaNetMixer`, `QwenSparseAttentionMixer`, and `StandardGQAMixer`."""

    backend: str

    @abstractmethod
    def reset_state(self) -> None:
        """Clear recurrent or KV cache state."""

    @abstractmethod
    def seq_len(self) -> int:
        """Current committed sequence position."""

    @abstractmethod
    def begin_speculative(self) -> None:
        """Mark start of an `M`-token speculative verify step (`1 <= M <= 16`)."""

    @abstractmethod
    def commit_speculative(self, n_accepted: int, total_verified: int) -> None:
        """Commit `0 <= n_accepted <= total_verified` tokens in O(1) without MoE or mixer replay."""

    @abstractmethod
    def export_state(self, cursor_only: bool = False) -> Any:
        """Clone/reference state for `HybridStateCache` prefix checkpointing."""

    @abstractmethod
    def import_state(self, state: Any) -> None:
        """Restore state from `HybridStateCache` prefix checkpoint."""

    @abstractmethod
    def forward(self, x: Any) -> Any:
        """Process `[T, hidden_dim]` and advance internal state by `T` tokens."""
