"""Zero-VRAM Memory-Mapped PLE / Engram Auxiliary Lookup Layer (`Qwen4-35B-A3B` 20B & `Qwen3.8-Flash-Next` 51B)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from zeromoe._rs import PyPleMmapTable
from zeromoe.blocks.mixers import MLXDenseLinear, preferred_torch_dtype
from zeromoe.kernels import HAS_MLX, HAS_TORCH

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch


class PLEEngramLayer:
    """Zero-VRAM OS-paged N-gram lookup table backed by Rust `PyPleMmapTable` (`MADV_RANDOM`).

    Gathers `num_heads` hashed trigram rows (`(prev2, prev1, cur, head)`) from `ple_ngram.bin`,
    casts `int8` rows to `float16` scaled by `row_scale`, and projects into `[M, hidden_dim]`.
    """

    def __init__(
        self,
        ple_bin_path: str | Path,
        *,
        row_bytes: int,
        num_heads: int,
        proj_w: np.ndarray,
        ple_scale: float = 1.0,
        row_scale: float = 1.0 / 127.0,
        backend: str = "mlx",
        device: Any = None,
    ) -> None:
        self.table = PyPleMmapTable(str(ple_bin_path), int(row_bytes))
        self.row_bytes = int(row_bytes)
        self.num_heads = int(num_heads)
        self.feat_dim = self.num_heads * self.row_bytes
        self.ple_scale = float(ple_scale)
        self.row_scale = float(row_scale)
        self.backend = backend
        self.device = device

        if proj_w.shape[1] != self.feat_dim:
            raise ValueError(f"PLE proj_w expected in_dim={self.feat_dim}, got {proj_w.shape}")

        scaled_out_in = (proj_w.astype(np.float32) * (self.ple_scale * self.row_scale)).astype(np.float16)
        if backend == "mlx":
            self.proj_lin: Any = MLXDenseLinear(scaled_out_in)
            self.proj_wt = None
        else:
            self.proj_lin = None
            self._torch_dtype = preferred_torch_dtype(device)
            self.proj_wt = torch.as_tensor(
                np.ascontiguousarray(scaled_out_in.T), device=device, dtype=self._torch_dtype
            )

    def forward(self, context_plus_tokens: list[int], m_count: int) -> Any:
        """Gather N-gram memory features for the trailing `m_count` tokens in O(m_count) time."""
        # Trigram hash only depends on `(t-2, t-1, t)`, so slicing the trailing `m_count + 2` tokens is exact!
        tail_window = context_plus_tokens[-(int(m_count) + 2) :]
        raw = self.table.gather_batch_ngram_rows(tail_window, int(m_count), self.num_heads)
        rows_i8 = np.frombuffer(raw, dtype=np.int8).reshape(m_count, self.feat_dim).astype(np.float16)
        if self.backend == "mlx":
            return self.proj_lin(mx.array(rows_i8))
        return torch.as_tensor(rows_i8, device=self.device, dtype=self._torch_dtype) @ self.proj_wt
