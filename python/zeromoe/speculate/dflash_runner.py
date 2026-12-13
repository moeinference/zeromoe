"""1-Pass Parallel Block-Diffusion `DFlashRunner` (CUDA + Apple Metal, O(1) KV rollback)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from zeromoe.blocks.linear_norm import MLXDenseLinear, RMSNorm, TorchDenseLinear
from zeromoe.kernels import HAS_MLX, HAS_TORCH, HAS_TRITON
from zeromoe.speculate.mtp_dflash import FRVocabHead

if HAS_MLX:
    import mlx.core as mx
if HAS_TORCH:
    import torch
    import torch.nn.functional as F
if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _dflash_kv_scatter_kernel(
        k_in_ptr,
        v_in_ptr,
        k_buf_ptr,
        v_buf_ptr,
        mask_ptr,
        meta_ptr,
        N_KV: tl.constexpr,
        HD: tl.constexpr,
        MAX_CTX: tl.constexpr,
        WRITE_MASK: tl.constexpr,
    ) -> None:
        """Zero-sync ring-buffer KV + bool-mask scatter for fused CUDAGraph DFlash ingest+draft."""
        t = tl.program_id(0)
        h = tl.program_id(1)
        pos0 = tl.load(meta_ptr + 0)
        n_valid = tl.load(meta_ptr + 1)
        if t >= n_valid:
            return
        dst_slot = (pos0 + t) % MAX_CTX
        offs_d = tl.arange(0, HD)
        src_off = (t * N_KV + h) * HD + offs_d
        dst_off = (h * (MAX_CTX + 16) + dst_slot) * HD + offs_d
        kv = tl.load(k_in_ptr + src_off)
        vv = tl.load(v_in_ptr + src_off)
        tl.store(k_buf_ptr + dst_off, kv)
        tl.store(v_buf_ptr + dst_off, vv)
        if WRITE_MASK and h == 0:
            tl.store(mask_ptr + dst_slot, True)


@dataclass(frozen=True)
class DFlashConfig:
    block_size: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int
    layer_types: tuple[str, ...]


def _load_linear(
    raw: dict[str, np.ndarray],
    stem: str,
    *,
    backend: str,
    device: Any,
) -> Any:
    qw_k = f"{stem}.qweight"
    if qw_k in raw:
        qw = raw[qw_k]
        sc = raw[f"{stem}.scales"]
        zr = raw[f"{stem}.biases"]
        if backend == "mlx":
            return MLXDenseLinear(prepacked=(mx.array(qw), mx.array(sc), mx.array(zr)))
        return TorchDenseLinear(
            prepacked=(
                torch.as_tensor(qw.view(np.int32), device=device, dtype=torch.int32),
                torch.as_tensor(sc, device=device, dtype=torch.bfloat16),
                torch.as_tensor(zr, device=device, dtype=torch.bfloat16),
            )
        )
    w = raw[f"{stem}.weight"]
    if backend == "mlx":
        return MLXDenseLinear(w)
    return TorchDenseLinear(w, device=device)


class _DFlashLayer:
    """Single non-causal cross-context + bidirectional block-diffusion layer."""

    def __init__(
        self,
        idx: int,
        raw: dict[str, np.ndarray],
        cfg: DFlashConfig,
        *,
        backend: str,
        device: Any,
    ) -> None:
        self.idx = idx
        self.cfg = cfg
        self.backend = backend
        self.device = device
        self.n_q = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.hd = cfg.head_dim
        self.kv_rep = self.n_q // self.n_kv
        is_sw = (
            cfg.sliding_window > 0
            and idx < len(cfg.layer_types)
            and "sliding" in cfg.layer_types[idx].lower()
        )
        self.sliding_window = cfg.sliding_window if is_sw else 0

        pfx = f"layers.{idx}"
        self.in_norm = RMSNorm(
            raw[f"{pfx}.input_layernorm.weight"], eps=cfg.rms_norm_eps, backend=backend, device=device
        )
        self.post_norm = RMSNorm(
            raw[f"{pfx}.post_attention_layernorm.weight"], eps=cfg.rms_norm_eps, backend=backend, device=device
        )
        self.q_norm = RMSNorm(
            raw[f"{pfx}.self_attn.q_norm.weight"], eps=cfg.rms_norm_eps, backend=backend, device=device
        )
        self.k_norm = RMSNorm(
            raw[f"{pfx}.self_attn.k_norm.weight"], eps=cfg.rms_norm_eps, backend=backend, device=device
        )
        self.q_proj = _load_linear(raw, f"{pfx}.self_attn.q_proj", backend=backend, device=device)
        self.k_proj = _load_linear(raw, f"{pfx}.self_attn.k_proj", backend=backend, device=device)
        self.v_proj = _load_linear(raw, f"{pfx}.self_attn.v_proj", backend=backend, device=device)
        self.o_proj = _load_linear(raw, f"{pfx}.self_attn.o_proj", backend=backend, device=device)
        self.gate_proj = _load_linear(raw, f"{pfx}.mlp.gate_proj", backend=backend, device=device)
        self.up_proj = _load_linear(raw, f"{pfx}.mlp.up_proj", backend=backend, device=device)
        self.down_proj = _load_linear(raw, f"{pfx}.mlp.down_proj", backend=backend, device=device)

        # Context KV cache: [seq, n_kv, hd] (dynamic path for MLX / CPU / overflow)
        self._k_ctx: Any = None
        self._v_ctx: Any = None
        self._ctx_len: int = 0
        # Static CUDA KV buffers for zero-alloc CUDAGraph block drafting: [1, n_kv, max_ctx + block_size, hd]
        self._static_k: Any = None
        self._static_v: Any = None
        self._static_max_ctx: int = 0

    def enable_static_kv(self, max_ctx: int, block_size: int, dtype: Any) -> None:
        if self.backend != "torch" or not HAS_TORCH or not torch.cuda.is_available():
            return
        self._static_max_ctx = int(max_ctx)
        total_cap = self._static_max_ctx + int(block_size)
        self._static_k = torch.zeros((1, self.n_kv, total_cap, self.hd), device=self.device, dtype=dtype)
        self._static_v = torch.zeros((1, self.n_kv, total_cap, self.hd), device=self.device, dtype=dtype)

    def reset_cache(self) -> None:
        self._k_ctx = None
        self._v_ctx = None
        self._ctx_len = 0

    def trim_cache(self, new_len: int) -> None:
        n = max(0, int(new_len))
        if n == 0:
            self.reset_cache()
            return
        if self._static_k is not None:
            self._ctx_len = min(self._ctx_len, n)
            return
        if self._k_ctx is not None and n < self._ctx_len:
            self._k_ctx = self._k_ctx[:n]
            self._v_ctx = self._v_ctx[:n]
            self._ctx_len = n

    def append_context_kv(
        self, target_hidden: Any, cos: Any, sin: Any, *, pos_start: int | None = None
    ) -> None:
        t_len = int(target_hidden.shape[0])
        if t_len == 0:
            return
        k_c = self.k_norm(self.k_proj(target_hidden).reshape(t_len, self.n_kv, self.hd))
        k_c = _apply_rope(k_c, cos, sin, backend=self.backend)
        v_c = self.v_proj(target_hidden).reshape(t_len, self.n_kv, self.hd)
        if self._static_k is not None:
            cap = self._static_max_ctx
            p0 = self._ctx_len if pos_start is None else int(pos_start)
            end_pos = p0 + t_len
            if end_pos <= cap:
                self._static_k[0, :, p0:end_pos, :] = k_c.transpose(0, 1)
                self._static_v[0, :, p0:end_pos, :] = v_c.transpose(0, 1)
                self._ctx_len = end_pos
                return
            # Circular ring addressing matching `_dflash_kv_scatter_kernel` (`slot = pos % MAX_CTX`)
            take = min(t_len, cap)
            ring_p0 = end_pos - take
            slots = torch.arange(ring_p0, end_pos, device=self.device, dtype=torch.int64) % cap
            self._static_k[0, :, slots, :] = k_c[-take:].transpose(0, 1)
            self._static_v[0, :, slots, :] = v_c[-take:].transpose(0, 1)
            self._ctx_len = cap
            return
        if self._k_ctx is None:
            self._k_ctx = k_c
            self._v_ctx = v_c
        elif self.backend == "mlx":
            self._k_ctx = mx.concatenate([self._k_ctx, k_c], axis=0)
            self._v_ctx = mx.concatenate([self._v_ctx, v_c], axis=0)
        else:
            self._k_ctx = torch.cat([self._k_ctx, k_c], dim=0)
            self._v_ctx = torch.cat([self._v_ctx, v_c], dim=0)
        self._ctx_len = int(self._k_ctx.shape[0])

    def forward_block_fused_kv(
        self,
        h: Any,
        ctx_h: Any,
        cos_ing: Any,
        sin_ing: Any,
        cos_blk: Any,
        sin_blk: Any,
        attn_mask: Any,
        step_meta: Any,
        *,
        write_mask: bool,
    ) -> Any:
        """SpecMoE fused `x_kv = concat([ctx_h, x])`: runs `k_proj`/`v_proj` ONCE for both context & proposal block."""
        s_len = int(ctx_h.shape[0])
        b_len = int(h.shape[0])
        x = self.in_norm(h)
        q = self.q_norm(self.q_proj(x).reshape(b_len, self.n_q, self.hd))
        q = _apply_rope(q, cos_blk, sin_blk, backend="torch")

        x_kv = torch.cat([ctx_h, x], dim=0)
        k_all = self.k_norm(self.k_proj(x_kv).reshape(s_len + b_len, self.n_kv, self.hd))
        v_all = self.v_proj(x_kv).reshape(s_len + b_len, self.n_kv, self.hd)
        k_c = _apply_rope(k_all[:s_len], cos_ing, sin_ing, backend="torch").contiguous()
        v_c = v_all[:s_len].contiguous()
        k_n = _apply_rope(k_all[s_len:], cos_blk, sin_blk, backend="torch")
        v_n = v_all[s_len:]

        _dflash_kv_scatter_kernel[(s_len, self.n_kv)](
            k_c,
            v_c,
            self._static_k,
            self._static_v,
            attn_mask,
            step_meta,
            N_KV=self.n_kv,
            HD=self.hd,
            MAX_CTX=self._static_max_ctx,
            WRITE_MASK=write_mask,
        )

        base = self._static_max_ctx
        self._static_k[0, :, base : base + b_len, :] = k_n.transpose(0, 1)
        self._static_v[0, :, base : base + b_len, :] = v_n.transpose(0, 1)

        q_t = q.transpose(0, 1).unsqueeze(0)
        attn_out = F.scaled_dot_product_attention(
            q_t,
            self._static_k,
            self._static_v,
            attn_mask=attn_mask,
            is_causal=False,
            scale=self.hd**-0.5,
            enable_gqa=True,
        )
        attn_out = attn_out.squeeze(0).transpose(0, 1).contiguous().reshape(b_len, self.n_q * self.hd)
        h = h + self.o_proj(attn_out)
        h2 = self.post_norm(h)
        h = h + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return h

    def forward_block_static(self, h: Any, cos_blk: Any, sin_blk: Any, attn_mask: Any) -> Any:
        """Zero-alloc CUDAGraph-safe bidirectional block-diffusion layer over static KV buffer."""
        b_len = int(h.shape[0])
        x = self.in_norm(h)
        q = self.q_norm(self.q_proj(x).reshape(b_len, self.n_q, self.hd))
        k_n = self.k_norm(self.k_proj(x).reshape(b_len, self.n_kv, self.hd))
        q = _apply_rope(q, cos_blk, sin_blk, backend="torch")
        k_n = _apply_rope(k_n, cos_blk, sin_blk, backend="torch")
        v_n = self.v_proj(x).reshape(b_len, self.n_kv, self.hd)

        base = self._static_max_ctx
        self._static_k[0, :, base : base + b_len, :] = k_n.transpose(0, 1)
        self._static_v[0, :, base : base + b_len, :] = v_n.transpose(0, 1)

        q_t = q.transpose(0, 1).unsqueeze(0)  # [1, n_q, B, hd]
        attn_out = F.scaled_dot_product_attention(
            q_t,
            self._static_k,
            self._static_v,
            attn_mask=attn_mask,
            is_causal=False,
            scale=self.hd**-0.5,
            enable_gqa=True,
        )
        attn_out = attn_out.squeeze(0).transpose(0, 1).contiguous().reshape(b_len, self.n_q * self.hd)
        h = h + self.o_proj(attn_out)
        h2 = self.post_norm(h)
        h = h + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return h

    def forward_block_mlx_fused_kv(self, h: Any, ctx_h: Any, cos_all: Any, sin_all: Any) -> Any:
        """SpecMoE fused `x_kv = concat([ctx_h, x])` on MLX: runs `k_proj`/`v_proj` + RoPE ONCE per layer."""
        s_len = int(ctx_h.shape[0])
        b_len = int(h.shape[0])
        x = self.in_norm(h)
        q = self.q_norm(self.q_proj(x).reshape(b_len, self.n_q, self.hd))
        q = _apply_rope(q, cos_all[s_len:], sin_all[s_len:], backend="mlx")

        x_kv = mx.concatenate([ctx_h, x], axis=0)
        k_new = self.k_norm(self.k_proj(x_kv).reshape(s_len + b_len, self.n_kv, self.hd))
        k_new = _apply_rope(k_new, cos_all, sin_all, backend="mlx")
        v_new = self.v_proj(x_kv).reshape(s_len + b_len, self.n_kv, self.hd)

        k_c = k_new[:s_len]
        v_c = v_new[:s_len]
        if self._k_ctx is None:
            self._k_ctx = k_c
            self._v_ctx = v_c
        else:
            self._k_ctx = mx.concatenate([self._k_ctx, k_c], axis=0)
            self._v_ctx = mx.concatenate([self._v_ctx, v_c], axis=0)
        self._ctx_len = int(self._k_ctx.shape[0])

        k_hist = self._k_ctx
        v_hist = self._v_ctx
        if self.sliding_window > 0 and self._ctx_len > self.sliding_window:
            k_hist = k_hist[-self.sliding_window :]
            v_hist = v_hist[-self.sliding_window :]
        k_all = mx.concatenate([k_hist, k_new[s_len:]], axis=0)
        v_all = mx.concatenate([v_hist, v_new[s_len:]], axis=0)

        scale = self.hd**-0.5
        q_m = mx.transpose(q, (1, 0, 2))[None, :, :, :]
        k_m = mx.transpose(k_all, (1, 0, 2))[None, :, :, :]
        v_m = mx.transpose(v_all, (1, 0, 2))[None, :, :, :]
        attn_out = mx.fast.scaled_dot_product_attention(q_m, k_m, v_m, scale=scale)[0]
        attn_out = mx.transpose(attn_out, (1, 0, 2)).reshape(b_len, self.n_q * self.hd)
        h = h + self.o_proj(attn_out)
        h2 = self.post_norm(h)
        g = self.gate_proj(h2)
        u = self.up_proj(h2)
        return h + self.down_proj((g * mx.sigmoid(g)) * u)

    def forward_block(self, h: Any, cos_blk: Any, sin_blk: Any) -> Any:
        b_len = int(h.shape[0])
        x = self.in_norm(h)
        q = self.q_norm(self.q_proj(x).reshape(b_len, self.n_q, self.hd))
        k_n = self.k_norm(self.k_proj(x).reshape(b_len, self.n_kv, self.hd))
        q = _apply_rope(q, cos_blk, sin_blk, backend=self.backend)
        k_n = _apply_rope(k_n, cos_blk, sin_blk, backend=self.backend)
        v_n = self.v_proj(x).reshape(b_len, self.n_kv, self.hd)

        if self._k_ctx is not None and self._ctx_len > 0:
            k_hist = self._k_ctx
            v_hist = self._v_ctx
            if self.sliding_window > 0 and self._ctx_len > self.sliding_window:
                k_hist = k_hist[-self.sliding_window :]
                v_hist = v_hist[-self.sliding_window :]
            if self.backend == "mlx":
                k_all = mx.concatenate([k_hist, k_n], axis=0)
                v_all = mx.concatenate([v_hist, v_n], axis=0)
            else:
                k_all = torch.cat([k_hist, k_n], dim=0)
                v_all = torch.cat([v_hist, v_n], dim=0)
        else:
            k_all, v_all = k_n, v_n

        scale = self.hd**-0.5
        if self.backend == "mlx":
            # [1, H, L, D]
            q_m = mx.transpose(q, (1, 0, 2))[None, :, :, :]
            k_m = mx.transpose(k_all, (1, 0, 2))[None, :, :, :]
            v_m = mx.transpose(v_all, (1, 0, 2))[None, :, :, :]
            attn_out = mx.fast.scaled_dot_product_attention(q_m, k_m, v_m, scale=scale)[0]
            attn_out = mx.transpose(attn_out, (1, 0, 2)).reshape(b_len, self.n_q * self.hd)
            h = h + self.o_proj(attn_out)
            h2 = self.post_norm(h)
            g = self.gate_proj(h2)
            u = self.up_proj(h2)
            h = h + self.down_proj((g * mx.sigmoid(g)) * u)
            return h

        q_t = q.transpose(0, 1).unsqueeze(0)  # [1, n_q, B, hd]
        k_t = k_all.transpose(0, 1).unsqueeze(0)  # [1, n_kv, L, hd]
        v_t = v_all.transpose(0, 1).unsqueeze(0)
        if self.kv_rep > 1:
            k_t = k_t.repeat_interleave(self.kv_rep, dim=1)
            v_t = v_t.repeat_interleave(self.kv_rep, dim=1)
        attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False, scale=scale)
        attn_out = attn_out.squeeze(0).transpose(0, 1).contiguous().reshape(b_len, self.n_q * self.hd)
        h = h + self.o_proj(attn_out)
        h2 = self.post_norm(h)
        h = h + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return h


def _rope_cos_sin(
    pos_start: int, length: int, head_dim: int, theta: float, *, backend: str, device: Any
) -> tuple[Any, Any]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / float(head_dim)))
    positions = np.arange(pos_start, pos_start + length, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)
    cos_np = np.cos(freqs).astype(np.float32)
    sin_np = np.sin(freqs).astype(np.float32)
    if backend == "mlx":
        return mx.array(cos_np)[:, None, :], mx.array(sin_np)[:, None, :]
    return (
        torch.as_tensor(cos_np, device=device, dtype=torch.float32).unsqueeze(1),
        torch.as_tensor(sin_np, device=device, dtype=torch.float32).unsqueeze(1),
    )


def _apply_rope(x: Any, cos: Any, sin: Any, *, backend: str) -> Any:
    hd = int(x.shape[-1])
    half = hd // 2
    if backend == "mlx":
        xf = x.astype(mx.float32)
        x1, x2 = xf[..., :half], xf[..., half:]
        out = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
        return out.astype(x.dtype)
    xf = x.to(torch.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(x.dtype)


class DFlashRunner:
    """1-pass parallel Block-Diffusion drafter (`z-lab/Qwen3.6-35B-A3B-DFlash` & `Qwen4-DFlash2`)."""

    def __init__(
        self,
        model: Any,
        slab_dir: str | Path,
        *,
        fr_vocab_size: int = 49152,
    ) -> None:
        sdir = Path(slab_dir)
        cfg_p = sdir / "dflash_config.json"
        st_p = sdir / "dflash.safetensors"
        if not (cfg_p.exists() and st_p.exists()):
            raise FileNotFoundError(f"DFlash files not found in {sdir}")

        raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        self.cfg = DFlashConfig(
            block_size=int(raw_cfg["block_size"]),
            mask_token_id=int(raw_cfg["mask_token_id"]),
            target_layer_ids=tuple(int(i) for i in raw_cfg["target_layer_ids"]),
            num_hidden_layers=int(raw_cfg["num_hidden_layers"]),
            hidden_size=int(raw_cfg["hidden_size"]),
            intermediate_size=int(raw_cfg["intermediate_size"]),
            num_attention_heads=int(raw_cfg["num_attention_heads"]),
            num_key_value_heads=int(raw_cfg["num_key_value_heads"]),
            head_dim=int(raw_cfg["head_dim"]),
            rms_norm_eps=float(raw_cfg["rms_norm_eps"]),
            rope_theta=float(raw_cfg["rope_theta"]),
            sliding_window=int(raw_cfg.get("sliding_window", 0)),
            layer_types=tuple(str(x) for x in raw_cfg.get("layer_types", [])),
        )
        self.model = model
        self.backend = model.backend
        self.device = getattr(model, "device", None)

        raw_t: dict[str, np.ndarray] = {}
        with safe_open(str(st_p), framework="numpy") as sf:
            for k in sf.keys():
                raw_t[k] = np.asarray(sf.get_tensor(k))

        self.fc = _load_linear(raw_t, "fc", backend=self.backend, device=self.device)
        self.hidden_norm = RMSNorm(
            raw_t["hidden_norm.weight"], eps=self.cfg.rms_norm_eps, backend=self.backend, device=self.device
        )
        self.norm = RMSNorm(raw_t["norm.weight"], eps=self.cfg.rms_norm_eps, backend=self.backend, device=self.device)
        self.layers = [
            _DFlashLayer(i, raw_t, self.cfg, backend=self.backend, device=self.device)
            for i in range(self.cfg.num_hidden_layers)
        ]
        self.fr_head = FRVocabHead(model, max_subset_vocab=fr_vocab_size)
        self._ctx_pos = 0
        # CUDA static KV + whole-drafter CUDAGraph state
        self._cg_enabled = False
        self._cg_max_ctx = 0
        self._cg_graph: Any = None
        self._cg_rope_cos: Any = None
        self._cg_rope_sin: Any = None
        self._cg_blk_emb: Any = None
        self._cg_cos_b: Any = None
        self._cg_sin_b: Any = None
        self._cg_attn_mask: Any = None
        self._cg_out_idx: Any = None
        self._cg_out_probs: Any = None
        self._cg_mask_emb: Any = None
        # Fused ingest + draft CUDAGraph buffers (MAX_STEP=12)
        self._cg_max_step: int = 12
        self._cg_step_graph: Any = None
        self._cg_ing_buf: Any = None
        self._cg_ing_cos: Any = None
        self._cg_ing_sin: Any = None
        self._cg_step_meta: Any = None
        self._cg_step_out_idx: Any = None
        self._cg_step_out_probs: Any = None
        if self.backend == "torch" and HAS_TORCH and str(self.device).startswith("cuda") and torch.cuda.is_available():
            self._init_cuda_static_graph(max_ctx=4096)

    def _init_cuda_static_graph(self, max_ctx: int = 4096) -> None:
        """Preallocate GPU RoPE table, static KV cache, and capture buffers for 1-launch CUDAGraph drafting."""
        dtype = getattr(self.model, "_torch_dtype", torch.bfloat16)
        b_sz = self.cfg.block_size
        self._cg_max_ctx = int(max_ctx)
        for layer in self.layers:
            layer.enable_static_kv(self._cg_max_ctx, b_sz, dtype)
        max_pos = max(32768, self._cg_max_ctx + b_sz + 128)
        cos_all, sin_all = _rope_cos_sin(
            0, max_pos, self.cfg.head_dim, self.cfg.rope_theta, backend="torch", device=self.device
        )
        self._cg_rope_cos = cos_all  # [max_pos, 1, hd//2]
        self._cg_rope_sin = sin_all
        self._cg_blk_emb = torch.zeros((b_sz, self.cfg.hidden_size), device=self.device, dtype=dtype)
        self._cg_cos_b = torch.zeros((b_sz, 1, self.cfg.head_dim // 2), device=self.device, dtype=torch.float32)
        self._cg_sin_b = torch.zeros((b_sz, 1, self.cfg.head_dim // 2), device=self.device, dtype=torch.float32)
        # Bool mask: True = attend, False = masked out; [1, 1, 1, max_ctx + b_sz]
        self._cg_attn_mask = torch.zeros((1, 1, 1, self._cg_max_ctx + b_sz), device=self.device, dtype=torch.bool)
        self._cg_attn_mask[0, 0, 0, self._cg_max_ctx :] = True
        lookup_fn = getattr(self.model, "lookup_token_embeddings", self.model.embed_tokens)
        self._cg_mask_emb = lookup_fn([self.cfg.mask_token_id])[0].to(dtype)
        n_cap = max(1, len(self.cfg.target_layer_ids))
        self._cg_ing_buf = torch.zeros(
            (self._cg_max_step, n_cap * self.cfg.hidden_size), device=self.device, dtype=dtype
        )
        self._cg_ing_cos = torch.zeros(
            (self._cg_max_step, 1, self.cfg.head_dim // 2), device=self.device, dtype=torch.float32
        )
        self._cg_ing_sin = torch.zeros(
            (self._cg_max_step, 1, self.cfg.head_dim // 2), device=self.device, dtype=torch.float32
        )
        self._cg_step_meta = torch.zeros((2,), device=self.device, dtype=torch.int32)
        self._cg_step_meta_cpu = torch.zeros((2,), dtype=torch.int32).pin_memory()
        self._cg_blk_emb[1:].copy_(self._cg_mask_emb.unsqueeze(0).expand(b_sz - 1, -1))
        self._cg_enabled = True

    def _update_static_mask(self) -> None:
        if not self._cg_enabled:
            return
        valid_ctx = min(self._ctx_pos, self._cg_max_ctx)
        self._cg_attn_mask[0, 0, 0, : self._cg_max_ctx].zero_()
        if valid_ctx > 0:
            self._cg_attn_mask[0, 0, 0, :valid_ctx] = True
        self._cg_attn_mask[0, 0, 0, self._cg_max_ctx :] = True

    def _capture_draft_graph(self) -> None:
        """Capture entire 6-layer DFlash forward + FRVocabHead into one static CUDAGraph."""
        b_sz = self.cfg.block_size

        def _body() -> tuple[Any, Any]:
            h = self._cg_blk_emb
            for layer in self.layers:
                h = layer.forward_block_static(h, self._cg_cos_b, self._cg_sin_b, self._cg_attn_mask)
            h_out = self.norm(h[1:12])
            logits = self.model.project_logits(h_out, subset_wt=self.fr_head._subset_wt, already_normed=True)
            lf = logits.to(torch.float32)
            lse = torch.logsumexp(lf, dim=-1, keepdim=True)
            top_v, idx = torch.topk(lf, k=4, dim=-1)
            probs = torch.exp(top_v - lse)
            return idx, probs

        # Warmup on current stream before capture
        self._cg_blk_emb[1:].copy_(self._cg_mask_emb.unsqueeze(0).expand(b_sz - 1, -1))
        for _ in range(2):
            _ = _body()
        import gc

        gc.collect()
        torch.cuda.synchronize()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_idx, out_probs = _body()
        finally:
            if gc_was_enabled:
                gc.enable()
        self._cg_graph = g
        self._cg_out_idx = out_idx
        self._cg_out_probs = out_probs

    def _capture_fused_step_graph(self) -> None:
        """Capture SpecMoE fused-KV `ingest(1..8)` + 6-layer `draft_block(16)` + `FRVocabHead` into 1 CUDAGraph."""
        b_sz = self.cfg.block_size

        def _body() -> tuple[Any, Any]:
            ctx_h = self.hidden_norm(self.fc(self._cg_ing_buf))
            h = self._cg_blk_emb
            for idx, layer in enumerate(self.layers):
                h = layer.forward_block_fused_kv(
                    h,
                    ctx_h,
                    self._cg_ing_cos,
                    self._cg_ing_sin,
                    self._cg_cos_b,
                    self._cg_sin_b,
                    self._cg_attn_mask,
                    self._cg_step_meta,
                    write_mask=(idx == 0),
                )
            h_out = self.norm(h[1:12])
            logits = self.model.project_logits(h_out, subset_wt=self.fr_head._subset_wt, already_normed=True)
            lf = logits.to(torch.float32)
            lse = torch.logsumexp(lf, dim=-1, keepdim=True)
            top_v, idx = torch.topk(lf, k=4, dim=-1)
            probs = torch.exp(top_v - lse)
            return idx, probs

        # Save real KV state before warmup/capture
        saved_meta = self._cg_step_meta.clone()
        self._cg_step_meta.zero_()  # n_valid=0 during warmup/capture so KV cache is untouched!
        self._cg_blk_emb[1:].copy_(self._cg_mask_emb.unsqueeze(0).expand(b_sz - 1, -1))
        for _ in range(2):
            _ = _body()
        import gc

        gc.collect()
        torch.cuda.synchronize()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_idx, out_probs = _body()
        finally:
            if gc_was_enabled:
                gc.enable()
        self._cg_step_meta.copy_(saved_meta)
        self._cg_step_graph = g
        self._cg_step_out_idx = out_idx
        self._cg_step_out_probs = out_probs

    def export_state(self) -> Any:
        """Export DFlash context KV cache for `HybridStateCache` Radix prefix sharing."""
        if self._cg_enabled:
            n_keep = min(self._ctx_pos, self._cg_max_ctx)
            kv = [
                (
                    layer._static_k[0, :, :n_keep, :].detach().to("cpu").clone(),
                    layer._static_v[0, :, :n_keep, :].detach().to("cpu").clone(),
                )
                for layer in self.layers
            ]
            return (int(self._ctx_pos), True, kv)
        kv_dyn = [
            (
                None if layer._k_ctx is None else (layer._k_ctx if self.backend == "mlx" else layer._k_ctx.clone()),
                None if layer._v_ctx is None else (layer._v_ctx if self.backend == "mlx" else layer._v_ctx.clone()),
            )
            for layer in self.layers
        ]
        return (int(self._ctx_pos), False, kv_dyn)

    def import_state(self, state: Any) -> None:
        """Restore DFlash context KV cache from a `HybridStateCache` Radix snapshot."""
        if state is None:
            self.reset_state()
            return
        ctx_pos, is_static, kv = state
        self._ctx_pos = int(ctx_pos)
        if is_static and self._cg_enabled:
            for layer, (k_s, v_s) in zip(self.layers, kv, strict=True):
                n_s = int(k_s.shape[1])
                if n_s > 0:
                    layer._static_k[0, :, :n_s, :].copy_(k_s)
                    layer._static_v[0, :, :n_s, :].copy_(v_s)
                layer._ctx_len = n_s
            self._update_static_mask()
        else:
            for layer, (k_s, v_s) in zip(self.layers, kv, strict=True):
                layer._k_ctx = k_s if (k_s is None or self.backend == "mlx") else k_s.clone()
                layer._v_ctx = v_s if (v_s is None or self.backend == "mlx") else v_s.clone()
                layer._ctx_len = 0 if k_s is None else int(k_s.shape[0])

    def step_and_draft_topk(
        self,
        captured_layers: list[Any],
        n_valid: int,
        anchor_token: int,
        *,
        max_k: int | None = None,
        top_b: int = 4,
        path_indices: list[int] | None = None,
    ) -> tuple[list[list[int]], list[list[float]]]:
        """Fused 1-CUDAGraph `ingest_target_features` + `draft_block` returning `[K, B]` top-B candidates."""
        max_cg_k = min(11, self.cfg.block_size - 1) if self._cg_enabled else (self.cfg.block_size - 1)
        k_want = min(max_cg_k, int(max_k)) if max_k is not None else max_cg_k
        b_use = max(1, min(4, int(top_b)))
        eff_n = len(path_indices) if path_indices is not None else int(n_valid)
        if (
            self._cg_enabled
            and HAS_TRITON
            and captured_layers
            and 1 <= eff_n <= self._cg_max_step
            and k_want > 0
            and (self._ctx_pos + eff_n + self.cfg.block_size) <= self._cg_rope_cos.shape[0]
            and self.cfg.block_size == 16
        ):
            pos0 = self._ctx_pos
            h_dim = self.cfg.hidden_size
            if path_indices is not None and path_indices != list(range(eff_n)):
                idx_t = torch.tensor(path_indices, device=self.device, dtype=torch.int64)
                for j, t in enumerate(captured_layers):
                    self._cg_ing_buf[:eff_n, j * h_dim : (j + 1) * h_dim].copy_(t.index_select(0, idx_t))
            else:
                for j, t in enumerate(captured_layers):
                    self._cg_ing_buf[:eff_n, j * h_dim : (j + 1) * h_dim].copy_(t[:eff_n])
            self._cg_ing_cos.copy_(self._cg_rope_cos[pos0 : pos0 + self._cg_max_step])
            self._cg_ing_sin.copy_(self._cg_rope_sin[pos0 : pos0 + self._cg_max_step])
            self._cg_step_meta_cpu[0] = pos0
            self._cg_step_meta_cpu[1] = eff_n
            self._cg_step_meta.copy_(self._cg_step_meta_cpu, non_blocking=True)

            pos_blk = pos0 + eff_n
            b_sz = self.cfg.block_size
            anchor_emb = self.model.lookup_token_embeddings([int(anchor_token)])[0]
            self._cg_blk_emb[0].copy_(anchor_emb)
            self._cg_cos_b.copy_(self._cg_rope_cos[pos_blk : pos_blk + b_sz])
            self._cg_sin_b.copy_(self._cg_rope_sin[pos_blk : pos_blk + b_sz])

            if self._cg_step_graph is None:
                self._capture_fused_step_graph()
            self._cg_step_graph.replay()

            self._ctx_pos = pos_blk
            for layer in self.layers:
                layer._ctx_len = min(self._ctx_pos, self._cg_max_ctx)
            sub_ids = self._cg_step_out_idx[:k_want, :b_use].detach().cpu().tolist()
            p_list = self._cg_step_out_probs[:k_want, :b_use].detach().cpu().tolist()
            id_lut = self.fr_head._active_ids_np
            toks_2d = [[int(id_lut[i]) for i in row] for row in sub_ids]
            probs_2d = [[float(p) for p in row] for row in p_list]
            return toks_2d, probs_2d

        if self.backend == "mlx" and captured_layers and eff_n > 0:
            max_cg_k = self.cfg.block_size - 1
            k_want = min(max_cg_k, int(max_k)) if max_k is not None else max_cg_k
            if k_want <= 0:
                self.ingest_target_features(captured_layers, n_valid=eff_n)
                return [], []
            if path_indices is not None and path_indices != list(range(eff_n)):
                idx_m = mx.array(path_indices, dtype=mx.int32)
                sel_caps = [t[idx_m] for t in captured_layers]
                cat = mx.concatenate(sel_caps, axis=-1)[:eff_n]
            else:
                cat = mx.concatenate(captured_layers, axis=-1)[:eff_n]
            s_len = int(cat.shape[0])
            ctx_h = self.hidden_norm(self.fc(cat))
            b_len = k_want + 1
            blk_ids = [int(anchor_token)] + [self.cfg.mask_token_id] * k_want
            lookup_fn = getattr(self.model, "lookup_token_embeddings", self.model.embed_tokens)
            h = lookup_fn(blk_ids)
            cos_all, sin_all = _rope_cos_sin(
                self._ctx_pos,
                s_len + b_len,
                self.cfg.head_dim,
                self.cfg.rope_theta,
                backend="mlx",
                device=self.device,
            )
            for layer in self.layers:
                h = layer.forward_block_mlx_fused_kv(h, ctx_h, cos_all, sin_all)
            self._ctx_pos += s_len
            h_out = self.norm(h[1:])
            logits = self.model.project_logits(h_out, subset_wt=self.fr_head._subset_wt, already_normed=True)
            lf = logits.astype(mx.float32)
            lse = mx.logsumexp(lf, axis=-1, keepdims=True)
            probs_all = mx.exp(lf - lse)
            mx.eval(probs_all)
            p_np = np.asarray(probs_all, dtype=np.float32)
            id_lut = self.fr_head._active_ids_np
            b_eff = min(b_use, p_np.shape[-1])
            part = np.argpartition(-p_np, b_eff - 1, axis=-1)[:, :b_eff]
            row_idx = np.arange(p_np.shape[0])[:, None]
            order = np.argsort(-p_np[row_idx, part], axis=-1)
            top_ids = part[row_idx, order]
            top_ps = p_np[row_idx, top_ids]
            return (
                [[int(id_lut[i]) for i in row] for row in top_ids.tolist()],
                [[float(p) for p in row] for row in top_ps.tolist()],
            )

        if path_indices is not None and captured_layers and path_indices != list(range(eff_n)):
            if self.backend == "mlx":
                idx_m = mx.array(path_indices, dtype=mx.int32)
                sel_caps = [t[idx_m] for t in captured_layers]
            else:
                idx_t = torch.tensor(path_indices, device=captured_layers[0].device, dtype=torch.int64)
                sel_caps = [t.index_select(0, idx_t) for t in captured_layers]
            self.ingest_target_features(sel_caps, n_valid=eff_n)
        else:
            self.ingest_target_features(captured_layers, n_valid=eff_n)
        return self.draft_block_topk(anchor_token, max_k=max_k, top_b=b_use)

    def step_and_draft(
        self,
        captured_layers: list[Any],
        n_valid: int,
        anchor_token: int,
        *,
        max_k: int | None = None,
    ) -> tuple[list[int], list[float]]:
        """Fused 1-CUDAGraph `ingest_target_features(n_valid)` + `draft_block(anchor_token)`."""
        toks_2d, probs_2d = self.step_and_draft_topk(
            captured_layers, n_valid, anchor_token, max_k=max_k, top_b=1
        )
        return [r[0] for r in toks_2d], [r[0] for r in probs_2d]

    @classmethod
    def try_load(cls, model: Any, slab_dir: str | Path, *, fr_vocab_size: int = 32768) -> DFlashRunner | None:
        sdir = Path(slab_dir)
        if not ((sdir / "dflash_config.json").exists() and (sdir / "dflash.safetensors").exists()):
            return None
        return cls(model, sdir, fr_vocab_size=fr_vocab_size)

    def reset_state(self) -> None:
        self._ctx_pos = 0
        for layer in self.layers:
            layer.reset_cache()
        self._update_static_mask()

    def trim_state(self, new_len: int) -> None:
        self._ctx_pos = max(0, int(new_len))
        for layer in self.layers:
            layer.trim_cache(self._ctx_pos)
        self._update_static_mask()

    def prepare_prompt(self, prompt_tokens: list[int]) -> None:
        old_wt = self.fr_head._subset_wt
        self.fr_head.refresh_with_prompt(prompt_tokens)
        # Invalidate captured graph only if FRVocabHead subset tensor pointer changed
        if self.fr_head._subset_wt is not old_wt:
            self._cg_graph = None
            self._cg_step_graph = None
        self.reset_state()

    def ingest_target_features(self, captured_layers: list[Any], *, n_valid: int | None = None) -> None:
        """Project target hidden states from `target_layer_ids` and append to DFlash context KV cache."""
        if not captured_layers:
            return
        if self.backend == "mlx":
            cat = mx.concatenate(captured_layers, axis=-1)
            if n_valid is not None:
                cat = cat[:n_valid]
            t_len = int(cat.shape[0])
            if t_len == 0:
                return
            ctx_h = self.hidden_norm(self.fc(cat))
        else:
            cat = torch.cat(captured_layers, dim=-1)
            if n_valid is not None:
                cat = cat[:n_valid]
            t_len = int(cat.shape[0])
            if t_len == 0:
                return
            ctx_h = self.hidden_norm(self.fc(cat))

        if self._cg_enabled and self._ctx_pos + t_len <= self._cg_rope_cos.shape[0]:
            cos = self._cg_rope_cos[self._ctx_pos : self._ctx_pos + t_len]
            sin = self._cg_rope_sin[self._ctx_pos : self._ctx_pos + t_len]
        else:
            cos, sin = _rope_cos_sin(
                self._ctx_pos, t_len, self.cfg.head_dim, self.cfg.rope_theta, backend=self.backend, device=self.device
            )
        for layer in self.layers:
            layer.append_context_kv(ctx_h, cos, sin, pos_start=self._ctx_pos)
        self._ctx_pos += t_len
        self._update_static_mask()

    def draft_block_topk(
        self,
        anchor_token: int,
        *,
        max_k: int | None = None,
        top_b: int = 4,
    ) -> tuple[list[list[int]], list[list[float]]]:
        """Run 1 parallel block-diffusion pass returning `[K, B]` `(cand_tokens, cand_probs)`."""
        max_cg_k = min(11, self.cfg.block_size - 1) if self._cg_enabled else (self.cfg.block_size - 1)
        k_want = min(max_cg_k, int(max_k)) if max_k is not None else max_cg_k
        b_use = max(1, min(4, int(top_b)))
        if k_want <= 0:
            return [], []

        id_lut = self.fr_head._active_ids_np
        if self._cg_enabled and (self._ctx_pos + self.cfg.block_size) <= self._cg_rope_cos.shape[0]:
            b_sz = self.cfg.block_size
            anchor_emb = self.model.lookup_token_embeddings([int(anchor_token)])[0]
            self._cg_blk_emb[0].copy_(anchor_emb)
            self._cg_blk_emb[1:].copy_(self._cg_mask_emb.unsqueeze(0).expand(b_sz - 1, -1))
            self._cg_cos_b.copy_(self._cg_rope_cos[self._ctx_pos : self._ctx_pos + b_sz])
            self._cg_sin_b.copy_(self._cg_rope_sin[self._ctx_pos : self._ctx_pos + b_sz])
            if self._cg_graph is None:
                self._capture_draft_graph()
            self._cg_graph.replay()
            sub_ids = self._cg_out_idx[:k_want, :b_use].detach().cpu().tolist()
            p_list = self._cg_out_probs[:k_want, :b_use].detach().cpu().tolist()
            return [[int(id_lut[i]) for i in row] for row in sub_ids], [[float(p) for p in row] for row in p_list]

        b_len = k_want + 1
        blk_ids = [int(anchor_token)] + [self.cfg.mask_token_id] * k_want
        lookup_fn = getattr(self.model, "lookup_token_embeddings", self.model.embed_tokens)
        h = lookup_fn(blk_ids)
        cos_b, sin_b = _rope_cos_sin(
            self._ctx_pos, b_len, self.cfg.head_dim, self.cfg.rope_theta, backend=self.backend, device=self.device
        )
        for layer in self.layers:
            h = layer.forward_block(h, cos_b, sin_b)
        h_out = self.norm(h[1:])  # [k_want, H]

        logits = self.model.project_logits(h_out, subset_wt=self.fr_head._subset_wt, already_normed=True)
        if self.backend == "mlx":
            lf = logits.astype(mx.float32)
            lse = mx.logsumexp(lf, axis=-1, keepdims=True)
            probs_all = mx.exp(lf - lse)
            mx.eval(probs_all)
            p_np = np.asarray(probs_all, dtype=np.float32)
            b_eff = min(b_use, p_np.shape[-1])
            part = np.argpartition(-p_np, b_eff - 1, axis=-1)[:, :b_eff]
            row_idx = np.arange(p_np.shape[0])[:, None]
            order = np.argsort(-p_np[row_idx, part], axis=-1)
            top_ids = part[row_idx, order]
            top_ps = p_np[row_idx, top_ids]
            return (
                [[int(id_lut[i]) for i in row] for row in top_ids.tolist()],
                [[float(p) for p in row] for row in top_ps.tolist()],
            )

        lf = logits.to(torch.float32)
        p_all = torch.softmax(lf, dim=-1)
        b_eff = min(b_use, int(p_all.shape[-1]))
        probs, idx = torch.topk(p_all, k=b_eff, dim=-1)
        sub_ids = idx.detach().cpu().tolist()
        p_list = probs.detach().cpu().tolist()
        return [[int(id_lut[i]) for i in row] for row in sub_ids], [[float(p) for p in row] for row in p_list]

    def draft_block(self, anchor_token: int, *, max_k: int | None = None) -> tuple[list[int], list[float]]:
        """Run 1 parallel block-diffusion pass returning `(draft_tokens, top1_probs)` for `K` positions."""
        toks_2d, probs_2d = self.draft_block_topk(anchor_token, max_k=max_k, top_b=1)
        return [r[0] for r in toks_2d], [r[0] for r in probs_2d]
