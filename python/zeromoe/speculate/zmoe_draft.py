"""Standalone `ZeroMoE-Draft` (`Parallel Block Trunk + MicroWeaver + AllLayerRouterSketch`).

Zero external drafter dependencies (`0` reliance on `z-lab/dflash`, `EAGLE`, or `SpecForge`).
Co-designs multi-token drafting with sparse MoE tiered-memory physics (`HBM / PCIe UVA / NVMe SSD`):
1. **Parallel Block-Diffusion Trunk (`4` layers):** Single-pass parallel marginal extraction over
   frozen target `FRVocabHead` (`top_c = 128` candidates per future position, `0` extra vocab matrix).
2. **`MicroWeaver` (`2` causal cross-marginal layers):** Refines candidate distributions autoregressively
   inside the tiny `top_c = 128` subspace (`0` full-vocab GEMMs), restoring cross-position coherence on
   both free-form RU/EN prose and branching code.
3. **`AllLayerRouterSketch` (`rank-192` factorized head):** Predicts per-candidate `[L, top_m]` expert
   activations across ALL `L` target MoE layers `4-8 ms` ahead of verification for `AllLayerSketchOracle`
   tree shaping and early async PCIe DMA / NVMe `F_NOCACHE` prefetching.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from zeromoe.blocks.linear_norm import MLXDenseLinear, RMSNorm, TorchDenseLinear
from zeromoe.kernels import HAS_MLX, HAS_TORCH
from zeromoe.speculate.mtp_dflash import FRVocabHead

if HAS_MLX:
    import mlx.core as mx

if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F


ZMOE_DRAFT_CONFIG_FILENAME = "zmoe_draft_config.json"
ZMOE_DRAFT_WEIGHTS_FILENAME = "zmoe_draft.safetensors"


def default_target_layer_ids(num_layers: int, n_taps: int = 6) -> tuple[int, ...]:
    """Select `n_taps` evenly spaced intermediate-to-final layer indices in `0 .. num_layers - 1`."""
    n_l = max(1, int(num_layers))
    k = min(n_l, max(1, int(n_taps)))
    if k == n_l:
        return tuple(range(n_l))
    ids = sorted({min(n_l - 1, max(0, round((i + 1) * (n_l - 1) / float(k)))) for i in range(k)})
    while len(ids) < k:
        for cand in range(n_l - 1, -1, -1):
            if cand not in ids:
                ids.append(cand)
                ids.sort()
                break
    return tuple(ids)


def default_gdn_layer_ids(model: Any, max_gdn_taps: int = 4) -> tuple[int, ...]:
    """Select up to `max_gdn_taps` evenly spaced `GatedDeltaNetMixer` layer indices from `model` (`ReaDy`)."""
    all_gdn = [
        i
        for i, blk in enumerate(getattr(model, "blocks", ()))
        if hasattr(blk.mixer, "dk") and hasattr(blk.mixer, "dv") and hasattr(blk.mixer, "_state")
    ]
    if not all_gdn:
        return ()
    k = min(len(all_gdn), max(1, int(max_gdn_taps)))
    rel = default_target_layer_ids(len(all_gdn), n_taps=k)
    return tuple(int(all_gdn[idx]) for idx in rel)


@dataclass(frozen=True)
class ZeroMoEDraftConfig:
    version: int = 1
    block_size: int = 12
    target_layer_ids: tuple[int, ...] = (6, 13, 20, 26, 33, 39)
    target_hidden_size: int = 2048
    target_emb_dim: int = 2048
    d_model: int = 1536
    d_ff: int = 4096
    n_layers: int = 4
    n_q_heads: int = 12
    n_kv_heads: int = 4
    head_dim: int = 128
    max_ctx: int = 4096
    rope_theta: float = 1000000.0
    rms_norm_eps: float = 1e-6
    top_c: int = 128
    weaver_dim: int = 768
    weaver_ff: int = 2048
    weaver_layers: int = 2
    weaver_heads: int = 6
    router_rank: int = 192
    num_target_layers: int = 40
    num_experts: int = 256
    target_top_k: int = 8
    fr_vocab_size: int = 49152
    per_tap_norm: bool = False
    use_gdn_state_reader: bool = False
    gdn_state_rank: int = 64
    gdn_layer_ids: tuple[int, ...] = ()
    gdn_num_heads: int = 0
    gdn_head_k_dim: int = 0
    gdn_head_v_dim: int = 0

    @classmethod
    def for_target_model(
        cls,
        model: Any,
        *,
        block_size: int = 12,
        n_taps: int = 6,
        d_model: int = 2048,
        d_ff: int = 6144,
        n_layers: int = 5,
        n_q_heads: int = 16,
        n_kv_heads: int = 4,
        weaver_dim: int = 768,
        weaver_ff: int = 2048,
        weaver_layers: int = 2,
        weaver_heads: int = 6,
        router_rank: int = 192,
        top_c: int = 128,
        max_ctx: int = 4096,
        fr_vocab_size: int = 0,
        per_tap_norm: bool = True,
        use_gdn_state_reader: bool = False,
        gdn_state_rank: int = 64,
        max_gdn_taps: int = 4,
    ) -> ZeroMoEDraftConfig:
        num_l = len(model.blocks)
        h_emb = int(model.hidden_dim)
        h_tap = h_emb  # `model.py` mean-pools 4-stream hyper-connection taps to `[S, H]`
        num_e = int(model.manifest.num_experts)
        top_k = int(model.manifest.top_k)
        model_theta = 1000000.0
        for blk in model.blocks:
            th = getattr(blk.mixer, "rope_theta", None)
            if th is not None and float(th) > 0.0:
                model_theta = float(th)
                break
        hd = d_model // n_q_heads
        if hd * n_q_heads != d_model or (hd % 2) != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_q_heads={n_q_heads} with even head_dim")
        eff_fr = int(model.vocab_size) if int(fr_vocab_size) <= 0 else min(int(fr_vocab_size), int(model.vocab_size))
        use_ptn = bool(per_tap_norm)
        gdn_ids = default_gdn_layer_ids(model, max_gdn_taps=max_gdn_taps) if bool(use_gdn_state_reader) else ()
        eff_gdn = len(gdn_ids) > 0
        gdn_nh = gdn_dk = gdn_dv = 0
        if eff_gdn:
            m0 = model.blocks[gdn_ids[0]].mixer
            gdn_nh = int(m0.num_heads)
            gdn_dk = int(m0.dk)
            gdn_dv = int(m0.dv)
        return cls(
            version=2 if (use_ptn or eff_gdn) else 1,
            block_size=int(block_size),
            target_layer_ids=default_target_layer_ids(num_l, n_taps=n_taps),
            target_hidden_size=h_tap,
            target_emb_dim=h_emb,
            d_model=int(d_model),
            d_ff=int(d_ff),
            n_layers=int(n_layers),
            n_q_heads=int(n_q_heads),
            n_kv_heads=int(n_kv_heads),
            head_dim=hd,
            max_ctx=int(max_ctx),
            rope_theta=model_theta,
            top_c=min(int(top_c), int(model.vocab_size)),
            weaver_dim=int(weaver_dim),
            weaver_ff=int(weaver_ff),
            weaver_layers=int(weaver_layers),
            weaver_heads=int(weaver_heads),
            router_rank=int(router_rank),
            num_target_layers=num_l,
            num_experts=num_e,
            target_top_k=top_k,
            fr_vocab_size=eff_fr,
            per_tap_norm=use_ptn,
            use_gdn_state_reader=eff_gdn,
            gdn_state_rank=max(8, int(gdn_state_rank)),
            gdn_layer_ids=gdn_ids,
            gdn_num_heads=gdn_nh,
            gdn_head_k_dim=gdn_dk,
            gdn_head_v_dim=gdn_dv,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_layer_ids"] = list(self.target_layer_ids)
        d["gdn_layer_ids"] = list(self.gdn_layer_ids)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ZeroMoEDraftConfig:
        valid = cls.__dataclass_fields__.keys()
        kw = {k: v for k, v in data.items() if k in valid}
        if "target_layer_ids" in kw:
            kw["target_layer_ids"] = tuple(int(i) for i in kw["target_layer_ids"])
        if "gdn_layer_ids" in kw:
            kw["gdn_layer_ids"] = tuple(int(i) for i in kw["gdn_layer_ids"])
        return cls(**kw)

    def save(self, slab_dir: str | Path) -> Path:
        out = Path(slab_dir) / ZMOE_DRAFT_CONFIG_FILENAME
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, slab_dir: str | Path) -> ZeroMoEDraftConfig:
        p = Path(slab_dir) / ZMOE_DRAFT_CONFIG_FILENAME
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


def _rope_cos_sin_np(start_pos: int, seq_len: int, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    half = head_dim // 2
    inv_freq = np.exp(-math.log(float(theta)) * (np.arange(0, half, dtype=np.float32) / float(half)))
    pos = np.arange(start_pos, start_pos + seq_len, dtype=np.float32)[:, None]
    ang = pos * inv_freq[None, :]
    return np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]


def _apply_rope_any(x: Any, cos: Any, sin: Any, *, backend: str) -> Any:
    """Apply split-half RoPE to `x` `[S, H, D]` using `cos, sin` `[S, 1, D//2]`."""
    half = int(x.shape[-1]) // 2
    if backend == "mlx":
        xf = x.astype(mx.float32)
        x1, x2 = xf[..., :half], xf[..., half:]
        out = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
        return out.astype(x.dtype)
    xf = x.to(torch.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


# ============================================================================
# PyTorch Trainable Module (Exact 1-to-1 safetensors key layout for H100 train)
# ============================================================================

if HAS_TORCH:

    class _TorchRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.to(torch.float32)
            r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * r).to(x.dtype) * self.weight.to(x.dtype)

    class _TorchTrunkLayer(nn.Module):
        def __init__(self, cfg: ZeroMoEDraftConfig) -> None:
            super().__init__()
            d, hd = cfg.d_model, cfg.head_dim
            self.n_q, self.n_kv, self.hd = cfg.n_q_heads, cfg.n_kv_heads, hd
            self.in_norm = _TorchRMSNorm(d, cfg.rms_norm_eps)
            self.q_proj = nn.Linear(d, self.n_q * hd, bias=False)
            self.k_proj = nn.Linear(d, self.n_kv * hd, bias=False)
            self.v_proj = nn.Linear(d, self.n_kv * hd, bias=False)
            self.q_norm = _TorchRMSNorm(hd, cfg.rms_norm_eps)
            self.k_norm = _TorchRMSNorm(hd, cfg.rms_norm_eps)
            self.o_proj = nn.Linear(self.n_q * hd, d, bias=False)
            self.post_norm = _TorchRMSNorm(d, cfg.rms_norm_eps)
            self.gate_proj = nn.Linear(d, cfg.d_ff, bias=False)
            self.up_proj = nn.Linear(d, cfg.d_ff, bias=False)
            self.down_proj = nn.Linear(cfg.d_ff, d, bias=False)

        def project_context_kv(
            self, ctx_h: torch.Tensor, cos_c: torch.Tensor, sin_c: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Project context `[B, T, D]` -> `(K_ctx, V_ctx)` `[B, n_kv, T, hd]` once across all sampled anchors."""
            bsz, t_len, _ = ctx_h.shape
            k = self.k_norm(self.k_proj(ctx_h).view(bsz, t_len, self.n_kv, self.hd))
            v = self.v_proj(ctx_h).view(bsz, t_len, self.n_kv, self.hd)
            half = self.hd // 2
            kf = k.to(torch.float32)
            k1, k2 = kf[..., :half], kf[..., half:]
            k_rot = torch.cat([k1 * cos_c - k2 * sin_c, k2 * cos_c + k1 * sin_c], dim=-1).to(ctx_h.dtype)
            return k_rot.permute(0, 2, 1, 3).contiguous(), v.permute(0, 2, 1, 3).contiguous()

        def forward_train_blocks(
            self,
            h_blk: torch.Tensor,
            k_ctx: torch.Tensor,
            v_ctx: torch.Tensor,
            cos_blk: torch.Tensor,
            sin_blk: torch.Tensor,
            ctx_allow_mask: torch.Tensor,
        ) -> torch.Tensor:
            """Vectorized block-diffusion training forward for `N_anc` anchors per sequence.

            Args:
                h_blk: `[B, N_anc, B_sz, D]`
                k_ctx, v_ctx: `[B, n_kv, T, hd]`
                cos_blk, sin_blk: `[B, N_anc, B_sz, 1, hd // 2]`
                ctx_allow_mask: `[B, N_anc, T]` bool (`True` where `ctx_idx <= anchor_pos`)
            """
            bsz, n_anc, b_sz, d_dim = h_blk.shape
            t_ctx = k_ctx.shape[2]
            x = self.in_norm(h_blk)
            q = self.q_norm(self.q_proj(x).view(bsz, n_anc, b_sz, self.n_q, self.hd))
            kb = self.k_norm(self.k_proj(x).view(bsz, n_anc, b_sz, self.n_kv, self.hd))
            vb = self.v_proj(x).view(bsz, n_anc, b_sz, self.n_kv, self.hd)

            half = self.hd // 2
            qf, kbf = q.to(torch.float32), kb.to(torch.float32)
            q = torch.cat(
                [
                    qf[..., :half] * cos_blk - qf[..., half:] * sin_blk,
                    qf[..., half:] * cos_blk + qf[..., :half] * sin_blk,
                ],
                dim=-1,
            ).to(h_blk.dtype)
            kb = torch.cat(
                [
                    kbf[..., :half] * cos_blk - kbf[..., half:] * sin_blk,
                    kbf[..., half:] * cos_blk + kbf[..., :half] * sin_blk,
                ],
                dim=-1,
            ).to(h_blk.dtype)

            # Reshape to `[B * N_anc, n_heads, B_sz, hd]` and attend over `[T_ctx + B_sz]`
            q_f = q.permute(0, 1, 3, 2, 4).reshape(bsz * n_anc, self.n_q, b_sz, self.hd)
            kb_f = kb.permute(0, 1, 3, 2, 4).reshape(bsz * n_anc, self.n_kv, b_sz, self.hd)
            vb_f = vb.permute(0, 1, 3, 2, 4).reshape(bsz * n_anc, self.n_kv, b_sz, self.hd)
            kc_exp = (
                k_ctx.unsqueeze(1)
                .expand(bsz, n_anc, self.n_kv, t_ctx, self.hd)
                .reshape(bsz * n_anc, self.n_kv, t_ctx, self.hd)
            )
            vc_exp = (
                v_ctx.unsqueeze(1)
                .expand(bsz, n_anc, self.n_kv, t_ctx, self.hd)
                .reshape(bsz * n_anc, self.n_kv, t_ctx, self.hd)
            )
            k_all = torch.cat([kc_exp, kb_f], dim=2)
            v_all = torch.cat([vc_exp, vb_f], dim=2)

            blk_true = torch.ones((bsz, n_anc, b_sz), device=h_blk.device, dtype=torch.bool)
            full_mask = torch.cat([ctx_allow_mask, blk_true], dim=-1).reshape(bsz * n_anc, 1, 1, t_ctx + b_sz)
            attn = F.scaled_dot_product_attention(
                q_f,
                k_all,
                v_all,
                attn_mask=full_mask,
                is_causal=False,
                scale=self.hd**-0.5,
                enable_gqa=True,
            )
            attn_merged = attn.permute(0, 2, 1, 3).reshape(bsz, n_anc, b_sz, self.n_q * self.hd)
            h_blk = h_blk + self.o_proj(attn_merged)
            h2 = self.post_norm(h_blk)
            return h_blk + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))

    class _TorchWeaverLayer(nn.Module):
        def __init__(self, cfg: ZeroMoEDraftConfig) -> None:
            super().__init__()
            dw = cfg.weaver_dim
            nh = cfg.weaver_heads
            hd = dw // nh
            if hd * nh != dw:
                raise ValueError(f"weaver_dim={dw} must be divisible by weaver_heads={nh}")
            self.nh, self.hd = nh, hd
            self.in_norm = _TorchRMSNorm(dw, cfg.rms_norm_eps)
            self.q_proj = nn.Linear(dw, dw, bias=False)
            self.k_proj = nn.Linear(dw, dw, bias=False)
            self.v_proj = nn.Linear(dw, dw, bias=False)
            self.o_proj = nn.Linear(dw, dw, bias=False)
            self.post_norm = _TorchRMSNorm(dw, cfg.rms_norm_eps)
            self.gate_proj = nn.Linear(dw, cfg.weaver_ff, bias=False)
            self.up_proj = nn.Linear(dw, cfg.weaver_ff, bias=False)
            self.down_proj = nn.Linear(cfg.weaver_ff, dw, bias=False)

        def forward(self, u: torch.Tensor) -> torch.Tensor:
            """Causal self-attention over `K_draft` steps: `u` `[N, K, D_w]` -> `[N, K, D_w]`."""
            n_b, k_len, dw = u.shape
            x = self.in_norm(u)
            q = self.q_proj(x).view(n_b, k_len, self.nh, self.hd).transpose(1, 2)
            k = self.k_proj(x).view(n_b, k_len, self.nh, self.hd).transpose(1, 2)
            v = self.v_proj(x).view(n_b, k_len, self.nh, self.hd).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=(k_len > 1), scale=self.hd**-0.5)
            u = u + self.o_proj(attn.transpose(1, 2).contiguous().view(n_b, k_len, dw))
            u2 = self.post_norm(u)
            return u + self.down_proj(F.silu(self.gate_proj(u2)) * self.up_proj(u2))

    class ZeroMoEDraftTorchModel(nn.Module):
        """Trainable PyTorch `ZeroMoE-Draft` module exporting `zmoe_draft.safetensors` directly."""

        def __init__(self, cfg: ZeroMoEDraftConfig) -> None:
            super().__init__()
            self.cfg = cfg
            n_taps = len(cfg.target_layer_ids)
            self.tap_norms: nn.ModuleList | None = (
                nn.ModuleList([_TorchRMSNorm(cfg.target_hidden_size, cfg.rms_norm_eps) for _ in range(n_taps)])
                if cfg.per_tap_norm
                else None
            )
            self.ctx_proj = nn.Linear(n_taps * cfg.target_hidden_size, cfg.d_model, bias=False)
            self.ctx_norm = _TorchRMSNorm(cfg.d_model, cfg.rms_norm_eps)
            self.in_emb_proj = nn.Linear(cfg.target_emb_dim, cfg.d_model, bias=False)
            self.slot_emb = nn.Embedding(cfg.block_size, cfg.d_model)
            self.layers = nn.ModuleList([_TorchTrunkLayer(cfg) for _ in range(cfg.n_layers)])
            self.trunk_norm = _TorchRMSNorm(cfg.d_model, cfg.rms_norm_eps)
            self.out_proj = nn.Linear(cfg.d_model, cfg.target_emb_dim, bias=False)
            self.trunk_out_norm = _TorchRMSNorm(cfg.target_emb_dim, cfg.rms_norm_eps)

            # MicroWeaver (`top_c` conditional stitcher)
            self.weaver_h_in = nn.Linear(cfg.d_model, cfg.weaver_dim, bias=False)
            self.weaver_prev_emb = nn.Linear(cfg.target_emb_dim, cfg.weaver_dim, bias=False)
            self.weaver_pos_emb = nn.Embedding(cfg.block_size - 1, cfg.weaver_dim)
            self.weaver_layers = nn.ModuleList([_TorchWeaverLayer(cfg) for _ in range(cfg.weaver_layers)])
            self.weaver_out_norm = _TorchRMSNorm(cfg.weaver_dim, cfg.rms_norm_eps)
            self.weaver_cand_proj = nn.Linear(cfg.target_emb_dim, cfg.weaver_dim, bias=False)
            nn.init.zeros_(self.weaver_cand_proj.weight)

            # AllLayerRouterSketch (`[L, E]` low-rank factorized router predictor)
            r_in = cfg.d_model + cfg.weaver_dim
            self.router_in_norm = _TorchRMSNorm(r_in, cfg.rms_norm_eps)
            self.router_tok_proj = nn.Linear(cfg.target_emb_dim, cfg.weaver_dim, bias=False)
            self.router_down = nn.Linear(r_in, cfg.router_rank, bias=False)
            self.router_up = nn.Linear(cfg.router_rank, cfg.num_target_layers * cfg.num_experts, bias=False)

            # ReaDy (`arXiv:2610.20503`) Recurrent GDN State Summary Reader (`S @ q_probe -> low_rank -> d_model`)
            if (
                cfg.use_gdn_state_reader
                and len(cfg.gdn_layer_ids) > 0
                and cfg.gdn_num_heads > 0
                and cfg.gdn_head_k_dim > 0
                and cfg.gdn_head_v_dim > 0
            ):
                n_gdn = len(cfg.gdn_layer_ids)
                flat_gdn = n_gdn * cfg.gdn_num_heads * cfg.gdn_head_v_dim
                probe_init = torch.randn(n_gdn, cfg.gdn_num_heads, cfg.gdn_head_k_dim) * (cfg.gdn_head_k_dim**-0.5)
                self.gdn_q_probe: nn.Parameter | None = nn.Parameter(probe_init)
                self.gdn_in_norm: _TorchRMSNorm | None = _TorchRMSNorm(flat_gdn, cfg.rms_norm_eps)
                self.gdn_down: nn.Linear | None = nn.Linear(flat_gdn, cfg.gdn_state_rank, bias=False)
                self.gdn_out_proj: nn.Linear | None = nn.Linear(cfg.gdn_state_rank, cfg.d_model, bias=False)
                nn.init.zeros_(self.gdn_out_proj.weight)
            else:
                self.gdn_q_probe = None
                self.gdn_in_norm = None
                self.gdn_down = None
                self.gdn_out_proj = None

            half = cfg.head_dim // 2
            inv_f = torch.exp(
                -math.log(float(cfg.rope_theta)) * (torch.arange(0, half, dtype=torch.float32) / float(half))
            )
            self.register_buffer("_inv_freq", inv_f, persistent=False)

        def rope_tables(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Compute `(cos, sin)` `[..., 1, hd // 2]` in float32 for arbitrary integer `positions` `[...]`."""
            ang = positions.to(torch.float32).unsqueeze(-1) * self._inv_freq
            return torch.cos(ang).unsqueeze(-2), torch.sin(ang).unsqueeze(-2)

        def forward_gdn_state_summary(self, gdn_states: torch.Tensor) -> torch.Tensor:
            """Compress committed GDN recurrent states `[..., N_gdn, H_v, D_v, D_k]` -> `[..., d_model]` (`ReaDy`)."""
            assert (
                self.gdn_q_probe is not None
                and self.gdn_in_norm is not None
                and self.gdn_down is not None
                and self.gdn_out_proj is not None
            )
            q_p = self.gdn_q_probe.to(torch.float32).unsqueeze(-1)  # [N_gdn, H_v, D_k, 1]
            probed = torch.matmul(gdn_states.to(torch.float32), q_p).squeeze(-1)  # [..., N_gdn, H_v, D_v]
            flat = probed.reshape(*gdn_states.shape[:-4], -1).to(self.gdn_down.weight.dtype)
            return self.gdn_out_proj(F.silu(self.gdn_down(self.gdn_in_norm(flat))))

        def forward_trunk_blocks(
            self,
            tapped_ctx: torch.Tensor,
            anchor_embs: torch.Tensor,
            anchor_positions: torch.Tensor,
            *,
            gdn_anchor_states: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Run 4-layer Parallel Block-Diffusion Trunk for `N_anc` anchors per sequence.

            Args:
                tapped_ctx: `[B, T, K_tap * H_target]`
                anchor_embs: `[B, N_anc, H_emb]` (embedding of `x_{t_a}`)
                anchor_positions: `[B, N_anc]` int64 indices in `0 .. T - 1`
                gdn_anchor_states: optional `[B, N_anc, N_gdn, H_v, D_v, D_k]` committed GDN states at `last_ctx`

            Returns:
                `(h_draft [B, N_anc, B_sz - 1, d_model], z_vocab [B, N_anc, B_sz - 1, H_emb])`
            """
            bsz, t_ctx, _ = tapped_ctx.shape
            n_anc = anchor_positions.shape[1]
            b_sz = self.cfg.block_size
            device = tapped_ctx.device

            param_dt = self.ctx_proj.weight.dtype
            tapped_ctx = tapped_ctx.to(param_dt)
            anchor_embs = anchor_embs.to(param_dt)
            if self.tap_norms is not None:
                h_t = self.cfg.target_hidden_size
                tapped_ctx = torch.cat(
                    [tn(tapped_ctx[..., i * h_t : (i + 1) * h_t]) for i, tn in enumerate(self.tap_norms)],
                    dim=-1,
                )
            ctx_h = self.ctx_norm(self.ctx_proj(tapped_ctx))
            pos_c = torch.arange(t_ctx, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, t_ctx)
            cos_c, sin_c = self.rope_tables(pos_c)

            slots = self.slot_emb(torch.arange(b_sz, device=device, dtype=torch.int64))  # [B_sz, D]
            h_blk = slots.view(1, 1, b_sz, self.cfg.d_model).expand(bsz, n_anc, b_sz, self.cfg.d_model).clone()
            h_blk[:, :, 0, :] = h_blk[:, :, 0, :] + self.in_emb_proj(anchor_embs)
            if self.gdn_out_proj is not None and gdn_anchor_states is not None:
                h_blk = h_blk + self.forward_gdn_state_summary(gdn_anchor_states).unsqueeze(2)

            offs = torch.arange(b_sz, device=device, dtype=torch.int64).view(1, 1, b_sz)
            blk_pos = anchor_positions.unsqueeze(-1) + 1 + offs  # [B, N_anc, B_sz]
            cos_b, sin_b = self.rope_tables(blk_pos)

            ctx_idx = torch.arange(t_ctx, device=device, dtype=torch.int64).view(1, 1, t_ctx)
            ctx_allow = ctx_idx <= anchor_positions.unsqueeze(-1)  # [B, N_anc, T]

            for layer in self.layers:
                k_c, v_c = layer.project_context_kv(ctx_h, cos_c, sin_c)
                h_blk = layer.forward_train_blocks(h_blk, k_c, v_c, cos_b, sin_b, ctx_allow)

            h_draft = h_blk[:, :, 1:, :]
            z_vocab = self.trunk_out_norm(self.out_proj(self.trunk_norm(h_draft)))
            return h_draft, z_vocab

        def forward_weaver(
            self,
            h_draft: torch.Tensor,
            prev_token_embs: torch.Tensor,
            cand_embs: torch.Tensor,
            trunk_cand_logprobs: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Run 2-layer causal `MicroWeaver` over `K` draft steps (`[N, K, C]`).

            Args:
                h_draft: `[N, K, d_model]`
                prev_token_embs: `[N, K, H_emb]` (`[anchor_emb, emb(x_{t+1}), ..., emb(x_{t+K-1})]`)
                cand_embs: `[N, K, C, H_emb]`
                trunk_cand_logprobs: `[N, K, C]` (float32 log-probs restricted/normalized or raw over top-C)

            Returns:
                `(weaver_logprobs [N, K, C], w_hidden [N, K, weaver_dim])`
            """
            n_b, k_len, _ = h_draft.shape
            pos_ids = torch.arange(k_len, device=h_draft.device, dtype=torch.int64)
            u = (
                self.weaver_h_in(h_draft)
                + self.weaver_prev_emb(prev_token_embs)
                + self.weaver_pos_emb(pos_ids)[None, :, :]
            )
            for w_layer in self.weaver_layers:
                u = w_layer(u)
            w_norm = self.weaver_out_norm(u)
            c_proj = self.weaver_cand_proj(cand_embs)  # [N, K, C, D_w]
            delta = torch.einsum("nkd,nkcd->nkc", w_norm.to(torch.float32), c_proj.to(torch.float32)) * (
                self.cfg.weaver_dim**-0.5
            )
            weaver_lp = F.log_softmax(trunk_cand_logprobs.to(torch.float32) + delta, dim=-1)
            return weaver_lp, u

        def forward_router_sketch(
            self,
            h_draft: torch.Tensor,
            w_hidden: torch.Tensor,
            token_embs: torch.Tensor,
        ) -> torch.Tensor:
            """Predict `[..., L, E]` router logits for candidate tokens."""
            w_mod = w_hidden + self.router_tok_proj(token_embs)
            cat = self.router_in_norm(torch.cat([h_draft, w_mod], dim=-1))
            r = F.silu(self.router_down(cat))
            out = self.router_up(r)
            return out.view(*h_draft.shape[:-1], self.cfg.num_target_layers, self.cfg.num_experts)

        def export_safetensors(self, slab_dir: str | Path, *, dtype: torch.dtype = torch.float16) -> Path:
            from safetensors.torch import save_file

            sdir = Path(slab_dir)
            sdir.mkdir(parents=True, exist_ok=True)
            self.cfg.save(sdir)
            sd = {k: v.detach().to(dtype).contiguous().cpu() for k, v in self.state_dict().items()}
            out_p = sdir / ZMOE_DRAFT_WEIGHTS_FILENAME
            save_file(sd, str(out_p))
            return out_p


# ============================================================================
# Dual-Backend (`torch` CUDA + `mlx` Apple Metal) Inference Runner
# ============================================================================


def _linear_from_raw(raw: dict[str, np.ndarray], key: str, *, backend: str, device: Any) -> Any:
    w = raw[f"{key}.weight"]
    if backend == "mlx":
        return MLXDenseLinear(w)
    return TorchDenseLinear(w, device=device)


def _norm_from_raw(raw: dict[str, np.ndarray], key: str, eps: float, *, backend: str, device: Any) -> RMSNorm:
    return RMSNorm(raw[f"{key}.weight"], eps=eps, backend=backend, device=device)


class _RuntimeTrunkLayer:
    """Dual-backend (`torch` / `mlx`) Trunk layer with fused SpecMoE `concat([ctx, blk])` KV cache."""

    def __init__(
        self, idx: int, raw: dict[str, np.ndarray], cfg: ZeroMoEDraftConfig, *, backend: str, device: Any
    ) -> None:
        self.idx = idx
        self.cfg = cfg
        self.backend = backend
        self.device = device
        self.n_q = cfg.n_q_heads
        self.n_kv = cfg.n_kv_heads
        self.hd = cfg.head_dim
        self.kv_rep = self.n_q // self.n_kv
        self.max_ctx = cfg.max_ctx
        pfx = f"layers.{idx}"
        self.in_norm = _norm_from_raw(raw, f"{pfx}.in_norm", cfg.rms_norm_eps, backend=backend, device=device)
        self.q_proj = _linear_from_raw(raw, f"{pfx}.q_proj", backend=backend, device=device)
        self.k_proj = _linear_from_raw(raw, f"{pfx}.k_proj", backend=backend, device=device)
        self.v_proj = _linear_from_raw(raw, f"{pfx}.v_proj", backend=backend, device=device)
        self.q_norm = _norm_from_raw(raw, f"{pfx}.q_norm", cfg.rms_norm_eps, backend=backend, device=device)
        self.k_norm = _norm_from_raw(raw, f"{pfx}.k_norm", cfg.rms_norm_eps, backend=backend, device=device)
        self.o_proj = _linear_from_raw(raw, f"{pfx}.o_proj", backend=backend, device=device)
        self.post_norm = _norm_from_raw(raw, f"{pfx}.post_norm", cfg.rms_norm_eps, backend=backend, device=device)
        self.gate_proj = _linear_from_raw(raw, f"{pfx}.gate_proj", backend=backend, device=device)
        self.up_proj = _linear_from_raw(raw, f"{pfx}.up_proj", backend=backend, device=device)
        self.down_proj = _linear_from_raw(raw, f"{pfx}.down_proj", backend=backend, device=device)
        self._k_ctx: Any = None
        self._v_ctx: Any = None

    def reset_state(self) -> None:
        self._k_ctx = None
        self._v_ctx = None

    def _append_kv(self, k_new: Any, v_new: Any) -> None:
        if self._k_ctx is None:
            self._k_ctx, self._v_ctx = k_new, v_new
        elif self.backend == "mlx":
            self._k_ctx = mx.concatenate([self._k_ctx, k_new], axis=0)
            self._v_ctx = mx.concatenate([self._v_ctx, v_new], axis=0)
        else:
            self._k_ctx = torch.cat([self._k_ctx, k_new], dim=0)
            self._v_ctx = torch.cat([self._v_ctx, v_new], dim=0)
        if int(self._k_ctx.shape[0]) > self.max_ctx:
            keep = self.max_ctx
            self._k_ctx = self._k_ctx[-keep:]
            self._v_ctx = self._v_ctx[-keep:]

    def ingest_context(self, ctx_h: Any, cos_c: Any, sin_c: Any) -> None:
        s_len = int(ctx_h.shape[0])
        k = self.k_norm(self.k_proj(ctx_h).reshape(s_len, self.n_kv, self.hd))
        v = self.v_proj(ctx_h).reshape(s_len, self.n_kv, self.hd)
        k = _apply_rope_any(k, cos_c, sin_c, backend=self.backend)
        self._append_kv(k, v)

    def forward_block(
        self, h_blk: Any, cos_b: Any, sin_b: Any, *, ctx_h: Any | None = None, cos_c: Any = None, sin_c: Any = None
    ) -> Any:
        """Fused single-projection `concat([ctx_h, x])` block forward when `ctx_h` is provided."""
        b_len = int(h_blk.shape[0])
        x = self.in_norm(h_blk)
        q = _apply_rope_any(
            self.q_norm(self.q_proj(x).reshape(b_len, self.n_q, self.hd)), cos_b, sin_b, backend=self.backend
        )

        if ctx_h is not None and int(ctx_h.shape[0]) > 0:
            c_len = int(ctx_h.shape[0])
            x_kv = mx.concatenate([ctx_h, x], axis=0) if self.backend == "mlx" else torch.cat([ctx_h, x], dim=0)
            k_both = self.k_norm(self.k_proj(x_kv).reshape(c_len + b_len, self.n_kv, self.hd))
            v_both = self.v_proj(x_kv).reshape(c_len + b_len, self.n_kv, self.hd)
            k_c = _apply_rope_any(k_both[:c_len], cos_c, sin_c, backend=self.backend)
            self._append_kv(k_c, v_both[:c_len])
            k_n = _apply_rope_any(k_both[c_len:], cos_b, sin_b, backend=self.backend)
            v_n = v_both[c_len:]
        else:
            k_n = _apply_rope_any(
                self.k_norm(self.k_proj(x).reshape(b_len, self.n_kv, self.hd)), cos_b, sin_b, backend=self.backend
            )
            v_n = self.v_proj(x).reshape(b_len, self.n_kv, self.hd)

        if self.backend == "mlx":
            k_all = k_n if self._k_ctx is None else mx.concatenate([self._k_ctx, k_n], axis=0)
            v_all = v_n if self._v_ctx is None else mx.concatenate([self._v_ctx, v_n], axis=0)
            q_t = mx.transpose(q, (1, 0, 2))[None, ...]
            k_t = mx.transpose(k_all, (1, 0, 2))[None, ...]
            v_t = mx.transpose(v_all, (1, 0, 2))[None, ...]
            attn = mx.fast.scaled_dot_product_attention(q_t, k_t, v_t, scale=self.hd**-0.5)
            attn_m = mx.transpose(attn[0], (1, 0, 2)).reshape(b_len, self.n_q * self.hd)
            h_blk = h_blk + self.o_proj(attn_m)
            h2 = self.post_norm(h_blk)
            g = self.gate_proj(h2)
            return h_blk + self.down_proj((g * mx.sigmoid(g)) * self.up_proj(h2))

        k_all = k_n if self._k_ctx is None else torch.cat([self._k_ctx, k_n], dim=0)
        v_all = v_n if self._v_ctx is None else torch.cat([self._v_ctx, v_n], dim=0)
        q_t = q.transpose(0, 1).unsqueeze(0)
        k_t = k_all.transpose(0, 1).unsqueeze(0)
        v_t = v_all.transpose(0, 1).unsqueeze(0)
        attn = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False, scale=self.hd**-0.5, enable_gqa=True)
        attn_m = attn.squeeze(0).transpose(0, 1).contiguous().reshape(b_len, self.n_q * self.hd)
        h_blk = h_blk + self.o_proj(attn_m)
        h2 = self.post_norm(h_blk)
        return h_blk + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


class _RuntimeWeaverLayer:
    """Dual-backend causal self-attention + SwiGLU layer operating on `[1..K, weaver_dim]`."""

    def __init__(
        self, idx: int, raw: dict[str, np.ndarray], cfg: ZeroMoEDraftConfig, *, backend: str, device: Any
    ) -> None:
        self.backend = backend
        self.nh = cfg.weaver_heads
        self.hd = cfg.weaver_dim // cfg.weaver_heads
        self.dw = cfg.weaver_dim
        pfx = f"weaver_layers.{idx}"
        self.in_norm = _norm_from_raw(raw, f"{pfx}.in_norm", cfg.rms_norm_eps, backend=backend, device=device)
        self.q_proj = _linear_from_raw(raw, f"{pfx}.q_proj", backend=backend, device=device)
        self.k_proj = _linear_from_raw(raw, f"{pfx}.k_proj", backend=backend, device=device)
        self.v_proj = _linear_from_raw(raw, f"{pfx}.v_proj", backend=backend, device=device)
        self.o_proj = _linear_from_raw(raw, f"{pfx}.o_proj", backend=backend, device=device)
        self.post_norm = _norm_from_raw(raw, f"{pfx}.post_norm", cfg.rms_norm_eps, backend=backend, device=device)
        self.gate_proj = _linear_from_raw(raw, f"{pfx}.gate_proj", backend=backend, device=device)
        self.up_proj = _linear_from_raw(raw, f"{pfx}.up_proj", backend=backend, device=device)
        self.down_proj = _linear_from_raw(raw, f"{pfx}.down_proj", backend=backend, device=device)

    def step(self, u_step: Any, kv_hist: list[tuple[Any, Any]] | None, layer_idx: int) -> Any:
        """Incremental 1-step causal forward (`u_step` `[1, D_w]`)."""
        x = self.in_norm(u_step)
        q = self.q_proj(x).reshape(1, self.nh, self.hd)
        k = self.k_proj(x).reshape(1, self.nh, self.hd)
        v = self.v_proj(x).reshape(1, self.nh, self.hd)
        if kv_hist is not None:
            if len(kv_hist) <= layer_idx:
                kv_hist.append((k, v))
            else:
                pk, pv = kv_hist[layer_idx]
                k = mx.concatenate([pk, k], axis=0) if self.backend == "mlx" else torch.cat([pk, k], dim=0)
                v = mx.concatenate([pv, v], axis=0) if self.backend == "mlx" else torch.cat([pv, v], dim=0)
                kv_hist[layer_idx] = (k, v)
        if self.backend == "mlx":
            attn = mx.fast.scaled_dot_product_attention(
                mx.transpose(q, (1, 0, 2))[None, ...],
                mx.transpose(k, (1, 0, 2))[None, ...],
                mx.transpose(v, (1, 0, 2))[None, ...],
                scale=self.hd**-0.5,
            )
            u_step = u_step + self.o_proj(mx.transpose(attn[0], (1, 0, 2)).reshape(1, self.dw))
            u2 = self.post_norm(u_step)
            g = self.gate_proj(u2)
            return u_step + self.down_proj((g * mx.sigmoid(g)) * self.up_proj(u2))
        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            is_causal=False,
            scale=self.hd**-0.5,
        )
        u_step = u_step + self.o_proj(attn.squeeze(0).transpose(0, 1).contiguous().reshape(1, self.dw))
        u2 = self.post_norm(u_step)
        return u_step + self.down_proj(F.silu(self.gate_proj(u2)) * self.up_proj(u2))


class ZeroMoEDraftRunner:
    """Autonomous MoE-native drafter returning Weaver-refined `[K, B]` candidates + `[L, top_m]` router sketches."""

    def __init__(self, model: Any, slab_dir: str | Path) -> None:
        sdir = Path(slab_dir)
        cfg_p = sdir / ZMOE_DRAFT_CONFIG_FILENAME
        wt_p = sdir / ZMOE_DRAFT_WEIGHTS_FILENAME
        if not (cfg_p.exists() and wt_p.exists()):
            raise FileNotFoundError(f"ZeroMoE-Draft files missing in {sdir}")
        self.cfg = ZeroMoEDraftConfig.load(sdir)
        self.model = model
        self.backend = model.backend
        self.device = getattr(model, "device", None)

        raw: dict[str, np.ndarray] = {}
        try:
            with safe_open(str(wt_p), framework="numpy") as sf:
                for k in sf.keys():
                    raw[k] = np.asarray(sf.get_tensor(k), dtype=np.float32)
        except TypeError:
            # Handle legacy `bfloat16` checkpoints where NumPy lacks native `bfloat16` dtype
            if HAS_TORCH:
                with safe_open(str(wt_p), framework="pt", device="cpu") as sf:
                    for k in sf.keys():
                        raw[k] = sf.get_tensor(k).to(torch.float32).numpy()
            elif HAS_MLX:
                loaded_mx = mx.load(str(wt_p))
                for k, arr in loaded_mx.items():
                    raw[k] = np.asarray(arr.astype(mx.float32), dtype=np.float32)
            else:
                raise

        self.tap_norms: list[RMSNorm] | None = (
            [
                _norm_from_raw(raw, f"tap_norms.{i}", self.cfg.rms_norm_eps, backend=self.backend, device=self.device)
                for i in range(len(self.cfg.target_layer_ids))
            ]
            if self.cfg.per_tap_norm
            else None
        )
        self.ctx_proj = _linear_from_raw(raw, "ctx_proj", backend=self.backend, device=self.device)
        self.ctx_norm = _norm_from_raw(raw, "ctx_norm", self.cfg.rms_norm_eps, backend=self.backend, device=self.device)
        self.in_emb_proj = _linear_from_raw(raw, "in_emb_proj", backend=self.backend, device=self.device)
        self.trunk_norm = _norm_from_raw(
            raw, "trunk_norm", self.cfg.rms_norm_eps, backend=self.backend, device=self.device
        )
        self.out_proj = _linear_from_raw(raw, "out_proj", backend=self.backend, device=self.device)
        self.trunk_out_norm = _norm_from_raw(
            raw, "trunk_out_norm", self.cfg.rms_norm_eps, backend=self.backend, device=self.device
        )
        self.layers = [
            _RuntimeTrunkLayer(i, raw, self.cfg, backend=self.backend, device=self.device)
            for i in range(self.cfg.n_layers)
        ]

        self.weaver_h_in = _linear_from_raw(raw, "weaver_h_in", backend=self.backend, device=self.device)
        self.weaver_prev_emb = _linear_from_raw(raw, "weaver_prev_emb", backend=self.backend, device=self.device)
        self.weaver_layers = [
            _RuntimeWeaverLayer(i, raw, self.cfg, backend=self.backend, device=self.device)
            for i in range(self.cfg.weaver_layers)
        ]
        self.weaver_out_norm = _norm_from_raw(
            raw, "weaver_out_norm", self.cfg.rms_norm_eps, backend=self.backend, device=self.device
        )
        self.weaver_cand_proj = _linear_from_raw(raw, "weaver_cand_proj", backend=self.backend, device=self.device)

        self.router_in_norm = _norm_from_raw(
            raw, "router_in_norm", self.cfg.rms_norm_eps, backend=self.backend, device=self.device
        )
        self.router_tok_proj = _linear_from_raw(raw, "router_tok_proj", backend=self.backend, device=self.device)
        self.router_down = _linear_from_raw(raw, "router_down", backend=self.backend, device=self.device)
        self.router_up = _linear_from_raw(raw, "router_up", backend=self.backend, device=self.device)

        has_gdn_keys = (
            "gdn_q_probe" in raw
            and "gdn_in_norm.weight" in raw
            and "gdn_down.weight" in raw
            and "gdn_out_proj.weight" in raw
        )
        valid_gdn_layers = (
            bool(self.cfg.use_gdn_state_reader)
            and len(self.cfg.gdn_layer_ids) > 0
            and max(self.cfg.gdn_layer_ids) < len(model.blocks)
            and all(hasattr(model.blocks[lid].mixer, "_state") for lid in self.cfg.gdn_layer_ids)
        )
        self._has_gdn_reader = bool(valid_gdn_layers and has_gdn_keys)
        if self._has_gdn_reader:
            if self.backend == "mlx":
                self.gdn_q_probe: Any = mx.array(raw["gdn_q_probe"].astype(np.float32))
            else:
                self.gdn_q_probe = torch.as_tensor(raw["gdn_q_probe"], device=self.device, dtype=torch.float32)
            self.gdn_in_norm: RMSNorm | None = _norm_from_raw(
                raw, "gdn_in_norm", self.cfg.rms_norm_eps, backend=self.backend, device=self.device
            )
            self.gdn_down = _linear_from_raw(raw, "gdn_down", backend=self.backend, device=self.device)
            self.gdn_out_proj = _linear_from_raw(raw, "gdn_out_proj", backend=self.backend, device=self.device)
        else:
            self.gdn_q_probe = None
            self.gdn_in_norm = None
            self.gdn_down = None
            self.gdn_out_proj = None

        if self.backend == "mlx":
            self.slot_emb = mx.array(raw["slot_emb.weight"].astype(np.float16))
            self.weaver_pos_emb = mx.array(raw["weaver_pos_emb.weight"].astype(np.float16))
        else:
            dt = getattr(model, "_torch_dtype", torch.bfloat16)
            self.slot_emb = torch.as_tensor(raw["slot_emb.weight"], device=self.device, dtype=dt)
            self.weaver_pos_emb = torch.as_tensor(raw["weaver_pos_emb.weight"], device=self.device, dtype=dt)

        self.fr_head = FRVocabHead(model, max_subset_vocab=self.cfg.fr_vocab_size)
        self._ctx_pos = 0
        self.last_node_sketches: dict[int, np.ndarray] = {}

    @classmethod
    def try_load(cls, model: Any, slab_dir: str | Path) -> ZeroMoEDraftRunner | None:
        sdir = Path(slab_dir)
        if not ((sdir / ZMOE_DRAFT_CONFIG_FILENAME).exists() and (sdir / ZMOE_DRAFT_WEIGHTS_FILENAME).exists()):
            return None
        runner = cls(model, sdir)
        if len(runner.cfg.target_layer_ids) == 0 or max(runner.cfg.target_layer_ids) >= len(model.blocks):
            return None
        return runner

    def reset_state(self) -> None:
        self._ctx_pos = 0
        self.last_node_sketches = {}
        for layer in self.layers:
            layer.reset_state()

    def prepare_prompt(self, prompt_tokens: list[int]) -> None:
        self.fr_head.refresh_with_prompt(prompt_tokens)

    def export_state(self) -> Any:
        is_cuda = self.backend == "torch" and str(self.device).startswith("cuda")
        kv = []
        for layer in self.layers:
            if layer._k_ctx is None:
                kv.append((None, None))
            elif self.backend == "mlx":
                kv.append((layer._k_ctx * 1, layer._v_ctx * 1))
            elif is_cuda:
                kv.append((layer._k_ctx.detach().to("cpu").clone(), layer._v_ctx.detach().to("cpu").clone()))
            else:
                kv.append((layer._k_ctx.clone(), layer._v_ctx.clone()))
        return (int(self._ctx_pos), kv)

    def import_state(self, state: Any) -> None:
        if state is None:
            self.reset_state()
            return
        ctx_pos, kv = state
        self._ctx_pos = int(ctx_pos)
        for layer, (k_s, v_s) in zip(self.layers, kv, strict=True):
            if k_s is None:
                layer._k_ctx, layer._v_ctx = None, None
            elif self.backend == "mlx":
                layer._k_ctx, layer._v_ctx = k_s, v_s
            else:
                layer._k_ctx = k_s.to(self.device).clone()
                layer._v_ctx = v_s.to(self.device).clone()

    def _rope(self, start_pos: int, seq_len: int) -> tuple[Any, Any]:
        c_np, s_np = _rope_cos_sin_np(start_pos, seq_len, self.cfg.head_dim, self.cfg.rope_theta)
        if self.backend == "mlx":
            return mx.array(c_np), mx.array(s_np)
        return torch.as_tensor(c_np, device=self.device), torch.as_tensor(s_np, device=self.device)

    def _project_captured(self, captured_layers: list[Any], n_valid: int | None = None) -> Any:
        n_v = int(captured_layers[0].shape[0]) if n_valid is None else int(n_valid)
        if self.tap_norms is not None:
            flat = [tn(t[:n_v].reshape(n_v, -1)) for tn, t in zip(self.tap_norms, captured_layers, strict=True)]
        else:
            flat = [t[:n_v].reshape(n_v, -1) for t in captured_layers]
        cat = mx.concatenate(flat, axis=-1) if self.backend == "mlx" else torch.cat(flat, dim=-1)
        return self.ctx_norm(self.ctx_proj(cat))

    def ingest_target_features(self, captured_layers: list[Any], *, n_valid: int | None = None) -> None:
        if not captured_layers:
            return
        ctx_h = self._project_captured(captured_layers, n_valid=n_valid)
        s_len = int(ctx_h.shape[0])
        if s_len <= 0:
            return
        cos_c, sin_c = self._rope(self._ctx_pos, s_len)
        for layer in self.layers:
            layer.ingest_context(ctx_h, cos_c, sin_c)
        self._ctx_pos += s_len

    def _compute_live_gdn_summary(self) -> Any:
        """Read committed GDN states `S @ q_probe -> low_rank -> d_model` (`0` extra bytes during verify)."""
        assert (
            self._has_gdn_reader
            and self.gdn_q_probe is not None
            and self.gdn_in_norm is not None
            and self.gdn_down is not None
            and self.gdn_out_proj is not None
        )
        states = [self.model.blocks[lid].mixer._state for lid in self.cfg.gdn_layer_ids]
        if self.backend == "mlx":
            st = mx.stack(states, axis=0).astype(mx.float32)
            probed = mx.matmul(st, self.gdn_q_probe[..., None]).squeeze(-1)
            flat = probed.reshape(1, -1).astype(mx.float16)
            g = self.gdn_down(self.gdn_in_norm(flat))
            return self.gdn_out_proj(g * mx.sigmoid(g))
        st_th = torch.stack(states, dim=0).to(torch.float32)
        probed_th = torch.matmul(st_th, self.gdn_q_probe.unsqueeze(-1)).squeeze(-1)
        flat_th = probed_th.reshape(1, -1).to(self.slot_emb.dtype)
        return self.gdn_out_proj(F.silu(self.gdn_down(self.gdn_in_norm(flat_th))))

    def draft_block_topk(
        self,
        anchor_token: int,
        *,
        max_k: int | None = None,
        top_b: int = 4,
        sketch_top_m: int = 12,
        pending_ctx_h: Any | None = None,
    ) -> tuple[list[list[int]], list[list[float]]]:
        """Run Parallel Trunk + Causal MicroWeaver + AllLayerRouterSketch, populating `last_node_sketches`."""
        b_sz = self.cfg.block_size
        k_want = min(b_sz - 1, int(max_k)) if max_k is not None else (b_sz - 1)
        if k_want <= 0:
            self.last_node_sketches = {}
            return [], []
        b_use = max(1, int(top_b))

        cos_c = sin_c = None
        if pending_ctx_h is not None and int(pending_ctx_h.shape[0]) > 0:
            c_len = int(pending_ctx_h.shape[0])
            cos_c, sin_c = self._rope(self._ctx_pos, c_len)
            self._ctx_pos += c_len

        anchor_emb = self.model.lookup_token_embeddings([int(anchor_token)])  # [1, H_emb]
        if self.backend == "mlx":
            s0 = self.slot_emb[0:1] + self.in_emb_proj(anchor_emb)
            h_blk: Any = mx.concatenate([s0, self.slot_emb[1 : k_want + 1]], axis=0)
        else:
            h_blk = self.slot_emb[: k_want + 1].clone()
            h_blk[0:1] = h_blk[0:1] + self.in_emb_proj(anchor_emb)
        if self._has_gdn_reader:
            h_blk = h_blk + self._compute_live_gdn_summary()

        cos_b, sin_b = self._rope(self._ctx_pos, k_want + 1)
        for layer in self.layers:
            h_blk = layer.forward_block(h_blk, cos_b, sin_b, ctx_h=pending_ctx_h, cos_c=cos_c, sin_c=sin_c)

        h_draft = h_blk[1 : k_want + 1]  # [K, d_model]
        z_vocab = self.trunk_out_norm(self.out_proj(self.trunk_norm(h_draft)))
        logits = self.model.project_logits(z_vocab, subset_wt=self.fr_head._subset_wt, already_normed=True)
        id_lut = self.fr_head._active_ids_np
        v_sub = int(logits.shape[-1])
        c_use = min(self.cfg.top_c, v_sub)
        b_eff = min(b_use, c_use)

        if self.backend == "mlx":
            lf = logits.astype(mx.float32)
            lse = mx.logsumexp(lf, axis=-1, keepdims=True)
            lp_all = lf - lse
            mx.eval(lp_all)
            lp_np = np.asarray(lp_all, dtype=np.float32)
            part = np.argpartition(-lp_np, c_use - 1, axis=-1)[:, :c_use]
            r_idx = np.arange(k_want)[:, None]
            ord_c = np.argsort(-lp_np[r_idx, part], axis=-1)
            sub_c_np = part[r_idx, ord_c]  # [K, C]
            trunk_lp_c_np = lp_np[r_idx, sub_c_np]
            cand_tok_np = id_lut[sub_c_np]  # [K, C]
            flat_c_ids = cand_tok_np.reshape(-1).tolist()
            cand_embs = self.model.lookup_token_embeddings(flat_c_ids).reshape(k_want, c_use, -1)
            c_proj_all = self.weaver_cand_proj(cand_embs).reshape(k_want, c_use, self.cfg.weaver_dim)
            h_in_all = self.weaver_h_in(h_draft)

            kv_hist: list[tuple[Any, Any]] = []
            prev_emb = anchor_emb
            toks_2d: list[list[int]] = []
            probs_2d: list[list[float]] = []
            w_steps: list[Any] = []
            chosen_pairs: list[tuple[int, int]] = []
            seen_tok: set[int] = set()
            scale_w = self.cfg.weaver_dim**-0.5

            for pos in range(k_want):
                u_step = h_in_all[pos : pos + 1] + self.weaver_prev_emb(prev_emb) + self.weaver_pos_emb[pos : pos + 1]
                for li, wl in enumerate(self.weaver_layers):
                    u_step = wl.step(u_step, kv_hist, li)
                w_steps.append(u_step)
                w_n = self.weaver_out_norm(u_step).astype(mx.float32)  # [1, D_w]
                delta = mx.matmul(c_proj_all[pos].astype(mx.float32), mx.transpose(w_n))[:, 0] * scale_w
                mx.eval(delta)
                comb = trunk_lp_c_np[pos] + np.asarray(delta, dtype=np.float32)
                comb_p = np.exp(comb - np.max(comb))
                # Preserve global vocabulary probability scale using trunk mass over top-C
                trunk_mass = float(np.clip(np.sum(np.exp(trunk_lp_c_np[pos])), 1e-6, 1.0))
                probs_c = (comb_p / np.sum(comb_p)) * trunk_mass
                top_ord = np.argsort(-probs_c)[:b_eff]
                row_t = [int(cand_tok_np[pos, j]) for j in top_ord]
                row_p = [float(probs_c[j]) for j in top_ord]
                toks_2d.append(row_t)
                probs_2d.append(row_p)
                for tid in row_t:
                    if tid not in seen_tok:
                        seen_tok.add(tid)
                        chosen_pairs.append((pos, tid))
                prev_emb = self.model.lookup_token_embeddings([row_t[0]])

            self.last_node_sketches = self._compute_sketches_mlx(h_draft, w_steps, chosen_pairs, sketch_top_m)
            return toks_2d, probs_2d

        # PyTorch / CUDA fast path
        lf = logits.to(torch.float32)
        lp_all = F.log_softmax(lf, dim=-1)
        trunk_lp_c, sub_c = torch.topk(lp_all, k=c_use, dim=-1)  # [K, C]
        id_lut_th = torch.as_tensor(id_lut, device=self.device, dtype=torch.int64)
        cand_tok_th = id_lut_th[sub_c]  # [K, C]
        cand_embs = self.model.lookup_token_embeddings(cand_tok_th.reshape(-1).tolist()).reshape(k_want, c_use, -1)
        c_proj_all = self.weaver_cand_proj(cand_embs).reshape(k_want, c_use, self.cfg.weaver_dim)
        h_in_all = self.weaver_h_in(h_draft)

        kv_hist_th: list[tuple[Any, Any]] = []
        prev_emb = anchor_emb
        toks_2d = []
        probs_2d = []
        w_steps_th: list[torch.Tensor] = []
        chosen_pairs = []
        seen_tok = set()
        scale_w = self.cfg.weaver_dim**-0.5

        for pos in range(k_want):
            u_step = h_in_all[pos : pos + 1] + self.weaver_prev_emb(prev_emb) + self.weaver_pos_emb[pos : pos + 1]
            for li, wl in enumerate(self.weaver_layers):
                u_step = wl.step(u_step, kv_hist_th, li)
            w_steps_th.append(u_step)
            w_n = self.weaver_out_norm(u_step).to(torch.float32)  # [1, D_w]
            delta = torch.mv(c_proj_all[pos].to(torch.float32), w_n[0]) * scale_w
            comb_lp = F.log_softmax(trunk_lp_c[pos] + delta, dim=-1)
            trunk_mass = torch.clamp(torch.exp(trunk_lp_c[pos]).sum(), min=1e-6, max=1.0)
            probs_c = torch.exp(comb_lp) * trunk_mass
            top_p, top_j = torch.topk(probs_c, k=b_eff, dim=-1)
            row_t = cand_tok_th[pos, top_j].detach().cpu().tolist()
            row_p = top_p.detach().cpu().tolist()
            toks_2d.append([int(t) for t in row_t])
            probs_2d.append([float(p) for p in row_p])
            for tid in toks_2d[-1]:
                if tid not in seen_tok:
                    seen_tok.add(tid)
                    chosen_pairs.append((pos, tid))
            # Index directly into `cand_embs[pos, top_j[0]]` — 0 extra embedding kernel launches!
            prev_emb = cand_embs[pos, top_j[0] : top_j[0] + 1]

        self.last_node_sketches = self._compute_sketches_torch(h_draft, w_steps_th, chosen_pairs, sketch_top_m)
        return toks_2d, probs_2d

    def _compute_sketches_torch(
        self,
        h_draft: Any,
        w_steps: list[Any],
        pairs: list[tuple[int, int]],
        sketch_top_m: int,
    ) -> dict[int, np.ndarray]:
        if not pairs:
            return {}
        m_top = min(max(1, int(sketch_top_m)), self.cfg.num_experts)
        pos_idx = torch.tensor([p for p, _ in pairs], device=self.device, dtype=torch.int64)
        tok_ids = [t for _, t in pairs]
        h_sel = h_draft.index_select(0, pos_idx)
        w_cat = torch.cat(w_steps, dim=0).index_select(0, pos_idx)
        t_emb = self.model.lookup_token_embeddings(tok_ids)
        cat = self.router_in_norm(torch.cat([h_sel, w_cat + self.router_tok_proj(t_emb)], dim=-1))
        r = F.silu(self.router_down(cat))
        logits = self.router_up(r).reshape(len(pairs), self.cfg.num_target_layers, self.cfg.num_experts)
        top_e = torch.topk(logits, k=m_top, dim=-1).indices.to(torch.int16).detach().cpu().numpy()
        return {int(tid): top_e[i] for i, (_, tid) in enumerate(pairs)}

    def _compute_sketches_mlx(
        self,
        h_draft: Any,
        w_steps: list[Any],
        pairs: list[tuple[int, int]],
        sketch_top_m: int,
    ) -> dict[int, np.ndarray]:
        if not pairs:
            return {}
        m_top = min(max(1, int(sketch_top_m)), self.cfg.num_experts)
        pos_mx = mx.array([p for p, _ in pairs], dtype=mx.int32)
        tok_ids = [t for _, t in pairs]
        h_sel = h_draft[pos_mx]
        w_cat = mx.concatenate(w_steps, axis=0)[pos_mx]
        t_emb = self.model.lookup_token_embeddings(tok_ids)
        cat = self.router_in_norm(mx.concatenate([h_sel, w_cat + self.router_tok_proj(t_emb)], axis=-1))
        rg = self.router_down(cat)
        r = rg * mx.sigmoid(rg)
        logits = self.router_up(r).reshape(len(pairs), self.cfg.num_target_layers, self.cfg.num_experts)
        mx.eval(logits)
        l_np = np.asarray(logits.astype(mx.float32), dtype=np.float32)
        if m_top == self.cfg.num_experts:
            top_e = np.argsort(-l_np, axis=-1).astype(np.int16)
        else:
            top_e = np.argpartition(-l_np, m_top - 1, axis=-1)[..., :m_top].astype(np.int16)
        return {int(tid): top_e[i] for i, (_, tid) in enumerate(pairs)}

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
        """Fused SpecMoE single-KV `ingest + draft_block_topk`."""
        eff_n = len(path_indices) if path_indices is not None else int(n_valid)
        pending_ctx = None
        if captured_layers and eff_n > 0:
            if path_indices is not None and path_indices != list(range(eff_n)):
                if self.backend == "mlx":
                    idx_m = mx.array(path_indices, dtype=mx.int32)
                    sel_caps = [t[idx_m] for t in captured_layers]
                else:
                    idx_t = torch.tensor(path_indices, device=captured_layers[0].device, dtype=torch.int64)
                    sel_caps = [t.index_select(0, idx_t) for t in captured_layers]
                pending_ctx = self._project_captured(sel_caps, n_valid=eff_n)
            else:
                pending_ctx = self._project_captured(captured_layers, n_valid=eff_n)
        return self.draft_block_topk(anchor_token, max_k=max_k, top_b=top_b, pending_ctx_h=pending_ctx)

    def step_and_draft(
        self,
        captured_layers: list[Any],
        n_valid: int,
        anchor_token: int,
        *,
        max_k: int | None = None,
    ) -> tuple[list[int], list[float]]:
        t2, p2 = self.step_and_draft_topk(captured_layers, n_valid, anchor_token, max_k=max_k, top_b=1)
        return [r[0] for r in t2], [r[0] for r in p2]

    def draft_block(self, anchor_token: int, *, max_k: int | None = None) -> tuple[list[int], list[float]]:
        t2, p2 = self.draft_block_topk(anchor_token, max_k=max_k, top_b=1)
        return [r[0] for r in t2], [r[0] for r in p2]
