"""Preemption-Proof Online H100 Distillation Trainer for Standalone `ZeroMoE-Draft`.

Trains all three co-designed components simultaneously against a frozen `.zmoe` teacher in HBM:
1. **4-Layer Parallel Block-Diffusion Trunk** (`exponentially-weighted marginal KL`, `gamma=0.88`).
2. **2-Layer Causal `MicroWeaver`** (`top-128 candidate conditional KL` + `25% scheduled sampling`).
3. **Rank-192 `AllLayerRouterSketch`** (`all-layer top-k multi-hot cross-entropy / KL` + `Recall@16`).

Built for 8-10 hour Colab H100 survival:
- Zero disk feature dumps (`3.35 TB/s` in-HBM teacher tap -> student backward -> discard).
- Atomic local checkpointing (`ckpt_tmp -> ckpt_latest`) + async Hugging Face Hub upload every 15 min.
- Live 30-min `MoESpecEngine` evaluation gate measuring true `mean_tokens_per_verify` & `100%` greedy parity
  across Python/Rust/Triton code, agentic `<tool_call>` turns, and Russian + English prose.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from zeromoe.kernels import HAS_TORCH
from zeromoe.models.registry import HybridMoEModel
from zeromoe.serve.tokenizer_jinja import SlabTokenizer
from zeromoe.speculate.engine import MoESpecEngine
from zeromoe.speculate.mtp_dflash import FRVocabHead
from zeromoe.speculate.zmoe_draft import (
    ZMOE_DRAFT_CONFIG_FILENAME,
    ZMOE_DRAFT_WEIGHTS_FILENAME,
    ZeroMoEDraftConfig,
    ZeroMoEDraftTorchModel,
)

if HAS_TORCH:
    import torch
    import torch.nn.functional as F


EVAL_PROMPTS_CODE_RU_AGENT: tuple[dict[str, Any], ...] = (
    {
        "domain": "code",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a clean Python `TieredExpertLRU` class with `get`, `put`, and `hit_rate` "
                    "methods and full type hints."
                ),
            }
        ],
    },
    {
        "domain": "code",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Implement an asynchronous token bucket rate limiter in Python `asyncio` "
                    "with unit doctests."
                ),
            }
        ],
    },
    {
        "domain": "code",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a Triton GPU kernel `_rmsnorm_fwd_kernel` and its PyTorch wrapper "
                    "`triton_rmsnorm(x, weight, eps=1e-6)`."
                ),
            }
        ],
    },
    {
        "domain": "code",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Implement Dijkstra shortest path in Rust using `BinaryHeap` and adjacency lists, "
                    "handling unreachable nodes."
                ),
            }
        ],
    },
    {
        "domain": "agent_tool",
        "messages": [{"role": "user", "content": "Run `pytest -q tests/` using the bash tool and check for failures."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Execute a shell command",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            }
        ],
    },
    {
        "domain": "agent_tool",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Create `src/ring_buffer.py` implementing a fixed-size `RingBuffer` class "
                    "using the `write` tool."
                ),
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "write",
                    "description": "Write content to a file path",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filePath": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["filePath", "content"],
                    },
                },
            }
        ],
    },
    {
        "domain": "prose_ru",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Объясни подробно и по делу, почему наивное спекулятивное декодирование "
                    "замедляет разреженные MoE-модели при оффлоаде в RAM и на SSD."
                ),
            }
        ],
    },
    {
        "domain": "prose_ru",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Сравни архитектурные компромиссы между Gated DeltaNet и стандартным "
                    "Grouped-Query Attention на длинных контекстах в 32k токенов."
                ),
            }
        ],
    },
    {
        "domain": "prose_en",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explain how PCIe Unified Virtual Addressing (UVA) differs from explicit "
                    "double-buffered DMA prefetching during low-batch LLM decoding."
                ),
            }
        ],
    },
)


@dataclass
class DraftLossMetrics:
    total_loss: float
    trunk_kl: float
    weaver_kl: float
    router_ce: float
    trunk_top1_acc: float
    weaver_top1_acc: float
    router_recall_at_16: float
    trunk_ce: float = 0.0
    trunk_pos_acc1: tuple[float, ...] = ()


def materialize_full_lm_head(
    teacher: HybridMoEModel,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Materialize the teacher's full `[H_emb, V_full]` LM head weight tensor (`~1.0 GiB` BF16 for Qwen4 248k)."""
    return materialize_fr_weight_tensor(teacher.lm_head_wt, dtype=dtype, device=device)


def materialize_fr_weight_tensor(
    fr_subset_wt: Any,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Materialize `FRVocabHead._subset_wt` (raw Tensor or INT4/FP16 `TorchDenseLinear`) as `[H_emb, V_sub]` Tensor.

    Guarantees full PyTorch autograd backward through `z_vocab @ W_fr` on CUDA H100 (where `TorchDenseLinear`
    otherwise dispatches to forward-only `triton_int4_g64_matmul`).
    """
    if isinstance(fr_subset_wt, torch.Tensor):
        return fr_subset_wt.detach().to(device=device, dtype=dtype)
    if getattr(fr_subset_wt, "wt", None) is not None:
        return fr_subset_wt.wt.detach().to(device=device, dtype=dtype)
    if getattr(fr_subset_wt, "is_quant", False):
        qw = fr_subset_wt.qw.detach()  # [V_sub, H // 8] int32
        sc = fr_subset_wt.scales.detach().to(torch.float32)  # [V_sub, H // 64]
        zr = fr_subset_wt.biases.detach().to(torch.float32)  # [V_sub, H // 64]
        v_sub = int(qw.shape[0])
        h_dim = int(qw.shape[1]) * 8
        shifts = torch.arange(0, 32, 4, device=qw.device, dtype=torch.int32)
        nibbles = ((qw.unsqueeze(-1) >> shifts) & 0xF).reshape(v_sub, h_dim // 64, 64).to(torch.float32)
        w_vh = (zr.unsqueeze(-1) + sc.unsqueeze(-1) * nibbles).reshape(v_sub, h_dim)
        return w_vh.transpose(0, 1).contiguous().to(device=device, dtype=dtype)
    raise TypeError(f"Unsupported fr_subset_wt type: {type(fr_subset_wt)!r}")


def _project_fr_logits(hidden_nd: torch.Tensor, fr_subset_wt: Any) -> torch.Tensor:
    """Project `[..., H_emb]` through `[H_emb, V_sub]` weight tensor (with full autograd support)."""
    if not isinstance(fr_subset_wt, torch.Tensor):
        fr_subset_wt = materialize_fr_weight_tensor(
            fr_subset_wt, dtype=hidden_nd.dtype, device=hidden_nd.device
        )
    orig_shape = hidden_nd.shape[:-1]
    flat = hidden_nd.reshape(-1, hidden_nd.shape[-1])
    out = torch.matmul(flat.to(fr_subset_wt.dtype), fr_subset_wt)
    return out.reshape(*orig_shape, -1).to(torch.float32)


def compute_zeromoe_draft_step_loss(
    draft_model: ZeroMoEDraftTorchModel,
    *,
    tapped_ctx: torch.Tensor,
    seq_token_embs: torch.Tensor,
    teacher_normed_h: torch.Tensor,
    router_topk: torch.Tensor,
    fr_subset_wt: Any,
    anchor_Indices: torch.Tensor,
    gdn_anchor_states: torch.Tensor | None = None,
    gamma_decay: float = 0.88,
    weaver_weight: float = 0.70,
    router_weight: float = 0.40,
    sched_sample_prob: float = 0.25,
) -> tuple[torch.Tensor, DraftLossMetrics]:
    """Compute exact joint 3-head distillation loss on `[B, N_anc]` block-diffusion windows.

    Index alignment invariant (for anchor token at index `P` in `1 .. T - 1 - K`, `last_ctx = P - 1`):
    - Visible KV context: `0 .. P - 1` (`anchor_positions = P - 1`).
    - Slot `0` receives `emb(x_P)` at RoPE position `P`.
    - Draft slot `k` (`k in 1..K`, offset `j = k - 1`) predicts token `x_{P + k}` at RoPE position `P + k`:
      - Teacher logits for `x_{P + k}` come from `teacher_normed_h[:, P + j] @ fr_subset_wt`.
      - Weaver previous token embedding is `emb(x_{P + j})` (or scheduled-sampled trunk prediction for `j >= 1`).
      - Target active MoE experts when verifying `x_{P + k}` come from `router_topk[:, P + j + 1]`.
    """
    cfg = draft_model.cfg
    param_dtype = next(draft_model.parameters()).dtype
    tapped_ctx = tapped_ctx.to(param_dtype)
    seq_token_embs = seq_token_embs.to(param_dtype)
    bsz, _t_len, _ = tapped_ctx.shape
    k_draft = cfg.block_size - 1
    n_anc = anchor_Indices.shape[1]
    device = tapped_ctx.device

    # `anchor_Indices` holds `P` in `1 .. T - 1 - k_draft`; `last_ctx = P - 1`
    p_idx = anchor_Indices  # [B, N_anc]
    last_ctx = p_idx - 1  # [B, N_anc]

    b_arange = torch.arange(bsz, device=device, dtype=torch.int64)[:, None]
    anchor_embs = seq_token_embs[b_arange, p_idx]  # [B, N_anc, H_emb]

    h_draft, z_vocab = draft_model.forward_trunk_blocks(
        tapped_ctx, anchor_embs, last_ctx, gdn_anchor_states=gdn_anchor_states
    )
    # `z_vocab`: [B, N_anc, K, H_emb]

    j_offs = torch.arange(k_draft, device=device, dtype=torch.int64).view(1, 1, k_draft)
    logit_pos = p_idx.unsqueeze(-1) + j_offs  # [B, N_anc, K] -> P + 0 .. P + K - 1
    tok_pos = logit_pos + 1  # [B, N_anc, K] -> P + 1 .. P + K

    b_3d = torch.arange(bsz, device=device, dtype=torch.int64).view(bsz, 1, 1)
    t_h_sel = teacher_normed_h[b_3d, logit_pos]  # [B, N_anc, K, H_emb]

    with torch.no_grad():
        t_logprobs = F.log_softmax(_project_fr_logits(t_h_sel, fr_subset_wt), dim=-1)  # [B, N_anc, K, V_sub]
        t_top1 = t_logprobs.argmax(dim=-1)  # [B, N_anc, K]

    s_logits = _project_fr_logits(z_vocab, fr_subset_wt)  # [B, N_anc, K, V_sub]
    with torch.no_grad():
        s_top1 = s_logits.argmax(dim=-1)
        trunk_acc1 = float((s_top1[:, :, 0] == t_top1[:, :, 0]).to(torch.float32).mean().item())
    s_logprobs = F.log_softmax(s_logits, dim=-1)
    del s_logits

    # 1. Exponentially position-weighted Parallel Trunk KL (`log_target=True` avoids extra 2.5 GiB `t_probs` copy)
    pos_w = torch.tensor([gamma_decay**j for j in range(k_draft)], device=device, dtype=torch.float32)
    pos_w = pos_w / pos_w.sum()
    kl_per_pos = F.kl_div(s_logprobs, t_logprobs, reduction="none", log_target=True).sum(dim=-1)  # [B, N_anc, K]
    trunk_kl = (kl_per_pos.mean(dim=(0, 1)) * pos_w).sum()
    del kl_per_pos

    # 2. Top-C Candidate Subspace MicroWeaver Conditional KL
    v_sub = s_logprobs.shape[-1]
    c_use = min(cfg.top_c, v_sub)
    trunk_lp_c, sub_c = torch.topk(s_logprobs, k=c_use, dim=-1)  # [B, N_anc, K, C]
    del s_logprobs

    with torch.no_grad():
        t_lp_c = torch.gather(t_logprobs, dim=-1, index=sub_c)
        t_p_c = F.softmax(t_lp_c, dim=-1)  # Conditional teacher distribution restricted to top-C candidates
        t_c_top1 = t_p_c.argmax(dim=-1)
        del t_lp_c
    del t_logprobs

    cand_embs = draft_model._train_sub_emb_table.to(param_dtype)[sub_c]  # [B, N_anc, K, C, H_emb]

    gt_prev_embs = seq_token_embs[b_3d, logit_pos]  # [B, N_anc, K, H_emb] (`[x_P, x_{P+1}, ..., x_{P+K-1}]`)
    if sched_sample_prob > 0.0 and k_draft > 1:
        pred_curr_embs = cand_embs[:, :, :-1, 0, :].detach()  # top-1 trunk candidate embedding at step j-1
        ss_mask = torch.rand((bsz, n_anc, k_draft - 1, 1), device=device) < sched_sample_prob
        mixed_tail = torch.where(ss_mask, pred_curr_embs, gt_prev_embs[:, :, 1:, :])
        prev_embs = torch.cat([gt_prev_embs[:, :, :1, :], mixed_tail], dim=2)
    else:
        prev_embs = gt_prev_embs

    n_flat = bsz * n_anc
    weaver_lp, w_hid = draft_model.forward_weaver(
        h_draft.reshape(n_flat, k_draft, cfg.d_model),
        prev_embs.reshape(n_flat, k_draft, cfg.target_emb_dim),
        cand_embs.reshape(n_flat, k_draft, c_use, cfg.target_emb_dim),
        trunk_lp_c.reshape(n_flat, k_draft, c_use),
    )
    del cand_embs
    weaver_lp = weaver_lp.view(bsz, n_anc, k_draft, c_use)

    weaver_kl_pos = F.kl_div(weaver_lp, t_p_c, reduction="none").sum(dim=-1)
    weaver_kl = (weaver_kl_pos.mean(dim=(0, 1)) * pos_w).sum()

    with torch.no_grad():
        w_top1 = weaver_lp.argmax(dim=-1)
        weaver_acc1 = float((w_top1[:, :, 0] == t_c_top1[:, :, 0]).to(torch.float32).mean().item())

    # 3. AllLayerRouterSketch Loss across ALL `L` MoE layers (`router_topk` at verified token `P + k`)
    gt_fut_embs = seq_token_embs[b_3d, tok_pos]  # [B, N_anc, K, H_emb]
    r_logits = draft_model.forward_router_sketch(
        h_draft,
        w_hid.view(bsz, n_anc, k_draft, cfg.weaver_dim),
        gt_fut_embs,
    ).to(torch.float32)  # [B, N_anc, K, L, E]
    r_logprobs = F.log_softmax(r_logits, dim=-1)

    target_eids = router_topk[b_3d, tok_pos].clamp(0, cfg.num_experts - 1)  # [B, N_anc, K, L, top_k]
    gathered_rlp = torch.gather(r_logprobs, dim=-1, index=target_eids)  # [B, N_anc, K, L, top_k]
    router_ce = -gathered_rlp.mean()

    with torch.no_grad():
        m_rec = min(16, cfg.num_experts)
        pred_topm = r_logits.topk(k=m_rec, dim=-1).indices  # [..., L, m_rec]
        # Vectorized set-intersection recall@16: fraction of true top_k experts present in predicted top_16
        hits = (target_eids.unsqueeze(-1) == pred_topm.unsqueeze(-2)).any(dim=-1).to(torch.float32)
        recall_16 = float(hits.mean().item())

    total_loss = trunk_kl + float(weaver_weight) * weaver_kl + float(router_weight) * router_ce
    metrics = DraftLossMetrics(
        total_loss=float(total_loss.detach().item()),
        trunk_kl=float(trunk_kl.detach().item()),
        weaver_kl=float(weaver_kl.detach().item()),
        router_ce=float(router_ce.detach().item()),
        trunk_top1_acc=trunk_acc1,
        weaver_top1_acc=weaver_acc1,
        router_recall_at_16=recall_16,
    )
    return total_loss, metrics


def build_soft_mtp_ste_embeddings(
    z_vocab: torch.Tensor,
    top_ids: torch.Tensor,
    full_lm_head_wt: torch.Tensor,
    emb_table: torch.Tensor,
    *,
    inv_temp: float = 2.0,
) -> torch.Tensor:
    """Straight-through `Soft-MTP` top-`M` soft embedding (`arXiv:2610.38331`):

    `e_ste = e_hard + (e_soft_topm - e_soft_topm.detach())`
    Matches discrete greedy `e_hard` identically in forward while propagating step `k+1` gradients
    back into step `k` `z_vocab` without materializing `248k`-vocabulary logits.
    """
    m_ste = min(64, int(top_ids.shape[-1]))
    sub_ids = top_ids[..., :m_ste]
    w_sub = full_lm_head_wt.t()[sub_ids].to(torch.float32)  # [..., M_ste, H_emb]
    e_sub = emb_table[sub_ids]  # [..., M_ste, H_emb]
    lg_sub = torch.einsum("...h,...mh->...m", z_vocab.to(torch.float32), w_sub) * float(inv_temp)
    p_soft = F.softmax(lg_sub, dim=-1).to(e_sub.dtype)
    e_soft = torch.einsum("...m,...md->...d", p_soft, e_sub)
    e_hard = e_sub[..., 0, :].detach()
    return e_hard + (e_soft - e_soft.detach())


def compute_zeromoe_draft_v2_step_loss(
    draft_model: ZeroMoEDraftTorchModel,
    *,
    tapped_ctx: torch.Tensor,
    seq_token_embs: torch.Tensor,
    teacher_normed_h: torch.Tensor,
    router_topk: torch.Tensor,
    full_lm_head_wt: torch.Tensor,
    anchor_Indices: torch.Tensor,
    gdn_anchor_states: torch.Tensor | None = None,
    stage: str = "trunk",
    gamma_decay: float = 0.88,
    hard_ce_weight: float = 0.70,
    kl_temp: float = 0.50,
    top_k_kl: int = 64,
    vocab_chunk_size: int = 512,
    weaver_weight: float = 0.70,
    router_weight: float = 0.40,
    sched_sample_prob: float = 0.25,
    use_soft_mtp_ste: bool = True,
) -> tuple[torch.Tensor, DraftLossMetrics]:
    """Full-vocabulary (`248k`) chunked distillation loss (`<1 GiB` peak logits HBM) with 2-stage trunk/joint support.

    Eliminates all four `v1` failure modes:
    1. Exact full-vocabulary projection (no `49k` truncation of Russian / `<|im_end|>` / rare code tokens).
    2. `0.70 * Hard CE(y_teacher_greedy) + 0.30 * Top-64 Sharpened KL(T=0.5)` to produce calibrated, high-top1 drafts.
    3. Per-tap `RMSNorm` (`cfg.per_tap_norm=True`) balancing scales across shallow & deep tapped layers.
    4. Clean Stage-1 (`stage='trunk'`) -> Stage-2 (`stage='joint'`) separation before auxiliary heads.
    """
    cfg = draft_model.cfg
    param_dtype = next(draft_model.parameters()).dtype
    tapped_ctx = tapped_ctx.to(param_dtype)
    seq_token_embs = seq_token_embs.to(param_dtype)
    bsz, _t_len, _ = tapped_ctx.shape
    k_draft = cfg.block_size - 1
    n_anc = anchor_Indices.shape[1]
    device = tapped_ctx.device

    p_idx = anchor_Indices  # [B, N_anc]
    last_ctx = p_idx - 1  # [B, N_anc]
    b_arange = torch.arange(bsz, device=device, dtype=torch.int64)[:, None]
    anchor_embs = seq_token_embs[b_arange, p_idx]

    h_draft, z_vocab = draft_model.forward_trunk_blocks(
        tapped_ctx, anchor_embs, last_ctx, gdn_anchor_states=gdn_anchor_states
    )
    # `z_vocab`: [B, N_anc, K, H_emb]

    j_offs = torch.arange(k_draft, device=device, dtype=torch.int64).view(1, 1, k_draft)
    logit_pos = p_idx.unsqueeze(-1) + j_offs  # [B, N_anc, K]
    tok_pos = logit_pos + 1
    b_3d = torch.arange(bsz, device=device, dtype=torch.int64).view(bsz, 1, 1)
    t_h_sel = teacher_normed_h[b_3d, logit_pos]  # [B, N_anc, K, H_emb]

    pos_w = torch.tensor([gamma_decay**j for j in range(k_draft)], device=device, dtype=torch.float32)
    pos_w = pos_w / pos_w.sum()
    w_item = (pos_w.view(1, 1, k_draft) / float(bsz * n_anc)).expand(bsz, n_anc, k_draft).contiguous()

    n_tot = bsz * n_anc * k_draft
    h_dim = z_vocab.shape[-1]
    v_full = int(full_lm_head_wt.shape[-1])
    k_kl = min(max(1, int(top_k_kl)), v_full)
    c_use = min(cfg.top_c, v_full)
    chunk_sz = max(32, int(vocab_chunk_size))
    w_ce = float(hard_ce_weight)
    w_kl = max(0.0, 1.0 - w_ce)
    inv_t = 1.0 / max(1e-3, float(kl_temp))
    need_joint = stage == "joint"

    z_flat = z_vocab.reshape(n_tot, h_dim)
    th_flat = t_h_sel.reshape(n_tot, h_dim)
    w_flat = w_item.reshape(n_tot)
    grad_z_flat = torch.empty_like(z_flat)

    trunk_loss_val = 0.0
    ce_val = 0.0
    kl_val = 0.0
    pos_hits = torch.zeros((k_draft,), device=device, dtype=torch.float32)
    pos_cnts = torch.zeros((k_draft,), device=device, dtype=torch.float32)
    pos_ids_flat = torch.arange(k_draft, device=device, dtype=torch.int64).repeat(bsz * n_anc)

    if need_joint:
        sub_c_flat = torch.empty((n_tot, c_use), device=device, dtype=torch.int64)
        trunk_lp_c_flat = torch.empty((n_tot, c_use), device=device, dtype=torch.float32)
        t_p_c_flat = torch.empty((n_tot, c_use), device=device, dtype=torch.float32)

    for s0 in range(0, n_tot, chunk_sz):
        e0 = min(n_tot, s0 + chunk_sz)
        z_c = z_flat[s0:e0].detach().requires_grad_(True)
        th_c = th_flat[s0:e0]
        w_c = w_flat[s0:e0]

        with torch.no_grad():
            t_lg = torch.matmul(th_c.to(full_lm_head_wt.dtype), full_lm_head_wt).to(torch.float32)
            y_greedy = t_lg.argmax(dim=-1)
            t_top_vals, t_top_ids = torch.topk(t_lg, k=k_kl, dim=-1)
            t_top_p = F.softmax(t_top_vals * inv_t, dim=-1)
            t_top_logp = torch.log(t_top_p.clamp_min(1e-12))

        s_lg = torch.matmul(z_c.to(full_lm_head_wt.dtype), full_lm_head_wt).to(torch.float32)
        lse = torch.logsumexp(s_lg, dim=-1)  # [C]
        s_y = torch.gather(s_lg, dim=-1, index=y_greedy.unsqueeze(-1)).squeeze(-1)
        ce_tok = lse - s_y
        s_top_lp = torch.gather(s_lg, dim=-1, index=t_top_ids) - lse.unsqueeze(-1)
        kl_tok = (t_top_p * (t_top_logp - s_top_lp)).sum(dim=-1)
        tok_loss = w_ce * ce_tok + w_kl * kl_tok
        chunk_loss = (tok_loss * w_c).sum()

        grad_c = torch.autograd.grad(chunk_loss, z_c)[0]
        grad_z_flat[s0:e0] = grad_c

        with torch.no_grad():
            trunk_loss_val += float(chunk_loss.item())
            ce_val += float((ce_tok * w_c).sum().item())
            kl_val += float((kl_tok * w_c).sum().item())
            s_top1 = s_lg.argmax(dim=-1)
            eq = (s_top1 == y_greedy).to(torch.float32)
            p_chunk = pos_ids_flat[s0:e0]
            pos_hits.scatter_add_(0, p_chunk, eq)
            pos_cnts.scatter_add_(0, p_chunk, torch.ones_like(eq))

            if need_joint:
                s_topc_vals, s_topc_ids = torch.topk(s_lg, k=c_use, dim=-1)
                sub_c_flat[s0:e0] = s_topc_ids
                trunk_lp_c_flat[s0:e0] = s_topc_vals - lse.unsqueeze(-1)
                t_c_vals = torch.gather(t_lg, dim=-1, index=s_topc_ids)
                t_p_c_flat[s0:e0] = F.softmax(t_c_vals, dim=-1)

        del t_lg, s_lg, lse, tok_loss, chunk_loss

    pos_acc_vec = (pos_hits / pos_cnts.clamp_min(1.0)).detach().cpu().tolist()
    trunk_acc1 = float(pos_acc_vec[0]) if pos_acc_vec else 0.0
    pos_acc_t = tuple(round(float(x), 4) for x in pos_acc_vec[: min(4, len(pos_acc_vec))])

    # Surrogate connects exact full-vocab gradients back into `z_vocab` and Trunk weights
    trunk_surrogate = (z_flat * grad_z_flat.detach()).sum()
    if not torch.isfinite(grad_z_flat).all():
        trunk_surrogate = trunk_surrogate * float("nan")

    if not need_joint:
        metrics = DraftLossMetrics(
            total_loss=float(trunk_loss_val),
            trunk_kl=float(kl_val),
            weaver_kl=0.0,
            router_ce=0.0,
            trunk_top1_acc=trunk_acc1,
            weaver_top1_acc=0.0,
            router_recall_at_16=0.0,
            trunk_ce=float(ce_val),
            trunk_pos_acc1=pos_acc_t,
        )
        return trunk_surrogate, metrics

    # Stage 2 (`joint`): train MicroWeaver + AllLayerRouterSketch alongside full-vocab Trunk
    sub_c = sub_c_flat.view(bsz, n_anc, k_draft, c_use)
    trunk_lp_c = trunk_lp_c_flat.view(bsz, n_anc, k_draft, c_use)
    t_p_c = t_p_c_flat.view(bsz, n_anc, k_draft, c_use)
    t_c_top1 = t_p_c.argmax(dim=-1)

    cand_embs = draft_model._train_sub_emb_table.to(param_dtype)[sub_c]
    gt_prev_embs = seq_token_embs[b_3d, logit_pos]
    if sched_sample_prob > 0.0 and k_draft > 1:
        if use_soft_mtp_ste:
            ste_all = build_soft_mtp_ste_embeddings(
                z_vocab[:, :, :-1, :],
                sub_c[:, :, :-1, :],
                full_lm_head_wt,
                draft_model._train_sub_emb_table.to(param_dtype),
                inv_temp=inv_t,
            )
            pred_curr_embs = ste_all
        else:
            pred_curr_embs = cand_embs[:, :, :-1, 0, :].detach()
        ss_mask = torch.rand((bsz, n_anc, k_draft - 1, 1), device=device) < sched_sample_prob
        mixed_tail = torch.where(ss_mask, pred_curr_embs, gt_prev_embs[:, :, 1:, :])
        prev_embs = torch.cat([gt_prev_embs[:, :, :1, :], mixed_tail], dim=2)
    else:
        prev_embs = gt_prev_embs

    n_flat = bsz * n_anc
    weaver_lp, w_hid = draft_model.forward_weaver(
        h_draft.reshape(n_flat, k_draft, cfg.d_model),
        prev_embs.reshape(n_flat, k_draft, cfg.target_emb_dim),
        cand_embs.reshape(n_flat, k_draft, c_use, cfg.target_emb_dim),
        trunk_lp_c.reshape(n_flat, k_draft, c_use),
    )
    del cand_embs
    weaver_lp = weaver_lp.view(bsz, n_anc, k_draft, c_use)
    weaver_kl_pos = F.kl_div(weaver_lp, t_p_c, reduction="none").sum(dim=-1)
    weaver_kl = (weaver_kl_pos.mean(dim=(0, 1)) * pos_w).sum()

    with torch.no_grad():
        w_top1 = weaver_lp.argmax(dim=-1)
        weaver_acc1 = float((w_top1[:, :, 0] == t_c_top1[:, :, 0]).to(torch.float32).mean().item())

    gt_fut_embs = seq_token_embs[b_3d, tok_pos]
    r_logits = draft_model.forward_router_sketch(
        h_draft,
        w_hid.view(bsz, n_anc, k_draft, cfg.weaver_dim),
        gt_fut_embs,
    ).to(torch.float32)
    r_logprobs = F.log_softmax(r_logits, dim=-1)
    target_eids = router_topk[b_3d, tok_pos].clamp(0, cfg.num_experts - 1)
    gathered_rlp = torch.gather(r_logprobs, dim=-1, index=target_eids)
    router_ce = -gathered_rlp.mean()

    with torch.no_grad():
        m_rec = min(16, cfg.num_experts)
        pred_topm = r_logits.topk(k=m_rec, dim=-1).indices
        hits = (target_eids.unsqueeze(-1) == pred_topm.unsqueeze(-2)).any(dim=-1).to(torch.float32)
        recall_16 = float(hits.mean().item())

    total_surrogate = trunk_surrogate + float(weaver_weight) * weaver_kl + float(router_weight) * router_ce
    total_scalar = (
        float(trunk_loss_val)
        + float(weaver_weight) * float(weaver_kl.detach().item())
        + float(router_weight) * float(router_ce.detach().item())
    )
    metrics = DraftLossMetrics(
        total_loss=total_scalar,
        trunk_kl=float(kl_val),
        weaver_kl=float(weaver_kl.detach().item()),
        router_ce=float(router_ce.detach().item()),
        trunk_top1_acc=trunk_acc1,
        weaver_top1_acc=weaver_acc1,
        router_recall_at_16=recall_16,
        trunk_ce=float(ce_val),
        trunk_pos_acc1=pos_acc_t,
    )
    return total_surrogate, metrics


class MixedCorpusTokenStream:
    """Deterministic resumable token-chunk streamer supporting local/HF on-policy JSONL or mixed HF corpora."""

    def __init__(
        self,
        tokenizer: SlabTokenizer,
        *,
        seq_len: int = 512,
        seed: int = 42,
        local_texts: list[str] | None = None,
        corpus_jsonl: str | Path | None = None,
        hf_corpus_repo: str = "",
    ) -> None:
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.local_texts = local_texts
        self.corpus_jsonl = Path(corpus_jsonl) if corpus_jsonl else None
        self.hf_corpus_repo = str(hf_corpus_repo or "").strip()
        self.samples_emitted = 0
        self._buf: list[int] = []
        self._iters: list[tuple[float, Any]] = []
        self._jsonl_rows: list[str] | None = None
        self._jsonl_order: list[int] = []
        self._rng = random.Random(seed)

    def _load_onpolicy_jsonl(self) -> bool:
        if self._jsonl_rows is not None:
            return True
        src_path = self.corpus_jsonl
        if src_path is None and self.hf_corpus_repo:
            try:
                from huggingface_hub import hf_hub_download

                dl = hf_hub_download(
                    repo_id=self.hf_corpus_repo,
                    filename="onpolicy_corpus.jsonl",
                    repo_type="dataset",
                )
                src_path = Path(dl)
                print(
                    f"[ZeroMoE-Train] Downloaded on-policy corpus from {self.hf_corpus_repo} -> {src_path}",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[ZeroMoE-Train] Warning: failed to pull HF corpus {self.hf_corpus_repo} ({exc}); "
                    "falling back to HF streaming mix.",
                    flush=True,
                )
                return False
        if src_path is None or not src_path.exists():
            return False

        rows: list[str] = []
        with src_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                txt = self._format_row(obj) if isinstance(obj, dict) else ""
                if len(txt) >= 80:
                    rows.append(txt)
        if not rows:
            return False
        self._jsonl_rows = rows
        self._jsonl_order = list(range(len(rows)))
        self._rng.shuffle(self._jsonl_order)
        print(f"[ZeroMoE-Train] Loaded {len(rows):,} on-policy trajectories from {src_path}", flush=True)
        return True

    def _init_hf_streams(self) -> None:
        if self._iters or self.local_texts is not None:
            return
        from datasets import load_dataset

        specs = [
            (0.30, "ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train"),
            (0.30, "ise-uiuc/Magicoder-Evol-Instruct-110K", None, "train"),
            (0.20, "HuggingFaceH4/ultrachat_200k", None, "train_sft"),
            (0.20, "Vikhrmodels/GrandMaster-PRO-MAX", None, "train"),
        ]
        for weight, repo, sub, split in specs:
            try:
                ds = load_dataset(repo, sub, split=split, streaming=True)
                self._iters.append((weight, iter(ds)))
            except Exception as exc:
                print(
                    f"[ZeroMoE-Train] Warning: stream {repo} unavailable ({exc}); using remaining sources.", flush=True
                )

        if not self._iters:
            ds_fb = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
            self._iters.append((1.0, iter(ds_fb)))

    def _format_row(self, row: dict[str, Any]) -> str:
        if "messages" in row and isinstance(row["messages"], list) and row["messages"]:
            try:
                return self.tokenizer.render_chat_prompt(row["messages"], add_generation_prompt=False)
            except Exception:
                return "\n".join(str(m.get("content", "")) for m in row["messages"] if isinstance(m, dict))
        if "conversation" in row and isinstance(row["conversation"], list) and row["conversation"]:
            try:
                return self.tokenizer.render_chat_prompt(row["conversation"], add_generation_prompt=False)
            except Exception:
                return "\n".join(str(m.get("content", "")) for m in row["conversation"] if isinstance(m, dict))
        if "problem" in row and "solution" in row:
            msgs = [
                {"role": "user", "content": str(row["problem"])},
                {"role": "assistant", "content": str(row["solution"])},
            ]
            try:
                return self.tokenizer.render_chat_prompt(msgs, add_generation_prompt=False)
            except Exception:
                return f"{row['problem']}\n{row['solution']}"
        if "instruction" in row and ("response" in row or "output" in row):
            ans = row.get("response") or row.get("output") or ""
            msgs = [
                {"role": "user", "content": str(row["instruction"])},
                {"role": "assistant", "content": str(ans)},
            ]
            try:
                return self.tokenizer.render_chat_prompt(msgs, add_generation_prompt=False)
            except Exception:
                return f"{row['instruction']}\n{ans}"
        for key in ("text", "content", "output", "response"):
            if isinstance(row.get(key), str) and len(row[key]) > 64:
                return row[key]
        return ""

    def next_sequence(self) -> list[int]:
        need = self.seq_len
        if self.local_texts is not None:
            while len(self._buf) < need:
                txt = self.local_texts[self.samples_emitted % len(self.local_texts)]
                self.samples_emitted += 1
                self._buf.extend(self.tokenizer.encode(txt))
            out = self._buf[:need]
            self._buf = self._buf[need:]
            return out

        if self._load_onpolicy_jsonl() and self._jsonl_rows:
            n_rows = len(self._jsonl_rows)
            while len(self._buf) < need:
                if self.samples_emitted > 0 and (self.samples_emitted % n_rows) == 0:
                    self._rng.shuffle(self._jsonl_order)
                row_idx = self._jsonl_order[self.samples_emitted % n_rows]
                self.samples_emitted += 1
                ids = self.tokenizer.encode(self._jsonl_rows[row_idx])
                if len(ids) >= 32:
                    self._buf.extend(ids[: self.seq_len * 4])
            out = self._buf[:need]
            self._buf = self._buf[need:]
            return out

        self._init_hf_streams()
        weights = [w for w, _ in self._iters]
        while len(self._buf) < need:
            idx = self._rng.choices(range(len(self._iters)), weights=weights, k=1)[0]
            w, it = self._iters[idx]
            try:
                row = next(it)
            except StopIteration:
                self._iters.pop(idx)
                self._init_hf_streams()
                weights = [wt for wt, _ in self._iters]
                continue
            txt = self._format_row(row)
            if len(txt) < 80:
                continue
            ids = self.tokenizer.encode(txt)
            if len(ids) >= 32:
                self._buf.extend(ids[: self.seq_len * 4])
                self.samples_emitted += 1
        out = self._buf[:need]
        self._buf = self._buf[need:]
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"samples_emitted": self.samples_emitted, "buf": self._buf[: self.seq_len * 2]}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        target_n = int(state.get("samples_emitted", 0))
        self._buf = [int(x) for x in state.get("buf", [])]
        if self.local_texts is not None or self._load_onpolicy_jsonl():
            self.samples_emitted = target_n
            return
        # Fast-forward streaming iterators deterministically without tokenizing skipped rows
        self._init_hf_streams()
        weights = [w for w, _ in self._iters]
        while self.samples_emitted < target_n and self._iters:
            idx = self._rng.choices(range(len(self._iters)), weights=weights, k=1)[0]
            try:
                _ = next(self._iters[idx][1])
                self.samples_emitted += 1
            except StopIteration:
                break


class AsyncSequencePrefetcher:
    """Thread-safe RAM prefetch buffer keeping 48+ tokenized `seq_len` chunks ready while GPU executes."""

    def __init__(self, inner: MixedCorpusTokenStream, *, maxsize: int = 48) -> None:
        self.inner = inner
        self._lock = threading.Lock()
        self._q: queue.Queue[list[int]] = queue.Queue(maxsize=max(2, int(maxsize)))
        self._stop = threading.Event()
        self._worker_th: threading.Thread | None = None

    def start(self) -> None:
        if self._worker_th is not None:
            return
        self._worker_th = threading.Thread(target=self._run, name="zmoe-seq-prefetch", daemon=True)
        self._worker_th.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                with self._lock:
                    seq = self.inner.next_sequence()
            except Exception as exc:
                print(f"[ZeroMoE-Prefetch] Warning: stream read error ({exc}); retrying in 1s...", flush=True)
                time.sleep(1.0)
                continue
            while not self._stop.is_set():
                try:
                    self._q.put(seq, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_sequence(self) -> list[int]:
        if self._worker_th is None:
            self.start()
        return self._q.get()

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return self.inner.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        with self._lock:
            while not self._q.empty():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
            self.inner.load_state_dict(state)

    def close(self) -> None:
        self._stop.set()
        if self._worker_th is not None:
            self._worker_th.join(timeout=2.0)
            self._worker_th = None


@torch.no_grad()
def collect_teacher_batch(
    teacher: HybridMoEModel,
    sequences: list[list[int]],
    capture_layer_ids: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run frozen teacher prefill on `B` sequences of length `T`, returning in-HBM distillation tensors."""
    saved_cg = bool(getattr(teacher, "_cg_enabled", False))
    teacher._cg_enabled = False
    try:
        teacher.set_dflash_capture_layers(capture_layer_ids)
        tapped_list: list[torch.Tensor] = []
        emb_list: list[torch.Tensor] = []
        norm_h_list: list[torch.Tensor] = []
        router_list: list[torch.Tensor] = []

        for seq in sequences:
            teacher.reset_cache()
            traces = teacher.set_router_record(True)
            try:
                _, out_hidden = teacher.forward_with_hidden(seq, enable_nvme_lookahead=False, last_logits_only=True)
            finally:
                teacher.set_router_record(False)

            caps = [t.detach() for t in teacher._dflash_captured_layers]
            tapped_list.append(torch.cat(caps, dim=-1))  # [T, K_tap * H_target]
            emb_list.append(teacher.lookup_token_embeddings(seq).detach())  # [T, H_emb]

            if teacher.final_gr is not None:
                h4 = out_hidden.reshape(len(seq), teacher.num_streams, teacher.hidden_dim)
                normed, _ = teacher.final_gr.read(h4)
                norm_h_list.append(normed.detach())
            elif teacher.mtp_weights is not None and teacher.mtp_weights.kind == "qwen3_next":
                norm_h_list.append(out_hidden.detach())
            else:
                assert teacher.final_norm is not None
                norm_h_list.append(teacher.final_norm(out_hidden).detach())

            # `traces`: list of length L, each `[1]` containing `[T, top_k]` int32
            per_l = [tr[0].to(torch.int64) for tr in traces]
            router_list.append(torch.stack(per_l, dim=1))  # [T, L, top_k]

        return (
            torch.stack(tapped_list, dim=0),
            torch.stack(emb_list, dim=0),
            torch.stack(norm_h_list, dim=0),
            torch.stack(router_list, dim=0),
        )
    finally:
        teacher._cg_enabled = saved_cg


@torch.no_grad()
def collect_teacher_batch_with_gdn(
    teacher: HybridMoEModel,
    sequences: list[list[int]],
    capture_layer_ids: tuple[int, ...],
    *,
    anchor_indices: torch.Tensor,
    gdn_layer_ids: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass segmented teacher prefill capturing exact `S_{P-1}` GDN states at `anchor_indices` (`ReaDy`).

    Processes each sequence token exactly once (`0` `[T, H_v, D_v, D_k]` full-sequence state dump!).
    """
    saved_cg = bool(getattr(teacher, "_cg_enabled", False))
    teacher._cg_enabled = False
    try:
        teacher.set_dflash_capture_layers(capture_layer_ids)
        tapped_list: list[torch.Tensor] = []
        emb_list: list[torch.Tensor] = []
        norm_h_list: list[torch.Tensor] = []
        router_list: list[torch.Tensor] = []
        gdn_batch_list: list[torch.Tensor] = []

        anc_cpu = anchor_indices.detach().cpu().tolist()
        for b_idx, seq in enumerate(sequences):
            t_len = len(seq)
            p_list = [int(p) for p in anc_cpu[b_idx]]
            last_ctx_set = sorted({max(0, min(t_len - 1, p - 1)) for p in p_list})

            teacher.reset_cache()
            traces = teacher.set_router_record(True)
            tapped_chunks: list[torch.Tensor] = []
            out_h_chunks: list[torch.Tensor] = []
            saved_states: dict[int, torch.Tensor] = {}
            cur_s = 0
            try:
                for cut_end in last_ctx_set:
                    chunk = seq[cur_s : cut_end + 1]
                    if chunk:
                        _, out_c = teacher.forward_with_hidden(
                            chunk, enable_nvme_lookahead=False, last_logits_only=True
                        )
                        caps_c = [t.detach() for t in teacher._dflash_captured_layers]
                        tapped_chunks.append(torch.cat(caps_c, dim=-1))
                        out_h_chunks.append(out_c.detach())
                        cur_s = cut_end + 1
                    st_snap = torch.stack(
                        [teacher.blocks[lid].mixer._state.detach().clone() for lid in gdn_layer_ids], dim=0
                    )
                    saved_states[cut_end] = st_snap

                if cur_s < t_len:
                    tail = seq[cur_s:t_len]
                    _, out_t = teacher.forward_with_hidden(tail, enable_nvme_lookahead=False, last_logits_only=True)
                    caps_t = [t.detach() for t in teacher._dflash_captured_layers]
                    tapped_chunks.append(torch.cat(caps_t, dim=-1))
                    out_h_chunks.append(out_t.detach())
            finally:
                teacher.set_router_record(False)

            tapped_list.append(torch.cat(tapped_chunks, dim=0))
            emb_list.append(teacher.lookup_token_embeddings(seq).detach())
            out_hidden = torch.cat(out_h_chunks, dim=0)
            if teacher.final_gr is not None:
                h4 = out_hidden.reshape(t_len, teacher.num_streams, teacher.hidden_dim)
                normed, _ = teacher.final_gr.read(h4)
                norm_h_list.append(normed.detach())
            elif teacher.mtp_weights is not None and teacher.mtp_weights.kind == "qwen3_next":
                norm_h_list.append(out_hidden.detach())
            else:
                assert teacher.final_norm is not None
                norm_h_list.append(teacher.final_norm(out_hidden).detach())

            per_l = [torch.cat(tr, dim=0).to(torch.int64) for tr in traces]
            router_list.append(torch.stack(per_l, dim=1))
            seq_gdn = torch.stack(
                [saved_states[max(0, min(t_len - 1, p - 1))] for p in p_list], dim=0
            )  # [N_anc, N_gdn, H_v, D_v, D_k]
            gdn_batch_list.append(seq_gdn)

        return (
            torch.stack(tapped_list, dim=0),
            torch.stack(emb_list, dim=0),
            torch.stack(norm_h_list, dim=0),
            torch.stack(router_list, dim=0),
            torch.stack(gdn_batch_list, dim=0),
        )
    finally:
        teacher._cg_enabled = saved_cg


def evaluate_live_spec_engine(
    teacher: HybridMoEModel,
    draft_model: ZeroMoEDraftTorchModel,
    tokenizer: SlabTokenizer,
    slab_dir: Path,
    *,
    max_new_tokens: int = 64,
    parity_checks: int = 3,
) -> dict[str, Any]:
    """Export `ZeroMoE-Draft` into `slab_dir` and measure BOTH `eco_tree_tpv` and `raw_linear_tpv` + greedy parity."""
    saved_cg = bool(getattr(teacher, "_cg_enabled", False))
    saved_det = bool(
        any(
            getattr(getattr(b.moe, "cuda_runner", None), "deterministic", False)
            for b in getattr(teacher, "blocks", ())
        )
    )
    teacher._cg_enabled = False
    if hasattr(teacher, "set_deterministic"):
        teacher.set_deterministic(True)
    draft_model.eval()
    draft_model.export_safetensors(slab_dir)

    spec_eng = MoESpecEngine(teacher, tree_mode="expert")
    assert spec_eng.zmoe_draft_runner is not None, "MoESpecEngine failed to load exported ZeroMoE-Draft"
    runner = spec_eng.zmoe_draft_runner
    base_eng = MoESpecEngine(
        teacher, max_draft_tokens=0, enable_dflash=False, enable_native_mtp=False, enable_suffix_automaton=False
    )

    tpvs: list[float] = []
    raw_tpvs: list[float] = []
    by_domain: dict[str, list[float]] = {}
    raw_by_domain: dict[str, list[float]] = {}
    pos_hits = [0, 0, 0, 0]
    pos_cnts = [0, 0, 0, 0]
    parity_passed = 0
    parity_tested = 0
    k_draft = runner.cfg.block_size - 1

    try:
        for idx, item in enumerate(EVAL_PROMPTS_CODE_RU_AGENT):
            prompt_s = tokenizer.render_chat_prompt(
                item["messages"], tools=item.get("tools"), add_generation_prompt=True
            )
            p_ids = tokenizer.encode(prompt_s)
            spec_eng.state_cache.clear()
            res = spec_eng.generate(
                p_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                eos_token_ids=tokenizer.eos_token_ids,
                use_radix_cache=False,
            )
            tpvs.append(float(res.mean_tokens_per_verify))
            by_domain.setdefault(str(item["domain"]), []).append(float(res.mean_tokens_per_verify))

            if idx < parity_checks:
                parity_tested += 1
                base_res = base_eng.generate(
                    p_ids,
                    max_new_tokens=min(32, max_new_tokens),
                    temperature=0.0,
                    eos_token_ids=tokenizer.eos_token_ids,
                    use_radix_cache=False,
                )
                n_cmp = len(base_res.output_tokens)
                if res.output_tokens[:n_cmp] == base_res.output_tokens[:n_cmp]:
                    parity_passed += 1

            # Exact ungated linear greedy draft simulation on the on-policy greedy sequence `p_ids + output_tokens`
            full_seq = [*p_ids, *res.output_tokens]
            if len(res.output_tokens) >= 4:
                teacher.reset_cache()
                teacher.set_dflash_capture_layers(runner.cfg.target_layer_ids)
                runner.reset_state()
                runner.prepare_prompt(p_ids)
                if runner._has_gdn_reader:
                    with torch.no_grad():
                        teacher.forward_with_hidden(p_ids, enable_nvme_lookahead=False, last_logits_only=True)
                    runner.ingest_target_features(
                        [t.detach() for t in teacher._dflash_captured_layers], n_valid=len(p_ids)
                    )
                    caps_all = None
                else:
                    with torch.no_grad():
                        teacher.forward_with_hidden(full_seq[:-1], enable_nvme_lookahead=False, last_logits_only=True)
                    caps_all = [t.detach() for t in teacher._dflash_captured_layers]
                    runner.ingest_target_features(caps_all, n_valid=len(p_ids))
                cur = len(p_ids)
                v_steps = 0
                tot_acc = 0
                while cur + 1 < len(full_seq):
                    k_ask = min(k_draft, len(full_seq) - 1 - cur)
                    if k_ask <= 0:
                        break
                    cand_t, _ = runner.draft_block_topk(full_seq[cur], max_k=k_ask, top_b=1)
                    drafts = [r[0] for r in cand_t]
                    for j in range(min(4, len(drafts))):
                        pos_cnts[j] += 1
                        if drafts[j] == full_seq[cur + 1 + j]:
                            pos_hits[j] += 1
                    n_match = 0
                    for j, dt in enumerate(drafts):
                        if dt == full_seq[cur + 1 + j]:
                            n_match += 1
                        else:
                            break
                    gain = n_match + 1
                    v_steps += 1
                    tot_acc += gain
                    end_c = min(cur + gain, len(full_seq) - 1)
                    if end_c > cur:
                        if caps_all is None:
                            with torch.no_grad():
                                teacher.forward_with_hidden(
                                    full_seq[cur:end_c], enable_nvme_lookahead=False, last_logits_only=True
                                )
                            runner.ingest_target_features(
                                [t.detach() for t in teacher._dflash_captured_layers], n_valid=end_c - cur
                            )
                        else:
                            runner.ingest_target_features([c[cur:end_c] for c in caps_all], n_valid=end_c - cur)
                    cur += gain
                if v_steps > 0:
                    r_tpv = float(tot_acc) / float(v_steps)
                    raw_tpvs.append(r_tpv)
                    raw_by_domain.setdefault(str(item["domain"]), []).append(r_tpv)
    finally:
        teacher.attach_dflash_observer(None)
        if hasattr(teacher, "set_deterministic"):
            teacher.set_deterministic(saved_det)
        teacher._cg_enabled = saved_cg
        draft_model.train()

    raw_pos_acc = [round(pos_hits[j] / float(max(1, pos_cnts[j])), 4) for j in range(4)]
    return {
        "mean_tpv": round(float(np.mean(tpvs)), 3) if tpvs else 1.0,
        "eco_tree_tpv": round(float(np.mean(tpvs)), 3) if tpvs else 1.0,
        "raw_linear_tpv": round(float(np.mean(raw_tpvs)), 3) if raw_tpvs else 1.0,
        "raw_top1_pos0_to_3": raw_pos_acc,
        "domain_tpv": {k: round(float(np.mean(v)), 3) for k, v in by_domain.items()},
        "raw_domain_tpv": {k: round(float(np.mean(v)), 3) for k, v in raw_by_domain.items()},
        "parity_passed": parity_passed,
        "parity_tested": parity_tested,
    }


def save_atomic_checkpoint(
    ckpt_root: Path,
    tag: str,
    *,
    draft_model: ZeroMoEDraftTorchModel,
    optimizer: Any,
    scheduler: Any,
    step: int,
    best_tpv: float,
    streamer: MixedCorpusTokenStream,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Crash-safe atomic directory swap (`tmp -> tag`) so mid-write preemption never corrupts checkpoints."""
    ckpt_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = ckpt_root / f".tmp_{tag}_{os.getpid()}"
    dst_dir = ckpt_root / tag
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    draft_model.export_safetensors(tmp_dir)
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        tmp_dir / "trainer_state.pt",
    )
    meta = {
        "step": int(step),
        "best_tpv": float(best_tpv),
        "saved_at_unix": round(time.time(), 2),
        "stream_state": streamer.state_dict(),
        **(extra_meta or {}),
    }
    (tmp_dir / "cursor.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    old_dir = ckpt_root / f".old_{tag}_{os.getpid()}"
    if old_dir.exists():
        shutil.rmtree(old_dir)
    if dst_dir.exists():
        os.replace(dst_dir, old_dir)
    os.replace(tmp_dir, dst_dir)
    if old_dir.exists():
        shutil.rmtree(old_dir, ignore_errors=True)
    return dst_dir


def load_checkpoint_into(
    ckpt_dir: Path,
    *,
    draft_model: ZeroMoEDraftTorchModel,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    streamer: MixedCorpusTokenStream | None = None,
) -> dict[str, Any]:
    from safetensors.torch import load_file

    wt_p = ckpt_dir / ZMOE_DRAFT_WEIGHTS_FILENAME
    sd = load_file(str(wt_p), device="cpu")
    incompat = draft_model.load_state_dict(sd, strict=False)
    allowed_missing = {"gdn_q_probe", "gdn_in_norm.weight", "gdn_down.weight", "gdn_out_proj.weight"}
    unexpected = list(incompat.unexpected_keys)
    bad_missing = [k for k in incompat.missing_keys if k not in allowed_missing]
    if unexpected or bad_missing:
        raise RuntimeError(f"Checkpoint key mismatch: missing={bad_missing}, unexpected={unexpected}")

    tr_p = ckpt_dir / "trainer_state.pt"
    if tr_p.exists():
        st = torch.load(tr_p, map_location="cpu", weights_only=False)
        if optimizer is not None and "optimizer" in st:
            optimizer.load_state_dict(st["optimizer"])
        if scheduler is not None and "scheduler" in st:
            scheduler.load_state_dict(st["scheduler"])
    cur_p = ckpt_dir / "cursor.json"
    meta = json.loads(cur_p.read_text(encoding="utf-8")) if cur_p.exists() else {"step": 0, "best_tpv": 1.0}
    if streamer is not None and "stream_state" in meta:
        streamer.load_state_dict(meta["stream_state"])
    return meta


def _async_upload_to_hf(folder: Path, repo_id: str, commit_msg: str, *, private: bool = True) -> threading.Thread:
    def _worker() -> None:
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
            api.upload_folder(
                repo_id=repo_id,
                repo_type="model",
                folder_path=str(folder),
                commit_message=commit_msg,
            )
            print(f"[ZeroMoE-HF-Sync] Uploaded {folder.name} -> {repo_id} ({commit_msg})", flush=True)
        except Exception as exc:
            print(f"[ZeroMoE-HF-Sync] Warning: upload to {repo_id} failed: {exc}", flush=True)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return t


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for ZeroMoE-Draft training")

    slab_dir = Path(args.slab_dir)
    ckpt_root = Path(args.ckpt_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    print(
        f"[ZeroMoE-Train] Loading frozen teacher from {slab_dir} on {device} (profile={args.teacher_profile})...",
        flush=True,
    )
    teacher = HybridMoEModel.from_zmoe(slab_dir, profile=args.teacher_profile, backend="torch", device=str(device))
    tokenizer = SlabTokenizer(slab_dir, vocab_size=teacher.vocab_size)

    # Check if resuming from HF checkpoint repo when local `latest` is absent
    latest_dir = ckpt_root / "latest"
    if args.resume and (not (latest_dir / ZMOE_DRAFT_WEIGHTS_FILENAME).exists()) and args.hf_ckpt_repo:
        try:
            from huggingface_hub import snapshot_download

            print(f"[ZeroMoE-Train] Pulling remote checkpoint {args.hf_ckpt_repo} -> {latest_dir}...", flush=True)
            snapshot_download(repo_id=args.hf_ckpt_repo, repo_type="model", local_dir=str(latest_dir))
        except Exception as exc:
            print(f"[ZeroMoE-Train] No remote checkpoint pulled ({exc}); starting fresh.", flush=True)

    if args.resume and (latest_dir / ZMOE_DRAFT_CONFIG_FILENAME).exists():
        cfg = ZeroMoEDraftConfig.load(latest_dir)
        if bool(args.use_gdn_state_reader) and not cfg.use_gdn_state_reader:
            gdn_up = ZeroMoEDraftConfig.for_target_model(
                teacher,
                use_gdn_state_reader=True,
                gdn_state_rank=args.gdn_state_rank,
            )
            cfg = ZeroMoEDraftConfig.from_dict(
                {
                    **cfg.to_dict(),
                    "version": 2,
                    "use_gdn_state_reader": gdn_up.use_gdn_state_reader,
                    "gdn_state_rank": gdn_up.gdn_state_rank,
                    "gdn_layer_ids": list(gdn_up.gdn_layer_ids),
                    "gdn_num_heads": gdn_up.gdn_num_heads,
                    "gdn_head_k_dim": gdn_up.gdn_head_k_dim,
                    "gdn_head_v_dim": gdn_up.gdn_head_v_dim,
                }
            )
    else:
        cfg = ZeroMoEDraftConfig.for_target_model(
            teacher,
            block_size=args.block_size,
            d_model=args.d_model,
            d_ff=args.d_ff,
            n_layers=args.n_layers,
            n_q_heads=args.n_q_heads,
            n_kv_heads=args.n_kv_heads,
            weaver_dim=args.weaver_dim,
            weaver_ff=args.weaver_ff,
            weaver_layers=args.weaver_layers,
            weaver_heads=args.weaver_heads,
            router_rank=args.router_rank,
            top_c=args.top_c,
            fr_vocab_size=args.fr_vocab_size,
            per_tap_norm=bool(args.per_tap_norm),
            use_gdn_state_reader=bool(args.use_gdn_state_reader),
            gdn_state_rank=args.gdn_state_rank,
        )

    use_v2_loss = not bool(args.legacy_v1_loss)
    stage = str(args.stage)
    draft_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    draft_model = ZeroMoEDraftTorchModel(cfg).to(device=device, dtype=draft_dtype)
    n_params = sum(p.numel() for p in draft_model.parameters())
    print(
        f"[ZeroMoE-Train] ZeroMoE-Draft v{cfg.version} initialized: {n_params / 1e6:.2f}M params "
        f"(dtype={draft_dtype}, stage={stage}, per_tap_norm={cfg.per_tap_norm}, "
        f"vocab={cfg.fr_vocab_size}/{teacher.vocab_size}, v2_loss={use_v2_loss})",
        flush=True,
    )

    full_lm_head_wt: torch.Tensor | None = None
    fr_subset_wt: torch.Tensor | None = None
    if use_v2_loss:
        full_lm_head_wt = materialize_full_lm_head(teacher, dtype=draft_dtype, device=device)
        if stage == "joint":
            all_ids = list(range(teacher.vocab_size))
            emb_chunks = [
                teacher.lookup_token_embeddings(all_ids[i : i + 8192]).detach().to(device=device, dtype=draft_dtype)
                for i in range(0, len(all_ids), 8192)
            ]
            draft_model._train_sub_emb_table = torch.cat(emb_chunks, dim=0)
    else:
        fr_head = FRVocabHead(teacher, max_subset_vocab=cfg.fr_vocab_size)
        fr_subset_wt = materialize_fr_weight_tensor(fr_head._subset_wt, dtype=draft_dtype, device=device)
        sub_ids_list = fr_head._active_ids_np.tolist()
        sub_embs_chunks = [
            teacher.lookup_token_embeddings(sub_ids_list[i : i + 4096]).detach().to(device=device, dtype=draft_dtype)
            for i in range(0, len(sub_ids_list), 4096)
        ]
        draft_model._train_sub_emb_table = torch.cat(sub_embs_chunks, dim=0)

    optimizer = torch.optim.AdamW(
        draft_model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    total_sched_steps = max(100, int(args.max_steps))

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < args.warmup_steps:
            return max(0.05, float(cur_step + 1) / float(max(1, args.warmup_steps)))
        prog = min(1.0, float(cur_step - args.warmup_steps) / float(max(1, total_sched_steps - args.warmup_steps)))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    raw_streamer = MixedCorpusTokenStream(
        tokenizer,
        seq_len=args.seq_len,
        seed=args.seed,
        corpus_jsonl=args.corpus_jsonl or None,
        hf_corpus_repo=args.hf_corpus_repo,
    )

    start_step = 0
    best_tpv = 1.0
    best_raw_tpv = 1.0
    if args.resume and (latest_dir / ZMOE_DRAFT_WEIGHTS_FILENAME).exists():
        meta = load_checkpoint_into(
            latest_dir, draft_model=draft_model, optimizer=optimizer, scheduler=scheduler, streamer=raw_streamer
        )
        start_step = int(meta.get("step", 0))
        best_tpv = float(meta.get("best_tpv", 1.0))
        best_raw_tpv = float(meta.get("best_raw_tpv", best_tpv))
        print(
            f"[ZeroMoE-Train] Resumed from step={start_step}, best_tpv={best_tpv:.3f}, best_raw_tpv={best_raw_tpv:.3f}",
            flush=True,
        )

    streamer = AsyncSequencePrefetcher(raw_streamer, maxsize=48)
    streamer.start()

    # Arm 1-token CUDAGraph decode for 12x faster on-policy teacher rollouts (disabled during prefill/eval)
    teacher.set_dflash_capture_layers(cfg.target_layer_ids)
    cg_ready = False
    if device.type == "cuda" and args.on_policy_every > 0 and hasattr(teacher, "enable_cuda_graph_decode"):
        cg_ready = bool(teacher.enable_cuda_graph_decode(max_seq_len=max(4096, args.seq_len + 128), max_spec_m=1))
        teacher._cg_enabled = False
        print(f"[ZeroMoE-Train] Teacher 1-tok CUDAGraph rollout ready={cg_ready}", flush=True)

    t_start = time.monotonic()
    last_ckpt_t = t_start
    last_eval_t = t_start
    last_log_t = t_start
    max_sec = float(args.max_hours) * 3600.0
    kill_after_sec = float(args.kill_after_min) * 60.0 if float(args.kill_after_min) > 0.0 else 0.0
    min_kill_raw_tpv = float(args.min_kill_raw_tpv)
    kill_gate_checked = False
    kill_gate_triggered = False
    upload_threads: list[threading.Thread] = []
    metrics_log_path = ckpt_root / "train_metrics.jsonl"

    k_draft = cfg.block_size - 1
    max_valid_p = args.seq_len - 1 - k_draft
    if max_valid_p < 2:
        raise ValueError(f"seq_len={args.seq_len} must exceed block_size + 2 ({cfg.block_size + 2})")

    student_passes = max(1, int(args.student_passes_per_batch))
    if cfg.use_gdn_state_reader and len(cfg.gdn_layer_ids) > 0 and student_passes > 1:
        print(
            "[ZeroMoE-Train] Note: enforcing student_passes_per_batch=1 when ReaDy GDN state reader is active.",
            flush=True,
        )
        student_passes = 1
    step = start_step
    teacher_batches = 0
    last_metrics: DraftLossMetrics | None = None
    teacher_tokens_processed = 0
    draft_targets_processed = 0

    def _compute_loss(
        tapped_ctx: torch.Tensor,
        seq_embs: torch.Tensor,
        norm_h: torch.Tensor,
        router_topk: torch.Tensor,
        anc_idx: torch.Tensor,
        cur_step: int,
        gdn_states: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, DraftLossMetrics]:
        ss_prob = min(0.30, 0.05 + 0.25 * (cur_step / float(max(1, args.warmup_steps * 4))))
        if use_v2_loss:
            assert full_lm_head_wt is not None
            return compute_zeromoe_draft_v2_step_loss(
                draft_model,
                tapped_ctx=tapped_ctx,
                seq_token_embs=seq_embs,
                teacher_normed_h=norm_h,
                router_topk=router_topk,
                full_lm_head_wt=full_lm_head_wt,
                anchor_Indices=anc_idx,
                gdn_anchor_states=gdn_states,
                stage=stage,
                hard_ce_weight=args.hard_ce_weight,
                kl_temp=args.kl_temp,
                top_k_kl=args.top_k_kl,
                vocab_chunk_size=args.vocab_chunk_size,
                sched_sample_prob=ss_prob,
            )
        return compute_zeromoe_draft_step_loss(
            draft_model,
            tapped_ctx=tapped_ctx,
            seq_token_embs=seq_embs,
            teacher_normed_h=norm_h,
            router_topk=router_topk,
            fr_subset_wt=fr_subset_wt,
            anchor_Indices=anc_idx,
            gdn_anchor_states=gdn_states,
            sched_sample_prob=ss_prob,
        )

    def _fetch_sequences(use_on_policy: bool, g_idx: int) -> tuple[list[list[int]], int]:
        seqs: list[list[int]] = []
        on_policy_start = 0
        for b_i in range(args.micro_batch):
            raw_seq = streamer.next_sequence()
            if use_on_policy and g_idx == 0 and b_i == 0 and len(raw_seq) >= 64:
                gen_budget = min(max(32, int(args.on_policy_gen_tokens)), max(32, args.seq_len - 64))
                p_prefix = raw_seq[: args.seq_len - gen_budget]
                on_policy_start = len(p_prefix)
                teacher.reset_cache()
                teacher._cg_enabled = False
                lg, _ = teacher.forward_with_hidden(p_prefix, enable_nvme_lookahead=False, last_logits_only=True)
                nxt = int(lg[-1].argmax().item())
                roll = [*p_prefix, nxt]
                if cg_ready:
                    teacher._cg_enabled = True
                try:
                    while len(roll) < args.seq_len:
                        lg1, _ = teacher.forward_with_hidden(
                            [roll[-1]], enable_nvme_lookahead=False, last_logits_only=True
                        )
                        roll.append(int(lg1[-1].argmax().item()))
                finally:
                    teacher._cg_enabled = False
                seqs.append(roll[: args.seq_len])
            else:
                seqs.append(raw_seq)
        return seqs, on_policy_start

    def _fetch_microbatch(
        use_on_policy: bool,
        g_idx: int,
        anc_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor | None]:
        nonlocal teacher_tokens_processed, teacher_batches
        seqs, on_policy_start = _fetch_sequences(use_on_policy, g_idx)
        if cfg.use_gdn_state_reader and len(cfg.gdn_layer_ids) > 0 and anc_override is not None:
            tc, se, nh, rt, gs = collect_teacher_batch_with_gdn(
                teacher,
                seqs,
                cfg.target_layer_ids,
                anchor_indices=anc_override,
                gdn_layer_ids=cfg.gdn_layer_ids,
            )
            gdn_st: torch.Tensor | None = gs
        else:
            tc, se, nh, rt = collect_teacher_batch(teacher, seqs, cfg.target_layer_ids)
            gdn_st = None
        teacher_tokens_processed += args.micro_batch * args.seq_len
        teacher_batches += 1
        return tc.to(draft_dtype), se.to(draft_dtype), nh, rt, on_policy_start, gdn_st

    def _make_perm(op_start: int) -> torch.Tensor:
        rows: list[torch.Tensor] = []
        for b_i in range(args.micro_batch):
            perm = torch.randperm(max_valid_p, device=device) + 1
            if b_i == 0 and op_start > 0 and (max_valid_p - op_start) >= 16:
                op_mask = perm >= op_start
                perm = torch.cat([perm[op_mask], perm[~op_mask]], dim=0)
            rows.append(perm)
        return torch.stack(rows, dim=0)

    def _post_step_housekeeping(step_m_list: list[DraftLossMetrics]) -> bool:
        """Log, evaluate, checkpoint, and check hard kill-gate. Returns True if training should halt."""
        nonlocal last_metrics, last_log_t, last_eval_t, last_ckpt_t, best_tpv, best_raw_tpv
        nonlocal kill_gate_checked, kill_gate_triggered

        pos_acc_agg: tuple[float, ...] = ()
        if step_m_list and step_m_list[0].trunk_pos_acc1:
            n_p = len(step_m_list[0].trunk_pos_acc1)
            pos_acc_agg = tuple(
                round(float(np.mean([m.trunk_pos_acc1[j] for m in step_m_list if len(m.trunk_pos_acc1) > j])), 4)
                for j in range(n_p)
            )
        last_metrics = DraftLossMetrics(
            total_loss=float(np.mean([m.total_loss for m in step_m_list])),
            trunk_kl=float(np.mean([m.trunk_kl for m in step_m_list])),
            weaver_kl=float(np.mean([m.weaver_kl for m in step_m_list])),
            router_ce=float(np.mean([m.router_ce for m in step_m_list])),
            trunk_top1_acc=float(np.mean([m.trunk_top1_acc for m in step_m_list])),
            weaver_top1_acc=float(np.mean([m.weaver_top1_acc for m in step_m_list])),
            router_recall_at_16=float(np.mean([m.router_recall_at_16 for m in step_m_list])),
            trunk_ce=float(np.mean([m.trunk_ce for m in step_m_list])),
            trunk_pos_acc1=pos_acc_agg,
        )

        now = time.monotonic()
        elapsed = max(1e-3, now - t_start)
        if step == 1 or (step % args.log_every_steps == 0) or (now - last_log_t >= 30.0):
            t_tok_s = teacher_tokens_processed / elapsed
            d_tok_s = draft_targets_processed / elapsed
            vram_alloc = (torch.cuda.memory_allocated() / (1024.0**3)) if device.type == "cuda" else 0.0
            vram_resv = (torch.cuda.max_memory_reserved() / (1024.0**3)) if device.type == "cuda" else 0.0
            rec = {
                "step": step,
                "stage": stage,
                "elapsed_min": round(elapsed / 60.0, 2),
                "tok_per_sec": round(t_tok_s, 1),
                "draft_targets_per_sec": round(d_tok_s, 1),
                "lr": round(float(scheduler.get_last_lr()[0]), 7),
                "loss": round(last_metrics.total_loss, 4),
                "trunk_ce": round(last_metrics.trunk_ce, 4),
                "trunk_kl": round(last_metrics.trunk_kl, 4),
                "weaver_kl": round(last_metrics.weaver_kl, 4),
                "router_ce": round(last_metrics.router_ce, 4),
                "trunk_acc1": round(last_metrics.trunk_top1_acc, 4),
                "trunk_pos_acc1": list(last_metrics.trunk_pos_acc1),
                "weaver_acc1": round(last_metrics.weaver_top1_acc, 4),
                "router_rec16": round(last_metrics.router_recall_at_16, 4),
                "best_tpv": round(best_tpv, 3),
                "best_raw_tpv": round(best_raw_tpv, 3),
                "vram_gib": round(vram_alloc, 2),
                "vram_peak_resv_gib": round(vram_resv, 2),
            }
            with metrics_log_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            pos_str = (
                " pos0..3=[" + ",".join(f"{x:.1%}" for x in last_metrics.trunk_pos_acc1) + "]"
                if last_metrics.trunk_pos_acc1
                else ""
            )
            print(
                f"[Step {step:05d} | {rec['elapsed_min']:6.1f}m | {d_tok_s:7.0f} draft_tok/s "
                f"({t_tok_s:5.0f} ctx/s) | HBM {vram_resv:.1f}G] "
                f"loss={rec['loss']:.3f} (ce={rec['trunk_ce']:.3f} kl={rec['trunk_kl']:.3f}{pos_str} | "
                f"weaver={rec['weaver_kl']:.3f} router={rec['router_ce']:.3f} rec@16={rec['router_rec16']:.1%})",
                flush=True,
            )
            last_log_t = now

        hit_kill_time = kill_after_sec > 0.0 and (not kill_gate_checked) and (elapsed >= kill_after_sec)
        do_eval = (args.eval_every_sec > 0 and (now - last_eval_t >= args.eval_every_sec)) or hit_kill_time
        if do_eval:
            ev = evaluate_live_spec_engine(teacher, draft_model, tokenizer, slab_dir)
            r_tpv = float(ev.get("raw_linear_tpv", 1.0))
            e_tpv = float(ev.get("eco_tree_tpv", ev.get("mean_tpv", 1.0)))
            print(
                f"[ZeroMoE-Eval @ step={step} | {elapsed / 60.0:.1f}m] "
                f"raw_linear_tpv={r_tpv:.3f} raw_top1_pos0..3={ev.get('raw_top1_pos0_to_3')} "
                f"eco_tree_tpv={e_tpv:.3f} raw_domains={ev.get('raw_domain_tpv')} "
                f"greedy_parity={ev['parity_passed']}/{ev['parity_tested']}",
                flush=True,
            )
            best_raw_tpv = max(best_raw_tpv, r_tpv)
            score_tpv = max(e_tpv, r_tpv) if stage == "trunk" else e_tpv
            if ev["parity_passed"] == ev["parity_tested"] and score_tpv >= best_tpv:
                best_tpv = score_tpv
                best_dir = save_atomic_checkpoint(
                    ckpt_root,
                    "best",
                    draft_model=draft_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    best_tpv=best_tpv,
                    streamer=streamer,  # type: ignore[arg-type]
                    extra_meta={"best_raw_tpv": best_raw_tpv, "stage": stage, "eval": ev},
                )
                if args.hf_ckpt_repo:
                    upload_threads.append(
                        _async_upload_to_hf(
                            best_dir, args.hf_ckpt_repo, f"best step={step} raw={r_tpv:.3f} eco={e_tpv:.3f}"
                        )
                    )
            last_eval_t = time.monotonic()

            if hit_kill_time:
                kill_gate_checked = True
                if best_raw_tpv < min_kill_raw_tpv:
                    kill_gate_triggered = True
                    print(
                        f"[ZeroMoE-Train] [KILL-GATE TRIGGERED] elapsed={elapsed / 60.0:.1f}m "
                        f"best_raw_tpv={best_raw_tpv:.3f} < min_kill_raw_tpv={min_kill_raw_tpv:.3f} "
                        "— stopping cleanly to save GPU units!",
                        flush=True,
                    )
                    return True
                print(
                    f"[ZeroMoE-Train] [KILL-GATE PASSED] elapsed={elapsed / 60.0:.1f}m "
                    f"best_raw_tpv={best_raw_tpv:.3f} >= {min_kill_raw_tpv:.3f} — continuing full run!",
                    flush=True,
                )

        if (args.ckpt_every_sec > 0 and (now - last_ckpt_t >= args.ckpt_every_sec)) or (
            args.ckpt_every_steps > 0 and (step % args.ckpt_every_steps == 0)
        ):
            saved_latest = save_atomic_checkpoint(
                ckpt_root,
                "latest",
                draft_model=draft_model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                best_tpv=best_tpv,
                streamer=streamer,  # type: ignore[arg-type]
                extra_meta={"best_raw_tpv": best_raw_tpv, "stage": stage},
            )
            if args.hf_ckpt_repo:
                upload_threads.append(
                    _async_upload_to_hf(
                        saved_latest, args.hf_ckpt_repo, f"latest step={step} raw={best_raw_tpv:.3f}"
                    )
                )
            last_ckpt_t = time.monotonic()
        return False

    try:
        while step < args.max_steps and (time.monotonic() - t_start) < max_sec and not kill_gate_triggered:
            n_anc = min(args.anchors_per_seq, max_valid_p)
            use_on_policy = (
                (args.on_policy_every > 0)
                and (teacher_batches > 0)
                and ((teacher_batches * student_passes) % args.on_policy_every < student_passes)
            )

            if student_passes == 1:
                # Streaming 1-pass mode (`v2` default): collect -> backward -> free per micro-batch (low HBM, 0 overfit)
                optimizer.zero_grad(set_to_none=True)
                accum_ok = True
                step_m_list: list[DraftLossMetrics] = []
                for g_idx in range(args.grad_accum):
                    pre_anc = (
                        _make_perm(0)[:, :n_anc]
                        if (cfg.use_gdn_state_reader and len(cfg.gdn_layer_ids) > 0)
                        else None
                    )
                    tapped_ctx, seq_embs, norm_h, router_topk, op_start, gdn_st = _fetch_microbatch(
                        use_on_policy, g_idx, anc_override=pre_anc
                    )
                    anc_idx = pre_anc if pre_anc is not None else _make_perm(op_start)[:, :n_anc]
                    loss, m_step = _compute_loss(
                        tapped_ctx, seq_embs, norm_h, router_topk, anc_idx, step, gdn_states=gdn_st
                    )
                    if not torch.isfinite(loss):
                        print(f"[ZeroMoE-Train] Warning: non-finite loss at step={step}; skipping batch.", flush=True)
                        accum_ok = False
                        del tapped_ctx, seq_embs, norm_h, router_topk, gdn_st
                        break
                    (loss / float(args.grad_accum)).backward()
                    step_m_list.append(m_step)
                    draft_targets_processed += args.micro_batch * n_anc * k_draft
                    del tapped_ctx, seq_embs, norm_h, router_topk, gdn_st, loss

                if not accum_ok or not step_m_list:
                    optimizer.zero_grad(set_to_none=True)
                    continue
                torch.nn.utils.clip_grad_norm_(draft_model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                step += 1
                if _post_step_housekeeping(step_m_list):
                    break
            else:
                batch_cache = [_fetch_microbatch(use_on_policy, g_idx) for g_idx in range(args.grad_accum)]
                perms_per_g = [_make_perm(op_start) for *_rest, op_start, _gs in batch_cache]
                for pass_idx in range(student_passes):
                    if step >= args.max_steps or (time.monotonic() - t_start) >= max_sec or kill_gate_triggered:
                        break
                    optimizer.zero_grad(set_to_none=True)
                    accum_ok = True
                    step_m_list = []
                    for g_idx, (tapped_ctx, seq_embs, norm_h, router_topk, _op_s, _gs) in enumerate(batch_cache):
                        perm_b = perms_per_g[g_idx]
                        start_col = (pass_idx * n_anc) % max_valid_p
                        cols = (torch.arange(n_anc, device=device) + start_col) % max_valid_p
                        anc_idx = perm_b[:, cols]
                        loss, m_step = _compute_loss(tapped_ctx, seq_embs, norm_h, router_topk, anc_idx, step)
                        if not torch.isfinite(loss):
                            print(
                                f"[ZeroMoE-Train] Warning: non-finite loss at step={step}; skipping batch.",
                                flush=True,
                            )
                            accum_ok = False
                            break
                        (loss / float(args.grad_accum)).backward()
                        step_m_list.append(m_step)
                        draft_targets_processed += args.micro_batch * n_anc * k_draft
                    if not accum_ok or not step_m_list:
                        optimizer.zero_grad(set_to_none=True)
                        continue
                    torch.nn.utils.clip_grad_norm_(draft_model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    step += 1
                    if _post_step_housekeeping(step_m_list):
                        break
                del batch_cache
    finally:
        streamer.close()

    # Final evaluation + final export (skip if kill-gate already evaluated & halted)
    final_ev = (
        evaluate_live_spec_engine(teacher, draft_model, tokenizer, slab_dir)
        if (not args.skip_final_eval and not kill_gate_triggered)
        else {}
    )
    if final_ev:
        r_tpv_f = float(final_ev.get("raw_linear_tpv", 1.0))
        e_tpv_f = float(final_ev.get("eco_tree_tpv", final_ev.get("mean_tpv", 1.0)))
        best_raw_tpv = max(best_raw_tpv, r_tpv_f)
        score_f = max(e_tpv_f, r_tpv_f) if stage == "trunk" else e_tpv_f
        if final_ev.get("parity_passed") == final_ev.get("parity_tested") and score_f >= best_tpv:
            best_tpv = score_f
            save_atomic_checkpoint(
                ckpt_root,
                "best",
                draft_model=draft_model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                best_tpv=best_tpv,
                streamer=streamer,
                extra_meta={"best_raw_tpv": best_raw_tpv, "stage": stage, "eval": final_ev},
            )

    final_latest = save_atomic_checkpoint(
        ckpt_root,
        "latest",
        draft_model=draft_model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=step,
        best_tpv=best_tpv,
        streamer=streamer,
        extra_meta={
            "best_raw_tpv": best_raw_tpv,
            "stage": stage,
            "kill_gate_triggered": kill_gate_triggered,
            "final_eval": final_ev,
        },
    )
    if args.hf_ckpt_repo:
        upload_threads.append(
            _async_upload_to_hf(final_latest, args.hf_ckpt_repo, f"final step={step} raw={best_raw_tpv:.3f}")
        )

    best_export_src = (
        (ckpt_root / "best") if (ckpt_root / "best" / ZMOE_DRAFT_WEIGHTS_FILENAME).exists() else final_latest
    )
    shutil.copy2(best_export_src / ZMOE_DRAFT_CONFIG_FILENAME, slab_dir / ZMOE_DRAFT_CONFIG_FILENAME)
    shutil.copy2(best_export_src / ZMOE_DRAFT_WEIGHTS_FILENAME, slab_dir / ZMOE_DRAFT_WEIGHTS_FILENAME)

    if args.hf_final_repo and not kill_gate_triggered:
        pub_dir = ckpt_root / "public_release"
        pub_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_export_src / ZMOE_DRAFT_CONFIG_FILENAME, pub_dir / ZMOE_DRAFT_CONFIG_FILENAME)
        shutil.copy2(best_export_src / ZMOE_DRAFT_WEIGHTS_FILENAME, pub_dir / ZMOE_DRAFT_WEIGHTS_FILENAME)
        (pub_dir / "eval_report.json").write_text(
            json.dumps(
                {"step": step, "best_tpv": best_tpv, "best_raw_tpv": best_raw_tpv, "final_eval": final_ev}, indent=2
            )
            + "\n",
            encoding="utf-8",
        )
        upload_threads.append(
            _async_upload_to_hf(
                pub_dir,
                args.hf_final_repo,
                f"Release ZeroMoE-Draft v{cfg.version} (raw={best_raw_tpv:.3f}, eco={best_tpv:.3f})",
                private=False,
            )
        )

    for th in upload_threads:
        th.join(timeout=180.0)

    summary = {
        "final_step": step,
        "stage": stage,
        "best_tpv": best_tpv,
        "best_raw_tpv": best_raw_tpv,
        "kill_gate_triggered": kill_gate_triggered,
        "final_eval": final_ev,
        "last_loss": last_metrics.total_loss if last_metrics else None,
        "router_recall_at_16": last_metrics.router_recall_at_16 if last_metrics else None,
    }
    print(f"[ZeroMoE-Train] COMPLETE: {json.dumps(summary)}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train standalone ZeroMoE-Draft v2 on H100/A100 CUDA")
    p.add_argument("--slab-dir", required=True, help="Path to target .zmoe slab directory")
    p.add_argument("--ckpt-dir", required=True, help="Local checkpoint directory")
    p.add_argument("--hf-ckpt-repo", default="", help="Private HF repo for 15-min atomic checkpoints")
    p.add_argument("--hf-final-repo", default="", help="Public HF repo for final best ZeroMoE-Draft release")
    p.add_argument("--corpus-jsonl", default="", help="Local JSONL file with on-policy teacher trajectories")
    p.add_argument("--hf-corpus-repo", default="", help="HF dataset repo with onpolicy_corpus.jsonl")
    p.add_argument("--teacher-profile", default="L", help="Teacher profile (`L` exact 4-bit on 80GB H100/A100)")
    p.add_argument("--device", default="", help="Torch device override")
    p.add_argument("--resume", action="store_true", help="Resume from local or remote latest checkpoint")
    p.add_argument("--stage", choices=["trunk", "joint"], default="trunk", help="Two-stage training: trunk -> joint")
    p.add_argument("--legacy-v1-loss", action="store_true", help="Use legacy v1 FR-subset soft KL loss")
    p.add_argument("--hard-ce-weight", type=float, default=0.70, help="Hard CE weight in v2 full-vocab loss")
    p.add_argument("--kl-temp", type=float, default=0.50, help="Sharpened top-K KL temperature in v2 loss")
    p.add_argument("--top-k-kl", type=int, default=64, help="Top-K teacher logits for sharpened KL in v2 loss")
    p.add_argument("--vocab-chunk-size", type=int, default=512, help="Chunk size for full-vocab projection (<1 GiB)")
    p.add_argument("--per-tap-norm", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--use-gdn-state-reader",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable ReaDy (arXiv:2610.20503) recurrent GDN state summary reader",
    )
    p.add_argument("--gdn-state-rank", type=int, default=64, help="Low-rank projection dim for GDN state reader")
    p.add_argument("--kill-after-min", type=float, default=45.0, help="Hard kill-gate check time in minutes (0=off)")
    p.add_argument("--min-kill-raw-tpv", type=float, default=2.5, help="Minimum held-out raw_linear_tpv at kill-gate")
    p.add_argument("--max-hours", type=float, default=9.0)
    p.add_argument("--max-steps", type=int, default=40000)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--anchors-per-seq", type=int, default=192)
    p.add_argument("--student-passes-per-batch", type=int, default=1)
    p.add_argument("--on-policy-every", type=int, default=0)
    p.add_argument("--on-policy-gen-tokens", type=int, default=128)
    p.add_argument("--block-size", type=int, default=12)
    p.add_argument("--d-model", type=int, default=2048)
    p.add_argument("--d-ff", type=int, default=6144)
    p.add_argument("--n-layers", type=int, default=5)
    p.add_argument("--n-q-heads", type=int, default=16)
    p.add_argument("--n-kv-heads", type=int, default=4)
    p.add_argument("--weaver-dim", type=int, default=768)
    p.add_argument("--weaver-ff", type=int, default=2048)
    p.add_argument("--weaver-layers", type=int, default=2)
    p.add_argument("--weaver-heads", type=int, default=6)
    p.add_argument("--router-rank", type=int, default=192)
    p.add_argument("--top-c", type=int, default=128)
    p.add_argument("--fr-vocab-size", type=int, default=0, help="0 = full target vocab (248,320 for Qwen4)")
    p.add_argument("--ckpt-every-sec", type=int, default=900)
    p.add_argument("--ckpt-every-steps", type=int, default=0)
    p.add_argument("--eval-every-sec", type=int, default=900)
    p.add_argument("--log-every-steps", type=int, default=10)
    p.add_argument("--skip-final-eval", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
