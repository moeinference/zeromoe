"""Zero-sync MoE-Spec expert budgeting & ExpertFlow residency-aware overlap scoring (CUDA-Graph safe)."""

from __future__ import annotations

from typing import Any

from zeromoe.kernels import HAS_MLX, HAS_TORCH

if HAS_TORCH:
    import torch
if HAS_MLX:
    pass


def apply_expert_budget_torch(
    topk_ids: Any,
    topk_weights: Any,
    num_experts: int,
    budget: int,
    *,
    resident_mask: Any | None = None,
    resident_bonus: float = 0.25,
    min_verify_tokens: int = 2,
    preserve_token_alpha: bool = True,
) -> tuple[Any, Any]:
    """Enforce a zero-sync layer-wise top-`budget` expert cap during `M >= 2` speculative verification.

    Strictly zero-sync (no `.item()`, no dynamic control flow) so it captures inside `FULL CUDA Graph`.
    Dropped slots receive sentinel ID `-1` and weight `0.0`; each token keeps at least its argmax expert.
    When `preserve_token_alpha=True` (Watch Your Norms, arXiv:2612.13386), kept weights retain their
    original full-top-k router normalization (`sum(kept) = token-alpha <= 1.0`) without post-drop inflation.
    """
    m, _k = topk_ids.shape
    if m < min_verify_tokens or budget <= 0 or budget >= num_experts:
        return topk_ids, topk_weights

    device = topk_ids.device
    orig_w_dtype = topk_weights.dtype

    valid = (topk_ids >= 0) & (topk_ids < num_experts)
    safe_ids = topk_ids.clamp(0, num_experts - 1).to(torch.int64)
    w_f32 = torch.where(valid, topk_weights.to(torch.float32), torch.zeros_like(topk_weights, dtype=torch.float32))

    # Aggregate total routing probability mass per expert across all M verification tokens
    expert_scores = torch.zeros((num_experts,), dtype=torch.float32, device=device)
    expert_scores.scatter_add_(0, safe_ids.reshape(-1), w_f32.reshape(-1))

    if resident_mask is not None:
        rm = resident_mask.to(device=device, dtype=torch.float32)
        expert_scores = expert_scores * (1.0 + float(resident_bonus) * rm)

    top_b_idx = torch.topk(expert_scores, k=int(budget), dim=0, sorted=False).indices
    keep_expert = torch.zeros((num_experts,), dtype=torch.bool, device=device)
    keep_expert.scatter_(0, top_b_idx, True)

    slot_keep = keep_expert[safe_ids] & valid
    kept_w = torch.where(slot_keep, w_f32, torch.zeros_like(w_f32))
    row_sum = kept_w.sum(dim=-1, keepdim=True)

    zero_mass = row_sum <= 0.0
    argmax_col = w_f32.argmax(dim=-1, keepdim=True)
    fallback_mask = torch.zeros_like(slot_keep).scatter_(1, argmax_col, True) & valid
    final_keep = torch.where(zero_mass, fallback_mask, slot_keep)
    final_w_raw = torch.where(final_keep, w_f32, torch.zeros_like(w_f32))
    if preserve_token_alpha:
        out_w = final_w_raw
    else:
        final_sum = final_w_raw.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        out_w = torch.where(final_keep, final_w_raw / final_sum, torch.zeros_like(final_w_raw))

    masked_ids = torch.where(final_keep, topk_ids, torch.full_like(topk_ids, -1))
    return masked_ids, out_w.to(orig_w_dtype)


def score_draft_overlap_torch(draft_expert_ids: Any, base_expert_mask: Any) -> Any:
    """Count how many *new* experts each draft candidate pulls beyond `base_expert_mask` (`[C, K]` -> `[C]`)."""
    num_e = int(base_expert_mask.shape[0])
    valid = (draft_expert_ids >= 0) & (draft_expert_ids < num_e)
    safe = draft_expert_ids.clamp(0, num_e - 1).to(torch.int64)
    is_new = (~base_expert_mask[safe]) & valid
    return is_new.to(torch.int64).sum(dim=-1)
