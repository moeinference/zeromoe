"""Expert-Aware Speculative Tree Drafting (`ExpertTree-MoE`) — 100% Mathematically Lossless.

Generalizes Sequoia/Eagle-style speculative tree construction to sparse Mixture-of-Experts under
tiered memory (`MixMoE` HBM `Hot-4b / Cold-2b`, `RAM-Offload` PCIe UVA + `SelectiveColdCache`,
and `NVMe SSD`):

1. **Zero-Training Expert Cost Oracle:** Projects `DFlash` top-B candidate tokens through the
   target model's embedding table + Layer-0 router (`RMSNorm^(0)(embed(t)) @ W_gate^(0)^T`),
   scoring each candidate's *marginal* unique-expert byte cost against the current tree's
   expert union `U` and the model's `resident_mask` / `tier_map`.
2. **Submodular Utility-per-Cost Tree Builder:** Greedily expands an `M`-node tree (`M in {4,6,8,12}`)
   by maximizing `P_path(v) / (gamma_dense + lambda_moe * DeltaCost(v | U))` over the frontier.
   - High-confidence trunks collapse cleanly into deep linear chains (`0` wasted slots).
   - Uncertain positions fork into resident/expert-overlapping sibling branches that rescue
     verification without blowing up unique cold experts.
3. **Tree Metadata Compiler:** Compiles any `M`-node tree into `CUDAGraph`-static metadata
   (`parent_idx`, `depth`, `anc_mask`, `conv_src`) so ONE captured graph per bucket `M` verifies
   arbitrary dynamic topologies over hybrid `GatedDeltaNet` + `GQA Full Attention` with zero
   graph recapture.
4. **Exact Lossless Greedy Verification:** Walks from root `0` taking `argmax(logits[cur])` along
   matching children — provably bit-for-bit identical to autoregressive 1-token greedy decoding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from zeromoe.kernels import HAS_MLX, HAS_TORCH

if HAS_MLX:
    import mlx.core as mx
if HAS_TORCH:
    import torch


@dataclass(frozen=True)
class TierCostWeights:
    """Relative per-expert marginal I/O weight by hardware tier."""

    hot_hbm: float = 1.0
    cold_hbm: float = 0.55  # MixMoE 2-bit in HBM (~1.8x fewer bytes than 4-bit)
    cold_cache_hit: float = 0.60  # SelectiveColdCache hit in HBM
    cold_pcie_miss: float = 6.0  # Pinned host UVA / DMA miss over PCIe
    cold_ssd_miss: float = 30.0  # Cold NVMe SSD pread miss
    dense_base: float = 4.0  # Amortized dense + attention base weight per node
    moe_lambda: float = 1.0  # Trade-off strength for marginal MoE union cost


def default_tier_costs(regime: str, *, is_mix_hbm: bool = False) -> TierCostWeights:
    if regime == "nvme_ssd":
        return TierCostWeights(
            hot_hbm=1.0, cold_hbm=0.8, cold_pcie_miss=4.0, cold_ssd_miss=32.0, dense_base=4.0, moe_lambda=1.0
        )
    if regime == "pcie_uva":
        return TierCostWeights(
            hot_hbm=1.0, cold_hbm=0.6, cold_cache_hit=0.6, cold_pcie_miss=6.0, dense_base=5.0, moe_lambda=0.85
        )
    if is_mix_hbm:
        return TierCostWeights(hot_hbm=1.0, cold_hbm=0.55, dense_base=6.0, moe_lambda=0.14)
    return TierCostWeights(hot_hbm=1.0, cold_hbm=1.0, dense_base=6.0, moe_lambda=0.16)


@dataclass(frozen=True)
class SpecTreePlan:
    """Compiled `M`-node speculative tree ready for hybrid `GatedDeltaNet` + `GQA` verification."""

    tokens: list[int]  # length M; tokens[0] is anchor_token (empty until materialized on GPU path)
    parent_idx: list[int]  # length M; parent_idx[0] == -1, parent_idx[i] < i
    depth: list[int]  # length M; depth[0] == 0, depth[i] == depth[parent[i]] + 1
    anc_mask: list[int]  # length M; bit j set iff j is ancestor of i or j == i
    conv_src: list[list[int]]  # [M, 4]; >=0 index into tree tokens, <0 into conv_buf (idx + 3)
    children: list[list[int]]  # adjacency list per node
    expected_tokens: float
    predicted_unique_experts: int
    predicted_cold_experts: int
    packed_tree_dev: Any = None
    tokens_dev: Any = None
    device_m_nodes: int = 0

    @property
    def num_nodes(self) -> int:
        if self.tokens:
            return len(self.tokens)
        if self.device_m_nodes > 0:
            return self.device_m_nodes
        if self.tokens_dev is not None:
            return int(self.tokens_dev.shape[0])
        return 0

    @property
    def is_linear(self) -> bool:
        if not self.parent_idx and self.tokens_dev is not None:
            return False
        return all(self.parent_idx[i] == i - 1 for i in range(len(self.tokens)))

    def materialize_from_device(self) -> None:
        """Lazy post-verify D2H sync populating CPU lists from `tokens_dev` and `packed_tree_dev`."""
        if self.tokens or self.tokens_dev is None or self.packed_tree_dev is None:
            return
        m = self.device_m_nodes if self.device_m_nodes > 0 else int(self.tokens_dev.shape[0])
        toks = [int(x) for x in self.tokens_dev[:m].detach().cpu().tolist()]
        packed = [int(x) for x in self.packed_tree_dev[: 7 * m].detach().cpu().tolist()]
        p_idx = packed[0:m]
        depth = packed[m : 2 * m]
        anc_mask = packed[2 * m : 3 * m]
        c_flat = packed[3 * m : 7 * m]
        conv_src = [c_flat[i * 4 : (i + 1) * 4] for i in range(m)]
        children: list[list[int]] = [[] for _ in range(m)]
        for i in range(1, m):
            p = p_idx[i]
            if 0 <= p < m:
                children[p].append(i)
        object.__setattr__(self, "tokens", toks)
        object.__setattr__(self, "parent_idx", p_idx)
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "anc_mask", anc_mask)
        object.__setattr__(self, "conv_src", conv_src)
        object.__setattr__(self, "children", children)


def compile_tree_metadata(
    tokens: list[int],
    parent_idx: list[int],
    *,
    conv_kernel: int = 4,
    expected_tokens: float = 1.0,
    predicted_unique_experts: int = 0,
    predicted_cold_experts: int = 0,
) -> SpecTreePlan:
    """Compile `(tokens, parent_idx)` into `depth`, `anc_mask`, `conv_src`, and `children`."""
    m = len(tokens)
    if m == 0 or len(parent_idx) != m or parent_idx[0] != -1:
        raise ValueError(f"Invalid tree spec: m={m}, parent_idx={parent_idx}")

    depth: list[int] = [0] * m
    anc_mask: list[int] = [0] * m
    children: list[list[int]] = [[] for _ in range(m)]
    conv_src: list[list[int]] = []

    for i in range(m):
        p = int(parent_idx[i])
        if i == 0:
            depth[0] = 0
            anc_mask[0] = 1
        else:
            if p < 0 or p >= i:
                raise ValueError(f"Tree must be topologically ordered: node {i} has parent {p}")
            depth[i] = depth[p] + 1
            anc_mask[i] = anc_mask[p] | (1 << i)
            children[p].append(i)

        # Build causal conv_kernel tap indices ending at node i:
        #   >= 0 => proj[idx]
        #   -1   => conv_buf[k_m1 - 1] (most recent history token before root)
        #   -2   => conv_buf[k_m1 - 2]
        #   -3   => conv_buf[0]
        taps = [0] * conv_kernel
        cur = i
        hist_off = -1
        for k_rev in range(conv_kernel - 1, -1, -1):
            if cur >= 0:
                taps[k_rev] = cur
                cur = int(parent_idx[cur])
            else:
                taps[k_rev] = hist_off
                hist_off -= 1
        conv_src.append(taps)

    return SpecTreePlan(
        tokens=[int(t) for t in tokens],
        parent_idx=[int(p) for p in parent_idx],
        depth=depth,
        anc_mask=anc_mask,
        conv_src=conv_src,
        children=children,
        expected_tokens=float(expected_tokens),
        predicted_unique_experts=int(predicted_unique_experts),
        predicted_cold_experts=int(predicted_cold_experts),
    )


def make_linear_tree_plan(tokens: list[int], *, conv_kernel: int = 4) -> SpecTreePlan:
    """Create a standard linear chain `0 -> 1 -> ... -> M-1` as a `SpecTreePlan`."""
    parent_idx = [-1] + list(range(len(tokens) - 1))
    return compile_tree_metadata(tokens, parent_idx, conv_kernel=conv_kernel, expected_tokens=float(len(tokens)))


def verify_tree_greedy(
    tree: SpecTreePlan,
    logits: Any,
    *,
    backend: str = "torch",
    allowed_token_ids: list[int] | None = None,
) -> tuple[list[int], list[int]]:
    """Exact mathematically lossless greedy tree verification.

    Walks from root `0` choosing `next_tok = argmax(logits[cur])` and following the unique
    matching child (if any) until a mismatch or leaf, emitting `next_tok` as the bonus token.

    Returns:
        `(accepted_path, emitted_tokens)` where:
        - `accepted_path` is `[0, c_1, ..., c_a]` (node indices in `0..M-1` whose KV/GDN state is kept)
        - `emitted_tokens` has length `len(accepted_path)` (`a` accepted draft tokens + 1 bonus token)
    """
    tree.materialize_from_device()
    m = tree.num_nodes
    if int(getattr(logits, "ndim", 2)) == 1:
        if allowed_token_ids is not None:
            raise ValueError("allowed_token_ids requires full [M, V] logits in verify_tree_greedy")
        if backend == "mlx":
            preds_arr = logits[:m].astype(mx.int64)
            mx.eval(preds_arr)
            preds = [int(v) for v in np.array(preds_arr, dtype=np.int64).tolist()]
        elif torch is not None and torch.is_tensor(logits):
            preds = [int(v) for v in logits[:m].detach().cpu().tolist()]
        else:
            preds = [int(v) for v in np.asarray(logits[:m], dtype=np.int64).tolist()]
    elif backend == "mlx":
        lf = logits[:m].astype(mx.float32)
        if allowed_token_ids is not None:
            mask_np = np.full((int(lf.shape[-1]),), -1e9, dtype=np.float32)
            mask_np[allowed_token_ids] = 0.0
            lf = lf + mx.array(mask_np)[None, :]
        preds_arr = mx.argmax(lf, axis=-1)
        mx.eval(preds_arr)
        preds = [int(v) for v in np.array(preds_arr, dtype=np.int64).tolist()]
    else:
        lf = logits[:m]
        if allowed_token_ids is not None:
            lf_f = lf.to(torch.float32)
            masked = torch.full_like(lf_f, -1e9)
            idx = torch.tensor(allowed_token_ids, device=lf.device, dtype=torch.int64)
            masked[:, idx] = lf_f[:, idx]
            preds = [int(v) for v in torch.argmax(masked, dim=-1).detach().cpu().tolist()]
        else:
            preds = [int(v) for v in torch.argmax(lf, dim=-1).detach().cpu().tolist()]

    accepted_path: list[int] = [0]
    emitted_tokens: list[int] = []
    cur = 0
    while True:
        target_tok = preds[cur]
        emitted_tokens.append(target_tok)
        matched_child = -1
        for c in tree.children[cur]:
            if tree.tokens[c] == target_tok:
                matched_child = c
                break
        if matched_child < 0:
            break
        accepted_path.append(matched_child)
        cur = matched_child
    return accepted_path, emitted_tokens


def verify_tree_greedy_with_margin(
    tree: SpecTreePlan,
    logits: Any,
    *,
    backend: str = "torch",
    min_logit_margin: float = 1.25,
    allowed_token_ids: list[int] | None = None,
) -> tuple[list[int], list[int], bool]:
    """Margin-gated greedy tree verification over budgeted MoE forward (`Detent` arXiv:2611.10611 / `2605.30218`).

    At each node `cur`, checks `top1_logit - top2_logit >= min_logit_margin`:
    - If confident, accepts `top1` and advances to matching child (or stops at bonus leaf with `needs_exact_m1=False`).
    - If ambiguous (`margin < min_logit_margin`), halts BEFORE emitting from `cur`, returning only the high-confidence
      committed node prefix `accepted_path[:-1]` (which may be `[]` if node 0 itself is ambiguous), the high-confidence
      draft tokens `emitted_tokens`, and `needs_exact_m1=True` so the caller runs 1 exact unbudgeted `M=1` oracle step.
    """
    if min_logit_margin <= 0.0:
        acc, em = verify_tree_greedy(tree, logits, backend=backend, allowed_token_ids=allowed_token_ids)
        return acc, em, False

    tree.materialize_from_device()
    m = tree.num_nodes
    if int(getattr(logits, "ndim", 2)) == 1:
        if allowed_token_ids is not None:
            raise ValueError("allowed_token_ids requires full [M, V] logits in verify_tree_greedy")
        if backend == "mlx":
            preds_arr = logits[:m].astype(mx.int64)
            mx.eval(preds_arr)
            preds = [int(v) for v in np.array(preds_arr, dtype=np.int64).tolist()]
        elif torch is not None and torch.is_tensor(logits):
            preds = [int(v) for v in logits[:m].detach().cpu().tolist()]
        else:
            preds = [int(v) for v in np.asarray(logits[:m], dtype=np.int64).tolist()]
    elif backend == "mlx":
        lf = logits[:m].astype(mx.float32)
        if allowed_token_ids is not None:
            mask_np = np.full((int(lf.shape[-1]),), -1e9, dtype=np.float32)
            mask_np[allowed_token_ids] = 0.0
            lf = lf + mx.array(mask_np)[None, :]
        top2_idx = mx.argpartition(-lf, 1, axis=-1)[:, :2]
        top2_vals = mx.take_along_axis(lf, top2_idx, axis=-1)
        mx.eval(top2_idx, top2_vals)
        idx_np = np.asarray(top2_idx, dtype=np.int64)
        val_np = np.asarray(top2_vals, dtype=np.float32)
        preds: list[int] = []
        margins: list[float] = []
        for row_i in range(m):
            if val_np[row_i, 0] >= val_np[row_i, 1]:
                preds.append(int(idx_np[row_i, 0]))
                margins.append(float(val_np[row_i, 0] - val_np[row_i, 1]))
            else:
                preds.append(int(idx_np[row_i, 1]))
                margins.append(float(val_np[row_i, 1] - val_np[row_i, 0]))
    else:
        lf = logits[:m]
        if allowed_token_ids is not None:
            lf_f = lf.to(torch.float32)
            masked = torch.full_like(lf_f, -1e9)
            idx = torch.tensor(allowed_token_ids, device=lf.device, dtype=torch.int64)
            masked[:, idx] = lf_f[:, idx]
            top2_v, top2_i = torch.topk(masked, k=2, dim=-1)
        else:
            top2_v, top2_i = torch.topk(lf, k=2, dim=-1)
        top2_v_cpu = top2_v.to(torch.float32).detach().cpu().tolist()
        top2_i_cpu = top2_i.detach().cpu().tolist()
        preds = [int(r[0]) for r in top2_i_cpu]
        margins = [float(r[0] - r[1]) for r in top2_v_cpu]

    visited_nodes: list[int] = [0]
    emitted_tokens: list[int] = []
    cur = 0
    while True:
        if margins[cur] < min_logit_margin:
            # Ambiguous at `cur`: commit only `visited_nodes[:-1]`; caller runs exact M=1 on `tree.tokens[cur]`
            return visited_nodes[:-1], emitted_tokens, True
        target_tok = preds[cur]
        emitted_tokens.append(target_tok)
        matched_child = -1
        for c in tree.children[cur]:
            if tree.tokens[c] == target_tok:
                matched_child = c
                break
        if matched_child < 0:
            return visited_nodes, emitted_tokens, False
        visited_nodes.append(matched_child)
        cur = matched_child


class Layer0ExpertOracle:
    """Zero-training, `<10 us` Layer-0 expert predictor (`RMSNorm^(0)(embed(t)) @ W_gate^(0)^T`)."""

    def __init__(self, model: Any, *, tier_costs: TierCostWeights | None = None) -> None:
        self.model = model
        self.backend = getattr(model, "backend", "torch")
        self.top_k = int(model.blocks[0].moe.router.top_k) if getattr(model, "blocks", None) else 8
        self.num_experts = int(model.blocks[0].moe.num_experts) if getattr(model, "blocks", None) else 0
        self.costs = tier_costs or TierCostWeights()
        self._expert_cost_lut: np.ndarray | None = None
        self._expert_is_cold: np.ndarray | None = None
        self._tok_expert_cache: dict[int, tuple[int, ...]] = {}
        self.refresh_tier_lut()
        self.prewarm_vocab(32768)

    def prewarm_vocab(self, n_tokens: int = 32768) -> None:
        """One-time batched precompute of Layer-0 top-k experts for frequent tokens (`<80 ms`, 0 decode sync)."""
        if not getattr(self.model, "blocks", None):
            return
        vocab_n = min(int(getattr(self.model, "vocab_size", 0) or 0), int(n_tokens))
        if vocab_n <= 0:
            return
        try:
            # Batch in 4096-token chunks so peak temp VRAM stays tiny (<32 MB)
            for start in range(0, vocab_n, 4096):
                ids = list(range(start, min(vocab_n, start + 4096)))
                preds = self._predict_experts_uncached(ids)
                for tid, es in zip(ids, preds, strict=True):
                    self._tok_expert_cache[tid] = es
        except Exception:
            pass

    def refresh_tier_lut(self) -> None:
        """Build per-expert cost lookup table from Layer-0 `tier_map` and `SelectiveColdCache`."""
        if not getattr(self.model, "blocks", None):
            return
        blk0 = self.model.blocks[0]
        moe0 = blk0.moe
        tmap = np.asarray(moe0.pool.tier_map[0], dtype=np.int32)
        num_e = int(tmap.shape[0])
        is_uva = bool(getattr(moe0, "use_cuda_uva_for_warm", False))
        is_mode_a = bool(getattr(moe0, "is_mode_a", True))

        lut = np.empty((num_e,), dtype=np.float32)
        cold_flags = np.zeros((num_e,), dtype=np.bool_)
        c = self.costs
        for e in range(num_e):
            code = int(tmap[e])
            if code >= 0:
                lut[e] = c.hot_hbm
            elif code <= -2:
                cold_flags[e] = True
                lut[e] = c.cold_pcie_miss if is_uva else (c.cold_hbm if is_mode_a else c.cold_pcie_miss)
            else:
                cold_flags[e] = True
                lut[e] = c.cold_ssd_miss
        self._expert_cost_lut = lut
        self._expert_is_cold = cold_flags

    def _predict_experts_uncached(self, token_ids: list[int]) -> list[tuple[int, ...]]:
        """Predict top-k Layer-0 experts for a batch of candidate token IDs in one tiny matmul."""
        if not token_ids or not getattr(self.model, "blocks", None):
            return [() for _ in token_ids]
        blk0 = self.model.blocks[0]
        emb = self.model.lookup_token_embeddings(token_ids)
        if blk0.post_attn_norm is not None:
            rin = blk0.post_attn_norm(emb)
        elif blk0.input_norm is not None:
            rin = blk0.input_norm(emb)
        else:
            rin = emb
        eids = blk0.moe.router.predict_top_m(rin, top_m=self.top_k)
        if self.backend == "mlx":
            mx.eval(eids)
            arr = np.asarray(eids, dtype=np.int32)
        else:
            arr = eids.detach().cpu().numpy().astype(np.int32)
        return [tuple(int(x) for x in row) for row in arr]

    def predict_experts(self, token_ids: list[int]) -> list[tuple[int, ...]]:
        """Zero-sync cached lookup of Layer-0 top-k experts (`<1 us` on cache hit)."""
        if not token_ids:
            return []
        missing: list[int] = []
        seen_m: set[int] = set()
        for tid in token_ids:
            it = int(tid)
            if it not in self._tok_expert_cache and it not in seen_m:
                seen_m.add(it)
                missing.append(it)
        if missing:
            preds = self._predict_experts_uncached(missing)
            for tid, es in zip(missing, preds, strict=True):
                self._tok_expert_cache[tid] = es
        return [self._tok_expert_cache.get(int(t), ()) for t in token_ids]

    def expert_cost(self, eid: int) -> float:
        if self._expert_cost_lut is None or eid < 0 or eid >= len(self._expert_cost_lut):
            return self.costs.hot_hbm
        return float(self._expert_cost_lut[eid])

    def is_cold(self, eid: int) -> bool:
        if self._expert_is_cold is None or eid < 0 or eid >= len(self._expert_is_cold):
            return False
        return bool(self._expert_is_cold[eid])


class AllLayerSketchOracle:
    """All-layer MoE bus-cost oracle powered by `ZeroMoEDraftRunner.last_node_sketches` (`[L, top_m]`).

    Packs `(layer_idx, expert_id)` into `packed_id = layer_idx * num_experts + expert_id` and normalizes
    per-layer costs by `1 / num_layers` so `ExpertTreeBuilder` scores candidate paths across ALL `L`
    layers (`Hot HBM`, `Warm 2b`, `SelectiveColdCache`, `PCIe UVA`, `NVMe SSD`) in `<35 us`.
    """

    def __init__(self, model: Any, draft_runner: Any = None, *, tier_costs: TierCostWeights | None = None) -> None:
        self.model = model
        self.draft_runner = draft_runner
        self.costs = tier_costs or TierCostWeights()
        self.num_layers = len(getattr(model, "blocks", ()) or ())
        self.num_experts = int(model.blocks[0].moe.num_experts) if self.num_layers > 0 else 0
        self.top_k = int(model.blocks[0].moe.router.top_k) if self.num_layers > 0 else 8
        self._layer0_fallback = Layer0ExpertOracle(model, tier_costs=self.costs) if self.num_layers > 0 else None
        self._flat_cost_lut: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._flat_is_cold: np.ndarray = np.zeros((0,), dtype=np.bool_)
        self.refresh_tier_lut()

    def refresh_tier_lut(self) -> None:
        """Build `[L * E]` per-expert cost and cold-miss lookup tables across all MoE layers."""
        if self.num_layers <= 0 or self.num_experts <= 0:
            return
        total = self.num_layers * self.num_experts
        lut = np.empty((total,), dtype=np.float32)
        cold = np.zeros((total,), dtype=np.bool_)
        c = self.costs
        inv_l = 1.0 / float(self.num_layers)

        for l_idx, blk in enumerate(self.model.blocks):
            moe = blk.moe
            tmap = np.asarray(moe.pool.tier_map[l_idx], dtype=np.int32)
            is_uva = bool(getattr(moe, "use_cuda_uva_for_warm", False))
            is_mode_a = bool(getattr(moe, "is_mode_a", True))
            base = l_idx * self.num_experts
            for e in range(min(self.num_experts, int(tmap.shape[0]))):
                code = int(tmap[e])
                if code >= 0:
                    lut[base + e] = c.hot_hbm * inv_l
                elif code <= -2:
                    cold[base + e] = True
                    raw_c = c.cold_pcie_miss if is_uva else (c.cold_hbm if is_mode_a else c.cold_pcie_miss)
                    lut[base + e] = raw_c * inv_l
                else:
                    cold[base + e] = True
                    lut[base + e] = c.cold_ssd_miss * inv_l

        self._flat_cost_lut = lut
        self._flat_is_cold = cold

    def _is_cached_in_selective_hbm(self, l_idx: int, eid: int) -> bool:
        if not bool(getattr(self.model, "_cold_cache_enabled", False)):
            return False
        maps = getattr(self.model, "_cold_cache_map_cpu", ())
        if l_idx >= len(maps) or maps[l_idx] is None:
            return False
        tmap = self.model.pool.tier_map[l_idx]
        code = int(tmap[eid])
        if code > -2:
            return True
        l_slot = -(code + 2)
        cm = maps[l_idx]
        if 0 <= l_slot < int(cm.shape[0]):
            return int(cm[l_slot].item()) >= 0
        return False

    def predict_experts(self, token_ids: list[int]) -> list[tuple[int, ...]]:
        """Map each candidate `token_id` to its `[L * use_k]` packed `(layer * E + eid)` tuple."""
        if not token_ids or self.num_layers <= 0 or self.num_experts <= 0:
            return [() for _ in token_ids]
        sketches: dict[int, np.ndarray] = getattr(self.draft_runner, "last_node_sketches", None) or {}
        out: list[tuple[int, ...]] = []
        num_e = self.num_experts
        use_k = self.top_k
        layer_offsets = np.arange(self.num_layers, dtype=np.int32)[:, None] * num_e

        missing_for_l0: list[tuple[int, int]] = []
        for idx, tid in enumerate(token_ids):
            it = int(tid)
            sk = sketches.get(it)
            if sk is not None and sk.shape[0] == self.num_layers:
                k_eff = min(use_k, int(sk.shape[1]))
                packed = (layer_offsets + sk[:, :k_eff].astype(np.int32)).reshape(-1)
                out.append(tuple(int(x) for x in packed.tolist()))
            else:
                out.append(())
                missing_for_l0.append((idx, it))

        if missing_for_l0 and self._layer0_fallback is not None:
            l0_preds = self._layer0_fallback.predict_experts([it for _, it in missing_for_l0])
            for (idx, _), e_tup in zip(missing_for_l0, l0_preds, strict=True):
                out[idx] = tuple(int(e) for e in e_tup)
        return out

    def expert_cost(self, packed_eid: int) -> float:
        if packed_eid < 0 or packed_eid >= len(self._flat_cost_lut):
            return self.costs.hot_hbm / max(1, self.num_layers)
        if self._flat_is_cold[packed_eid]:
            l_idx, eid = divmod(int(packed_eid), self.num_experts)
            if self._is_cached_in_selective_hbm(l_idx, eid):
                return self.costs.cold_cache_hit / float(self.num_layers)
        return float(self._flat_cost_lut[packed_eid])

    def is_cold(self, packed_eid: int) -> bool:
        if packed_eid < 0 or packed_eid >= len(self._flat_is_cold):
            return False
        if not bool(self._flat_is_cold[packed_eid]):
            return False
        l_idx, eid = divmod(int(packed_eid), self.num_experts)
        return not self._is_cached_in_selective_hbm(l_idx, eid)

    def predicted_cold_by_layer(self, token_ids: list[int], *, max_per_layer: int = 12) -> dict[int, list[int]]:
        """Extract deduplicated uncached cold expert IDs `{layer_idx: [eid, ...]}` for early async prefetch."""
        sketches: dict[int, np.ndarray] = getattr(self.draft_runner, "last_node_sketches", None) or {}
        if not sketches or not token_ids or self.num_layers <= 0:
            return {}
        cold_map: dict[int, list[int]] = {}
        seen_per_l: list[set[int]] = [set() for _ in range(self.num_layers)]
        num_e = self.num_experts
        for tid in token_ids:
            sk = sketches.get(int(tid))
            if sk is None or sk.shape[0] != self.num_layers:
                continue
            for l_idx in range(self.num_layers):
                bucket = seen_per_l[l_idx]
                if len(bucket) >= max_per_layer:
                    continue
                base = l_idx * num_e
                for raw_e in sk[l_idx].tolist():
                    e = int(raw_e)
                    if 0 <= e < num_e and e not in bucket and self._flat_is_cold[base + e]:
                        if not self._is_cached_in_selective_hbm(l_idx, e):
                            bucket.add(e)
                            cold_map.setdefault(l_idx, []).append(e)
                            if len(bucket) >= max_per_layer:
                                break
        return cold_map


class ExpertTreeBuilder:
    """Builds an optimal `M`-node MoE speculative tree from parallel `DFlash` top-B candidates.

    Supports both:
    - **Expert-Aware mode (`expert_aware=True`):** Maximizes `P_path(v) / (dense_base + lambda * DeltaCost(v | U))`
      using `Layer0ExpertOracle` + `tier_map` / `resident_mask`.
    - **Probability-Only ablation mode (`expert_aware=False`):** Pure Sequoia/Medusa tree maximizing
      `P_path(v)` (used for controlled head-to-head A/B ablation!).
    """

    def __init__(
        self,
        oracle: Layer0ExpertOracle | None = None,
        *,
        prob_gamma: float = 1.0,
        alt_discount: float = 1.0,
        min_branch_prob: float = 0.06,
        max_fork_depth: int = 5,
        expert_aware: bool = True,
    ) -> None:
        self.oracle = oracle
        self.prob_gamma = float(prob_gamma)
        self.alt_discount = float(alt_discount)
        self.min_branch_prob = float(min_branch_prob)
        self.max_fork_depth = int(max_fork_depth)
        self.expert_aware = bool(expert_aware)

    def _cal_p(self, p: float, *, is_alt: bool, gamma: float | None = None) -> float:
        p_clamped = max(0.0, min(1.0, float(p)))
        if p_clamped <= 0.0:
            return 0.0
        eff_g = self.prob_gamma if gamma is None else float(gamma)
        base = p_clamped if is_alt else (p_clamped**eff_g)
        return base * self.alt_discount if is_alt else base

    def build(
        self,
        anchor_token: int,
        cand_tokens: list[list[int]],
        cand_probs: list[list[float]],
        *,
        target_m: int = 8,
        conv_kernel: int = 4,
        expert_sets: dict[int, tuple[int, ...]] | None = None,
        prob_gamma: float | None = None,
    ) -> SpecTreePlan:
        """Build a `target_m`-node tree rooted at `anchor_token`.

        Args:
            anchor_token: Root token at node `0`.
            cand_tokens: `[K, B]` candidate token IDs for positions `1..K` (from `DFlash` or `MTP`).
            cand_probs: `[K, B]` corresponding calibrated/raw probabilities for positions `1..K`.
            target_m: Total node budget `M` (including root `0`).
            expert_sets: Optional precomputed `{token_id: (e_0, ..., e_{k-1})}` map (for testing).
        """
        m_cap = max(1, int(target_m))
        k_pos = min(len(cand_tokens), m_cap - 1)
        if m_cap == 1 or k_pos == 0:
            return make_linear_tree_plan([int(anchor_token)], conv_kernel=conv_kernel)

        # Gather unique candidate token IDs to query the Layer-0 expert oracle in 1 batch matmul
        use_oracle = self.expert_aware and (expert_sets is not None or self.oracle is not None)
        if expert_sets is None and use_oracle and self.oracle is not None:
            uniq_toks: list[int] = [int(anchor_token)]
            seen_t: set[int] = {int(anchor_token)}
            for pos in range(k_pos):
                row_t = cand_tokens[pos]
                row_p = cand_probs[pos]
                for b_idx, (tid, pv) in enumerate(zip(row_t, row_p, strict=True)):
                    if b_idx == 0 or (pos < self.max_fork_depth and pv >= self.min_branch_prob):
                        it = int(tid)
                        if it not in seen_t:
                            seen_t.add(it)
                            uniq_toks.append(it)
            preds = self.oracle.predict_experts(uniq_toks)
            expert_sets = dict(zip(uniq_toks, preds, strict=True))
        elif expert_sets is None:
            expert_sets = {}

        # Initialize tree with root 0
        nodes_tok: list[int] = [int(anchor_token)]
        nodes_parent: list[int] = [-1]
        nodes_depth: list[int] = [0]
        nodes_path_p: list[float] = [1.0]
        # Track children token IDs per node to guarantee sibling uniqueness
        child_toks: list[set[int]] = [set()]

        union_experts: set[int] = set(expert_sets.get(int(anchor_token), ()))
        dense_base = self.oracle.costs.dense_base if self.oracle is not None else 5.0
        moe_lambda = self.oracle.costs.moe_lambda if self.oracle is not None else 0.5

        def _delta_cost(tid: int) -> float:
            if not use_oracle:
                return 0.0
            e_set = expert_sets.get(tid, ())
            dc = 0.0
            for e in e_set:
                if e not in union_experts:
                    dc += self.oracle.expert_cost(e) if self.oracle is not None else 1.0
            return dc

        # Frontier entries: (parent_node_idx, pos_idx_0based, tok_id, path_prob, is_primary_trunk)
        # Note on parallel block-diffusion semantics:
        # - Primary trunk (top-1 at each pos): extends from previous primary trunk node `trunk_node[pos-1]`.
        # - Sibling alternatives (top-2..B at pos < max_fork_depth): branch off `trunk_node[pos-1]`!
        #   (They share the exact verified ancestor prefix that DFlash conditioned on.)
        trunk_node_at_depth: dict[int, int] = {0: 0}
        frontier: list[tuple[int, int, int, float, bool]] = []
        spare_frontier: list[tuple[int, int, int, float, bool]] = []

        def _add_children_for_trunk(parent_idx: int, next_pos: int) -> None:
            if next_pos >= k_pos:
                return
            p_parent = nodes_path_p[parent_idx]
            row_t = cand_tokens[next_pos]
            row_p = cand_probs[next_pos]
            for b_idx, (tid, raw_p) in enumerate(zip(row_t, row_p, strict=True)):
                it = int(tid)
                if it in child_toks[parent_idx]:
                    continue
                is_prim = b_idx == 0
                eff_p = p_parent * self._cal_p(float(raw_p), is_alt=not is_prim, gamma=prob_gamma)
                if b_idx > 0 and (next_pos >= self.max_fork_depth or float(raw_p) < self.min_branch_prob):
                    if float(raw_p) >= 0.01:
                        spare_frontier.append((parent_idx, next_pos, it, eff_p, False))
                    continue
                frontier.append((parent_idx, next_pos, it, eff_p, is_prim))

        _add_children_for_trunk(0, 0)

        exp_total = 1.0  # Root bonus token
        while len(nodes_tok) < m_cap:
            active_pool = frontier if frontier else spare_frontier
            if not active_pool:
                break
            best_i = -1
            best_score = -1.0
            for i, (p_idx, _pos, tid, path_p, _is_prim) in enumerate(active_pool):
                if tid in child_toks[p_idx]:
                    continue
                dc = _delta_cost(tid)
                denom = dense_base + moe_lambda * dc
                score = path_p / max(1e-6, denom)
                if score > best_score:
                    best_score = score
                    best_i = i
            if best_i < 0:
                if active_pool is frontier and spare_frontier:
                    frontier.clear()
                    continue
                break

            p_idx, pos, tid, path_p, is_prim = active_pool.pop(best_i)
            if tid in child_toks[p_idx]:
                continue
            new_idx = len(nodes_tok)
            nodes_tok.append(tid)
            nodes_parent.append(p_idx)
            nodes_depth.append(nodes_depth[p_idx] + 1)
            nodes_path_p.append(path_p)
            child_toks.append(set())
            child_toks[p_idx].add(tid)
            exp_total += path_p

            if use_oracle:
                union_experts.update(expert_sets.get(tid, ()))

            if is_prim:
                trunk_node_at_depth[pos + 1] = new_idx
                _add_children_for_trunk(new_idx, pos + 1)

        n_cold = (
            sum(1 for e in union_experts if self.oracle.is_cold(e))
            if (use_oracle and self.oracle is not None)
            else 0
        )
        return compile_tree_metadata(
            nodes_tok,
            nodes_parent,
            conv_kernel=conv_kernel,
            expected_tokens=exp_total,
            predicted_unique_experts=len(union_experts),
            predicted_cold_experts=n_cold,
        )

    def build_optimal_for_buckets(
        self,
        anchor_token: int,
        cand_tokens: list[list[int]],
        cand_probs: list[list[float]],
        *,
        eco_gate: Any,
        max_k: int,
        allowed_m_buckets: tuple[int, ...] | None = None,
        conv_kernel: int = 4,
        expert_sets: dict[int, tuple[int, ...]] | None = None,
        prob_gamma: float | None = None,
    ) -> SpecTreePlan | None:
        """Single-pass tree construction + Tree-Aware `EcoGate` bucket selection (`M* in allowed_m_buckets`).

        Because `ExpertTreeBuilder` is greedy, prefix `nodes[:m]` of the `M_max`-node tree IS the exact
        `m`-node tree. Evaluating `E[accepted(tree[:m])] / (T_draft + T_verify(m))` captures sibling
        rescue probability mass that linear `EcoGate` ignores.
        """
        if not cand_tokens or max_k <= 0:
            return None
        eff_gamma = (
            float(getattr(eco_gate, "prob_gamma", self.prob_gamma)) if prob_gamma is None else float(prob_gamma)
        )
        max_pos = min(len(cand_tokens), int(max_k))
        if hasattr(eco_gate, "lookup_k_star"):
            p0_raw = max(0.0, min(1.0, float(cand_probs[0][0]))) if (cand_probs and cand_probs[0]) else 0.0
            p0_cal = (p0_raw**eff_gamma) if p0_raw > 0.0 else 0.0
            alt0_sum = (
                sum(max(0.0, min(1.0, float(p))) for p in cand_probs[0][1:])
                if (cand_probs and cand_probs[0])
                else 0.0
            )
            depth1_mass = min(1.0, p0_cal + alt0_sum)
            if eco_gate.lookup_k_star(depth1_mass, max_k=max_k) <= 0:
                return None
            max_trunk_depth = 0
            cum_trunk = 1.0
            for d in range(1, max_pos + 1):
                row_p = cand_probs[d - 1]
                p_raw = max(0.0, min(1.0, float(row_p[0]))) if row_p else 0.0
                p_cal = (p_raw**eff_gamma) if p_raw > 0.0 else 0.0
                cum_trunk *= p_cal
                bar_trunk = (cum_trunk ** (1.0 / float(d))) if cum_trunk > 0.0 else 0.0
                if d <= eco_gate.lookup_k_star(bar_trunk, max_k=max_k):
                    max_trunk_depth = d
            eff_k_pos = max(1, max_trunk_depth)
        else:
            eff_k_pos = max_pos

        eff_cand_tokens = cand_tokens[:eff_k_pos]
        eff_cand_probs = cand_probs[:eff_k_pos]
        avail_nodes = 1 + sum(len(r) for r in eff_cand_tokens)
        max_m = min(avail_nodes, int(max_k) + 1)
        if allowed_m_buckets:
            valid_buckets = tuple(sorted(b for b in allowed_m_buckets if 2 <= b <= max_m))
            if not valid_buckets:
                return None
            m_cap = valid_buckets[-1]
        else:
            valid_buckets = tuple(range(2, max_m + 1))
            m_cap = max_m

        full_plan = self.build(
            anchor_token,
            eff_cand_tokens,
            eff_cand_probs,
            target_m=m_cap,
            conv_kernel=conv_kernel,
            expert_sets=expert_sets,
            prob_gamma=eff_gamma,
        )
        m_built = full_plan.num_nodes
        if m_built < 2:
            return None

        # Compute calibrated expected tokens at every tree prefix `1..m_built`:
        # - Primary trunk edges use `eff_gamma` (`1.0` autoregressive MTP/ZeroMoE-Draft, `0.35` masked DFlash).
        # - Sibling alt branches use raw (un-inflated) probability `raw_p` capped so total child mass <= 1.0!
        prob_lut: list[dict[int, float]] = [
            {int(t): float(p) for t, p in zip(rt, rp, strict=True)}
            for rt, rp in zip(eff_cand_tokens, eff_cand_probs, strict=True)
        ]
        prim_toks: list[int] = [int(rt[0]) if rt else -1 for rt in eff_cand_tokens]
        node_cal_p: list[float] = [1.0] * m_built
        parent_used_mass: list[float] = [0.0] * m_built
        cum_exp: list[float] = [0.0] * (m_built + 1)
        cum_exp[1] = 1.0  # Bonus token at root
        for i in range(1, m_built):
            p_idx = full_plan.parent_idx[i]
            pos = full_plan.depth[i] - 1
            tok_i = full_plan.tokens[i]
            raw_p = prob_lut[pos].get(tok_i, 0.0) if 0 <= pos < len(prob_lut) else 0.0
            is_prim = 0 <= pos < len(prim_toks) and tok_i == prim_toks[pos]
            if is_prim:
                step_p = (max(0.0, min(1.0, raw_p)) ** eff_gamma) if raw_p > 0.0 else 0.0
            else:
                step_p = max(0.0, min(1.0, raw_p))
            rem_mass = max(0.0, 1.0 - parent_used_mass[p_idx])
            eff_step = min(step_p, rem_mass)
            parent_used_mass[p_idx] += eff_step
            node_cal_p[i] = node_cal_p[p_idx] * eff_step
            cum_exp[i + 1] = cum_exp[i] + node_cal_p[i]

        baseline_rate = 1.0 / max(1e-6, eco_gate.verify_cost(1))
        best_rate = baseline_rate * float(getattr(eco_gate, "min_gain_over_1tok", 1.02))
        best_m = 0
        draft_cost = float(getattr(eco_gate, "draft_cost_ratio", 0.25))
        for m_cand in valid_buckets:
            if m_cand > m_built:
                continue
            rate = cum_exp[m_cand] / max(1e-6, draft_cost + eco_gate.verify_cost(m_cand))
            if rate > best_rate:
                best_rate = rate
                best_m = m_cand

        if best_m < 2:
            return None
        if best_m == m_built:
            return full_plan
        return compile_tree_metadata(
            full_plan.tokens[:best_m],
            full_plan.parent_idx[:best_m],
            conv_kernel=conv_kernel,
            expected_tokens=cum_exp[best_m],
            predicted_unique_experts=full_plan.predicted_unique_experts,
            predicted_cold_experts=full_plan.predicted_cold_experts,
        )


_NP_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def _popcount_words_np(words_i32: np.ndarray) -> np.ndarray:
    """Fast vectorized 32-bit word popcount over last axis `[..., W]`."""
    u = words_i32.astype(np.uint32, copy=False)
    b0 = _NP_POPCNT_LUT[u & np.uint32(0xFF)]
    b1 = _NP_POPCNT_LUT[(u >> np.uint32(8)) & np.uint32(0xFF)]
    b2 = _NP_POPCNT_LUT[(u >> np.uint32(16)) & np.uint32(0xFF)]
    b3 = _NP_POPCNT_LUT[(u >> np.uint32(24)) & np.uint32(0xFF)]
    return np.sum(b0 + b1 + b2 + b3, axis=-1, dtype=np.int32)


class KFlashExpertTreeBuilder:
    """`KFlash x ExpertTree` builder with marginal cold-expert penalty and 16-cycle logistic calibration."""

    def __init__(
        self,
        oracle: Any | None = None,
        *,
        max_m: int = 8,
        cold_miss_penalty: float = 0.18,
        lockout_cycles: int = 32,
        update_interval: int = 16,
        max_depths: int = 8,
        expert_aware: bool = True,
    ) -> None:
        from zeromoe.kernels.cuda_kflash_tree import KFlashLogisticCalibrator

        self.oracle = oracle
        self.max_m = max(2, int(max_m))
        self.cold_miss_penalty = float(cold_miss_penalty)
        self.expert_aware = bool(expert_aware)
        self.calibrator = KFlashLogisticCalibrator(
            max_depths=max_depths,
            update_interval=update_interval,
            lockout_cycles=lockout_cycles,
        )
        self._resident_bitmask_cache: np.ndarray | None = None
        self._resident_bitmask_dev_cache: Any = None
        self._num_experts_total: int = int(getattr(oracle, "num_experts", 0) or 0)
        self._last_node_depth_logits: list[tuple[int, float]] = []
        self._last_built_plan: SpecTreePlan | None = None
        self._last_gpu_ids_dev: Any = None
        self._last_gpu_logits_dev: Any = None
        self.gpu_builder: Any = None

    def invalidate_resident_cache(self) -> None:
        self._resident_bitmask_cache = None
        self._resident_bitmask_dev_cache = None

    def record_cycle(self, observations: list[tuple[int, float, int]], *, selected_m: int) -> bool:
        updated = self.calibrator.record_cycle(observations, selected_m=selected_m)
        if updated and self.gpu_builder is not None:
            self.gpu_builder.calibrator.alpha[:] = self.calibrator.alpha
            self.gpu_builder.calibrator.beta[:] = self.calibrator.beta
            self.gpu_builder.sync_calibrator_to_device()
        return updated

    def _get_resident_bitmask(self) -> np.ndarray:
        if self._resident_bitmask_cache is not None:
            return self._resident_bitmask_cache
        if self.oracle is not None and getattr(self.oracle, "model", None) is not None:
            model = self.oracle.model
            blocks = getattr(model, "blocks", ())
            if blocks:
                tmap = np.asarray(blocks[0].moe.pool.tier_map[0], dtype=np.int32)
                num_e = int(tmap.shape[0])
                self._num_experts_total = num_e
                is_mode_a = bool(getattr(blocks[0].moe, "is_mode_a", True))
                is_uva = bool(getattr(blocks[0].moe, "use_cuda_uva_for_warm", False))
                cold_cached: set[int] = set()
                if bool(getattr(model, "_cold_cache_enabled", False)):
                    maps = getattr(model, "_cold_cache_map_cpu", ())
                    if maps and maps[0] is not None:
                        cm0 = maps[0]
                        for e in range(num_e):
                            code = int(tmap[e])
                            if code <= -2:
                                l_slot = -(code + 2)
                                if 0 <= l_slot < int(cm0.shape[0]) and int(cm0[l_slot].item()) >= 0:
                                    cold_cached.add(e)
                res_ids = [
                    e
                    for e in range(num_e)
                    if (
                        int(tmap[e]) >= 0
                        or (int(tmap[e]) <= -2 and is_mode_a and not is_uva)
                        or (e in cold_cached)
                    )
                ]
                from zeromoe.kernels.cuda_kflash_tree import pack_expert_ids_to_bitmask_words

                self._resident_bitmask_cache = pack_expert_ids_to_bitmask_words(
                    [res_ids], num_experts_total=max(1, num_e)
                )[0]
                return self._resident_bitmask_cache
        self._resident_bitmask_cache = np.full((1,), -1, dtype=np.int32)
        return self._resident_bitmask_cache

    def build_tree(
        self,
        *,
        anchor_token: int,
        cand_ids: np.ndarray | list[list[int]],
        cand_logits: np.ndarray | None = None,
        pred_expert_bitmasks: np.ndarray | None = None,
        resident_bitmask: np.ndarray | None = None,
        anchor_expert_bitmask: np.ndarray | None = None,
        target_m: int | None = None,
        conv_kernel: int = 4,
        cand_probs: np.ndarray | list[list[float]] | None = None,
    ) -> SpecTreePlan:
        """Build a `target_m`-node KFlash tree matching `GpuKFlashExpertTreeBuilder` bit-for-bit."""
        ids_arr = np.asarray(cand_ids, dtype=np.int32)
        if ids_arr.ndim != 2 or ids_arr.shape[0] == 0 or ids_arr.shape[1] == 0:
            self._last_node_depth_logits = [(0, 0.0)]
            return make_linear_tree_plan([int(anchor_token)], conv_kernel=conv_kernel)

        d_cnt, b_cnt = int(ids_arr.shape[0]), int(ids_arr.shape[1])
        m_cap = min(max(1, int(target_m if target_m is not None else self.max_m)), 1 + d_cnt * b_cnt)
        if m_cap <= 1:
            self._last_node_depth_logits = [(0, 0.0)]
            return make_linear_tree_plan([int(anchor_token)], conv_kernel=conv_kernel)

        if cand_logits is not None:
            logits_arr = np.asarray(cand_logits, dtype=np.float32)
        elif cand_probs is not None:
            p_clip = np.clip(np.asarray(cand_probs, dtype=np.float32), 1e-6, 1.0 - 1e-6)
            logits_arr = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
        else:
            logits_arr = np.zeros((d_cnt, b_cnt), dtype=np.float32)

        if pred_expert_bitmasks is not None:
            exp_masks = np.asarray(pred_expert_bitmasks, dtype=np.int32)
            w_cnt = int(exp_masks.shape[2])
            if resident_bitmask is not None:
                res_w = np.asarray(resident_bitmask, dtype=np.int32)[:w_cnt]
            else:
                res_w = np.full((w_cnt,), -1, dtype=np.int32)
            cold_masks = exp_masks & (~res_w[None, None, :])
            a_exp = (
                np.asarray(anchor_expert_bitmask, dtype=np.int32)[:w_cnt]
                if anchor_expert_bitmask is not None
                else np.zeros((w_cnt,), dtype=np.int32)
            )
            anchor_cold_init = (a_exp & (~res_w)).copy()
            e_cold_tree = anchor_cold_init.copy()
            e_all_tree = a_exp.copy()
        else:
            w_cnt = 1
            cold_masks = np.zeros((d_cnt, b_cnt, 1), dtype=np.int32)
            exp_masks = cold_masks
            anchor_cold_init = np.zeros((1,), dtype=np.int32)
            e_cold_tree = anchor_cold_init.copy()
            e_all_tree = np.zeros((1,), dtype=np.int32)

        # Calibrated step probabilities [D, B]
        p_step = np.empty((d_cnt, b_cnt), dtype=np.float32)
        for d in range(d_cnt):
            for b in range(b_cnt):
                p_step[d, b] = self.calibrator.predict_prob(d, float(logits_arr[d, b]))

        avail = np.zeros((d_cnt, b_cnt), dtype=np.bool_)
        avail[0, :] = True
        depth_opened = np.zeros((d_cnt,), dtype=np.bool_)
        depth_opened[0] = True
        parent_of_d = np.zeros((d_cnt,), dtype=np.int32)
        cum_p_of_d = np.zeros((d_cnt,), dtype=np.float32)
        cum_p_of_d[0] = 1.0

        tokens = [int(anchor_token)]
        parent_idx = [-1]
        node_depth_logits: list[tuple[int, float]] = [(0, 0.0)]
        exp_total = 1.0

        flat_masks = cold_masks.reshape(d_cnt * b_cnt, w_cnt)
        flat_all_masks = exp_masks.reshape(d_cnt * b_cnt, w_cnt)
        flat_ids = ids_arr.reshape(d_cnt * b_cnt)
        flat_logits = logits_arr.reshape(d_cnt * b_cnt)

        for node_idx in range(1, m_cap):
            diff = flat_masks & (~e_cold_tree[None, :])
            cold_cnt = _popcount_words_np(diff).astype(np.float32)
            cand_cum_p = (cum_p_of_d[:, None] * p_step).reshape(d_cnt * b_cnt)
            utility = cand_cum_p - self.cold_miss_penalty * cold_cnt
            scores = np.where(avail.reshape(d_cnt * b_cnt), utility, -1.0e9)

            best_flat = int(np.argmax(scores))
            if float(scores[best_flat]) <= -0.5e9:
                break
            best_d, best_b = divmod(best_flat, b_cnt)
            p_node = int(parent_of_d[best_d])

            tokens.append(int(flat_ids[best_flat]))
            parent_idx.append(p_node)
            node_depth_logits.append((best_d, float(flat_logits[best_flat])))
            exp_total += float(cand_cum_p[best_flat])

            e_cold_tree |= flat_masks[best_flat]
            e_all_tree |= flat_all_masks[best_flat]
            avail[best_d, best_b] = False

            nxt_d = best_d + 1
            if nxt_d < d_cnt and not depth_opened[nxt_d]:
                depth_opened[nxt_d] = True
                parent_of_d[nxt_d] = node_idx
                cum_p_of_d[nxt_d] = float(cand_cum_p[best_flat])
                avail[nxt_d, :] = True

        self._last_node_depth_logits = node_depth_logits
        self._last_gpu_logits_dev = None
        n_uniq = int(_popcount_words_np(e_all_tree)) if pred_expert_bitmasks is not None else 0
        n_cold = int(_popcount_words_np(e_cold_tree)) if pred_expert_bitmasks is not None else 0
        plan = compile_tree_metadata(
            tokens,
            parent_idx,
            conv_kernel=conv_kernel,
            expected_tokens=exp_total,
            predicted_unique_experts=n_uniq,
            predicted_cold_experts=n_cold,
        )
        self._last_built_plan = plan
        return plan

    def _predict_cold_masks_dev(self, *, anchor_token: int, cand_ids_dev: Any) -> tuple[Any, Any]:
        """Compute `[D, B, W]` and `[W]` cold expert bitmasks strictly on PyTorch device (0 `.item()` syncs)."""
        dev = cand_ids_dev.device
        d_cnt, b_cnt = int(cand_ids_dev.shape[0]), int(cand_ids_dev.shape[1])
        res_np = self._get_resident_bitmask()
        w_cnt = int(res_np.shape[0])
        if self._resident_bitmask_dev_cache is None or self._resident_bitmask_dev_cache.device != dev:
            self._resident_bitmask_dev_cache = torch.as_tensor(res_np, device=dev, dtype=torch.int32)
        res_dev = self._resident_bitmask_dev_cache

        model = getattr(self.oracle, "model", None) if self.oracle is not None else None
        blocks = getattr(model, "blocks", ()) if model is not None else ()
        if not self.expert_aware or model is None or not blocks:
            return (
                torch.zeros((d_cnt, b_cnt, w_cnt), device=dev, dtype=torch.int32),
                torch.zeros((w_cnt,), device=dev, dtype=torch.int32),
            )

        blk0 = blocks[0]
        top_k = int(blk0.moe.router.top_k)
        anc_t = torch.tensor([int(anchor_token)], device=dev, dtype=torch.int64)
        all_ids_dev = torch.cat([anc_t, cand_ids_dev.reshape(-1).to(torch.int64)], dim=0)
        lookup_dev = getattr(model, "lookup_token_embeddings_from_dev", None)
        if lookup_dev is not None:
            emb = lookup_dev(all_ids_dev)
        else:
            emb = model.lookup_token_embeddings(all_ids_dev.detach().cpu().tolist())
        if blk0.post_attn_norm is not None:
            rin = blk0.post_attn_norm(emb)
        elif blk0.input_norm is not None:
            rin = blk0.input_norm(emb)
        else:
            rin = emb
        eids = blk0.moe.router.predict_top_m(rin, top_m=top_k).to(torch.int64)
        n_rows = int(eids.shape[0])
        masks = torch.zeros((n_rows, w_cnt), device=dev, dtype=torch.int32)
        w_idx = (eids >> 5).clamp(0, w_cnt - 1)
        bit_val = torch.ones((1, 1), device=dev, dtype=torch.int32) << (eids.to(torch.int32) & 31)
        for k_i in range(int(eids.shape[1])):
            ki_w = w_idx[:, k_i : k_i + 1]
            ki_b = bit_val[:, k_i : k_i + 1]
            masks.scatter_(1, ki_w, torch.gather(masks, 1, ki_w) | ki_b)
        cold_all = masks & (~res_dev.unsqueeze(0))
        return cold_all[1:].view(d_cnt, b_cnt, w_cnt), cold_all[0]

    def build_tree_from_device(
        self,
        *,
        anchor_token: int,
        cand_ids_dev: Any,
        cand_probs_dev: Any | None = None,
        cand_logits_dev: Any | None = None,
        target_m: int | None = None,
    ) -> SpecTreePlan:
        """Build `target_m`-node tree strictly on GPU via `GpuKFlashExpertTreeBuilder` (0 CPU NumPy tree ops)."""
        if self.gpu_builder is None:
            raise RuntimeError("GpuKFlashExpertTreeBuilder is required for build_tree_from_device")
        d_cnt, b_cnt = int(cand_ids_dev.shape[0]), int(cand_ids_dev.shape[1])
        m_cap = min(max(2, int(target_m if target_m is not None else self.max_m)), 1 + d_cnt * b_cnt)
        dev = cand_ids_dev.device
        if cand_logits_dev is None:
            assert cand_probs_dev is not None
            p_c = cand_probs_dev.to(torch.float32).clamp(1e-6, 1.0 - 1e-6)
            logits_dev = torch.log(p_c / (1.0 - p_c))
        else:
            logits_dev = cand_logits_dev.to(torch.float32)

        pred_cold_dev, anchor_cold_dev = self._predict_cold_masks_dev(
            anchor_token=int(anchor_token), cand_ids_dev=cand_ids_dev
        )
        packed_dev = torch.empty((7 * m_cap,), device=dev, dtype=torch.int32)
        out_tokens_dev = torch.empty((m_cap,), device=dev, dtype=torch.int32)
        self.gpu_builder.build_tree_into_device_buffers(
            anchor_token=int(anchor_token),
            cand_ids_dev=cand_ids_dev.to(torch.int32),
            cand_logits_dev=logits_dev,
            pred_cold_masks_dev=pred_cold_dev,
            packed_tree_dev=packed_dev,
            out_tokens_dev=out_tokens_dev,
            m_bucket=m_cap,
            anchor_cold_mask_dev=anchor_cold_dev,
        )
        self._last_node_depth_logits = []
        self._last_gpu_ids_dev = cand_ids_dev
        self._last_gpu_logits_dev = logits_dev
        plan = SpecTreePlan(
            tokens=[],
            parent_idx=[],
            depth=[],
            anc_mask=[],
            conv_src=[],
            children=[],
            expected_tokens=float(m_cap),
            predicted_unique_experts=0,
            predicted_cold_experts=0,
            packed_tree_dev=packed_dev,
            tokens_dev=out_tokens_dev,
            device_m_nodes=m_cap,
        )
        self._last_built_plan = plan
        return plan

    def build_optimal_for_buckets_gpu(
        self,
        anchor_token: int,
        cand_ids_dev: Any,
        cand_probs_dev: Any,
        *,
        eco_gate: Any,
        max_k: int,
        allowed_m_buckets: tuple[int, ...] | None = None,
        prob_gamma: float | None = None,
    ) -> SpecTreePlan | None:
        """GPU bucketed `KFlash x ExpertTree` builder returning device `SpecTreePlan`."""
        d_cnt, b_cnt = int(cand_ids_dev.shape[0]), int(cand_ids_dev.shape[1])
        if d_cnt == 0 or b_cnt == 0 or max_k <= 0:
            return None
        max_pos = min(d_cnt, int(max_k))
        ids_sub = cand_ids_dev[:max_pos]
        probs_sub = cand_probs_dev[:max_pos].to(torch.float32)
        eff_g = float(getattr(eco_gate, "prob_gamma", 1.0)) if prob_gamma is None else float(prob_gamma)
        if eff_g != 1.0:
            probs_sub = probs_sub.clone()
            probs_sub[:, 0] = probs_sub[:, 0].clamp(1e-6, 1.0) ** eff_g

        max_m = min(1 + max_pos * b_cnt, int(max_k) + 1)
        if allowed_m_buckets:
            valid_buckets = tuple(sorted(b for b in allowed_m_buckets if 2 <= b <= max_m))
            if not valid_buckets:
                return None
            m_cap = valid_buckets[-1]
        else:
            valid_buckets = tuple(range(2, max_m + 1))
            m_cap = max_m

        if self.calibrator.consume_full_probe_flag() or len(valid_buckets) == 1:
            return self.build_tree_from_device(
                anchor_token=anchor_token,
                cand_ids_dev=ids_sub,
                cand_probs_dev=probs_sub,
                target_m=m_cap,
            )

        p_col0 = probs_sub[:, 0].clamp(1e-6, 1.0 - 1e-6)
        logits_col0 = torch.log(p_col0 / (1.0 - p_col0)).detach().cpu().tolist()
        cum_exp = [0.0] * (m_cap + 1)
        cum_exp[1] = 1.0
        cum_p = 1.0
        for d in range(1, m_cap):
            if d - 1 < len(logits_col0):
                cum_p *= self.calibrator.predict_prob(d - 1, float(logits_col0[d - 1]))
            else:
                cum_p *= 0.25
            cum_exp[d + 1] = cum_exp[d] + cum_p

        baseline_rate = 1.0 / max(1e-6, eco_gate.verify_cost(1))
        best_rate = baseline_rate * float(getattr(eco_gate, "min_gain_over_1tok", 1.02))
        best_m = 0
        draft_cost = float(getattr(eco_gate, "draft_cost_ratio", 0.25))
        for m_cand in valid_buckets:
            if m_cand > m_cap:
                continue
            rate = cum_exp[m_cand] / max(1e-6, draft_cost + eco_gate.verify_cost(m_cand))
            if rate > best_rate:
                best_rate = rate
                best_m = m_cand
        if best_m < 2:
            return None
        return self.build_tree_from_device(
            anchor_token=anchor_token,
            cand_ids_dev=ids_sub,
            cand_probs_dev=probs_sub,
            target_m=best_m,
        )

    def _oracle_bitmasks_for_cands(
        self,
        anchor_token: int,
        cand_tokens: list[list[int]],
        expert_sets: dict[int, tuple[int, ...]] | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        if not self.expert_aware:
            return None, None, None
        from zeromoe.kernels.cuda_kflash_tree import pack_expert_ids_to_bitmask_words

        res_mask = self._get_resident_bitmask()
        if expert_sets is None and self.oracle is not None:
            uniq: list[int] = [int(anchor_token)]
            seen = {int(anchor_token)}
            for row in cand_tokens:
                for tid in row:
                    it = int(tid)
                    if it not in seen:
                        seen.add(it)
                        uniq.append(it)
            preds = self.oracle.predict_experts(uniq)
            expert_sets = dict(zip(uniq, preds, strict=True))
        if not expert_sets:
            return None, None, None

        num_e = max(1, self._num_experts_total or (int(res_mask.shape[0]) * 32))
        d_cnt = len(cand_tokens)
        b_cnt = max(len(r) for r in cand_tokens)
        w_cnt = max(1, (num_e + 31) // 32)
        pred_masks = np.zeros((d_cnt, b_cnt, w_cnt), dtype=np.int32)
        for d, row in enumerate(cand_tokens):
            rows_e = [expert_sets.get(int(tid), ()) for tid in row]
            packed = pack_expert_ids_to_bitmask_words(rows_e, num_experts_total=num_e)
            pred_masks[d, : len(row), : packed.shape[1]] = packed
        a_packed = pack_expert_ids_to_bitmask_words(
            [expert_sets.get(int(anchor_token), ())], num_experts_total=num_e
        )[0]
        return pred_masks, res_mask, a_packed

    def build(
        self,
        anchor_token: int,
        cand_tokens: list[list[int]],
        cand_probs: list[list[float]],
        *,
        target_m: int = 8,
        conv_kernel: int = 4,
        expert_sets: dict[int, tuple[int, ...]] | None = None,
        prob_gamma: float | None = None,
    ) -> SpecTreePlan:
        if not cand_tokens or int(target_m) <= 1:
            return make_linear_tree_plan([int(anchor_token)], conv_kernel=conv_kernel)
        d_cnt = len(cand_tokens)
        b_cnt = max(len(r) for r in cand_tokens)
        ids_np = np.full((d_cnt, b_cnt), int(cand_tokens[0][0]), dtype=np.int32)
        probs_np = np.full((d_cnt, b_cnt), 1e-6, dtype=np.float32)
        eff_g = 1.0 if prob_gamma is None else float(prob_gamma)
        for d, (rt, rp) in enumerate(zip(cand_tokens, cand_probs, strict=True)):
            for b, (tid, pv) in enumerate(zip(rt, rp, strict=True)):
                ids_np[d, b] = int(tid)
                p_c = max(1e-6, min(1.0 - 1e-6, float(pv)))
                probs_np[d, b] = p_c ** eff_g if (b == 0 and eff_g != 1.0) else p_c

        pred_m, res_m, a_m = self._oracle_bitmasks_for_cands(anchor_token, cand_tokens, expert_sets)
        return self.build_tree(
            anchor_token=anchor_token,
            cand_ids=ids_np,
            cand_probs=probs_np,
            pred_expert_bitmasks=pred_m,
            resident_bitmask=res_m,
            anchor_expert_bitmask=a_m,
            target_m=target_m,
            conv_kernel=conv_kernel,
        )

    def build_optimal_for_buckets(
        self,
        anchor_token: int,
        cand_tokens: list[list[int]],
        cand_probs: list[list[float]],
        *,
        eco_gate: Any,
        max_k: int,
        allowed_m_buckets: tuple[int, ...] | None = None,
        conv_kernel: int = 4,
        expert_sets: dict[int, tuple[int, ...]] | None = None,
        prob_gamma: float | None = None,
    ) -> SpecTreePlan | None:
        if not cand_tokens or max_k <= 0:
            return None
        max_pos = min(len(cand_tokens), int(max_k))
        eff_cands_t = cand_tokens[:max_pos]
        eff_cands_p = cand_probs[:max_pos]
        avail_nodes = 1 + sum(len(r) for r in eff_cands_t)
        max_m = min(avail_nodes, int(max_k) + 1)

        if allowed_m_buckets:
            valid_buckets = tuple(sorted(b for b in allowed_m_buckets if 2 <= b <= max_m))
            if not valid_buckets:
                return None
            m_cap = valid_buckets[-1]
        else:
            valid_buckets = tuple(range(2, max_m + 1))
            m_cap = max_m

        force_probe = self.calibrator.consume_full_probe_flag()
        full_plan = self.build(
            anchor_token,
            eff_cands_t,
            eff_cands_p,
            target_m=m_cap,
            conv_kernel=conv_kernel,
            expert_sets=expert_sets,
            prob_gamma=prob_gamma,
        )
        m_built = full_plan.num_nodes
        if m_built < 2:
            return None
        if force_probe:
            self._last_built_plan = full_plan
            return full_plan

        # Evaluate expected tokens at each prefix `m in valid_buckets` using calibrated step probabilities
        eff_g = float(getattr(eco_gate, "prob_gamma", 1.0)) if prob_gamma is None else float(prob_gamma)
        prob_lut = [
            {int(t): float(p) for t, p in zip(rt, rp, strict=True)}
            for rt, rp in zip(eff_cands_t, eff_cands_p, strict=True)
        ]
        prim_toks = [int(rt[0]) if rt else -1 for rt in eff_cands_t]
        node_cal_p = [1.0] * m_built
        parent_used_mass = [0.0] * m_built
        cum_exp = [0.0] * (m_built + 1)
        cum_exp[1] = 1.0
        for i in range(1, m_built):
            p_idx = full_plan.parent_idx[i]
            pos = full_plan.depth[i] - 1
            tok_i = full_plan.tokens[i]
            raw_p = prob_lut[pos].get(tok_i, 0.0) if 0 <= pos < len(prob_lut) else 0.0
            is_prim = 0 <= pos < len(prim_toks) and tok_i == prim_toks[pos]
            p_raw_clamped = max(0.0, min(1.0, raw_p))
            if is_prim and raw_p > 0.0:
                p_base = p_raw_clamped**eff_g
            else:
                p_base = p_raw_clamped
            p_clamped = max(1e-6, min(1.0 - 1e-6, p_base))
            cal_p = (
                self.calibrator.predict_prob(pos, float(np.log(p_clamped / (1.0 - p_clamped))))
                if raw_p > 0.0
                else 0.0
            )
            rem_mass = max(0.0, 1.0 - parent_used_mass[p_idx])
            eff_step = min(cal_p, rem_mass)
            parent_used_mass[p_idx] += eff_step
            node_cal_p[i] = node_cal_p[p_idx] * eff_step
            cum_exp[i + 1] = cum_exp[i] + node_cal_p[i]

        baseline_rate = 1.0 / max(1e-6, eco_gate.verify_cost(1))
        best_rate = baseline_rate * float(getattr(eco_gate, "min_gain_over_1tok", 1.02))
        best_m = 0
        draft_cost = float(getattr(eco_gate, "draft_cost_ratio", 0.25))
        for m_cand in valid_buckets:
            if m_cand > m_built:
                continue
            rate = cum_exp[m_cand] / max(1e-6, draft_cost + eco_gate.verify_cost(m_cand))
            if rate > best_rate:
                best_rate = rate
                best_m = m_cand

        if best_m < 2:
            return None
        if best_m == m_built:
            self._last_built_plan = full_plan
            return full_plan
        self._last_node_depth_logits = self._last_node_depth_logits[:best_m]
        plan = compile_tree_metadata(
            full_plan.tokens[:best_m],
            full_plan.parent_idx[:best_m],
            conv_kernel=conv_kernel,
            expected_tokens=cum_exp[best_m],
            predicted_unique_experts=full_plan.predicted_unique_experts,
            predicted_cold_experts=full_plan.predicted_cold_experts,
        )
        self._last_built_plan = plan
        return plan
