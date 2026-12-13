"""Single-CTA 32-Thread GPU `KFlash x ExpertTree` Builder & 16-Cycle Online Logistic Calibrator.

Builds an optimal `M`-node speculative verification tree directly into preallocated GPU
device buffers (`out_tokens_dev`, `packed_tree_dev = [parent_idx, depth, anc_mask, conv_src]`)
with **zero** `.item()` host-device syncs:

1. **Warp-Register Cold-Expert Union Tracking:** Up to `1024` experts (`32 x int32` bitmask words)
   sit in a single 32-thread warp (`1` word per thread), scoring marginal cold-expert misses
   via `popcnt(cand_cold_mask & ~E_tree)` and marginal utility:
   `U(v) = P_cum(v) - cold_miss_penalty * DeltaCold(v | E_tree)`.
2. **16-Cycle Online Logistic Calibration (`alpha_d, beta_d`):** Periodically fits per-depth
   acceptance curves `sigmoid(alpha_d + beta_d * logit)` via regularized Newton-Raphson steps
   every `16` verification cycles, with **32-cycle lock-out recovery** whenever truncated tree
   size stays below `4` for `32` consecutive cycles.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from zeromoe.kernels import HAS_TORCH, HAS_TRITON

if HAS_TORCH:
    import torch

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _kflash_build_tree_32thread_kernel(
        anchor_token,
        cand_ids_ptr,
        cand_logits_ptr,
        pred_cold_masks_ptr,
        alpha_ptr,
        beta_ptr,
        anchor_cold_mask_ptr,
        packed_tree_ptr,
        out_tokens_ptr,
        scratch_avail_ptr,
        scratch_parent_ptr,
        scratch_cump_ptr,
        scratch_opened_ptr,
        HAS_ANCHOR_COLD: tl.constexpr,
        D: tl.constexpr,
        B: tl.constexpr,
        W: tl.constexpr,
        M_BUCKET: tl.constexpr,
        COLD_PENALTY: tl.constexpr,
    ) -> None:
        """Single-CTA 32-thread (1-warp) KFlash tree builder writing directly to `CUDAGraph` buffers."""
        lanes = tl.arange(0, 32)
        w_active = lanes < W

        # Initialize node 0 (root anchor)
        if HAS_ANCHOR_COLD:
            e_tree = tl.where(w_active, tl.load(anchor_cold_mask_ptr + lanes, mask=w_active, other=0), 0)
        else:
            e_tree = tl.zeros([32], dtype=tl.int32)

        tl.store(out_tokens_ptr + 0, anchor_token)
        tl.store(packed_tree_ptr + 0, -1)  # parent_idx[0]
        tl.store(packed_tree_ptr + M_BUCKET, 0)  # depth[0]
        tl.store(packed_tree_ptr + 2 * M_BUCKET, 1)  # anc_mask[0]
        tl.store(packed_tree_ptr + 3 * M_BUCKET + 0, -3)
        tl.store(packed_tree_ptr + 3 * M_BUCKET + 1, -2)
        tl.store(packed_tree_ptr + 3 * M_BUCKET + 2, -1)
        tl.store(packed_tree_ptr + 3 * M_BUCKET + 3, 0)

        # Initialize depth tracking buffers
        for d in range(D):
            tl.store(scratch_parent_ptr + d, 0)
            tl.store(scratch_cump_ptr + d, 1.0 if d == 0 else 0.0)
            tl.store(scratch_opened_ptr + d, 1 if d == 0 else 0)
            for b in range(B):
                tl.store(scratch_avail_ptr + d * B + b, 1 if d == 0 else 0)

        # Greedily select nodes 1 .. M_BUCKET - 1
        for node_idx in range(1, M_BUCKET):
            best_score = tl.full([], -1.0e9, dtype=tl.float32)
            best_d = tl.full([], 0, dtype=tl.int32)
            best_b = tl.full([], 0, dtype=tl.int32)
            best_prob = tl.full([], 0.0, dtype=tl.float32)
            found = tl.full([], 0, dtype=tl.int32)

            for d in range(D):
                is_open = tl.load(scratch_opened_ptr + d)
                cum_p_parent = tl.load(scratch_cump_ptr + d)
                a_d = tl.load(alpha_ptr + d)
                b_d = tl.load(beta_ptr + d)
                for b in range(B):
                    avail = tl.load(scratch_avail_ptr + d * B + b)
                    logit_v = tl.load(cand_logits_ptr + d * B + b)
                    z = a_d + b_d * logit_v
                    p_step = tl.sigmoid(z)
                    p_cum = cum_p_parent * p_step

                    base_m = (d * B + b) * W
                    cand_m = tl.load(pred_cold_masks_ptr + base_m + lanes, mask=w_active, other=0)
                    diff_u = (cand_m & (~e_tree)).to(tl.uint32)
                    diff_u = tl.where(w_active, diff_u, 0)
                    # SWAR 32-bit popcount across all 32 warp lanes
                    v = diff_u - ((diff_u >> 1) & 0x55555555)
                    v = (v & 0x33333333) + ((v >> 2) & 0x33333333)
                    c = (((v + (v >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24
                    cold_cnt = tl.sum(c.to(tl.int32), axis=0)

                    u_val = p_cum - COLD_PENALTY * cold_cnt.to(tl.float32)
                    active_cand = (is_open != 0) & (avail != 0)
                    better = active_cand & ((found == 0) | (u_val > best_score))
                    best_score = tl.where(better, u_val, best_score)
                    best_d = tl.where(better, d, best_d)
                    best_b = tl.where(better, b, best_b)
                    best_prob = tl.where(better, p_cum, best_prob)
                    found = tl.where(better, 1, found)

            has_node = found != 0
            p_node = tl.load(scratch_parent_ptr + best_d, mask=has_node, other=0)
            tok_sel = tl.load(cand_ids_ptr + best_d * B + best_b, mask=has_node, other=anchor_token)
            p_depth = tl.load(packed_tree_ptr + M_BUCKET + p_node, mask=has_node, other=0)
            p_anc = tl.load(packed_tree_ptr + 2 * M_BUCKET + p_node, mask=has_node, other=1)
            c1 = tl.load(packed_tree_ptr + 3 * M_BUCKET + p_node * 4 + 1, mask=has_node, other=-2)
            c2 = tl.load(packed_tree_ptr + 3 * M_BUCKET + p_node * 4 + 2, mask=has_node, other=-1)
            c3 = tl.load(packed_tree_ptr + 3 * M_BUCKET + p_node * 4 + 3, mask=has_node, other=0)

            tl.store(out_tokens_ptr + node_idx, tok_sel, mask=has_node)
            tl.store(packed_tree_ptr + node_idx, p_node, mask=has_node)
            tl.store(packed_tree_ptr + M_BUCKET + node_idx, p_depth + 1, mask=has_node)
            tl.store(packed_tree_ptr + 2 * M_BUCKET + node_idx, p_anc | (1 << node_idx), mask=has_node)
            tl.store(packed_tree_ptr + 3 * M_BUCKET + node_idx * 4 + 0, c1, mask=has_node)
            tl.store(packed_tree_ptr + 3 * M_BUCKET + node_idx * 4 + 1, c2, mask=has_node)
            tl.store(packed_tree_ptr + 3 * M_BUCKET + node_idx * 4 + 2, c3, mask=has_node)
            tl.store(packed_tree_ptr + 3 * M_BUCKET + node_idx * 4 + 3, node_idx, mask=has_node)

            base_sel = (best_d * B + best_b) * W
            sel_m = tl.load(pred_cold_masks_ptr + base_sel + lanes, mask=w_active & has_node, other=0)
            e_tree = e_tree | tl.where(w_active & has_node, sel_m, 0)
            tl.store(scratch_avail_ptr + best_d * B + best_b, 0, mask=has_node)

            nxt_d = best_d + 1
            in_bounds = nxt_d < D
            nxt_clamped = tl.where(in_bounds, nxt_d, 0)
            was_open = tl.load(scratch_opened_ptr + nxt_clamped)
            should_open = has_node & in_bounds & (was_open == 0)
            tl.store(scratch_opened_ptr + nxt_clamped, tl.where(should_open, 1, was_open))
            prev_p = tl.load(scratch_parent_ptr + nxt_clamped)
            tl.store(scratch_parent_ptr + nxt_clamped, tl.where(should_open, node_idx, prev_p))
            prev_cp = tl.load(scratch_cump_ptr + nxt_clamped)
            tl.store(scratch_cump_ptr + nxt_clamped, tl.where(should_open, best_prob, prev_cp))
            for b in range(B):
                old_av = tl.load(scratch_avail_ptr + nxt_clamped * B + b)
                tl.store(scratch_avail_ptr + nxt_clamped * B + b, tl.where(should_open, 1, old_av))


def pack_expert_ids_to_bitmask_words(
    rows: Sequence[Sequence[int]] | np.ndarray,
    *,
    num_experts_total: int,
) -> np.ndarray:
    """Pack `[N, top_k]` expert IDs into `[N, ceil(E/32)]` `int32` bitmask words."""
    n_words = max(1, (int(num_experts_total) + 31) // 32)
    n_rows = len(rows)
    out_u32 = np.zeros((n_rows, n_words), dtype=np.uint32)
    max_e = int(num_experts_total)
    for r_idx, row in enumerate(rows):
        for raw_e in row:
            eid = int(raw_e)
            if 0 <= eid < max_e:
                w_idx = eid >> 5
                bit = np.uint32(1) << np.uint32(eid & 31)
                out_u32[r_idx, w_idx] |= bit
    return out_u32.view(np.int32)


class KFlashLogisticCalibrator:
    """Online 16-cycle per-depth logistic acceptance calibrator with 32-cycle lock-out recovery."""

    def __init__(
        self,
        *,
        max_depths: int = 8,
        update_interval: int = 16,
        lockout_cycles: int = 32,
        prior_alpha: float = 0.0,
        prior_beta: float = 1.0,
        min_probe_m: int = 4,
    ) -> None:
        self.max_depths = max(1, int(max_depths))
        self.update_interval = max(1, int(update_interval))
        self.lockout_cycles = max(1, int(lockout_cycles))
        self.prior_alpha = float(prior_alpha)
        self.prior_beta = float(prior_beta)
        self.min_probe_m = max(2, int(min_probe_m))

        self.alpha = np.full((self.max_depths,), self.prior_alpha, dtype=np.float32)
        self.beta = np.full((self.max_depths,), self.prior_beta, dtype=np.float32)
        self._pending_obs: list[list[tuple[float, float]]] = [[] for _ in range(self.max_depths)]
        self._cycle_count: int = 0
        self._short_streak: int = 0
        self._force_full_probe: bool = False

    def predict_prob(self, depth: int, logit_val: float) -> float:
        """Return calibrated acceptance probability `sigmoid(alpha_d + beta_d * logit)`."""
        d = min(max(0, int(depth)), self.max_depths - 1)
        z = float(self.alpha[d]) + float(self.beta[d]) * float(logit_val)
        z = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def _fit_depth_newton(self, d: int, obs: list[tuple[float, float]]) -> None:
        if not obs:
            return
        xs = np.array([x for x, _ in obs], dtype=np.float64)
        ys = np.array([y for _, y in obs], dtype=np.float64)
        a = float(self.alpha[d])
        b = float(self.beta[d])
        reg = 0.25

        for _ in range(8):
            z = np.clip(a + b * xs, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            diff = p - ys
            g_a = float(np.sum(diff)) + reg * (a - self.prior_alpha)
            g_b = float(np.sum(diff * xs)) + reg * (b - self.prior_beta)

            w = np.maximum(1e-4, p * (1.0 - p))
            h_aa = float(np.sum(w)) + reg
            h_ab = float(np.sum(w * xs))
            h_bb = float(np.sum(w * xs * xs)) + reg
            det = h_aa * h_bb - h_ab * h_ab
            if abs(det) < 1e-12:
                break
            da = (h_bb * g_a - h_ab * g_b) / det
            db = (-h_ab * g_a + h_aa * g_b) / det
            a = max(-6.0, min(6.0, a - da))
            b = max(0.1, min(4.0, b - db))
            if abs(da) < 1e-5 and abs(db) < 1e-5:
                break

        self.alpha[d] = np.float32(a)
        self.beta[d] = np.float32(b)

    def record_cycle(
        self,
        observations: Sequence[tuple[int, float, int]],
        *,
        selected_m: int,
    ) -> bool:
        """Record `(depth, logit, accepted_bit)` tuples; returns `True` if parameters updated or recovered."""
        for raw_d, raw_logit, raw_y in observations:
            d = min(max(0, int(raw_d)), self.max_depths - 1)
            self._pending_obs[d].append((float(raw_logit), 1.0 if int(raw_y) > 0 else 0.0))

        self._cycle_count += 1
        updated = False
        if (self._cycle_count % self.update_interval) == 0:
            for d in range(self.max_depths):
                if self._pending_obs[d]:
                    self._fit_depth_newton(d, self._pending_obs[d])
                    self._pending_obs[d].clear()
                    updated = True

        if int(selected_m) < self.min_probe_m:
            self._short_streak += 1
        else:
            self._short_streak = 0

        if self._short_streak >= self.lockout_cycles:
            self._force_full_probe = True
            self._short_streak = 0
            # Relax collapsed depth parameters halfway toward neutral prior (alpha=0, beta=1)
            self.alpha = (0.5 * self.alpha + 0.5 * self.prior_alpha).astype(np.float32)
            self.beta = (0.5 * self.beta + 0.5 * self.prior_beta).astype(np.float32)
            updated = True

        return updated

    def should_force_full_probe(self) -> bool:
        return bool(self._force_full_probe)

    def consume_full_probe_flag(self) -> bool:
        was = self._force_full_probe
        self._force_full_probe = False
        return bool(was)


class GpuKFlashExpertTreeBuilder:
    """Zero-`.item()` GPU `KFlash x ExpertTree` builder writing directly into `CUDAGraph` buffers."""

    def __init__(
        self,
        *,
        max_m: int = 8,
        cold_miss_penalty: float = 0.18,
        lockout_cycles: int = 32,
        update_interval: int = 16,
        max_depths: int = 8,
        device: Any = "cpu",
    ) -> None:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for GpuKFlashExpertTreeBuilder")
        self.max_m = max(2, int(max_m))
        self.cold_miss_penalty = float(cold_miss_penalty)
        self.device = device
        self.calibrator = KFlashLogisticCalibrator(
            max_depths=max_depths,
            update_interval=update_interval,
            lockout_cycles=lockout_cycles,
        )
        self.alpha_dev = torch.as_tensor(self.calibrator.alpha, device=device, dtype=torch.float32)
        self.beta_dev = torch.as_tensor(self.calibrator.beta, device=device, dtype=torch.float32)
        self._popcnt_lut = torch.tensor([bin(i).count("1") for i in range(256)], device=device, dtype=torch.int32)
        self._scratch_cache: dict[tuple[int, int], tuple[Any, Any, Any, Any]] = {}

    def sync_calibrator_to_device(self) -> None:
        self.alpha_dev.copy_(torch.as_tensor(self.calibrator.alpha, device=self.device, dtype=torch.float32))
        self.beta_dev.copy_(torch.as_tensor(self.calibrator.beta, device=self.device, dtype=torch.float32))

    def record_cycle(self, observations: Sequence[tuple[int, float, int]], *, selected_m: int) -> None:
        if self.calibrator.record_cycle(observations, selected_m=selected_m):
            self.sync_calibrator_to_device()

    def _get_scratch(self, d_cnt: int, b_cnt: int) -> tuple[Any, Any, Any, Any]:
        key = (d_cnt, b_cnt)
        cached = self._scratch_cache.get(key)
        if cached is not None:
            return cached
        s_avail = torch.zeros((d_cnt, b_cnt), device=self.device, dtype=torch.int32)
        s_parent = torch.zeros((d_cnt,), device=self.device, dtype=torch.int32)
        s_cump = torch.zeros((d_cnt,), device=self.device, dtype=torch.float32)
        s_opened = torch.zeros((d_cnt,), device=self.device, dtype=torch.int32)
        self._scratch_cache[key] = (s_avail, s_parent, s_cump, s_opened)
        return s_avail, s_parent, s_cump, s_opened

    def build_tree_into_device_buffers(
        self,
        *,
        anchor_token: int,
        cand_ids_dev: Any,
        cand_logits_dev: Any,
        pred_cold_masks_dev: Any,
        packed_tree_dev: Any,
        out_tokens_dev: Any,
        m_bucket: int,
        anchor_cold_mask_dev: Any | None = None,
    ) -> None:
        """Build `m_bucket`-node tree directly into `out_tokens_dev` and `packed_tree_dev` with ZERO `.item()` calls."""
        d_cnt, b_cnt = int(cand_ids_dev.shape[0]), int(cand_ids_dev.shape[1])
        w_cnt = int(pred_cold_masks_dev.shape[2])
        m_use = max(2, int(m_bucket))

        if (
            HAS_TRITON
            and cand_ids_dev.is_cuda
            and w_cnt <= 32
            and d_cnt <= 16
            and b_cnt <= 32
        ):
            s_avail, s_parent, s_cump, s_opened = self._get_scratch(d_cnt, b_cnt)
            a_cold = (
                anchor_cold_mask_dev
                if anchor_cold_mask_dev is not None
                else torch.zeros((w_cnt,), device=cand_ids_dev.device, dtype=torch.int32)
            )
            _kflash_build_tree_32thread_kernel[(1,)](
                int(anchor_token),
                cand_ids_dev,
                cand_logits_dev,
                pred_cold_masks_dev,
                self.alpha_dev,
                self.beta_dev,
                a_cold,
                packed_tree_dev,
                out_tokens_dev,
                s_avail,
                s_parent,
                s_cump,
                s_opened,
                HAS_ANCHOR_COLD=(anchor_cold_mask_dev is not None),
                D=d_cnt,
                B=b_cnt,
                W=w_cnt,
                M_BUCKET=m_use,
                COLD_PENALTY=float(self.cold_miss_penalty),
                num_warps=1,
            )
            return

        dev = cand_ids_dev.device
        # Initialize node 0 (root anchor) with zero host sync
        out_tokens_dev[0] = int(anchor_token)
        t_parent = packed_tree_dev[0:m_use]
        t_depth = packed_tree_dev[m_use : 2 * m_use]
        t_anc = packed_tree_dev[2 * m_use : 3 * m_use]
        t_conv = packed_tree_dev[3 * m_use : 7 * m_use].view(m_use, 4)

        t_parent[0] = -1
        t_depth[0] = 0
        t_anc[0] = 1
        t_conv[0, 0] = -3
        t_conv[0, 1] = -2
        t_conv[0, 2] = -1
        t_conv[0, 3] = 0

        e_tree = (
            anchor_cold_mask_dev.clone()
            if anchor_cold_mask_dev is not None
            else torch.zeros((w_cnt,), device=dev, dtype=torch.int32)
        )

        # Precompute calibrated step probabilities [D, B]
        n_cal = min(d_cnt, int(self.alpha_dev.shape[0]))
        a_vec = self.alpha_dev[:n_cal].to(device=dev)
        b_vec = self.beta_dev[:n_cal].to(device=dev)
        if n_cal < d_cnt:
            pad_n = d_cnt - n_cal
            a_vec = torch.cat([a_vec, self.alpha_dev[-1:].expand(pad_n)])
            b_vec = torch.cat([b_vec, self.beta_dev[-1:].expand(pad_n)])
        p_step = torch.sigmoid(a_vec.unsqueeze(1) + b_vec.unsqueeze(1) * cand_logits_dev.to(torch.float32))

        d_range = torch.arange(d_cnt, device=dev, dtype=torch.int64)
        flat_range = torch.arange(d_cnt * b_cnt, device=dev, dtype=torch.int64)
        depth_opened = d_range == 0
        avail = depth_opened.unsqueeze(1).expand(d_cnt, b_cnt).clone()
        parent_of_d = torch.zeros((d_cnt,), device=dev, dtype=torch.int32)
        cum_p_of_d = torch.where(depth_opened, torch.ones((d_cnt,), device=dev, dtype=torch.float32), 0.0)

        flat_ids = cand_ids_dev.reshape(d_cnt * b_cnt)
        flat_masks = pred_cold_masks_dev.reshape(d_cnt * b_cnt, w_cnt)
        neg_inf = torch.tensor(-1.0e9, device=dev, dtype=torch.float32)

        for node_idx in range(1, m_use):
            diff = flat_masks & (~e_tree.unsqueeze(0))
            b0 = self._popcnt_lut[diff & 0xFF]
            b1 = self._popcnt_lut[(diff >> 8) & 0xFF]
            b2 = self._popcnt_lut[(diff >> 16) & 0xFF]
            b3 = self._popcnt_lut[(diff >> 24) & 0xFF]
            cold_cnt = (b0 + b1 + b2 + b3).sum(dim=-1).to(torch.float32)

            cand_cum_p = (cum_p_of_d.unsqueeze(1) * p_step).reshape(d_cnt * b_cnt)
            utility = cand_cum_p - self.cold_miss_penalty * cold_cnt
            scores = torch.where(avail.reshape(d_cnt * b_cnt), utility, neg_inf)

            best_flat = torch.argmax(scores)
            has_cand = scores[best_flat] > -0.5e9
            best_d = torch.div(best_flat, b_cnt, rounding_mode="floor")
            p_node_i64 = parent_of_d[best_d].to(torch.int64)

            out_tokens_dev[node_idx] = torch.where(has_cand, flat_ids[best_flat], out_tokens_dev[node_idx])
            t_parent[node_idx] = torch.where(has_cand, parent_of_d[best_d], t_parent[node_idx])
            t_depth[node_idx] = torch.where(has_cand, t_depth[p_node_i64] + 1, t_depth[node_idx])
            t_anc[node_idx] = torch.where(has_cand, t_anc[p_node_i64] | (1 << node_idx), t_anc[node_idx])
            t_conv[node_idx, 0:3] = torch.where(has_cand, t_conv[p_node_i64, 1:4], t_conv[node_idx, 0:3])
            node_idx_t = torch.tensor(node_idx, device=dev, dtype=torch.int32)
            t_conv[node_idx, 3] = torch.where(has_cand, node_idx_t, t_conv[node_idx, 3])

            e_tree = torch.where(has_cand, e_tree | flat_masks[best_flat], e_tree)
            avail = avail & ((~has_cand) | (flat_range != best_flat).view(d_cnt, b_cnt))

            next_d_mask = has_cand & (d_range == (best_d + 1)) & (~depth_opened)
            depth_opened = depth_opened | next_d_mask
            parent_of_d = torch.where(
                next_d_mask,
                torch.full((d_cnt,), node_idx, device=dev, dtype=torch.int32),
                parent_of_d,
            )
            cum_p_of_d = torch.where(next_d_mask, cand_cum_p[best_flat], cum_p_of_d)
            avail = avail | next_d_mask.unsqueeze(1)
