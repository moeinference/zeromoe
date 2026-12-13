"""MoE-Native Cost-Aware Eco-Truncation Gate & Per-Bucket Kernel Calibration (`EcoSpec` + `arXiv:2610.34440`)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Default relative verification cost ratios T_verify(M) / T_verify(1) by hardware regime
# (measured on 256E-512E sparse MoE models; accounts for sublinear expert-union scattering).
_DEFAULT_COST_CURVES: dict[str, dict[int, float]] = {
    "mix_hbm": {
        1: 1.00,
        2: 1.45,
        3: 1.75,
        4: 2.00,
        5: 2.18,
        6: 2.36,
        8: 2.74,
        12: 3.55,
        16: 4.35,
    },
    "hbm_device": {
        1: 1.00,
        2: 1.45,
        3: 1.75,
        4: 2.05,
        5: 2.50,
        6: 2.95,
        8: 3.37,
        12: 4.26,
        16: 5.20,
    },
    "pcie_uva": {
        1: 1.00,
        2: 1.55,
        3: 1.88,
        4: 2.15,
        5: 2.55,
        6: 2.95,
        8: 3.70,
        12: 5.10,
        16: 6.40,
    },
    "nvme_ssd": {
        1: 1.00,
        2: 1.45,
        3: 1.75,
        4: 2.05,
        5: 2.40,
        6: 2.75,
        8: 3.40,
        12: 4.60,
        16: 5.80,
    },
}


@dataclass
class EcoTruncationGate:
    """Selects optimal MoE verification length `m*` maximizing `E[accepted(m)] / (T_draft + T_verify(m+1))`.

    Prevents MoE *expert scattering* by truncating low-confidence tails of a parallel `DFlash` / `MTP` block
    before target verification, while guaranteeing 100% lossless greedy output.
    """

    regime: str = "hbm_device"
    draft_cost_ratio: float = 0.25  # Drafter CUDAGraph / M=1 verify ratio
    prob_gamma: float = 1.0  # 1.0 for autoregressive MTP/ZeroMoE-Draft; 0.35 override for 1-step masked DFlash
    min_gain_over_1tok: float = 1.02
    cost_curve: dict[int, float] = field(default_factory=dict)
    _k_star_table: list[tuple[float, int]] = field(default_factory=list, init=False, repr=False)
    _k_star_bucket_tables: dict[tuple[int, ...], list[tuple[float, int]]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if not self.cost_curve:
            self.cost_curve = dict(_DEFAULT_COST_CURVES.get(self.regime, _DEFAULT_COST_CURVES["hbm_device"]))
        self._refresh_k_star_tables()

    def _refresh_k_star_tables(self) -> None:
        self._k_star_bucket_tables.clear()
        self._k_star_table = self.build_k_star_table(max_k=15, grid_steps=101)

    def update_cost_curve(self, measured_cost_curve: dict[int, float]) -> None:
        """Inject live hardware-calibrated `T(M)/T(1)` verification cost ratios and refresh `_k_star_table`."""
        if not measured_cost_curve:
            return
        t1 = max(1e-6, float(measured_cost_curve.get(1, 1.0)))
        normed = {int(k): max(1.0 if int(k) == 1 else 1.01, float(v) / t1) for k, v in measured_cost_curve.items()}
        normed[1] = 1.0
        self.cost_curve.update(normed)
        self._refresh_k_star_tables()

    def verify_cost(self, m_total: int) -> float:
        """Interpolate relative MoE verification cost `T_verify(M) / T_verify(1)` for `M = m_draft + 1`."""
        m = max(1, int(m_total))
        if m in self.cost_curve:
            return self.cost_curve[m]
        keys = sorted(self.cost_curve.keys())
        if m <= keys[0]:
            return self.cost_curve[keys[0]]
        if m >= keys[-1]:
            k1, k2 = keys[-2], keys[-1]
            slope = (self.cost_curve[k2] - self.cost_curve[k1]) / float(max(1, k2 - k1))
            return self.cost_curve[k2] + slope * (m - k2)
        for i in range(len(keys) - 1):
            lo, hi = keys[i], keys[i + 1]
            if lo < m < hi:
                frac = (m - lo) / float(hi - lo)
                return self.cost_curve[lo] + frac * (self.cost_curve[hi] - self.cost_curve[lo])
        return float(m)

    def select_k_star_for_alpha(
        self,
        alpha: float,
        *,
        max_k: int = 11,
        allowed_m_buckets: tuple[int, ...] | None = None,
    ) -> int:
        """Exact roof-optimal depth `K*(alpha)` maximizing `(1 - alpha^(K+1)) / ((1 - alpha) * (c_d + c_v(K+1)))`."""
        a = max(0.0, min(1.0, float(alpha)))
        limit = max(0, int(max_k))
        if limit <= 0 or a <= 0.0:
            return 0
        baseline_rate = 1.0 / max(1e-6, self.verify_cost(1))
        best_rate = baseline_rate * self.min_gain_over_1tok
        best_k = 0
        bucket_set = set(allowed_m_buckets) if allowed_m_buckets else None

        cum_p = 1.0
        exp_tok = 1.0
        for k in range(1, limit + 1):
            cum_p *= a
            exp_tok += cum_p
            if bucket_set is not None and (k + 1) not in bucket_set:
                continue
            rate = exp_tok / max(1e-6, self.draft_cost_ratio + self.verify_cost(k + 1))
            if rate > best_rate:
                best_rate = rate
                best_k = k
        return best_k

    def build_k_star_table(
        self,
        *,
        max_k: int = 11,
        allowed_m_buckets: tuple[int, ...] | None = None,
        grid_steps: int = 101,
    ) -> list[tuple[float, int]]:
        """Precompute monotone staircase `[(alpha, K*(alpha)), ...]` over `alpha in [0, 1]` (`arXiv:2610.34440`)."""
        steps = max(2, int(grid_steps))
        out: list[tuple[float, int]] = []
        running_max_k = 0
        for idx in range(steps):
            alpha = idx / float(steps - 1)
            k_opt = self.select_k_star_for_alpha(alpha, max_k=max_k, allowed_m_buckets=allowed_m_buckets)
            if k_opt < running_max_k:
                k_opt = running_max_k
            else:
                running_max_k = k_opt
            out.append((round(alpha, 4), k_opt))
        return out

    def lookup_k_star(
        self,
        alpha: float,
        *,
        max_k: int | None = None,
        allowed_m_buckets: tuple[int, ...] | None = None,
    ) -> int:
        """O(1) lookup of roof-optimal draft depth `K*(alpha)` from precomputed `self._k_star_table`."""
        a = max(0.0, min(1.0, float(alpha)))
        if a <= 0.0:
            return 0
        if allowed_m_buckets:
            b_key = tuple(sorted({int(b) for b in allowed_m_buckets if int(b) >= 2}))
            if not b_key:
                return 0
            table = self._k_star_bucket_tables.get(b_key)
            if table is None:
                steps = max(2, len(self._k_star_table) or 101)
                table = self.build_k_star_table(max_k=15, allowed_m_buckets=b_key, grid_steps=steps)
                self._k_star_bucket_tables[b_key] = table
        else:
            table = self._k_star_table
        if not table:
            return 0
        steps_m1 = max(1, len(table) - 1)
        idx = max(1, min(steps_m1, int(round(a * steps_m1))))
        k_val = int(table[idx][1])
        if max_k is not None:
            lim = max(0, int(max_k))
            if k_val > lim:
                if allowed_m_buckets:
                    k_val = self.select_k_star_for_alpha(a, max_k=lim, allowed_m_buckets=allowed_m_buckets)
                else:
                    k_val = lim
        return k_val

    def select_m(
        self,
        draft_probs: list[float],
        *,
        predicted_cold_misses: int = 0,
        max_k: int | None = None,
        allowed_m_buckets: tuple[int, ...] | None = None,
        prob_gamma: float | None = None,
    ) -> int:
        """Return optimal verification batch size `M = 1 + k*` (`M == 1` means 0 extra draft tokens)."""
        if not draft_probs:
            return 1
        limit = min(len(draft_probs), int(max_k)) if max_k is not None else len(draft_probs)
        if limit <= 0:
            return 1

        eff_gamma = self.prob_gamma if prob_gamma is None else float(prob_gamma)
        miss_unit = 0.35 if self.regime == "nvme_ssd" else (0.12 if self.regime == "pcie_uva" else 0.05)
        total_cold_pen = max(0, int(predicted_cold_misses)) * miss_unit

        baseline_rate = 1.0 / max(1e-6, self.verify_cost(1))
        best_rate = baseline_rate * self.min_gain_over_1tok
        best_k = 0
        bucket_set = set(allowed_m_buckets) if allowed_m_buckets else None

        cum_accept_prob = 1.0
        expected_tokens = 1.0
        for k in range(1, limit + 1):
            p = max(0.0, min(1.0, float(draft_probs[k - 1])))
            p_cal = (p**eff_gamma) if p > 0.0 else 0.0
            cum_accept_prob *= p_cal
            expected_tokens += cum_accept_prob
            bar_alpha = (cum_accept_prob ** (1.0 / float(k))) if cum_accept_prob > 0.0 else 0.0
            k_star_cap = self.lookup_k_star(bar_alpha, max_k=limit, allowed_m_buckets=allowed_m_buckets)
            if k > k_star_cap:
                continue
            if bucket_set is not None and (k + 1) not in bucket_set:
                continue
            cold_cost_k = total_cold_pen * (float(k) / float(limit))
            tot_cost = self.draft_cost_ratio + self.verify_cost(k + 1) + cold_cost_k
            rate = expected_tokens / max(1e-6, tot_cost)
            if rate > best_rate:
                best_rate = rate
                best_k = k
        return 1 + best_k

    def select_draft_len(
        self,
        token_probs: list[float],
        *,
        max_k: int | None = None,
        allowed_m_buckets: tuple[int, ...] | None = None,
        predicted_cold_misses: int = 0,
        prob_gamma: float | None = None,
    ) -> int:
        """Return optimal number of draft tokens `k* in 0..len(token_probs)` to send to MoE verification."""
        return max(
            0,
            self.select_m(
                token_probs,
                predicted_cold_misses=predicted_cold_misses,
                max_k=max_k,
                allowed_m_buckets=allowed_m_buckets,
                prob_gamma=prob_gamma,
            )
            - 1,
        )


def calibrate_bucket_kernels_and_cost_curve(
    model: Any,
    buckets: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 12),
    *,
    iters: int = 4,
    autotune: bool = False,
) -> dict[int, float]:
    """Configure per-bucket MoE kernels and return `T(M)/T(1)` verification cost curve.

    By default (`autotune=False`), uses architecture-aware deterministic kernel selection on CUDA Triton
    and Apple Metal (`0` wall-clock startup timing races, `100%` reproducible across runs). Pass
    `autotune=True` (or `ZEROMOE_AUTOTUNE_KERNELS=1`) to run empirical Layer-0 micro-benchmarks.
    """
    clean_b = tuple(sorted({max(1, int(b)) for b in buckets}))
    if not getattr(model, "blocks", None):
        return {b: (1.0 if b == 1 else 1.0 + 0.35 * (b - 1)) for b in clean_b}

    moe0 = model.blocks[0].moe
    num_e = int(moe0.num_experts)
    top_k = int(moe0.router.top_k)
    inter_dim = int(moe0.inter_dim)
    h_dim = int(model.hidden_dim)
    changed_cg = False
    eff_autotune = bool(autotune or os.environ.get("ZEROMOE_AUTOTUNE_KERNELS") == "1")

    if not eff_autotune:
        if getattr(model, "backend", "torch") == "torch":
            import torch

            from zeromoe.kernels.cuda_triton_moe import (
                select_moe_bucket_kernel_deterministic,
                set_cuda_bucket_per_slot,
            )

            dev = getattr(model, "device", "cpu")
            sm_major = 8
            if str(dev).startswith("cuda") and torch.cuda.is_available():
                sm_major = int(torch.cuda.get_device_capability(dev)[0])
            for m_val in clean_b:
                k_choice = select_moe_bucket_kernel_deterministic(m_val, num_e, top_k, inter_dim, sm_major)
                win_ps = k_choice == "per_slot_gemv"
                if set_cuda_bucket_per_slot(m_val, win_ps):
                    changed_cg = True
                for blk in model.blocks:
                    r_b = getattr(blk.moe, "cuda_runner", None)
                    if r_b is not None:
                        if win_ps:
                            r_b.per_slot_m_buckets.add(m_val)
                        else:
                            r_b.per_slot_m_buckets.discard(m_val)
            if changed_cg and getattr(model, "_cg_enabled", False) and getattr(model, "_cg_graphs", None):
                model._reset_cuda_graphs()
        elif getattr(model, "backend", "mlx") == "mlx":
            from zeromoe.kernels.apple_metal_moe import (
                select_metal_moe_bucket_kernel_deterministic,
                set_metal_bucket_per_slot,
                set_metal_bucket_simdmat,
            )

            for m_val in clean_b:
                k_choice = select_metal_moe_bucket_kernel_deterministic(m_val, num_e, top_k, inter_dim)
                set_metal_bucket_per_slot(m_val, k_choice == "per_slot")
                set_metal_bucket_simdmat(m_val, k_choice == "simdgroup_matrix")

        if not getattr(model, "is_mode_a", True):
            det_regime = "nvme_ssd"
        elif getattr(model, "backend", "torch") == "torch" and any(
            bool(getattr(b.moe, "use_cuda_uva_for_warm", False)) for b in model.blocks
        ):
            det_regime = "pcie_uva"
        elif getattr(model, "pool", None) is not None and model.pool.hot_cap > 0 and model.pool.warm_cap > 0:
            det_regime = "mix_hbm"
        else:
            det_regime = "hbm_device"
        g_det = EcoTruncationGate(regime=det_regime, cost_curve=dict(_DEFAULT_COST_CURVES[det_regime]))
        return {b: round(g_det.verify_cost(b), 4) for b in clean_b}

    rng = np.random.default_rng(7)

    # Generate realistic Zipf-skewed expert indices (`s=1.05`) so overlap matches live MoE routing
    ranks = np.arange(1, num_e + 1, dtype=np.float64)
    probs = (ranks**-1.05) / np.sum(ranks**-1.05)

    def _sample_ids(m_val: int) -> np.ndarray:
        rows = [rng.choice(num_e, size=min(top_k, num_e), replace=False, p=probs) for _ in range(m_val)]
        return np.asarray(rows, dtype=np.int32)

    moe_ms: dict[int, float] = {}

    if getattr(model, "backend", "torch") == "torch" and getattr(moe0, "cuda_bank", None) is not None:
        import torch

        from zeromoe.kernels.cuda_triton_moe import set_cuda_bucket_per_slot

        runner = moe0.cuda_runner
        bank = moe0.cuda_bank
        dev = model.device
        if runner is not None and bank is not None and str(dev).startswith("cuda") and torch.cuda.is_available():
            dt = bank.hot_s13.dtype if bank.has_hot else torch.bfloat16
            if torch.cuda.get_device_capability(dev)[0] >= 8:
                dt = torch.bfloat16
            for m_val in clean_b:
                x_t = torch.randn((m_val, h_dim), device=dev, dtype=dt)
                e_t = torch.as_tensor(_sample_ids(m_val), device=dev, dtype=torch.int32)
                w_t = torch.full((m_val, top_k), 1.0 / max(1, top_k), device=dev, dtype=dt)
                if m_val == 1 or m_val > 4:
                    _ = runner.forward(x_t, e_t, w_t, bank, force_per_slot=(m_val == 1))
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ = runner.forward(x_t, e_t, w_t, bank, force_per_slot=(m_val == 1))
                    torch.cuda.synchronize(dev)
                    moe_ms[m_val] = ((time.perf_counter() - t0) * 1000.0) / iters
                else:
                    _ = runner.forward(x_t, e_t, w_t, bank, force_per_slot=True)
                    _ = runner.forward(x_t, e_t, w_t, bank, force_per_slot=False)
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ = runner.forward(x_t, e_t, w_t, bank, force_per_slot=True)
                    torch.cuda.synchronize(dev)
                    ms_ps = ((time.perf_counter() - t0) * 1000.0) / iters

                    t1 = time.perf_counter()
                    for _ in range(iters):
                        _ = runner.forward(x_t, e_t, w_t, bank, force_per_slot=False)
                    torch.cuda.synchronize(dev)
                    ms_dd = ((time.perf_counter() - t1) * 1000.0) / iters

                    win_ps = ms_ps <= ms_dd
                    if set_cuda_bucket_per_slot(m_val, win_ps):
                        changed_cg = True
                    for blk in model.blocks:
                        r_b = getattr(blk.moe, "cuda_runner", None)
                        if r_b is not None:
                            if win_ps:
                                r_b.per_slot_m_buckets.add(m_val)
                            else:
                                r_b.per_slot_m_buckets.discard(m_val)
                    moe_ms[m_val] = min(ms_ps, ms_dd)
            if changed_cg and getattr(model, "_cg_enabled", False) and getattr(model, "_cg_graphs", None):
                model._reset_cuda_graphs()

    elif getattr(model, "backend", "mlx") == "mlx" and getattr(moe0, "metal_bank", None) is not None:
        import mlx.core as mx

        from zeromoe.kernels.apple_metal_moe import (
            metal_moe_2plus2_forward,
            set_metal_bucket_per_slot,
            set_metal_bucket_simdmat,
        )

        mbank = moe0.metal_bank
        for m_val in clean_b:
            x_m = mx.array(rng.standard_normal((m_val, h_dim)).astype(np.float16))
            e_m = mx.array(_sample_ids(m_val))
            w_m = mx.full((m_val, top_k), 1.0 / max(1, top_k), dtype=mx.float16)
            if m_val == 1:
                mx.eval(metal_moe_2plus2_forward(x_m, e_m, w_m, mbank, force_per_slot=True))
                t0 = time.perf_counter()
                for _ in range(iters):
                    mx.eval(metal_moe_2plus2_forward(x_m, e_m, w_m, mbank, force_per_slot=True))
                moe_ms[m_val] = ((time.perf_counter() - t0) * 1000.0) / iters
            elif m_val < 4:
                set_metal_bucket_per_slot(m_val, False)
                mx.eval(metal_moe_2plus2_forward(x_m, e_m, w_m, mbank, force_per_slot=False))
                t1 = time.perf_counter()
                for _ in range(iters):
                    mx.eval(metal_moe_2plus2_forward(x_m, e_m, w_m, mbank, force_per_slot=False))
                moe_ms[m_val] = ((time.perf_counter() - t1) * 1000.0) / iters
            else:
                set_metal_bucket_per_slot(m_val, False)
                mx.eval(
                    metal_moe_2plus2_forward(
                        x_m, e_m, w_m, mbank, force_per_slot=False, use_simdgroup_matrix=False
                    )
                )
                mx.eval(
                    metal_moe_2plus2_forward(
                        x_m, e_m, w_m, mbank, force_per_slot=False, use_simdgroup_matrix=True
                    )
                )
                t1 = time.perf_counter()
                for _ in range(iters):
                    mx.eval(
                        metal_moe_2plus2_forward(
                            x_m, e_m, w_m, mbank, force_per_slot=False, use_simdgroup_matrix=False
                        )
                    )
                ms_octa = ((time.perf_counter() - t1) * 1000.0) / iters

                t2 = time.perf_counter()
                for _ in range(iters):
                    mx.eval(
                        metal_moe_2plus2_forward(
                            x_m, e_m, w_m, mbank, force_per_slot=False, use_simdgroup_matrix=True
                        )
                    )
                ms_sm = ((time.perf_counter() - t2) * 1000.0) / iters
                win_sm = ms_sm < ms_octa
                set_metal_bucket_simdmat(m_val, win_sm)
                moe_ms[m_val] = min(ms_octa, ms_sm)

    if 1 in moe_ms and moe_ms[1] > 1e-6:
        # Whole-step time blends ~55% MoE expert memory time + ~45% batch-flat dense/mixer time for M <= 12
        base_m1 = moe_ms[1]
        curve: dict[int, float] = {1: 1.0}
        for b in clean_b:
            if b == 1:
                continue
            moe_ratio = max(1.0, moe_ms.get(b, base_m1 * b) / base_m1)
            dense_ratio = 1.0 + 0.04 * (b - 1)
            curve[b] = round(max(1.02, 0.55 * moe_ratio + 0.45 * dense_ratio), 4)
        return curve

    fallback = _DEFAULT_COST_CURVES["mix_hbm"]
    g_tmp = EcoTruncationGate(cost_curve=dict(fallback))
    return {b: round(g_tmp.verify_cost(b), 4) for b in clean_b}
