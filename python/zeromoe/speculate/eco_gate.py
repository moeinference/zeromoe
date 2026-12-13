"""MoE-Native Cost-Aware Eco-Truncation Gate & Per-Bucket Kernel Calibration (`EcoSpec` + `arXiv:2610.34440`)."""

from __future__ import annotations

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
    prob_gamma: float = 0.35  # Calibrates parallel block-diffusion marginal probs to prefix acceptance
    min_gain_over_1tok: float = 1.02
    cost_curve: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.cost_curve:
            self.cost_curve = dict(_DEFAULT_COST_CURVES.get(self.regime, _DEFAULT_COST_CURVES["hbm_device"]))

    def update_cost_curve(self, measured_cost_curve: dict[int, float]) -> None:
        """Inject live hardware-calibrated `T(M)/T(1)` verification cost ratios."""
        if not measured_cost_curve:
            return
        t1 = max(1e-6, float(measured_cost_curve.get(1, 1.0)))
        normed = {int(k): max(1.0 if int(k) == 1 else 1.01, float(v) / t1) for k, v in measured_cost_curve.items()}
        normed[1] = 1.0
        self.cost_curve.update(normed)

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

    def select_draft_len(
        self,
        token_probs: list[float],
        *,
        max_k: int | None = None,
        allowed_m_buckets: tuple[int, ...] | None = None,
    ) -> int:
        """Return optimal number of draft tokens `k* in 0..len(token_probs)` to send to MoE verification."""
        if not token_probs:
            return 0
        limit = min(len(token_probs), int(max_k)) if max_k is not None else len(token_probs)
        if limit <= 0:
            return 0

        baseline_rate = 1.0 / max(1e-6, self.verify_cost(1))
        best_rate = baseline_rate * self.min_gain_over_1tok
        best_k = 0
        bucket_set = set(allowed_m_buckets) if allowed_m_buckets else None

        cum_accept_prob = 1.0
        expected_tokens = 1.0  # Bonus token is always accepted
        for k in range(1, limit + 1):
            p = max(0.0, min(1.0, float(token_probs[k - 1])))
            p_cal = p**self.prob_gamma if p > 0.0 else 0.0
            cum_accept_prob *= p_cal
            expected_tokens += cum_accept_prob
            if bucket_set is not None and (k + 1) not in bucket_set:
                continue
            tot_cost = self.draft_cost_ratio + self.verify_cost(k + 1)
            rate = expected_tokens / max(1e-6, tot_cost)
            if rate > best_rate:
                best_rate = rate
                best_k = k
        return best_k


def calibrate_bucket_kernels_and_cost_curve(
    model: Any,
    buckets: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8),
    *,
    iters: int = 4,
) -> dict[int, float]:
    """Micro-benchmark `per-slot` vs `dedup` MoE kernels on Layer 0 (`<0.2s`) and return `T(M)/T(1)` curve.

    Pins the empirically faster kernel per bucket `M in {2, 3, 4}` on CUDA Triton and Apple Metal,
    and blends Layer-0 MoE scaling with dense trunk overhead to supply an accurate hardware `cost_curve`.
    """
    clean_b = tuple(sorted({max(1, int(b)) for b in buckets}))
    if not getattr(model, "blocks", None):
        return {b: (1.0 if b == 1 else 1.0 + 0.35 * (b - 1)) for b in clean_b}

    moe0 = model.blocks[0].moe
    num_e = int(moe0.num_experts)
    top_k = int(moe0.router.top_k)
    h_dim = int(model.hidden_dim)
    rng = np.random.default_rng(7)

    # Generate realistic Zipf-skewed expert indices (`s=1.05`) so overlap matches live MoE routing
    ranks = np.arange(1, num_e + 1, dtype=np.float64)
    probs = (ranks**-1.05) / np.sum(ranks**-1.05)

    def _sample_ids(m_val: int) -> np.ndarray:
        rows = [rng.choice(num_e, size=min(top_k, num_e), replace=False, p=probs) for _ in range(m_val)]
        return np.asarray(rows, dtype=np.int32)

    moe_ms: dict[int, float] = {}
    changed_cg = False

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
