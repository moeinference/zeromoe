"""MoE-Native Cost-Aware Eco-Truncation Gate (`EVICT` + `EcoSpec` + Roofline synthesis)."""

from __future__ import annotations

from dataclasses import dataclass, field

# Default relative verification cost ratios T_verify(M) / T_verify(1) by hardware regime
# (measured on 256E-512E sparse MoE models; accounts for sublinear expert-union scattering).
_DEFAULT_COST_CURVES: dict[str, dict[int, float]] = {
    "mix_hbm": {
        1: 1.00,
        2: 1.25,
        3: 1.40,
        4: 1.55,
        6: 1.85,
        8: 2.15,
        12: 2.65,
        16: 3.15,
    },
    "hbm_device": {
        1: 1.00,
        2: 1.45,
        3: 1.75,
        4: 2.05,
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
        6: 2.75,
        8: 3.40,
        12: 4.60,
        16: 5.80,
    },
}


@dataclass
class EcoTruncationGate:
    """Selects optimal MoE verification length `m*` maximizing `E[accepted(m)] / (T_draft + T_verify(m+1))`.

    Prevents MoE *expert scattering* by truncating low-confidence tails of a parallel `DFlash` block
    before target verification, while guaranteeing 100% lossless greedy output.
    """

    regime: str = "hbm_device"
    draft_cost_ratio: float = 0.25  # DFlash CUDAGraph (~3-4 ms) / M=1 (~10.5 ms)
    prob_gamma: float = 0.35  # Calibrates parallel block-diffusion marginal probs to prefix acceptance
    min_gain_over_1tok: float = 1.02
    cost_curve: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.cost_curve:
            self.cost_curve = dict(_DEFAULT_COST_CURVES.get(self.regime, _DEFAULT_COST_CURVES["hbm_device"]))

    def verify_cost(self, m_total: int) -> float:
        """Interpolate relative MoE verification cost `T_verify(M) / T_verify(1)` for `M = m_draft + 1`."""
        m = max(1, int(m_total))
        if m in self.cost_curve:
            return self.cost_curve[m]
        keys = sorted(self.cost_curve.keys())
        if m <= keys[0]:
            return self.cost_curve[keys[0]]
        if m >= keys[-1]:
            # Linear extrapolation from last two measured points
            k1, k2 = keys[-2], keys[-1]
            slope = (self.cost_curve[k2] - self.cost_curve[k1]) / float(max(1, k2 - k1))
            return self.cost_curve[k2] + slope * (m - k2)
        for i in range(len(keys) - 1):
            lo, hi = keys[i], keys[i + 1]
            if lo < m < hi:
                frac = (m - lo) / float(hi - lo)
                return self.cost_curve[lo] + frac * (self.cost_curve[hi] - self.cost_curve[lo])
        return float(m)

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
