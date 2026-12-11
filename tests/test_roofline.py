from __future__ import annotations

from pathlib import Path

import pytest

from zeromoe.models.registry import HybridMoEModel
from zeromoe.roofline import BusBandwidth, build_roofline, estimate_token_traffic

from .test_blocks_and_models import _build_synthetic_qwen4_slab


def test_roofline_counts_weights_not_state_and_bounds_are_consistent(tmp_path: Path) -> None:
    slab_dir = tmp_path / "q4.zmoe"
    _build_synthetic_qwen4_slab(slab_dir)
    backend = "mlx"
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        backend = "torch"

    m_full = HybridMoEModel.from_zmoe(slab_dir, memory_budget_gb=8.0, policy="strict-int4", backend=backend)
    tr_full = estimate_token_traffic(m_full)
    assert tr_full.dense_bytes > 0
    assert tr_full.routed_nvme_bytes == 0.0

    # Decoding must not change weight byte counts (KV / ring buffers are excluded).
    _ = m_full.forward([1, 2, 3, 4])
    assert estimate_token_traffic(m_full).dense_bytes == pytest.approx(tr_full.dense_bytes)

    m_ssd = HybridMoEModel.from_zmoe(slab_dir, cold_ssd=True, policy="strict-int4", backend=backend)
    tr_ssd = estimate_token_traffic(m_ssd)
    assert tr_ssd.routed_nvme_bytes > 0.0

    bw = BusBandwidth("test", backend, 100.0, None, 5.0, True)
    rep = build_roofline(bw, tr_ssd)
    assert rep.overlap_tok_s >= rep.serial_tok_s
    assert rep.bound in {"device", "nvme", "link"}
    eff = rep.efficiency(rep.overlap_tok_s / 2)
    assert eff["pct_of_overlap_physics"] == pytest.approx(50.0, abs=0.2)
    assert "of physics" in rep.format(rep.overlap_tok_s / 2)
