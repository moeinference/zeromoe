from __future__ import annotations

import numpy as np
import pytest

from zeromoe.blocks.mixers import StandardGQAMixer
from zeromoe.kernels import HAS_MLX, HAS_TORCH

BACKENDS = [b for b, ok in (("mlx", HAS_MLX), ("torch", HAS_TORCH)) if ok]


def _to_np(x):
    if hasattr(x, "detach"):
        return x.detach().float().cpu().numpy()
    return np.array(x, dtype=np.float32)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cursor_kv_snapshot_restores_exactly_after_branch_overwrite(backend: str) -> None:
    rng = np.random.default_rng(0)
    h = 64
    mk = lambda o, i: (rng.standard_normal((o, i)) * 0.05).astype(np.float32)  # noqa: E731
    mixer = StandardGQAMixer(
        hidden_dim=h,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        q_proj_w=mk(64, h),
        k_proj_w=mk(32, h),
        v_proj_w=mk(32, h),
        o_proj_w=mk(h, 64),
        backend=backend,
    )
    if backend == "mlx":
        import mlx.core as mx

        arr = lambda a: mx.array(a.astype(np.float16))  # noqa: E731
    else:
        import torch

        arr = lambda a: torch.as_tensor(a, dtype=torch.float16)  # noqa: E731

    prefix = arr(rng.standard_normal((10, h)).astype(np.float32))
    branch_a = arr(rng.standard_normal((3, h)).astype(np.float32))
    branch_b = arr(rng.standard_normal((5, h)).astype(np.float32))

    mixer.forward(prefix)
    snap = mixer.export_state(cursor_only=True)
    assert snap[0] == "cursor" and snap[2] == 10
    out_a1 = _to_np(mixer.forward(branch_a))

    mixer.import_state(snap)
    mixer.forward(branch_b)  # overwrites positions 10..14 (abandoned branch A tail)

    mixer.import_state(snap)
    out_a2 = _to_np(mixer.forward(branch_a))
    np.testing.assert_allclose(out_a1, out_a2, rtol=1e-3, atol=1e-3)
    assert mixer.seq_len() == 13


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_gqa_folded_prefill_attention_matches_expanded_reference() -> None:
    import torch
    import torch.nn.functional as F

    from zeromoe.blocks.mixers import _sdpa_prefill

    torch.manual_seed(0)
    hq, hkv, d, start, t = 8, 2, 32, 300, 70
    s = start + t
    q = torch.randn(t, hq, d)
    k = torch.randn(s, hkv, d)
    v = torch.randn(s, hkv, d)
    for window in (None, 64):
        out = _sdpa_prefill(q, k, v, start, d**-0.5, window, q_block=32)
        pos = torch.arange(start, s)[:, None]
        kid = torch.arange(s)[None, :]
        mask = kid <= pos
        if window is not None:
            mask = mask & ((pos - kid) < window)
        ref = F.scaled_dot_product_attention(
            q.permute(1, 0, 2)[None],
            k.permute(1, 0, 2)[None].repeat_interleave(hq // hkv, 1),
            v.permute(1, 0, 2)[None].repeat_interleave(hq // hkv, 1),
            attn_mask=mask[None, None],
            scale=d**-0.5,
        )[0].permute(1, 0, 2)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
