"""Live physics roofline: how close is every decode step to the hardware limit.

ZeroMoE law #1: know the physics. At startup we measure the three buses that can move
weights (device memory, host->device link, NVMe), count the bytes a decoded token has to
move through each of them for the *current* tier placement, and report achieved
throughput as a percentage of the physical upper bound.

Two bounds are reported:
- ``serial``: buses used one after another (what a naive engine achieves at best).
- ``overlap``: all buses busy at once (law #4); the true physical ceiling.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from zeromoe.hw_profile import measure_nvme_bandwidth_gb_s

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:  # pragma: no cover
    HAS_MLX = False


@dataclass(frozen=True)
class BusBandwidth:
    """Measured sustained read bandwidth of every bus that can carry weights (GB/s, 1e9)."""

    device_name: str
    backend: str
    device_mem_gb_s: float
    host_to_device_gb_s: float | None
    nvme_gb_s: float | None
    unified_memory: bool


@dataclass(frozen=True)
class TokenTraffic:
    """Bytes one decoded token moves through each bus for the current tier placement."""

    dense_bytes: float
    routed_device_bytes: float
    routed_link_bytes: float
    routed_nvme_bytes: float
    tier_mass: dict[str, float] = field(default_factory=dict)
    kv_bytes: float = 0.0
    recurrent_state_bytes: float = 0.0
    context_tokens: int = 0

    @property
    def device_bytes(self) -> float:
        return self.dense_bytes + self.routed_device_bytes + self.kv_bytes + self.recurrent_state_bytes


@dataclass(frozen=True)
class RooflineReport:
    bandwidth: BusBandwidth
    traffic: TokenTraffic
    t_device_ms: float
    t_link_ms: float
    t_nvme_ms: float
    serial_tok_s: float
    overlap_tok_s: float
    bound: str

    def efficiency(self, measured_tok_s: float, tokens_per_step: float = 1.0) -> dict[str, float]:
        """Efficiency of a measured run. `tokens_per_step` > 1 for speculative windows."""
        per_step_tok_s = measured_tok_s / max(tokens_per_step, 1e-9)
        return {
            "measured_tok_s": round(measured_tok_s, 2),
            "pct_of_overlap_physics": round(100.0 * per_step_tok_s / self.overlap_tok_s, 1),
            "pct_of_serial_physics": round(100.0 * per_step_tok_s / self.serial_tok_s, 1),
        }

    def format(self, measured_tok_s: float | None = None, tokens_per_step: float = 1.0) -> str:
        bw = self.bandwidth
        link_s = "" if bw.host_to_device_gb_s is None else f", link {bw.host_to_device_gb_s:.1f} GB/s"
        nvme_s = "" if bw.nvme_gb_s is None else f", nvme {bw.nvme_gb_s:.1f} GB/s"
        line = (
            f"[roofline] {bw.device_name}: device {bw.device_mem_gb_s:.0f} GB/s{link_s}{nvme_s}"
            f" | per token: device {self.traffic.device_bytes / 2**20:.0f} MiB ({self.t_device_ms:.2f} ms)"
            f", link {self.traffic.routed_link_bytes / 2**20:.0f} MiB ({self.t_link_ms:.2f} ms)"
            f", nvme {self.traffic.routed_nvme_bytes / 2**20:.0f} MiB ({self.t_nvme_ms:.2f} ms)"
            f" | physics {self.overlap_tok_s:.0f} tok/s ({self.bound}-bound), serial {self.serial_tok_s:.0f} tok/s"
        )
        if measured_tok_s is not None:
            eff = self.efficiency(measured_tok_s, tokens_per_step)
            line += f" | achieved {measured_tok_s:.1f} tok/s = {eff['pct_of_overlap_physics']:.0f}% of physics"
        return line

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sync(backend: str) -> None:
    if backend == "torch":
        torch.cuda.synchronize()


def measure_bus_bandwidth(
    backend: str,
    *,
    device: Any = None,
    nvme_probe_dir: str | Path | None = None,
    nvme_probe_mb: int = 256,
    buf_mib: int = 1024,
    iters: int = 8,
) -> BusBandwidth:
    """Measure sustained read bandwidth of device memory, host->device link, and NVMe."""
    nvme = measure_nvme_bandwidth_gb_s(probe_dir=nvme_probe_dir, probe_mb=nvme_probe_mb) if nvme_probe_dir else None
    nbytes = buf_mib * 2**20

    if backend == "torch" and HAS_TORCH and torch.cuda.is_available():
        dev = device or torch.device("cuda")
        x = torch.empty(nbytes // 4, dtype=torch.float32, device=dev).uniform_()
        torch.sum(x)
        _sync("torch")
        t0 = time.perf_counter()
        for _ in range(iters):
            torch.sum(x)
        _sync("torch")
        dev_bw = nbytes * iters / (time.perf_counter() - t0) / 1e9
        del x

        h_bytes = min(nbytes, 512 * 2**20)
        h = torch.empty(h_bytes, dtype=torch.uint8, pin_memory=True)
        d = torch.empty(h_bytes, dtype=torch.uint8, device=dev)
        d.copy_(h, non_blocking=True)
        _sync("torch")
        t0 = time.perf_counter()
        for _ in range(iters):
            d.copy_(h, non_blocking=True)
        _sync("torch")
        link_bw = h_bytes * iters / (time.perf_counter() - t0) / 1e9
        del h, d
        torch.cuda.empty_cache()
        name = torch.cuda.get_device_name(dev)
        return BusBandwidth(name, "torch", round(dev_bw, 1), round(link_bw, 2), nvme, False)

    if backend == "mlx" and HAS_MLX:
        x = mx.random.uniform(shape=(nbytes // 4,), dtype=mx.float32)
        mx.eval(x)
        mx.eval(mx.sum(x))
        t0 = time.perf_counter()
        for _ in range(iters):
            mx.eval(mx.sum(x))
        dev_bw = nbytes * iters / (time.perf_counter() - t0) / 1e9
        del x
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        name = str(info.get("device_name", "Apple Silicon"))
        return BusBandwidth(name, "mlx", round(dev_bw, 1), None, nvme, True)

    a = np.random.rand(nbytes // 8)
    t0 = time.perf_counter()
    for _ in range(max(2, iters // 4)):
        float(a.sum())
    cpu_bw = nbytes * max(2, iters // 4) / (time.perf_counter() - t0) / 1e9
    return BusBandwidth("CPU", "cpu", round(cpu_bw, 1), None, nvme, True)


_STATE_ATTR_PREFIXES = (
    "_k_cache",
    "_v_cache",
    "_cg_",
    "_state",
    "_conv_buf",
    "_ring",
    "_scratch",
    "_idx_",
    "_pooled_",
    "_blk_",
)


def _array_nbytes(v: Any) -> int:
    if HAS_TORCH and isinstance(v, torch.Tensor):
        return int(v.numel() * v.element_size())
    if HAS_MLX and isinstance(v, mx.array):
        return int(v.nbytes)
    if isinstance(v, np.ndarray):
        return int(v.nbytes)
    return 0


def _weight_bytes(obj: Any, seen: set[int], depth: int = 0) -> int:
    """Sum bytes of weight tensors reachable from `obj`, skipping caches, KV and scratch state."""
    if obj is None or id(obj) in seen or depth > 6:
        return 0
    seen.add(id(obj))
    nb = _array_nbytes(obj)
    if nb:
        return nb
    if isinstance(obj, list | tuple):
        return sum(_weight_bytes(v, seen, depth + 1) for v in obj)
    if not hasattr(obj, "__dict__"):
        return 0
    total = 0
    for name, v in vars(obj).items():
        if name.startswith(_STATE_ATTR_PREFIXES) or name in {"pool", "cuda_runner", "cuda_bank", "metal_bank", "model"}:
            continue
        if callable(v) and not hasattr(v, "__dict__"):
            continue
        total += _weight_bytes(v, seen, depth + 1)
    return total


def estimate_token_traffic(
    model: Any,
    tier_mass: dict[str, float] | None = None,
    *,
    context_tokens: int = 0,
) -> TokenTraffic:
    """Count bytes one decoded token moves for `model`'s current placement.

    `tier_mass` is the fraction of routed (token, expert) slots served by each tier:
    keys `hot` (4-bit, device memory), `warm` (2-bit, device or host-pinned), `ssd`.
    When omitted it is estimated from slot coverage per layer.
    `context_tokens` adds the attention KV read (grows with context) to the device bytes.
    """
    from zeromoe.blocks.mixers import GatedDeltaNetMixer, StandardGQAMixer

    kv_per_ctx_token = 0.0
    rec_state = 0.0
    for blk in model.blocks:
        mx_ = blk.mixer
        if isinstance(mx_, StandardGQAMixer):
            kv_per_ctx_token += 2.0 * mx_.num_kv_heads * mx_.head_dim * 2.0
        elif isinstance(mx_, GatedDeltaNetMixer):
            rec_state += 2.0 * mx_.num_heads * mx_.dv * mx_.dk * 4.0  # fp32 state read + write
    seen: set[int] = set()
    dense = 0
    for blk in model.blocks:
        dense += _weight_bytes(blk.mixer, seen)
        moe = blk.moe
        dense += _weight_bytes(moe.router, seen)
        if getattr(moe, "shared_expert", None) is not None:
            dense += _weight_bytes(moe.shared_expert, seen)
        for nm in ("input_norm", "post_attn_norm", "attn_gr", "mlp_gr"):
            if hasattr(blk, nm):
                dense += _weight_bytes(getattr(blk, nm), seen)
    dense += _weight_bytes(getattr(model, "lm_head_lin", None), seen)
    dense += _weight_bytes(getattr(model, "final_norm", None), seen)
    dense += _weight_bytes(getattr(model, "final_gr", None), seen)

    pool = model.pool
    layout = pool.manifest.layout if hasattr(pool, "manifest") else {}
    hot_b = float(layout.get("hot_4bit_expert_bytes", 0))
    warm_b = float(layout.get("hi_record_bytes", 0))
    n_e = int(pool.num_experts)
    top_k = int(model.blocks[0].moe.router.top_k)
    n_layers = len(model.blocks)

    if tier_mass is None:
        hot_f = min(1.0, pool.hot_cap / n_e)
        warm_f = min(1.0 - hot_f, pool.warm_cap / n_e)
        tier_mass = {"hot": hot_f, "warm": warm_f, "ssd": max(0.0, 1.0 - hot_f - warm_f)}

    slots = n_layers * top_k
    hot_bytes = slots * tier_mass.get("hot", 0.0) * hot_b
    warm_bytes = slots * tier_mass.get("warm", 0.0) * warm_b
    ssd_bytes = slots * tier_mass.get("ssd", 0.0) * warm_b

    warm_on_link = model.backend == "torch" and bool(getattr(model.blocks[0].moe, "use_cuda_uva_for_warm", False))
    return TokenTraffic(
        dense_bytes=float(dense),
        routed_device_bytes=hot_bytes + (0.0 if warm_on_link else warm_bytes),
        routed_link_bytes=warm_bytes if warm_on_link else 0.0,
        routed_nvme_bytes=ssd_bytes,
        tier_mass={k: round(v, 4) for k, v in tier_mass.items()},
        kv_bytes=kv_per_ctx_token * max(0, int(context_tokens)),
        recurrent_state_bytes=rec_state,
        context_tokens=int(context_tokens),
    )


def build_roofline(bw: BusBandwidth, traffic: TokenTraffic) -> RooflineReport:
    t_dev = traffic.device_bytes / (bw.device_mem_gb_s * 1e9)
    t_link = traffic.routed_link_bytes / (bw.host_to_device_gb_s * 1e9) if bw.host_to_device_gb_s else 0.0
    t_nvme = traffic.routed_nvme_bytes / (bw.nvme_gb_s * 1e9) if bw.nvme_gb_s else 0.0
    if traffic.routed_nvme_bytes > 0 and not bw.nvme_gb_s:
        t_nvme = traffic.routed_nvme_bytes / 5e9  # conservative default when NVMe not probed
    serial = t_dev + t_link + t_nvme
    worst = max(t_dev, t_link, t_nvme)
    bound = "device" if worst == t_dev else ("link" if worst == t_link else "nvme")
    return RooflineReport(
        bandwidth=bw,
        traffic=traffic,
        t_device_ms=round(t_dev * 1e3, 3),
        t_link_ms=round(t_link * 1e3, 3),
        t_nvme_ms=round(t_nvme * 1e3, 3),
        serial_tok_s=round(1.0 / serial, 1),
        overlap_tok_s=round(1.0 / worst, 1),
        bound=bound,
    )


def model_roofline(
    model: Any,
    *,
    tier_mass: dict[str, float] | None = None,
    bandwidth: BusBandwidth | None = None,
    nvme_probe_dir: str | Path | None = None,
    context_tokens: int = 0,
) -> RooflineReport:
    """One-call roofline for a loaded `HybridMoEModel`."""
    bw = bandwidth or measure_bus_bandwidth(model.backend, device=model.device, nvme_probe_dir=nvme_probe_dir)
    return build_roofline(bw, estimate_token_traffic(model, tier_mass, context_tokens=context_tokens))


def compute_roofline_prefetch_cap(
    model: Any,
    m_tok: int,
    *,
    max_stage_cap: int,
    device_mem_gb_s: float = 300.0,
    pcie_gb_s: float = 12.5,
) -> int:
    """ExpertFlow Roofline Prefetch Filter: cap multi-token `l -> l+1` PCIe DMA to misses fitting layer `l`'s window.

    Prevents large speculative batches (`M >= 6`) from flooding PCIe with low-priority tail misses and stalling
    `wait_and_get` or starving layer `l`'s on-demand 2-stream UVA reads.
    """
    n_layers = max(1, len(getattr(model, "blocks", ())))
    if not getattr(model, "blocks", None):
        return max(1, min(int(max_stage_cap), 8))
    b0 = model.blocks[0].moe
    top_k = max(1, int(b0.router.top_k))
    num_e = max(1, int(b0.num_experts))
    pool = model.pool
    lay = pool.layout
    hot_b = float(lay.hot_4bit_expert_bytes)
    use_nested = bool(
        getattr(b0.cuda_bank, "has_nested_lo", False) and not getattr(b0.cuda_bank, "skip_lo_plane", False)
    )
    cold_b = max(1.0, float(lay.lo_record_bytes if use_nested else lay.hi_record_bytes))

    dense_per_layer = float(getattr(model.manifest, "dense_bytes", 0) or 0) / float(n_layers)
    if dense_per_layer <= 0.0:
        h_dim = float(model.hidden_dim)
        dense_per_layer = 6.0 * h_dim * h_dim * 0.5625  # ~INT4 g64 dense mixer + shared expert

    m_eff = max(1, int(m_tok))
    hot_frac = min(1.0, float(pool.hot_cap) / float(num_e))
    # Expected unique experts touched across `m_eff` tokens under Zipf concentration
    uniq_est = float(num_e) * (1.0 - ((1.0 - float(top_k) / float(num_e)) ** m_eff))
    hot_uniq = max(1.0, uniq_est * max(0.25, hot_frac))
    hbm_layer_bytes = dense_per_layer + hot_uniq * hot_b
    # Include minimum per-layer kernel execution floor (~180 us on L4/A100) plus HBM transfer time
    t_window_s = max(1.8e-4, hbm_layer_bytes / max(50e9, float(device_mem_gb_s) * 1e9)) * 1.35
    budget_experts = int((t_window_s * max(4e9, float(pcie_gb_s) * 1e9)) // cold_b)
    min_cap = 4 if m_eff == 1 else min(int(max_stage_cap), 6)
    return max(min_cap, min(int(max_stage_cap), budget_experts))
