"""Hardware Profiler & Memory-Tier Budget Planner (`Mode A` Whole-Graph vs `Mode B` NVMe-Stream)."""

from __future__ import annotations

import math
import os
import platform
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from zeromoe._rs import PyAlignedArena, PyNvmeSlabReader

MIN_DOORBELL_DRAM_GBPS = 38.0
MIN_DOORBELL_PHYSICAL_CORES = 6


@dataclass(frozen=True)
class HardwareProfile:
    backend: str  # "cuda" | "mlx" | "cpu"
    device_name: str
    vram_bytes: int
    host_ram_bytes: int
    nvme_read_gb_s: float
    is_unified_memory: bool
    physical_cores: int = 1
    host_dram_gbps: float = 0.0
    pcie_h2d_gbps: float = 16.0
    has_metal4_nax: bool = False


@dataclass(frozen=True)
class PcieCpuSplitPlan:
    enabled: bool
    cpu_experts: int
    gpu_experts: int
    cpu_bw_eff_gbps: float
    pcie_bw_gbps: float
    reason: str = ""


_METAL4_NAX_SUPPORT_CACHE: bool | None = None
_NAX_PROBE_HEADER = (
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "#include <metal_tensor>\n"
)
_NAX_PROBE_SOURCE = r"""
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 16, 16,
        false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    threadgroup half A_tg[16 * 16];
    threadgroup half B_tg[16 * 16];
    threadgroup float C_tg[16 * 16];
    uint tid = thread_index_in_threadgroup;
    for (uint i = tid; i < 256u; i += 128u) {
        A_tg[i] = (half)A[i];
        B_tg[i] = (half)B[i];
        C_tg[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tA = metal::tensor<threadgroup half, metal::extents<int32_t, 16, 16>, metal::tensor_inline>(
        A_tg, metal::extents<int32_t, 16, 16>()
    );
    auto tB = metal::tensor<threadgroup half, metal::extents<int32_t, 16, 16>, metal::tensor_inline>(
        B_tg, metal::extents<int32_t, 16, 16>()
    );
    auto tC = metal::tensor<threadgroup float, metal::extents<int32_t, 16, 16>, metal::tensor_inline>(
        C_tg, metal::extents<int32_t, 16, 16>()
    );
    op.run(tA, tB, tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256u; i += 128u) {
        C[i] = C_tg[i];
    }
"""


def detect_apple_metal_nax_support(force_probe: bool = False) -> bool:
    """Probe Apple M5+ (`applegpu_g17*`) AND live Metal 4 `mpp::tensor_ops::matmul2d` compilation/execution."""
    global _METAL4_NAX_SUPPORT_CACHE
    if _METAL4_NAX_SUPPORT_CACHE is not None and not force_probe:
        return _METAL4_NAX_SUPPORT_CACHE

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        _METAL4_NAX_SUPPORT_CACHE = False
        return False

    try:
        import mlx.core as mx

        if not mx.metal.is_available():
            _METAL4_NAX_SUPPORT_CACHE = False
            return False

        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        arch = str(info.get("architecture", "")).lower()
        dev_name = str(info.get("device_name", "")).lower()
        is_g17_plus = (
            arch.startswith(("applegpu_g17", "applegpu_g18", "applegpu_g19"))
            or ("apple m5" in dev_name)
            or ("apple m6" in dev_name)
        )
        if not is_g17_plus:
            _METAL4_NAX_SUPPORT_CACHE = False
            return False

        probe_kernel = mx.fast.metal_kernel(
            name="zmoe_probe_metal4_nax_matmul2d",
            input_names=["A", "B"],
            output_names=["C"],
            header=_NAX_PROBE_HEADER,
            source=_NAX_PROBE_SOURCE,
        )
        a = mx.ones((16, 16), dtype=mx.float16)
        b = mx.ones((16, 16), dtype=mx.float16)
        (out,) = probe_kernel(
            inputs=[a, b],
            grid=(128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(16, 16)],
            output_dtypes=[mx.float32],
        )
        mx.eval(out)
        ok = abs(float(out[0, 0].item()) - 16.0) < 1e-2
        _METAL4_NAX_SUPPORT_CACHE = bool(ok)
        return _METAL4_NAX_SUPPORT_CACHE
    except Exception:
        _METAL4_NAX_SUPPORT_CACHE = False
        return False


def get_apple_metal_backend_label(use_nax: bool | None = None) -> str:
    """Return active Apple Metal compute backend label (`Metal4-NAX (g17)` or `simdgroup_matrix`)."""
    nax_ok = detect_apple_metal_nax_support()
    active = nax_ok if use_nax is None else (bool(use_nax) and nax_ok)
    return "Metal4-NAX (g17)" if active else "simdgroup_matrix"


@dataclass(frozen=True)
class TierAllocationPlan:
    execution_mode: str  # "mode_a_whole_graph" | "mode_b_nvme_stream"
    memory_budget_bytes: int
    dense_trunk_bytes: int
    kv_state_reserve_bytes: int
    hot_4bit_slots_per_layer: int
    warm_2bit_slots_per_layer: int
    ssd_stage_slots: int
    tier2_ssd_experts_per_layer: int
    predicted_hit_rate: float


def _detect_host_ram_bytes() -> int:
    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    if platform.system() == "Darwin":
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return int(out)
    return 16 * 1024**3


def _detect_physical_cores() -> int:
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True, timeout=1.5).strip()
            if out.isdigit() and int(out) > 0:
                return int(out)
        except Exception:
            pass
    elif platform.system() == "Linux":
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            pairs: set[tuple[str, str]] = set()
            phys_id = "0"
            core_id: str | None = None
            for line in cpuinfo.splitlines():
                if not line.strip():
                    if core_id is not None:
                        pairs.add((phys_id, core_id))
                    phys_id = "0"
                    core_id = None
                    continue
                if ":" not in line:
                    continue
                k, v = (part.strip() for part in line.split(":", 1))
                if k == "physical id":
                    phys_id = v
                elif k == "core id":
                    core_id = v
            if core_id is not None:
                pairs.add((phys_id, core_id))
            if pairs:
                return len(pairs)
        except Exception:
            pass
    return max(1, int(os.cpu_count() or 1))


def measure_host_dram_bandwidth_gb_s(probe_mb: int = 8) -> float:
    """Measure host DRAM read bandwidth (GB/s) using a fast vectorized buffer scan."""
    import numpy as np

    n_bytes = max(1024 * 1024, int(probe_mb) * 1024 * 1024)
    n_floats = n_bytes // 4
    buf = np.ones((n_floats,), dtype=np.float32)
    _ = float(np.sum(buf[: min(n_floats, 65536)]))
    t0 = time.perf_counter()
    _ = float(np.sum(buf))
    dt = max(1e-6, time.perf_counter() - t0)
    return round((buf.nbytes / 1e9) / dt, 2)


def is_doorbell_offload_eligible(
    host_dram_gbps: float,
    physical_cores: int,
    *,
    is_unified_memory: bool = False,
) -> bool:
    """Auto-enable Doorbell CPU offload ONLY on multi-core DDR5 workstations (`>=38 GB/s` DRAM & `>=6` cores)."""
    if is_unified_memory:
        return False
    return (
        float(host_dram_gbps) >= MIN_DOORBELL_DRAM_GBPS
        and int(physical_cores) >= MIN_DOORBELL_PHYSICAL_CORES
    )


def compute_pcie_cpu_cold_split(
    n_cold: int,
    *,
    hw: HardwareProfile | None = None,
    host_dram_gbps: float | None = None,
    physical_cores: int | None = None,
    pcie_gbps: float | None = None,
    is_unified_memory: bool | None = None,
    cpu_efficiency: float = 0.75,
) -> PcieCpuSplitPlan:
    """Compute cold-miss expert split `S_cpu = floor(N_cold * BW_cpu_eff / (BW_cpu_eff + BW_pcie))`.

    Auto-enabled ONLY when `host_dram_gbps >= 38.0`, `physical_cores >= 6`, and `not is_unified_memory`.
    """
    n_c = max(0, int(n_cold))
    dram = hw.host_dram_gbps if (host_dram_gbps is None and hw is not None) else float(host_dram_gbps or 0.0)
    cores = hw.physical_cores if (physical_cores is None and hw is not None) else int(physical_cores or 1)
    pcie = (
        hw.pcie_h2d_gbps
        if (pcie_gbps is None and hw is not None)
        else float(pcie_gbps if pcie_gbps is not None else 24.0)
    )
    unified = (
        hw.is_unified_memory
        if (is_unified_memory is None and hw is not None)
        else bool(is_unified_memory)
    )

    if unified:
        return PcieCpuSplitPlan(
            enabled=False,
            cpu_experts=0,
            gpu_experts=n_c,
            cpu_bw_eff_gbps=0.0,
            pcie_bw_gbps=0.0,
            reason="unified_memory_disabled",
        )
    if dram < MIN_DOORBELL_DRAM_GBPS or cores < MIN_DOORBELL_PHYSICAL_CORES:
        return PcieCpuSplitPlan(
            enabled=False,
            cpu_experts=0,
            gpu_experts=n_c,
            cpu_bw_eff_gbps=0.0,
            pcie_bw_gbps=max(0.0, float(pcie)),
            reason=f"below_threshold(dram={dram:.1f}GB/s,cores={cores})",
        )

    eff = max(0.05, min(1.0, float(cpu_efficiency)))
    bw_cpu_eff = dram * eff
    bw_pcie = max(1e-6, float(pcie))
    s_cpu = int(math.floor(n_c * (bw_cpu_eff / (bw_cpu_eff + bw_pcie))))
    s_cpu = max(0, min(n_c, s_cpu))
    return PcieCpuSplitPlan(
        enabled=True,
        cpu_experts=s_cpu,
        gpu_experts=n_c - s_cpu,
        cpu_bw_eff_gbps=round(bw_cpu_eff, 3),
        pcie_bw_gbps=round(bw_pcie, 3),
        reason="ddr5_doorbell_active",
    )


def _detect_darwin_reclaimable_bytes() -> int | None:
    """Estimate swap-safe unified memory headroom on macOS (invariant to clean file-backed page cache)."""
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=1.5)
        page_sz = 16384
        first = out.splitlines()[0]
        if "page size of" in first:
            page_sz = int(first.split("page size of", 1)[1].split("bytes", 1)[0].strip())
        kv: dict[str, int] = {}
        for line in out.splitlines()[1:]:
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            val_s = v.strip().rstrip(".")
            if val_s.isdigit():
                kv[k.strip()] = int(val_s)
        reclaim_pages = (
            kv.get("Pages free", 0)
            + kv.get("Pages inactive", 0)
            + kv.get("Pages speculative", 0)
            + kv.get("Pages purgeable", 0)
        )
        reclaim_b = reclaim_pages * page_sz
        # File-backed clean pages inside `Pages active` (e.g. recently read model shards) are evictable without swap
        host_ram = _detect_host_ram_bytes()
        wired_comp_anon = (
            kv.get("Pages wired down", 0)
            + kv.get("Pages occupied by compressor", 0)
            + kv.get("Anonymous pages", 0)
        ) * page_sz
        non_anon_b = max(0, host_ram - wired_comp_anon) if wired_comp_anon > 0 else 0
        best = max(reclaim_b, non_anon_b)
        return best if best > 0 else None
    except Exception:
        return None


def measure_nvme_bandwidth_gb_s(probe_dir: str | Path | None = None, probe_mb: int = 32) -> float:
    """Run a 100-150ms 4KB-aligned parallel Rust `NvmeSlabReader` probe (`F_NOCACHE`/`O_DIRECT`)."""
    base = Path(probe_dir) if probe_dir is not None else Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    tmp_file = base / f".zmoe_nvme_probe_{os.getpid()}.bin"
    record_bytes = 512 * 1024  # 512 KB expert-sized blocks
    num_blocks = max(8, (probe_mb * 1024 * 1024) // record_bytes)
    payload = os.urandom(record_bytes)
    try:
        with tmp_file.open("wb") as f:
            if platform.system() == "Darwin":
                try:
                    import fcntl

                    fcntl.fcntl(f.fileno(), 48, 1)  # F_NOCACHE on write so XNU UBC does not cache probe blocks
                except Exception:
                    pass
            for _ in range(num_blocks):
                f.write(payload)
            f.flush()
            os.fsync(f.fileno())

        reader = PyNvmeSlabReader(str(tmp_file), 1, num_blocks, record_bytes, nocache=True)
        arena = PyAlignedArena(num_blocks, record_bytes)
        tasks = [(0, idx, idx) for idx in range(num_blocks)]
        t0 = time.perf_counter()
        total_bytes = reader.pread_batch(arena, tasks)
        dt = max(1e-6, time.perf_counter() - t0)
        return round((total_bytes / 1e9) / dt, 2)
    finally:
        try:
            tmp_file.unlink(missing_ok=True)
        except OSError:
            pass


def probe_hardware(probe_dir: str | Path | None = None) -> HardwareProfile:
    host_ram = _detect_host_ram_bytes()
    nvme_bw = measure_nvme_bandwidth_gb_s(probe_dir=probe_dir, probe_mb=16)
    phys_cores = _detect_physical_cores()
    dram_bw = measure_host_dram_bandwidth_gb_s(probe_mb=8)

    # 1. Check CUDA first on Linux/Windows
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return HardwareProfile(
                backend="cuda",
                device_name=props.name,
                vram_bytes=int(props.total_memory),
                host_ram_bytes=host_ram,
                nvme_read_gb_s=nvme_bw,
                is_unified_memory=False,
                physical_cores=phys_cores,
                host_dram_gbps=dram_bw,
                pcie_h2d_gbps=24.0 if phys_cores >= 6 else 12.0,
            )
    except ImportError:
        pass

    # 2. Check Apple Silicon MLX Metal
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            import mlx.core as mx

            if mx.metal.is_available():
                info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
                dev_name = str(info.get("device_name", "Apple Silicon Metal"))
                max_rec = int(info.get("max_recommended_working_set_size", int(host_ram * 0.78)))
                return HardwareProfile(
                    backend="mlx",
                    device_name=dev_name,
                    vram_bytes=max_rec,
                    host_ram_bytes=host_ram,
                    nvme_read_gb_s=nvme_bw,
                    is_unified_memory=True,
                    physical_cores=phys_cores,
                    host_dram_gbps=dram_bw,
                    pcie_h2d_gbps=0.0,
                    has_metal4_nax=detect_apple_metal_nax_support(),
                )
        except ImportError:
            pass

    return HardwareProfile(
        backend="cpu",
        device_name=platform.processor() or "CPU",
        vram_bytes=host_ram,
        host_ram_bytes=host_ram,
        nvme_read_gb_s=nvme_bw,
        is_unified_memory=True,
        physical_cores=phys_cores,
        host_dram_gbps=dram_bw,
        pcie_h2d_gbps=0.0,
    )


def plan_tier_allocation(
    hw: HardwareProfile,
    *,
    num_layers: int,
    num_experts: int,
    top_k: int,
    dense_trunk_bytes: int,
    hot_4bit_expert_bytes: int,
    warm_2bit_expert_bytes: int,
    memory_budget_gb: float | None = None,
    vram_budget_gb: float | None = None,
    kv_reserve_gb: float = 1.5,
    strict_int4: bool = False,
    nested_4bit: bool = False,
    hi_only: bool = False,
    reclaimable_bytes: int | None = None,
    mix_hbm_hot_ratio: float | None = None,
) -> TierAllocationPlan:
    """Compute safe `(Hot 4-bit, Warm 2-bit UVA/RAM, Cold NVMe SSD)` slots per layer.

    Selects `mode_a_whole_graph` automatically whenever all `num_experts` fit across
    `Tier 0 + Tier 1`, and switches to `mode_b_nvme_stream` whenever `Tier 2 > 0`.
    """
    kv_bytes = int(kv_reserve_gb * (1024**3))
    if vram_budget_gb is not None and not hw.is_unified_memory:
        vram_cap = min(int(hw.vram_bytes * 0.90), int(vram_budget_gb * (1024**3)))
        host_uva_cap = (
            max(0, int(memory_budget_gb * (1024**3)) - vram_cap)
            if memory_budget_gb is not None
            else int(hw.host_ram_bytes * 0.65)
        )
        total_budget = vram_cap + host_uva_cap
    elif memory_budget_gb is not None:
        total_budget = int(memory_budget_gb * (1024**3))
        if hw.is_unified_memory:
            vram_cap = total_budget
            host_uva_cap = 0
        else:
            # Split explicit total budget across VRAM first, remaining in pinned host UVA
            vram_cap = min(int(hw.vram_bytes * 0.90), total_budget)
            host_uva_cap = max(0, total_budget - vram_cap)
    else:
        if hw.is_unified_memory:
            total_budget = min(hw.vram_bytes, int(hw.host_ram_bytes * 0.82))
            # If the full 2-bit model cannot fit in unified RAM (Mode B SSD streaming), cap default budget to live
            # swap-safe macOS headroom so out-of-the-box `zmoe chat/serve` never triggers unified memory swapping.
            min_mode_a_bytes = dense_trunk_bytes + kv_bytes + num_layers * num_experts * warm_2bit_expert_bytes
            if min_mode_a_bytes > total_budget:
                reclaim = reclaimable_bytes if reclaimable_bytes is not None else _detect_darwin_reclaimable_bytes()
                if reclaim is not None:
                    safe_cap = max(dense_trunk_bytes + kv_bytes + int(1.0 * 1024**3), reclaim - int(1.0 * 1024**3))
                    total_budget = min(total_budget, safe_cap)
            vram_cap = total_budget
            host_uva_cap = 0
        else:
            vram_cap = int(hw.vram_bytes * 0.90)
            host_uva_cap = int(hw.host_ram_bytes * 0.65)
            total_budget = vram_cap + host_uva_cap

    avail_vram_for_experts = max(0, vram_cap - dense_trunk_bytes - kv_bytes)
    per_layer_vram = avail_vram_for_experts // max(1, num_layers)
    warm_unit_bytes = hot_4bit_expert_bytes if strict_int4 else warm_2bit_expert_bytes

    if nested_4bit and not hi_only:
        # Nested 2+2 Exact-4bit (Profile N): keep ALL E experts' Hi-2.5b planes in fast device memory
        # (`warm_2bit_expert_bytes` each), upgrade top Zipf experts to merged Hot-4b in device memory
        # (default 25% when no explicit vram_budget_gb cap, else filling per_layer_vram), and place the
        # remaining experts' Lo-2.0b planes (`0.75 MiB`/expert) in pinned host UVA / unified RAM!
        if per_layer_vram >= num_experts * warm_2bit_expert_bytes:
            extra_vram = per_layer_vram - num_experts * warm_2bit_expert_bytes
            lo_upgrade_bytes = max(1, hot_4bit_expert_bytes - warm_2bit_expert_bytes)
            max_hot = min(num_experts, extra_vram // lo_upgrade_bytes)
            if mix_hbm_hot_ratio is not None:
                target_hot = int(round(num_experts * max(0.0, min(1.0, float(mix_hbm_hot_ratio)))))
                n_hot = min(max_hot, target_hot)
            elif vram_budget_gb is not None and not hw.is_unified_memory:
                n_hot = max_hot
            else:
                # Default 50% Hot-4b on discrete GPUs (~82% Zipf hit rate, ~6+ GiB VRAM saved for KV)
                # and 25% on unified memory; ensures at least 1 cold nested slot even on tiny MoEs.
                def_ratio = 0.25 if hw.is_unified_memory else 0.50
                default_hot = min(max(1, int(round(num_experts * def_ratio))), max(0, num_experts - 1))
                n_hot = min(max_hot, default_hot)
            n_warm = num_experts - n_hot
        else:
            n_hot = 0
            n_warm = min(num_experts, per_layer_vram // max(1, warm_2bit_expert_bytes))
    elif hw.is_unified_memory:
        # On Apple Silicon Unified Memory, balance 4-bit Hot vs 2-bit Warm within `per_layer_vram`
        # so we maximize total resident experts first (avoiding SSD hits whenever 2-bit fits all E!)
        if hi_only:
            n_hot = 0
            n_warm = min(num_experts, per_layer_vram // max(1, warm_2bit_expert_bytes))
        elif (
            mix_hbm_hot_ratio is not None
            and not strict_int4
            and per_layer_vram >= num_experts * warm_2bit_expert_bytes
        ):
            r = max(0.0, min(1.0, float(mix_hbm_hot_ratio)))
            max_hot = max(
                0,
                (per_layer_vram - num_experts * warm_2bit_expert_bytes)
                // max(1, hot_4bit_expert_bytes - warm_2bit_expert_bytes),
            )
            n_hot = min(num_experts, max_hot, int(round(num_experts * r)))
            n_warm = num_experts - n_hot
        elif per_layer_vram >= num_experts * hot_4bit_expert_bytes:
            n_hot = num_experts
            n_warm = 0
        elif not strict_int4 and per_layer_vram >= num_experts * warm_unit_bytes:
            # All E experts fit in Unified Memory! Upgrade as many as budget allows to 4-bit Hot!
            extra = per_layer_vram - num_experts * warm_unit_bytes
            upgrade_cost = max(1, hot_4bit_expert_bytes - warm_unit_bytes)
            n_hot = min(num_experts, extra // upgrade_cost)
            n_warm = num_experts - n_hot
        else:
            if strict_int4:
                n_hot = min(num_experts, per_layer_vram // max(1, hot_4bit_expert_bytes))
                n_warm = 0
            else:
                hot_budget = int(per_layer_vram * 0.20)
                n_hot = min(num_experts, hot_budget // max(1, hot_4bit_expert_bytes))
                rem = per_layer_vram - n_hot * hot_4bit_expert_bytes
                n_warm = min(num_experts - n_hot, rem // max(1, warm_unit_bytes))
    else:
        # Discrete CUDA GPU: support explicit MixMoE HBM 25/75 mode (Hot-4b + Cold-2b all in VRAM HBM),
        # or fill VRAM with 4-bit Hot and pinned UVA RAM with 2-bit Warm.
        if hi_only:
            n_hot = 0
            tot_layer_b = per_layer_vram + (host_uva_cap // max(1, num_layers))
            n_warm = min(num_experts, tot_layer_b // max(1, warm_2bit_expert_bytes))
        elif (
            mix_hbm_hot_ratio is not None
            and not strict_int4
            and per_layer_vram >= num_experts * warm_2bit_expert_bytes
        ):
            r = max(0.0, min(1.0, float(mix_hbm_hot_ratio)))
            max_hot = max(
                0,
                (per_layer_vram - num_experts * warm_2bit_expert_bytes)
                // max(1, hot_4bit_expert_bytes - warm_2bit_expert_bytes),
            )
            n_hot = min(num_experts, max_hot, int(round(num_experts * r)))
            n_warm = num_experts - n_hot
        elif strict_int4:
            if per_layer_vram >= num_experts * hot_4bit_expert_bytes:
                n_hot = num_experts
                n_warm = 0
            elif per_layer_vram >= num_experts * warm_2bit_expert_bytes:
                # Keep all E Hi-2.5b planes in HBM, upgrade max experts to Hot-4b in HBM, spill Lo-2.0b to UVA
                extra_vram = per_layer_vram - num_experts * warm_2bit_expert_bytes
                lo_upgrade = max(1, hot_4bit_expert_bytes - warm_2bit_expert_bytes)
                n_hot = min(num_experts, extra_vram // lo_upgrade)
                n_warm = num_experts - n_hot
            else:
                n_hot = min(num_experts, per_layer_vram // max(1, hot_4bit_expert_bytes))
                n_warm = 0
        else:
            n_hot = min(num_experts, per_layer_vram // max(1, hot_4bit_expert_bytes))
            rem_vram = per_layer_vram - n_hot * hot_4bit_expert_bytes
            per_layer_uva = (host_uva_cap // max(1, num_layers)) + rem_vram
            n_warm = min(num_experts - n_hot, per_layer_uva // max(1, warm_unit_bytes))

    n_resident = n_hot + n_warm
    n_ssd = max(0, num_experts - n_resident)
    mode = "mode_a_whole_graph" if n_ssd == 0 else "mode_b_nvme_stream"
    ssd_stage_slots = 0 if n_ssd == 0 else min(num_experts, max(top_k * 16, 64))

    # Zipfian MoE routing power-law hit-rate estimate (exponent alpha ~ 1.15 on modern 256/512E models)
    frac = n_resident / max(1, num_experts)
    hit_rate = 1.0 if n_ssd == 0 else min(0.995, round(frac**0.38, 4))

    return TierAllocationPlan(
        execution_mode=mode,
        memory_budget_bytes=total_budget,
        dense_trunk_bytes=dense_trunk_bytes,
        kv_state_reserve_bytes=kv_bytes,
        hot_4bit_slots_per_layer=int(n_hot),
        warm_2bit_slots_per_layer=int(n_warm),
        ssd_stage_slots=int(ssd_stage_slots),
        tier2_ssd_experts_per_layer=int(n_ssd),
        predicted_hit_rate=hit_rate,
    )


def allocate_entropy_layer_budgets(
    entropies: list[float],
    total_slots: int,
    num_experts: int,
    *,
    min_per_layer: int = 0,
) -> list[int]:
    """Allocate exact `total_slots` across `L` layers proportional to `exp(H_l)` (`MoE-CORE`, arXiv:2610.01950).

    Guarantees `sum(budgets) == clamped_total_slots` and `min_per_layer <= budgets[l] <= num_experts`
    via capped water-filling + largest-remainder integer rounding.
    """
    num_l = len(entropies)
    if num_l == 0:
        return []
    cap_e = max(0, int(num_experts))
    lo_e = max(0, min(cap_e, int(min_per_layer)))
    tot = max(num_l * lo_e, min(num_l * cap_e, int(total_slots)))
    if tot == num_l * lo_e:
        return [lo_e] * num_l
    if tot == num_l * cap_e:
        return [cap_e] * num_l

    import math

    h_max = max(float(h) for h in entropies)
    weights = [math.exp(max(-20.0, min(20.0, float(h) - h_max))) for h in entropies]
    alloc = [float(lo_e)] * num_l
    rem = float(tot - num_l * lo_e)
    free = [i for i in range(num_l) if alloc[i] < cap_e]

    while rem > 1e-7 and free:
        w_sum = sum(weights[i] for i in free)
        if w_sum <= 0.0:
            share = rem / len(free)
            deltas = {i: share for i in free}
        else:
            deltas = {i: rem * (weights[i] / w_sum) for i in free}
        capped_any = False
        used = 0.0
        next_free: list[int] = []
        for i in free:
            room = float(cap_e) - alloc[i]
            if deltas[i] >= room - 1e-9:
                alloc[i] = float(cap_e)
                used += room
                capped_any = True
            else:
                next_free.append(i)
        if capped_any:
            rem = max(0.0, rem - used)
            free = next_free
        else:
            for i in free:
                alloc[i] += deltas[i]
            rem = 0.0
            break

    ints = [min(cap_e, max(lo_e, int(math.floor(v + 1e-9)))) for v in alloc]
    diff = tot - sum(ints)
    if diff > 0:
        order = sorted(range(num_l), key=lambda i: (-(alloc[i] - ints[i]), -weights[i], i))
        for idx in order:
            if diff <= 0:
                break
            if ints[idx] < cap_e:
                ints[idx] += 1
                diff -= 1
    elif diff < 0:
        order = sorted(range(num_l), key=lambda i: (alloc[i] - ints[i], weights[i], i))
        for idx in order:
            if diff >= 0:
                break
            if ints[idx] > lo_e:
                ints[idx] -= 1
                diff += 1
    return ints
