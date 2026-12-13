"""Tests for Task 2 (Item A4): Detent M=1 vs M=5 batch-invariance (PLE + QSA) and MarginGate budgeted verify."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.test_blocks_and_models import _build_synthetic_qwen4_slab
from zeromoe.models.model import HybridMoEModel
from zeromoe.speculate.engine import MoESpecEngine
from zeromoe.speculate.expert_tree import make_linear_tree_plan, verify_tree_greedy_with_margin


def test_verify_tree_greedy_with_margin_stops_on_ambiguous_logit() -> None:
    import torch

    # Tree: [10, 11, 12, 13]
    tree = make_linear_tree_plan([10, 11, 12, 13])
    logits = torch.full((4, 32), -10.0, dtype=torch.float32)
    # Node 0 predicts 11 with high margin (5.0 - 1.0 = 4.0 >= 1.25) -> accepted!
    logits[0, 11] = 5.0
    logits[0, 19] = 1.0
    # Node 1 predicts 12 with high margin (4.0 - 0.5 = 3.5 >= 1.25) -> accepted!
    logits[1, 12] = 4.0
    logits[1, 20] = 0.5
    # Node 2 predicts 25 over 13 by tiny margin (2.1 - 2.0 = 0.1 < 1.25) -> uncertain fallback!
    logits[2, 25] = 2.1
    logits[2, 13] = 2.0
    logits[3, 14] = 6.0

    acc_nodes, emitted, needs_exact_m1 = verify_tree_greedy_with_margin(
        tree,
        logits,
        backend="torch",
        min_logit_margin=1.25,
    )
    assert needs_exact_m1 is True
    assert acc_nodes == [0, 1]
    assert emitted == [11, 12]


def test_margin_gate_recovers_exact_m1_token_under_budgeted_verify(tmp_path: Path) -> None:
    import torch

    slab = tmp_path / "mg_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    model = HybridMoEModel.from_zmoe(slab, backend="torch", device="cpu")

    # Reference exact 1-tok output
    eng_exact = MoESpecEngine(model, max_draft_tokens=0, tree_mode="off")
    ref = eng_exact.generate([1, 2, 3], max_new_tokens=6, temperature=0.0, use_radix_cache=False)

    orig_fwd = model.forward_with_hidden

    def _perturbed_budget_fwd(token_ids: list[int], **kwargs: Any) -> tuple[Any, Any]:
        lg, hid = orig_fwd(token_ids, **kwargs)
        # Simulate a budgeted M>=2 verify pass slightly flipping top-1 with tiny margin (0.05 < 1.25)
        if len(token_ids) >= 2 and model._spec_hist_len is not None:
            lg = lg.clone()
            top2_v, top2_i = torch.topk(lg.to(torch.float32), k=2, dim=-1)
            for row in range(int(lg.shape[0])):
                t1 = int(top2_i[row, 0].item())
                t2 = int(top2_i[row, 1].item())
                v1 = float(top2_v[row, 0].item())
                lg[row, t2] = torch.tensor(v1 + 0.05, dtype=lg.dtype)
                lg[row, t1] = torch.tensor(v1, dtype=lg.dtype)
        return lg, hid

    model.forward_with_hidden = _perturbed_budget_fwd  # type: ignore[method-assign]

    eng_mg = MoESpecEngine(
        model,
        max_draft_tokens=3,
        tree_mode="off",
        expert_budget=2,
        margin_gate_tau=1.25,
        external_drafter=lambda _h, _cur, _seq, k: [4] * k,
    )
    res_mg = eng_mg.generate([1, 2, 3], max_new_tokens=6, temperature=0.0, use_radix_cache=False)
    assert res_mg.margin_fallbacks >= 1
    assert res_mg.output_tokens == ref.output_tokens


def test_ple_and_qsa_batch_invariance_m1_vs_m5(tmp_path: Path) -> None:
    import torch

    slab = tmp_path / "det_ple_q4.zmoe"
    _build_synthetic_qwen4_slab(slab)
    devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for dev in devs:
        model = HybridMoEModel.from_zmoe(slab, backend="torch", device=dev)
        model.set_deterministic(True)

        toks = [1, 2, 3, 4, 5]
        model.reset_cache()
        lg_m5 = model.forward(toks)

        model.reset_cache()
        lg_m1 = [model.forward([t])[0] for t in toks]
        for i in range(5):
            diff = float((lg_m5[i].to("cpu").float() - lg_m1[i].to("cpu").float()).abs().max().item())
            assert diff < 1e-3
            assert int(lg_m5[i].argmax().item()) == int(lg_m1[i].argmax().item())
