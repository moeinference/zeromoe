"""Tests for per-item A/B ablation ledger & cumulative report generator (`scripts/run_ablation_ledger.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.run_ablation_ledger import (
    load_ablation_ledger,
    record_ablation_entry,
    render_markdown_ablation_report,
)


def test_record_ablation_entry_computes_isolated_and_cumulative_deltas(tmp_path: Path) -> None:
    ledger = tmp_path / "ablation_ledger.json"

    e0 = record_ablation_entry(
        ledger,
        item_id="Part1_Audit_Unification",
        title="Part 1: MixMoE 25/75 + M=5 + EcoGate + ExpertFlow@24 + Fused 4-stream HC",
        scenario="l4_full",
        before={"weighted_tok_s": 43.30, "mean_tpv": 2.780, "vram_gib": 20.27, "ppl": 1.399, "parity": "0/5"},
        after={"weighted_tok_s": 67.09, "mean_tpv": 3.070, "vram_gib": 15.28, "ppl": 1.399, "parity": "1/5"},
        kept=True,
        commit="bfa3b4c",
        notes="Default zmoe run unified",
    )
    assert e0["delta_tok_s"] == pytest.approx(23.79)
    assert e0["delta_pct"] == pytest.approx(54.94, rel=1e-2)
    assert e0["cum_speedup_x"] == pytest.approx(67.09 / 43.30, rel=1e-3)

    e1 = record_ablation_entry(
        ledger,
        item_id="A1_token_alpha",
        title="Watch Your Norms token-alpha (no renormalization on dropped experts)",
        scenario="l4_full",
        before={"weighted_tok_s": 67.09, "mean_tpv": 3.070, "vram_gib": 15.28, "ppl": 1.399, "parity": "5/5"},
        after={"weighted_tok_s": 74.50, "mean_tpv": 3.240, "vram_gib": 15.28, "ppl": 1.399, "parity": "5/5"},
        kept=True,
        commit="deadbeef",
        notes="Preserves sub-unit residual norm",
    )
    assert e1["delta_tok_s"] == pytest.approx(7.41)
    assert e1["cum_tok_s"] == pytest.approx(74.50)
    assert e1["cum_speedup_x"] == pytest.approx(74.50 / 43.30, rel=1e-3)

    data = load_ablation_ledger(ledger)
    assert len(data["entries"]) == 2
    md = render_markdown_ablation_report(json.loads(ledger.read_text(encoding="utf-8")))
    assert "A1_token_alpha" in md
    assert "Part1_Audit_Unification" in md
    assert "+54.9%" in md
