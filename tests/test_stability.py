"""Automated pytest suite verifying exact t/F math, ICH Q1E poolability, and CLI outputs."""

from __future__ import annotations

from pathlib import Path

from stability_eval.cli import main as cli_main
from stability_eval.dataset import generate_stability_studies
from stability_eval.ich_q1e import evaluate_ich_q1e_study, f_sf, t_ppf


def test_exact_t_and_f_distributions() -> None:
    """Verify pure-Python Student-t quantile & F survival against known textbook values."""
    # Textbook: t_{0.95, df=10} = 1.812461, t_{0.95, df=57} = 1.672029
    assert abs(t_ppf(0.95, 10) - 1.812461) < 1e-4
    assert abs(t_ppf(0.95, 57) - 1.672029) < 1e-4
    # Textbook: F(2, 57) = 3.1588 -> p ~ 0.05
    assert abs(f_sf(3.1588, 2, 57) - 0.05) < 1e-3


def test_ich_q1e_poolability_and_overestimation_prevention() -> None:
    studies = generate_stability_studies(seed=42)
    rep_a, _ = evaluate_ich_q1e_study(studies["STUDY_A_POOLABLE"], "Study A")
    rep_b, _ = evaluate_ich_q1e_study(studies["STUDY_B_NON_POOLABLE"], "Study B")

    assert rep_a.p_value_slopes >= 0.25
    assert rep_a.selected_ich_model == "FULLY_POOLED"

    assert rep_b.p_value_slopes < 0.01
    assert rep_b.selected_ich_model == "SEPARATE_SLOPES"
    assert rep_b.governing_batch_id == "LOT-B3"
    # ICH Q1E must prevent significant shelf-life overestimation vs naive mean & blind pooling
    assert rep_b.overestimation_prevented_vs_naive_months >= 8.0
    assert rep_b.overestimation_prevented_vs_blind_pool_months >= 5.0


def test_cli_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    chart_path = tmp_path / "stability.png"
    code = cli_main(["--out-dir", str(out_dir), "--chart", str(chart_path)])
    assert code == 0
    assert (out_dir / "stability_report.json").exists()
    assert (out_dir / "batch_slopes.csv").exists()
    assert chart_path.exists() and chart_path.stat().st_size > 20_000
