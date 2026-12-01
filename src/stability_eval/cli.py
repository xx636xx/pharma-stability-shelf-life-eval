"""CLI entrypoint for ICH Q1E pharmaceutical stability & shelf-life evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from stability_eval.dataset import generate_stability_studies
from stability_eval.ich_q1e import evaluate_ich_q1e_study
from stability_eval.plotting import render_stability_dashboard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ICH Q1E stability poolability & shelf-life benchmark.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Directory for JSON/CSV outputs.")
    parser.add_argument(
        "--chart",
        type=Path,
        default=Path("assets/pharma_stability_overview.png"),
        help="Path for the 4-panel executive PNG dashboard.",
    )
    args = parser.parse_args(argv)

    studies = generate_stability_studies(seed=42)
    report_a, curves_a = evaluate_ich_q1e_study(studies["STUDY_A_POOLABLE"], "Study A (Poolable Pilot Batches)")
    report_b, curves_b = evaluate_ich_q1e_study(studies["STUDY_B_NON_POOLABLE"], "Study B (Non-Poolable LOT-B3 Drift)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"studies": [report_a.model_dump(), report_b.model_dump()]}
    (args.out_dir / "stability_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with (args.out_dir / "batch_slopes.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = ["study_id", "batch_id", "n_points", "intercept_pct", "slope_pct_per_month", "slope_se", "batch_shelf_life_lcb_months"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rep in (report_a, report_b):
            for b in rep.batches:
                row = b.model_dump()
                row["study_id"] = rep.study_id
                writer.writerow(row)

    render_stability_dashboard(
        studies["STUDY_A_POOLABLE"], report_a, curves_a,
        studies["STUDY_B_NON_POOLABLE"], report_b, curves_b,
        args.chart,
    )

    for rep in (report_a, report_b):
        print(
            f"{rep.study_id:22s} | Model: {rep.selected_ich_model:15s} | "
            f"p_slope={rep.p_value_slopes:.4g} | Naive={rep.naive_pooled_mean_months:4.1f}m | "
            f"BlindPool95={rep.blind_pooled_lcb95_months:4.1f}m | ICH_Q1E={rep.ich_q1e_shelf_life_months:4.1f}m "
            f"(Gov: {rep.governing_batch_id}, Prevented +{rep.overestimation_prevented_vs_naive_months:.1f}m vs naive)"
        )
    print(f"Artifacts written to: {args.out_dir} and {args.chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
