"""4-panel executive dashboard for ICH Q1E pharmaceutical stability & shelf-life modeling."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stability_eval.schemas import StabilityMeasurement, StudyStabilityReport


def render_stability_dashboard(
    study_a_rows: list[StabilityMeasurement],
    report_a: StudyStabilityReport,
    curves_a: dict,
    study_b_rows: list[StabilityMeasurement],
    report_b: StudyStabilityReport,
    curves_b: dict,
    output_path: Path,
) -> Path:
    """Render a crisp 2x2 executive dashboard comparing Naive vs ICH Q1E shelf-life modeling."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")

    fig.suptitle(
        "ICH Q1E Stability & Shelf-Life Modeling: Preventing Batch-Pooling Overestimation",
        fontsize=15,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )
    p_b_str = "< 1e-6" if report_b.p_value_slopes < 1e-6 else f"= {report_b.p_value_slopes:.1e}"
    fig.text(
        0.5,
        0.935,
        (
            f"Study B (Non-Poolable Slope Drift, p {p_b_str} < 0.25): "
            f"Naive Mean = {report_b.naive_pooled_mean_months:.1f} mo  |  "
            f"Blind Pooled 95% LCB = {report_b.blind_pooled_lcb95_months:.1f} mo  |  "
            f"ICH Q1E Compliant = {report_b.ich_q1e_shelf_life_months:.1f} mo "
            f"(Prevents +{report_b.overestimation_prevented_vs_naive_months:.1f} mo Risk)"
        ),
        ha="center",
        fontsize=10.2,
        color="#334155",
        fontweight="bold",
    )

    t_grid = np.linspace(0.0, 36.0, 181)
    batch_colors = ["#0284C7", "#6366F1", "#DC2626"]

    # --- Panel 1: Study B (Non-Poolable) Regression & 95% LCB ---
    ax1 = axes[0, 0]
    ax1.set_facecolor("#FFFFFF")
    b_ids = sorted({r.batch_id for r in study_b_rows})
    for bid, col in zip(b_ids, batch_colors):
        pts = [r for r in study_b_rows if r.batch_id == bid]
        ax1.scatter([p.time_months for p in pts], [p.assay_pct for p in pts], color=col, alpha=0.62, s=24, label=f"{bid} Assays")
        y_line = [curves_b["batch_curves"][bid]["mean_fn"](float(t)) for t in t_grid]
        ax1.plot(t_grid, y_line, color=col, linewidth=1.2, alpha=0.65)

    y_naive_b = [curves_b["pooled_mean_fn"](float(t)) for t in t_grid]
    y_ich_b = [curves_b["ich_lcb_fn"](float(t)) for t in t_grid]
    ax1.plot(t_grid, y_naive_b, color="#475569", linestyle="--", linewidth=2.0, label=f"Naive Pooled Mean ({report_b.naive_pooled_mean_months:.1f} mo)")
    ax1.plot(t_grid, y_ich_b, color="#B91C1C", linewidth=2.4, label=f"ICH Q1E {report_b.governing_batch_id} 95% LCB ({report_b.ich_q1e_shelf_life_months:.1f} mo)")
    ax1.axhline(90.0, color="#DC2626", linestyle=":", linewidth=1.6, label="Lower Spec Limit (90.0%)")
    ax1.axvline(report_b.ich_q1e_shelf_life_months, color="#B91C1C", linestyle="-.", linewidth=1.2, alpha=0.8)
    ax1.set_title("1. Study B (Non-Poolable): Fast-Degrading LOT-B3 Governs Shelf Life", fontsize=11.3, fontweight="bold", color="#0F172A", pad=8)
    ax1.set_xlabel("Storage Time (Months, 25°C / 60% RH)", fontsize=9.3, color="#334155")
    ax1.set_ylabel("HPLC Assay (% Label Claim)", fontsize=9.3, color="#334155")
    ax1.set_xlim(0, 36)
    ax1.set_ylim(82.5, 102.5)
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

    # --- Panel 2: Study A (Poolable) Regression & 95% LCB ---
    ax2 = axes[0, 1]
    ax2.set_facecolor("#FFFFFF")
    a_ids = sorted({r.batch_id for r in study_a_rows})
    a_colors = ["#0284C7", "#059669", "#7C3AED"]
    for bid, col in zip(a_ids, a_colors):
        pts = [r for r in study_a_rows if r.batch_id == bid]
        ax2.scatter([p.time_months for p in pts], [p.assay_pct for p in pts], color=col, alpha=0.58, s=24, label=f"{bid} Assays")

    y_naive_a = [curves_a["pooled_mean_fn"](float(t)) for t in t_grid]
    y_ich_a = [curves_a["ich_lcb_fn"](float(t)) for t in t_grid]
    ax2.plot(t_grid, y_naive_a, color="#475569", linestyle="--", linewidth=1.8, label=f"Pooled Mean Line ({report_a.naive_pooled_mean_months:.1f} mo cap)")
    ax2.plot(t_grid, y_ich_a, color="#059669", linewidth=2.4, label=f"ICH Q1E Pooled 95% LCB ({report_a.ich_q1e_shelf_life_months:.1f} mo)")
    ax2.axhline(90.0, color="#DC2626", linestyle=":", linewidth=1.6, label="Lower Spec Limit (90.0%)")
    ax2.set_title(f"2. Study A (Poolable, p={report_a.p_value_slopes:.2f} ≥ 0.25): Full Pooling Validated", fontsize=11.3, fontweight="bold", color="#0F172A", pad=8)
    ax2.set_xlabel("Storage Time (Months, 25°C / 60% RH)", fontsize=9.3, color="#334155")
    ax2.set_ylabel("HPLC Assay (% Label Claim)", fontsize=9.3, color="#334155")
    ax2.set_xlim(0, 36)
    ax2.set_ylim(88.0, 102.5)
    ax2.grid(True)
    ax2.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

    # --- Panel 3: Shelf-Life Comparison (Months) Across Methods ---
    ax3 = axes[1, 0]
    ax3.set_facecolor("#FFFFFF")
    groups = ["Study A\n(Poolable Batches)", "Study B\n(Non-Poolable LOT-B3 Drift)"]
    x = np.arange(len(groups))
    w = 0.24

    naive_vals = [report_a.naive_pooled_mean_months, report_b.naive_pooled_mean_months]
    blind_vals = [report_a.blind_pooled_lcb95_months, report_b.blind_pooled_lcb95_months]
    ich_vals = [report_a.ich_q1e_shelf_life_months, report_b.ich_q1e_shelf_life_months]

    b1 = ax3.bar(x - w, naive_vals, w, color="#94A3B8", edgecolor="#1E293B", linewidth=0.7, label="Naive Pooled Mean (No CI)")
    b2 = ax3.bar(x, blind_vals, w, color="#F59E0B", edgecolor="#1E293B", linewidth=0.7, label="Blind Pooled 95% LCB (Ignores Poolability)")
    b3 = ax3.bar(x + w, ich_vals, w, color="#059669", edgecolor="#1E293B", linewidth=0.7, label="ICH Q1E ANCOVA + 95% LCB (Compliant)")

    ax3.axhline(36.0, color="#64748B", linestyle=":", linewidth=1.2, label="ICH Extrapolation Cap (36 mo)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(groups, fontsize=9.5, fontweight="bold")
    ax3.set_ylabel("Estimated Shelf Life (Months)", fontsize=9.5, color="#334155")
    ax3.set_ylim(0, 48)
    ax3.set_title("3. Shelf-Life Estimation: Naive vs Blind Pool vs ICH Q1E", fontsize=11.3, fontweight="bold", color="#0F172A", pad=8)
    ax3.grid(True, axis="y")
    for bars in (b1, b2, b3):
        for bar in bars:
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{bar.get_height():.1f}m", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax3.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

    # --- Panel 4: Per-Batch Degradation Slopes (% / Month) ---
    ax4 = axes[1, 1]
    ax4.set_facecolor("#FFFFFF")
    all_batches = report_a.batches + report_b.batches
    b_labels = [b.batch_id for b in all_batches]
    slopes = [abs(b.slope_pct_per_month) for b in all_batches]
    ses = [1.96 * b.slope_se for b in all_batches]
    bar_cols = ["#0284C7", "#0284C7", "#0284C7", "#6366F1", "#6366F1", "#DC2626"]

    bars4 = ax4.bar(b_labels, slopes, yerr=ses, capsize=4, color=bar_cols, width=0.55, edgecolor="#1E293B", linewidth=0.7)
    ax4.axvline(2.5, color="#64748B", linestyle="--", linewidth=1.2)
    ax4.set_ylabel("Degradation Rate (|Slope|, % Assay / Month)", fontsize=9.3, color="#334155")
    ax4.set_ylim(0, max(slopes) * 1.38)
    ax4.set_title("4. Per-Batch Degradation Rate (95% CI): Detecting Non-Poolable Drift", fontsize=11.3, fontweight="bold", color="#0F172A", pad=8)
    ax4.grid(True, axis="y")
    for bar, b, se in zip(bars4, all_batches, ses):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + se + 0.015, f"{b.slope_pct_per_month:.3f}\n({b.batch_shelf_life_lcb_months:.1f}m)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#0F172A")
    ax4.text(1.0, max(slopes) * 1.27, f"Study A: p_slope = {report_a.p_value_slopes:.2f} (Poolable)", ha="center", fontsize=8.5, fontweight="bold", color="#0369A1")
    ax4.text(4.0, max(slopes) * 1.27, f"Study B: p_slope {p_b_str} (Reject Pool)", ha="center", fontsize=8.5, fontweight="bold", color="#B91C1C")

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.91])
    fig.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path
