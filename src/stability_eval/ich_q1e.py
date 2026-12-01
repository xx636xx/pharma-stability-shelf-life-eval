"""Pure-NumPy ICH Q1E ANCOVA poolability tests, exact F/t distributions, and 95% LCB shelf life."""

from __future__ import annotations

import math
from collections import defaultdict
import numpy as np

from stability_eval.schemas import (
    BatchSlopeSummary,
    StabilityMeasurement,
    StudyStabilityReport,
)


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz's algorithm for regularized incomplete beta continued fraction."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def f_sf(f_val: float, df1: int, df2: int) -> float:
    """Upper-tail survival function P(F >= f_val) for F(df1, df2)."""
    if f_val <= 0.0 or df1 <= 0 or df2 <= 0:
        return 1.0
    x = df2 / (df2 + df1 * f_val)
    return float(betainc(df2 / 2.0, df1 / 2.0, x))


def t_cdf(t_val: float, df: int) -> float:
    """Cumulative distribution function P(T <= t_val) for Student's t(df)."""
    x = df / (df + t_val * t_val)
    ib = betainc(df / 2.0, 0.5, x)
    return 1.0 - 0.5 * ib if t_val >= 0.0 else 0.5 * ib


def t_ppf(prob: float, df: int) -> float:
    """Inverse CDF (quantile) for Student's t(df) via exact bisection."""
    if prob <= 0.5:
        return -t_ppf(1.0 - prob, df)
    lo, hi = 0.0, 20.0
    while t_cdf(hi, df) < prob:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _ols_fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, int, np.ndarray]:
    """Return (beta, sse, df_resid, XtX_inv)."""
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    sse = float(np.sum(resid ** 2))
    df_resid = int(len(y) - X.shape[1])
    return beta, sse, df_resid, XtX_inv


def _find_crossing_time(
    eval_fn,
    lsl_pct: float,
    max_months: float,
    step: float = 0.05,
) -> float:
    """Find earliest time t in [0, max_months] where eval_fn(t) <= lsl_pct."""
    t_grid = np.arange(0.0, max_months + step, step)
    for t in t_grid:
        if eval_fn(float(t)) <= lsl_pct:
            return round(float(t), 2)
    return round(float(max_months), 2)


def evaluate_ich_q1e_study(
    measurements: list[StabilityMeasurement],
    study_label: str,
    lsl_pct: float = 90.0,
    poolability_alpha: float = 0.25,
) -> tuple[StudyStabilityReport, dict]:
    """Run full ICH Q1E ANCOVA poolability decision tree and shelf-life comparison."""
    study_id = measurements[0].study_id
    by_batch: dict[str, list[StabilityMeasurement]] = defaultdict(list)
    for m in measurements:
        by_batch[m.batch_id].append(m)

    batch_ids = sorted(by_batch.keys())
    k = len(batch_ids)
    n = len(measurements)
    t_all = np.array([m.time_months for m in measurements], dtype=float)
    y_all = np.array([m.assay_pct for m in measurements], dtype=float)
    b_idx = np.array([batch_ids.index(m.batch_id) for m in measurements], dtype=int)

    t_max = float(np.max(t_all))
    # ICH Q1E long-term extrapolation cap: min(2 * T_max, T_max + 12)
    max_extrap = min(2.0 * t_max, t_max + 12.0)

    # --- Model 1: Fully Pooled (common intercept, common slope) ---
    X1 = np.column_stack([np.ones(n), t_all])
    beta1, sse1, df1, cov1 = _ols_fit(X1, y_all)
    mse1 = sse1 / df1
    t_crit1 = t_ppf(0.95, df1)

    def pooled_mean_fn(t: float) -> float:
        return float(beta1[0] + beta1[1] * t)

    def pooled_lcb_fn(t: float) -> float:
        x = np.array([1.0, t])
        se = math.sqrt(mse1 * float(x @ cov1 @ x))
        return float(x @ beta1 - t_crit1 * se)

    naive_mean_sl = _find_crossing_time(pooled_mean_fn, lsl_pct, max_extrap)
    blind_pooled_lcb_sl = _find_crossing_time(pooled_lcb_fn, lsl_pct, max_extrap)

    # --- Model 2: Common Slope, Separate Intercepts ---
    X2 = np.zeros((n, k + 1), dtype=float)
    for i in range(n):
        X2[i, b_idx[i]] = 1.0
        X2[i, k] = t_all[i]
    beta2, sse2, df2, cov2 = _ols_fit(X2, y_all)
    mse2 = sse2 / df2
    t_crit2 = t_ppf(0.95, df2)

    # --- Model 3: Separate Slopes & Separate Intercepts ---
    X3 = np.zeros((n, 2 * k), dtype=float)
    for i in range(n):
        X3[i, b_idx[i]] = 1.0
        X3[i, k + b_idx[i]] = t_all[i]
    beta3, sse3, df3, cov3 = _ols_fit(X3, y_all)
    mse3 = sse3 / df3
    t_crit3 = t_ppf(0.95, df3)

    # --- ICH Q1E ANCOVA F-Tests (alpha = 0.25) ---
    # Test 1: Equality of slopes (Model 2 vs Model 3)
    df_num_slopes = k - 1
    f_slopes = ((sse2 - sse3) / df_num_slopes) / (sse3 / df3) if sse3 > 0 else 0.0
    p_slopes = f_sf(f_slopes, df_num_slopes, df3)

    # Test 2: Equality of intercepts given common slope (Model 1 vs Model 2)
    df_num_int = k - 1
    f_intercepts = ((sse1 - sse2) / df_num_int) / (sse2 / df2) if sse2 > 0 else 0.0
    p_intercepts = f_sf(f_intercepts, df_num_int, df2)

    # Per-batch individual slopes (from Model 3) and individual 95% LCB shelf lives
    batch_summaries: list[BatchSlopeSummary] = []
    batch_curves: dict[str, dict] = {}
    for bi, bid in enumerate(batch_ids):
        b_rows = by_batch[bid]
        b_int = float(beta3[bi])
        b_slp = float(beta3[k + bi])
        b_slp_se = math.sqrt(mse3 * float(cov3[k + bi, k + bi]))

        def _make_m3_lcb(idx: int):
            def _fn(t: float) -> float:
                x = np.zeros(2 * k, dtype=float)
                x[idx] = 1.0
                x[k + idx] = t
                se = math.sqrt(mse3 * float(x @ cov3 @ x))
                return float(x @ beta3 - t_crit3 * se)
            return _fn

        m3_lcb_fn = _make_m3_lcb(bi)
        b_sl = _find_crossing_time(m3_lcb_fn, lsl_pct, max_extrap)
        batch_summaries.append(
            BatchSlopeSummary(
                batch_id=bid,
                n_points=len(b_rows),
                intercept_pct=round(b_int, 3),
                slope_pct_per_month=round(b_slp, 4),
                slope_se=round(b_slp_se, 4),
                batch_shelf_life_lcb_months=b_sl,
            )
        )
        batch_curves[bid] = {"mean_fn": lambda t, a=b_int, b=b_slp: a + b * t, "lcb_fn": m3_lcb_fn}

    # Apply ICH Q1E Decision Tree
    if p_slopes < poolability_alpha:
        selected_model = "SEPARATE_SLOPES"
        worst = min(batch_summaries, key=lambda b: b.batch_shelf_life_lcb_months)
        governing_batch = worst.batch_id
        ich_sl = worst.batch_shelf_life_lcb_months
        ich_curve_fn = batch_curves[governing_batch]["lcb_fn"]
    elif p_intercepts < poolability_alpha:
        selected_model = "COMMON_SLOPE_SEP_INTERCEPTS"
        best_sl = max_extrap
        governing_batch = batch_ids[0]
        ich_curve_fn = pooled_lcb_fn
        for bi, bid in enumerate(batch_ids):
            def _make_m2_lcb(idx: int):
                def _fn(t: float) -> float:
                    x = np.zeros(k + 1, dtype=float)
                    x[idx] = 1.0
                    x[k] = t
                    se = math.sqrt(mse2 * float(x @ cov2 @ x))
                    return float(x @ beta2 - t_crit2 * se)
                return _fn
            fn2 = _make_m2_lcb(bi)
            sl2 = _find_crossing_time(fn2, lsl_pct, max_extrap)
            if sl2 < best_sl:
                best_sl = sl2
                governing_batch = bid
                ich_curve_fn = fn2
        ich_sl = best_sl
    else:
        selected_model = "FULLY_POOLED"
        governing_batch = "ALL_POOLED"
        ich_sl = blind_pooled_lcb_sl
        ich_curve_fn = pooled_lcb_fn

    report = StudyStabilityReport(
        study_id=study_id,
        study_label=study_label,
        lsl_pct=lsl_pct,
        max_observed_months=t_max,
        ich_max_extrapolation_months=max_extrap,
        poolability_alpha=poolability_alpha,
        f_stat_slopes=round(f_slopes, 3),
        p_value_slopes=round(p_slopes, 6),
        f_stat_intercepts=round(f_intercepts, 3),
        p_value_intercepts=round(p_intercepts, 6),
        selected_ich_model=selected_model,
        governing_batch_id=governing_batch,
        naive_pooled_mean_months=naive_mean_sl,
        blind_pooled_lcb95_months=blind_pooled_lcb_sl,
        ich_q1e_shelf_life_months=ich_sl,
        overestimation_prevented_vs_naive_months=round(naive_mean_sl - ich_sl, 2),
        overestimation_prevented_vs_blind_pool_months=round(blind_pooled_lcb_sl - ich_sl, 2),
        batches=batch_summaries,
    )

    curves = {
        "pooled_mean_fn": pooled_mean_fn,
        "pooled_lcb_fn": pooled_lcb_fn,
        "ich_lcb_fn": ich_curve_fn,
        "batch_curves": batch_curves,
    }
    return report, curves
