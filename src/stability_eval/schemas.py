"""Pydantic v2 contracts for ICH Q1E stability studies, ANCOVA poolability, and shelf-life estimates."""

from __future__ import annotations

from pydantic import BaseModel, Field


class StabilityMeasurement(BaseModel):
    study_id: str
    batch_id: str
    time_months: float = Field(ge=0.0)
    replicate: int = Field(ge=1)
    assay_pct: float = Field(gt=0.0, le=120.0)


class BatchSlopeSummary(BaseModel):
    batch_id: str
    n_points: int
    intercept_pct: float
    slope_pct_per_month: float
    slope_se: float
    batch_shelf_life_lcb_months: float


class StudyStabilityReport(BaseModel):
    study_id: str
    study_label: str
    lsl_pct: float
    max_observed_months: float
    ich_max_extrapolation_months: float
    poolability_alpha: float
    f_stat_slopes: float
    p_value_slopes: float
    f_stat_intercepts: float
    p_value_intercepts: float
    selected_ich_model: str  # FULLY_POOLED | COMMON_SLOPE_SEP_INTERCEPTS | SEPARATE_SLOPES
    governing_batch_id: str
    naive_pooled_mean_months: float
    blind_pooled_lcb95_months: float
    ich_q1e_shelf_life_months: float
    overestimation_prevented_vs_naive_months: float
    overestimation_prevented_vs_blind_pool_months: float
    batches: list[BatchSlopeSummary]
