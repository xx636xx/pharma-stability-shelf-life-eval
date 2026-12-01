"""Deterministic synthetic HPLC stability datasets for ICH Q1E poolability benchmarking."""

from __future__ import annotations

import numpy as np

from stability_eval.schemas import StabilityMeasurement

TIMEPOINTS_MONTHS = (0.0, 3.0, 6.0, 9.0, 12.0, 18.0, 24.0)


def generate_stability_studies(seed: int = 42) -> dict[str, list[StabilityMeasurement]]:
    """Generate two 3-batch, 24-month HPLC potency stability studies (63 assays each, LSL = 90.0%).

    - STUDY_A_POOLABLE: 3 batches with matching intercept (~100.0%) and degradation slope (~ -0.22%/mo).
    - STUDY_B_NON_POOLABLE: 3 commercial batches where LOT-B3 degrades faster (-0.43%/mo vs -0.21%/mo)
      due to blister-pack moisture ingress -> fails ICH Q1E slope poolability (p < 0.25).
    """
    rng = np.random.default_rng(seed)

    study_specs = {
        "STUDY_A_POOLABLE": [
            ("LOT-A1", 100.0, -0.28),
            ("LOT-A2", 100.0, -0.28),
            ("LOT-A3", 100.0, -0.28),
        ],
        "STUDY_B_NON_POOLABLE": [
            ("LOT-B1", 100.2, -0.21),
            ("LOT-B2", 100.0, -0.23),
            ("LOT-B3", 99.4, -0.43),
        ],
    }

    studies: dict[str, list[StabilityMeasurement]] = {}
    for study_id, batch_params in study_specs.items():
        rows: list[StabilityMeasurement] = []
        for batch_id, intercept, slope in batch_params:
            for t in TIMEPOINTS_MONTHS:
                for rep in (1, 2, 3):
                    # Typical validated HPLC assay repeatability (SD ~ 0.45% label claim)
                    noise = float(rng.normal(0.0, 0.45))
                    assay = round(intercept + slope * t + noise, 3)
                    rows.append(
                        StabilityMeasurement(
                            study_id=study_id,
                            batch_id=batch_id,
                            time_months=t,
                            replicate=rep,
                            assay_pct=assay,
                        )
                    )
        studies[study_id] = rows
    return studies
