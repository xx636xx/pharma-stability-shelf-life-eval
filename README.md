# ICH Q1E Pharmaceutical Stability & Shelf-Life Modeling (`pharma-stability-shelf-life-eval`)

> **Problem:** In pharmaceutical and fine-chemical stability studies (ICH Q1A/Q1E), fitting a naive pooled linear regression across batches—or omitting the 95% one-sided lower confidence bound—can **overestimate shelf life by 9–12+ months** when a single production batch degrades faster due to moisture ingress or packaging variance.

![ICH Q1E Stability & Shelf-Life Dashboard](assets/pharma_stability_overview.png)

## Key Verified Results (Pure-NumPy ICH Q1E ANCOVA + Exact F/t Math)

Evaluated on two deterministic 3-batch, 24-month HPLC potency stability studies (`63` replicate assays per study, `LSL = 90.0%` label claim, ICH extrapolation cap `36.0` months, poolability significance `α = 0.25`):

| Stability Study | ANCOVA `p_slope` (`α = 0.25`) | Selected ICH Q1E Model | Naive Pooled Mean | Blind Pooled 95% LCB | **ICH Q1E Compliant** | Overestimation Prevented |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Study A** *(Poolable Pilot Batches)* | `0.5856` *(≥ 0.25)* | `FULLY_POOLED` | 35.8 mo | 34.9 mo | **34.9 mo** | +0.9 mo vs. naive |
| **Study B** *(Fast-Degrading `LOT-B3`)* | `< 1e-6` *(< 0.25)* | `SEPARATE_SLOPES` (`LOT-B3`) | 34.2 mo | 30.9 mo | **21.9 mo** | **+12.3 mo vs. naive** *(+9.0 mo vs. blind pool)* |

### Per-Batch Degradation Rates (Study B)
- `LOT-B1`: `-0.218%/mo` (`36.0 mo` LCB)
- `LOT-B2`: `-0.231%/mo` (`36.0 mo` LCB)
- **`LOT-B3` *(Governing Batch)***: **`-0.409%/mo` (`21.9 mo` LCB)** — detected immediately by the ICH Q1E ANCOVA slope poolability F-test.

## Quickstart

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -e ".[dev]"

# Run the ICH Q1E stability evaluation and generate JSON/CSV reports + PNG dashboard
python -m stability_eval.cli --out-dir outputs --chart assets/pharma_stability_overview.png

# Run automated pytest suite (exact F/t math verification, ICH Q1E decision tree, CLI)
python -m pytest -v
```

## Technical Highlights

- **Zero `scipy` Dependency:** Implements exact regularized incomplete beta (`betainc` via modified Lentz continued fraction), `F`-distribution survival (`f_sf`), and Student's `t` quantiles (`t_ppf`) in pure Python/NumPy—verified to `< 1e-4` against textbook critical values in `tests/test_stability.py`.
- **Full ICH Q1E Decision Tree (`α = 0.25`):** Sequentially tests equality of slopes (Model 2 vs. Model 3) and equality of intercepts (Model 1 vs. Model 2), then applies the 95% one-sided lower confidence bound to the governing batch.

## Author

**Alejandro Montejo de Luna** — MIT License (`LICENSE`).
