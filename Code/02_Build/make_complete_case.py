"""
make_complete_case.py
=====================
Builds the combine-complete subsample for the complete-case analysis.

Tests whether the insignificance of the combine measurables in the full
multi-cohort model is an artifact of missing-data imputation. In
build_multi_cohort.py the combine covariates are standardized on the
observed players, then missing values are filled with 0.0 (the post-
standardization mean). Those imputed zeros carry no combine signal but are
treated as average, which attenuates the forty, bench, and BMI coefficients.

This script keeps only players whose forty, bench, and BMI were all observed
(no imputation), then writes a person-year file the existing estimator reads.
A standardized continuous covariate equals exactly 0.0 only when it was
imputed, so completeness is detected by nonzero forty_std, bench_std, bmi_std.

USAGE:
  python3 make_complete_case.py
  python3 estimate_duration_model.py --input multi_cohort_complete

OUTPUT:
  Data/Processed/multi_cohort_complete_person_year.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

PROCESSED = Path("Data/Processed")
SRC = PROCESSED / "multi_cohort_person_year.csv"

df = pd.read_csv(SRC, low_memory=False)
n_py_all, n_pl_all = len(df), df["player_id"].nunique()

# A standardized combine column is exactly 0.0 only when it was imputed.
combine_cols = ["forty_std", "bench_std", "bmi_std"]
complete = np.ones(len(df), dtype=bool)
for c in combine_cols:
    complete &= df[c].to_numpy() != 0.0

sub = df[complete].copy()

print("Complete-case (combine) subsample")
print("=" * 52)
print(f"  full sample:       {n_pl_all} players, {n_py_all} person-years")
print(f"  complete combine:  {sub['player_id'].nunique()} players, {len(sub)} person-years")
print(f"  player coverage:   {sub['player_id'].nunique()/n_pl_all:.1%}")
print(f"  exits (y=1):       {int(sub['y'].sum())}")

# Reference: looser forty+bmi-only definition (bench is the sparsest drill)
fb = (df["forty_std"].to_numpy() != 0.0) & (df["bmi_std"].to_numpy() != 0.0)
print(f"  [ref] forty+bmi only: {df[fb]['player_id'].nunique()} players, {int(fb.sum())} person-years")

out = PROCESSED / "multi_cohort_complete_person_year.csv"
sub.to_csv(out, index=False)
print(f"\n  Saved: {out}")
print("  Next: python3 estimate_duration_model.py --input multi_cohort_complete")
