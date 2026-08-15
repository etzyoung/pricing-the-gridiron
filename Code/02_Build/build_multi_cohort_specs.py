"""
build_multi_cohort_specs.py
===========================
Creates person-year subsets for specification comparison.
Runs estimate_duration_model.py on each subset so the
presentation_figures.R spec comparison gets full results.

SPECIFICATIONS:
  core      : pick_pct_std + position + conference + year dummies only
  combine   : core + forty_std + bench_std + bmi_std + wt_forty_inter
  contracts : combine + cap_rookie_std + cap_pct_std
  contracts2012 : the contracts covariates on cohorts FULL_MIN_COHORT and later
  full      : contracts + snap_pct_std + weeks_missed_std + team_winpct_std,
              restricted to cohorts drafted from FULL_MIN_COHORT on

The contracts2012 specification exists so that full has a same-sample
comparison. Reading full against contracts changes the covariates and the
cohorts at once, which cannot say whether the estimate moved because of the new
controls or because the later cohorts differ. Reading full against
contracts2012 changes the covariates alone.

The full specification is restricted because two of its covariates do not exist
for the early panel. Snap counts begin in 2012 and injury reports begin in 2009,
so a player drafted in 2003 has no snap share to condition on. Without the
restriction those rows would be filled with zero, which on a standardized
covariate means the league average, so a player whose snap share is unrecorded
would be treated as an average starter. The restriction is applied on the draft
cohort rather than on the season so that every career spell stays whole. A
filter on season would drop the early years of players drafted before the cutoff
while keeping their later years, which left-truncates those spells and biases
the duration model.

USAGE:
  python3 build_multi_cohort_specs.py
  Then Rscript presentation_figures.R
"""

import pandas as pd
import subprocess
from pathlib import Path

PROCESSED_DIR = Path("Data/Processed")
BASE = PROCESSED_DIR / "multi_cohort_person_year.csv"

# Snap counts start in 2012 (snap_counts_2012_2024.parquet) and injuries in 2009
# (injuries_2009_2024.csv), so the full specification uses cohorts from 2012 on.
FULL_MIN_COHORT = 2012

print("Loading multi-cohort person-year table...")
py = pd.read_csv(BASE, low_memory=False)
print(f"  Loaded: {len(py)} rows")

# Column groups
u_cols    = [f"u{j:02d}" for j in range(1, 16)]
pos_cols  = [c for c in py.columns if c.startswith("pos_")
             and c not in ["pos_group","pos_OL"]]
conf_cols = [c for c in py.columns if c.startswith("conf_")
             and c not in ["conf_group","conf_Other_G5"]]

id_cols = ["cohort_year","y","player_id","player_name","gsis_id",
           "entry_season","season","t","t_n","censored",
           "pos_group","conf_group","pick","pick_pct_raw",
           "pick_pct_std","nfl_team_use"]
id_cols = [c for c in id_cols if c in py.columns]

specs = {
    "multi_cohort_core": (
        u_cols + pos_cols + conf_cols +
        ["pick_pct_std"]
    ),
    "multi_cohort_combine": (
        u_cols + pos_cols + conf_cols +
        ["pick_pct_std","forty_std","bench_std","bmi_std","wt_forty_inter"]
    ),
    "multi_cohort_contracts": (
        u_cols + pos_cols + conf_cols +
        ["pick_pct_std","forty_std","bench_std","bmi_std","wt_forty_inter",
         "cap_rookie_std","cap_pct_std"]
    ),
    "multi_cohort_contracts2012": (
        u_cols + pos_cols + conf_cols +
        ["pick_pct_std","forty_std","bench_std","bmi_std","wt_forty_inter",
         "cap_rookie_std","cap_pct_std"]
    ),
    "multi_cohort_full": (
        u_cols + pos_cols + conf_cols +
        ["pick_pct_std","forty_std","bench_std","bmi_std","wt_forty_inter",
         "cap_rookie_std","cap_pct_std",
         "snap_pct_std","weeks_missed_std","team_winpct_std"]
    ),
}

# Specifications restricted to a later set of draft cohorts, with the reason.
COHORT_RESTRICTED = {
    "multi_cohort_contracts2012": (FULL_MIN_COHORT,
                                   "same-sample comparison for the full spec"),
    "multi_cohort_full": (FULL_MIN_COHORT,
                          "snap counts begin in 2012, injuries in 2009"),
}

for spec_name, x_cols in specs.items():
    available = [c for c in x_cols if c in py.columns]
    missing   = [c for c in x_cols if c not in py.columns]
    if missing:
        print(f"  [WARN] {spec_name} missing: {missing}")

    # Restrict on the draft cohort where a covariate does not cover the early
    # panel. Filtering on cohort_year keeps whole spells; filtering on season
    # would left-truncate players drafted before the cutoff.
    src = py
    if spec_name in COHORT_RESTRICTED:
        min_cohort, reason = COHORT_RESTRICTED[spec_name]
        src = py[py["cohort_year"] >= min_cohort]
        print(f"  {spec_name}: restricted to cohorts {min_cohort}+ ({reason}); "
              f"{len(src)} of {len(py)} rows retained")

    out_cols = id_cols + [c for c in available if c not in id_cols]
    # Fill only non-id columns; leave player_id / gsis_id / names intact so the
    # upstream player_id == 0 fix is not undone here. Note that on a
    # standardized covariate a zero is the sample mean, so this is mean
    # imputation rather than a neutral placeholder. It is acceptable for the
    # combine variables because the complete-case specification is the stated
    # robustness check on exactly that choice. It is not acceptable for snap
    # share and injuries, which is why the full specification is cohort
    # restricted above rather than zero filled.
    _idc   = [c for c in id_cols if c in out_cols]
    _numc  = [c for c in out_cols if c not in _idc]
    subset = src[out_cols].copy()

    # Report what is actually being imputed before it happens, so a covariate
    # that is silently absent for part of the panel cannot pass unnoticed.
    for c in _numc:
        frac = subset[c].isna().mean()
        if frac > 0.01:
            print(f"    [IMPUTE] {spec_name}: {c} is {frac:.1%} missing, "
                  f"filled with 0 (the standardized mean)")

    subset[_numc] = subset[_numc].fillna(0)

    # A cohort-restricted panel can leave a design column with no variation. No
    # player drafted in 2012 or later has reached a fifteenth season yet, so u15
    # is all zeros in those specifications. An all-constant column makes the
    # design rank deficient, its coefficient meaningless, and the observed
    # information singular, which forces the standard errors through a
    # pseudo-inverse. Dropping it is the honest fix, since the parameter is not
    # identified rather than merely awkward to estimate.
    design_cols = [c for c in available if c not in _idc]
    dead = [c for c in design_cols if subset[c].nunique(dropna=False) <= 1]
    if dead:
        print(f"    [DROP] {spec_name}: no variation in {dead}; "
              f"removed to keep the design full rank")
        subset = subset.drop(columns=dead)
        available = [c for c in available if c not in dead]

    out_path = PROCESSED_DIR / f"{spec_name}_person_year.csv"
    subset.to_csv(out_path, index=False)
    print(f"  Saved: {out_path} ({len(subset)} rows, {len(available)} x_cols)")

    # Run estimation
    print(f"  Running estimate_duration_model.py --input {spec_name}...")
    result = subprocess.run(
        ["python3", "Code/03_Estimate/Duration/estimate_duration_model.py", "--input", spec_name],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print(f"  Estimation complete for {spec_name}")
    else:
        print(f"  [ERROR] {spec_name}:")
        print(result.stderr[-500:])

print("\nAll specs done. Now run: Rscript presentation_figures.R")
