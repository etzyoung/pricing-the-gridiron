"""
build_skill_subset.py
=====================
Restrict the duration person-year files and the value panels to the skill positions
(QB, RB_FB, WR_TE), where on-field production data is uniformly available, so the
production control is identical for every player in the sample and nothing is zero-filled.

For the person-year files we also drop the now-empty position dummies (pos_DB, pos_DL,
pos_LB, pos_ST) and drop pos_WR_TE to act as the reference category. Once the offensive
line reference group is gone, keeping all three skill dummies would make them sum to one
on every row and collide with the full set of year dummies, so one must be the reference.

USAGE:
  python3 build_skill_subset.py

INPUTS (must already exist in Data/Processed/):
  multi_cohort_person_year.csv, multi_cohort_prod_person_year.csv,
  retention_panel.csv, retention_panel_prod.csv

OUTPUTS:
  multi_cohort_skill_person_year.csv, multi_cohort_prod_skill_person_year.csv,
  retention_panel_skill.csv, retention_panel_prod_skill.csv
"""
import pandas as pd
from pathlib import Path

PROC = Path("Data/Processed")
SKILL = {"QB", "RB_FB", "WR_TE"}
EMPTY_DUMMIES = ["pos_DB", "pos_DL", "pos_LB", "pos_ST"]
REF_DROP = "pos_WR_TE"   # reference position once OL is gone


def filter_py(stem_in, stem_out):
    df = pd.read_csv(PROC / f"{stem_in}_person_year.csv", low_memory=False)
    n0 = len(df)
    df = df[df["pos_group"].isin(SKILL)].copy()
    drop = [c for c in EMPTY_DUMMIES + [REF_DROP] if c in df.columns]
    df = df.drop(columns=drop)
    df.to_csv(PROC / f"{stem_out}_person_year.csv", index=False)
    pos_left = sorted([c for c in df.columns if c.startswith("pos_") and c != "pos_group"])
    print(f"  {stem_out}_person_year.csv: {n0} -> {len(df)} rows, "
          f"exits {int(df['y'].sum())}, pos dummies kept {pos_left} (WR_TE reference)")


def filter_panel(name_in, name_out):
    df = pd.read_csv(PROC / name_in)
    n0 = len(df)
    df = df[df["pos_group"].isin(SKILL)].copy()
    df.to_csv(PROC / name_out, index=False)
    print(f"  {name_out}: {n0} -> {len(df)} rows")


if __name__ == "__main__":
    print("=" * 60); print("SKILL-POSITION SUBSET (QB, RB_FB, WR_TE)"); print("=" * 60)
    filter_py("multi_cohort", "multi_cohort_skill")
    filter_py("multi_cohort_prod", "multi_cohort_prod_skill")
    filter_panel("retention_panel.csv", "retention_panel_skill.csv")
    filter_panel("retention_panel_prod.csv", "retention_panel_prod_skill.csv")
    print("\nNext, run these four:")
    print("  python3 estimate_duration_model.py --input multi_cohort_skill")
    print("  python3 estimate_duration_model.py --input multi_cohort_prod_skill")
    print("  python3 estimate_value_covariates.py --panel Data/Processed/retention_panel_skill.csv --person-year Data/Processed/multi_cohort_skill_person_year.csv")
    print("  python3 estimate_value_covariates.py --panel Data/Processed/retention_panel_prod_skill.csv --person-year Data/Processed/multi_cohort_prod_skill_person_year.csv")
