"""
build_value_data.py
===================
Prepares the tidy inputs the value estimators need, from files you already have.
No rebuild of the person-year pipeline is required.

Inputs:
  Data/Processed/multi_cohort_person_year.csv   (draft info + exit events)
  Data/Raw/contracts/nflverse_contracts.csv     (OTC contracts; see pull_nfl_data.py)

The person-year file carries only the STANDARDIZED cap covariate, but the value
model needs raw shares. So this script re-parses the contracts file directly and
builds three per-season measures, each as a share of that season's league cap:

  cap_share   the player's cap number that season (the flow you priced before)
  apy_share   the average-per-year value of the contract he was on
  gtd_share   the annualized guaranteed money on that contract

apy_share and gtd_share are cleaner revealed-value signals than cap_share, which
restructures distort. The league cap per season is derived from the data itself
(cap_number / cap_percent, median across all contracts), so nothing is hardcoded.

Outputs:
  Data/Processed/retention_panel.csv
      one row per player-season: player_id, gsis_id, pos_group, season, t,
      cap_share, apy_share, gtd_share, exited
  Data/Processed/draft_cross_section.csv
      one row per drafted player: player_id, gsis_id, pos_group, conf_group,
      pick, cohort_year, rookie_cap_share

USAGE:
  python3 build_value_data.py                       # default window 2011-2020
  python3 build_value_data.py --min-cohort 2011 --min-season 2011

Window note: 2011 onward is the rookie-wage-scale era with >95% contract coverage,
which is why it is the default. Earlier cohorts had negotiated rookie salaries and
sparse coverage, so the draft margin is unreliable there.
"""

import argparse
import re
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROCESSED = Path("Data/Processed")
RAW = Path("Data/Raw")


def parse_contracts(path):
    """Parse nflverse_contracts.csv into per (gsis_id, season) shares.

    Reads the per-year breakdown in `cols` for cap_number and cap_percent, and the
    contract-level apy / guaranteed / years fields if present. Returns one row per
    player-season for the dominant contract that season, with cap_share, apy_share,
    and gtd_share expressed against the league cap of that season.
    """
    contracts = pd.read_csv(path, low_memory=False)
    cset = set(contracts.columns)

    def cv(row, name):
        v = row.get(name, np.nan) if name in cset else np.nan
        try:
            return float(v) if pd.notna(v) else np.nan
        except (ValueError, TypeError):
            return np.nan

    rows = []
    for _, row in contracts.iterrows():
        gsis = row.get("gsis_id", np.nan)
        if pd.isna(gsis):
            continue
        apy, gtd, yrs = cv(row, "apy"), cv(row, "guaranteed"), cv(row, "years")
        raw = str(row["cols"]).strip()
        fixed = re.sub(r'\}\s*\{', '},{', raw)
        try:
            entries = json.loads(
                fixed.replace("'", '"').replace("None", "null")
                     .replace("True", "true").replace("False", "false"))
        except Exception:
            continue
        if isinstance(entries, dict):
            entries = [entries]
        for e in entries:
            yr, cp, cn = e.get("year"), e.get("cap_percent"), e.get("cap_number")
            if yr is None or cp is None:
                continue
            try:
                rows.append({"gsis_id": gsis, "season": int(yr),
                             "cap_pct": float(cp),
                             "cap_number": float(cn) if cn is not None else np.nan,
                             "apy": apy, "guaranteed": gtd, "years": yrs})
            except (ValueError, TypeError):
                continue

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No contract-year rows parsed. Check the contracts file.")

    # League cap per season, recovered from the data (cap_number / cap_percent).
    lc = df[(df["cap_pct"] > 0) & df["cap_number"].notna()].copy()
    lc["lg"] = lc["cap_number"] / lc["cap_pct"]
    league = lc.groupby("season")["lg"].median()

    # Keep the dominant contract per player-season (largest cap hit).
    df = (df.sort_values("cap_pct", ascending=False)
            .drop_duplicates(subset=["gsis_id", "season"]).reset_index(drop=True))
    df["league_cap"] = df["season"].map(league)

    with np.errstate(invalid="ignore", divide="ignore"):
        df["apy_share"] = df["apy"] / df["league_cap"]
        df["gtd_share"] = (df["guaranteed"] / df["years"]) / df["league_cap"]

    have_apy = df["apy_share"].notna().sum()
    have_gtd = df["gtd_share"].notna().sum()
    print(f"  contract-level fields: apy_share on {have_apy} player-seasons, "
          f"gtd_share on {have_gtd}")
    if have_apy == 0:
        print("  NOTE: no apy/guaranteed columns found in the contracts file. "
              "Run pull_nfl_data.py to refresh it with the full column set.")

    return df[["gsis_id", "season", "cap_pct", "apy_share", "gtd_share"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year", type=str,
                    default=str(PROCESSED / "multi_cohort_person_year.csv"))
    ap.add_argument("--contracts", type=str,
                    default=str(RAW / "contracts" / "nflverse_contracts.csv"))
    ap.add_argument("--min-cohort", type=int, default=2011)
    ap.add_argument("--min-season", type=int, default=2011)
    args = ap.parse_args()

    py = pd.read_csv(args.person_year, low_memory=False)
    print(f"person-year: {len(py)} rows")
    cap = parse_contracts(args.contracts)
    print(f"contracts:   {len(cap)} player-seasons of cap data "
          f"({cap['season'].min()}-{cap['season'].max()})")

    py = py[py["cohort_year"] >= args.min_cohort].copy()

    # ---- Retention panel ----
    panel = py[["player_id", "gsis_id", "pos_group", "season", "t", "y"]].copy()
    panel = panel.merge(cap, on=["gsis_id", "season"], how="left")
    panel = panel.rename(columns={"cap_pct": "cap_share", "y": "exited"})
    before = len(panel)
    panel = panel[panel["season"] >= args.min_season]
    panel = panel.dropna(subset=["cap_share"])
    print(f"retention panel: {len(panel)} player-seasons "
          f"({before - len(panel)} dropped for missing cap share or season window)")

    # ---- Draft cross-section (one row per player) ----
    draft = (py.sort_values("season")
               .groupby("player_id", as_index=False)
               .agg(gsis_id=("gsis_id", "first"),
                    pos_group=("pos_group", "first"),
                    conf_group=("conf_group", "first"),
                    pick=("pick", "first"),
                    cohort_year=("cohort_year", "first")))
    rookie = (cap.sort_values("season").groupby("gsis_id", as_index=False)
                 .first().rename(columns={"cap_pct": "rookie_cap_share"})
                 [["gsis_id", "rookie_cap_share"]])
    draft = draft.merge(rookie, on="gsis_id", how="left")
    print(f"draft cross-section: {len(draft)} players "
          f"({draft['rookie_cap_share'].notna().sum()} with rookie cap share)")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PROCESSED / "retention_panel.csv", index=False)
    draft.to_csv(PROCESSED / "draft_cross_section.csv", index=False)
    print(f"\n  Saved: {PROCESSED/'retention_panel.csv'}  "
          f"(columns: cap_share, apy_share, gtd_share)")
    print(f"  Saved: {PROCESSED/'draft_cross_section.csv'}")
    print("  Next: python3 estimate_value_covariates.py "
          "--panel Data/Processed/retention_panel.csv "
          "--person-year Data/Processed/multi_cohort_person_year.csv "
          "[--target apy_share|gtd_share|cap_share]")


if __name__ == "__main__":
    main()
