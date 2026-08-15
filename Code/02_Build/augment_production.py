"""
augment_production.py
=====================
Adds on-field production controls to the person-year file and the retention panel,
so the duration and value models can test whether draft position still predicts
retention and value after controlling for what players actually do on the field.

Source: player_stats_seasonal (offensive production), joined on gsis_id and season.
Builds within-position-season standardized covariates so they are comparable across
positions and so positions with no production data get a neutral zero:

    prod_epa_std    total EPA (passing + rushing + receiving), a quality measure
    prod_fpts_std   fantasy points (PPR), a broad production composite
    prod_games_std  games played, availability

Coverage is offensive skill positions; OL, defense, and special teams get zeros and
keep relying on the usage measures already in the model. The script reports the merge
match rate by position so coverage is explicit.

USAGE:
  python3 augment_production.py --synthetic
  python3 augment_production.py \
      --person-year Data/Processed/multi_cohort_person_year.csv \
      --panel Data/Processed/retention_panel.csv \
      --player-stats Data/Raw/player_stats/player_stats_seasonal.csv

OUTPUTS:
  Data/Processed/multi_cohort_prod_person_year.csv
  Data/Processed/retention_panel_prod.csv

Then:
  duration model: add prod_* to the design (see snippet from Claude), run --input multi_cohort_prod
  value floor:    run on retention_panel_prod.csv with prod_* added to design()
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

PROCESSED = Path("Data/Processed")
PROD_COLS = ["prod_epa_std", "prod_fpts_std", "prod_games_std"]


def build_production(ps):
    """Collapse player_stats_seasonal (REG) to one row per (gsis, season) with raw
    production measures."""
    if "season_type" in ps.columns:
        ps = ps[ps["season_type"].astype(str).str.upper().isin(["REG", "REGULAR", "REG_SEASON"])]
    g = ps.copy()
    for c in ["passing_epa", "rushing_epa", "receiving_epa", "fantasy_points_ppr",
              "passing_yards", "rushing_yards", "receiving_yards",
              "passing_tds", "rushing_tds", "receiving_tds", "games"]:
        if c not in g.columns:
            g[c] = 0.0
        g[c] = pd.to_numeric(g[c], errors="coerce").fillna(0.0)
    g = g.groupby(["player_id", "season"], as_index=False).agg(
        epa=("passing_epa", "sum"), epa2=("rushing_epa", "sum"), epa3=("receiving_epa", "sum"),
        fpts=("fantasy_points_ppr", "sum"), games=("games", "max"))
    g["total_epa"] = g["epa"] + g["epa2"] + g["epa3"]
    return g[["player_id", "season", "total_epa", "fpts", "games"]].rename(columns={"player_id": "gsis_id"})


def zscore_within(df, raw, by=("pos_group", "season")):
    """Standardize raw within position-season; zero where undefined or missing."""
    out = df.copy()
    grp = out.groupby(list(by))[raw]
    mean = grp.transform("mean"); std = grp.transform("std")
    z = (out[raw] - mean) / std
    return z.where(std > 0, 0.0).fillna(0.0)


def merge_prod(frame, prod, keys=("gsis_id", "season")):
    m = frame.merge(prod, on=list(keys), how="left")
    matched = m["total_epa"].notna()
    for r in ["total_epa", "fpts", "games"]:
        m[r] = m[r].fillna(0.0)
    m["prod_epa_std"] = zscore_within(m, "total_epa")
    m["prod_fpts_std"] = zscore_within(m, "fpts")
    m["prod_games_std"] = zscore_within(m, "games")
    return m.drop(columns=["total_epa", "fpts", "games"]), matched


def report_match(frame, matched):
    print("\n  merge match rate by position (share of player-seasons with production):")
    t = frame.assign(_m=matched.values).groupby("pos_group")["_m"].mean().sort_values(ascending=False)
    for pos, r in t.items():
        print(f"    {pos:<7} {100*r:4.0f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year"); ap.add_argument("--panel"); ap.add_argument("--player-stats")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    if a.synthetic:
        synthetic_test(); return

    print("=" * 60); print("AUGMENT WITH ON-FIELD PRODUCTION"); print("=" * 60)
    py = pd.read_csv(a.person_year, low_memory=False)
    panel = pd.read_csv(a.panel)
    ps = pd.read_csv(a.player_stats, low_memory=False)
    prod = build_production(ps)
    print(f"  production rows (player-seasons): {len(prod)}  "
          f"({prod['season'].min()}-{prod['season'].max()})")

    pyx, m_py = merge_prod(py, prod)
    report_match(py, m_py)
    panx, _ = merge_prod(panel, prod)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    pyx.to_csv(PROCESSED / "multi_cohort_prod_person_year.csv", index=False)
    panx.to_csv(PROCESSED / "retention_panel_prod.csv", index=False)
    print(f"\n  Saved: multi_cohort_prod_person_year.csv (+{len(PROD_COLS)} prod cols)")
    print(f"  Saved: retention_panel_prod.csv")
    print("  Next: add prod_* to the duration design and run --input multi_cohort_prod;")
    print("        run the value floor on retention_panel_prod.csv with prod_* in design().")


# --------------------------------------------------------------------------
def _sig(z): return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def _logit(X, y, iters=200, ridge=1e-6):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = _sig(X @ b); W = np.clip(p * (1 - p), 1e-9, None)
        b += np.linalg.solve(X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1]),
                             X.T @ (y - p) - ridge * b)
    return b


def synthetic_test():
    print("=" * 60); print("SYNTHETIC SELF-TEST (does the mispricing test behave?)"); print("=" * 60)
    rng = np.random.default_rng(0)
    for label, direct in [("full mediation (pick acts only via production)", 0.0),
                          ("direct effect (pick acts beyond production)", 1.2)]:
        rows = []
        for i in range(4000):
            pick = rng.normal(0, 1)
            production = -0.8 * pick + rng.normal(0, 1)          # better picks produce more
            z = -1.0 - 0.9 * production + direct * pick          # exit falls with production
            rows.append((pick, production, int(rng.random() < _sig(z))))
        d = pd.DataFrame(rows, columns=["pick_pct_std", "total_epa", "y"])
        d["pos_group"] = "QB"; d["season"] = 2015
        d["prod_epa_std"] = zscore_within(d, "total_epa")
        n = len(d); inter = np.ones((n, 1))
        b_wo = _logit(np.hstack([inter, d[["pick_pct_std"]].values]), d["y"].values)[1]
        b_w = _logit(np.hstack([inter, d[["pick_pct_std", "prod_epa_std"]].values]), d["y"].values)[1]
        print(f"\n  {label}")
        print(f"    pick coef without production: {b_wo:+.3f}")
        print(f"    pick coef with production:    {b_w:+.3f}")
        if direct == 0.0:
            print(f"    -> collapses toward 0 when production is added: {'OK' if abs(b_w) < 0.3*abs(b_wo)+0.1 else 'CHECK'}")
        else:
            print(f"    -> survives with production in: {'OK' if abs(b_w) > 0.3 else 'CHECK'}")


if __name__ == "__main__":
    main()
