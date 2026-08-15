"""
build_defensive_production.py
=============================
A cross-position production control for defensive players, covering the full
2000-2020 panel. This closes the gap flagged in peer review: the existing
production controls are offense-only (fantasy points, offensive EPA), so a
defensive player's quality never enters the model directly.

Why a box-score composite and not EPA-allowed. Attributing play-level EPA to an
individual defender requires participation data (who was on the field), which
nflverse only provides from 2016 on, under half the panel. Box-score defensive
stats go back to 1999, so a composite of them is the only defensive quality
measure that covers all 21 cohorts. EPA-allowed remains a possible robustness
check on the 2016+ subsample, not the main control.

The composite. For each defensive player-season, the available counting stats
(solo and assisted tackles, tackles for loss, sacks, QB hits, interceptions,
passes defended, forced fumbles, defensive touchdowns) are turned into z-scores
within position group and season, so a defensive back is compared to other
defensive backs that year, not to pass rushers. The z-scores are averaged into a
single standardized production index. Higher means more productive.

The test. The discrete-time exit hazard is refit on defensive players with the
draft-pick percentile alone, then again adding the production index. If the pick
odds ratio survives the production control, draft-position mispricing is not just
an artifact of better picks being better players, now shown for defenders too.

USAGE:
  python3 build_defensive_production.py --synthetic
  python3 build_defensive_production.py \
      --def-stats Data/Raw/player_stats/player_stats_seasonal.csv \
      --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
      --outdir Data/Processed
INPUTS:
  --def-stats     seasonal player stats with gsis_id (or player_id), season, and
                  def_* columns (nflverse load_player_stats output, defense).
  --person-year   the discrete-time panel (for keys, position, pick, and y).
OUTPUTS:
  defensive_production.csv                 player-season composite index
  person_year_with_defprod.csv             panel with the def_prod_z column merged
  defensive_person_year.csv                duration-ready defensive panel

The --person-year panel should carry the same time-varying controls as the
offensive specification (snap_pct_std, weeks_missed_std, team_winpct_std,
cap_pct_std). estimate_duration_model.py selects its controls by intersecting a
preferred list against the columns present, so a panel missing those columns
yields a defensive model with fewer controls than the offensive one and says
nothing about it. Pass multi_cohort_full_person_year.csv rather than
multi_cohort_contracts_person_year.csv, which carries cap_pct_std alone.
"""

import argparse
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

# candidate positive-production columns (nflverse seasonal defense naming);
# the script uses whichever are present.
CANDIDATES = [
    "def_tackles_solo", "def_tackle_assists", "def_tackles_with_assist",
    "def_tackles_for_loss", "def_sacks", "def_qb_hits",
    "def_interceptions", "def_pass_defended", "def_passes_defensed",
    "def_fumbles_forced", "def_tds", "def_interception_yards",
]
DEF_POS = ["DB", "DL", "LB"]   # ST handled separately; offense excluded


def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def fit_logit(X, y, ridge=1e-6, iters=200):
    cols = list(X.columns); Xv = X.to_numpy(float); yv = np.asarray(y, float)
    b = np.zeros(Xv.shape[1])
    for _ in range(iters):
        p = sigmoid(Xv @ b); W = np.clip(p*(1-p), 1e-9, None)
        g = Xv.T @ (yv - p) - ridge*b
        H = Xv.T @ (Xv*W[:, None]) + ridge*np.eye(Xv.shape[1])
        step = np.linalg.solve(H, g); b += step
        if np.max(np.abs(step)) < 1e-9: break
    p = sigmoid(Xv @ b); W = np.clip(p*(1-p), 1e-9, None)
    se = np.sqrt(np.diag(np.linalg.pinv(Xv.T @ (Xv*W[:, None]))))
    return pd.Series(b, cols), pd.Series(se, cols)


def build_composite(defstats, panel):
    """Return player-season composite index, normalized within pos_group x season."""
    present = [c for c in CANDIDATES if c in defstats.columns]
    if not present:
        raise SystemExit("No recognized def_* columns found. Columns available: "
                         + ", ".join(defstats.columns[:40]))
    print(f"  using defensive stats: {present}")

    # In nflverse seasonal stats the id column (often named player_id) IS the
    # gsis id, which is how the panel keys players. Normalize to gsis_id so the
    # position lookup and the final merge line up.
    idcol = "gsis_id" if "gsis_id" in defstats.columns else "player_id"
    key = "gsis_id"
    ds = defstats[[idcol, "season"] + present].copy().rename(columns={idcol: key})
    # collapse to one row per player-season if the stats are weekly
    ds = ds.groupby([key, "season"], as_index=False)[present].sum(min_count=1)

    # attach position group from the panel, keyed on gsis_id
    posmap = panel[[key, "pos_group"]].drop_duplicates(key).set_index(key)["pos_group"]
    ds["pos_group"] = ds[key].map(posmap)
    ds = ds[ds["pos_group"].isin(DEF_POS)].copy()

    # z-score each stat within pos_group x season, then average
    zcols = []
    for c in present:
        z = (ds.groupby(["pos_group", "season"])[c]
               .transform(lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else 0.0))
        ds[f"z_{c}"] = z.fillna(0.0)
        zcols.append(f"z_{c}")
    ds["def_prod_z"] = ds[zcols].mean(axis=1)
    # standardize the composite overall so its scale matches other _std covariates
    ds["def_prod_z"] = (ds["def_prod_z"] - ds["def_prod_z"].mean()) / ds["def_prod_z"].std(ddof=0)
    return ds[[key, "season", "pos_group", "def_prod_z"]], key


def hazard_design(df, add_prod):
    X = pd.DataFrame(index=df.index); X["intercept"] = 1.0
    X["pick_pct_std"] = df["pick_pct_std"].astype(float).values
    for p in ["DL", "LB"]:               # DB reference among defensive groups
        X[f"pos_{p}"] = (df["pos_group"] == p).astype(float).values
    for t in sorted(df["t"].unique()):
        if t != 1 and 1 <= t <= 15:
            X[f"t_{t}"] = (df["t"] == t).astype(float).values
    if add_prod:
        X["def_prod_z"] = df["def_prod_z"].astype(float).values
    return X


def refit_report(panel_def):
    out = {}
    for label, addp in [("pick_only", False), ("pick_plus_defprod", True)]:
        X = hazard_design(panel_def, addp)
        b, se = fit_logit(X, panel_def["y"])
        z = b / se; p = 2*(1 - stats.norm.cdf(np.abs(z)))
        out[label] = {"pick_OR": float(np.exp(b["pick_pct_std"])),
                      "pick_p": float(p[b.index.get_loc("pick_pct_std")]),
                      "defprod_OR": (float(np.exp(b["def_prod_z"])) if "def_prod_z" in b else np.nan),
                      "defprod_p": (float(p[b.index.get_loc("def_prod_z")]) if "def_prod_z" in b else np.nan)}
    return out


def run(defstats, panel, outdir, selftest=False, stem="defensive"):
    panel = panel[panel.player_id != 0].copy()
    comp, key = build_composite(defstats, panel)
    print(f"  defensive player-seasons with a production index: {len(comp)}")

    merged = panel.merge(comp[[key, "season", "def_prod_z"]], on=[key, "season"], how="left")
    pdef = merged[merged["pos_group"].isin(DEF_POS)].copy()
    # Player-seasons with no recorded defensive stat line get the composite mean,
    # since the index is standardized. That is NOT the same as being an average
    # defender. Most players with no stat line barely played, so the missingness
    # is informative and is carried separately as prod_def_miss below, alongside
    # snap share in the duration panel.
    pdef["def_prod_z"] = pdef["def_prod_z"].fillna(0.0)
    print(f"  defensive person-seasons in the hazard rerun: {len(pdef)}  "
          f"(players: {pdef.player_id.nunique()})")

    # The stripped-down refit below is a self-test on synthetic data only. On
    # real data the reported defensive estimate is the one from
    # estimate_duration_model.py --input defensive, which carries the year
    # dummies, conference, combine, and cap covariates that this design omits.
    # Running both on real data produced two different defensive pick odds
    # ratios from the same panel, so the real-data path no longer refits.
    res = refit_report(pdef) if selftest else None
    if selftest:
        print("\n  SELF-TEST HAZARD: pick effect before and after the control")
        a, c = res["pick_only"], res["pick_plus_defprod"]
        print(f"    pick OR, pick only        : {a['pick_OR']:.3f}  (p={a['pick_p']:.1e})")
        print(f"    pick OR, + def production : {c['pick_OR']:.3f}  (p={c['pick_p']:.1e})")
        print(f"    def production OR         : {c['defprod_OR']:.3f}  (p={c['defprod_p']:.1e})  "
              f"(<1 means more productive -> less likely to exit)")

    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    # Only the canonical all-cohort run writes the shared composite and merged
    # panel. estimate_defensive_benchmark.py and estimate_defensive_value.py
    # both read defensive_production.csv, so a cohort-restricted run must not
    # overwrite it with a smaller version.
    if stem == "defensive":
        comp.to_csv(outdir / "defensive_production.csv", index=False)
        merged.to_csv(outdir / "person_year_with_defprod.csv", index=False)
    else:
        print(f"  stem={stem}: shared composite and merged panel left untouched")

    # Also write a duration-model-ready file: defensive subset only, production
    # renamed to a prod_ column (so estimate_duration_model.py ingests it as a
    # time-varying control), a missing indicator split out, and the all-zero
    # offensive position dummies plus the DB reference dropped to keep full rank.
    dh = merged[merged["pos_group"].isin(DEF_POS)].copy()
    dh["prod_def_miss"] = dh["def_prod_z"].isna().astype(int)
    dh["prod_def"] = dh["def_prod_z"].fillna(0.0)
    dh = dh.drop(columns=[c for c in ["def_prod_z"] if c in dh.columns])
    for c in ["pos_QB", "pos_RB_FB", "pos_ST", "pos_WR_TE", "pos_DB"]:
        if c in dh.columns:
            dh = dh.drop(columns=c)
    dh.to_csv(outdir / f"{stem}_person_year.csv", index=False)
    print(f"  Wrote duration-ready {stem}_person_year.csv ({len(dh)} rows): "
          f"run  python3 estimate_duration_model.py --input {stem}")
    if selftest:
        pd.DataFrame([
            {"spec": "pick_only", **res["pick_only"]},
            {"spec": "pick_plus_defprod", **res["pick_plus_defprod"]},
        ]).to_csv(outdir / "defensive_production_model.csv", index=False)
    print(f"\n  Saved composite and merged panel to {outdir}/")
    return res


def synthetic(seed=0):
    """Defensive players where better picks are modestly more productive, and both
    a later pick and lower production raise exit risk. The pick OR should stay > 1
    after adding production, and production OR should be < 1."""
    rng = np.random.default_rng(seed)
    rows_stats, rows_panel = [], []
    pid = 0
    for cohort in range(2000, 2021):
        for _ in range(120):
            pid += 1
            pos = rng.choice(["DB", "DL", "LB"])
            pick = rng.normal(0, 1)
            quality = -0.5 * pick + rng.normal(0, 1)     # better picks slightly better
            for t in range(1, 12):
                # production this season tracks quality with noise
                prod = quality + rng.normal(0, 0.5)
                lp = -2.2 + 0.6 * pick - 0.5 * prod + 0.12 * t
                exit = rng.random() < sigmoid(lp)
                rows_panel.append({"player_id": pid, "gsis_id": f"G{pid}",
                                   "season": cohort + t - 1, "t": t, "y": int(exit),
                                   "pos_group": pos, "pick_pct_std": pick})
                # emit box-score stats scaled by production
                base = max(prod, -2)
                rows_stats.append({"gsis_id": f"G{pid}", "season": cohort + t - 1,
                                   "def_tackles_solo": max(0, 40 + 12*base + rng.normal(0, 5)),
                                   "def_sacks": max(0, 3 + 1.5*base + rng.normal(0, 1)),
                                   "def_interceptions": max(0, 1 + 0.6*base + rng.normal(0, 0.5)),
                                   "def_pass_defended": max(0, 5 + 2*base + rng.normal(0, 1)),
                                   "def_qb_hits": max(0, 4 + 2*base + rng.normal(0, 1))})
                if exit: break
    return pd.DataFrame(rows_stats), pd.DataFrame(rows_panel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--def-stats"); ap.add_argument("--person-year")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--outdir", default="Data/Processed")
    ap.add_argument("--stem", default="defensive",
                    help="output stem for the duration-ready panel; the "
                         "canonical all-cohort run uses 'defensive' and is the "
                         "only one that writes the shared composite")
    a = ap.parse_args()
    if a.synthetic:
        print("="*62); print("SYNTHETIC SELF-TEST (defensive production control)"); print("="*62)
        ds, pn = synthetic()
        res = run(ds, pn, "/tmp/defprod_selftest", selftest=True)
        c = res["pick_plus_defprod"]
        ok = c["pick_OR"] > 1.05 and c["defprod_OR"] < 1.0
        print(f"\n  VALIDATION: pick OR>1 after control and production OR<1: "
              f"{'OK' if ok else 'CHECK'}")
        return
    if not (a.def_stats and a.person_year):
        sys.exit("Provide --def-stats and --person-year, or use --synthetic.")
    print("="*62); print("DEFENSIVE PRODUCTION CONTROL (full cohort)"); print("="*62)
    ds = pd.read_csv(a.def_stats, low_memory=False)
    pn = pd.read_csv(a.person_year, low_memory=False)
    run(ds, pn, a.outdir, stem=a.stem)


if __name__ == "__main__":
    main()
