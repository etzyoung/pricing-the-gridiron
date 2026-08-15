"""
estimate_defensive_value.py
===========================
The defensive analog of the offensive value-floor work: a revealed-preference
value floor for defensive players (DB, DL, LB), estimated across the whole
quantile process, with the draft-pick percentile and the new defensive production
score as covariates. This brings the defensive side up to the same level as the
offensive/skill side, which already had a covariate value floor across quantiles.

Model. On retained defensive player-seasons, value in cap-share units is read by
quantile regression,

    Q_tau( cap_share | z ) = z' delta_tau,

where z is the intercept, position indicators (DB the reference), conference
indicators, the standardized draft-pick percentile, and the standardized
defensive production score. For each quantile tau in the grid the design is
identical, so the coefficient paths show how the floor, the draft-position
gradient, and the production gradient evolve from the lower body to the star tail.

What to read.
  - delta on pick_pct_std: the value-side mispricing for defenders. Negative means
    later picks command a lower floor even at a given production level.
  - delta on def_prod_z: whether on-field production raises the defensive value
    floor, and whether that effect is a floor phenomenon or a tail phenomenon.
  - canonical position floors by quantile: DB, DL, LB value floors from the body
    to the star outcome.

Inference is a player-clustered bootstrap (resampling whole players), matching the
offensive quantile-process script.

USAGE:
  python3 estimate_defensive_value.py --synthetic
  python3 estimate_defensive_value.py \
      --panel Data/Processed/retention_panel.csv \
      --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
      --def-prod Data/Processed/defensive_production.csv \
      --outdir Data/Processed
OPTIONS:
  --target cap_share|apy_share|gtd_share
  --quantiles 0.10,0.25,0.50,0.75,0.85,0.90,0.95
  --bootstrap-reps 300         (0 disables)
OUTPUTS (to --outdir):
  defensive_value_coefficients_{target}.csv     coefficient path with CIs
  defensive_value_floors_{target}.csv           position floors by quantile
"""

import argparse
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path

DEF_POS = ["DB", "DL", "LB"]
REF_POS = "DB"
DEFAULT_GRID = [0.10, 0.25, 0.50, 0.75, 0.85, 0.90, 0.95]
CONF_CANDIDATES = ["Big_12", "Big_East", "Big_Ten", "Other_G5", "Pac", "SEC"]  # ACC ref


def quantile_fit(Xv, yv, q):
    try:
        import statsmodels.api as sm
        return np.asarray(sm.QuantReg(yv, Xv).fit(q=q, max_iter=5000).params, float)
    except Exception:
        from scipy.optimize import linprog
        from scipy import sparse
        n, k = Xv.shape
        c = np.concatenate([np.zeros(k), q*np.ones(n), (1-q)*np.ones(n)])
        A = sparse.hstack([sparse.csr_matrix(Xv), sparse.identity(n), -sparse.identity(n)]).tocsr()
        r = linprog(c, A_eq=A, b_eq=yv, bounds=[(None, None)]*k + [(0, None)]*(2*n), method="highs")
        return r.x[:k]


def design(df):
    X = pd.DataFrame(index=df.index)
    X["intercept"] = 1.0
    for p in ["DL", "LB"]:                      # DB is the reference
        X[f"pos_{p}"] = (df["pos_group"] == p).astype(float).values
    for c in CONF_CANDIDATES:
        col = f"conf_{c}"
        X[col] = (df.get("conf_group") == c).astype(float).values if "conf_group" in df else 0.0
    X["pick_pct_std"] = pd.to_numeric(df["pick_pct_std"], errors="coerce").fillna(0.0).values
    X["def_prod_z"] = pd.to_numeric(df["def_prod_z"], errors="coerce").fillna(0.0).values
    return X


def position_floors(beta, cols):
    b = dict(zip(cols, beta))
    inter = b.get("intercept", 0.0)
    return {"DB": inter, "DL": inter + b.get("pos_DL", 0.0), "LB": inter + b.get("pos_LB", 0.0)}


def run(ret, target, grid, reps, seed):
    Xdf = design(ret); cols = list(Xdf.columns)
    Xv = Xdf.to_numpy(float); yv = ret[target].astype(float).to_numpy()
    players = ret["player_id"].to_numpy()
    cnt = ret.groupby("pos_group").size()
    print(f"  target: {target} | defensive retained seasons: {len(ret)} | "
          f"players: {pd.unique(players).size}")
    for p in DEF_POS:
        print(f"    {p}: {int(cnt.get(p,0))} seasons")

    point = {q: quantile_fit(Xv, yv, q) for q in grid}
    boot = {q: [] for q in grid}
    if reps:
        rng = np.random.default_rng(seed); uniq = pd.unique(players)
        idx = {pl: np.where(players == pl)[0] for pl in uniq}
        t0 = time.time()
        for r in range(reps):
            draw = rng.choice(uniq, size=uniq.size, replace=True)
            rows = np.concatenate([idx[pl] for pl in draw])
            Xb, yb = Xv[rows], yv[rows]
            for q in grid:
                try:
                    bq = quantile_fit(Xb, yb, q)
                    if np.all(np.isfinite(bq)): boot[q].append(bq)
                except Exception: pass
            if (r+1) % 50 == 0:
                print(f"    bootstrap {r+1}/{reps} ({time.time()-t0:.0f}s)")

    coef_rows, floor_rows = [], []
    print("\n  Coefficient paths (value floor):")
    print(f"    {'q':>5}{'pick_pct_std':>14}{'def_prod_z':>13}")
    for q in grid:
        bmat = np.vstack(boot[q]) if boot[q] else None
        for j, name in enumerate(cols):
            est = float(point[q][j])
            if bmat is not None:
                lo, hi = np.percentile(bmat[:, j], [2.5, 97.5]); se = float(np.std(bmat[:, j], ddof=1))
            else:
                lo = hi = se = np.nan
            coef_rows.append({"q": q, "coefficient": name, "estimate": est,
                              "ci_lo": lo, "ci_hi": hi, "boot_se": se})
        fp = position_floors(point[q], cols)
        for p in DEF_POS:
            floor_rows.append({"q": q, "pos_group": p, "floor": fp[p], "n": int(cnt.get(p, 0))})
        bd = dict(zip(cols, point[q]))
        print(f"    {q:>5}{bd['pick_pct_std']:>14.4f}{bd['def_prod_z']:>13.4f}")

    print("\n  Canonical position floors by quantile (cap share):")
    fpv = pd.DataFrame(floor_rows).pivot(index="q", columns="pos_group", values="floor")
    print(fpv.round(4).to_string())

    return pd.DataFrame(coef_rows), pd.DataFrame(floor_rows)


def load_and_merge(panel, py, defprod, target):
    panel = panel[panel.player_id != 0].copy()
    panel = panel[panel["pos_group"].isin(DEF_POS)].copy()
    if "exited" in panel.columns:
        panel = panel[panel["exited"] == 0].copy()
    # covariates from person-year
    cov = ["player_id", "season", "conf_group", "pick_pct_std"]
    cov = [c for c in cov if c in py.columns]
    panel = panel.merge(py[cov].drop_duplicates(["player_id", "season"]),
                        on=["player_id", "season"], how="left")
    # defensive production on gsis_id + season
    key = "gsis_id" if "gsis_id" in defprod.columns else "player_id"
    dp = defprod.rename(columns={key: "gsis_id"})[["gsis_id", "season", "def_prod_z"]]
    panel = panel.merge(dp, on=["gsis_id", "season"], how="left")
    panel["def_prod_z"] = panel["def_prod_z"].fillna(0.0)
    return panel.dropna(subset=[target, "pick_pct_std"])


def synthetic(seed=0):
    rng = np.random.default_rng(seed); rows = []; pid = 0
    base = {"DB": 0.020, "DL": 0.028, "LB": 0.024}
    for pos in DEF_POS:
        for _ in range(500):
            pid += 1; pick = rng.normal(0, 1); prod = -0.3*pick + rng.normal(0, 1)
            for t in range(1, rng.integers(3, 9)):
                floor = max(base[pos] - 0.010*pick + 0.012*prod, 0.004)
                s = max(floor * rng.uniform(0.4, 1.4), 0.003)
                rows.append({"player_id": f"P{pid}", "gsis_id": f"P{pid}", "pos_group": pos,
                             "season": 2010+t, "exited": 0, "cap_share": s,
                             "conf_group": "ACC", "pick_pct_std": pick, "def_prod_z": prod})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel"); ap.add_argument("--person-year"); ap.add_argument("--def-prod")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--target", default="cap_share", choices=["cap_share", "apy_share", "gtd_share"])
    ap.add_argument("--quantiles", default=",".join(str(q) for q in DEFAULT_GRID))
    ap.add_argument("--bootstrap-reps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="Data/Processed")
    a = ap.parse_args()
    grid = [float(x) for x in a.quantiles.split(",")]

    if a.synthetic:
        print("="*60); print("SYNTHETIC SELF-TEST (defensive value floor)"); print("="*60)
        ret = synthetic()
        coef, floors = run(ret, "cap_share", grid, reps=60, seed=a.seed)
        pk = coef[coef.coefficient == "pick_pct_std"]; pr = coef[coef.coefficient == "def_prod_z"]
        ok = (pk.estimate < 0).all() and (pr.estimate > 0).all()
        print(f"\n  VALIDATION: pick coef<0 and production coef>0 at every q: {'OK' if ok else 'CHECK'}")
        return

    if not (a.panel and a.person_year and a.def_prod):
        sys.exit("Provide --panel, --person-year, and --def-prod, or use --synthetic.")
    print("="*60); print("DEFENSIVE VALUE FLOOR (quantile process)"); print("="*60)
    panel = pd.read_csv(a.panel); py = pd.read_csv(a.person_year, low_memory=False)
    defprod = pd.read_csv(a.def_prod)
    ret = load_and_merge(panel, py, defprod, a.target)
    coef, floors = run(ret, a.target, grid, a.bootstrap_reps, a.seed)
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    coef.to_csv(outdir / f"defensive_value_coefficients_{a.target}.csv", index=False)
    floors.to_csv(outdir / f"defensive_value_floors_{a.target}.csv", index=False)
    print(f"\n  Saved coefficient path and position floors to {outdir}/")


if __name__ == "__main__":
    main()
