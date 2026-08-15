"""
estimate_defensive_benchmark.py
==============================
The defensive analog of the offensive prediction benchmark. On defensive players
(DB, DL, LB), the interpretable discrete-time logit for career exit is benchmarked
against a GAM and two tree ensembles, out of sample on held-out cohorts, with the
draft-pick percentile and the defensive production score as features. This brings
the defensive side to the same level as the offensive benchmark.

Two feature sets:
  core : baseline season-in-career dummies, position, conference, pick percentile.
  prod : core plus the standardized defensive production score.
Comparing them shows whether on-field defensive production adds predictive power
beyond draft position, the prediction-side version of the production control.

Models get the same information. Logit and GAM use the dummy baseline plus the
covariates (GAM splines the continuous ones to test linearity); the trees use
career-time as an ordinal plus integer-coded position and conference. Split is by
draft cohort (train early, test late) so a player's seasons never straddle the
split. Reports AUC, average precision, Brier on the forward holdout, grouped-CV
AUC, time-dependent AUC by season-in-career, and RF variable importance.

USAGE:
  python3 estimate_defensive_benchmark.py --synthetic
  python3 estimate_defensive_benchmark.py \
      --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
      --def-prod Data/Processed/defensive_production.csv --features prod
OPTIONS:
  --features core|prod   prod adds the defensive production score.
  --test-from 2015       cohorts >= this go to the forward-holdout test set.
OUTPUTS (to --outdir):
  defensive_benchmark_auc_{features}.csv
  defensive_benchmark_auc_by_time_{features}.csv
  defensive_benchmark_importance_{features}.csv
"""

import argparse, sys, warnings
import numpy as np
import pandas as pd
from pathlib import Path
warnings.filterwarnings("ignore", message=".*penalty.*")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import SplineTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance

DEF_POS = ["DB", "DL", "LB"]
U_COLS = [f"u{i:02d}" for i in range(1, 16)]
POS_COLS = ["pos_DL", "pos_LB"]                 # DB reference
CONF_COLS = ["conf_Big_12", "conf_Big_East", "conf_Big_Ten", "conf_Other_G5", "conf_Pac", "conf_SEC"]


def _to_numeric(frame):
    out = pd.DataFrame(index=frame.index)
    for c in frame.columns:
        s = frame[c]
        if s.dtype == bool:
            out[c] = s.astype(int)
        elif s.dtype == object or str(s.dtype).startswith("string") or str(s.dtype) == "str":
            ss = s.astype(str).str.strip().str.lower()
            m = ss.map({"true": 1.0, "false": 0.0})
            out[c] = m.fillna(pd.to_numeric(ss.where(m.isna()), errors="coerce"))
        else:
            out[c] = pd.to_numeric(s, errors="coerce")
    return out.astype(float)


def linear_design(df, cont):
    have_pos = [c for c in POS_COLS if c in df]
    have_conf = [c for c in CONF_COLS if c in df]
    cols = [c for c in U_COLS if c in df] + have_pos + have_conf + cont
    return _to_numeric(df[cols]), cols


def tree_design(df, cont, max_time=15):
    out = pd.DataFrame(index=df.index)
    out["t_cap"] = np.minimum(df["t"].astype(int), max_time)
    out["pos_code"] = df["pos_group"].astype("category").cat.codes
    out["conf_code"] = df["conf_group"].astype("category").cat.codes
    for c in cont:
        out[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(float).values
    return out, list(out.columns)


def gam_pipe(cols, spline_cols):
    spline_cols = [c for c in spline_cols if c in cols]
    passthrough = [c for c in cols if c not in spline_cols]
    ct = ColumnTransformer([("spl", SplineTransformer(degree=3, n_knots=5, include_bias=False), spline_cols),
                            ("lin", "passthrough", passthrough)])
    return Pipeline([("x", ct), ("clf", LogisticRegression(C=1.0, max_iter=5000))])


def add_lag_features(py):
    """Build LAGGED production (prior season) plus an explicit missing indicator.
    Using season t-1 production to predict exit at t removes the same-season
    simultaneity; the missing flag separates 'no prior-season data' (rookies, or a
    prior season with no recorded stats) from a genuine low value, so the zero-fill
    no longer secretly encodes 'about to be cut'."""
    if "has_prod" not in py.columns:
        py["has_prod"] = py["def_prod_z"].notna().astype(int)
    py["def_prod_z"] = py["def_prod_z"].fillna(0.0)
    py = py.sort_values(["player_id", "season"])
    lag_prod = py.groupby("player_id")["def_prod_z"].shift(1)
    lag_has = py.groupby("player_id")["has_prod"].shift(1)
    py["def_prod_lag_missing"] = ((lag_prod.isna()) | (lag_has != 1)).astype(float)
    py["def_prod_lag"] = np.where(py["def_prod_lag_missing"] == 1, 0.0, lag_prod).astype(float)
    return py


def fit_predict(name, train, test, cont, spline_cols, seed):
    if name in ("logit", "gam"):
        Xtr, cols = linear_design(train, cont); Xte, _ = linear_design(test, cont)
        if name == "logit":
            m = LogisticRegression(C=np.inf, max_iter=5000)
            m.fit(Xtr.values, train["y"].values); return m.predict_proba(Xte.values)[:, 1]
        m = gam_pipe(cols, spline_cols); m.fit(Xtr, train["y"].values)
        return m.predict_proba(Xte)[:, 1]
    Xtr, _ = tree_design(train, cont); Xte, _ = tree_design(test, cont)
    if name == "rf":
        m = RandomForestClassifier(n_estimators=400, min_samples_leaf=20, n_jobs=-1, random_state=seed)
    else:
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=seed)
    m.fit(Xtr.values, train["y"].values); return m.predict_proba(Xte.values)[:, 1]


def metrics(y, p):
    return {"auc": roc_auc_score(y, p), "avg_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p)}


def run(df, features, test_from, folds, seed):
    if features == "prod":
        cont = ["pick_pct_std", "def_prod_lag", "def_prod_lag_missing"]
        spline_cols = ["pick_pct_std", "def_prod_lag"]     # not the binary flag
    else:
        cont = ["pick_pct_std"]; spline_cols = ["pick_pct_std"]
    models = ["logit", "gam", "rf", "gbm"]
    print(f"  features: {features} | defensive rows: {len(df)} | "
          f"players: {df.player_id.nunique()} | exit rate: {df.y.mean():.3f}")

    train = df[df.cohort_year < test_from]; test = df[df.cohort_year >= test_from].copy()
    print(f"  holdout: train {len(train)} / test {len(test)}")
    rows, preds = [], {}
    for m in models:
        p = fit_predict(m, train, test, cont, spline_cols, seed); preds[m] = p
        mt = metrics(test["y"].values, p); mt.update({"model": m, "evaluation": "forward_holdout"})
        rows.append(mt)
        print(f"    {m:<6} AUC={mt['auc']:.4f} AP={mt['avg_precision']:.4f} Brier={mt['brier']:.4f}")

    print(f"\n  Grouped {folds}-fold CV AUC:")
    gkf = GroupKFold(n_splits=folds); g = df["cohort_year"].values
    for m in models:
        aucs = []
        for tr, te in gkf.split(df, df["y"].values, g):
            a, b = df.iloc[tr], df.iloc[te]
            aucs.append(roc_auc_score(b["y"].values, fit_predict(m, a, b, cont, spline_cols, seed)))
        aucs = np.array(aucs)
        rows.append({"model": m, "evaluation": f"cv_{folds}fold", "auc": aucs.mean(),
                     "auc_sd": aucs.std(ddof=1), "avg_precision": np.nan, "brier": np.nan})
        print(f"    {m:<6} AUC={aucs.mean():.4f} +/- {aucs.std(ddof=1):.4f}")

    print("\n  Time-dependent AUC (forward holdout):")
    tcol = test["t"].astype(int).values; yv = test["y"].values; time_rows = []
    for t in range(1, 13):
        mask = tcol == t
        if mask.sum() < 30 or yv[mask].sum() in (0, mask.sum()): continue
        for m in models:
            time_rows.append({"t": t, "model": m, "n_at_risk": int(mask.sum()),
                              "n_exit": int(yv[mask].sum()), "auc": roc_auc_score(yv[mask], preds[m][mask])})
        line = "  ".join(f"{m}:{roc_auc_score(yv[mask], preds[m][mask]):.3f}" for m in models)
        print(f"    t={t:<2} n={int(mask.sum()):<5} {line}")

    Xtr, cols = tree_design(train, cont); Xte, _ = tree_design(test, cont)
    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=20, n_jobs=-1, random_state=seed)
    rf.fit(Xtr.values, train["y"].values)
    perm = permutation_importance(rf, Xte.values, test["y"].values, scoring="roc_auc",
                                  n_repeats=10, random_state=seed, n_jobs=-1)
    imp = pd.DataFrame({"feature": cols, "impurity": rf.feature_importances_,
                        "perm_auc_drop": perm.importances_mean}).sort_values("perm_auc_drop", ascending=False)
    print("\n  RF importance:")
    for _, r in imp.iterrows():
        print(f"    {r['feature']:<13} perm_AUC_drop={r['perm_auc_drop']:+.4f}")
    return pd.DataFrame(rows), pd.DataFrame(time_rows), imp


def load_merge(py, defprod):
    py = py[py.player_id != 0].copy()
    py = py[py["pos_group"].isin(DEF_POS)].copy()
    key = "gsis_id" if "gsis_id" in defprod.columns else "player_id"
    dp = defprod.rename(columns={key: "gsis_id"})[["gsis_id", "season", "def_prod_z"]]
    py = py.merge(dp, on=["gsis_id", "season"], how="left")
    py["has_prod"] = py["def_prod_z"].notna().astype(int)
    py = add_lag_features(py)
    return py


def synthetic(seed=0):
    rng = np.random.default_rng(seed); rows = []; pid = 0
    for cohort in range(2000, 2021):
        for _ in range(150):
            pid += 1; pos = rng.choice(DEF_POS); pick = rng.normal(0, 1)
            quality = -0.5*pick + rng.normal(0, 1)          # persistent, tracks pick
            for t in range(1, 16):
                prod = quality + rng.normal(0, 0.6)          # season production ~ quality
                # exit depends on pick and persistent quality (not this season's prod),
                # so LAGGED production is a smooth, legitimate predictor
                lp = -2.0 + 0.7*pick - 0.5*quality + 0.12*t
                exit = rng.random() < 1/(1+np.exp(-lp))
                row = {"cohort_year": cohort, "player_id": pid, "gsis_id": f"G{pid}",
                       "season": cohort+t, "t": t, "y": int(exit), "pos_group": pos,
                       "conf_group": "ACC", "pick_pct_std": pick, "def_prod_z": prod}
                for k in range(15): row[f"u{k+1:02d}"] = 1 if (min(t,15)-1)==k else 0
                for pc in POS_COLS: row[pc] = 1.0 if pc == f"pos_{pos}" else 0.0
                for cc in CONF_COLS: row[cc] = 0.0
                rows.append(row)
                if exit: break
    return add_lag_features(pd.DataFrame(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year"); ap.add_argument("--def-prod")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--features", default="prod", choices=["core", "prod"])
    ap.add_argument("--test-from", type=int, default=2015)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="Data/Processed")
    a = ap.parse_args()
    if a.synthetic:
        print("="*60); print("SYNTHETIC SELF-TEST (defensive benchmark)"); print("="*60)
        df = synthetic(); auc, tm, imp = run(df, "prod", 2015, 5, a.seed)
        ho = auc[auc.evaluation == "forward_holdout"].set_index("model")["auc"]
        ok = ho["logit"] > 0.6 and (ho[["gam", "rf", "gbm"]].max() - ho["logit"]) < 0.04
        print(f"\n  VALIDATION: logit clears 0.6 and flexible models within 0.04: {'OK' if ok else 'CHECK'}")
        return
    if not (a.person_year and a.def_prod):
        sys.exit("Provide --person-year and --def-prod, or use --synthetic.")
    print("="*60); print("DEFENSIVE PREDICTION BENCHMARK"); print("="*60)
    py = pd.read_csv(a.person_year, low_memory=False); dp = pd.read_csv(a.def_prod)
    df = load_merge(py, dp)
    auc, tm, imp = run(df, a.features, a.test_from, a.folds, a.seed)
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    auc.to_csv(outdir / f"defensive_benchmark_auc_{a.features}.csv", index=False)
    tm.to_csv(outdir / f"defensive_benchmark_auc_by_time_{a.features}.csv", index=False)
    imp.to_csv(outdir / f"defensive_benchmark_importance_{a.features}.csv", index=False)
    print(f"\n  Saved benchmark tables to {outdir}/")


if __name__ == "__main__":
    main()
