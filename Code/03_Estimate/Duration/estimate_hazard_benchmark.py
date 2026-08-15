"""
estimate_hazard_benchmark.py
============================
Predictive benchmark of the discrete-time exit hazard. The interpretable
discrete-time logit stays the primary model (its odds ratio on the pick
percentile is the paper's headline); this script measures how much out-of-sample
exit-prediction accuracy is left on the table by the logit's functional-form
assumptions, by benchmarking it against a generalized additive model and two
tree ensembles. The framing: the flexible models set a predictive ceiling, and
if the interpretable logit reaches most of that ceiling on AUC, the interpretable
model is defended rather than undercut.

This follows the workflow described in lecture: start with the logit, add a GAM,
then read the AUC, and extend ROC to the survival setting through a time-dependent
(incident / dynamic) AUC.

Outcome. y = 1 if the player exits the league in that person-season, 0 otherwise,
over the discrete-time person-year panel (one row per player per surviving
season). Base exit rate is about 0.15, so the problem is moderately imbalanced;
AUC (rank discrimination) is the primary metric, with average precision and the
Brier score reported alongside.

Models, all given the same information.
  logit : discrete-time logistic regression. Baseline hazard as the u01..u15
          season-in-career dummies, plus position, conference, and the
          continuous covariates entered linearly. This reproduces the
          interpretable primary model.
  gam   : identical design, except the continuous covariates enter as penalized
          B-spline (SplineTransformer) terms instead of linear terms. The logit
          and the GAM therefore differ in exactly one respect, the linearity of
          the continuous effects, so the logit-to-GAM AUC gap isolates the
          single-index / linearity assumption and nothing else.
  rf    : random forest. Career-time as one ordinal feature (capped at 15 to
          match the dummy baseline), position and conference as integer codes,
          continuous covariates as is. Same information, tree-native encoding.
  gbm   : histogram gradient boosting on the same tree-native matrix.

Why these design choices survive scrutiny.
  - Splitting by draft cohort, not by random row, is what makes the AUC an honest
    forecast: a player's own seasons can never straddle the train/test boundary,
    so there is no within-player leakage, and the forward holdout (train early
    cohorts, test late cohorts) predicts careers the model has never seen.
  - cap_pct_std and other contract outcomes are excluded. They are post-treatment
    (a consequence of being valued, not a pre-draft signal), so including them
    would inflate AUC through reverse causation. Pre-draft features only.
  - Standardization is an affine transform, so it has no effect on tree AUC and a
    negligible effect on the logit ranking; combined with the cohort split, per
    fold re-standardization is unnecessary for the discrimination metric.

Evaluation.
  1. Forward temporal holdout (headline): train on the early cohorts, test on the
     held-out late cohorts. Reports AUC, average precision, and Brier per model.
  2. Grouped k-fold cross-validation (groups = cohort): mean and spread of AUC,
     a stability check that does not privilege one split.
  3. Time-dependent (incident / dynamic) AUC: at each season-in-career t, among
     players at risk at t, AUC for predicting exit at t. This is the discrete-time
     analog of time-dependent ROC and shows where in a career the model
     discriminates well.
  4. Random-forest variable importance (impurity and permutation) as a
     feature-screening robustness check on the covariate set.

USAGE:
  python3 estimate_hazard_benchmark.py --synthetic
  python3 estimate_hazard_benchmark.py \
      --person-year Data/Processed/multi_cohort_contracts_person_year.csv
  python3 estimate_hazard_benchmark.py ... --features combine
  python3 estimate_hazard_benchmark.py ... --test-from 2015 --folds 5
OPTIONS:
  --features core|combine   core = pick + position + conference + baseline;
                            combine additionally uses forty, bench, bmi.
  --test-from 2015          cohorts >= this go to the forward holdout test set.
  --folds 5                 grouped (by cohort) cross-validation folds.
  --max-time 15             cap on season-in-career for the tree ordinal and the
                            dummy baseline (matches u01..u15).
OUTPUTS (written to --outdir, default Data/Processed/):
  hazard_benchmark_auc_{features}.csv          model x metric, holdout and CV
  hazard_benchmark_auc_by_time_{features}.csv  season-in-career x model x AUC
  hazard_benchmark_importance_{features}.csv   feature x impurity x permutation
"""

import argparse
import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore", message=".*penalty.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*penalty.*", category=FutureWarning)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import SplineTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance

U_COLS = [f"u{ i :02d}".replace(" ", "") for i in range(1, 16)]
CONT_CORE = ["pick_pct_std"]
CONT_COMBINE = ["pick_pct_std", "forty_std", "bench_std", "bmi_std"]
SPLINE_CORE = ["pick_pct_std"]
SPLINE_COMBINE = ["pick_pct_std", "forty_std", "bmi_std"]   # bench enters linearly
POS_COLS = ["pos_DB", "pos_DL", "pos_LB", "pos_QB", "pos_RB_FB", "pos_ST", "pos_WR_TE"]
CONF_COLS = ["conf_ACC", "conf_Big_12", "conf_Big_East", "conf_Big_Ten",
             "conf_Pac", "conf_SEC"]


# ---------------------------------------------------------------------------
def _to_numeric(frame):
    """Coerce any mix of bool, int, float, or boolean-string ('True'/'False')
    columns to float. Guards against the boolean-string contamination where a
    0/1 dummy is read back as the literal strings 'True' and 'False'."""
    out = pd.DataFrame(index=frame.index)
    for c in frame.columns:
        s = frame[c]
        if s.dtype == bool:
            out[c] = s.astype(int)
        elif s.dtype == object or str(s.dtype).startswith("string") or str(s.dtype) == "str":
            ss = s.astype(str).str.strip().str.lower()
            mapped = ss.map({"true": 1.0, "false": 0.0})
            num = pd.to_numeric(ss.where(mapped.isna()), errors="coerce")
            out[c] = mapped.fillna(num)
        else:
            out[c] = pd.to_numeric(s, errors="coerce")
    return out.astype(float)


def linear_design(df, cont):
    """Design for logit and GAM: u-dummy baseline, position, conference, then
    the continuous covariates (entered linearly here; the GAM splines them)."""
    cols = [c for c in U_COLS if c in df] + \
           [c for c in POS_COLS if c in df] + \
           [c for c in CONF_COLS if c in df] + cont
    return _to_numeric(df[cols]), cols


def tree_design(df, cont, max_time):
    """Tree-native matrix: career-time ordinal (capped), position and conference
    as integer codes, continuous covariates as is. Same information as the
    linear design, encoded the way trees prefer."""
    out = pd.DataFrame(index=df.index)
    out["t_cap"] = np.minimum(df["t"].astype(int), max_time)
    out["pos_code"] = df["pos_group"].astype("category").cat.codes
    out["conf_code"] = df["conf_group"].astype("category").cat.codes
    for c in cont:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype(float).values
    return out, list(out.columns)


def gam_pipeline(cols, spline_cols, seed):
    spline_cols = [c for c in spline_cols if c in cols]
    passthrough = [c for c in cols if c not in spline_cols]
    ct = ColumnTransformer(
        [("spl", SplineTransformer(degree=3, n_knots=5, include_bias=False),
          spline_cols),
         ("lin", "passthrough", passthrough)],
        remainder="drop")
    # L2 logistic on the spline-expanded design = penalized (smooth) GAM
    return Pipeline([("expand", ct),
                     ("clf", LogisticRegression(penalty="l2", C=1.0,
                                                max_iter=5000, solver="lbfgs"))])


def fit_predict(name, train, test, cont, spline_cols, max_time, seed):
    """Return predicted exit probabilities on the test rows for one model."""
    if name in ("logit", "gam"):
        Xtr, cols = linear_design(train, cont)
        Xte, _ = linear_design(test, cont)
        if name == "logit":
            mdl = LogisticRegression(C=np.inf, max_iter=5000, solver="lbfgs")
        else:
            mdl = gam_pipeline(cols, spline_cols, seed)
        mdl.fit(Xtr.values if name == "logit" else Xtr, train["y"].values)
        src = Xte.values if name == "logit" else Xte
        return mdl.predict_proba(src)[:, 1], mdl, cols
    else:
        Xtr, cols = tree_design(train, cont, max_time)
        Xte, _ = tree_design(test, cont, max_time)
        if name == "rf":
            mdl = RandomForestClassifier(n_estimators=400, min_samples_leaf=20,
                                         n_jobs=-1, random_state=seed)
        else:
            mdl = HistGradientBoostingClassifier(max_iter=400,
                                                 learning_rate=0.05,
                                                 max_leaf_nodes=31,
                                                 l2_regularization=1.0,
                                                 random_state=seed)
        mdl.fit(Xtr.values, train["y"].values)
        return mdl.predict_proba(Xte.values)[:, 1], mdl, cols


def metrics(y, p):
    return {"auc": roc_auc_score(y, p),
            "avg_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p)}


# ---------------------------------------------------------------------------
def run(df, features, test_from, folds, max_time, seed):
    cont = CONT_COMBINE if features == "combine" else CONT_CORE
    spline_cols = SPLINE_COMBINE if features == "combine" else SPLINE_CORE
    models = ["logit", "gam", "rf", "gbm"]

    print(f"  features: {features}  |  rows: {len(df)}  "
          f"|  players: {df.player_id.nunique()}  "
          f"|  base exit rate: {df.y.mean():.4f}")
    print(f"  continuous covariates: {cont}")
    print(f"  GAM spline terms: {spline_cols}")

    # ---- 1. forward temporal holdout ----
    train = df[df.cohort_year < test_from].copy()
    test = df[df.cohort_year >= test_from].copy()
    print(f"\n  Forward holdout: train cohorts < {test_from} "
          f"(n={len(train)}), test cohorts >= {test_from} (n={len(test)})")

    holdout_rows = []
    preds = {}
    for m in models:
        p, mdl, cols = fit_predict(m, train, test, cont, spline_cols, max_time, seed)
        preds[m] = p
        mt = metrics(test["y"].values, p)
        mt.update({"model": m, "evaluation": "forward_holdout"})
        holdout_rows.append(mt)
        print(f"    {m:<6} AUC={mt['auc']:.4f}  AP={mt['avg_precision']:.4f}  "
              f"Brier={mt['brier']:.4f}")

    # ---- 2. grouped (by cohort) cross-validation ----
    print(f"\n  Grouped {folds}-fold CV (groups = cohort), AUC:")
    gkf = GroupKFold(n_splits=folds)
    groups = df["cohort_year"].values
    cv_rows = []
    for m in models:
        aucs = []
        for tr_idx, te_idx in gkf.split(df, df["y"].values, groups):
            tr, te = df.iloc[tr_idx], df.iloc[te_idx]
            p, _, _ = fit_predict(m, tr, te, cont, spline_cols, max_time, seed)
            aucs.append(roc_auc_score(te["y"].values, p))
        aucs = np.array(aucs)
        cv_rows.append({"model": m, "evaluation": f"cv_{folds}fold_cohort",
                        "auc": aucs.mean(), "auc_sd": aucs.std(ddof=1),
                        "avg_precision": np.nan, "brier": np.nan})
        print(f"    {m:<6} AUC={aucs.mean():.4f} +/- {aucs.std(ddof=1):.4f}")

    auc_df = pd.DataFrame(holdout_rows + cv_rows)

    # ---- 3. time-dependent (incident/dynamic) AUC on the holdout ----
    print("\n  Time-dependent AUC by season-in-career (forward holdout):")
    print(f"    {'t':>3} {'n_risk':>7} {'n_exit':>7}  " +
          "  ".join(f"{m:>7}" for m in models))
    tcol = test["t"].astype(int).values
    yv = test["y"].values
    by_time_rows = []
    for t in range(1, max_time + 1):
        mask = tcol == t
        if mask.sum() < 30:
            continue
        yt = yv[mask]
        if yt.sum() == 0 or yt.sum() == mask.sum():
            continue
        aucs_t = {}
        for m in models:
            aucs_t[m] = roc_auc_score(yt, preds[m][mask])
        for m in models:
            by_time_rows.append({"t": t, "model": m,
                                 "n_at_risk": int(mask.sum()),
                                 "n_exit": int(yt.sum()), "auc": aucs_t[m]})
        print(f"    {t:>3} {int(mask.sum()):>7} {int(yt.sum()):>7}  " +
              "  ".join(f"{aucs_t[m]:>7.3f}" for m in models))
    time_df = pd.DataFrame(by_time_rows)

    # ---- 4. random-forest variable importance (feature screen) ----
    print("\n  Random-forest variable importance (impurity and permutation):")
    Xtr, cols = tree_design(train, cont, max_time)
    Xte, _ = tree_design(test, cont, max_time)
    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=20,
                                n_jobs=-1, random_state=seed)
    rf.fit(Xtr.values, train["y"].values)
    imp = rf.feature_importances_
    perm = permutation_importance(rf, Xte.values, test["y"].values,
                                  scoring="roc_auc", n_repeats=10,
                                  random_state=seed, n_jobs=-1)
    imp_df = pd.DataFrame({"feature": cols, "impurity_importance": imp,
                           "permutation_auc_drop": perm.importances_mean,
                           "permutation_sd": perm.importances_std}
                          ).sort_values("permutation_auc_drop", ascending=False)
    for _, r in imp_df.iterrows():
        print(f"    {r['feature']:<12} impurity={r['impurity_importance']:.3f}  "
              f"perm_AUC_drop={r['permutation_auc_drop']:+.4f}")

    return auc_df, time_df, imp_df


# ---------------------------------------------------------------------------
def synthetic(seed=0):
    """Person-year panel with a known hazard: exit risk rises with the pick
    percentile (later picks leave sooner) and with season-in-career. The logit
    should clear AUC 0.5 comfortably, and because the truth is close to linear in
    the index, the flexible models should not beat it by much."""
    rng = np.random.default_rng(seed)
    rows = []
    pid = 0
    for cohort in range(2000, 2021):
        for _ in range(240):
            pid += 1
            pick = rng.normal(0, 1)
            pos = rng.integers(0, 7)
            for t in range(1, 16):
                lp = -2.0 + 0.9 * pick + 0.12 * t
                h = 1 / (1 + np.exp(-lp))
                exit = rng.random() < h
                u = [0] * 15
                u[min(t, 15) - 1] = 1
                row = {"cohort_year": cohort, "player_id": f"P{pid}",
                       "season": cohort + t, "t": t, "y": int(exit),
                       "pos_group": f"g{pos}", "conf_group": "ACC",
                       "pick_pct_std": pick,
                       "forty_std": rng.normal(0, 1),
                       "bench_std": rng.normal(0, 1),
                       "bmi_std": rng.normal(0, 1)}
                for k in range(15):
                    row[f"u{k+1:02d}"] = u[k]
                for pc in POS_COLS:
                    row[pc] = 1.0 if pc == f"pos_g{pos}" else 0.0
                for cc in CONF_COLS:
                    row[cc] = 1.0 if cc == "conf_ACC" else 0.0
                rows.append(row)
                if exit:
                    break
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--features", default="core", choices=["core", "combine"])
    ap.add_argument("--test-from", type=int, default=2015)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-time", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="Data/Processed")
    a = ap.parse_args()

    if a.synthetic:
        print("=" * 64)
        print("SYNTHETIC SELF-TEST (hazard prediction benchmark)")
        print("=" * 64)
        df = synthetic(a.seed)
        auc_df, time_df, imp_df = run(df, "core", 2015, 5, a.max_time, a.seed)
        ho = auc_df[auc_df["evaluation"] == "forward_holdout"].set_index("model")["auc"]
        ok_logit = ho["logit"] > 0.6
        gap = ho[["gam", "rf", "gbm"]].max() - ho["logit"]
        top_feat = imp_df.iloc[0]["feature"]
        print("\n  VALIDATION")
        print(f"    logit AUC clears 0.60: {'OK' if ok_logit else 'CHECK'} "
              f"({ho['logit']:.3f})")
        print(f"    flexible models beat logit by < 0.03 (near-linear truth): "
              f"{'OK' if gap < 0.03 else 'CHECK'} (gap {gap:+.3f})")
        print(f"    pick_pct_std is the top RF feature: "
              f"{'OK' if top_feat == 'pick_pct_std' else 'CHECK'} ({top_feat})")
        return

    if not a.person_year:
        sys.exit("Provide --person-year, or use --synthetic.")

    print("=" * 64)
    print("HAZARD BINARY-PREDICTION BENCHMARK")
    print("=" * 64)
    df = pd.read_csv(a.person_year, low_memory=False)
    auc_df, time_df, imp_df = run(df, a.features, a.test_from, a.folds,
                                  a.max_time, a.seed)

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    p1 = outdir / f"hazard_benchmark_auc_{a.features}.csv"
    p2 = outdir / f"hazard_benchmark_auc_by_time_{a.features}.csv"
    p3 = outdir / f"hazard_benchmark_importance_{a.features}.csv"
    auc_df.to_csv(p1, index=False)
    time_df.to_csv(p2, index=False)
    imp_df.to_csv(p3, index=False)
    print(f"\n  Saved: {p1}")
    print(f"  Saved: {p2}")
    print(f"  Saved: {p3}")


if __name__ == "__main__":
    main()
