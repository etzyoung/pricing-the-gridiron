"""
estimate_calibration.py
=======================
Do the predicted exit probabilities mean what they say? AUC measures ranking
(discrimination); this script measures calibration: when the model says a player
has a 30 percent chance of exiting, do about 30 percent of such players actually
exit? Calibration is the business-relevant question, because a front office acts
on the probability itself, not on a ranking.

Reuses the two hazard models from the prediction benchmark (the interpretable
logit and the gradient booster), scores them out of sample on held-out cohorts,
and compares how well their probabilities are calibrated, overall and by position
group. No new modeling; only scoring and plotting.

Design notes.
  - Out of sample: train on cohorts before --test-from, evaluate on the rest, so
    calibration is measured on players the model never saw.
  - Position groups, not single positions: cells like QB-by-year are too thin to
    calibrate, so positions are pooled into premium (QB, WR-TE, OL, DL) and
    non-premium (DB, LB, RB-FB, ST), plus an overall panel.
  - Bins are quantile-based (equal count) so each point rests on a similar number
    of players; thin groups get fewer bins automatically.
  - Reported per model and group: the reliability curve, the Brier score (mean
    squared error of the probability, lower is better), and the expected
    calibration error (ECE, the average gap between predicted and actual).

USAGE:
  python3 estimate_calibration.py --synthetic
  python3 estimate_calibration.py \
      --person-year Data/Processed/multi_cohort_contracts_person_year.csv
OUTPUTS (to --outdir):
  calibration_by_group.csv     tidy reliability points (group, model, bin)
  calibration_scores.csv       Brier and ECE by group and model
  fig_calibration.pdf          reliability diagram (overall + two tiers)
  fig_brier.pdf                Brier score bars by group and model
"""

import argparse
import sys
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

U_COLS = [f"u{i:02d}" for i in range(1, 16)]
POS_COLS = ["pos_DB", "pos_DL", "pos_LB", "pos_QB", "pos_RB_FB", "pos_ST", "pos_WR_TE"]
CONF_COLS = ["conf_ACC", "conf_Big_12", "conf_Big_East", "conf_Big_Ten", "conf_Pac", "conf_SEC"]
PREMIUM = {"QB", "WR_TE", "OL", "DL"}
ACCENT = "#C04000"; BLUE = "#1f77b4"; GREY = "#555555"


def _to_numeric(frame):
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


def linear_design(df):
    cols = [c for c in U_COLS if c in df] + [c for c in POS_COLS if c in df] + \
           [c for c in CONF_COLS if c in df] + ["pick_pct_std"]
    return _to_numeric(df[cols])


def tree_design(df, max_time=15):
    out = pd.DataFrame(index=df.index)
    out["t_cap"] = np.minimum(df["t"].astype(int), max_time)
    out["pos_code"] = df["pos_group"].astype("category").cat.codes
    out["conf_code"] = df["conf_group"].astype("category").cat.codes
    out["pick_pct_std"] = pd.to_numeric(df["pick_pct_std"], errors="coerce").astype(float).values
    return out


def fit_and_score(train, test, seed=0):
    """Return out-of-sample exit probabilities for logit and GBM on the test rows."""
    Xtr_l, Xte_l = linear_design(train), linear_design(test)
    logit = LogisticRegression(C=np.inf, max_iter=5000, solver="lbfgs")
    logit.fit(Xtr_l.values, train["y"].values)
    p_logit = logit.predict_proba(Xte_l.values)[:, 1]

    Xtr_t, Xte_t = tree_design(train), tree_design(test)
    gbm = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                         max_leaf_nodes=31, l2_regularization=1.0,
                                         random_state=seed)
    gbm.fit(Xtr_t.values, train["y"].values)
    p_gbm = gbm.predict_proba(Xte_t.values)[:, 1]
    return {"Logit": p_logit, "GBM": p_gbm}


def reliability(y, p, n_bins=8):
    """Quantile-binned reliability: returns per-bin mean predicted, actual rate, count."""
    y = np.asarray(y, float); p = np.asarray(p, float)
    # quantile edges; collapse bins if too few unique values
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(p, qs))
    if len(edges) < 3:
        edges = np.linspace(p.min(), p.max() + 1e-9, 4)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append({"mean_pred": p[m].mean(), "frac_actual": y[m].mean(),
                     "count": int(m.sum())})
    return pd.DataFrame(rows)


def brier(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def ece(rel):
    """Expected calibration error: count-weighted mean |pred - actual| over bins."""
    w = rel["count"] / rel["count"].sum()
    return float((w * (rel["mean_pred"] - rel["frac_actual"]).abs()).sum())


def run(df, test_from, outdir, n_bins):
    df = df[df["player_id"] != 0].copy()
    df["tier"] = np.where(df["pos_group"].isin(PREMIUM), "Premium", "Non-premium")
    train = df[df["cohort_year"] < test_from]
    test = df[df["cohort_year"] >= test_from].copy()
    print(f"  train rows {len(train)}  |  test rows {len(test)}  |  exit rate {df.y.mean():.3f}")

    preds = fit_and_score(train, test)
    test = test.assign(**{f"p_{m}": preds[m] for m in preds})

    groups = [("Overall", test)]
    for g in ["Premium", "Non-premium"]:
        groups.append((g, test[test["tier"] == g]))

    rel_rows, score_rows = [], []
    print("\n  Brier score (lower is better) and calibration error (ECE):")
    print(f"    {'group':<13}{'model':<7}{'Brier':>9}{'ECE':>8}{'n':>8}")
    for gname, sub in groups:
        nb = n_bins if gname == "Overall" else max(4, n_bins - 2)
        for m in ["Logit", "GBM"]:
            y = sub["y"].values; p = sub[f"p_{m}"].values
            rel = reliability(y, p, nb)
            b = brier(y, p); e = ece(rel)
            for _, r in rel.iterrows():
                rel_rows.append({"group": gname, "model": m, "mean_pred": r["mean_pred"],
                                 "frac_actual": r["frac_actual"], "count": int(r["count"])})
            score_rows.append({"group": gname, "model": m, "brier": b, "ece": e, "n": len(sub)})
            print(f"    {gname:<13}{m:<7}{b:>9.4f}{e:>8.4f}{len(sub):>8}")

    rel_df = pd.DataFrame(rel_rows); sc_df = pd.DataFrame(score_rows)
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    rel_df.to_csv(outdir / "calibration_by_group.csv", index=False)
    sc_df.to_csv(outdir / "calibration_scores.csv", index=False)

    # ---------- figure 1: reliability diagrams ----------
    plt.rcParams.update({"font.family": "serif", "font.size": 13,
        "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 10,
        "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
        "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharex=True, sharey=True)
    for ax, (gname, _) in zip(axes, groups):
        ax.plot([0, 1], [0, 1], color="k", ls="--", lw=1.2, label="perfect calibration")
        for m, colr in [("Logit", ACCENT), ("GBM", BLUE)]:
            r = rel_df[(rel_df.group == gname) & (rel_df.model == m)]
            ax.plot(r.mean_pred, r.frac_actual, marker="o", ms=6, lw=2.2,
                    color=colr, label=m)
        sc = sc_df[sc_df.group == gname].set_index("model")
        ax.set_title(f"{gname}\nBrier: Logit {sc.loc['Logit','brier']:.3f}, "
                     f"GBM {sc.loc['GBM','brier']:.3f}")
        ax.set_xlabel("Predicted exit probability")
        ax.set_xlim(0, 0.6); ax.set_ylim(0, 0.6)
    axes[0].set_ylabel("Actual exit rate")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Do the probabilities mean what they say? (out-of-sample calibration)",
                 y=1.02, fontsize=14)
    fig.savefig(outdir / "fig_calibration.pdf"); plt.close(fig)

    # ---------- figure 2: Brier bars ----------
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    gl = ["Overall", "Premium", "Non-premium"]
    x = np.arange(len(gl)); w = 0.38
    piv = sc_df.pivot(index="group", columns="model", values="brier").reindex(gl)
    ax.bar(x - w/2, piv["Logit"], w, color=ACCENT, alpha=0.85, label="Logit (simple)")
    ax.bar(x + w/2, piv["GBM"], w, color=BLUE, alpha=0.85, label="GBM (machine learning)")
    for i, g in enumerate(gl):
        ax.annotate(f"{piv.loc[g,'Logit']:.3f}", (i - w/2, piv.loc[g,'Logit']),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
        ax.annotate(f"{piv.loc[g,'GBM']:.3f}", (i + w/2, piv.loc[g,'GBM']),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(gl)
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("Probability quality: the simple model matches the machine learning")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(outdir / "fig_brier.pdf"); plt.close(fig)

    print(f"\n  Saved: {outdir/'fig_calibration.pdf'}, {outdir/'fig_brier.pdf'}, "
          f"and the two CSVs.")
    return sc_df


def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    rows = []; pid = 0
    for cohort in range(2000, 2021):
        for _ in range(200):
            pid += 1; pick = rng.normal(0, 1); pos = rng.integers(0, 8)
            posname = ["DB","DL","LB","OL","QB","RB_FB","ST","WR_TE"][pos]
            for t in range(1, 16):
                lp = -2.0 + 0.9 * pick + 0.12 * t
                h = 1/(1+np.exp(-lp)); exit = rng.random() < h
                row = {"cohort_year": cohort, "player_id": pid, "season": cohort+t,
                       "t": t, "y": int(exit), "pos_group": posname,
                       "conf_group": "ACC", "pick_pct_std": pick}
                for k in range(15): row[f"u{k+1:02d}"] = 1 if (min(t,15)-1)==k else 0
                for pc in POS_COLS: row[pc] = 1.0 if pc==f"pos_{posname}" else 0.0
                for cc in CONF_COLS: row[cc] = 1.0 if cc=="conf_ACC" else 0.0
                rows.append(row)
                if exit: break
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--test-from", type=int, default=2015)
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--outdir", default="Data/Processed")
    a = ap.parse_args()
    if a.synthetic:
        print("="*60); print("SYNTHETIC SELF-TEST (calibration)"); print("="*60)
        sc = run(synthetic(), 2015, "/tmp/calib_selftest", a.bins)
        ok = sc["brier"].between(0, 0.25).all()
        print(f"\n  VALIDATION: Brier scores in plausible range: {'OK' if ok else 'CHECK'}")
        return
    if not a.person_year:
        sys.exit("Provide --person-year or use --synthetic.")
    print("="*60); print("OUT-OF-SAMPLE CALIBRATION: LOGIT vs GBM"); print("="*60)
    run(pd.read_csv(a.person_year, low_memory=False), a.test_from, a.outdir, a.bins)


if __name__ == "__main__":
    main()
