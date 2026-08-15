"""
benchmark_thresholds.py
=======================
Threshold-dependent classification metrics for the exit-hazard benchmark, as a
companion to estimate_hazard_benchmark.py. It consumes the SAME held-out test
frame and the SAME predicted probabilities that script already produces, so every
number here is consistent with the headline AUC rather than a parallel re-fit.

WHY A SWEEP RATHER THAN ONE THRESHOLD
AUC and the Brier score are threshold-free, but a confusion matrix, accuracy,
precision, and recall all need a cutoff that turns a predicted probability into a
yes/no call. There is no single correct cutoff: it is the decision the user makes.
A general manager who wants to catch every washout accepts more false alarms; one
who wants to avoid false alarms accepts missing some. So the headline object is a
SWEEP of precision, recall, accuracy, and specificity across all thresholds, with
three points marked:

    0.50            the naive default, shown mainly to demonstrate why it fails
                    on an imbalanced outcome (it calls almost no one, so recall
                    collapses and every model looks identical)
    base rate       predict exit when the estimated probability exceeds the
                    unconditional exit rate; the interpretable anchor
    Youden-optimal  the cutoff maximizing sensitivity + specificity - 1, chosen
                    per model on the test predictions

THE BREAKDOWNS
By season and by position, the threshold is HELD at the base rate. Sweeping a
curve inside every season-by-position cell would be noise on noise; a single
sensible cutoff is the honest comparison. Every cell reports its event count, so
thin cells (few actual exits) are visible and not over-read.

USAGE
  python3 benchmark_thresholds.py --synthetic
  python3 benchmark_thresholds.py \
      --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
      --features core --test-from 2015 --outdir Data/Processed
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

import estimate_hazard_benchmark as hb


# ---------------------------------------------------------------------------
# Metric primitives
# ---------------------------------------------------------------------------

def confusion_at(y, p, thr):
    """Return TP, FP, TN, FN at a threshold."""
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, fp, tn, fn


def rates(tp, fp, tn, fn):
    n = tp + fp + tn + fn
    acc = (tp + tn) / n if n else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")          # sensitivity
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    f1 = (2 * prec * rec / (prec + rec)
          if prec == prec and rec == rec and (prec + rec) > 0 else float("nan"))
    return {"accuracy": acc, "precision": prec, "recall": rec,
            "specificity": spec, "f1": f1}


def youden_threshold(y, p, grid):
    """Cutoff maximizing sensitivity + specificity - 1."""
    best_t, best_j = 0.5, -1.0
    for t in grid:
        tp, fp, tn, fn = confusion_at(y, p, t)
        r = rates(tp, fp, tn, fn)
        if r["recall"] == r["recall"] and r["specificity"] == r["specificity"]:
            j = r["recall"] + r["specificity"] - 1
            if j > best_j:
                best_j, best_t = j, t
    return best_t


# ---------------------------------------------------------------------------
# The three analyses
# ---------------------------------------------------------------------------

def sweep(preds, y, models, grid):
    """Precision, recall, accuracy, specificity across thresholds, per model."""
    rows = []
    for m in models:
        for t in grid:
            tp, fp, tn, fn = confusion_at(y, preds[m], t)
            r = rates(tp, fp, tn, fn)
            rows.append({"model": m, "threshold": round(float(t), 4),
                         "tp": tp, "fp": fp, "tn": tn, "fn": fn, **r})
    return pd.DataFrame(rows)


def confusion_tables(preds, y, models, base_rate):
    """Confusion matrix at the base-rate threshold, per model, via sklearn so the
    output matches the classification_report format used in the coursework."""
    rows = []
    for m in models:
        pred = (preds[m] >= base_rate).astype(int)
        # sklearn confusion_matrix returns [[TN, FP], [FN, TP]]
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rep = classification_report(y, pred, labels=[0, 1],
                                    output_dict=True, zero_division=0)
        pos = rep["1"]
        rows.append({"model": m, "threshold": round(base_rate, 4),
                     "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
                     "accuracy": rep["accuracy"],
                     "precision": pos["precision"], "recall": pos["recall"],
                     "f1": pos["f1-score"]})
    return pd.DataFrame(rows)


def breakdown(preds, test, models, base_rate, by):
    """Accuracy / precision / recall at the base rate, split by season or
    position, with the event count in each cell."""
    rows = []
    y = test["y"].values
    for m in models:
        p = preds[m]
        for key, idx in test.groupby(by).groups.items():
            ii = test.index.get_indexer(idx)
            yy, pp = y[ii], p[ii]
            events = int(yy.sum())
            tp, fp, tn, fn = confusion_at(yy, pp, base_rate)
            r = rates(tp, fp, tn, fn)
            rows.append({"model": m, by: key, "n": len(yy), "events": events,
                         "thin": events < 30, **r})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Driver: reuse the benchmark's split and predictions
# ---------------------------------------------------------------------------

def per_season_thresholds(train, test, preds_test, preds_train, models,
                          max_time, grid, min_events=30):
    """Classification metrics by CAREER SEASON t, at three thresholds:

      league     the one leaguewide cutoff (the training base rate)
      per-year   that career year's own exit rate, learned on TRAIN
      per-year J that career year's Youden-optimal cutoff, learned on TRAIN

    Both per-year thresholds are chosen on the training cohorts and applied to the
    held-out test cohorts, so the test outcomes never pick their own cutoff. A
    career year with fewer than min_events exits in the training data is flagged
    thin: its tuned threshold rests on too little, and it is reported with that
    warning rather than trusted.
    """
    league = float(train["y"].mean())
    ytr = train["y"].values
    ttr = train["t"].astype(int).values
    yte = test["y"].values
    tte = test["t"].astype(int).values
    rows = []

    for t in range(1, max_time + 1):
        mtr = ttr == t
        mte = tte == t
        n_tr_exit = int(ytr[mtr].sum())
        n_te = int(mte.sum())
        n_te_exit = int(yte[mte].sum())
        if n_te < 20 or n_te_exit == 0:
            continue
        thin = n_tr_exit < min_events
        yr_base = float(ytr[mtr].mean()) if mtr.any() else league
        for m in models:
            if mtr.sum() > 0 and 0 < ytr[mtr].sum() < mtr.sum():
                yr_j = youden_threshold(ytr[mtr], preds_train[m][mtr], grid)
            else:
                yr_j = league
            for label, thr in [("league", league),
                               ("per_year_base", yr_base),
                               ("per_year_youden", yr_j)]:
                tp, fp, tn, fn = confusion_at(yte[mte], preds_test[m][mte], thr)
                r = rates(tp, fp, tn, fn)
                rows.append({"t": t, "model": m, "rule": label,
                             "threshold": round(float(thr), 4),
                             "n_test": n_te, "test_exits": n_te_exit,
                             "train_exits": n_tr_exit, "thin": thin, **r})
    return pd.DataFrame(rows)


def run(df, features, test_from, max_time, outdir, seed=0):
    cont = hb.CONT_COMBINE if features == "combine" else hb.CONT_CORE
    spline_cols = hb.SPLINE_COMBINE if features == "combine" else hb.SPLINE_CORE
    # match the benchmark's forward holdout exactly, including the un-reset index
    train = df[df.cohort_year < test_from].copy()
    test = df[df.cohort_year >= test_from].copy().reset_index(drop=True)
    models = ["logit", "gam", "rf", "gbm"]

    print("=" * 70)
    print("THRESHOLD-DEPENDENT BENCHMARK")
    print(f"  features {features}   test cohorts >= {test_from}")
    print(f"  test rows {len(test)}   exits {int(test['y'].sum())}   "
          f"base rate {test['y'].mean():.3f}")
    print("=" * 70)

    # identical predictions to the AUC script
    preds = {}
    preds_train = {}
    for m in models:
        p, _, _ = hb.fit_predict(m, train, test, cont, spline_cols, max_time, seed)
        preds[m] = np.asarray(p)
        # in-sample training predictions, used only to LEARN per-season
        # thresholds; never scored for performance
        ptr, _, _ = hb.fit_predict(m, train, train, cont, spline_cols, max_time, seed)
        preds_train[m] = np.asarray(ptr)
    y = test["y"].values
    base_rate = float(train["y"].mean())    # anchor on the TRAINING base rate
    grid = np.round(np.arange(0.02, 0.90, 0.02), 4)

    # 1. threshold-free reference
    print("\n  THRESHOLD-FREE (unchanged by any cutoff)")
    print(f"    {'model':<7}{'AUC':>8}{'avg prec':>10}{'Brier':>9}")
    tf_rows = []
    for m in models:
        mm = hb.metrics(y, preds[m])
        tf_rows.append({"model": m, **mm})
        print(f"    {m:<7}{mm['auc']:>8.4f}{mm['avg_precision']:>10.4f}{mm['brier']:>9.4f}")

    # 2. the sweep, with the three marked thresholds
    sw = sweep(preds, y, models, grid)
    print("\n  THRESHOLD SWEEP  (three reference points per model)")
    print(f"    {'model':<7}{'point':<12}{'thr':>6}{'acc':>8}{'prec':>8}"
          f"{'recall':>8}{'spec':>8}")
    marks = []
    for m in models:
        yj = youden_threshold(y, preds[m], grid)
        for label, thr in [("naive 0.50", 0.50),
                           ("base rate", base_rate),
                           ("Youden", yj)]:
            tp, fp, tn, fn = confusion_at(y, preds[m], thr)
            r = rates(tp, fp, tn, fn)
            marks.append({"model": m, "point": label, "threshold": round(thr, 4),
                          **r})
            print(f"    {m:<7}{label:<12}{thr:>6.2f}{r['accuracy']:>8.3f}"
                  f"{r['precision']:>8.3f}{r['recall']:>8.3f}"
                  f"{r['specificity']:>8.3f}")
    marks = pd.DataFrame(marks)

    # 3. confusion matrices at the base rate
    cm = confusion_tables(preds, y, models, base_rate)
    print(f"\n  CONFUSION MATRIX at the base-rate threshold {base_rate:.3f}")
    print(f"    {'model':<7}{'TP':>6}{'FP':>6}{'TN':>7}{'FN':>6}"
          f"{'acc':>8}{'prec':>8}{'recall':>8}")
    for _, r in cm.iterrows():
        print(f"    {r['model']:<7}{int(r['TP']):>6}{int(r['FP']):>6}"
              f"{int(r['TN']):>7}{int(r['FN']):>6}{r['accuracy']:>8.3f}"
              f"{r['precision']:>8.3f}{r['recall']:>8.3f}")

    # 4. by position and by season
    by_pos = breakdown(preds, test, models, base_rate, "pos_group")
    by_ssn = breakdown(preds, test, models, base_rate, "cohort_year")

    # per CAREER SEASON, with league vs per-year thresholds learned on train
    by_t = per_season_thresholds(train, test, preds, preds_train, models,
                                 max_time, grid)
    print("\n  BY CAREER SEASON  (logit; league vs per-year thresholds)")
    print("    per-year thresholds are learned on TRAIN, applied to TEST")
    print(f"    {'t':>3}{'exits':>7}{'league thr':>11}{'lg rec':>8}"
          f"{'yr-base thr':>12}{'yb rec':>8}{'yr-J thr':>10}{'yJ rec':>8}")
    lg = by_t[by_t["model"] == "logit"]
    for t in sorted(lg["t"].unique()):
        sub = lg[lg["t"] == t]
        row = {r["rule"]: r for _, r in sub.iterrows()}
        if "league" not in row:
            continue
        a, b, c = row["league"], row.get("per_year_base"), row.get("per_year_youden")
        flag = "  thin" if a["thin"] else ""
        print(f"    {int(t):>3}{int(a['test_exits']):>7}"
              f"{a['threshold']:>11.3f}{a['recall']:>8.3f}"
              f"{(b['threshold'] if b is not None else float('nan')):>12.3f}"
              f"{(b['recall'] if b is not None else float('nan')):>8.3f}"
              f"{(c['threshold'] if c is not None else float('nan')):>10.3f}"
              f"{(c['recall'] if c is not None else float('nan')):>8.3f}{flag}")
    print("\n    Note how the per-year threshold falls as a career lengthens: the")
    print("    exit rate rises with tenure, so a fixed cutoff over-flags rookies")
    print("    and under-flags veterans. Thin years rest on few training exits.")

    print("\n  BY POSITION at the base rate  (logit vs gbm; thin = <30 exits)")
    print(f"    {'pos':<8}{'events':>7}{'logit prec':>12}{'logit rec':>11}"
          f"{'gbm prec':>10}{'gbm rec':>9}")
    piv = by_pos[by_pos["model"].isin(["logit", "gbm"])]
    for pos in sorted(by_pos["pos_group"].unique()):
        lo = piv[(piv.pos_group == pos) & (piv.model == "logit")]
        gb = piv[(piv.pos_group == pos) & (piv.model == "gbm")]
        if len(lo) and len(gb):
            lo, gb = lo.iloc[0], gb.iloc[0]
            flag = "  thin" if lo["thin"] else ""
            print(f"    {pos:<8}{int(lo['events']):>7}{lo['precision']:>12.3f}"
                  f"{lo['recall']:>11.3f}{gb['precision']:>10.3f}"
                  f"{gb['recall']:>9.3f}{flag}")

    if outdir:
        from pathlib import Path
        od = Path(outdir)
        suf = features
        pd.DataFrame(tf_rows).to_csv(od / f"benchmark_threshold_free_{suf}.csv", index=False)
        sw.to_csv(od / f"benchmark_sweep_{suf}.csv", index=False)
        marks.to_csv(od / f"benchmark_marked_points_{suf}.csv", index=False)
        cm.to_csv(od / f"benchmark_confusion_{suf}.csv", index=False)
        by_pos.to_csv(od / f"benchmark_by_position_{suf}.csv", index=False)
        by_ssn.to_csv(od / f"benchmark_by_season_{suf}.csv", index=False)
        by_t.to_csv(od / f"benchmark_by_career_season_{suf}.csv", index=False)
        print(f"\n  saved 7 tables to {od}/")

    # a couple of self-test sanity checks when synthetic
    return {"sweep": sw, "marks": marks, "confusion": cm,
            "by_pos": by_pos, "by_ssn": by_ssn, "base_rate": base_rate}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--features", default="core")
    ap.add_argument("--test-from", type=int, default=2015)
    ap.add_argument("--max-time", type=int, default=15)
    ap.add_argument("--outdir", default="Data/Processed")
    a = ap.parse_args()

    if a.synthetic:
        df = hb.synthetic()
        res = run(df, a.features, a.test_from, a.max_time, outdir=None)
        # sanity: naive 0.50 should collapse recall vs the base-rate threshold
        mk = res["marks"]
        naive_rec = mk[mk.point == "naive 0.50"]["recall"].mean()
        base_rec = mk[mk.point == "base rate"]["recall"].mean()
        print(f"\n  CHECK: mean recall  naive {naive_rec:.3f}  vs  "
              f"base rate {base_rec:.3f}")
        print(f"    base-rate recall should be much higher: "
              f"{'OK' if base_rec > naive_rec + 0.1 else 'CHECK'}")
        return

    if not a.person_year:
        raise SystemExit("Provide --person-year or use --synthetic.")
    # Do NOT run _to_numeric on the whole frame: the benchmark applies it inside
    # its design builders, and the raw frame must keep player_id, pos_group,
    # conf_group, cohort_year, and t as they are for the split and breakdowns.
    df = pd.read_csv(a.person_year, low_memory=False)
    run(df, a.features, a.test_from, a.max_time, a.outdir)


if __name__ == "__main__":
    main()
