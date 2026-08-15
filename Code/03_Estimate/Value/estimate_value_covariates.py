"""
estimate_value_covariates.py
============================
Player-specific value floors (the covariate generalization of the position floor).

Model. Value in cap-share units is w_n = x_n' beta + eta_n, where x_n are observable
characteristics (position, draft pick, combine, conference). A retained player
satisfies w_n >= S_nt, so among players who look like x_n the value they sustain is
bounded below by S_nt. A high quantile q of the sustained value, as a function of
x_n, is therefore a value FLOOR. That is a quantile regression of the sustained
value on x_n, fit over retained player-seasons. The fitted x_n' beta_q is the
player-specific floor; with position dummies only it reproduces the position floors.

The value measure (the dependent variable) is selectable with --target:
  cap_share   per-season cap hit
  apy_share   average-per-year contract value      (cleaner: undistorted by restructures)
  gtd_share   annualized guaranteed money          (cleanest: what the team truly commits)
Putting the value measure on the left means there is no cost coefficient and none of
the salary-endogeneity that broke the two-sided attempt. It is still a one-sided floor.

After fitting, the script reports the league's spending-based positional value index
(mean value by position, indexed to the cross-position mean, the OTC positional-value
construction) and its rank correlation with the fitted position floors.

USAGE:
  python3 estimate_value_covariates.py --synthetic
  python3 estimate_value_covariates.py \
      --panel Data/Processed/retention_panel.csv \
      --person-year Data/Processed/multi_cohort_person_year.csv
  python3 estimate_value_covariates.py ... --target apy_share
  python3 estimate_value_covariates.py ... --target gtd_share --position-only
OPTIONS:
  --q 0.85              quantile used for the floor
  --target cap_share    value measure: cap_share | apy_share | gtd_share
OUTPUT (real data):
  Data/Processed/value_covariate_floors.csv
"""

import argparse
import numpy as np
import pandas as pd


def quantile_regression(X, y, q):
    cols = list(X.columns)
    Xv = X.to_numpy(float); yv = np.asarray(y, float)
    try:
        import statsmodels.api as sm
        res = sm.QuantReg(yv, Xv).fit(q=q, max_iter=5000)
        return pd.Series(res.params, index=cols)
    except Exception:
        from scipy.optimize import linprog
        from scipy import sparse
        n, k = Xv.shape
        c = np.concatenate([np.zeros(k), q * np.ones(n), (1 - q) * np.ones(n)])
        Aeq = sparse.hstack([sparse.csr_matrix(Xv),
                             sparse.identity(n), -sparse.identity(n)]).tocsr()
        bounds = [(None, None)] * k + [(0, None)] * (2 * n)
        r = linprog(c, A_eq=Aeq, b_eq=yv, bounds=bounds, method="highs")
        return pd.Series(r.x[:k], index=cols)


def design(df, position_only):
    X = pd.DataFrame(index=df.index)
    X["intercept"] = 1.0
    pos = pd.get_dummies(df["pos_group"], prefix="pos", drop_first=True).astype(float)
    X = pd.concat([X, pos], axis=1)
    if not position_only:
        if "conf_group" in df:
            conf = pd.get_dummies(df["conf_group"], prefix="conf", drop_first=True).astype(float)
            X = pd.concat([X, conf], axis=1)
        for c in ["pick_pct_std", "forty_std", "bench_std", "bmi_std"]:
            if c in df:
                X[c] = df[c].astype(float).values
        for c in [col for col in df.columns if col.startswith("prod_")]:
            X[c] = df[c].astype(float).values
    return X


def positional_index_report(ret, target):
    """Spending-based positional value index and its rank correlation with the
    fitted floors. Uses the chosen target as the spend measure."""
    spend = ret.groupby("pos_group")[target].mean()
    idx = spend / spend.mean()
    floor = ret.groupby("pos_group")["floor_hat"].mean()
    tab = pd.DataFrame({"mean_value": spend, "value_index": idx,
                        "fitted_floor": floor}).sort_values("value_index", ascending=False)
    print(f"\nPositional value index (mean {target}, indexed to cross-position mean):")
    for pos, r in tab.iterrows():
        print(f"    {pos:<7}  index {r['value_index']:.2f}   "
              f"mean {r['mean_value']:.3f}   floor {r['fitted_floor']:.3f}")
    try:
        from scipy.stats import spearmanr
        rho, _ = spearmanr(tab["value_index"], tab["fitted_floor"])
        print(f"  Spearman(value index, fitted floor) = {rho:.3f}")
    except Exception:
        a = tab["value_index"].rank(); b = tab["fitted_floor"].rank()
        print(f"  rank correlation (fallback) = {a.corr(b):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=str, default=None)
    ap.add_argument("--person-year", type=str, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--q", type=float, default=0.85)
    ap.add_argument("--target", type=str, default="cap_share",
                    choices=["cap_share", "apy_share", "gtd_share"])
    ap.add_argument("--position-only", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        df, truth = synthetic()
        print("=" * 60); print("SYNTHETIC SELF-TEST (player-specific value floors)"); print("=" * 60)
    else:
        if not (args.panel and args.person_year):
            raise SystemExit("Provide --panel and --person-year, or use --synthetic.")
        panel = pd.read_csv(args.panel)
        py = pd.read_csv(args.person_year, low_memory=False)
        cov_cols = ["player_id", "season", "conf_group",
                    "pick_pct_std", "forty_std", "bench_std", "bmi_std"]
        cov_cols = [c for c in cov_cols if c in py.columns]
        df = panel.merge(py[cov_cols], on=["player_id", "season"], how="left")
        truth = None
        print("=" * 60); print("PLAYER-SPECIFIC VALUE FLOORS (covariate quantile regression)"); print("=" * 60)

    target = args.target
    if target not in df.columns:
        raise SystemExit(f"Target '{target}' not in the panel. Rebuild with the updated "
                         f"build_value_data.py, or choose a target that exists.")

    ret = df[df["exited"] == 0].copy()
    ret = ret.dropna(subset=[target])
    X = design(ret, args.position_only).fillna(0.0)
    y = ret[target].astype(float)
    print(f"  target: {target}  |  retained player-seasons: {len(ret)}  "
          f"|  covariates: {X.shape[1]}  |  q = {args.q}")

    beta = quantile_regression(X, y, args.q)

    print("\nValue-floor coefficients (cap-share units):")
    for name, b in beta.items():
        print(f"    {name:<16}  {b:+.4f}")

    ret = ret.assign(floor_hat=(X @ beta).values)
    print("\nMean fitted floor by position:")
    for pos, g in ret.groupby("pos_group"):
        print(f"    {pos:<7}  {g['floor_hat'].mean():.3f}")

    positional_index_report(ret, target)

    if truth is not None:
        print("\nValidation (signs of fitted coefficients should match the truth):")
        for name, (desc, sign) in {
            "pick_pct_std": ("negative (later pick -> lower value)", -1),
            "forty_std":    ("near zero (combine irrelevant)", 0)}.items():
            val = beta.get(name, np.nan)
            ok = (sign < 0 and val < 0) or (sign == 0 and abs(val) < 0.01) or (sign > 0 and val > 0)
            print(f"    {name:<14} {val:+.4f}   expect {desc:<35} {'OK' if ok else 'CHECK'}")
        order_true = sorted(truth, key=lambda p: -truth[p])
        order_est = (ret.groupby("pos_group")["floor_hat"].mean()
                        .sort_values(ascending=False).index.tolist())
        print(f"    position order, true: {order_true}")
        print(f"    position order, est : {order_est}")
    else:
        out = pd.DataFrame({"coefficient": beta.index, "value_cap_share": beta.values})
        out.to_csv("Data/Processed/value_covariate_floors.csv", index=False)
        print("\n  Saved: Data/Processed/value_covariate_floors.csv")


def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    positions = ["QB", "WR_TE", "DL", "DB", "LB", "RB_FB", "ST"]
    pos_val = {"QB": 0.13, "WR_TE": 0.08, "DL": 0.075, "DB": 0.06,
               "LB": 0.055, "RB_FB": 0.045, "ST": 0.02}
    nper = {"QB": 40, "WR_TE": 150, "DL": 160, "DB": 170, "LB": 130, "RB_FB": 90, "ST": 30}
    rows = []; pid = 0
    for pos in positions:
        for _ in range(nper[pos]):
            pid += 1
            pick_pct = rng.normal(0, 1); forty = rng.normal(0, 1)
            w = max(pos_val[pos] - 0.02 * pick_pct + rng.normal(0, 0.015), 0.004)
            for t in range(1, 16):
                S = max(w * rng.uniform(0.35, 0.95), 0.003)
                exit_prob = 1 / (1 + np.exp(-(-1.3 + 0.18 * t - 14 * (w - 0.06))))
                exited = int(rng.random() < exit_prob)
                rows.append({"player_id": f"P{pid:04d}", "pos_group": pos, "season": 2000 + t,
                             "t": t, "cap_share": S, "exited": exited,
                             "pick_pct_std": pick_pct, "forty_std": forty,
                             "bench_std": rng.normal(0, 1), "bmi_std": rng.normal(0, 1),
                             "conf_group": "x"})
                if exited:
                    break
    return pd.DataFrame(rows), pos_val


if __name__ == "__main__":
    main()
