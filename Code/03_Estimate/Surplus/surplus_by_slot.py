"""
surplus_by_slot.py
==================
Expected surplus value by draft slot: the synthesis of the duration and value models.

For a player drafted at a given slot, expected surplus over the rookie contract is

    E[surplus] = sum_{t=1..T} S(t | slot) * ( value(slot) - cost_t(slot) )

where
    S(t | slot)  survival to year t, from a reduced draft-time hazard model
    value(slot)  per-year value floor, from the covariate quantile-regression floors
    cost_t(slot) the slotted rookie cap cost in year t, observed from the data

Weighting value and cost by survival is the point: a top pick who busts is in the
league only briefly, so he returns little of his cost, which is the mechanism behind
the Loser's Curse. Everything is in cap-share units, so value and cost are comparable.

The Massey-Thaler question is where this curve peaks. If it peaks after the very top
of the draft, the curse survives the rookie wage scale; if it is flat or highest at
the top, the scale has made early picks the best value.

USAGE:
  python3 surplus_by_slot.py --synthetic
  python3 surplus_by_slot.py \
      --person-year Data/Processed/multi_cohort_person_year.csv \
      --panel Data/Processed/retention_panel.csv \
      --floors Data/Processed/floors_cap_share.csv
OPTIONS:
  --years 4    rookie-contract window (use 5 to approximate the R1 fifth-year option)
OUTPUT:
  Data/Processed/surplus_by_slot.csv   (tidy, ready for ggplot)
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

PROCESSED = Path("Data/Processed")
POS = ["DB", "DL", "LB", "OL", "QB", "RB_FB", "ST", "WR_TE"]   # DB is the reference
REF_POS = "DB"
PICK_BINS = [0, 8, 16, 32, 48, 64, 96, 128, 192, 256]          # finer at the top


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def fit_logit(X, y, ridge=1e-6, iters=100):
    """IRLS logistic regression. X is a DataFrame including an intercept column."""
    cols = list(X.columns); Xv = X.to_numpy(float); yv = np.asarray(y, float)
    n, k = Xv.shape; b = np.zeros(k)
    for _ in range(iters):
        p = sigmoid(Xv @ b); W = np.clip(p * (1 - p), 1e-9, None)
        grad = Xv.T @ (yv - p) - ridge * b
        H = Xv.T @ (Xv * W[:, None]) + ridge * np.eye(k)
        step = np.linalg.solve(H, grad); b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return pd.Series(b, index=cols)


def hazard_design(df, t_levels):
    X = pd.DataFrame(index=df.index)
    X["intercept"] = 1.0
    X["pick_pct_std"] = df["pick_pct_std"].astype(float).values
    for p in POS:
        if p != REF_POS:
            X[f"pos_{p}"] = (df["pos_group"] == p).astype(float).values
    for t in t_levels:
        if t != 1:
            X[f"t_{t}"] = (df["t"] == t).astype(float).values
    return X


def predict_h(beta, t_levels, pick_pct_std, pos, t):
    z = beta["intercept"] + beta["pick_pct_std"] * pick_pct_std
    if pos != REF_POS and f"pos_{pos}" in beta:
        z += beta[f"pos_{pos}"]
    if t != 1 and f"t_{t}" in beta:
        z += beta[f"t_{t}"]
    return sigmoid(z)


def value_of(coef, pick_pct_std, pos):
    v = coef.get("intercept", 0.0) + coef.get("pick_pct_std", 0.0) * pick_pct_std
    if pos != REF_POS:
        v += coef.get(f"pos_{pos}", 0.0)
    return v


def run(py, panel, vcoef, years):
    t_levels = sorted([t for t in py["t"].dropna().unique() if 1 <= t <= max(12, years)])
    beta = fit_logit(hazard_design(py, t_levels), py["y"])

    players = (py.sort_values("season").groupby("player_id")
                 .agg(pick=("pick", "first"), pick_pct_std=("pick_pct_std", "first"),
                      pos_group=("pos_group", "first")).reset_index())
    players = players.dropna(subset=["pick", "pick_pct_std", "pos_group"])

    # per-player survival and value
    def survival(row):
        h = [predict_h(beta, t_levels, row["pick_pct_std"], row["pos_group"], t) for t in range(1, years + 1)]
        S = [1.0]
        for t in range(2, years + 1):
            S.append(S[-1] * (1 - h[t - 2]))
        return np.array(S)
    players["value"] = players.apply(lambda r: value_of(vcoef, r["pick_pct_std"], r["pos_group"]), axis=1)
    surv = players.apply(survival, axis=1)
    players = players.reset_index(drop=True)
    surv = np.vstack(surv.values)                      # n_players x years

    # rookie cost schedule by bin and year, from the panel
    pmap = players.set_index("player_id")["pick"]
    pan = panel[panel["t"] <= years].copy()
    pan["pick"] = pan["player_id"].map(pmap)
    pan = pan.dropna(subset=["pick"])
    pan["bin"] = pd.cut(pan["pick"], PICK_BINS)
    cost_tbl = pan.groupby(["bin", "t"], observed=True)["cap_share"].mean().unstack("t")

    players["bin"] = pd.cut(players["pick"], PICK_BINS)
    rows = []
    for b, idx in players.groupby("bin", observed=True).groups.items():
        ii = players.index.get_indexer(list(idx))
        val_b = players.loc[idx, "value"].mean()
        S_b = surv[ii].mean(axis=0)
        if b not in cost_tbl.index:
            continue
        cost_b = np.array([cost_tbl.loc[b].get(t, np.nan) for t in range(1, years + 1)])
        cost_b = np.nan_to_num(cost_b, nan=np.nanmean(cost_b))
        exp_value = float((S_b * val_b).sum())
        exp_cost = float((S_b * cost_b).sum())
        naive = float(sum(val_b - cost_b))                 # survivor-only, no attrition
        rows.append({"bin": str(b), "mid_pick": int(np.mean([b.left, b.right])),
                     "n": len(idx), "value_per_yr": round(val_b, 4),
                     "exp_value": round(exp_value, 4), "exp_cost": round(exp_cost, 4),
                     "exp_surplus": round(exp_value - exp_cost, 4),
                     "naive_surplus": round(naive, 4)})
    out = pd.DataFrame(rows).sort_values("mid_pick").reset_index(drop=True)
    return out, beta


def report(out):
    print("\n  draft slot      n   value/yr  E[value]  E[cost]  E[surplus]  naive")
    for _, r in out.iterrows():
        print(f"    {r['bin']:<14} {r['n']:>4}   {r['value_per_yr']:.3f}    "
              f"{r['exp_value']:.3f}    {r['exp_cost']:.3f}   {r['exp_surplus']:+.3f}     {r['naive_surplus']:+.3f}")
    peak = out.loc[out["exp_surplus"].idxmax()]
    top = out.iloc[0]
    print(f"\n  surplus peaks at picks {peak['bin']} (E[surplus]={peak['exp_surplus']:+.3f})")
    print(f"  top-of-draft picks {top['bin']} E[surplus]={top['exp_surplus']:+.3f}")
    if peak["mid_pick"] > top["mid_pick"]:
        print("  -> peak is BELOW the top of the draft: the Loser's Curse pattern persists.")
    else:
        print("  -> peak is at the top of the draft: early picks are the best value.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year"); ap.add_argument("--panel"); ap.add_argument("--floors")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--years", type=int, default=4)
    a = ap.parse_args()

    if a.synthetic:
        print("=" * 64); print("SYNTHETIC SELF-TEST (expected surplus by draft slot)"); print("=" * 64)
        py, panel, vcoef, _ = synthetic()
        out, beta = run(py, panel, vcoef, a.years)
        report(out)
        # oracle surplus from the known functions, over the same bins
        oracle = []
        for _, r in out.iterrows():
            rank = (r["mid_pick"] - 1) / 255.0
            value = 0.09 - 0.06 * rank
            base_h = 0.10 + 0.18 * rank
            S = [1.0]
            for t in range(2, a.years + 1):
                h = min(base_h + 0.03 * (t - 2), 0.9); S.append(S[-1] * (1 - h))
            es = sum(S[t-1] * (value - max(0.085*np.exp(-6*rank)*(0.85+0.1*t), 0.004))
                     for t in range(1, a.years + 1))
            oracle.append(es)
        out["oracle"] = oracle
        est_peak = out.loc[out["exp_surplus"].idxmax(), "bin"]
        ora_peak = out.loc[out["oracle"].idxmax(), "bin"]
        corr = np.corrcoef(out["exp_surplus"], out["oracle"])[0, 1]
        print(f"\n  Validation: estimated peak bin {est_peak}, oracle peak bin {ora_peak}; "
              f"curve corr with oracle = {corr:.3f} (should match and be high).")
        return

    print("=" * 64); print("EXPECTED SURPLUS BY DRAFT SLOT"); print("=" * 64)
    py = pd.read_csv(a.person_year, low_memory=False)
    panel = pd.read_csv(a.panel)
    vc = pd.read_csv(a.floors)
    col = "value_cap_share" if "value_cap_share" in vc.columns else vc.columns[1]
    vcoef = dict(zip(vc["coefficient"], vc[col]))
    out, beta = run(py, panel, vcoef, a.years)
    print(f"  reduced hazard fit: pick_pct_std coef = {beta['pick_pct_std']:+.3f} "
          f"(positive = later picks exit faster)")
    report(out)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROCESSED / "surplus_by_slot.csv", index=False)
    print(f"\n  Saved: {PROCESSED / 'surplus_by_slot.csv'}  (tidy for ggplot)")


def synthetic(seed=4):
    """Bake in a Loser's Curse: value declines gently with pick, cost declines steeply
    at the very top, so surplus humps in the early-middle of the draft."""
    rng = np.random.default_rng(seed)
    rows_py, rows_pan = [], []
    pid = 0
    for _ in range(2600):
        pid += 1; pick = int(rng.integers(1, 257))
        rank = (pick - 1) / 255.0
        pp_std = (rank - 0.5) / 0.29                       # standardized-ish
        pos = rng.choice(POS)
        value = 0.09 - 0.06 * rank + rng.normal(0, 0.008)  # gentle decline
        cost_top = 0.085 * np.exp(-6.0 * rank)             # steep decline at the top
        base_h = 0.10 + 0.18 * rank                        # later picks exit faster
        alive = True
        for t in range(1, 9):
            if not alive: break
            cost_t = max(cost_top * (0.85 + 0.1 * t), 0.004)
            rows_pan.append({"player_id": f"P{pid:05d}", "t": t, "cap_share": cost_t,
                             "pos_group": pos})
            h = min(base_h + 0.03 * (t - 1), 0.9)
            exited = int(rng.random() < h)
            rows_py.append({"player_id": f"P{pid:05d}", "season": 2010 + t, "t": t,
                            "y": exited, "pick": pick, "pick_pct_std": pp_std, "pos_group": pos})
            if exited: alive = False
    py = pd.DataFrame(rows_py); panel = pd.DataFrame(rows_pan)
    # value coefficients consistent with the construction (decline with pick)
    vcoef = {"intercept": 0.09 - 0.06 * 0.5, "pick_pct_std": -0.06 * 0.29}
    for p in POS:
        if p != REF_POS: vcoef[f"pos_{p}"] = 0.0
    return py, panel, vcoef, 38


if __name__ == "__main__":
    main()
