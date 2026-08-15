"""
surplus_by_position.py
======================
Expected surplus by draft slot, split by position, to locate where the Loser's
Curse concentrates.

Because rookie cost is slotted by pick and is position-blind, the position
differences in the curse come from how value and survival vary with pick by
position. So value and survival are fit with pick-by-position interactions:

    value_g(pick)  = quantile reg of sustained cap share on
                     position + pick + pick:position
    h_g(t, pick)   = logit of exit on duration year + position + pick + pick:position

Surplus for position g at a slot is then  sum_t S_g(t)*(value_g - cost(pick)),
with cost the shared slotted schedule. A "curse index" per position measures how
much surplus the top of the draft leaves on the table relative to the best slot:
    curse_index = (peak surplus - top-bin surplus) / peak surplus
Higher means a stronger curse (best value is further from the top).

USAGE:
  python3 surplus_by_position.py --synthetic
  python3 surplus_by_position.py \
      --person-year Data/Processed/multi_cohort_person_year.csv \
      --panel Data/Processed/retention_panel.csv
OPTIONS:
  --years 4        rookie-contract window
  --q 0.85         value-floor quantile
  --min-cohort 2011
OUTPUT:
  Data/Processed/surplus_by_position.csv
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

PROCESSED = Path("Data/Processed")
POS = ["DB", "DL", "LB", "OL", "QB", "RB_FB", "ST", "WR_TE"]
REF = "DB"
BINS = [0, 16, 32, 64, 128, 256]
PREMIUM = {"QB", "OL", "DL", "WR_TE"}


def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def fit_logit(X, y, ridge=1e-6, iters=100):
    cols = list(X.columns); Xv = X.to_numpy(float); yv = np.asarray(y, float)
    b = np.zeros(Xv.shape[1])
    for _ in range(iters):
        p = sigmoid(Xv @ b); W = np.clip(p * (1 - p), 1e-9, None)
        g = Xv.T @ (yv - p) - ridge * b
        H = Xv.T @ (Xv * W[:, None]) + ridge * np.eye(Xv.shape[1])
        s = np.linalg.solve(H, g); b += s
        if np.max(np.abs(s)) < 1e-9: break
    return pd.Series(b, index=cols)


def quantile_reg(X, y, q):
    cols = list(X.columns); Xv = X.to_numpy(float); yv = np.asarray(y, float)
    try:
        import statsmodels.api as sm
        return pd.Series(sm.QuantReg(yv, Xv).fit(q=q, max_iter=5000).params, index=cols)
    except Exception:
        from scipy.optimize import linprog
        from scipy import sparse
        n, k = Xv.shape
        c = np.concatenate([np.zeros(k), q*np.ones(n), (1-q)*np.ones(n)])
        Aeq = sparse.hstack([sparse.csr_matrix(Xv), sparse.identity(n), -sparse.identity(n)]).tocsr()
        r = linprog(c, A_eq=Aeq, b_eq=yv, bounds=[(None, None)]*k+[(0, None)]*(2*n), method="highs")
        return pd.Series(r.x[:k], index=cols)


def design(df):
    """intercept + pos dummies + pick + pick:pos interactions."""
    X = pd.DataFrame(index=df.index); X["intercept"] = 1.0
    X["pick_pct_std"] = df["pick_pct_std"].astype(float).values
    for p in POS:
        if p != REF:
            d = (df["pos_group"] == p).astype(float).values
            X[f"pos_{p}"] = d
            X[f"pickx_{p}"] = d * df["pick_pct_std"].astype(float).values
    return X


def value_at(vb, pick, pos):
    v = vb["intercept"] + vb["pick_pct_std"] * pick
    if pos != REF:
        v += vb.get(f"pos_{pos}", 0.0) + vb.get(f"pickx_{pos}", 0.0) * pick
    return v


def h_at(hb, tlev, pick, pos, t):
    z = hb["intercept"] + hb["pick_pct_std"] * pick
    if pos != REF:
        z += hb.get(f"pos_{pos}", 0.0) + hb.get(f"pickx_{pos}", 0.0) * pick
    if t != 1 and f"t_{t}" in hb:
        z += hb[f"t_{t}"]
    return sigmoid(z)


def run(py, panel, years, q):
    players = (py.sort_values("season").groupby("player_id")
                 .agg(pick=("pick", "first"), pick_pct_std=("pick_pct_std", "first"),
                      pos_group=("pos_group", "first")).reset_index()
                 .dropna(subset=["pick", "pick_pct_std", "pos_group"]))

    # value: quantile reg on retained seasons, with pick:pos interactions
    val_df = panel[panel["exited"] == 0].dropna(subset=["cap_share"]).merge(
        players[["player_id", "pick_pct_std"]], on="player_id", how="left").dropna(subset=["pick_pct_std"])
    vb = quantile_reg(design(val_df), val_df["cap_share"].astype(float), q)

    # hazard: logit with duration-year dummies + pick:pos interactions
    tlev = sorted([t for t in py["t"].dropna().unique() if 1 <= t <= max(12, years)])
    hd = design(py)
    for t in tlev:
        if t != 1:
            hd[f"t_{t}"] = (py["t"] == t).astype(float).values
    hb = fit_logit(hd, py["y"])

    # shared slotted cost by bin and year
    pmap = players.set_index("player_id")["pick"]
    pan = panel[panel["t"] <= years].copy(); pan["pick"] = pan["player_id"].map(pmap)
    pan = pan.dropna(subset=["pick"]); pan["bin"] = pd.cut(pan["pick"], BINS)
    cost_tbl = pan.groupby(["bin", "t"], observed=True)["cap_share"].mean().unstack("t")

    players["bin"] = pd.cut(players["pick"], BINS)
    rows = []
    for (pos, b), idx in players.groupby(["pos_group", "bin"], observed=True).groups.items():
        if b not in cost_tbl.index or len(idx) < 6:
            continue
        pk = players.loc[idx, "pick_pct_std"].mean()
        val = value_at(vb, pk, pos)
        S = [1.0]
        for t in range(2, years + 1):
            S.append(S[-1] * (1 - h_at(hb, tlev, pk, pos, t - 1)))
        cost = np.array([cost_tbl.loc[b].get(t, np.nan) for t in range(1, years + 1)])
        cost = np.nan_to_num(cost, nan=np.nanmean(cost))
        surplus = float(sum(S[t-1] * (val - cost[t-1]) for t in range(1, years + 1)))
        rows.append({"pos_group": pos, "bin": str(b),
                     "mid_pick": int(np.mean([b.left, b.right])), "n": len(idx),
                     "value_per_yr": round(val, 4), "exp_surplus": round(surplus, 4)})
    return pd.DataFrame(rows), vb, hb


def curse_table(out):
    recs = []
    for pos, g in out.sort_values("mid_pick").groupby("pos_group"):
        if len(g) < 2:
            continue
        peak = g.loc[g["exp_surplus"].idxmax()]
        top = g.iloc[0]
        ci = (peak["exp_surplus"] - top["exp_surplus"]) / peak["exp_surplus"] if peak["exp_surplus"] > 0 else np.nan
        recs.append({"pos_group": pos, "peak_bin": peak["bin"], "peak_surplus": peak["exp_surplus"],
                     "top_surplus": top["exp_surplus"], "curse_index": round(ci, 3),
                     "tier": "premium" if pos in PREMIUM else "non-premium"})
    return pd.DataFrame(recs).sort_values("curse_index", ascending=False)


def report(out, ct):
    print("\n  Curse by position (higher curse_index = best value further from the top):")
    print("    position  tier         peak_bin       curse_index  (top vs peak surplus)")
    for _, r in ct.iterrows():
        print(f"    {r['pos_group']:<8} {r['tier']:<11} {r['peak_bin']:<14} {r['curse_index']:+.3f}"
              f"       {r['top_surplus']:.3f} -> {r['peak_surplus']:.3f}")
    prem = ct[ct["tier"] == "premium"]["curse_index"].mean()
    non = ct[ct["tier"] == "non-premium"]["curse_index"].mean()
    print(f"\n  mean curse_index: premium {prem:+.3f}   non-premium {non:+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year"); ap.add_argument("--panel")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--years", type=int, default=4); ap.add_argument("--q", type=float, default=0.85)
    ap.add_argument("--min-cohort", type=int, default=2011)
    a = ap.parse_args()

    if a.synthetic:
        print("=" * 64); print("SYNTHETIC SELF-TEST (curse by position)"); print("=" * 64)
        py, panel, expect = synthetic()
        out, vb, hb = run(py, panel, a.years, a.q)
        ct = curse_table(out); report(out, ct)
        order = ct.sort_values("curse_index", ascending=False)["pos_group"].tolist()
        print(f"\n  Validation: expected strongest curse at {expect['flat']}, weakest at {expect['steep']}.")
        print(f"  Recovered strongest at {order[0]}, weakest at {order[-1]}.")
        return

    print("=" * 64); print("EXPECTED SURPLUS BY DRAFT SLOT, BY POSITION"); print("=" * 64)
    py = pd.read_csv(a.person_year, low_memory=False)
    if "cohort_year" in py.columns:
        py = py[py["cohort_year"] >= a.min_cohort]
    panel = pd.read_csv(a.panel)
    out, vb, hb = run(py, panel, a.years, a.q)
    ct = curse_table(out); report(out, ct)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROCESSED / "surplus_by_position.csv", index=False)
    ct.to_csv(PROCESSED / "curse_by_position.csv", index=False)
    print(f"\n  Saved: surplus_by_position.csv, curse_by_position.csv")


def synthetic(seed=5):
    """QB: value declines steeply with pick (top picks much better) -> weak curse.
    RB_FB: value flat across picks (late nearly as good) -> strong curse."""
    rng = np.random.default_rng(seed)
    slope = {"QB": 0.12, "WR_TE": 0.07, "OL": 0.06, "DL": 0.06,
             "DB": 0.05, "LB": 0.045, "RB_FB": 0.015, "ST": 0.02}    # value decline rate
    level = {"QB": 0.14, "WR_TE": 0.075, "OL": 0.07, "DL": 0.07,
             "DB": 0.06, "LB": 0.055, "RB_FB": 0.05, "ST": 0.03}
    py, pan = [], []; pid = 0
    for pos in POS:
        for _ in range(420 if pos != "QB" else 200):
            pid += 1; pick = int(rng.integers(1, 257)); rank = (pick - 1) / 255.0
            pp = (rank - 0.5) / 0.29
            value = max(level[pos] - slope[pos] * rank + rng.normal(0, 0.006), 0.004)
            cost_top = 0.085 * np.exp(-6.0 * rank)
            base_h = 0.10 + 0.16 * rank
            alive = True
            for t in range(1, 9):
                if not alive: break
                cap = max(cost_top*(0.85+0.1*t), 0.004) if t <= 4 else value  # rookie=cost, vet=value
                pan.append({"player_id": f"P{pid:05d}", "t": t, "cap_share": cap,
                            "pos_group": pos, "exited": 0})
                h = min(base_h + 0.03*(t-1), 0.9); ex = int(rng.random() < h)
                py.append({"player_id": f"P{pid:05d}", "season": 2011+t, "t": t, "y": ex,
                           "pick": pick, "pick_pct_std": pp, "pos_group": pos, "cohort_year": 2012})
                if ex:
                    pan[-1]["exited"] = 1; alive = False
    return pd.DataFrame(py), pd.DataFrame(pan), {"flat": "RB_FB", "steep": "QB"}


if __name__ == "__main__":
    main()
