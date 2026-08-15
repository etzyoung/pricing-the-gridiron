"""
estimate_surplus_concentration.py
=================================
The distributional layer of the draft-surplus story: concentration curves and a
Gini of expected rookie-window surplus across draft slots, plus the bridge that
ties the value side to the hazard benchmark through one shared geometric object.

This reconstructs expected surplus at the player level rather than the nine
coarse bins in surplus_by_slot.csv, so the Gini and the curves are credible. For
each player drafted at a given slot,

    E[surplus] = sum_{t=1..H} S(t | x) * ( value(x) - cost_t(bin) )

with survival S(t | x) from the reduced draft-time hazard, per-year value(x) from
the covariate value-floor coefficients, and the slotted rookie cost cost_t from
the panel by pick bin and contract year. This is the same construction as
surplus_by_slot.py, evaluated per player instead of per bin, so re-binning the
player-level surplus reproduces the published bin table.

Three objects are produced.

1. Lorenz curve and Gini of surplus. Players ordered by their own surplus, low to
   high; the Gini summarizes how unequally rookie-window surplus is distributed
   across draft slots, irrespective of draft order. This is in [0, 1].

2. Concentration curve and coefficient, ordered by draft position. Players ordered
   by draft pick, best to worst; the curve plots the cumulative share of total
   surplus against the cumulative share of picks. The concentration coefficient is

       C = 2 * (area under the concentration curve) - 1,

   with the sign convention that C > 0 means the top picks capture a more than
   proportional share of surplus, and C < 0 means they capture less, which is the
   Loser's Curse stated as a distributional fact rather than a peak location.

3. Crossing comparison by position group. Concentration curves are drawn for each
   position group; where two curves cross, the ranking of which group concentrates
   surplus more toward its top picks is ambiguous, the same higher-derivative
   caveat raised for ROC and Lorenz curves in lecture. Crossings are detected and
   reported rather than assumed away. An era split (pre and post 2011) is not done
   here because the value-floor and cost data exist only for the rookie-wage-scale
   era, so a pre-2011 surplus is not identified from these inputs.

The bridge. The hazard's cumulative accuracy profile (CAP), the cumulative share
of actual exits captured by the top x percent of players ranked by predicted exit
risk, is a concentration curve of the same family, and its Gini equals the
accuracy ratio

       G = 2 * AUC - 1.

The script fits the reduced hazard on the early cohorts, forms the CAP on the
held-out late cohorts, and checks that its Gini matches 2 * AUC - 1 from the same
predictions. So the value-side concentration Gini and the hazard-side accuracy
ratio are the same statistic computed on two different quantities, which is what
links this section to the prediction benchmark.

USAGE:
  python3 estimate_surplus_concentration.py --synthetic
  python3 estimate_surplus_concentration.py \
      --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
      --panel Data/Processed/retention_panel.csv \
      --floors Data/Processed/floors_cap_share.csv
OPTIONS:
  --years 4         rookie-contract window (5 approximates the R1 fifth-year option)
  --test-from 2015  cohort cut for the hazard CAP forward holdout
OUTPUTS (written to --outdir, default Data/Processed/):
  surplus_concentration_curve.csv   curve points, overall and by position group
  surplus_lorenz_curve.csv          Lorenz points (overall)
  concentration_summary.csv         per group: Gini, concentration coef, totals
  hazard_cap_curve.csv              CAP points and the 2*AUC-1 bridge
"""

import argparse
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

POS = ["DB", "DL", "LB", "OL", "QB", "RB_FB", "ST", "WR_TE"]
REF_POS = "DB"
PICK_BINS = [0, 8, 16, 32, 48, 64, 96, 128, 192, 256]


def _trap(y, x):
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return fn(y, x)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def fit_logit(X, y, ridge=1e-6, iters=100):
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


def predict_h(beta, pick_pct_std, pos, t):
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


# ---------------------------------------------------------------------------
# Concentration / Lorenz machinery
# ---------------------------------------------------------------------------
def lorenz(y):
    """Lorenz curve and Gini for non-negative y, ordered by y ascending.
    Returns (cum_pop, cum_share, gini). Gini in [0, 1] for non-negative y."""
    y = np.asarray(y, float)
    order = np.argsort(y)
    ys = y[order]
    n = len(ys)
    cum = np.cumsum(ys)
    total = cum[-1]
    cum_share = np.concatenate([[0.0], cum / total]) if total > 0 else np.linspace(0, 1, n + 1)
    cum_pop = np.concatenate([[0.0], np.arange(1, n + 1) / n])
    # Gini = 1 - 2 * area under Lorenz
    area = _trap(cum_share, cum_pop)
    gini = 1.0 - 2.0 * area
    return cum_pop, cum_share, float(gini)


def concentration(y, rank_key):
    """Concentration curve of y with units ordered by rank_key ascending (best
    draft pick first). Returns (cum_pop, cum_share, C) where
    C = 2 * area - 1: positive if early ranks capture a more than proportional
    share of y, negative if less (the Loser's Curse direction)."""
    y = np.asarray(y, float)
    order = np.argsort(rank_key, kind="mergesort")   # stable, ascending pick
    ys = y[order]
    n = len(ys)
    cum = np.cumsum(ys)
    total = cum[-1]
    cum_share = np.concatenate([[0.0], cum / total]) if total != 0 else np.linspace(0, 1, n + 1)
    cum_pop = np.concatenate([[0.0], np.arange(1, n + 1) / n])
    area = _trap(cum_share, cum_pop)
    return cum_pop, cum_share, float(2.0 * area - 1.0)


def cap_curve(y_event, score):
    """Cumulative accuracy profile: order by score (risk) descending, cumulative
    share of positive events vs cumulative share of population. Returns
    (cum_pop, cum_capture, gini) with gini the accuracy ratio = 2*AUC - 1."""
    y_event = np.asarray(y_event, float)
    order = np.argsort(-np.asarray(score, float), kind="mergesort")
    ys = y_event[order]
    n = len(ys)
    cum = np.cumsum(ys)
    total = cum[-1]
    cum_capture = np.concatenate([[0.0], cum / total]) if total > 0 else np.linspace(0, 1, n + 1)
    cum_pop = np.concatenate([[0.0], np.arange(1, n + 1) / n])
    # accuracy ratio = area between CAP and diagonal, normalized by the perfect model
    area_model = _trap(cum_capture, cum_pop) - 0.5
    base = total / n
    area_perfect = (1.0 - base) / 2.0
    gini = area_model / area_perfect if area_perfect > 0 else np.nan
    return cum_pop, cum_capture, float(gini)


def thin(cum_pop, cum_share, k=101):
    """Down-sample a monotone curve to k evenly spaced points for tidy output."""
    grid = np.linspace(0, 1, k)
    ys = np.interp(grid, cum_pop, cum_share)
    return grid, ys


# ---------------------------------------------------------------------------
def player_surplus(py, panel, vcoef, years):
    t_levels = sorted([t for t in py["t"].dropna().unique() if 1 <= t <= max(12, years)])
    beta = fit_logit(hazard_design(py, t_levels), py["y"])

    players = (py.sort_values("season").groupby("player_id")
                 .agg(pick=("pick", "first"), pick_pct_std=("pick_pct_std", "first"),
                      pos_group=("pos_group", "first"),
                      cohort_year=("cohort_year", "first")).reset_index())
    players = players.dropna(subset=["pick", "pick_pct_std", "pos_group"]).reset_index(drop=True)

    # rookie cost schedule by bin and contract year, from the panel
    pmap = players.set_index("player_id")["pick"]
    pan = panel[panel["t"] <= years].copy()
    pan["pick"] = pan["player_id"].map(pmap)
    pan = pan.dropna(subset=["pick"])
    pan["bin"] = pd.cut(pan["pick"], PICK_BINS)
    cost_tbl = pan.groupby(["bin", "t"], observed=True)["cap_share"].mean().unstack("t")
    global_cost = pan.groupby("t")["cap_share"].mean()

    players["bin"] = pd.cut(players["pick"], PICK_BINS)
    sur0, val0 = [], []
    for _, r in players.iterrows():
        val = value_of(vcoef, r["pick_pct_std"], r["pos_group"])
        S = [1.0]
        for t in range(2, years + 1):
            h = predict_h(beta, r["pick_pct_std"], r["pos_group"], t - 1)
            S.append(S[-1] * (1 - h))
        S = np.array(S)
        b = r["bin"]
        if b in cost_tbl.index:
            cost = np.array([cost_tbl.loc[b].get(t, np.nan) for t in range(1, years + 1)])
        else:
            cost = np.array([np.nan] * years)
        cost = np.where(np.isnan(cost), np.array([global_cost.get(t, np.nan) for t in range(1, years + 1)]), cost)
        exp_value = float((S * val).sum())
        exp_cost = float((S * cost).sum())
        sur0.append(exp_value - exp_cost)
        val0.append(val)
    players["exp_surplus"] = sur0
    players["value_per_yr"] = val0
    return players, beta


# ---------------------------------------------------------------------------
def run(py, panel, vcoef, years, test_from, outdir):
    players, beta = player_surplus(py, panel, vcoef, years)
    n = len(players)
    neg = (players["exp_surplus"] < 0).mean()
    print(f"  players: {n}  |  hazard pick coef: {beta['pick_pct_std']:+.3f}  "
          f"(positive = later picks exit faster)")
    print(f"  share with negative expected surplus: {neg:.3f}")
    print(f"  total expected surplus (cap-share-years): {players['exp_surplus'].sum():.2f}")

    # shift to non-negative for the Lorenz Gini if a few negatives exist
    s = players["exp_surplus"].values
    shift = 0.0
    if s.min() < 0:
        shift = -s.min()
        print(f"  note: shifting surplus by +{shift:.4f} for the Lorenz Gini "
              f"(non-negativity); concentration curve uses raw surplus.")
    s_nn = s + shift

    # ---- 1. Lorenz + Gini of surplus ----
    lp, ls, gini = lorenz(s_nn)
    print(f"\n  Lorenz Gini of expected surplus across slots: {gini:.3f}")

    # ---- 2. Concentration ordered by draft pick (overall) ----
    cp, cs, C = concentration(s, players["pick"].values)
    direction = "above" if C > 0 else "below"
    print(f"  Concentration coefficient (ordered by pick): {C:+.3f}  "
          f"(curve {direction} the diagonal)")
    if C < 0:
        print("    -> top picks capture LESS than a proportional share of surplus: "
              "the Loser's Curse as a distributional statement.")

    # top-share readouts from the concentration curve
    for frac in (0.10, 0.25, 0.50):
        share = np.interp(frac, cp, cs)
        print(f"    top {int(frac*100):>2}% of picks capture {share*100:5.1f}% of total surplus")

    # ---- 3. Concentration curves by position group + crossing check ----
    curve_rows = []
    g, sgrid = thin(cp, cs); 
    for gg, yy in zip(g, sgrid):
        curve_rows.append({"group": "ALL", "cum_share_picks": gg, "cum_share_surplus": yy})
    summary_rows = [{"group": "ALL", "n": n, "gini_surplus": gini,
                     "concentration_coef": C,
                     "total_surplus": float(players["exp_surplus"].sum())}]
    pos_curves = {}
    for pos in sorted(players["pos_group"].unique()):
        sub = players[players["pos_group"] == pos]
        if len(sub) < 40:
            continue
        cpp, csp, Cp = concentration(sub["exp_surplus"].values, sub["pick"].values)
        gp, sgp = thin(cpp, csp)
        pos_curves[pos] = (gp, sgp)
        for gg, yy in zip(gp, sgp):
            curve_rows.append({"group": pos, "cum_share_picks": gg, "cum_share_surplus": yy})
        _, _, ginip = lorenz(sub["exp_surplus"].values - min(0, sub["exp_surplus"].min()))
        summary_rows.append({"group": pos, "n": len(sub), "gini_surplus": ginip,
                             "concentration_coef": Cp,
                             "total_surplus": float(sub["exp_surplus"].sum())})

    # crossing detection among position concentration curves
    print("\n  Concentration coefficient by position (ordered by pick):")
    for r in sorted([s for s in summary_rows if s["group"] != "ALL"],
                    key=lambda d: d["concentration_coef"]):
        print(f"    {r['group']:<7} C = {r['concentration_coef']:+.3f}  (n={r['n']})")
    crossings = detect_crossings(pos_curves)
    if crossings:
        print("\n  Position curve crossings (ranking ambiguity, same caveat as ROC/Lorenz):")
        for a, b, x in crossings:
            print(f"    {a} and {b} cross near cumulative-pick share {x:.2f}")
    else:
        print("\n  Position concentration curves are nested: ranking by concentration "
              "is unambiguous (no material crossings).")

    # ---- premium vs non-premium tier comparison (headline crossing test) ----
    PREMIUM = {"QB", "WR_TE", "OL", "DL"}
    players["tier"] = np.where(players["pos_group"].isin(PREMIUM),
                               "premium", "non_premium")
    tier_curves = {}
    print("\n  Tier concentration (premium = QB, WR_TE, OL, DL):")
    for tier in ["premium", "non_premium"]:
        sub = players[players["tier"] == tier]
        ct, cst, Ct = concentration(sub["exp_surplus"].values, sub["pick"].values)
        gt, sgt = thin(ct, cst)
        tier_curves[tier] = (gt, sgt)
        for gg, yy in zip(gt, sgt):
            curve_rows.append({"group": tier, "cum_share_picks": gg, "cum_share_surplus": yy})
        summary_rows.append({"group": tier, "n": len(sub), "gini_surplus": np.nan,
                             "concentration_coef": Ct,
                             "total_surplus": float(sub["exp_surplus"].sum())})
        print(f"    {tier:<12} C = {Ct:+.3f}  (n={len(sub)})")
    gp, yp = tier_curves["premium"]; gn, yn = tier_curves["non_premium"]
    diff = yp - yn
    interior = (gp > 0.05) & (gp < 0.95)
    sign_change = np.where(np.diff(np.sign(diff[interior])) != 0)[0]
    maxgap = float(np.max(np.abs(diff)))
    if len(sign_change) > 0:
        print(f"    the two tier curves CROSS: which tier concentrates surplus more "
              f"toward its top picks is ambiguous (max vertical gap {maxgap:.3f}).")
    else:
        lead = "premium" if diff[len(diff)//2] > 0 else "non_premium"
        print(f"    no crossing: the {lead} curve lies above throughout "
              f"(max vertical gap {maxgap:.3f}), ranking unambiguous.")

    # ---- 4. Hazard CAP curve and the 2*AUC-1 bridge ----
    t_levels = sorted([t for t in py["t"].dropna().unique() if 1 <= t <= 12])
    train = py[py["cohort_year"] < test_from]
    test = py[py["cohort_year"] >= test_from].copy()
    b2 = fit_logit(hazard_design(train, t_levels), train["y"])
    Xte = hazard_design(test, t_levels)
    risk = sigmoid(Xte.to_numpy(float) @ b2.reindex(Xte.columns).fillna(0.0).values)
    auc = roc_auc_score(test["y"].values, risk)
    capp, capc, cap_gini = cap_curve(test["y"].values, risk)
    bridge = 2 * auc - 1
    print(f"\n  Hazard CAP on forward holdout: AUC = {auc:.4f}")
    print(f"    accuracy ratio from CAP area = {cap_gini:.4f}")
    print(f"    2*AUC - 1 bridge            = {bridge:.4f}  "
          f"(match: {'OK' if abs(cap_gini - bridge) < 0.02 else 'CHECK'})")

    # ---- write tidy outputs ----
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(curve_rows).to_csv(outdir / "surplus_concentration_curve.csv", index=False)
    lg, lsd = thin(lp, ls)
    pd.DataFrame({"cum_share_pop": lg, "cum_share_surplus_sorted": lsd}).to_csv(
        outdir / "surplus_lorenz_curve.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(outdir / "concentration_summary.csv", index=False)
    cg, cc = thin(capp, capc)
    capdf = pd.DataFrame({"cum_share_pop": cg, "cum_share_exits": cc})
    capdf["auc"] = auc; capdf["accuracy_ratio_cap"] = cap_gini; capdf["bridge_2auc_minus_1"] = bridge
    capdf.to_csv(outdir / "hazard_cap_curve.csv", index=False)
    for f in ["surplus_concentration_curve.csv", "surplus_lorenz_curve.csv",
              "concentration_summary.csv", "hazard_cap_curve.csv"]:
        print(f"  Saved: {outdir / f}")
    return players, summary_rows


def detect_crossings(pos_curves):
    """Find pairs of position concentration curves that cross on the common grid."""
    out = []
    keys = list(pos_curves.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            ga, ya = pos_curves[a]; gb, yb = pos_curves[b]
            d = ya - yb
            sign = np.sign(d)
            chg = np.where(np.diff(sign) != 0)[0]
            # ignore the forced shared endpoints at 0 and 1
            interior = [k for k in chg if 0.10 < ga[k] < 0.90 and abs(d[k]) > 0.01]
            if interior:
                out.append((a, b, float(ga[interior[0]])))
    return out


# ---------------------------------------------------------------------------
def synthetic(seed=4):
    """Loser's Curse baked in: value declines gently with pick, cost declines
    steeply at the very top, so per-pick surplus humps in the early-middle and the
    concentration coefficient ordered by pick is negative (top picks capture less)."""
    rng = np.random.default_rng(seed)
    rows_py, rows_pan = [], []
    pid = 0
    for cohort in range(2011, 2021):
        for pick in range(1, 257):
            pid += 1
            rank = (pick - 1) / 255.0
            pps = (pick - 128) / 74.0
            pos = POS[pick % len(POS)]
            base_h = 0.10 + 0.18 * rank
            alive = True
            for t in range(1, 5):
                rows_py.append({"cohort_year": cohort, "player_id": f"P{pid}",
                                "season": cohort + t - 1, "t": t,
                                "pick": pick, "pick_pct_std": pps, "pos_group": pos,
                                "y": 0})
                cost = max(0.135 * np.exp(-4.5 * rank) * (0.9 + 0.1 * t), 0.004)
                rows_pan.append({"player_id": f"P{pid}", "t": t, "cap_share": cost})
                h = min(base_h + 0.03 * (t - 1), 0.9)
                if rng.random() < h:
                    rows_py[-1]["y"] = 1
                    break
    py = pd.DataFrame(rows_py); panel = pd.DataFrame(rows_pan)
    # value floor coefficients: value declines only gently with pick, so the steep
    # top-of-draft cost dominates and surplus humps below the very top (the curse)
    vcoef = {"intercept": 0.055, "pick_pct_std": -0.006}
    for p in POS:
        if p != REF_POS:
            vcoef[f"pos_{p}"] = 0.0
    return py, panel, vcoef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year"); ap.add_argument("--panel"); ap.add_argument("--floors")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--years", type=int, default=4)
    ap.add_argument("--test-from", type=int, default=2015)
    ap.add_argument("--outdir", default="Data/Processed")
    a = ap.parse_args()

    if a.synthetic:
        print("=" * 64); print("SYNTHETIC SELF-TEST (surplus concentration and Gini)"); print("=" * 64)
        py, panel, vcoef = synthetic()
        players, summary = run(py, panel, vcoef, a.years, 2017, "/tmp/conc_selftest")
        C_all = [r["concentration_coef"] for r in summary if r["group"] == "ALL"][0]
        print("\n  VALIDATION")
        print(f"    overall concentration coef is negative (curse direction): "
              f"{'OK' if C_all < 0 else 'CHECK'} (C={C_all:+.3f})")
        return

    if not (a.person_year and a.panel and a.floors):
        sys.exit("Provide --person-year, --panel, and --floors, or use --synthetic.")

    print("=" * 64); print("SURPLUS CONCENTRATION AND GINI ACROSS DRAFT SLOTS"); print("=" * 64)
    py = pd.read_csv(a.person_year, low_memory=False)
    panel = pd.read_csv(a.panel)
    vc = pd.read_csv(a.floors)
    col = "value_cap_share" if "value_cap_share" in vc.columns else vc.columns[1]
    vcoef = dict(zip(vc["coefficient"], vc[col]))
    run(py, panel, vcoef, a.years, a.test_from, a.outdir)


if __name__ == "__main__":
    main()
