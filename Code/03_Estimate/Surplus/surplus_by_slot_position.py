"""
surplus_by_slot_position.py
===========================
Expected surplus crossed by draft slot AND position, plus a player count per cell.
Imports surplus_by_slot and reuses its fitted hazard, survival recursion, value
floors, and cost schedule; the only change is grouping by bin x position instead
of by bin, so the numbers reconcile with the headline curve by construction.
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

import surplus_by_slot as sbs


def survival_curve(beta, t_levels, pick_pct_std, pos, years):
    S = np.empty(years); alive = 1.0
    for t in range(1, years + 1):
        h = sbs.predict_h(beta, t_levels, pick_pct_std, pos, t)
        alive *= (1.0 - h); S[t - 1] = alive
    return S


def run_crossed(py, panel, vcoef, years, min_cell):
    t_levels = sorted([t for t in py["t"].dropna().unique()
                       if 1 <= t <= max(12, years)])
    beta = sbs.fit_logit(sbs.hazard_design(py, t_levels), py["y"])

    players = (py.sort_values("season").groupby("player_id")
                 .agg(pick=("pick", "first"),
                      pick_pct_std=("pick_pct_std", "first"),
                      pos_group=("pos_group", "first")).reset_index())
    players = players.dropna(subset=["pick", "pick_pct_std", "pos_group"])

    players["value"] = players.apply(
        lambda r: sbs.value_of(vcoef, r["pick_pct_std"], r["pos_group"]), axis=1)
    surv = np.vstack([survival_curve(beta, t_levels, r["pick_pct_std"],
                                     r["pos_group"], years)
                      for _, r in players.iterrows()])
    players = players.reset_index(drop=True)

    pmap = players.set_index("player_id")["pick"]
    pan = panel[panel["t"] <= years].copy()
    pan["pick"] = pan["player_id"].map(pmap)
    pan = pan.dropna(subset=["pick"])
    pan["bin"] = pd.cut(pan["pick"], sbs.PICK_BINS)
    cost_tbl = pan.groupby(["bin", "t"], observed=True)["cap_share"].mean().unstack("t")

    players["bin"] = pd.cut(players["pick"], sbs.PICK_BINS)
    rows = []
    for (b, pos), idx in players.groupby(["bin", "pos_group"],
                                         observed=True).groups.items():
        if b not in cost_tbl.index:
            continue
        ii = players.index.get_indexer(list(idx))
        val_bp = players.loc[idx, "value"].mean()
        S_bp = surv[ii].mean(axis=0)
        cost_b = np.array([cost_tbl.loc[b].get(t, np.nan) for t in range(1, years + 1)])
        cost_b = np.nan_to_num(cost_b, nan=np.nanmean(cost_b))
        exp_value = float((S_bp * val_bp).sum())
        exp_cost = float((S_bp * cost_b).sum())
        rows.append({"bin": str(b), "pos_group": pos,
                     "mid_pick": int(np.mean([b.left, b.right])),
                     "n": len(idx), "value_per_yr": round(val_bp, 4),
                     "exp_value": round(exp_value, 4), "exp_cost": round(exp_cost, 4),
                     "exp_surplus": round(exp_value - exp_cost, 4),
                     "thin": len(idx) < min_cell})
    out = pd.DataFrame(rows).sort_values(["pos_group", "mid_pick"]).reset_index(drop=True)
    return out, beta


def report(out, min_cell):
    print(f"\n  EXPECTED SURPLUS BY DRAFT SLOT x POSITION  "
          f"(cells < {min_cell} players flagged thin)\n")
    for pos in sorted(out["pos_group"].unique()):
        sub = out[out["pos_group"] == pos].sort_values("mid_pick")
        print(f"  {pos}")
        print(f"    {'slot':<14}{'n':>5}{'val/yr':>9}{'E[surplus]':>12}")
        for _, r in sub.iterrows():
            flag = "  thin" if r["thin"] else ""
            print(f"    {r['bin']:<14}{int(r['n']):>5}{r['value_per_yr']:>9.3f}"
                  f"{r['exp_surplus']:>+12.4f}{flag}")
        solid = sub[~sub["thin"]]
        if len(solid):
            pk = solid.loc[solid["exp_surplus"].idxmax()]
            print(f"    -> peaks at {pk['bin']}  (non-thin only)\n")
        else:
            print("    -> all cells thin\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year"); ap.add_argument("--panel"); ap.add_argument("--floors")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--years", type=int, default=4)
    ap.add_argument("--min-cell", type=int, default=15)
    ap.add_argument("--outdir", default="Data/Processed")
    a = ap.parse_args()

    if a.synthetic:
        print("=" * 64)
        print("SYNTHETIC SELF-TEST (surplus by slot x position)")
        print("=" * 64)
        py, panel, vcoef, _ = sbs.synthetic()
        out, _ = run_crossed(py, panel, vcoef, a.years, a.min_cell)
        report(out, a.min_cell)
        pooled, _ = sbs.run(py, panel, vcoef, a.years)
        w = (out.groupby("bin")
               .apply(lambda g: np.average(g["exp_surplus"], weights=g["n"]),
                      include_groups=False))
        print("  CHECK: weighted mean of position cells vs pooled surplus")
        print(f"    {'bin':<16}{'crossed':>10}{'pooled':>10}{'diff':>9}")
        ok = True
        for _, pr in pooled.iterrows():
            c = float(w.get(pr["bin"], np.nan))
            diff = c - pr["exp_surplus"]
            if abs(diff) > 0.02: ok = False
            print(f"    {pr['bin']:<16}{c:>10.4f}{pr['exp_surplus']:>10.4f}{diff:>+9.4f}")
        print(f"\n  reconciles with pooled curve: {'OK' if ok else 'CHECK the diffs'}")
        return

    py = pd.read_csv(a.person_year, low_memory=False)
    panel = pd.read_csv(a.panel, low_memory=False)
    vraw = pd.read_csv(a.floors, low_memory=False)
    if vraw.shape[1] == 2:
        vcoef = pd.Series(vraw.iloc[:, 1].values, index=vraw.iloc[:, 0].values)
    else:
        vcoef = vraw
    out, _ = run_crossed(py, panel, vcoef, a.years, a.min_cell)
    report(out, a.min_cell)
    if a.outdir:
        p = Path(a.outdir) / "surplus_by_slot_position.csv"
        out.to_csv(p, index=False)
        print(f"  saved {p}")


if __name__ == "__main__":
    main()
