"""
estimate_moment_inequality_system.py
==========================
Value minus salary, ordered by the draft.

Model. Players are assigned to draft slots. Under homogeneous valuations a player
of position tau is worth V_tau to any club, and pays salary S_n at the draft
(the rookie cap share). Assumption: the draft sorts players by
net value, so a player drafted before another has at least as much net value:

    pick_n < pick_m   ==>   V_{tau(n)} - S_n  >=  V_{tau(m)} - S_m .

Taking the expectation over all cross-position pairs where a position-a player is
drafted before a position-b player gives one linear inequality per ordered pair:

    V_a - V_b  >=  E[ S_n - S_m | a drafted before b ]  ==  d_ab .

The expectation form is used so that a single noisy pick cannot blow up a bound,
which the all-pairs deterministic version would. Both directions exist because
positions interleave through the draft, so each pair contributes V_a - V_b >= d_ab
and, from the reverse pairs, V_a - V_b <= -d_ba. Stacking every ordered pair gives
a system that confines the position values to a region (set identification). The
values are identified only up to a common shift, so the lowest position is fixed
to zero as the numeraire and the rest are reported relative to it.

Two things this implementation will tell you honestly. If the region is non-empty,
it returns the interval for each position value. If it is empty, that is itself a
result: under the post-2011 rookie wage scale the salary S is a near-deterministic
function of the draft slot, so the salary terms are collinear with the draft order
and the two-directional inequalities conflict, which rejects the homogeneous
net-value model. In that case the script reports the minimum-violation solution
and the worst conflicting pairs, and you should also run it on the pre-2011
cohorts, where rookie salaries were negotiated and vary independently of slot,
which is the regime in which the V - S system is designed to bind.

USAGE:
  python3 estimate_moment_inequality_system.py --synthetic
  python3 estimate_moment_inequality_system.py --draft Data/Processed/draft_cross_section.csv
  python3 estimate_moment_inequality_system.py --draft Data/Processed/draft_cross_section.csv \
      --salary-col rookie_cap_share --min-pairs 30

OUTPUT (real data):
  Data/Processed/paarsch_value_region.csv
"""

import argparse
import numpy as np
import pandas as pd
from scipy.optimize import linprog


# ---------------------------------------------------------------------------
# Expectation-form pairwise gaps d_ab = E[S_a - S_b | a drafted before b]
# ---------------------------------------------------------------------------
def pairwise_gaps(types, picks, salary, min_pairs):
    cats = sorted(set(types))
    types = np.asarray(types); picks = np.asarray(picks, float); salary = np.asarray(salary, float)
    d = {}
    counts = {}
    for a in cats:
        ia = types == a; pa = picks[ia]; sa = salary[ia]
        for b in cats:
            if a == b:
                continue
            ib = types == b; pb = picks[ib]; sb = salary[ib]
            if pa.size == 0 or pb.size == 0:
                continue
            mask = pa[:, None] < pb[None, :]          # a drafted before b
            cnt = int(mask.sum())
            counts[(a, b)] = cnt
            if cnt < min_pairs:
                continue
            sum_sa = float((sa[:, None] * mask).sum())
            sum_sb = float((sb[None, :] * mask).sum())
            d[(a, b)] = (sum_sa - sum_sb) / cnt
    return cats, d, counts


# ---------------------------------------------------------------------------
# Feasible region via LP; minimum-violation fallback if empty
# ---------------------------------------------------------------------------
def solve_region(cats, d, numeraire, vmax=0.6):
    K = len(cats); idx = {c: i for i, c in enumerate(cats)}
    A, b = [], []
    for (a, bb), dab in d.items():
        row = np.zeros(K); row[idx[bb]] = 1.0; row[idx[a]] = -1.0     # V_a - V_b >= d  ->  V_b - V_a <= -d
        A.append(row); b.append(-dab)
    A = np.array(A); b = np.array(b)
    bounds = [(0.0, 0.0) if c == numeraire else (0.0, vmax) for c in cats]

    # Feasibility check
    feas = linprog(np.zeros(K), A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if feas.success:
        lo = np.full(K, np.nan); hi = np.full(K, np.nan)
        for k in range(K):
            c = np.zeros(K); c[k] = 1.0
            rmin = linprog(c,  A_ub=A, b_ub=b, bounds=bounds, method="highs")
            rmax = linprog(-c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
            if rmin.success: lo[k] = rmin.x[k]
            if rmax.success: hi[k] = rmax.x[k]
        return True, lo, hi, None

    # Minimum-violation: V_a - V_b + s_ab >= d_ab, s >= 0, minimize sum s
    m = len(b)
    # vars: [V (K), s (m)] ; constraint: V_b - V_a - s_ab <= -d_ab
    A2 = np.zeros((m, K + m))
    A2[:, :K] = A
    for r in range(m):
        A2[r, K + r] = -1.0
    bounds2 = [(0.0, 0.0) if c == numeraire else (0.0, vmax) for c in cats] + [(0.0, None)] * m
    cobj = np.concatenate([np.zeros(K), np.ones(m)])
    r = linprog(cobj, A_ub=A2, b_ub=b, bounds=bounds2, method="highs")
    Vstar = r.x[:K] if r.success else np.full(K, np.nan)
    slacks = r.x[K:] if r.success else np.full(m, np.nan)
    # worst conflicting pairs
    pairs = list(d.keys())
    order = np.argsort(-slacks) if r.success else []
    worst = [(pairs[i], float(slacks[i])) for i in order[:5] if slacks[i] > 1e-6]
    return False, Vstar, Vstar, worst


# ---------------------------------------------------------------------------
def report(cats, counts, d, feasible, lo, hi, worst, draft_order_pick):
    print("\nMean draft pick by position (earliest first):")
    for c in sorted(draft_order_pick, key=lambda k: draft_order_pick[k]):
        print(f"    {c:<7}  {draft_order_pick[c]:6.1f}")

    if feasible:
        print("\nIdentified region for position value (cap share, relative to numeraire):")
        print(f"    {'pos':<7}  {'V_lo':>7}  {'V_hi':>7}")
        for i, c in enumerate(cats):
            print(f"    {c:<7}  {lo[i]:7.3f}  {hi[i]:7.3f}")
    else:
        print("\n  [EMPTY IDENTIFIED SET] The V - S inequalities conflict, so no single")
        print("  value per position satisfies them. Under the rookie wage scale this is")
        print("  expected: salary is collinear with draft slot, so the net-value ordering")
        print("  is internally contradictory. Reporting the minimum-violation solution:")
        print(f"    {'pos':<7}  {'V*':>7}")
        for i, c in enumerate(cats):
            print(f"    {c:<7}  {lo[i]:7.3f}")
        if worst:
            print("  Worst conflicting position pairs (a before b, with violation):")
            for (a, b), s in worst:
                print(f"    {a:>6} before {b:<6}  violation {s:.3f}  (d_ab = {d[(a,b)]:+.3f})")
        print("  Next: run on pre-2011 cohorts, where negotiated rookie salaries vary")
        print("  independently of slot and the system can bind.")


# ---------------------------------------------------------------------------
# Synthetic self-test. Favorable regime: exact homogeneity (no idiosyncratic
# value), salary varies independently of value, draft sorts by V - S. The region
# should bracket the true value gaps. A second pass with slot-deterministic
# salary shows the rookie-scale degeneracy.
# ---------------------------------------------------------------------------
def synthetic(regime="negotiated", seed=0):
    rng = np.random.default_rng(seed)
    cats = ["QB", "WR", "DL", "DB", "LB", "ST"]
    Vt = {"QB": 0.16, "WR": 0.11, "DL": 0.10, "DB": 0.085, "LB": 0.065, "ST": 0.02}
    nper = {"QB": 50, "WR": 180, "DL": 200, "DB": 210, "LB": 170, "ST": 40}
    rows = []
    for c in cats:
        for _ in range(nper[c]):
            v = Vt[c]                                  # exact homogeneity
            if regime == "negotiated":
                S = rng.uniform(0.0, 0.12)             # salary independent of value
            else:                                      # rookie scale: salary from slot later
                S = None
            rows.append([c, v, S])
    df = pd.DataFrame(rows, columns=["pos", "v", "S"])
    if regime == "rookie":
        # draft by gross value (+ noise), then salary is a deterministic function of slot
        df["key"] = df["v"] + rng.normal(0, 0.005, len(df))
        df = df.sort_values("key", ascending=False).reset_index(drop=True)
        df["pick"] = np.arange(1, len(df) + 1)
        df["S"] = 0.12 * np.exp(-df["pick"] / 120.0)   # salary falls smoothly with slot
    else:
        df["net"] = df["v"] - df["S"] + rng.normal(0, 0.002, len(df))
        df = df.sort_values("net", ascending=False).reset_index(drop=True)
        df["pick"] = np.arange(1, len(df) + 1)
    return df, Vt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", type=str, default=None)
    ap.add_argument("--salary-col", type=str, default="rookie_cap_share")
    ap.add_argument("--pos-col", type=str, default="pos_group")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--regime", choices=["negotiated", "rookie"], default="negotiated")
    ap.add_argument("--min-pairs", type=int, default=30)
    args = ap.parse_args()

    if args.synthetic:
        df, Vt = synthetic(regime=args.regime)
        types = df["pos"].to_numpy(); picks = df["pick"].to_numpy(); salary = df["S"].to_numpy()
        print("=" * 60); print(f"SYNTHETIC SELF-TEST (regime = {args.regime})"); print("=" * 60)
    else:
        if not args.draft:
            raise SystemExit("Provide --draft, or use --synthetic.")
        df = pd.read_csv(args.draft).dropna(subset=[args.salary_col, args.pos_col, "pick"])
        types = df[args.pos_col].to_numpy()
        picks = df["pick"].to_numpy()
        salary = df[args.salary_col].to_numpy()
        Vt = None
        print("=" * 60); print("PAARSCH V - S SYSTEM (identified region)"); print("=" * 60)
        print(f"  {len(df)} drafted players, salary = {args.salary_col}")

    cats, d, counts = pairwise_gaps(types, picks, salary, args.min_pairs)
    mean_pick = {c: float(np.mean(picks[types == c])) for c in cats}
    numeraire = max(mean_pick, key=lambda c: mean_pick[c])     # latest-drafted = numeraire (value 0)
    feasible, lo, hi, worst = solve_region(cats, d, numeraire)
    report(cats, counts, d, feasible, lo, hi, worst, mean_pick)

    if Vt is not None:
        # express truth relative to the numeraire and check bracketing
        base = Vt[numeraire]
        print("\nValidation (truth shifted to numeraire; in region?):")
        ok = 0
        for i, c in enumerate(cats):
            t = Vt[c] - base
            if feasible and np.isfinite(lo[i]) and np.isfinite(hi[i]):
                inside = lo[i] - 1e-6 <= t <= hi[i] + 1e-6
                ok += inside
                print(f"    {c:<7}  truth {t:7.3f}   region [{lo[i]:7.3f}, {hi[i]:7.3f}]   {'OK' if inside else 'MISS'}")
            else:
                print(f"    {c:<7}  truth {t:7.3f}   (no region; min-violation V* {lo[i]:7.3f})")
        if feasible:
            print(f"\n    bracketed {ok}/{len(cats)}")
    else:
        out = pd.DataFrame({"pos_group": cats,
                            "V_lo": lo, "V_hi": hi,
                            "mean_pick": [mean_pick[c] for c in cats],
                            "feasible": feasible})
        out.to_csv("Data/Processed/paarsch_value_region.csv", index=False)
        print("\n  Saved: Data/Processed/paarsch_value_region.csv")


if __name__ == "__main__":
    main()
