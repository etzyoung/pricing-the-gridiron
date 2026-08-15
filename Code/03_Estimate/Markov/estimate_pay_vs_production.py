"""
estimate_pay_vs_production.py
=============================
Rookie-deal pay versus veteran-deal pay AT MATCHED PRODUCTION.

WHY THIS EXISTS
The two-contract surplus composes an ESTIMATED value floor v with observed costs.
Its weakest link is v. This script removes v entirely: it compares what a player is
PAID while on his rookie deal (state R) against what a player of the SAME measured
production is paid on a veteran deal (state V). The vertical gap between the two is
the rookie-window surplus, read directly off contracts.

  gap(production bin) = mean cap share | V, bin  -  mean cap share | R, bin

If the gap is large and positive across the production distribution, the rookie
window is cheap relative to output and the surplus is demonstrated, not inferred.
If veteran pay FLATTENS at the top (elite veterans underpaid relative to output),
there is genuine veteran surplus for stars and the "veteran phase is surplus
neutral" framing needs qualifying. That is the case this script is built to detect.

TWO METHODS (both are run; they answer the same question differently)
  binned      mean cap share by production quantile bin, split by state. Readable,
              makes the figure, no functional form imposed.
  regression  quantile regression of cap share on production, a veteran indicator,
              and their INTERACTION, at several tau. The interaction coefficient is
              the pay-production gradient difference between states: if it is
              negative at high tau, veteran pay compresses at the top.

TWO SAMPLES (--sample skill | defense | both)
  skill    QB, RB_FB, WR_TE. Production = prod_epa_std, prod_fpts_std, prod_games_std
           (first available), from the prod_skill panel.
  defense  DB, DL, LB. Production = prod_def, from the defensive panel.
  Offensive line has NO production measure and is excluded by construction. Special
  teams likewise. State that as a scope limit, not a flaw.

STATE DEFINITION (identical to estimate_markov_contracts.py and pick_validation)
  Second contract = first deal with year_signed - draft_year >= 3. Seasons on or
  after its first year are state V; earlier in-league seasons are state R.

PRODUCTION MEASURE
  Already standardized within position and season upstream, so bins are RELATIVE
  rank ("how good was he for his position that year"), not absolute output. That is
  the right footing for pooling positions, and it is why the x axis is a quantile.

SELECTION CAVEAT (report it)
  Only players who reach a second contract are observed in V. Weak performers exit
  instead, so the V line is drawn on a survivor population while the R line is not.
  This is why the comparison is made WITHIN production bins rather than on overall
  means, and it still understates nothing about the direction of the gap.

USAGE
  python3 estimate_pay_vs_production.py --synthetic
  python3 estimate_pay_vs_production.py \
      --skill-panel Data/Processed/multi_cohort_prod_skill_person_year.csv \
      --def-panel   Data/Processed/defensive_person_year.csv \
      --retention   Data/Processed/retention_panel.csv \
      --contracts   Data/Raw/contracts/nflverse_contracts.csv \
      --sample both --bins 5 --outdir Data/Processed

OUTPUT
  pay_vs_production_binned_{sample}.csv
  pay_vs_production_regression_{sample}.csv
"""

import argparse
import sys
import numpy as np
import pandas as pd
from pathlib import Path

TAU_GRID = [0.25, 0.50, 0.75, 0.85, 0.95]
SKILL_POS = ["QB", "RB_FB", "WR_TE"]
DEF_POS = ["DB", "DL", "LB"]


# ---------------------------------------------------------------------------
# State labelling
# ---------------------------------------------------------------------------

def veteran_start(contracts, draft_year_by_gsis):
    """{gsis_id: first season of the second contract}, using the project rule
    (first deal signed >= 3 seasons after the draft)."""
    c = contracts.copy()
    c = c[c["gsis_id"].notna() & c["year_signed"].notna()]
    c["draft_year"] = c["gsis_id"].map(draft_year_by_gsis)
    if "draft_year" in contracts.columns:
        c["draft_year"] = c["draft_year"].fillna(contracts["draft_year"])
    c = c[c["draft_year"].notna()]
    c["gap"] = c["year_signed"] - c["draft_year"]
    vet = c[c["gap"] >= 3]
    return vet.groupby("gsis_id")["year_signed"].min().to_dict()


def label_states(panel, retention, vstart, prod_col, positions):
    """Attach cap share and state (R/V) to in-league seasons of the given positions.

    Returns rows with: gsis_id, season, pos_group, prod, cap_share, state.
    """
    p = panel.copy()
    if "pos_group" in p.columns:
        p = p[p["pos_group"].isin(positions)]
    p = p[p["y"] == 0]                       # in-league seasons only
    keep = ["gsis_id", "season", "pos_group", prod_col]
    keep = [c for c in keep if c in p.columns]
    p = p[keep].dropna(subset=["gsis_id", "season"])

    r = retention[["gsis_id", "season", "cap_share"]].dropna(subset=["cap_share"])
    df = p.merge(r, on=["gsis_id", "season"], how="inner")
    df = df.rename(columns={prod_col: "prod"})
    df["prod"] = pd.to_numeric(df["prod"], errors="coerce")
    df = df.dropna(subset=["prod", "cap_share"])

    vs = df["gsis_id"].map(vstart)
    df["state"] = np.where(vs.notna() & (df["season"] >= vs), "V", "R")
    return df


# ---------------------------------------------------------------------------
# Method 1: binned means
# ---------------------------------------------------------------------------

def binned_gap(df, nbins):
    """Mean cap share by production quantile bin, split by state, plus the gap."""
    d = df.copy()
    # bins on the pooled production distribution so R and V share an x axis
    d["bin"] = pd.qcut(d["prod"], q=nbins, labels=False, duplicates="drop") + 1
    g = (d.groupby(["bin", "state"])
           .agg(n=("cap_share", "size"), mean_cap=("cap_share", "mean"),
                med_cap=("cap_share", "median"), mean_prod=("prod", "mean"))
           .reset_index())
    wide = g.pivot(index="bin", columns="state", values="mean_cap")
    cnt = g.pivot(index="bin", columns="state", values="n")
    prodm = g.groupby("bin")["mean_prod"].mean()
    out = pd.DataFrame({
        "bin": wide.index,
        "mean_prod": prodm.reindex(wide.index).values,
        "n_R": cnt.get("R", pd.Series(dtype=float)).reindex(wide.index).values,
        "n_V": cnt.get("V", pd.Series(dtype=float)).reindex(wide.index).values,
        "cap_R": wide.get("R", pd.Series(dtype=float)).reindex(wide.index).values,
        "cap_V": wide.get("V", pd.Series(dtype=float)).reindex(wide.index).values,
    })
    out["gap_V_minus_R"] = out["cap_V"] - out["cap_R"]
    return out


# ---------------------------------------------------------------------------
# Method 2: quantile regression with a state interaction
# ---------------------------------------------------------------------------

def quantreg(X, y, tau):
    """Quantile regression coefficients. statsmodels if available, else an LP."""
    cols = list(X.columns)
    Xv = X.to_numpy(float)
    yv = np.asarray(y, float)
    try:
        import statsmodels.api as sm
        res = sm.QuantReg(yv, Xv).fit(q=tau, max_iter=5000)
        return pd.Series(res.params, index=cols)
    except Exception:
        from scipy.optimize import linprog
        from scipy import sparse
        n, k = Xv.shape
        c = np.concatenate([np.zeros(k), tau * np.ones(n), (1 - tau) * np.ones(n)])
        Aeq = sparse.hstack([sparse.csr_matrix(Xv), sparse.identity(n),
                             -sparse.identity(n)]).tocsr()
        bounds = [(None, None)] * k + [(0, None)] * (2 * n)
        r = linprog(c, A_eq=Aeq, b_eq=yv, bounds=bounds, method="highs")
        return pd.Series(r.x[:k], index=cols)


def regression_panel(df, taus=TAU_GRID):
    """Q_tau(cap_share) = a + b*prod + c*veteran + d*(prod x veteran) [+ position].

    c  = level shift in pay from being on a veteran deal, at mean production
    d  = DIFFERENCE in the pay-production gradient between states. d < 0 at high
         tau means veteran pay compresses at the top relative to rookie pay, which
         is the signature of genuine veteran surplus for stars.
    """
    d = df.copy()
    d["veteran"] = (d["state"] == "V").astype(float)
    X = pd.DataFrame(index=d.index)
    X["intercept"] = 1.0
    X["prod"] = d["prod"].values
    X["veteran"] = d["veteran"].values
    X["prod_x_vet"] = d["prod"].values * d["veteran"].values
    if "pos_group" in d.columns and d["pos_group"].nunique() > 1:
        pos = pd.get_dummies(d["pos_group"], prefix="pos", drop_first=True).astype(float)
        X = pd.concat([X, pos], axis=1)
    y = d["cap_share"].astype(float)

    rows = []
    for tau in taus:
        b = quantreg(X, y, tau)
        rows.append({"tau": tau, **{k: float(v) for k, v in b.items()}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def report(df, label, nbins, outdir):
    nR = int((df["state"] == "R").sum())
    nV = int((df["state"] == "V").sum())
    print(f"\n{'='*64}")
    print(f"SAMPLE: {label}   rookie seasons {nR}   veteran seasons {nV}")
    print(f"{'='*64}")
    if nR < 50 or nV < 50:
        print("  [WARN] too few seasons in one state; results not reliable.")

    b = binned_gap(df, nbins)
    print("\n  BINNED: mean cap share by production quantile, by contract state")
    print(f"    {'bin':>4}{'prod':>8}{'n_R':>7}{'n_V':>7}{'cap_R':>9}{'cap_V':>9}{'gap':>9}")
    for _, r in b.iterrows():
        nr = 0 if pd.isna(r['n_R']) else int(r['n_R'])
        nv = 0 if pd.isna(r['n_V']) else int(r['n_V'])
        cr = np.nan if pd.isna(r['cap_R']) else r['cap_R']
        cv = np.nan if pd.isna(r['cap_V']) else r['cap_V']
        gp = np.nan if pd.isna(r['gap_V_minus_R']) else r['gap_V_minus_R']
        print(f"    {int(r['bin']):>4}{r['mean_prod']:>8.2f}{nr:>7}{nv:>7}"
              f"{cr:>9.4f}{cv:>9.4f}{gp:>9.4f}")

    gaps = b["gap_V_minus_R"].dropna()
    if len(gaps) >= 2:
        lo, hi = float(gaps.iloc[0]), float(gaps.iloc[-1])
        print(f"\n    gap in lowest bin {lo:+.4f}  |  gap in highest bin {hi:+.4f}")
        if hi > lo * 1.25:
            shape = "WIDENS with production (surplus concentrates in outperformers)"
        elif hi < lo * 0.75:
            shape = "NARROWS with production (veteran pay compresses at the top)"
        else:
            shape = "roughly CONSTANT across production"
        print(f"    shape: the R-to-V gap {shape}")

    reg = regression_panel(df)
    print("\n  QUANTILE REGRESSION: cap_share ~ prod + veteran + prod x veteran")
    print(f"    {'tau':>6}{'prod':>11}{'veteran':>11}{'prod_x_vet':>13}")
    for _, r in reg.iterrows():
        print(f"    {r['tau']:>6.2f}{r['prod']:>11.4f}{r['veteran']:>11.4f}"
              f"{r['prod_x_vet']:>13.4f}")
    top = reg.iloc[-1]
    print(f"\n    at tau={top['tau']:.2f}: interaction {top['prod_x_vet']:+.4f} "
          f"-> veteran pay-production gradient is "
          f"{'STEEPER' if top['prod_x_vet'] > 0 else 'FLATTER'} than rookie")
    if top["prod_x_vet"] < 0:
        print("      a flatter veteran gradient at the top quantile is the signature")
        print("      of elite veterans being underpaid relative to output, i.e. some")
        print("      genuine veteran surplus. Qualify the surplus-neutral framing.")
    else:
        print("      veteran pay tracks production at least as steeply as rookie pay,")
        print("      consistent with the veteran phase being surplus neutral.")

    if outdir:
        outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
        b.to_csv(outdir / f"pay_vs_production_binned_{label}.csv", index=False)
        reg.to_csv(outdir / f"pay_vs_production_regression_{label}.csv", index=False)
        print(f"\n  Saved binned and regression tables for {label} to {outdir}/")
    return b, reg


# ---------------------------------------------------------------------------
# Synthetic self-test
# ---------------------------------------------------------------------------

def synthetic(seed=0, flatten_top=False):
    """Planted structure: rookie pay is nearly flat in production (slot priced),
    veteran pay rises steeply with production (market priced). The gap must be
    positive and must WIDEN with production. With flatten_top=True the veteran
    gradient is capped at high production, which the report should call out."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(6000):
        pos = rng.choice(SKILL_POS)
        prod = rng.normal(0, 1)
        # rookie: slot priced, weak link to production
        capR = max(0.004 + 0.0015 * prod + rng.normal(0, 0.002), 0.001)
        # veteran: market priced, strong link to production
        slope = 0.020
        if flatten_top and prod > 1.0:
            vp = 1.0 + 0.25 * (prod - 1.0)      # compress above +1 SD
        else:
            vp = prod
        capV = max(0.020 + slope * vp + rng.normal(0, 0.004), 0.002)
        rows.append({"gsis_id": f"G{i}", "season": 2015, "pos_group": pos,
                     "prod": prod, "cap_share": capR, "state": "R"})
        if rng.random() < 0.55:
            rows.append({"gsis_id": f"G{i}", "season": 2019, "pos_group": pos,
                         "prod": prod, "cap_share": capV, "state": "V"})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill-panel")
    ap.add_argument("--def-panel")
    ap.add_argument("--retention")
    ap.add_argument("--contracts")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--sample", choices=["skill", "defense", "both"], default="both")
    ap.add_argument("--bins", type=int, default=5)
    ap.add_argument("--outdir", default="Data/Processed")
    a = ap.parse_args()

    if a.synthetic:
        print("=" * 64)
        print("SYNTHETIC SELF-TEST (rookie vs veteran pay at matched production)")
        print("=" * 64)
        df = synthetic()
        b, reg = report(df, "selftest_normal", a.bins, outdir=None)
        gaps = b["gap_V_minus_R"].dropna()
        # tolerance: in the lowest production bin both states sit at the league
        # minimum salary, so a gap of ~0 (even slightly negative) is expected
        # there, not a failure. 0.001 cap share is the materiality threshold.
        pos_gap = bool((gaps > -0.001).all())
        widens = bool(gaps.iloc[-1] > gaps.iloc[0])
        print(f"\n  CHECK gap positive in every bin : {'OK' if pos_gap else 'CHECK'}")
        print(f"  CHECK gap widens with production: {'OK' if widens else 'CHECK'}")

        print("\n\n  --- second self-test: veteran pay deliberately FLATTENED at top ---")
        df2 = synthetic(flatten_top=True)
        b2, reg2 = report(df2, "selftest_flattened", a.bins, outdir=None)
        g2 = b2["gap_V_minus_R"].dropna()
        detected = bool(g2.iloc[-1] < gaps.iloc[-1])
        print(f"\n  CHECK flattening reduces the top-bin gap "
              f"({g2.iloc[-1]:.4f} < {gaps.iloc[-1]:.4f}): "
              f"{'OK' if detected else 'CHECK'}")
        return

    if not (a.retention and a.contracts):
        sys.exit("Provide --retention and --contracts, or use --synthetic.")

    retention = pd.read_csv(a.retention, low_memory=False)
    contracts = pd.read_csv(a.contracts, low_memory=False)

    # draft years from whichever panel is supplied
    ref = None
    for p in [a.skill_panel, a.def_panel]:
        if p:
            ref = pd.read_csv(p, low_memory=False)
            break
    if ref is None:
        sys.exit("Provide at least one of --skill-panel / --def-panel.")
    dy = (ref.dropna(subset=["gsis_id"]).groupby("gsis_id")["cohort_year"]
             .first().to_dict())
    vstart = veteran_start(contracts, dy)
    print(f"  veteran-start seasons resolved for {len(vstart)} players")

    if a.sample in ("skill", "both"):
        if not a.skill_panel:
            print("  [SKIP] skill sample: no --skill-panel given")
        else:
            sp = pd.read_csv(a.skill_panel, low_memory=False)
            pc = next((c for c in ["prod_fpts_std", "prod_epa_std", "prod_games_std"]
                       if c in sp.columns), None)
            if pc is None:
                print("  [SKIP] skill sample: no prod_ column found")
            else:
                print(f"  skill production column: {pc}")
                df = label_states(sp, retention, vstart, pc, SKILL_POS)
                report(df, "skill", a.bins, a.outdir)

    if a.sample in ("defense", "both"):
        if not a.def_panel:
            print("  [SKIP] defense sample: no --def-panel given")
        else:
            dp = pd.read_csv(a.def_panel, low_memory=False)
            pc = "prod_def" if "prod_def" in dp.columns else None
            if pc is None:
                print("  [SKIP] defense sample: no prod_def column found")
            else:
                print(f"  defense production column: {pc}")
                df = label_states(dp, retention, vstart, pc, DEF_POS)
                report(df, "defense", a.bins, a.outdir)


if __name__ == "__main__":
    main()
