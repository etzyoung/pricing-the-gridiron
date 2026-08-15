"""
estimate_quantile_process.py
============================
The value floor, estimated across the whole quantile process rather than at a
single quantile. This is a clean superset of estimate_value_covariates.py: the
design, the retained-seasons sample, and the cap-share target are identical, so
the q = 0.85 column reproduces floors_cap_share.csv exactly, and the rest of the
grid traces how the conditional value distribution shifts from its lower body to
its upper tail.

Why do this. The release-based and moment-inequality routes to an upper bound are
exhausted on the post-2011 data (the V - S region is infeasible, releases
are inexpensive or repriced upward, the reconstructed ceiling is mostly invalid),
so a hard value ceiling is not identified. The upper quantile of the conditional
value distribution is the operative substitute: q = 0.85 stays the headline floor,
and q = 0.95 is read as a star-outcome upper tail, not as a hard ceiling.

Model. Value in cap-share units is w_n = x_n' beta + eta_n over retained player
seasons (exited == 0). For each quantile q in the grid,

    Q_q( cap_share | x_n ) = x_n' beta_q

is a quantile regression of the sustained cap share on x_n. The design x_n is the
intercept, position indicators (DB reference), conference indicators (ACC
reference), and the standardized pick percentile, forty time, bench, and body mass
index. Because the continuous covariates are standardized to mean zero and the
conference dummies are at their reference, the canonical floor for position p at
quantile q is the closed form

    floor_p(q) = beta_q[intercept] + beta_q[pos_p]          (DB: intercept only)

which is the floor for an average-combine player of that position, holding the
combine measures and conference at their sample means (the Recommendation-4
convention used by the surplus pipeline).

Inference. Observations are clustered by player (many seasons per player), so
standard errors come from a player-clustered (block) bootstrap that resamples
whole players with replacement, not individual rows. Naive row resampling would
understate the standard errors because it ignores the within-player dependence.
The design columns are fixed once on the full sample so every bootstrap refit
uses the same column set.

Diagnostics reported.
  - per-position retained counts, so thin upper-tail cells are visible and not
    smoothed over;
  - monotonicity of each position's floor in q (a floor should be non-decreasing
    in q; a decrease is the quantile-crossing analog of the curve-crossing point
    raised in the inequality lecture, and is flagged rather than rearranged);
  - the pick-percentile coefficient path, the value gradient on draft position,
    across the grid, since whether it steepens or flattens in the upper tail is
    the economic content of the star-outcome reading;
  - Spearman rank correlation between the canonical position floor at each q and
    the spending-based positional value index, the validity check that the floor
    ordering matches what the market pays.

USAGE:
  python3 estimate_quantile_process.py --synthetic
  python3 estimate_quantile_process.py \
      --panel Data/Processed/retention_panel.csv \
      --person-year Data/Processed/multi_cohort_person_year.csv
  python3 estimate_quantile_process.py ... --target apy_share
  python3 estimate_quantile_process.py ... --bootstrap-reps 500
  python3 estimate_quantile_process.py ... --no-bootstrap
OPTIONS:
  --quantiles 0.10,0.25,0.50,0.75,0.85,0.90,0.95
  --target cap_share        value measure: cap_share | apy_share | gtd_share
  --bootstrap-reps 300      player-clustered bootstrap reps (0 disables)
  --pos-index Data/Processed/positional_value_index.csv   for the rank check
OUTPUTS (real data, written to --outdir, default Data/Processed/):
  quantile_process_coefficients.csv     one row per coefficient per q, with CIs
  quantile_process_position_floors.csv  one row per position per q, with CIs
"""

import argparse
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path

DEFAULT_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
HEADLINE_Q = 0.85
CONT = ["pick_pct_std", "forty_std", "bench_std", "bmi_std"]


# ---------------------------------------------------------------------------
# Quantile regression: statsmodels primary, linprog fallback (matches the
# existing estimate_value_covariates.py solver path).
# ---------------------------------------------------------------------------
def quantile_fit(Xv, yv, q):
    try:
        import statsmodels.api as sm
        return np.asarray(sm.QuantReg(yv, Xv).fit(q=q, max_iter=5000).params, float)
    except Exception:
        from scipy.optimize import linprog
        from scipy import sparse
        n, k = Xv.shape
        c = np.concatenate([np.zeros(k), q * np.ones(n), (1 - q) * np.ones(n)])
        Aeq = sparse.hstack([sparse.csr_matrix(Xv),
                             sparse.identity(n), -sparse.identity(n)]).tocsr()
        bounds = [(None, None)] * k + [(0, None)] * (2 * n)
        r = linprog(c, A_eq=Aeq, b_eq=yv, bounds=bounds, method="highs")
        return r.x[:k]


def design(df, position_only=False):
    """Identical to estimate_value_covariates.design (no production terms here)."""
    X = pd.DataFrame(index=df.index)
    X["intercept"] = 1.0
    X = pd.concat([X, pd.get_dummies(df["pos_group"], prefix="pos",
                                     drop_first=True).astype(float)], axis=1)
    if not position_only:
        if "conf_group" in df:
            X = pd.concat([X, pd.get_dummies(df["conf_group"], prefix="conf",
                                             drop_first=True).astype(float)], axis=1)
        for c in CONT:
            if c in df:
                X[c] = df[c].astype(float).values
    return X


def pos_columns(cols):
    return [c for c in cols if c.startswith("pos_")]


# ---------------------------------------------------------------------------
# Canonical position floor from a coefficient vector: intercept + pos dummy,
# combine and conference held at their means (zero and reference).
# Returns a dict pos_group -> floor. The reference position (DB) is the
# intercept alone; it is recovered as the position absent from the pos_ columns.
# ---------------------------------------------------------------------------
def position_floors(beta, cols, all_positions):
    b = dict(zip(cols, beta))
    inter = b.get("intercept", 0.0)
    present = [c.replace("pos_", "") for c in cols if c.startswith("pos_")]
    ref = [p for p in all_positions if p not in present]
    out = {}
    for p in all_positions:
        out[p] = inter + (b.get(f"pos_{p}", 0.0) if p in present else 0.0)
    return out, (ref[0] if ref else None)


def spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if np.std(ra) == 0 or np.std(rb) == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------------------
def run(ret, target, grid, reps, seed, pos_index=None):
    positions = sorted(ret["pos_group"].unique())
    Xdf = design(ret).fillna(0.0)
    cols = list(Xdf.columns)
    Xv = Xdf.to_numpy(float)
    yv = ret[target].astype(float).to_numpy()
    players = ret["player_id"].to_numpy()
    pos_row = ret["pos_group"].to_numpy()

    n_ret = len(ret)
    print(f"  target: {target}  |  retained player-seasons: {n_ret}  "
          f"|  players: {pd.unique(players).size}  |  covariates: {len(cols)}")
    print(f"  quantile grid: {grid}")

    # per-position retained counts (so thin tail cells are explicit)
    cnt = ret.groupby("pos_group").size()
    print("\n  retained player-seasons by position:")
    for p in positions:
        print(f"    {p:<7} {int(cnt.get(p, 0)):>6}")

    # ---- point estimates on the full sample ----
    point = {}          # q -> beta (np array)
    for q in grid:
        point[q] = quantile_fit(Xv, yv, q)

    # ---- player-clustered bootstrap ----
    boot = {q: [] for q in grid}            # q -> list of beta arrays
    n_ok = {q: 0 for q in grid}
    if reps and reps > 0:
        rng = np.random.default_rng(seed)
        uniq = pd.unique(players)
        # precompute row indices per player for fast resampling
        idx_by_player = {pl: np.where(players == pl)[0] for pl in uniq}
        t0 = time.time()
        for r in range(reps):
            draw = rng.choice(uniq, size=uniq.size, replace=True)
            rows = np.concatenate([idx_by_player[pl] for pl in draw])
            Xb, yb = Xv[rows], yv[rows]
            for q in grid:
                try:
                    bq = quantile_fit(Xb, yb, q)
                    if np.all(np.isfinite(bq)):
                        boot[q].append(bq)
                        n_ok[q] += 1
                except Exception:
                    pass
            if (r + 1) % 50 == 0:
                el = time.time() - t0
                print(f"    bootstrap {r+1}/{reps}  ({el:.0f}s, "
                      f"{el/(r+1):.2f}s/rep)")
        print(f"  bootstrap done: {reps} reps, "
              f"min successful refits across q = {min(n_ok.values())}")

    # ---- assemble coefficient path ----
    coef_rows = []
    for q in grid:
        bmat = np.vstack(boot[q]) if boot[q] else None
        for j, name in enumerate(cols):
            est = float(point[q][j])
            if bmat is not None:
                lo, hi = np.percentile(bmat[:, j], [2.5, 97.5])
                se = float(np.std(bmat[:, j], ddof=1))
            else:
                lo = hi = se = np.nan
            coef_rows.append({"q": q, "coefficient": name, "estimate": est,
                              "ci_lo": lo, "ci_hi": hi, "boot_se": se,
                              "n_boot": n_ok[q]})
    coef_df = pd.DataFrame(coef_rows)

    # ---- canonical position floors per q (closed form from beta) ----
    floor_rows = []
    floor_point = {}    # q -> {pos: floor}
    ref_pos = None
    for q in grid:
        fp, ref_pos = position_floors(point[q], cols, positions)
        floor_point[q] = fp
        # bootstrap CI for each position floor = intercept + pos draws
        bmat = np.vstack(boot[q]) if boot[q] else None
        ci = {}
        if bmat is not None:
            bdf = pd.DataFrame(bmat, columns=cols)
            for p in positions:
                series = bdf["intercept"] + (bdf[f"pos_{p}"] if f"pos_{p}" in bdf else 0.0)
                ci[p] = np.percentile(series, [2.5, 97.5])
        for p in positions:
            lo, hi = (ci[p] if p in ci else (np.nan, np.nan))
            floor_rows.append({"q": q, "pos_group": p, "floor": fp[p],
                               "ci_lo": lo, "ci_hi": hi,
                               "n_retained": int(cnt.get(p, 0))})
    floor_df = pd.DataFrame(floor_rows)

    # ---- diagnostics ----
    print("\n  Canonical position floor by quantile (cap-share units):")
    head = "    " + f"{'pos':<7}" + "".join(f"{('q'+str(q)):>9}" for q in grid)
    print(head)
    for p in positions:
        line = f"    {p:<7}" + "".join(f"{floor_point[q][p]:>9.4f}" for q in grid)
        print(line)
    print(f"    (reference position = {ref_pos}: intercept only)")

    print("\n  Monotonicity in q (floor should be non-decreasing):")
    any_cross = False
    for p in positions:
        seq = [floor_point[q][p] for q in grid]
        drops = [(grid[i], grid[i+1]) for i in range(len(seq)-1) if seq[i+1] < seq[i] - 1e-9]
        if drops:
            any_cross = True
            print(f"    {p:<7} CROSSING at {drops}")
    if not any_cross:
        print("    all positions non-decreasing across the grid (no crossings)")

    print("\n  Pick-percentile coefficient path (value gradient on draft position):")
    pk = coef_df[coef_df["coefficient"] == "pick_pct_std"].set_index("q")
    for q in grid:
        row = pk.loc[q]
        band = (f"  [{row['ci_lo']:+.4f}, {row['ci_hi']:+.4f}]"
                if np.isfinite(row["ci_lo"]) else "")
        print(f"    q={q:<5} {row['estimate']:+.4f}{band}")

    # ---- rank-correlation check vs spending index ----
    if pos_index is not None:
        idx = pos_index.set_index("pos_group")["value_index"]
        print("\n  Spearman(canonical position floor, spending value index) by q:")
        for q in grid:
            common = [p for p in positions if p in idx.index]
            fvals = [floor_point[q][p] for p in common]
            ivals = [idx[p] for p in common]
            rho = spearman(fvals, ivals)
            print(f"    q={q:<5} rho = {rho:+.3f}  (n positions = {len(common)})")

    return coef_df, floor_df


# ---------------------------------------------------------------------------
def synthetic(seed=0):
    """Known structure: value rises with quantile, falls with pick percentile,
    QB highest. The grid should recover monotone floors and a negative pick
    coefficient at every q."""
    rng = np.random.default_rng(seed)
    positions = ["QB", "WR_TE", "DL", "DB", "LB", "RB_FB", "ST"]
    base = {"QB": 0.13, "WR_TE": 0.08, "DL": 0.075, "DB": 0.06,
            "LB": 0.055, "RB_FB": 0.045, "ST": 0.02}
    nper = {"QB": 40, "WR_TE": 150, "DL": 160, "DB": 170, "LB": 130,
            "RB_FB": 90, "ST": 30}
    rows = []
    pid = 0
    for pos in positions:
        for _ in range(nper[pos]):
            pid += 1
            pick = rng.normal(0, 1)
            w = max(base[pos] - 0.02 * pick, 0.004)
            for t in range(1, rng.integers(3, 12)):
                S = max(w * rng.uniform(0.4, 1.3), 0.003)   # spread -> quantiles bite
                rows.append({"player_id": f"P{pid:04d}", "pos_group": pos,
                             "season": 2010 + t, "t": t, "exited": 0,
                             "cap_share": S, "pick_pct_std": pick,
                             "forty_std": rng.normal(0, 1),
                             "bench_std": rng.normal(0, 1),
                             "bmi_std": rng.normal(0, 1), "conf_group": "x"})
    return pd.DataFrame(rows), base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel")
    ap.add_argument("--person-year")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--target", default="cap_share",
                    choices=["cap_share", "apy_share", "gtd_share"])
    ap.add_argument("--quantiles", default=",".join(str(q) for q in DEFAULT_GRID))
    ap.add_argument("--bootstrap-reps", type=int, default=300)
    ap.add_argument("--no-bootstrap", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pos-index", default="Data/Processed/positional_value_index.csv")
    ap.add_argument("--outdir", default="Data/Processed")
    a = ap.parse_args()

    grid = [float(x) for x in a.quantiles.split(",")]
    reps = 0 if a.no_bootstrap else a.bootstrap_reps

    if a.synthetic:
        print("=" * 64)
        print("SYNTHETIC SELF-TEST (quantile process of the value floor)")
        print("=" * 64)
        df, base = synthetic()
        coef_df, floor_df = run(df, "cap_share", grid, reps=80, seed=a.seed)
        # validation: pick coef negative at all q; floors monotone; QB top
        pk = coef_df[coef_df["coefficient"] == "pick_pct_std"]
        neg = (pk["estimate"] < 0).all()
        topq = floor_df[floor_df["q"] == max(grid)].sort_values("floor")
        qb_top = topq.iloc[-1]["pos_group"] == "QB"
        print("\n  VALIDATION")
        print(f"    pick coef negative at every q: {'OK' if neg else 'CHECK'}")
        print(f"    QB has the highest floor at q={max(grid)}: {'OK' if qb_top else 'CHECK'}")
        return

    if not (a.panel and a.person_year):
        sys.exit("Provide --panel and --person-year, or use --synthetic.")

    print("=" * 64)
    print("VALUE-FLOOR QUANTILE PROCESS")
    print("=" * 64)
    panel = pd.read_csv(a.panel)
    py = pd.read_csv(a.person_year, low_memory=False)
    cov = ["player_id", "season", "conf_group"] + CONT
    cov = [c for c in cov if c in py.columns]
    df = panel.merge(py[cov], on=["player_id", "season"], how="left")
    ret = df[df["exited"] == 0].dropna(subset=[a.target]).copy()

    pos_index = None
    p = Path(a.pos_index)
    if p.exists():
        pos_index = pd.read_csv(p)

    coef_df, floor_df = run(ret, a.target, grid, reps, a.seed, pos_index)

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cpath = outdir / f"quantile_process_coefficients_{a.target}.csv"
    fpath = outdir / f"quantile_process_position_floors_{a.target}.csv"
    coef_df.to_csv(cpath, index=False)
    floor_df.to_csv(fpath, index=False)
    print(f"\n  Saved: {cpath}")
    print(f"  Saved: {fpath}")


if __name__ == "__main__":
    main()
