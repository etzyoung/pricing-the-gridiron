"""
estimate_markov_contracts.py
============================
Three-state absorbing discrete-time Markov model of the rookie-to-veteran
contract transition.

STATES (per career season)
  R  on the rookie deal
  V  on a second (veteran) contract
  X  out of the league (absorbing)

TRANSITION MATRIX (season to season), rows sum to 1
        R      V      X
  R  [ pRR    pRV    pRX ]
  V  [  0     pVV    pVX ]
  X  [  0      0      1  ]

The R row is a multinomial (softmax) logit over {R (reference), V, X}; the V row
is a binary logit V->X. Both share the covariate design x (tenure + pick +
position). This NESTS the two-state exit hazard: collapse V into R and the R->X
column reproduces the discrete-time logit. Estimation is hand-coded Newton-Raphson
(Paarsch idiom) with a BFGS cross-check and observed-information standard errors.

CENSORING. A player still active in the last observed season contributes his
seasons as exposure but no forward transition (right-censored), exactly as in the
binary hazard. No special handling is needed (Allison 1982).

TRUNCATION / follow-up. The second contract (V) is only observable for cohorts
with enough post-rookie follow-up. The default window is cohorts
--min-cohort..--max-cohort (2011..2018): the wage-scale era with near-complete
contract coverage and at least ~4 seasons of veteran follow-up through 2024.
Cohorts after --max-cohort are dropped from the transition fit because their
second deals are not yet observable. This is the left-truncation the design must
state out loud rather than bury.

SECOND CONTRACT (identical to estimate_pick_validation.py)
  the first contract with year_signed - draft_year >= 3.
  Its first active season is the R->V boundary.

FUNDAMENTAL MATRIX. With Q = [[pRR, pRV], [0, pVV]] the transient block,
N = (I - Q)^{-1} gives, starting in R,
  E[seasons in R]           = 1 / (1 - pRR) = 1 / (pRV + pRX)
  P[ever reach V]           = pRV / (pRV + pRX)
  E[seasons in V | reached] = 1 / pVX.
When tenure enters the design the chain is time-inhomogeneous, so the script
FORWARD-ITERATES the state distribution year by year (the general form of the
same three quantities) and also prints the closed-form homogeneous version for
the slide. These feed the two-contract surplus,
  E[surplus] = E[R-seasons] * (v - c_rookie) + E[V-seasons] * (v - c_market).

USAGE
  python3 estimate_markov_contracts.py --synthetic
  python3 estimate_markov_contracts.py \
      --person-year Data/Processed/multi_cohort_person_year.csv \
      --contracts   Data/Raw/contracts/nflverse_contracts.csv \
      --min-cohort 2011 --max-cohort 2018 --outdir Data/Processed

OUTPUT (real data)
  markov_transition_coefficients.csv   R->V, R->X, V->X coefficients + SEs
  markov_fundamental_by_pick.csv       E[R], P(reach V), E[V] by pick profile
"""

import argparse
import math
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import optimize, stats as scipy_stats
from scipy.special import expit

RIDGE = 1e-4          # tiny L2 to keep sparse tenure dummies from separating
TENURE_K = 8          # tenure dummies d1..dK, seasons beyond K pooled into dK
FWD_YEARS = 12        # horizon for the forward iteration of the inhomogeneous chain


# =============================================================================
# State construction
# =============================================================================

def second_contract_start(contracts, draft_year_by_gsis):
    """First season a player is on a second (veteran) contract, keyed by gsis_id.

    Second contract = earliest contract signed at least 3 seasons after the draft
    (the estimate_pick_validation.py rule). Returns {gsis_id: v_start_season}.
    """
    c = contracts.copy()
    c = c[c["gsis_id"].notna() & c["year_signed"].notna()]
    c["draft_year"] = c["gsis_id"].map(draft_year_by_gsis)
    # fall back to the contract file's own draft_year where the panel lacks it
    if "draft_year" in contracts.columns:
        c["draft_year"] = c["draft_year"].fillna(contracts["draft_year"])
    c = c[c["draft_year"].notna()]
    c["gap"] = c["year_signed"] - c["draft_year"]
    vet = c[c["gap"] >= 3]
    v_start = vet.groupby("gsis_id")["year_signed"].min()
    return v_start.to_dict()


def build_transitions(py, contracts, min_cohort, max_cohort):
    """One row per observed season-to-season transition, with origin covariates.

    Columns added: from_state in {R, V}, to_state in {R, V, X}. Censored final
    seasons emit no row. Returns (transitions_df, x_cols).
    """
    p = py[(py["cohort_year"] >= min_cohort) & (py["cohort_year"] <= max_cohort)].copy()

    draft_year_by_gsis = (p.dropna(subset=["gsis_id"])
                           .groupby("gsis_id")["cohort_year"].first().to_dict())
    v_start = second_contract_start(contracts, draft_year_by_gsis)

    # tenure dummies d1..dK (pooled beyond K), pick, position
    p["t_cap"] = p["t"].clip(upper=TENURE_K)
    for j in range(1, TENURE_K + 1):
        p[f"d{j:02d}"] = (p["t_cap"] == j).astype(float)
    pos_cols = sorted([c for c in p.columns if c.startswith("pos_")
                       and c not in ["pos_group", "pos_OL"]])
    tenure_cols = [f"d{j:02d}" for j in range(1, TENURE_K + 1)]
    x_cols = tenure_cols + ["pick_pct_std"] + pos_cols

    rows = []
    # iterate players; a player's in-league seasons are the y == 0 rows
    key = "player_id" if "player_id" in p.columns else "gsis_id"
    for pid, g in p.groupby(key):
        g = g.sort_values("t")
        in_league = g[g["y"] == 0]
        if len(in_league) == 0:
            continue
        exited = int(in_league["censored"].iloc[0] == 0)  # event = 1 - censored
        gsis = g["gsis_id"].iloc[0]
        vs = v_start.get(gsis, None)

        seasons = in_league["season"].tolist()
        recs = in_league.to_dict("records")
        n = len(seasons)

        def state_of(season):
            return "V" if (vs is not None and season >= vs) else "R"

        for i in range(n):
            frm = state_of(seasons[i])
            origin = recs[i]
            if i < n - 1:
                to = state_of(seasons[i + 1])          # R->R, R->V, or V->V
            else:
                if not exited:
                    continue                            # right-censored: no row
                to = "X"                                # last season -> out
            rows.append({**{c: origin.get(c, 0.0) for c in x_cols},
                         "from_state": frm, "to_state": to})

    tr = pd.DataFrame(rows)
    return tr, x_cols


# =============================================================================
# Estimators: multinomial R-block, binary V-block (Newton-Raphson)
# =============================================================================

def _softmax_probs(X, bV, bX):
    eV = np.exp(X @ bV)
    eX = np.exp(X @ bX)
    D = 1.0 + eV + eX
    return (1.0 / D), (eV / D), (eX / D)      # pR, pV, pX


def fit_multinomial_R(X, yV, yX, names):
    """R-row multinomial logit over {R(ref), V, X}. NR with ridge; BFGS check.

    yV, yX are 0/1 indicators of the destination among R-origin rows.
    Returns dict with params, SEs for the V and X equations.
    """
    n, k = X.shape

    def nll_grad(theta):
        bV, bX = theta[:k], theta[k:]
        pR, pV, pX = _softmax_probs(X, bV, bX)
        ll = np.sum(yV * np.log(pV + 1e-12) + yX * np.log(pX + 1e-12)
                    + (1 - yV - yX) * np.log(pR + 1e-12))
        f = -ll / n + 0.5 * RIDGE * theta @ theta
        gV = -X.T @ (yV - pV) / n + RIDGE * bV
        gX = -X.T @ (yX - pX) / n + RIDGE * bX
        return f, np.concatenate([gV, gX])

    def info(theta):
        bV, bX = theta[:k], theta[k:]
        pR, pV, pX = _softmax_probs(X, bV, bX)
        HVV = X.T @ (X * (pV * (1 - pV))[:, None]) / n + RIDGE * np.eye(k)
        HXX = X.T @ (X * (pX * (1 - pX))[:, None]) / n + RIDGE * np.eye(k)
        HVX = -X.T @ (X * (pV * pX)[:, None]) / n
        return np.block([[HVV, HVX], [HVX.T, HXX]])

    theta = np.zeros(2 * k)
    for _ in range(200):
        f, g = nll_grad(theta)
        if math.sqrt(g @ g) < 1e-9:
            break
        H = info(theta)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        s = 1.0
        for _ in range(30):
            ft, _ = nll_grad(theta - s * step)
            if ft < f:
                break
            s *= 0.5
        theta = theta - s * step

    chk = optimize.minimize(lambda th: nll_grad(th)[0], np.zeros(2 * k),
                            jac=lambda th: nll_grad(th)[1], method="BFGS",
                            options={"maxiter": 5000, "gtol": 1e-9})
    bfgs_gap = float(np.max(np.abs(theta - chk.x)))

    cov = np.linalg.inv(info(theta) * n)
    se = np.sqrt(np.abs(np.diag(cov)))
    out = {"bfgs_gap": bfgs_gap, "V": {}, "X": {}}
    for i, nm in enumerate(names):
        out["V"][nm] = (theta[i], se[i])
        out["X"][nm] = (theta[k + i], se[k + i])
    return out


def fit_binary_VX(X, y, names):
    """V-row binary logit V->X. Newton-Raphson with ridge; observed-info SEs."""
    n, k = X.shape

    def nll_grad(b):
        z = X @ b
        h = expit(z)
        f = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * RIDGE * b @ b
        g = X.T @ (h - y) / n + RIDGE * b
        return f, g

    def info(b):
        h = expit(X @ b)
        return X.T @ (X * (h * (1 - h))[:, None]) / n + RIDGE * np.eye(k)

    b = np.zeros(k)
    for _ in range(200):
        f, g = nll_grad(b)
        if math.sqrt(g @ g) < 1e-9:
            break
        H = info(b)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        s = 1.0
        for _ in range(30):
            ft, _ = nll_grad(b - s * step)
            if ft < f:
                break
            s *= 0.5
        b = b - s * step

    cov = np.linalg.inv(info(b) * n)
    se = np.sqrt(np.abs(np.diag(cov)))
    return {nm: (b[i], se[i]) for i, nm in enumerate(names)}


# =============================================================================
# Fundamental matrix at a covariate profile
# =============================================================================

def profile_vector(x_cols, pick_std, pos=None):
    """Covariate row at a given tenure year is set separately; this returns the
    non-tenure part (pick + position) as a dict."""
    base = {c: 0.0 for c in x_cols}
    base["pick_pct_std"] = pick_std
    if pos is not None and f"pos_{pos}" in base:
        base[f"pos_{pos}"] = 1.0
    return base


def transition_probs_at(x_cols, coefsR, coefVX, base, tenure_year):
    """(pRR, pRV, pRX, pVV, pVX) at a tenure year for the given profile."""
    x = np.array([(1.0 if c == f"d{min(tenure_year, TENURE_K):02d}" else base[c])
                  for c in x_cols])
    bV = np.array([coefsR["V"][c][0] for c in x_cols])
    bX = np.array([coefsR["X"][c][0] for c in x_cols])
    eV, eX = math.exp(x @ bV), math.exp(x @ bX)
    D = 1 + eV + eX
    pRR, pRV, pRX = 1 / D, eV / D, eX / D
    bVX = np.array([coefVX[c][0] for c in x_cols])
    pVX = expit(x @ bVX)
    return pRR, pRV, pRX, (1 - pVX), pVX


def fundamental_forward(x_cols, coefsR, coefVX, base, years=FWD_YEARS):
    """Forward-iterate the inhomogeneous chain from (R at year 1). Returns
    expected seasons in R and V, and P(ever reach V)."""
    pin = {"R": 1.0, "V": 0.0, "X": 0.0}
    eR = eV = 0.0
    reachedV = 0.0
    for t in range(1, years + 1):
        eR += pin["R"]
        eV += pin["V"]
        pRR, pRV, pRX, pVV, pVX = transition_probs_at(x_cols, coefsR, coefVX, base, t)
        newV_from_R = pin["R"] * pRV
        reachedV += newV_from_R
        nxt = {
            "R": pin["R"] * pRR,
            "V": pin["R"] * pRV + pin["V"] * pVV,
            "X": pin["R"] * pRX + pin["V"] * pVX + pin["X"],
        }
        pin = nxt
    return eR, eV, reachedV


# =============================================================================
# Reporting
# =============================================================================

def run(tr, x_cols, outdir, label=""):
    names = x_cols
    Rrows = tr[tr["from_state"] == "R"]
    Vrows = tr[tr["from_state"] == "V"]
    XR = Rrows[x_cols].to_numpy(float)
    yV = (Rrows["to_state"] == "V").to_numpy(float)
    yX = (Rrows["to_state"] == "X").to_numpy(float)
    XV = Vrows[x_cols].to_numpy(float)
    yVX = (Vrows["to_state"] == "X").to_numpy(float)

    print(f"\n  R-origin rows: {len(Rrows)}  (R->V {int(yV.sum())}, "
          f"R->X {int(yX.sum())}, R->R {int(len(Rrows)-yV.sum()-yX.sum())})")
    print(f"  V-origin rows: {len(Vrows)}  (V->X {int(yVX.sum())}, "
          f"V->V {int(len(Vrows)-yVX.sum())})")

    coefsR = fit_multinomial_R(XR, yV, yX, names)
    coefVX = fit_binary_VX(XV, yVX, names)
    print(f"  multinomial NR vs BFGS max|dtheta| = {coefsR['bfgs_gap']:.2e}")

    def line(nm, est, se):
        z = est / se if se > 0 else float("nan")
        p = 2 * scipy_stats.norm.sf(abs(z)) if se > 0 else float("nan")
        sig = ("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05
               else "." if p < 0.10 else "")
        print(f"    {nm:<16}  {est:+.4f}  se {se:.4f}  OR {math.exp(est):.4f}  {sig}")

    print("\n  R -> V  (promotion to a second contract):")
    for nm in ["pick_pct_std"] + [c for c in x_cols if c.startswith("pos_")]:
        e, s = coefsR["V"][nm]; line(nm, e, s)
    print("  R -> X  (exit from the rookie deal):")
    for nm in ["pick_pct_std"] + [c for c in x_cols if c.startswith("pos_")]:
        e, s = coefsR["X"][nm]; line(nm, e, s)
    print("  V -> X  (exit from the veteran deal):")
    for nm in ["pick_pct_std"] + [c for c in x_cols if c.startswith("pos_")]:
        e, s = coefVX[nm]; line(nm, e, s)

    # Fundamental matrix at early vs late pick, reference position (OL)
    print("\n  Fundamental matrix by pick profile (position = OL reference):")
    print(f"    {'profile':<14}{'E[R-seasons]':>14}{'P(reach V)':>13}{'E[V-seasons]':>14}")
    fund_rows = []
    for tag, pick in [("early (-1.5 SD)", -1.5), ("median (0)", 0.0),
                      ("late (+1.5 SD)", 1.5)]:
        base = profile_vector(x_cols, pick, pos=None)
        eR, eV, reach = fundamental_forward(x_cols, coefsR, coefVX, base)
        print(f"    {tag:<14}{eR:>14.2f}{reach:>13.2f}{eV:>14.2f}")
        fund_rows.append({"profile": tag, "pick_pct_std": pick,
                          "E_R_seasons": eR, "P_reach_V": reach, "E_V_seasons": eV})

    if outdir:
        outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
        crows = []
        for eq, d in [("R->V", coefsR["V"]), ("R->X", coefsR["X"]), ("V->X", coefVX)]:
            for nm, (e, s) in d.items():
                crows.append({"equation": eq, "variable": nm, "estimate": e,
                              "std_err": s, "odds_ratio": math.exp(e)})
        pd.DataFrame(crows).to_csv(outdir / "markov_transition_coefficients.csv", index=False)
        pd.DataFrame(fund_rows).to_csv(outdir / "markov_fundamental_by_pick.csv", index=False)
        print(f"\n  Saved: {outdir}/markov_transition_coefficients.csv")
        print(f"  Saved: {outdir}/markov_fundamental_by_pick.csv")

    return coefsR, coefVX


# =============================================================================
# Synthetic self-test
# =============================================================================

def synthetic(seed=0):
    """Careers with KNOWN structure: later picks are likelier to exit from R and
    less likely to earn a second contract. The fit should recover pick OR > 1 on
    R->X, pick OR < 1 on R->V, and a fundamental matrix where late picks spend
    fewer seasons in R and reach V far less often."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(4000):
        pick = rng.normal(0, 1)
        entry = int(rng.integers(2011, 2019))
        vstart = None
        state = "R"
        for t in range(1, 13):
            season = entry + t - 1
            # promotion is possible only around the end of the rookie deal
            promote_logit = -3.0 - 0.9 * pick + (2.5 if t in (4, 5) else -2.0)
            exitR_logit = -2.3 + 0.7 * pick + 0.15 * t
            exitV_logit = -1.6 + 0.4 * pick + 0.2 * t
            if state == "R":
                pV = expit(promote_logit); pX = expit(exitR_logit) * (1 - pV)
                u = rng.random()
                if u < pX:
                    rows.append((pid, entry, t, season, pick, "R", "X")); break
                elif u < pX + pV:
                    rows.append((pid, entry, t, season, pick, "R", "V"))
                    state = "V"; vstart = season
                else:
                    rows.append((pid, entry, t, season, pick, "R", "R"))
            else:
                if rng.random() < expit(exitV_logit):
                    rows.append((pid, entry, t, season, pick, "V", "X")); break
                else:
                    rows.append((pid, entry, t, season, pick, "V", "V"))
    tr = pd.DataFrame(rows, columns=["pid", "entry", "t", "season", "pick_pct_std",
                                     "from_state", "to_state"])
    tr["t_cap"] = tr["t"].clip(upper=TENURE_K)
    for j in range(1, TENURE_K + 1):
        tr[f"d{j:02d}"] = (tr["t_cap"] == j).astype(float)
    x_cols = [f"d{j:02d}" for j in range(1, TENURE_K + 1)] + ["pick_pct_std"]
    return tr, x_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year")
    ap.add_argument("--contracts")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--min-cohort", type=int, default=2011)
    ap.add_argument("--max-cohort", type=int, default=2018)
    ap.add_argument("--outdir", default="Data/Processed")
    a = ap.parse_args()

    if a.synthetic:
        print("=" * 62); print("SYNTHETIC SELF-TEST (three-state contract Markov)"); print("=" * 62)
        tr, x_cols = synthetic()
        coefsR, coefVX = run(tr, x_cols, outdir=None)
        pV = coefsR["V"]["pick_pct_std"][0]
        pX = coefsR["X"]["pick_pct_std"][0]
        print("\n  Recovery check (expected signs):")
        print(f"    R->V pick coef {pV:+.3f}  expect NEGATIVE (later pick, less promotion)"
              f"   {'OK' if pV < 0 else 'CHECK'}")
        print(f"    R->X pick coef {pX:+.3f}  expect POSITIVE (later pick, more exit)"
              f"   {'OK' if pX > 0 else 'CHECK'}")
        return

    if not (a.person_year and a.contracts):
        raise SystemExit("Provide --person-year and --contracts, or use --synthetic.")
    print("=" * 62); print("THREE-STATE CONTRACT MARKOV (R -> V -> X)"); print("=" * 62)
    py = pd.read_csv(a.person_year, low_memory=False)
    contracts = pd.read_csv(a.contracts, low_memory=False)
    print(f"  panel: {len(py)} rows | cohorts {a.min_cohort}-{a.max_cohort} used for transitions")
    tr, x_cols = build_transitions(py, contracts, a.min_cohort, a.max_cohort)
    run(tr, x_cols, a.outdir)


if __name__ == "__main__":
    main()
