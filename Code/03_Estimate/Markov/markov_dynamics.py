"""
markov_dynamics.py
==================
Reads the fitted three-state contract chain and unfreezes it: instead of one
time-homogeneous transition matrix, it reports the chain SEASON BY SEASON, which is
what the tenure dummies in estimate_markov_contracts.py were estimated for.

It reuses the fitted model from estimate_markov_contracts.py directly, so the
numbers are identical to what that script produced; nothing is re-estimated.

WHAT IT PRODUCES, per pick profile (early / median / late):

  1  transition probabilities by career season t
       p_RR, p_RV, p_RX at each t, and p_VV, p_VX at each t
       -> shows promotion (p_RV) is ~0 in years 1-3 and spikes at 4-5

  2  promotion hazard by tenure
       P(promoted in season t | still on the rookie deal at t)
       -> the cleanest "second contracts happen at year 4-5" object

  3  state occupancy over time
       fraction of the cohort in R, V, X at each season
       -> the rookie band draining into the veteran band or the exit band

  4  expected seasons per state (the fundamental matrix, per profile)
       E[R], E[V], and career length E[R]+E[V]

  5  tenure distributions, not just means
       median and quartiles of rookie-deal tenure and of career length

  6  conditional life expectancy
       expected veteran seasons GIVEN a second contract is reached

USAGE
  python3 markov_dynamics.py --synthetic          # self-test the engine
  python3 markov_dynamics.py \
      --person-year Data/Processed/multi_cohort_person_year.csv \
      --contracts   Data/Raw/contracts/nflverse_contracts.csv \
      --min-cohort 2011 --max-cohort 2018 --outdir Data/Processed
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

import estimate_markov_contracts as mk

# Use the SAME horizon as the estimator, so the fundamental-matrix numbers here
# match markov_fundamental_by_pick.csv exactly. Redefining it separately is what
# made E[V] disagree (12 vs 15 seasons of forward iteration).
HORIZON = mk.FWD_YEARS
TENURE_CAP = mk.TENURE_K       # beyond this season the fitted probabilities freeze
PROFILES = [("early", -1.5), ("median", 0.0), ("late", 1.5)]


def per_season_transitions(x_cols, coefsR, coefVX, base, horizon=HORIZON):
    """Transition probabilities at each career season t."""
    rows = []
    for t in range(1, horizon + 1):
        pRR, pRV, pRX, pVV, pVX = mk.transition_probs_at(
            x_cols, coefsR, coefVX, base, t)
        rows.append({"t": t, "p_RR": pRR, "p_RV": pRV, "p_RX": pRX,
                     "p_VV": pVV, "p_VX": pVX})
    return pd.DataFrame(rows)


def occupancy_and_moments(trans):
    """Forward-iterate the state distribution from (R at season 1).

    Returns the occupancy path plus derived moments: expected seasons in each
    state, career length, probability of ever reaching V, and the season-by-season
    promotion and exit flows used for the tenure distributions.
    """
    occ = []
    pin = {"R": 1.0, "V": 0.0, "X": 0.0}
    eR = eV = 0.0
    eV_capped = 0.0        # veteran-seasons accrued at or before the tenure cap
    reachedV = 0.0
    # distribution of the season in which the rookie deal ends (promotion or exit)
    leave_R_season = {}
    # distribution of the season a player is absorbed (career length)
    absorb_season = {}
    prev_absorbed = 0.0

    for _, r in trans.iterrows():
        t = int(r["t"])
        occ.append({"t": t, "in_R": pin["R"], "in_V": pin["V"], "in_X": pin["X"]})
        eR += pin["R"]
        eV += pin["V"]
        if t <= TENURE_CAP:
            eV_capped += pin["V"]

        promoted = pin["R"] * r["p_RV"]
        exited_R = pin["R"] * r["p_RX"]
        exited_V = pin["V"] * r["p_VX"]
        reachedV += promoted
        leave_R_season[t] = promoted + exited_R
        newly_absorbed = (pin["X"] + exited_R + exited_V) - prev_absorbed
        absorb_season[t] = max(newly_absorbed, 0.0)
        prev_absorbed = pin["X"] + exited_R + exited_V

        nxt = {
            "R": pin["R"] * r["p_RR"],
            "V": pin["R"] * r["p_RV"] + pin["V"] * r["p_VV"],
            "X": pin["X"] + exited_R + exited_V,
        }
        pin = nxt

    occ = pd.DataFrame(occ)
    # share of veteran-seasons that comes from the frozen tail past the cap. If this
    # is large, E[V] leans on extrapolation of the year-cap dummy, not on estimated
    # dynamics, and should be reported with that caveat.
    frozen_share = (eV - eV_capped) / eV if eV > 1e-9 else 0.0
    moments = {
        "E_R_seasons": eR,
        "E_V_seasons": eV,
        "E_V_through_cap": eV_capped,
        "E_V_frozen_tail": eV - eV_capped,
        "frozen_tail_share": frozen_share,
        "E_career": eR + eV,
        "P_reach_V": reachedV,
        "E_V_given_reached": (eV / reachedV) if reachedV > 1e-9 else float("nan"),
    }
    return occ, moments, leave_R_season, absorb_season


def promotion_hazard(trans):
    """P(promoted in season t | still on the rookie deal at the start of t).

    That is exactly p_RV(t), the promotion column of the per-season matrix; kept as
    its own object because it is the cleanest 'when do second contracts happen'
    curve to plot.
    """
    return trans[["t", "p_RV"]].rename(columns={"p_RV": "promotion_hazard"})


def quantiles_from_dist(season_mass):
    """Given {season: probability mass}, return the median and quartiles.

    Mass need not sum to one (right-censoring leaves some players unabsorbed inside
    the horizon); quantiles are reported only where the cumulative mass reaches
    them, else NaN.
    """
    items = sorted(season_mass.items())
    total = sum(m for _, m in items)
    if total < 1e-9:
        return {"q25": float("nan"), "median": float("nan"), "q75": float("nan")}
    cum = 0.0
    q = {"q25": float("nan"), "median": float("nan"), "q75": float("nan")}
    for t, m in items:
        cum += m
        frac = cum / total
        if np.isnan(q["q25"]) and frac >= 0.25:
            q["q25"] = t
        if np.isnan(q["median"]) and frac >= 0.50:
            q["median"] = t
        if np.isnan(q["q75"]) and frac >= 0.75:
            q["q75"] = t
    return q


def analyse(x_cols, coefsR, coefVX, outdir):
    all_trans, all_occ, all_haz = [], [], []
    moment_rows, quantile_rows = [], []

    for name, pick in PROFILES:
        base = mk.profile_vector(x_cols, pick, pos=None)
        trans = per_season_transitions(x_cols, coefsR, coefVX, base)
        occ, moments, leaveR, absorb = occupancy_and_moments(trans)
        haz = promotion_hazard(trans)

        trans.insert(0, "profile", name)
        occ.insert(0, "profile", name)
        haz.insert(0, "profile", name)
        all_trans.append(trans)
        all_occ.append(occ)
        all_haz.append(haz)

        moment_rows.append({"profile": name, "pick_pct_std": pick, **moments})
        qR = quantiles_from_dist(leaveR)
        qC = quantiles_from_dist(absorb)
        quantile_rows.append({
            "profile": name,
            "rookie_tenure_q25": qR["q25"], "rookie_tenure_median": qR["median"],
            "rookie_tenure_q75": qR["q75"],
            "career_q25": qC["q25"], "career_median": qC["median"],
            "career_q75": qC["q75"],
        })

    trans_df = pd.concat(all_trans, ignore_index=True)
    occ_df = pd.concat(all_occ, ignore_index=True)
    haz_df = pd.concat(all_haz, ignore_index=True)
    mom_df = pd.DataFrame(moment_rows)
    qnt_df = pd.DataFrame(quantile_rows)

    # ---- print ----
    print("\n" + "=" * 70)
    print("PER-SEASON TRANSITION PROBABILITIES")
    print("=" * 70)
    for name, _ in PROFILES:
        sub = trans_df[trans_df["profile"] == name]
        print(f"\n  {name} pick")
        print(f"    {'t':>3}{'p_RR':>9}{'p_RV':>9}{'p_RX':>9}{'p_VV':>9}{'p_VX':>9}")
        for _, r in sub.iterrows():
            print(f"    {int(r['t']):>3}{r['p_RR']:>9.3f}{r['p_RV']:>9.3f}"
                  f"{r['p_RX']:>9.3f}{r['p_VV']:>9.3f}{r['p_VX']:>9.3f}")

    print("\n" + "=" * 70)
    print("PROMOTION HAZARD BY TENURE   P(reach 2nd contract in season t | on rookie deal)")
    print("=" * 70)
    piv = haz_df.pivot(index="t", columns="profile", values="promotion_hazard")
    cols = [c for c, _ in PROFILES if c in piv.columns]
    print(f"    {'t':>3}" + "".join(f"{c:>10}" for c in cols))
    for t, row in piv.iterrows():
        print(f"    {int(t):>3}" + "".join(f"{row[c]:>10.3f}" for c in cols))

    print("\n" + "=" * 70)
    print("EXPECTED SEASONS PER STATE, AND CAREER LENGTH")
    print("=" * 70)
    print(f"    {'profile':<9}{'E[R]':>8}{'E[V]':>8}{'career':>9}"
          f"{'P(V)':>8}{'E[V|V]':>9}{'tail%':>8}")
    for _, r in mom_df.iterrows():
        print(f"    {r['profile']:<9}{r['E_R_seasons']:>8.2f}{r['E_V_seasons']:>8.2f}"
              f"{r['E_career']:>9.2f}{r['P_reach_V']:>8.2f}"
              f"{r['E_V_given_reached']:>9.2f}{r['frozen_tail_share']*100:>7.0f}%")
    print(f"\n    tail% is the share of E[V] accrued after season {TENURE_CAP} (the")
    print(f"    tenure cap), where the fitted probabilities are frozen. A small")
    print(f"    tail% means E[V] rests on estimated dynamics, not extrapolation.")

    print("\n" + "=" * 70)
    print("TENURE DISTRIBUTIONS  (season, not just the mean)")
    print("=" * 70)
    print(f"    {'profile':<9}{'rookie q25':>12}{'rookie med':>12}{'rookie q75':>12}"
          f"{'career med':>12}")
    for _, r in qnt_df.iterrows():
        print(f"    {r['profile']:<9}{r['rookie_tenure_q25']:>12.0f}"
              f"{r['rookie_tenure_median']:>12.0f}{r['rookie_tenure_q75']:>12.0f}"
              f"{r['career_median']:>12.0f}")

    print("\n" + "=" * 70)
    print("STATE OCCUPANCY OVER TIME  (fraction of the cohort in each state)")
    print("=" * 70)
    for name, _ in PROFILES:
        sub = occ_df[occ_df["profile"] == name]
        print(f"\n  {name} pick")
        print(f"    {'t':>3}{'in R':>9}{'in V':>9}{'out':>9}")
        for _, r in sub.iterrows():
            print(f"    {int(r['t']):>3}{r['in_R']:>9.3f}{r['in_V']:>9.3f}{r['in_X']:>9.3f}")

    if outdir:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        trans_df.to_csv(outdir / "markov_transitions_by_season.csv", index=False)
        haz_df.to_csv(outdir / "markov_promotion_hazard.csv", index=False)
        occ_df.to_csv(outdir / "markov_occupancy_by_season.csv", index=False)
        mom_df.to_csv(outdir / "markov_moments_by_profile.csv", index=False)
        qnt_df.to_csv(outdir / "markov_tenure_quantiles.csv", index=False)
        print(f"\n  saved 5 tables to {outdir}/")


def positions_in(x_cols):
    """Positions the chain can be evaluated at: every pos_ dummy, plus the
    reference category (OL) which is the all-zeros profile."""
    pos = [c[len("pos_"):] for c in x_cols if c.startswith("pos_")]
    return ["OL"] + sorted(pos)      # OL is the dropped reference


def cell_counts_by_position(tr, x_cols):
    """How many rookie-state and veteran-state transitions actually inform each
    position. A profile evaluated on a thin cell is an extrapolation; this is the
    number that says which position curves to trust."""
    counts = {}
    R = tr[tr["from_state"] == "R"]
    V = tr[tr["from_state"] == "V"]
    for pos in positions_in(x_cols):
        col = f"pos_{pos}"
        if pos == "OL":
            # reference: rows with every position dummy at zero
            pos_dummies = [c for c in x_cols if c.startswith("pos_")]
            mR = (R[pos_dummies].sum(axis=1) == 0)
            mV = (V[pos_dummies].sum(axis=1) == 0)
        elif col in tr.columns:
            mR = R[col] == 1
            mV = V[col] == 1
        else:
            counts[pos] = (0, 0, 0)
            continue
        nR = int(mR.sum())
        nprom = int((mR & (R["to_state"] == "V")).sum())
        nV = int(mV.sum())
        counts[pos] = (nR, nprom, nV)
    return counts


def by_position(x_cols, coefsR, coefVX, counts, pick_std, outdir):
    """Expected seasons per state and promotion timing, evaluated at each position,
    holding the pick fixed. Reports cell counts so thin positions are visible."""
    rows = []
    for pos in positions_in(x_cols):
        base = mk.profile_vector(x_cols, pick_std, pos=None if pos == "OL" else pos)
        trans = per_season_transitions(x_cols, coefsR, coefVX, base)
        _, m, _, _ = occupancy_and_moments(trans)
        # peak promotion season and its hazard
        pk = int(trans.loc[trans["p_RV"].idxmax(), "t"])
        nR, nprom, nV = counts.get(pos, (0, 0, 0))
        rows.append({"position": pos, "n_rookie_rows": nR, "n_promotions": nprom,
                     "n_veteran_rows": nV,
                     "E_R_seasons": m["E_R_seasons"], "E_V_seasons": m["E_V_seasons"],
                     "E_career": m["E_career"], "P_reach_V": m["P_reach_V"],
                     "frozen_tail_share": m["frozen_tail_share"],
                     "promo_peak_season": pk})
    df = pd.DataFrame(rows).sort_values("P_reach_V", ascending=False)

    print("\n" + "=" * 74)
    print(f"BY POSITION  (pick held at {pick_std:+.1f} SD)")
    print("=" * 74)
    print(f"    {'pos':<7}{'nR':>7}{'nprom':>7}{'nV':>7}{'E[R]':>7}{'E[V]':>7}"
          f"{'career':>8}{'P(V)':>7}{'tail%':>7}")
    for _, r in df.iterrows():
        flag = "  <- thin" if r["n_promotions"] < 30 else ""
        print(f"    {r['position']:<7}{int(r['n_rookie_rows']):>7}"
              f"{int(r['n_promotions']):>7}{int(r['n_veteran_rows']):>7}"
              f"{r['E_R_seasons']:>7.2f}{r['E_V_seasons']:>7.2f}"
              f"{r['E_career']:>8.2f}{r['P_reach_V']:>7.2f}"
              f"{r['frozen_tail_share']*100:>6.0f}%{flag}")
    print("\n    nprom is the count of observed promotions behind each position.")
    print("    A position flagged thin (< 30 promotions) is an extrapolation;")
    print("    report its curve with that caveat or not at all.")

    if outdir:
        df.to_csv(Path(outdir) / "markov_by_position.csv", index=False)
        print(f"\n    saved markov_by_position.csv")
    return df


def pick_grid(x_cols, coefsR, coefVX, outdir, lo=-2.0, hi=2.0, step=0.25):
    """Expected seasons and reach-probability along a continuous pick grid, at the
    reference position. Turns the three coarse profiles into a smooth curve."""
    rows = []
    g = lo
    while g <= hi + 1e-9:
        base = mk.profile_vector(x_cols, g, pos=None)
        trans = per_season_transitions(x_cols, coefsR, coefVX, base)
        _, m, _, _ = occupancy_and_moments(trans)
        rows.append({"pick_pct_std": round(g, 3),
                     "E_R_seasons": m["E_R_seasons"], "E_V_seasons": m["E_V_seasons"],
                     "E_career": m["E_career"], "P_reach_V": m["P_reach_V"],
                     "frozen_tail_share": m["frozen_tail_share"]})
        g += step
    df = pd.DataFrame(rows)

    print("\n" + "=" * 74)
    print("PICK GRID  (reference position, continuous draft profile)")
    print("=" * 74)
    print(f"    {'pick(SD)':>9}{'E[R]':>8}{'E[V]':>8}{'career':>8}{'P(V)':>7}{'tail%':>7}")
    for _, r in df.iterrows():
        print(f"    {r['pick_pct_std']:>9.2f}{r['E_R_seasons']:>8.2f}"
              f"{r['E_V_seasons']:>8.2f}{r['E_career']:>8.2f}"
              f"{r['P_reach_V']:>7.2f}{r['frozen_tail_share']*100:>6.0f}%")
    print("\n    A later pick (higher SD) reaches a second contract less often and")
    print("    plays fewer veteran seasons. This is the fundamental-matrix result")
    print("    as a smooth curve rather than three points.")

    if outdir:
        df.to_csv(Path(outdir) / "markov_pick_grid.csv", index=False)
        print(f"\n    saved markov_pick_grid.csv")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year")
    ap.add_argument("--contracts")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--min-cohort", type=int, default=2011)
    ap.add_argument("--max-cohort", type=int, default=2018)
    ap.add_argument("--outdir", default="Data/Processed")
    ap.add_argument("--by-position", action="store_true",
                    help="also report expected seasons per state by position")
    ap.add_argument("--pick-grid", action="store_true",
                    help="also report a continuous pick-percentile curve")
    ap.add_argument("--grid-pick", type=float, default=0.0,
                    help="pick SD to hold fixed in the by-position report")
    a = ap.parse_args()

    if a.synthetic:
        print("=" * 70)
        print("SYNTHETIC SELF-TEST: reuse the markov engine, derive dynamics")
        print("=" * 70)
        tr, x_cols = mk.synthetic()
        Rrows = tr[tr["from_state"] == "R"]
        Vrows = tr[tr["from_state"] == "V"]
        coefsR = mk.fit_multinomial_R(
            Rrows[x_cols].to_numpy(float),
            (Rrows["to_state"] == "V").to_numpy(float),
            (Rrows["to_state"] == "X").to_numpy(float), x_cols)
        coefVX = mk.fit_binary_VX(
            Vrows[x_cols].to_numpy(float),
            (Vrows["to_state"] == "X").to_numpy(float), x_cols)
        analyse(x_cols, coefsR, coefVX, outdir=None)
        if a.by_position:
            counts = cell_counts_by_position(tr, x_cols)
            by_position(x_cols, coefsR, coefVX, counts, a.grid_pick, outdir=None)
        if a.pick_grid:
            pick_grid(x_cols, coefsR, coefVX, outdir=None)
        # sanity: promotion hazard should peak at t=4 or 5 in the planted DGP
        base = mk.profile_vector(x_cols, 0.0)
        trans = per_season_transitions(x_cols, coefsR, coefVX, base)
        peak_t = int(trans.loc[trans["p_RV"].idxmax(), "t"])
        print(f"\n  CHECK: promotion hazard peaks at t={peak_t} "
              f"(planted spike at t=4-5): {'OK' if peak_t in (4, 5) else 'CHECK'}")
        return

    if not (a.person_year and a.contracts):
        raise SystemExit("Provide --person-year and --contracts, or use --synthetic.")
    py = pd.read_csv(a.person_year, low_memory=False)
    contracts = pd.read_csv(a.contracts, low_memory=False)
    tr, x_cols = mk.build_transitions(py, contracts, a.min_cohort, a.max_cohort)
    Rrows = tr[tr["from_state"] == "R"]
    Vrows = tr[tr["from_state"] == "V"]
    coefsR = mk.fit_multinomial_R(
        Rrows[x_cols].to_numpy(float),
        (Rrows["to_state"] == "V").to_numpy(float),
        (Rrows["to_state"] == "X").to_numpy(float), x_cols)
    coefVX = mk.fit_binary_VX(
        Vrows[x_cols].to_numpy(float),
        (Vrows["to_state"] == "X").to_numpy(float), x_cols)
    analyse(x_cols, coefsR, coefVX, a.outdir)
    if a.by_position:
        counts = cell_counts_by_position(tr, x_cols)
        by_position(x_cols, coefsR, coefVX, counts, a.grid_pick, a.outdir)
    if a.pick_grid:
        pick_grid(x_cols, coefsR, coefVX, a.outdir)


if __name__ == "__main__":
    main()
