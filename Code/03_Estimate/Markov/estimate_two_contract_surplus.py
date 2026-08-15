"""
estimate_two_contract_surplus.py
================================
Composes the three estimated pieces into a TWO-CONTRACT surplus by draft slot,
using the Markov fundamental matrix so the surplus respects which contract a
player is on. This replaces the single-floor surplus, which applied one value
floor to every survived season and so could not distinguish cheap rookie seasons
from repriced veteran seasons.

THE FORMULA
  E[surplus_s] = E[R-seasons_s] * (v_s - c_rookie_s)      # rookie-deal surplus
               + E[V-seasons_s] * (v_s - c_market_s)      # veteran-deal surplus

  E[R-seasons_s], E[V-seasons_s]  from markov_fundamental_by_pick.csv (the Markov
                                  fundamental matrix, by pick profile)
  v_s                             per-position value floor (value_covariate_floors
                                  or positional means), in cap-share units
  c_rookie_s                      slotted rookie cap share (observed rookie cost by
                                  pick range), in cap-share units
  c_market_s                      veteran cap share the player reprices to

WHY REPORT THE TWO TERMS SEPARATELY
  v_s is the cap share a player SUSTAINS, and a team pays a veteran roughly what he
  sustains, so (v_s - c_market) is near zero BY CONSTRUCTION. That is the economic
  content, not a bug: surplus is earned on the rookie deal, where cost is slot-fixed
  below value, and it evaporates once the player reprices at market. The script
  prints the R-term and V-term separately so the rookie deal is visibly the source
  of surplus.

C_MARKET, TWO WAYS (--cmarket)
  league    one leaguewide veteran cap share (median veteran deal, pooled)
  position  veteran cap share within the player's position group
  both      (default) compute and print both, side by side, as a robustness pair.
            If the surplus RANKING across slots agrees under both, the ranking is
            not an artifact of how the veteran contract was priced.

SECOND CONTRACT (identical to estimate_pick_validation.py and the Markov script)
  first contract with year_signed - draft_year >= 3; its apy_cap_pct is the
  veteran cost, its position the group for the position-specific c_market.

USAGE
  python3 estimate_two_contract_surplus.py --synthetic
  python3 estimate_two_contract_surplus.py \
      --fundamental Data/Processed/markov_fundamental_by_pick.csv \
      --floors      Data/Processed/value_covariate_floors.csv \
      --person-year Data/Processed/multi_cohort_person_year.csv \
      --contracts   Data/Raw/contracts/nflverse_contracts.csv \
      --cmarket both --outdir Data/Processed

OUTPUT (real data)
  two_contract_surplus_league.csv
  two_contract_surplus_position.csv
"""

import argparse
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Pick profiles the Markov fundamental matrix is evaluated at. The standardized
# pick values must match the ones emitted by estimate_markov_contracts.py.
PROFILE_PICK_STD = {"early (-1.5 SD)": -1.5, "median (0)": 0.0, "late (+1.5 SD)": 1.5}

# Rookie cost by pick profile, in cap-share units. Early picks cost more. These
# are the slotted rookie cap shares; on real data they are read from the panel's
# rookie cap share, bucketed to the same profiles (see rookie_cost_from_panel).
DEFAULT_ROOKIE_COST = {"early (-1.5 SD)": 0.0180, "median (0)": 0.0070,
                       "late (+1.5 SD)": 0.0035}


def second_contracts(contracts, draft_year_by_gsis):
    """Veteran (second) contracts: first deal signed >= 3 seasons post-draft.
    Returns a frame with gsis_id, position, and veteran cap share (apy_cap_pct)."""
    c = contracts.copy()
    c = c[c["gsis_id"].notna() & c["year_signed"].notna()]
    c["draft_year"] = c["gsis_id"].map(draft_year_by_gsis)
    if "draft_year" in contracts.columns:
        c["draft_year"] = c["draft_year"].fillna(contracts["draft_year"])
    c = c[c["draft_year"].notna()]
    c["gap"] = c["year_signed"] - c["draft_year"]
    vet = (c[c["gap"] >= 3].sort_values("year_signed")
             .groupby("gsis_id", as_index=False).first())
    poscol = "position" if "position" in vet.columns else None
    keep = ["gsis_id", "apy_cap_pct"] + ([poscol] if poscol else [])
    vet = vet[keep].rename(columns={"apy_cap_pct": "vet_cap_share"})
    vet = vet.dropna(subset=["vet_cap_share"])
    return vet


def map_position_to_group(pos):
    """Collapse raw contract positions to the project's 8 groups."""
    if not isinstance(pos, str):
        return None
    p = pos.upper().strip()
    table = {
        "QB": "QB",
        "RB": "RB_FB", "FB": "RB_FB", "HB": "RB_FB",
        "WR": "WR_TE", "TE": "WR_TE",
        # offensive line, including left/right splits used by the contracts file
        "T": "OL", "G": "OL", "C": "OL", "OL": "OL", "OT": "OL", "OG": "OL",
        "LT": "OL", "RT": "OL", "LG": "OL", "RG": "OL", "IOL": "OL", "OC": "OL",
        # defensive line / interior / edge
        "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL", "EDGE": "DL",
        "IDL": "DL", "DED": "DL", "DEG": "DL", "ED": "DL",
        # linebackers
        "ILB": "LB", "OLB": "LB", "LB": "LB", "MLB": "LB", "EDG": "LB",
        # defensive backs, including nickel/slot labels
        "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "DB": "DB",
        "NB": "DB", "NCB": "DB", "SAF": "DB",
        # special teams
        "K": "ST", "P": "ST", "LS": "ST", "ST": "ST", "PK": "ST",
    }
    return table.get(p, None)


def cmarket_values(vet):
    """Leaguewide and position-specific veteran cap share.

    MEAN, not median. Veteran cap shares are heavily right-skewed (roughly half of
    second-contract holders are depth players on near-minimum deals ~0.004, a few
    stars sit above 0.15). The median lands in the minimum-salary pile and collapses
    every position to ~0.004, which is not a representative per-season veteran cost.
    The mean reflects the actual dollars a veteran season costs.
    """
    league = float(vet["vet_cap_share"].mean())
    by_pos = {}
    if "position" in vet.columns:
        vet = vet.assign(pos_group=vet["position"].map(map_position_to_group))
        mapped = vet.dropna(subset=["pos_group"])
        n_unmapped = int(vet["pos_group"].isna().sum())
        if n_unmapped:
            bad = sorted(vet.loc[vet["pos_group"].isna(), "position"].dropna().unique())
            print(f"  [WARN] {n_unmapped} veteran rows had unmapped position labels: {bad}")
        by_pos = mapped.groupby("pos_group")["vet_cap_share"].mean().to_dict()
    print(f"  veterans matched: {len(vet)} second-contract holders "
          f"(leaguewide mean cap share {league:.4f})")
    return league, by_pos


def floors_by_position(floors_df):
    """Position value floors v_p from value_covariate_floors.csv (intercept + pos
    dummy, reference OL). Returns {pos_group: floor}."""
    s = floors_df.set_index("coefficient")["value_cap_share"]
    intercept = float(s.get("intercept", 0.0))
    groups = ["QB", "RB_FB", "WR_TE", "OL", "DL", "LB", "DB", "ST"]
    out = {}
    for g in groups:
        key = f"pos_{g}"
        out[g] = intercept + (float(s[key]) if key in s.index else 0.0)
    return out


def rookie_cost_from_panel(py):
    """Slotted rookie cap share by pick profile, read from the panel's rookie cap
    share (cap_rookie is stored standardized; recover a share via the raw pick
    percentile bucket means where available). Falls back to DEFAULT_ROOKIE_COST."""
    # The panel carries cap_rookie_std (standardized), not the raw share, so unless
    # a raw rookie-share column is present we use the documented slotted defaults.
    for cand in ["rookie_cap_share", "cap_rookie_raw"]:
        if cand in py.columns and py[cand].notna().any():
            q = py.dropna(subset=[cand, "pick_pct_std"])
            early = q.loc[q["pick_pct_std"] <= -1.0, cand].mean()
            med = q.loc[q["pick_pct_std"].between(-0.5, 0.5), cand].mean()
            late = q.loc[q["pick_pct_std"] >= 1.0, cand].mean()
            if np.all(np.isfinite([early, med, late])):
                return {"early (-1.5 SD)": float(early), "median (0)": float(med),
                        "late (+1.5 SD)": float(late)}
    return dict(DEFAULT_ROOKIE_COST)


def compose(fund, v_by_pos, rookie_cost, c_league, c_by_pos, position):
    """Build the two-contract surplus table for one c_market mode.

    position=None -> evaluate at a representative floor (mean across groups) and
    the leaguewide c_market. Otherwise evaluate for that position group.
    """
    rows = []
    for _, r in fund.iterrows():
        prof = r["profile"]
        eR, eV = float(r["E_R_seasons"]), float(r["E_V_seasons"])
        cR = rookie_cost.get(prof, DEFAULT_ROOKIE_COST.get(prof, 0.007))
        if position is None:
            v = float(np.mean(list(v_by_pos.values())))
            cM = c_league
        else:
            v = v_by_pos.get(position, float(np.mean(list(v_by_pos.values()))))
            cM = c_by_pos.get(position, c_league)
        r_term = eR * (v - cR)
        v_term = eV * (v - cM)
        rows.append({"profile": prof, "position": position or "ALL",
                     "E_R_seasons": eR, "E_V_seasons": eV,
                     "v_floor": v, "c_rookie": cR, "c_market": cM,
                     "rookie_surplus": r_term, "veteran_surplus": v_term,
                     "total_surplus": r_term + v_term})
    return pd.DataFrame(rows)


def print_table(df, title):
    print(f"\n  {title}")
    print(f"    {'profile':<16}{'E[R]':>6}{'E[V]':>6}{'v':>8}{'c_rook':>8}"
          f"{'c_mkt':>8}{'R-surp':>9}{'V-surp':>9}{'TOTAL':>9}")
    for _, r in df.iterrows():
        print(f"    {r['profile']:<16}{r['E_R_seasons']:>6.2f}{r['E_V_seasons']:>6.2f}"
              f"{r['v_floor']:>8.3f}{r['c_rookie']:>8.3f}{r['c_market']:>8.3f}"
              f"{r['rookie_surplus']:>9.4f}{r['veteran_surplus']:>9.4f}"
              f"{r['total_surplus']:>9.4f}")


def run(fund, v_by_pos, rookie_cost, c_league, c_by_pos, mode, outdir):
    print(f"\n  value floors (cap share): "
          + ", ".join(f"{k} {v:.3f}" for k, v in sorted(v_by_pos.items())))
    print(f"  c_market leaguewide: {c_league:.3f}")
    if c_by_pos:
        print("  c_market by position: "
              + ", ".join(f"{k} {v:.3f}" for k, v in sorted(c_by_pos.items())))

    outdir = Path(outdir) if outdir else None
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)

    if mode in ("league", "both"):
        league_tab = compose(fund, v_by_pos, rookie_cost, c_league, c_by_pos, position=None)
        print_table(league_tab, "LEAGUEWIDE c_market  (representative floor, pooled veteran cost)")
        if outdir:
            league_tab.to_csv(outdir / "two_contract_surplus_league.csv", index=False)

    if mode in ("position", "both"):
        pos_tabs = []
        for pos in ["QB", "RB_FB", "WR_TE", "OL", "DL", "LB", "DB", "ST"]:
            pos_tabs.append(compose(fund, v_by_pos, rookie_cost, c_league, c_by_pos, position=pos))
        pos_all = pd.concat(pos_tabs, ignore_index=True)
        # print a compact view: total surplus by position x profile
        print("\n  POSITION-SPECIFIC c_market  (total surplus, cap-share units)")
        piv = pos_all.pivot(index="position", columns="profile", values="total_surplus")
        cols = [c for c in ["early (-1.5 SD)", "median (0)", "late (+1.5 SD)"] if c in piv.columns]
        piv = piv[cols]
        print(f"    {'position':<10}" + "".join(f"{c:>16}" for c in cols))
        for pos, r in piv.iterrows():
            print(f"    {pos:<10}" + "".join(f"{r[c]:>16.4f}" for c in cols))
        if outdir:
            pos_all.to_csv(outdir / "two_contract_surplus_position.csv", index=False)

    if mode == "both":
        print("\n  ROBUSTNESS READ: compare the slot ordering of TOTAL surplus under")
        print("  the two c_market choices. Agreement means the ranking is not an")
        print("  artifact of how the veteran contract was priced.")

    if outdir:
        print(f"\n  Saved surplus table(s) to {outdir}/")


def synthetic():
    """Fundamental matrix shaped like the real Markov output (early picks reach V
    more and hold it longer), plus plausible floors and costs. The rookie term
    should carry the surplus; the veteran term should be near zero because the
    floor and the veteran cost are close."""
    fund = pd.DataFrame({
        "profile": list(PROFILE_PICK_STD.keys()),
        "pick_pct_std": list(PROFILE_PICK_STD.values()),
        "E_R_seasons": [3.76, 3.29, 2.70],
        "P_reach_V":   [0.81, 0.68, 0.47],
        "E_V_seasons": [4.18, 3.00, 1.66],
    })
    v_by_pos = {"QB": 0.074, "WR_TE": 0.027, "OL": 0.032, "DL": 0.032,
                "LB": 0.026, "DB": 0.025, "RB_FB": 0.020, "ST": 0.015}
    rookie_cost = dict(DEFAULT_ROOKIE_COST)
    c_league = 0.030
    c_by_pos = {"QB": 0.070, "WR_TE": 0.030, "OL": 0.033, "DL": 0.034,
                "LB": 0.026, "DB": 0.026, "RB_FB": 0.022, "ST": 0.012}
    return fund, v_by_pos, rookie_cost, c_league, c_by_pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fundamental")
    ap.add_argument("--floors")
    ap.add_argument("--person-year")
    ap.add_argument("--contracts")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--cmarket", choices=["league", "position", "both"], default="both")
    ap.add_argument("--outdir", default="Data/Processed")
    a = ap.parse_args()

    if a.synthetic:
        print("=" * 64); print("SYNTHETIC SELF-TEST (two-contract surplus)"); print("=" * 64)
        fund, v_by_pos, rookie_cost, c_league, c_by_pos = synthetic()
        run(fund, v_by_pos, rookie_cost, c_league, c_by_pos, a.cmarket, outdir=None)
        # sanity: rookie term should exceed veteran term for the median profile
        med = compose(fund, v_by_pos, rookie_cost, c_league, c_by_pos, position=None)
        m = med[med["profile"] == "median (0)"].iloc[0]
        print("\n  CHECK: rookie surplus is the larger term at the median profile: "
              f"{'OK' if abs(m['rookie_surplus']) >= abs(m['veteran_surplus']) else 'CHECK'}")
        print(f"    rookie_surplus {m['rookie_surplus']:+.4f}  vs  "
              f"veteran_surplus {m['veteran_surplus']:+.4f}")
        return

    need = [a.fundamental, a.floors, a.person_year, a.contracts]
    if not all(need):
        sys.exit("Provide --fundamental, --floors, --person-year, --contracts, or use --synthetic.")
    print("=" * 64); print("TWO-CONTRACT SURPLUS (Markov fundamental matrix composition)"); print("=" * 64)
    fund = pd.read_csv(a.fundamental)
    floors_df = pd.read_csv(a.floors)
    py = pd.read_csv(a.person_year, low_memory=False)
    contracts = pd.read_csv(a.contracts, low_memory=False)

    draft_year_by_gsis = (py.dropna(subset=["gsis_id"])
                            .groupby("gsis_id")["cohort_year"].first().to_dict())
    vet = second_contracts(contracts, draft_year_by_gsis)
    c_league, c_by_pos = cmarket_values(vet)
    v_by_pos = floors_by_position(floors_df)
    rookie_cost = rookie_cost_from_panel(py)

    run(fund, v_by_pos, rookie_cost, c_league, c_by_pos, a.cmarket, a.outdir)


if __name__ == "__main__":
    main()
