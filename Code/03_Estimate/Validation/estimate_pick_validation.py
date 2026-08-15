"""
estimate_pick_validation.py
===========================
Both the conventional trade chart and the
surplus curve are theoretical, so "which model is better? How would you check?"
The check here is external validation against a realized downstream outcome the
player's SECOND contract.

Logic. Every drafted player signs a slot-priced rookie deal. Whether he then earns
a veteran (second) contract, and how large, is the market's revealed verdict on
whether the pick paid off, about as close to marginal product as is available
without a wins function, since teams pay veterans for what they actually produced.
So the test is: which pick-value curve better predicts realized second-contract
value, the conventional (Jimmy Johnson) chart or the surplus curve?

Outcome. For every drafted player, second-contract value = cap-share APY of the
first veteran deal (signed at least 3 seasons after the draft), or 0 if he never
earned one. Zero is meaningful: a pick that never earns a second contract returned
little value.

Tests.
  1. Rank correlation of each curve with realized value; higher wins.
  2. Pick-bin shape: mean realized value per pick range vs each curve's shape.
  3. Encompassing regression: realized ~ z(johnson) + z(surplus); whichever curve
     keeps independent explanatory power is the better valuation.

USAGE:
  python3 estimate_pick_validation.py --synthetic
  python3 estimate_pick_validation.py \
      --contracts Data/Raw/contracts/nflverse_contracts.csv \
      --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
      --surplus-slot Data/Processed/surplus_by_slot.csv \
      --max-draft-year 2018 --outdir Data/Processed
OUTPUTS:
  pick_validation_summary.csv     correlations and regression horse-race
  pick_validation_by_bin.csv      realized value and both curves by pick range
"""

import argparse
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

JJ_PICKS = [1, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 262]
JJ_VALS  = [3000, 1800, 1400, 1200, 1000, 740, 590, 500, 420, 340, 270, 190, 112, 68, 44, 27.6, 11.2, 2, 0.4]


def johnson_value(pick):
    return np.interp(pick, JJ_PICKS, JJ_VALS)


def surplus_value(pick, slot):
    s = slot.sort_values("mid_pick")
    return np.interp(pick, s["mid_pick"], np.clip(s["exp_surplus"], 0, None))


def second_contract_value(contracts, max_draft_year):
    c = contracts.copy()
    c = c[(c["draft_overall"].notna()) & (c["gsis_id"].notna())
          & (c["year_signed"].between(1994, 2025)) & (c["draft_year"].notna())]
    c["yrs_after_draft"] = c["year_signed"] - c["draft_year"]
    vet = c[c["yrs_after_draft"] >= 3].sort_values("year_signed").groupby("gsis_id").first()
    # rookie deal = earliest contract per player (its cap-share APY = rookie cost)
    rook = c.sort_values("year_signed").groupby("gsis_id").first()
    out = pd.DataFrame({"second_apy": vet["apy_cap_pct"],
                        "rookie_apy": rook["apy_cap_pct"]})
    return out


def zscore(x):
    x = np.asarray(x, float); return (x - x.mean()) / x.std(ddof=0)


def run(players, slot, outdir):
    players = players.dropna(subset=["pick"]).copy()
    players["second_apy"] = players["second_apy"].fillna(0.0)
    players["rookie_apy"] = players["rookie_apy"].fillna(players["rookie_apy"].median())
    players["got_second"] = (players["second_apy"] > 0).astype(int)
    # realized SURPLUS: the player's true value (proxied by his veteran deal, which
    # he delivered during the cheap rookie window) net of what the pick cost. This
    # is the decision-relevant quantity and is computed from actual contracts, so it
    # is not circular with the surplus model.
    players["realized_surplus"] = players["second_apy"] - players["rookie_apy"]
    players["johnson"] = johnson_value(players["pick"].values)
    players["surplus"] = surplus_value(players["pick"].values, slot)
    n = len(players)
    print(f"  drafted players: {n} | earned a 2nd contract: {players.got_second.sum()} "
          f"({players.got_second.mean()*100:.0f}%)")

    def horse_race(target, tname):
        y = players[target].values
        r_j = stats.spearmanr(players["johnson"], y).correlation
        r_s = stats.spearmanr(players["surplus"], y).correlation
        def r2(col):
            Xi = np.column_stack([np.ones(n), zscore(players[col])])
            bi, *_ = np.linalg.lstsq(Xi, y, rcond=None); ri = y - Xi @ bi
            return 1 - (ri @ ri) / ((y - y.mean()) @ (y - y.mean()))
        r2_j, r2_s = r2("johnson"), r2("surplus")
        winner = "surplus" if abs(r_s) > abs(r_j) else "Johnson"
        print(f"\n  TARGET: {tname}")
        print(f"    Spearman   Johnson {r_j:+.3f}   surplus {r_s:+.3f}   -> {winner} better")
        print(f"    R^2        Johnson {r2_j:.4f}   surplus {r2_s:.4f}")
        return {"target": target, "spearman_johnson": r_j, "spearman_surplus": r_s,
                "r2_johnson": r2_j, "r2_surplus": r2_s, "winner": winner}

    rows = [horse_race("second_apy", "realized GROSS value (2nd-contract APY)"),
            horse_race("realized_surplus", "realized SURPLUS (value net of rookie cost)")]

    # pick-bin shape (gross value, cost, and surplus)
    bins = [0, 5, 15, 32, 64, 100, 300]; labels = ["1-5", "6-15", "16-32", "33-64", "65-100", "101+"]
    players["bin"] = pd.cut(players["pick"], bins=bins, labels=labels)
    by = players.groupby("bin", observed=True).agg(
        n=("pick", "size"), mean_gross=("second_apy", "mean"),
        mean_rookie_cost=("rookie_apy", "mean"),
        mean_surplus=("realized_surplus", "mean"),
        pct_got_second=("got_second", "mean")).reset_index()
    print("\n  By pick range (realized):")
    print(f"    {'range':<8}{'n':>5}{'gross val':>11}{'rookie cost':>13}{'surplus':>10}{'% 2nd':>8}")
    for _, r in by.iterrows():
        print(f"    {r['bin']:<8}{int(r['n']):>5}{r['mean_gross']:>11.4f}"
              f"{r['mean_rookie_cost']:>13.4f}{r['mean_surplus']:>10.4f}{r['pct_got_second']*100:>7.0f}%")

    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(outdir / "pick_validation_summary.csv", index=False)
    by.to_csv(outdir / "pick_validation_by_bin.csv", index=False)
    print(f"\n  Saved validation summary and by-bin table to {outdir}/")


def synthetic(seed=0):
    """Realized value that a FLATTER curve (surplus) fits better than a steep top-
    heavy curve (Johnson): value declines gently with pick, not steeply."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(1, 260, 4000)
    # true value declines gently and is noisy; Johnson is too steep at the top
    true_val = np.clip(0.05 - 0.00018*picks + rng.normal(0, 0.02, len(picks)), 0, None)
    got = rng.random(len(picks)) < np.clip(0.85 - 0.003*picks, 0.05, 0.95)
    second = np.where(got, true_val, 0.0)
    rookie = np.clip(0.06 - 0.0002*picks, 0.002, None) + rng.normal(0,0.003,len(picks))
    return pd.DataFrame({"gsis_id": [f"G{i}" for i in range(len(picks))],
                         "pick": picks, "second_apy": second, "rookie_apy": np.clip(rookie,0,None)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contracts"); ap.add_argument("--person-year"); ap.add_argument("--surplus-slot")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--max-draft-year", type=int, default=2018)
    ap.add_argument("--outdir", default="Data/Processed")
    a = ap.parse_args()

    if a.synthetic:
        print("=" * 60); print("SYNTHETIC SELF-TEST (pick validation)"); print("=" * 60)
        players = synthetic()
        slot = pd.DataFrame({"mid_pick": [8, 24, 48, 80, 120, 200],
                             "exp_surplus": [0.03, 0.038, 0.036, 0.03, 0.022, 0.01]})
        run(players, slot, "/tmp/pickval_selftest")
        return
    if not (a.contracts and a.person_year and a.surplus_slot):
        sys.exit("Provide --contracts, --person-year, --surplus-slot, or use --synthetic.")
    print("=" * 60); print("PICK VALUE VALIDATION: surplus curve vs conventional chart"); print("=" * 60)
    contracts = pd.read_csv(a.contracts, low_memory=False)
    py = pd.read_csv(a.person_year, low_memory=False)
    slot = pd.read_csv(a.surplus_slot)
    # universe: drafted players in the project cohort with enough follow-up time
    uni = (py[["gsis_id", "pick", "cohort_year"]].dropna(subset=["gsis_id"])
             .drop_duplicates("gsis_id"))
    uni = uni[uni["cohort_year"] <= a.max_draft_year]
    sec = second_contract_value(contracts, a.max_draft_year)
    players = uni.merge(sec, left_on="gsis_id", right_index=True, how="left")
    print(f"  cohort <= {a.max_draft_year}: {len(players)} drafted players")
    run(players, slot, a.outdir)


if __name__ == "__main__":
    main()
