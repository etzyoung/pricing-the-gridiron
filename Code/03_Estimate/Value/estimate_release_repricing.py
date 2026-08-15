"""
estimate_release_repricing.py
=============================
Two results on the cap-casualty release events, neither requiring paid data.

(1) Successor re-pricing (fully observed). A player cut before his contract's
    nominal end who signs with a different team has been re-priced by the market.
    His new contract's APY and guaranteed money are a fresh valuation at the moment
    of the cut, and the gap between what he was costing and what the market reset him
    to is a direct, observed measure of how overpriced the old deal had become.

(2) Reconstructed savings ceiling (estimated). The cut reveals value below the cap
    savings the team realized. The exact savings need the scheduled cost in the
    dropped contract years, which truncated records do not carry, so this estimates
    it from contract-level value, guaranteed money, and proration:
        savings_total ~= (contract value - cash already paid) - remaining guaranteed
        annual ceiling ~= savings_total / unplayed years, as a share of the cap
    This is an ESTIMATE, not an exact bound. The script validates it on synthetic
    data against the true savings and reports the error, so you can judge whether it
    is good enough to use or whether the floor-only result is the honest call.

The floor is computed exactly from the played years (observed cap numbers minus
accelerating dead money), so each interval pairs an exact floor with an estimated
ceiling.

USAGE:
  python3 estimate_release_repricing.py --synthetic
  python3 estimate_release_repricing.py \
      --panel Data/Processed/retention_panel.csv \
      --contracts Data/Raw/contracts/nflverse_contracts.csv
"""

import argparse, re, json
import numpy as np, pandas as pd
from pathlib import Path

PROCESSED = Path("Data/Processed")
PRO = ["prorated_bonus", "proration"]
GTD = ["guaranteed_salary", "guaranteed_base"]


def _yr(x):
    try: return int(x)
    except (ValueError, TypeError):
        try: return int(float(x))
        except (ValueError, TypeError): return None


def _f(x):
    try: return float(x)
    except (ValueError, TypeError): return np.nan


def _pick(d, names):
    for n in names:
        if n in d and d[n] is not None: return d[n]
    return None


def parse(path):
    df = pd.read_csv(path, low_memory=False)
    con, ys = [], []
    for cid, (_, row) in enumerate(df.iterrows()):
        g = row.get("gsis_id", np.nan)
        if pd.isna(g): continue
        raw = str(row["cols"]).strip(); fixed = re.sub(r'\}\s*\{', '},{', raw)
        try:
            es = json.loads(fixed.replace("'", '"').replace("None", "null")
                            .replace("True", "true").replace("False", "false"))
        except Exception:
            continue
        if isinstance(es, dict): es = [es]
        yr_e = [(_yr(e.get("year")), e) for e in es]
        yr_e = [(y, e) for y, e in yr_e if y is not None]
        if not yr_e: continue
        con.append({"gsis_id": g, "contract_id": cid,
                    "team": str(row.get("team")) if pd.notna(row.get("team")) else None,
                    "year_signed": _yr(row.get("year_signed")), "years": _f(row.get("years")),
                    "value": _f(row.get("value")), "guaranteed": _f(row.get("guaranteed")),
                    "apy": _f(row.get("apy"))})
        for y, e in yr_e:
            ys.append({"gsis_id": g, "contract_id": cid, "season": y,
                       "cap_number": _f(_pick(e, ["cap_number"])),
                       "cap_percent": _f(_pick(e, ["cap_percent"])),
                       "proration": _f(_pick(e, PRO)),
                       "guaranteed_salary": _f(_pick(e, GTD)),
                       "cash_paid": _f(_pick(e, ["cash_paid"]))})
    con = pd.DataFrame(con); sched = pd.DataFrame(ys)
    lc = sched[(sched["cap_percent"] > 0) & sched["cap_number"].notna()].copy()
    lc["lg"] = lc["cap_number"] / lc["cap_percent"]
    league = lc.groupby("season")["lg"].median()
    return con, sched, league


def played_floor(cols_a, league):
    """Exact max sustained savings over the played years of contract A."""
    s = cols_a.sort_values("season").copy()
    dead = s["proration"].fillna(0) + s["guaranteed_salary"].fillna(0)
    s["rem"] = dead[::-1].cumsum()[::-1].values
    s["sav"] = (s["cap_number"] - s["rem"]) / s["season"].map(league)
    return float(s["sav"].max())


def recon_ceiling(A, cols_a, played, league, shed):
    """Estimated annual savings = (value - cash paid) - remaining guaranteed, / unplayed."""
    N = int(A["years"]); unplayed = N - played
    if unplayed <= 0 or pd.isna(A["value"]):
        return np.nan
    cap = league.get(shed, np.nan)
    if pd.isna(cap) or cap <= 0: return np.nan
    cash = cols_a["cash_paid"].dropna()
    if len(cash):
        cash_paid = cash.max() if cash.is_monotonic_increasing else cash.sum()
    else:
        cash_paid = A["value"] * played / N
    remaining_cash = max(A["value"] - cash_paid, 0.0)
    pr = cols_a["proration"].median()
    sb = pr * min(N, 5) if not np.isnan(pr) else 0.0
    gtd_paid = (sb if not np.isnan(sb) else 0.0) + cols_a["guaranteed_salary"].fillna(0).sum()
    remaining_gtd = max((A["guaranteed"] if not np.isnan(A["guaranteed"]) else 0.0) - gtd_paid, 0.0)
    savings_total = remaining_cash - remaining_gtd
    return (savings_total / unplayed) / cap


def detect_and_build(con, sched, league):
    by_gsis_c = {cid: g for cid, g in sched.groupby("contract_id")}
    rep, ceil = [], []
    for g, grp in con.dropna(subset=["year_signed", "years", "team"]).groupby("gsis_id"):
        rows = grp.sort_values("year_signed").to_dict("records")
        for i, A in enumerate(rows):
            nominal_end = A["year_signed"] + int(A["years"]) - 1
            for B in rows[i+1:]:
                if B["year_signed"] <= A["year_signed"]: continue
                if B["year_signed"] <= nominal_end and B["team"] and A["team"] and B["team"] != A["team"]:
                    shed = int(B["year_signed"]); played = shed - A["year_signed"]
                    cols_a = by_gsis_c.get(A["contract_id"])
                    if cols_a is None or played < 1: break
                    cap = league.get(shed, np.nan)
                    old_last = cols_a.sort_values("season")["cap_percent"].dropna()
                    old_cost = float(old_last.iloc[-1]) if len(old_last) else np.nan
                    new_apy = (B["apy"] / cap) if (not np.isnan(B["apy"]) and not pd.isna(cap) and cap > 0) else np.nan
                    new_gtd = ((B["guaranteed"] / B["years"]) / cap) if (not np.isnan(B["guaranteed"])
                              and not np.isnan(B["years"]) and B["years"] > 0 and not pd.isna(cap) and cap > 0) else np.nan
                    rep.append({"gsis_id": g, "old_cost": old_cost, "new_apy": new_apy,
                                "new_gtd": new_gtd, "drop": old_cost - new_apy if not np.isnan(new_apy) else np.nan})
                    fl = played_floor(cols_a, league)
                    cl = recon_ceiling(A, cols_a, played, league, shed)
                    ceil.append({"gsis_id": g, "floor": fl, "ceiling": cl,
                                 "valid": (cl > fl) if (not np.isnan(cl) and not np.isnan(fl)) else False})
                    break
    return pd.DataFrame(rep), pd.DataFrame(ceil)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel"); ap.add_argument("--contracts")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--min-floor", type=float, default=0.02)
    a = ap.parse_args()

    if a.synthetic:
        print("=" * 60); print("SYNTHETIC SELF-TEST"); print("=" * 60)
        con, sched, league, truth = synthetic()
        rep, ceil = detect_and_build(con, sched, league)
        ck = ceil.merge(truth, on="gsis_id", how="left").dropna(subset=["true_savings", "ceiling"])
        err = (ck["ceiling"] - ck["true_savings"])
        corr = ck["ceiling"].corr(ck["true_savings"])
        print(f"  events: {len(ceil)}   ceiling vs true savings: corr={corr:.2f}, "
              f"median abs err={err.abs().median():.3f}, median true={ck['true_savings'].median():.3f}")
        inside = ((ck["v"] >= ck["floor"]) & (ck["v"] < ck["ceiling"])).mean()
        print(f"  true value inside [floor, estimated ceiling): {100*inside:.0f}%")
        print(f"  intervals valid (ceiling>floor): {100*ceil['valid'].mean():.0f}%")
        return

    print("=" * 60); print("RELEASE RE-PRICING AND RECONSTRUCTED CEILING"); print("=" * 60)
    panel = pd.read_csv(a.panel)
    pos = panel.groupby("gsis_id")["pos_group"].first().to_dict()
    con, sched, league = parse(a.contracts)
    con = con[con["gsis_id"].isin(pos)]
    rep, ceil = detect_and_build(con, sched, league)
    if rep.empty:
        print("  no release events found."); return
    rep["pos_group"] = rep["gsis_id"].map(pos); ceil["pos_group"] = ceil["gsis_id"].map(pos)
    ceil = ceil[ceil["floor"] >= a.min_floor]

    print(f"\n[Successor re-pricing]  events with a new-team deal: {rep['new_apy'].notna().sum()}")
    print("  position   old cost   new APY    drop      new gtd floor")
    for p, g in rep.groupby("pos_group"):
        print(f"    {p:<7}  {g['old_cost'].median():.3f}     {g['new_apy'].median():.3f}     "
              f"{g['drop'].median():+.3f}    {g['new_gtd'].median():.3f}   (n={g['new_apy'].notna().sum()})")

    print(f"\n[Reconstructed ceiling]  events with floor>={a.min_floor}: {len(ceil)}")
    v = int(ceil['valid'].sum()); n = len(ceil)
    if n:
        print(f"  valid two-sided (estimated ceiling > floor): {v} ({100*v/n:.0f}%)")
        for p, g in ceil.groupby("pos_group"):
            print(f"    {p:<7} floor {g['floor'].median():.3f}  est-ceiling {g['ceiling'].median():.3f}  "
                  f"valid {100*g['valid'].mean():.0f}%  (n={len(g)})")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    rep.to_csv(PROCESSED / "release_repricing.csv", index=False)
    ceil.to_csv(PROCESSED / "release_ceiling_estimated.csv", index=False)
    print(f"\n  Saved: release_repricing.csv, release_ceiling_estimated.csv")
    print("  NOTE: the ceiling is reconstructed/estimated. For an exact savings ceiling, "
          "the cap-savings-at-release figure from OverTheCap is needed.")


def synthetic(seed=3):
    rng = np.random.default_rng(seed); CAP = 200.0
    pos = ["QB", "OL", "DL", "WR_TE", "DB", "LB", "RB_FB", "ST"]
    posv = {"QB": 0.10, "OL": 0.045, "DL": 0.043, "WR_TE": 0.038, "DB": 0.032,
            "LB": 0.034, "RB_FB": 0.026, "ST": 0.016}
    con, sched, truth = [], [], []
    gid = 0
    for p in pos:
        for _ in range(80 if p != "QB" else 40):
            gid += 1; g = f"00-{gid:07d}"
            v = max(posv[p] + rng.normal(0, 0.012), 0.004)
            ys = int(rng.integers(2013, 2019)); N = 4
            sb = rng.uniform(0.02, 0.06) * CAP; pr = sb / N
            bases = [rng.uniform(0.01, 0.03) * CAP * (rng.uniform(1.3, 1.9) ** k) for k in range(N)]
            gtd_base = [bases[0], bases[1] * 0.4, 0.0, 0.0]
            cap_k = [bases[k] + pr for k in range(N)]
            rem = [sum(pr + gtd_base[i] for i in range(k, N)) for k in range(N)]
            sav = [(cap_k[k] - rem[k]) / CAP for k in range(N)]
            cut_k = next((k for k in range(1, N) if v < sav[k]), None)
            if cut_k is None:
                continue
            played = cut_k; shed = ys + cut_k
            value = sum(bases) + sb; guaranteed = sb + gtd_base[0] + gtd_base[1]
            con.append({"gsis_id": g, "contract_id": gid, "team": "X", "year_signed": ys,
                        "years": N, "value": value, "guaranteed": guaranteed, "apy": value / N})
            for k in range(played):                      # truncated: played years only
                cash = bases[k] + (sb if k == 0 else 0.0)
                sched.append({"gsis_id": g, "contract_id": gid, "season": ys + k,
                              "cap_number": cap_k[k], "cap_percent": cap_k[k] / CAP,
                              "proration": pr, "guaranteed_salary": gtd_base[k], "cash_paid": cash})
            con.append({"gsis_id": g, "contract_id": 100000 + gid, "team": "Y", "year_signed": shed,
                        "years": 3, "value": v * 0.9 * 3 * CAP, "guaranteed": v * 0.9 * CAP, "apy": v * 0.9 * CAP})
            sched.append({"gsis_id": g, "contract_id": 100000 + gid, "season": shed,
                          "cap_number": v * 0.9 * CAP, "cap_percent": v * 0.9, "proration": 1.0,
                          "guaranteed_salary": 0.0, "cash_paid": v * 0.9 * CAP})
            truth.append({"gsis_id": g, "v": v, "true_savings": sav[cut_k]})
    league = pd.Series({s: CAP for s in range(2012, 2026)})
    return pd.DataFrame(con), pd.DataFrame(sched), league, pd.DataFrame(truth)


if __name__ == "__main__":
    main()
