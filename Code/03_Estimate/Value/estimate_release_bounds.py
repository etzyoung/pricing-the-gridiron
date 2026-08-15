"""
estimate_release_bounds.py
==========================
Two-sided value bounds from the keep/cut margin, priced in cap savings.

Releasing a player frees the cap number minus the dead money that accelerates
(unamortized signing-bonus proration plus any remaining guaranteed salary). The
team's rule is keep iff value >= savings, so a retained season reveals value above
that season's savings and a release reveals value below the savings shed at the cut.

Two kinds of release are detected:

  overlap     a contract ends before its scheduled finish while a NEW contract with
              a DIFFERENT team begins. This is a cut-and-signed-elsewhere, the classic
              mid-career cap casualty, cut while still good. Floor and ceiling come
              from the same (old) contract, so they bracket value at that career
              stage coherently. This is the informative case.
  career_end  a mid-contract cut after which the player never plays again (found via
              the exit flag). These are end-of-career declines whose terminal value is
              near zero, so their ceilings are low and rarely bracket the prime-career
              floor. Reported for completeness; not the main signal.

Same-team contract overlaps are restructures or extensions and are skipped.

USAGE:
  python3 estimate_release_bounds.py --synthetic
  python3 estimate_release_bounds.py \
      --panel Data/Processed/retention_panel.csv \
      --contracts Data/Raw/contracts/nflverse_contracts.csv
OPTIONS:
  --min-floor 0.0    keep only players who sustained at least this savings-share
OUTPUT:
  Data/Processed/value_intervals.csv
"""

import argparse
import re
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROCESSED = Path("Data/Processed")

CAND = {
    "cap_number":  ["cap_number", "cap_hit", "cap"],
    "cap_percent": ["cap_percent", "cap_pct"],
    "proration":   ["prorated_bonus", "proration", "signing_bonus_proration"],
    "guaranteed":  ["guaranteed_salary", "guaranteed_base", "guaranteed"],
    "team":        ["team"],
}


def _pick(d, names):
    for n in names:
        if n in d and d[n] is not None:
            return d[n]
    return None


def _to_year(x):
    try:
        return int(x)
    except (ValueError, TypeError):
        try:
            return int(float(x))
        except (ValueError, TypeError):
            return None


def _to_float(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return np.nan


def parse_contract_schedules(path):
    contracts = pd.read_csv(path, low_memory=False)
    rows, seen = [], set()
    for cid, (_, row) in enumerate(contracts.iterrows()):
        gsis = row.get("gsis_id", np.nan)
        if pd.isna(gsis):
            continue
        raw = str(row["cols"]).strip()
        fixed = re.sub(r'\}\s*\{', '},{', raw)
        try:
            entries = json.loads(
                fixed.replace("'", '"').replace("None", "null")
                     .replace("True", "true").replace("False", "false"))
        except Exception:
            continue
        if isinstance(entries, dict):
            entries = [entries]
        yrs = [y for y in (_to_year(e.get("year")) for e in entries) if y is not None]
        if not yrs:
            continue
        c_start, c_end = min(yrs), max(yrs)
        for e in entries:
            y = _to_year(e.get("year"))
            if y is None:
                continue
            seen.update(e.keys())
            tm = _pick(e, CAND["team"])
            rows.append({"gsis_id": gsis, "contract_id": cid, "season": y,
                         "cap_number": _to_float(_pick(e, CAND["cap_number"])),
                         "cap_percent": _to_float(_pick(e, CAND["cap_percent"])),
                         "proration": _to_float(_pick(e, CAND["proration"])),
                         "guaranteed": _to_float(_pick(e, CAND["guaranteed"])),
                         "team": str(tm) if tm is not None else None,
                         "c_start": c_start, "c_end": c_end})
    sched = pd.DataFrame(rows)
    lc = sched[(sched["cap_percent"] > 0) & sched["cap_number"].notna()].copy()
    lc["lg"] = lc["cap_number"] / lc["cap_percent"]
    league = lc.groupby("season")["lg"].median()
    has_pro = sched["proration"].notna().any()
    return sched, league, seen, has_pro


def compute_savings(sched, league, has_pro):
    """savings = cap_number - dead money, where dead money accelerating at a cut
    before season t is the remaining proration plus remaining guaranteed salary."""
    s = sched.sort_values(["contract_id", "season"]).copy()
    if has_pro:
        dead_flow = s["proration"].fillna(0) + s["guaranteed"].fillna(0)
        s["_df"] = dead_flow.values
        s["rem_dead"] = (s.iloc[::-1].groupby("contract_id")["_df"]
                          .cumsum().iloc[::-1].values)
        s["savings"] = s["cap_number"] - s["rem_dead"]
        method = "savings (proration + guaranteed salary)"
    else:
        s["savings"] = s["cap_number"]
        method = "LOOSE: no proration; ceiling = cap number (overstated)"
    s["league_cap"] = s["season"].map(league)
    s["savings_share"] = s["savings"] / s["league_cap"]
    return s, method


def detect_overlap_releases(sav, pos_map, valid_gsis):
    """A contract ending early while a different-team contract begins = release."""
    recs = []
    meta = (sav.groupby(["gsis_id", "contract_id"])
               .agg(c_start=("c_start", "first"), c_end=("c_end", "first")).reset_index())
    sk = sav.set_index(["contract_id", "season"]).sort_index()
    for gsis, g in meta.groupby("gsis_id"):
        if gsis not in valid_gsis:
            continue
        g = g.sort_values("c_start")
        for _, A in g.iterrows():
            for _, B in g.iterrows():
                if B["contract_id"] == A["contract_id"]:
                    continue
                shed = int(B["c_start"])
                if not (A["c_start"] < shed <= A["c_end"]):
                    continue                       # B must start inside A's scheduled span
                try:
                    a_last = sk.loc[(A["contract_id"], shed - 1)]
                    b_first = sk.loc[(B["contract_id"], shed)]
                    a_shed = sk.loc[(A["contract_id"], shed)]
                except KeyError:
                    continue
                ta = a_last["team"] if not isinstance(a_last, pd.DataFrame) else a_last["team"].iloc[0]
                tb = b_first["team"] if not isinstance(b_first, pd.DataFrame) else b_first["team"].iloc[0]
                if ta is None or tb is None or ta == tb:
                    continue                       # same team = restructure/extension
                ceiling = float(a_shed["savings_share"]) if not isinstance(a_shed, pd.DataFrame) else float(a_shed["savings_share"].iloc[0])
                pre = sav[(sav["contract_id"] == A["contract_id"]) &
                          (sav["season"] >= A["c_start"]) & (sav["season"] < shed)]
                if pre.empty or pd.isna(ceiling):
                    continue
                floor = float(pre["savings_share"].max())
                recs.append({"gsis_id": gsis, "pos_group": pos_map.get(gsis, "NA"),
                             "floor": floor, "ceiling": ceiling, "shed_season": shed,
                             "method": "overlap", "valid": ceiling > floor})
    return pd.DataFrame(recs)


def detect_careerend_releases(panel, sav, pos_map):
    dom = (sav.sort_values("cap_percent", ascending=False)
              .drop_duplicates(subset=["gsis_id", "season"])
              [["gsis_id", "season", "savings_share", "contract_id", "c_end"]])
    played = panel.merge(dom[["gsis_id", "season", "savings_share"]],
                         on=["gsis_id", "season"], how="left")
    floor = played.groupby("gsis_id")["savings_share"].max().rename("floor")
    ex = panel[panel["exited"] == 1].groupby("gsis_id")["season"].max().rename("exit_season")
    pl = pd.concat([floor, ex], axis=1).dropna(subset=["exit_season"])
    di = dom.set_index(["gsis_id", "season"])
    recs = []
    for gsis, r in pl.iterrows():
        j = int(r["exit_season"])
        if (gsis, j) not in di.index:
            continue
        c_end = int(di.loc[(gsis, j)]["c_end"])
        if j >= c_end or (gsis, j + 1) not in di.index:
            continue
        ceiling = float(di.loc[(gsis, j + 1)]["savings_share"])
        recs.append({"gsis_id": gsis, "pos_group": pos_map.get(gsis, "NA"),
                     "floor": float(r["floor"]), "ceiling": ceiling,
                     "shed_season": j + 1, "method": "career_end", "valid": ceiling > float(r["floor"])})
    return pd.DataFrame(recs)


def report(out, method):
    print(f"\n  ceiling method: {method}")
    if out.empty:
        print("  no releases with computable bounds."); return
    for m, g in out.groupby("method"):
        v = int(g["valid"].sum()); n = len(g)
        print(f"\n  [{m}]  releases: {n}   valid two-sided (ceiling > floor): "
              f"{v} ({100*v/n:.0f}%)")
        for pos, gg in g.groupby("pos_group"):
            print(f"    {pos:<7} floor {gg['floor'].median():+.3f}  "
                  f"ceiling {gg['ceiling'].median():.3f}  "
                  f"valid {100*gg['valid'].mean():.0f}%  (n={len(gg)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=str, default=None)
    ap.add_argument("--contracts", type=str, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--min-floor", type=float, default=0.0)
    args = ap.parse_args()

    if args.synthetic:
        print("=" * 62); print("SYNTHETIC SELF-TEST (overlap cap-casualty bounds)"); print("=" * 62)
        panel, sched, league, truth = synthetic()
        sav, method = compute_savings(sched, league, True)
        pos_map = panel.groupby("gsis_id")["pos_group"].first().to_dict()
        ov = detect_overlap_releases(sav, pos_map, set(pos_map))
        ce = detect_careerend_releases(panel, sav, pos_map)
        out = pd.concat([ov, ce], ignore_index=True)
        out = out[out["floor"] >= args.min_floor]
        report(out, method)
        chk = out.merge(truth, on="gsis_id", how="left")
        ov_chk = chk[chk["method"] == "overlap"].dropna(subset=["v"])
        inside = ((ov_chk["v"] >= ov_chk["floor"]) & (ov_chk["v"] < ov_chk["ceiling"])).mean()
        restruct = truth[truth.get("restructure", 0) == 1]["gsis_id"]
        leaked = out[(out["method"] == "overlap") & (out["gsis_id"].isin(restruct))]
        print(f"\n  Validation: true value inside overlap [floor, ceiling) for "
              f"{100*inside:.0f}% of cap casualties (should be ~100%).")
        print(f"  Same-team restructures leaked into overlap releases: {len(leaked)} "
              f"(should be 0).")
        return

    if not (args.panel and args.contracts):
        raise SystemExit("Provide --panel and --contracts, or use --synthetic.")
    print("=" * 62); print("SAVINGS-BASED TWO-SIDED VALUE BOUNDS"); print("=" * 62)
    panel = pd.read_csv(args.panel)
    sched, league, seen, has_pro = parse_contract_schedules(args.contracts)
    print(f"  parsed {sched['contract_id'].nunique()} contracts, {len(sched)} contract-years")
    print(f"  per-year fields detected: {sorted(seen)}")
    if not has_pro:
        print("  WARNING: no proration field; ceilings are the loose cap-number bound.")
    sav, method = compute_savings(sched, league, has_pro)
    pos_map = panel.groupby("gsis_id")["pos_group"].first().to_dict()
    valid_gsis = set(pos_map)
    ov = detect_overlap_releases(sav, pos_map, valid_gsis)
    ce = detect_careerend_releases(panel, sav, pos_map)
    out = pd.concat([ov, ce], ignore_index=True)
    if not out.empty:
        out = out[out["floor"] >= args.min_floor].reset_index(drop=True)
    report(out, method)
    if not out.empty:
        PROCESSED.mkdir(parents=True, exist_ok=True)
        out.to_csv(PROCESSED / "value_intervals.csv", index=False)
        print(f"\n  Saved: {PROCESSED / 'value_intervals.csv'}")


def synthetic(seed=2):
    """Mid-career cap casualties (cut, signed elsewhere) plus same-team restructures
    and clean expiries, in a world that obeys keep iff value >= savings."""
    rng = np.random.default_rng(seed)
    CAP = 200.0
    positions = ["QB", "OL", "DL", "WR_TE", "DB", "LB", "RB_FB", "ST"]
    posv = {"QB": 0.10, "OL": 0.045, "DL": 0.043, "WR_TE": 0.038,
            "DB": 0.032, "LB": 0.034, "RB_FB": 0.026, "ST": 0.016}
    nper = {p: 70 for p in positions}; nper["QB"] = 35
    panel_rows, sched_rows, truth_rows = [], [], []
    gid = 0
    for pos in positions:
        for _ in range(nper[pos]):
            gid += 1; gsis = f"00-{gid:07d}"
            v = max(posv[pos] + rng.normal(0, 0.012), 0.004)
            start = int(rng.integers(2012, 2018)); L = 4
            sb = rng.uniform(0.02, 0.06) * CAP; pro = sb / L
            base0 = rng.uniform(0.01, 0.03) * CAP; growth = rng.uniform(1.3, 1.9)
            bases = [base0 * growth**k for k in range(L)]
            gtd = [bases[0] * 0.8, bases[1] * 0.3, 0.0, 0.0]          # early guarantees
            cap_num = [bases[k] + pro for k in range(L)]
            rem_dead = [sum(pro + gtd[i] for i in range(k, L)) for k in range(L)]
            savings = [cap_num[k] - rem_dead[k] for k in range(L)]
            sav_share = [x / CAP for x in savings]
            cut_k = next((k for k in range(1, L) if v < sav_share[k]), None)
            roll = rng.random()
            for k in range(L):
                sched_rows.append({"gsis_id": gsis, "contract_id": gid, "season": start + k,
                                   "cap_number": cap_num[k], "cap_percent": cap_num[k] / CAP,
                                   "proration": pro, "guaranteed": gtd[k], "team": "X",
                                   "c_start": start, "c_end": start + L - 1})
            restructure = 0
            if cut_k is not None and roll < 0.7:
                # cap casualty: cut before year cut_k, signs with team Y at that season
                shed = start + cut_k
                for k in range(cut_k):
                    panel_rows.append({"gsis_id": gsis, "pos_group": pos, "season": start + k,
                                       "cap_share": cap_num[k] / CAP, "exited": 0})
                for k in range(3):                  # new deal elsewhere
                    sched_rows.append({"gsis_id": gsis, "contract_id": 100000 + gid,
                                       "season": shed + k, "cap_number": 0.03 * CAP,
                                       "cap_percent": 0.03, "proration": 1.0,
                                       "guaranteed": 0.0, "team": "Y",
                                       "c_start": shed, "c_end": shed + 2})
                    panel_rows.append({"gsis_id": gsis, "pos_group": pos, "season": shed + k,
                                       "cap_share": 0.03, "exited": 1 if k == 2 else 0})
            elif roll < 0.85:
                # same-team restructure overlap: should NOT be flagged
                restructure = 1
                for k in range(L):
                    panel_rows.append({"gsis_id": gsis, "pos_group": pos, "season": start + k,
                                       "cap_share": cap_num[k] / CAP, "exited": 1 if k == L - 1 else 0})
                sched_rows.append({"gsis_id": gsis, "contract_id": 200000 + gid,
                                   "season": start + 2, "cap_number": cap_num[2],
                                   "cap_percent": cap_num[2] / CAP, "proration": pro,
                                   "guaranteed": 0.0, "team": "X",
                                   "c_start": start + 2, "c_end": start + 4})
            else:
                # clean expiry
                for k in range(L):
                    panel_rows.append({"gsis_id": gsis, "pos_group": pos, "season": start + k,
                                       "cap_share": cap_num[k] / CAP, "exited": 1 if k == L - 1 else 0})
            truth_rows.append({"gsis_id": gsis, "v": v, "restructure": restructure})
    panel = pd.DataFrame(panel_rows); sched = pd.DataFrame(sched_rows)
    league = pd.Series({s: CAP for s in range(2012, 2026)})
    return panel, sched, league, pd.DataFrame(truth_rows)


if __name__ == "__main__":
    main()
