"""
estimate_cox_lifetables.py
==========================
The classical survival-analysis presentation of the career-duration results, a life table and a Cox proportional-hazards
model.

Two deliverables.

1. Life table. For each season-in-career t: the number of players at risk, the
   number who exit, the hazard (exit rate) at t, and the cumulative survival
   S(t) = product of (1 - hazard) up to t. Produced overall and stratified by
   draft tier (early / middle / late), which is the "how long will this player
   last" object directly. This is the actuarial life table, and it is
   just a re-presentation of the discrete-time hazard already estimated, so it
   requires no new modeling, only counting.

2. Cox proportional-hazards model. The continuous-time cousin of the discrete-
   time logit hazard, fit with the same covariates (pick percentile, and
   production where present). Because both are proportional-hazards models, the
   Cox hazard ratios should land close to the logit odds ratios; agreement is a
   robustness check, "a standard Cox model reproduces my discrete-time result."
   The Cox baseline also yields a clean cumulative-hazard / survival curve.

USAGE:
  python3 estimate_cox_lifetables.py --synthetic
  python3 estimate_cox_lifetables.py \
      --person-year Data/Processed/multi_cohort_contracts_person_year.csv
  # defensive version with the production control:
  python3 estimate_cox_lifetables.py \
      --person-year Data/Processed/defensive_person_year.csv --prod-col prod_def
OUTPUTS (to --outdir):
  life_table_overall.csv        at-risk, exits, hazard, survival by t
  life_table_by_tier.csv        same, stratified by draft tier
  cox_hazard_ratios.csv         Cox coefficients, hazard ratios, CIs, p-values
  cox_vs_logit.csv              Cox HR next to the discrete-time logit OR
"""

import argparse
import sys
import numpy as np
import pandas as pd
from pathlib import Path


# ----------------------------- life table --------------------------------
def life_table(df, tcol="t", ycol="y"):
    rows = []
    S = 1.0
    for t in sorted(df[tcol].dropna().unique()):
        at_risk = int((df[tcol] == t).sum())
        exits = int(df.loc[df[tcol] == t, ycol].sum())
        if at_risk == 0:
            continue
        h = exits / at_risk
        S *= (1 - h)
        rows.append({"t": int(t), "at_risk": at_risk, "exits": exits,
                     "hazard": round(h, 4), "survival": round(S, 4)})
    return pd.DataFrame(rows)


def tier_of(pps):
    # standardized pick percentile: lower = earlier pick
    return np.where(pps < -0.7, "Early (R1-2)",
           np.where(pps < 0.3, "Middle (R3-5)", "Late (R6-7)"))


# ------------------------- Cox proportional hazards ----------------------
def build_survival_frame(df, prod_col):
    """One row per player: duration (career length) and event (1 = exit
    observed, 0 = censored), plus baseline covariates."""
    g = df.sort_values("t").groupby("player_id")
    dur = g["t"].max()
    # event: did the player exit (y==1 in his final observed season)?
    last = g.tail(1).set_index("player_id")
    event = last["y"].astype(int)
    pick = g["pick_pct_std"].first()
    out = pd.DataFrame({"duration": dur, "event": event, "pick_pct_std": pick})
    for c in ["forty_std", "bench_std", "bmi_std"]:
        if c in df.columns:
            out[c] = g[c].first()
    if prod_col and prod_col in df.columns:
        # career-average production (time-varying collapsed to a summary)
        out[prod_col] = g[prod_col].mean()
    return out.dropna()


def fit_cox(surv, covariates):
    from lifelines import CoxPHFitter
    cph = CoxPHFitter()
    cols = ["duration", "event"] + covariates
    cph.fit(surv[cols], duration_col="duration", event_col="event")
    s = cph.summary
    res = pd.DataFrame({
        "covariate": s.index,
        "coef": s["coef"].values,
        "hazard_ratio": s["exp(coef)"].values,
        "hr_lower95": s["exp(coef) lower 95%"].values,
        "hr_upper95": s["exp(coef) upper 95%"].values,
        "p_value": s["p"].values,
    })
    return res, cph


def run(df, prod_col, logit_or, outdir):
    df = df[df["player_id"] != 0].copy()
    print(f"  person-seasons: {len(df)} | players: {df['player_id'].nunique()} | "
          f"exit rate: {df['y'].mean():.3f}")

    # --- life table overall ---
    lt = life_table(df)
    print("\n  LIFE TABLE (overall):")
    print(lt.to_string(index=False))

    # --- life table by draft tier ---
    df["tier"] = tier_of(df["pick_pct_std"].values)
    rows = []
    for tier in ["Early (R1-2)", "Middle (R3-5)", "Late (R6-7)"]:
        sub = df[df["tier"] == tier]
        if len(sub) == 0:
            continue
        t = life_table(sub); t["tier"] = tier
        rows.append(t)
    lt_tier = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(lt_tier):
        print("\n  SURVIVAL S(t) by draft tier (key years):")
        piv = lt_tier.pivot(index="t", columns="tier", values="survival")
        print(piv.head(6).to_string())

    # --- Cox model ---
    covariates = ["pick_pct_std"]
    if prod_col and prod_col in df.columns:
        covariates.append(prod_col)
    surv = build_survival_frame(df, prod_col)
    cox, cph = fit_cox(surv, covariates)
    print("\n  COX PROPORTIONAL HAZARDS:")
    print(f"    {'covariate':<16}{'hazard ratio':>13}{'95% CI':>22}{'p':>10}")
    for _, r in cox.iterrows():
        ci = f"[{r['hr_lower95']:.3f}, {r['hr_upper95']:.3f}]"
        print(f"    {r['covariate']:<16}{r['hazard_ratio']:>13.4f}{ci:>22}{r['p_value']:>10.2e}")

    # --- Cox vs logit consistency ---
    comp = None
    if logit_or is not None:
        comp = cox[["covariate", "hazard_ratio"]].copy()
        comp["logit_odds_ratio"] = comp["covariate"].map(logit_or)
        comp = comp.dropna(subset=["logit_odds_ratio"])
        print("\n  CONSISTENCY CHECK (Cox HR vs discrete-time logit OR):")
        for _, r in comp.iterrows():
            print(f"    {r['covariate']:<16} Cox HR {r['hazard_ratio']:.3f}  vs  "
                  f"logit OR {r['logit_odds_ratio']:.3f}")

    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    lt.to_csv(outdir / "life_table_overall.csv", index=False)
    if len(lt_tier):
        lt_tier.to_csv(outdir / "life_table_by_tier.csv", index=False)
    cox.to_csv(outdir / "cox_hazard_ratios.csv", index=False)
    if comp is not None:
        comp.to_csv(outdir / "cox_vs_logit.csv", index=False)
    print(f"\n  Saved life tables and Cox results to {outdir}/")
    return lt, cox


def synthetic(seed=0):
    rng = np.random.default_rng(seed); rows = []; pid = 0
    for _ in range(3000):
        pid += 1; pick = rng.normal(0, 1)
        for t in range(1, 16):
            h = 1/(1+np.exp(-(-2.0 + 0.6*pick + 0.12*t)))
            exit = rng.random() < h
            rows.append({"player_id": pid, "t": t, "y": int(exit),
                         "pick_pct_std": pick, "season": 2010+t})
            if exit:
                break
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--prod-col", default=None,
                    help="name of a production column to add to the Cox model (e.g. prod_def)")
    ap.add_argument("--outdir", default="Data/Processed")
    a = ap.parse_args()

    # discrete-time logit odds ratios for the consistency check (headline values)
    logit_or = {"pick_pct_std": 1.541}   # pooled contracts headline; over<-ridden below if defensive

    if a.synthetic:
        print("=" * 60); print("SYNTHETIC SELF-TEST (Cox life tables)"); print("=" * 60)
        df = synthetic()
        lt, cox = run(df, None, {"pick_pct_std": None}, "/tmp/cox_selftest")
        hr = float(cox.loc[cox.covariate == "pick_pct_std", "hazard_ratio"].iloc[0])
        mono = lt["survival"].is_monotonic_decreasing
        print(f"\n  VALIDATION: survival monotone decreasing: {mono} | "
              f"pick HR>1: {hr > 1} (HR={hr:.3f})")
        return
    if not a.person_year:
        sys.exit("Provide --person-year or use --synthetic.")
    if a.prod_col == "prod_def":
        logit_or = {"pick_pct_std": 1.274, "prod_def": 0.276}
    print("=" * 60); print("COX LIFE TABLES AND COX MODEL"); print("=" * 60)
    df = pd.read_csv(a.person_year, low_memory=False)
    run(df, a.prod_col, logit_or, a.outdir)


if __name__ == "__main__":
    main()
