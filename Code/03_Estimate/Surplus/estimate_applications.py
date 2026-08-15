"""
estimate_applications.py
=======================
Business applications of the existing duration and value models. No new models:
this repackages the survival model, the value floor, the cost schedule, and the
surplus calculation into four decision tools for three customers.

  1. Draft strategy by position (general manager). For each position, the round
     where expected surplus peaks, turned into an actionable rule.
  2. Pick trade-value chart (general manager). The surplus curve as a fair-value
     chart for draft picks, next to the conventional trade chart, to show where
     the market over- and under-values picks.
  3. Survival curves by profile (agent / player). How likely a player of a given
     draft profile is to last past the guarantee window.
  4. Bust-resolution timeline (risk / scouting). How many seasons before a pick's
     outcome is knowable, from the exit-timing distribution.

USAGE:
  python3 estimate_applications.py \
      --person-year Data/Processed/multi_cohort_contracts_person_year.csv \
      --surplus-slot Data/Processed/surplus_by_slot.csv \
      --surplus-pos Data/Processed/surplus_by_position.csv \
      --curse Data/Processed/curse_by_position.csv \
      --outdir figs
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

POS = ["DB", "DL", "LB", "OL", "QB", "RB_FB", "ST", "WR_TE"]
REF_POS = "DB"
ACCENT = "#C04000"; BLUE = "#1f77b4"; GREEN = "#2ca02c"; GREY = "#555555"
PURPLE = "#9467bd"; GOLD = "#B8860B"

plt.rcParams.update({"font.family": "serif", "font.size": 13,
    "axes.titlesize": 14, "axes.labelsize": 12, "legend.fontsize": 10,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def bin_to_round(bin_str):
    """Map a pick bin like '(32, 64]' to an NFL round label."""
    hi = int(bin_str.split(",")[1].strip(" ]"))
    rnd = int(np.ceil(hi / 32))
    return f"Round {rnd}"


# ---------------- hazard for survival curves ----------------
def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def fit_logit(X, y, ridge=1e-6, iters=100):
    cols = list(X.columns); Xv = X.to_numpy(float); yv = np.asarray(y, float)
    b = np.zeros(Xv.shape[1])
    for _ in range(iters):
        p = sigmoid(Xv @ b); W = np.clip(p*(1-p), 1e-9, None)
        g = Xv.T @ (yv - p) - ridge*b
        H = Xv.T @ (Xv*W[:, None]) + ridge*np.eye(Xv.shape[1])
        step = np.linalg.solve(H, g); b += step
        if np.max(np.abs(step)) < 1e-9: break
    return pd.Series(b, index=cols)


def hazard_design(df, t_levels):
    X = pd.DataFrame(index=df.index); X["intercept"] = 1.0
    X["pick_pct_std"] = df["pick_pct_std"].astype(float).values
    for p in POS:
        if p != REF_POS:
            X[f"pos_{p}"] = (df["pos_group"] == p).astype(float).values
    for t in t_levels:
        if t != 1:
            X[f"t_{t}"] = (df["t"] == t).astype(float).values
    return X


def predict_h(beta, pps, pos, t):
    z = beta["intercept"] + beta["pick_pct_std"]*pps
    if pos != REF_POS and f"pos_{pos}" in beta: z += beta[f"pos_{pos}"]
    if t != 1 and f"t_{t}" in beta: z += beta[f"t_{t}"]
    return sigmoid(z)


def survival_curve(beta, pps, pos, years=8):
    S = [1.0]
    for t in range(2, years + 1):
        S.append(S[-1] * (1 - predict_h(beta, pps, pos, t - 1)))
    return np.array(S)


# ---------------- conventional trade-value chart ----------------
# Standard "Jimmy Johnson" pick values.
JJ_PICKS = [1, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224]
JJ_VALS  = [3000, 1800, 1400, 1200, 1000, 740, 590, 500, 420, 340, 270, 190, 112, 68, 44, 27.6, 11.2, 2]


def jj_value(pick):
    return float(np.interp(pick, JJ_PICKS, JJ_VALS))


# ================================================================
def build_draft_strategy(curse, spos, outdir):
    rows = []
    for _, r in curse.sort_values("curse_index", ascending=False).iterrows():
        pos = r["pos_group"]; ci = r["curse_index"]
        target = bin_to_round(r["peak_bin"])
        if ci >= 0.40:
            verdict = f"Avoid the top; best value in {target}"
        elif ci <= 0.10:
            verdict = "Premium at the top is justified"
        else:
            verdict = f"Solid value in {target}"
        rows.append({"position": pos, "tier": r["tier"], "target_round": target,
                     "peak_surplus": r["peak_surplus"], "top_pick_surplus": r["top_surplus"],
                     "curse_index": ci, "recommendation": verdict})
    tab = pd.DataFrame(rows)
    tab.to_csv(outdir / "draft_strategy_table.csv", index=False)
    print("\n  DRAFT STRATEGY BY POSITION")
    print(f"    {'pos':<7}{'target':<10}{'curse':>7}   recommendation")
    for _, r in tab.iterrows():
        print(f"    {r['position']:<7}{r['target_round']:<10}{r['curse_index']:>7.2f}   {r['recommendation']}")

    # figure: surplus vs pick bin, one line per position, peak marked
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    order = curse.sort_values("curse_index")["pos_group"].tolist()
    cmap = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, pos in enumerate(order):
        s = spos[spos.pos_group == pos].sort_values("mid_pick")
        qb = pos == "QB"
        ax.plot(s.mid_pick, s.exp_surplus, marker="o", ms=4,
                lw=2.8 if qb else 1.6, color=ACCENT if qb else cmap[i],
                zorder=6 if qb else 3, label=pos)
        pk = s.loc[s.exp_surplus.idxmax()]
        ax.scatter([pk.mid_pick], [pk.exp_surplus], s=90, facecolors="none",
                   edgecolors=ACCENT if qb else cmap[i], linewidths=2, zorder=7)
    ax.set_xlabel("Draft pick"); ax.set_ylabel("Expected surplus (cap share)")
    ax.set_title("Where each position pays off: surplus peaks by draft pick\n(circles mark the best-value pick range)")
    ax.legend(ncol=2, frameon=False, loc="upper right", title="Position")
    ax.set_xlim(0, 200)
    fig.savefig(outdir / "fig_draft_strategy.pdf"); plt.close(fig)
    return tab


def build_pick_value(slot, outdir):
    s = slot.sort_values("mid_pick").copy()
    s["jj_value"] = s["mid_pick"].apply(jj_value)
    # normalize both to share of their total, so they are comparable
    s["surplus_pos"] = np.clip(s["exp_surplus"], 0, None)
    s["surplus_share"] = 100 * s["surplus_pos"] / s["surplus_pos"].sum()
    s["jj_share"] = 100 * s["jj_value"] / s["jj_value"].sum()
    s[["bin", "mid_pick", "exp_surplus", "jj_value", "surplus_share", "jj_share"]].to_csv(
        outdir / "pick_value_chart.csv", index=False)
    print("\n  PICK TRADE VALUE: conventional chart vs surplus-based")
    print(f"    {'pick':>6}{'conv %':>9}{'surplus %':>11}   read")
    for _, r in s.iterrows():
        read = "conv OVERvalues" if r.jj_share > r.surplus_share + 1 else \
               ("conv UNDERvalues" if r.jj_share < r.surplus_share - 1 else "~fair")
        print(f"    {int(r.mid_pick):>6}{r.jj_share:>9.1f}{r.surplus_share:>11.1f}   {read}")

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(s.mid_pick, s.jj_share, marker="s", ms=5, lw=2.4, color=GREY,
            label="Conventional chart (what teams trade on)")
    ax.plot(s.mid_pick, s.surplus_share, marker="o", ms=5, lw=2.6, color=ACCENT,
            label="Surplus-based value (what picks are worth)")
    ax.set_xlabel("Draft pick"); ax.set_ylabel("Share of total draft value (%)")
    ax.set_title("The market overpays for the very top of the draft")
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlim(0, 200)
    # annotate the top-pick gap
    top = s.iloc[0]
    ax.annotate("conventional chart\novervalues top picks",
                xy=(top.mid_pick, top.jj_share), xytext=(40, top.jj_share + 2),
                fontsize=9, color=GREY,
                arrowprops=dict(arrowstyle="->", color=GREY, lw=1))
    fig.savefig(outdir / "fig_pick_value.pdf"); plt.close(fig)
    return s


def build_survival(py, outdir):
    t_levels = sorted([t for t in py["t"].dropna().unique() if 1 <= t <= 12])
    beta = fit_logit(hazard_design(py, t_levels), py["y"])
    profiles = [("Top-5 QB", -1.69, "QB", ACCENT),
                ("Top-15 OL", -1.53, "OL", BLUE),
                ("2nd-round RB", -1.06, "RB_FB", GREEN),
                ("6th-round DB", 0.71, "DB", PURPLE)]
    years = 6
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    rows = []
    for name, pps, pos, colr in profiles:
        S = survival_curve(beta, pps, pos, years=years)
        ax.plot(range(1, years + 1), S, marker="o", ms=5, lw=2.4, color=colr, label=name)
        rows.append({"profile": name, "pos": pos, "pick_pct_std": pps,
                     "P_reach_yr3": round(float(S[2]), 3),
                     "P_reach_yr4": round(float(S[3]), 3),
                     "exp_years": round(float(S.sum()), 2)})
    ax.axvline(4, color=GREY, ls=":", lw=1.2)
    ax.text(4.05, 0.05, "typical guarantee window", fontsize=9, color=GREY, rotation=90, va="bottom")
    ax.set_xlabel("Season in career"); ax.set_ylabel("Probability still on a roster")
    ax.set_title("How likely is a player to last? (survival by draft profile)")
    ax.set_ylim(0, 1.02); ax.legend(frameon=False, loc="upper right")
    fig.savefig(outdir / "fig_survival_profiles.pdf"); plt.close(fig)
    tab = pd.DataFrame(rows)
    tab.to_csv(outdir / "survival_profiles.csv", index=False)
    print("\n  SURVIVAL BY PROFILE (agent / guarantee framing)")
    print(f"    {'profile':<15}{'P(reach yr3)':>13}{'P(reach yr4)':>13}{'exp years':>11}")
    for _, r in tab.iterrows():
        print(f"    {r['profile']:<15}{r['P_reach_yr3']:>13}{r['P_reach_yr4']:>13}{r['exp_years']:>11}")
    return tab, beta


def build_bust_timeline(py, outdir):
    """Among players who exit within their first 6 years, what share have exited
    by year t? Shows how fast a pick's outcome resolves, by draft tier."""
    py = py[py.player_id != 0].copy()
    first = py.sort_values("t").groupby("player_id")
    exit_year = first.apply(lambda g: g.loc[g.y == 1, "t"].min() if (g.y == 1).any() else np.nan)
    pick = first["pick_pct_std"].first()
    info = pd.DataFrame({"exit_year": exit_year, "pps": pick}).dropna(subset=["pps"])
    info["tier"] = pd.cut(info["pps"], [-10, -0.7, 0.3, 10],
                          labels=["Early (R1-2)", "Middle (R3-5)", "Late (R6-7)"])
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    rows = []
    colrs = {"Early (R1-2)": ACCENT, "Middle (R3-5)": BLUE, "Late (R6-7)": GREEN}
    for tier in ["Early (R1-2)", "Middle (R3-5)", "Late (R6-7)"]:
        sub = info[info.tier == tier]
        exits = sub["exit_year"].dropna()
        exits = exits[exits <= 6]
        if len(exits) == 0: continue
        cum = [(exits <= t).mean() for t in range(1, 7)]
        ax.plot(range(1, 7), np.array(cum) * 100, marker="o", ms=5, lw=2.4,
                color=colrs[tier], label=tier)
        for t in range(1, 7):
            rows.append({"tier": tier, "year": t, "pct_of_exits_resolved": round(100*cum[t-1], 1)})
    ax.set_xlabel("Season in career"); ax.set_ylabel("Share of eventual exits already occurred (%)")
    ax.set_title("When a pick's outcome becomes knowable")
    ax.legend(frameon=False, loc="lower right", title="Draft tier")
    ax.set_ylim(0, 100)
    fig.savefig(outdir / "fig_bust_timeline.pdf"); plt.close(fig)
    tab = pd.DataFrame(rows)
    tab.to_csv(outdir / "bust_timeline.csv", index=False)
    print("\n  BUST-RESOLUTION TIMELINE (scouting framing)")
    piv = tab.pivot(index="year", columns="tier", values="pct_of_exits_resolved")
    print(piv.to_string())
    return tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-year", required=True)
    ap.add_argument("--surplus-slot", required=True)
    ap.add_argument("--surplus-pos", required=True)
    ap.add_argument("--curse", required=True)
    ap.add_argument("--outdir", default="Figures")
    a = ap.parse_args()
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    print("=" * 60); print("BUSINESS APPLICATIONS OF THE DRAFT MODELS"); print("=" * 60)

    py = pd.read_csv(a.person_year, low_memory=False)
    slot = pd.read_csv(a.surplus_slot)
    spos = pd.read_csv(a.surplus_pos)
    curse = pd.read_csv(a.curse)

    build_draft_strategy(curse, spos, outdir)
    build_pick_value(slot, outdir)
    build_survival(py, outdir)
    build_bust_timeline(py, outdir)
    print(f"\n  All tables and figures written to {outdir}/")


if __name__ == "__main__":
    main()
