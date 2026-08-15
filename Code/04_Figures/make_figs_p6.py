"""
make_figs_p6.py
===============
Regenerates the four figures for Presentation 6 from the result CSVs already in
Data/Processed. Run after estimate_pick_validation.py, estimate_draft_backtest.py,
estimate_qb_premium.py, and estimate_cox_lifetables.py.

Local paths:
  reads  Data/Processed/*.csv
  writes Figures/*.pdf

USAGE:
  (run from the project root)
  python3 make_figs_p6.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ---- LOCAL PATHS ----
DATA = Path("Data/Processed")
FIG = Path("Figures")
FIG.mkdir(parents=True, exist_ok=True)

# ---- Cox / logit headline numbers (from your model runs) ----
# pooled: discrete-time logit OR vs Cox HR; defensive: same pair
LOGIT = {"pooled": 1.541, "defensive": 1.274}
COX = {"pooled": 1.500, "defensive": 1.261}

plt.rcParams.update({
    "font.family": "serif", "font.size": 13, "axes.titlesize": 14,
    "axes.labelsize": 12, "legend.fontsize": 10, "axes.grid": True,
    "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})
ACCENT = "#C04000"; GREY = "#555555"; BLUE = "#1f77b4"


# =====================================================================
# Fig 1: realized surplus by pick range  (from estimate_pick_validation.py)
# =====================================================================
by = pd.read_csv(DATA / "pick_validation_by_bin.csv")
fig, ax = plt.subplots(figsize=(8.2, 4.8))
x = np.arange(len(by)); w = 0.38
ax.bar(x - w/2, by["mean_gross"], w, color=GREY, alpha=0.85,
       label="Gross value earned (2nd contract)")
ax.bar(x - w/2, by["mean_rookie_cost"], w, color="none", edgecolor="k",
       hatch="///", lw=0.8, label="Rookie cost")
ax.bar(x + w/2, by["mean_surplus"], w, color=ACCENT, alpha=0.9,
       label="Realized surplus (value - cost)")
peak = int(by["mean_surplus"].idxmax())
ymax = float(by["mean_gross"].max())
ax.set_ylim(0, ymax * 1.30)                      # headroom so nothing collides
ax.annotate("surplus peaks here,\nnot at #1",
            xy=(peak + w/2, by["mean_surplus"][peak]),
            xytext=(peak + w/2, ymax * 1.16),    # sits in the headroom, above all bars
            ha="center", fontsize=10, color=ACCENT,
            arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.4))
ax.set_xticks(x); ax.set_xticklabels(by["bin"])
ax.set_xlabel("Draft pick range"); ax.set_ylabel("Cap share")
ax.legend(frameon=False, loc="upper right", ncol=1)   # no internal title: the slide supplies it
fig.savefig(FIG / "fig_realized_surplus.pdf"); plt.close(fig)


# =====================================================================
# Fig 2: backtest efficiency by cohort  (from estimate_draft_backtest.py)
# =====================================================================
bt = pd.read_csv(DATA / "draft_backtest_by_cohort.csv")
fig, ax = plt.subplots(figsize=(8.6, 4.8))
x = np.arange(len(bt)); w = 0.4
# scaled x100,000 purely so the axis reads in whole numbers
ax.bar(x - w/2, bt["eff_top"] * 1e5, w, color=GREY, alpha=0.85,
       label="Top picks (1-12)")
ax.bar(x + w/2, bt["eff_value"] * 1e5, w, color=ACCENT, alpha=0.9,
       label="Mid-round picks (33-96)")
ax.set_xticks(x); ax.set_xticklabels(bt["cohort"].astype(int), rotation=45, fontsize=9)
ax.set_xlabel("Held-out draft class")
ax.set_ylabel("Surplus per unit of draft capital\n(x100,000)")
ax.axhline(0, color="k", lw=1)   # no internal title: the slide supplies it
ax.legend(frameon=False, loc="upper left")
fig.savefig(FIG / "fig_backtest_efficiency.pdf"); plt.close(fig)


# =====================================================================
# Fig 3: Cox vs logit consistency
# =====================================================================
fig, ax = plt.subplots(figsize=(7.6, 4.4))
labels = ["Pooled\n(all positions)", "Defensive\nplayers"]
logit = [LOGIT["pooled"], LOGIT["defensive"]]
cox = [COX["pooled"], COX["defensive"]]
x = np.arange(2); w = 0.35
ax.bar(x - w/2, logit, w, color=ACCENT, alpha=0.9,
       label="My discrete-time logit (odds ratio)")
ax.bar(x + w/2, cox, w, color=BLUE, alpha=0.9,
       label="Standard Cox model (hazard ratio)")
for i, (l, c) in enumerate(zip(logit, cox)):
    ax.annotate(f"{l:.2f}", (i - w/2, l), xytext=(0, 3),
                textcoords="offset points", ha="center", fontsize=10)
    ax.annotate(f"{c:.2f}", (i + w/2, c), xytext=(0, 3),
                textcoords="offset points", ha="center", fontsize=10)
ax.axhline(1, color="k", ls="--", lw=1.2)
ax.text(1.42, 1.01, "no effect", fontsize=9, ha="right")
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(1, 1.65)
ax.set_ylabel("Effect of a later draft pick on exit")
ax.legend(frameon=False, loc="upper right")
fig.savefig(FIG / "fig_cox_vs_logit.pdf"); plt.close(fig)


# =====================================================================
# Fig 4: QB premium vs on-field scarcity  (from estimate_qb_premium.py)
# =====================================================================
qb = pd.read_csv(DATA / "qb_premium_scarcity.csv")
fig, ax = plt.subplots(figsize=(8.2, 4.8))
for _, r in qb.iterrows():
    c = ACCENT if r["pos_group"] == "QB" else (BLUE if r["pos_group"] == "RB_FB" else GREY)
    bold = "bold" if r["pos_group"] in ("QB", "RB_FB") else "normal"
    ax.scatter(r["on_field"], r["value_index"], s=150, color=c, zorder=5)
    ax.annotate(r["pos_group"], (r["on_field"], r["value_index"]),
                xytext=(8, 3), textcoords="offset points", fontsize=11,
                color=c, fontweight=bold)
xs = np.linspace(0.8, 5.2, 10)
b = np.polyfit(qb["on_field"], qb["value_index"], 1)
ax.plot(xs, np.polyval(b, xs), color=GREY, ls="--", lw=1.5,
        label="if scarcity explained value")
qb_v = qb.loc[qb["pos_group"] == "QB", "value_index"].iloc[0]
rb_v = qb.loc[qb["pos_group"] == "RB_FB", "value_index"].iloc[0]
ax.annotate("", xy=(1, qb_v), xytext=(1, rb_v),
            arrowprops=dict(arrowstyle="<->", color=ACCENT, lw=2))
ax.text(1.15, (qb_v + rb_v) / 2, f"same scarcity,\n{qb_v/rb_v:.1f}x the value",
        fontsize=10, color=ACCENT)
ax.set_xlabel("Players of this position on the field at once")
ax.set_ylabel("Positional value index")
ax.legend(frameon=False, loc="upper right")
fig.savefig(FIG / "fig_qb_scarcity.pdf"); plt.close(fig)



# =====================================================================
# Fig 5: life table -- survival by draft tier  (from estimate_cox_lifetables.py)
# =====================================================================
lt = pd.read_csv(DATA / "life_table_by_tier.csv")
fig, ax = plt.subplots(figsize=(8.2, 4.8))
order = ["Early (R1-2)", "Middle (R3-5)", "Late (R6-7)"]
cols = {"Early (R1-2)": ACCENT, "Middle (R3-5)": BLUE, "Late (R6-7)": "#2ca02c"}
for tier in order:
    sub = lt[lt["tier"] == tier].sort_values("t")
    sub = sub[sub["t"] <= 10]                      # beyond yr 10 the cells are thin
    if len(sub) == 0:
        continue
    ax.plot(sub["t"], sub["survival"], marker="o", ms=5, lw=2.4,
            color=cols[tier], label=tier)
    y4 = sub.loc[sub["t"] == 4, "survival"]
    if len(y4):
        ax.annotate(f"{float(y4.iloc[0])*100:.0f}%", (4, float(y4.iloc[0])),
                    xytext=(6, 6), textcoords="offset points",
                    fontsize=10, color=cols[tier], fontweight="bold")
ax.axvline(4, color=GREY, ls=":", lw=1.2)
ax.text(4.08, 0.03, "end of rookie deal", fontsize=9, color=GREY, rotation=90, va="bottom")
ax.set_xlabel("Season in career")
ax.set_ylabel("Share still on an NFL roster")
ax.set_ylim(0, 1.02)
ax.set_xticks(range(1, 11))
ax.legend(title="Draft tier", frameon=False, loc="upper right")
fig.savefig(FIG / "fig_life_table.pdf"); plt.close(fig)


print("Figures written to", FIG)
for f in ["fig_realized_surplus.pdf", "fig_backtest_efficiency.pdf",
          "fig_cox_vs_logit.pdf", "fig_qb_scarcity.pdf", "fig_life_table.pdf"]:
    print("  ", f)
