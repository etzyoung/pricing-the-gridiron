"""Build presentation-4 figures (matplotlib). Priority: readability, no overlap.

Local paths:
  reads result CSVs from   Data/Processed
  reads person-year from   Data/Processed
  writes figure PDFs to    Figures
"""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ---- LOCAL PATHS ----
DATA = Path("Data/Processed")   # result CSVs live here
FIG  = Path("Figures")             # figures written here
PERSON_YEAR = DATA / "multi_cohort_contracts_person_year.csv"      # for the missingness figure
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 14,
    "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 11,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
})
ACCENT = "#C04000"; GREY = "#555555"

# ---- Fig 1: value floor by quantile ----
fl = pd.read_csv(DATA / "quantile_process_position_floors_cap_share.csv")
piv = fl.pivot(index="q", columns="pos_group", values="floor")
order = piv.loc[0.95].sort_values(ascending=False).index.tolist()
fig, ax = plt.subplots(figsize=(8.0, 4.8))
cmap = plt.cm.tab10(np.linspace(0, 1, 10))
for i, pos in enumerate(order):
    qb = pos == "QB"
    ax.plot(piv.index, piv[pos], marker="o", ms=4,
            lw=3.0 if qb else 1.6, color=ACCENT if qb else cmap[i],
            zorder=6 if qb else 3, label=pos)
ax.set_xlabel("Quantile $\\tau$"); ax.set_ylabel("Value floor (cap share)")
ax.set_title("Position premium is a tail phenomenon")
ax.set_xlim(0.06, 0.99)
ax.axvline(0.85, color=GREY, ls=":", lw=1.2)
ax.legend(title="Position (top to bottom at $\\tau{=}0.95$)", ncol=2,
          loc="upper left", framealpha=0.9, handlelength=1.6)
fig.savefig(FIG / "fig_quantile_floors.pdf"); plt.close(fig)

# ---- Fig 2: pick-percentile coefficient path ----
co = pd.read_csv(DATA / "quantile_process_coefficients_cap_share.csv")
pk = co[co.coefficient == "pick_pct_std"].sort_values("q")
fig, ax = plt.subplots(figsize=(8.0, 4.8))
ax.fill_between(pk.q, pk.ci_lo, pk.ci_hi, color=ACCENT, alpha=0.18,
                label="95% bootstrap band")
ax.plot(pk.q, pk.estimate, marker="o", ms=5, lw=2.6, color=ACCENT,
        label="pick percentile coefficient")
ax.axhline(0, color=GREY, ls="--", lw=1.2)
ax.set_xlabel("Quantile $\\tau$")
ax.set_ylabel("Coefficient on pick percentile")
ax.set_title("Draft-position value gradient steepens in the tail")
ax.legend(frameon=False, loc="lower left")
fig.savefig(FIG / "fig_pick_path.pdf"); plt.close(fig)

# ---- Fig 3: AUC benchmark bars ----
au = pd.read_csv(DATA / "hazard_benchmark_auc_core.csv")
models = ["logit", "gam", "rf", "gbm"]; labels = ["Logit", "GAM", "RF", "GBM"]
ho = au[au.evaluation == "forward_holdout"].set_index("model")["auc"]
cv = au[au.evaluation.str.startswith("cv")].set_index("model")
fig, ax = plt.subplots(figsize=(8.0, 4.8))
x = np.arange(len(models)); w = 0.38
b1 = ax.bar(x - w/2, [ho[m] for m in models], w, color=ACCENT, alpha=0.85,
            label="Forward holdout (2015-2020)")
b2 = ax.bar(x + w/2, [cv.loc[m, "auc"] for m in models], w, color=GREY, alpha=0.8,
            yerr=[cv.loc[m, "auc_sd"] for m in models], capsize=4,
            label="Grouped 5-fold CV")
ax.axhline(0.5, color="k", ls="--", lw=1.2)
ax.text(len(models)-0.55, 0.508, "random guess (0.5)", fontsize=10, ha="right")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylim(0.5, 0.74); ax.set_ylabel("Out-of-sample AUC")
ax.set_title("Interpretable logit reaches the flexible-model ceiling")
for b in list(b1) + list(b2):
    ax.annotate(f"{b.get_height():.3f}", (b.get_x()+b.get_width()/2, b.get_height()),
                xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10)
ax.legend(frameon=False, loc="upper left", ncol=1)
fig.savefig(FIG / "fig_auc_benchmark.pdf"); plt.close(fig)

# ---- Fig 4: time-dependent AUC ----
bt = pd.read_csv(DATA / "hazard_benchmark_auc_by_time_core.csv")
fig, ax = plt.subplots(figsize=(8.0, 4.8))
col = {"logit": ACCENT, "gam": "#1f77b4", "rf": "#2ca02c", "gbm": "#9467bd"}
for m in models:
    s = bt[bt.model == m]
    ax.plot(s.t, s.auc, marker="o", ms=4, lw=2.6 if m == "logit" else 1.8,
            color=col[m], label=m.upper())
ax.axhline(0.5, color="k", ls="--", lw=1.2)
ax.set_xlabel("Season in career $t$"); ax.set_ylabel("Time-dependent AUC")
ax.set_title("Exit is predictable early, idiosyncratic late")
ax.set_xticks(sorted(bt.t.unique()))
ax.legend(frameon=False, ncol=4, loc="upper right")
ax.set_ylim(0.45, 0.80)
fig.savefig(FIG / "fig_auc_by_time.pdf"); plt.close(fig)

# ---- Fig 5: concentration curves ----
cc = pd.read_csv(DATA / "surplus_concentration_curve.csv")
fig, ax = plt.subplots(figsize=(8.0, 4.8))
ax.plot([0, 1], [0, 1], color="k", ls="--", lw=1.2, label="equal share (diagonal)")
style = {"ALL": (ACCENT, 3.0), "premium": ("#1f77b4", 2.0), "non_premium": ("#2ca02c", 2.0)}
name = {"ALL": "All picks", "premium": "Premium (QB/WR-TE/OL/DL)", "non_premium": "Non-premium"}
for g in ["ALL", "premium", "non_premium"]:
    s = cc[cc.group == g]
    if len(s):
        ax.plot(s.cum_share_picks, s.cum_share_surplus, color=style[g][0],
                lw=style[g][1], label=name[g])
ax.set_xlabel("Cumulative share of picks (best to worst)")
ax.set_ylabel("Cumulative share of surplus")
ax.set_title("Surplus concentrates in early picks; tiers cross near top")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(frameon=False, loc="upper left")
fig.savefig(FIG / "fig_concentration.pdf"); plt.close(fig)

# ---- Fig 6: Lorenz ----
lz = pd.read_csv(DATA / "surplus_lorenz_curve.csv")
summ = pd.read_csv(DATA / "concentration_summary.csv")
gini = summ[summ.group == "ALL"]["gini_surplus"].iloc[0]
fig, ax = plt.subplots(figsize=(8.0, 4.8))
ax.plot([0, 1], [0, 1], color="k", ls="--", lw=1.2, label="line of equality")
ax.plot(lz.cum_share_pop, lz.cum_share_surplus_sorted, color=ACCENT, lw=3.0,
        label="Lorenz curve of surplus")
ax.fill_between(lz.cum_share_pop, lz.cum_share_surplus_sorted, lz.cum_share_pop,
                color=ACCENT, alpha=0.12)
ax.set_xlabel("Cumulative share of players (low to high surplus)")
ax.set_ylabel("Cumulative share of surplus")
ax.set_title("Surplus inequality across slots is moderate")
ax.text(0.06, 0.82, f"Gini = {gini:.2f}", fontsize=15, color=ACCENT, fontweight="bold")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(frameon=False, loc="lower right")
fig.savefig(FIG / "fig_lorenz.pdf"); plt.close(fig)

# ---- Fig 7: combine missingness by position ----
df = pd.read_csv(PERSON_YEAR, low_memory=False)
pl = (df.sort_values("season").groupby("player_id")
        .agg(pos=("pos_group", "first"), forty=("forty_std", "first"),
             bench=("bench_std", "first"), bmi=("bmi_std", "first")).reset_index())
pl = pl[pl.player_id != 0]
miss = (pl.forty.abs() < 1e-9) | (pl.bench.abs() < 1e-9) | (pl.bmi.abs() < 1e-9)
pl["miss"] = miss.values
rate = pl.groupby("pos").miss.mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8.0, 4.8))
cols = [ACCENT if p in ("QB", "ST") else GREY for p in rate.index]
ax.bar(rate.index, rate.values*100, color=cols, alpha=0.85)
ax.set_ylabel("Combine missing (any drill), %")
ax.set_title("Combine missingness is position-driven")
for i, (p, v) in enumerate(rate.items()):
    ax.annotate(f"{v*100:.0f}%", (i, v*100), xytext=(0, 3),
                textcoords="offset points", ha="center", fontsize=11)
ax.set_ylim(0, 108)
fig.savefig(FIG / "fig_missingness.pdf"); plt.close(fig)

print("Figures written to", FIG)
for f in sorted(FIG.glob("*.pdf")):
    print(" ", f.name)
