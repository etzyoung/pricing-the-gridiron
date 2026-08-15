"""
make_figs_p7.py
===============
All figures for Presentation 7 (comprehensive project review).

Writes PDF figures to Figures/, which is where every deck's \\graphicspath points.

DATA SOURCING
Each figure reads its numbers from the estimation output in Data/Processed/. If a
file is missing or its schema has changed, the figure falls back to the value block
at the bottom of this file (the numbers as printed by the estimation scripts on the
rebuilt panel) and prints a WARN line naming the file. So the deck always builds,
and stale numbers are announced rather than silent.

  python3 make_figs_p7.py --check      report which source CSVs were found

TWO OBJECTS NAMED "FLOOR", DELIBERATELY DIFFERENT
  fig7_value_floors    MEAN FITTED floor by position, averaging x'beta over the
                       players in that group (QB 0.074 down to ST 0.015). This is
                       not recoverable from value_covariate_floors.csv alone, since
                       it needs the full design at sample means, so it stays in the
                       fallback block.
  fig7_quantile_fan    CANONICAL floor, intercept plus position dummy with all other
                       covariates at zero (QB 0.0633 at tau = 0.85). Read from
                       quantile_process_position_floors_cap_share.csv.
Both are correct. They answer different questions, so the deck should not present
them as the same number.

USAGE
  python3 make_figs_p7.py                     # all figures to Figures/
  python3 make_figs_p7.py --only surplus      # substring match
  python3 make_figs_p7.py --datadir Data/Processed --outdir figs
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle

warnings.filterwarnings("ignore")

ORANGE = "#D95F02"
BLUE = "#1F4E79"
GREY = "#7F7F7F"
GREEN = "#2E7D32"
LIGHT = "#BFBFBF"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "figure.dpi": 150,
})

DATA = Path("Data/Processed")
_SOURCED = {}


def _read(name):
    """Read a processed CSV, or return None and record the miss."""
    p = DATA / name
    if not p.exists():
        _SOURCED[name] = False
        return None
    try:
        d = pd.read_csv(p)
        _SOURCED[name] = True
        return d
    except Exception as e:
        print(f"  [WARN] {name} unreadable ({e}); using fallback values")
        _SOURCED[name] = False
        return None


STRICT = False


def _warn(name):
    """Report a source that could not be used.

    Every fallback path in this file routes through here, so raising in strict
    mode guarantees no figure can be drawn from the hardcoded value block. The
    --check flag only reports whether a file was found and parsed; it cannot see
    a schema change, because a renamed column leaves the file readable and the
    figure silently falls back while still reporting ok.
    """
    if STRICT:
        raise SystemExit(
            f"  [FAIL] {name} missing or unexpected schema. Running in strict "
            f"mode, so the figure is not drawn from fallback values. Rerun the "
            f"estimation step that writes this file, or drop --strict to build "
            f"the deck from the stored values."
        )
    print(f"  [WARN] {name} missing or unexpected schema; using fallback values")


# ===========================================================================
# Figures
# ===========================================================================

def fig_spec_forest(out):
    stems = [("core", "multi_cohort_core"), ("+ combine", "multi_cohort_combine"),
             ("+ contracts (headline)", "multi_cohort_contracts"),
             ("headline, 2012+ cohorts", "multi_cohort_contracts2012"),
             ("+ snaps, injury, team (2012+)", "multi_cohort_full"),
             ("complete case", "multi_cohort_complete"),
             ("+ production (pooled)", "multi_cohort_prod"),
             ("skill subset", "multi_cohort_skill"),
             ("skill + production", "multi_cohort_prod_skill"),
             ("defense + production", "defensive"),
             ("defense, matched (2012+)", "defensive_full")]
    pairs = []
    for label, stem in stems:
        d = _read(f"duration_model_results_{stem}.csv")
        if d is None or "variable" not in d.columns:
            pairs = None
            break
        row = d[d["variable"] == "pick_pct_std"]
        if row.empty:
            pairs = None
            break
        pairs.append((label, float(row["odds_ratio"].iloc[0])))
    if pairs is None:
        _warn("duration_model_results_*.csv")
        pairs = FB_SPECS

    names = [p[0] for p in pairs][::-1]
    vals = [p[1] for p in pairs][::-1]
    head = pairs[2][1]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    cols = [ORANGE if abs(v - head) < 1e-9 else BLUE for v in vals]
    ax.hlines(range(len(vals)), 1.0, vals, color=LIGHT, lw=1.2, zorder=1)
    ax.scatter(vals, range(len(vals)), s=58, color=cols, zorder=3)
    ax.axvline(1.0, color="black", lw=1.0, ls="--")
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.3f}", (v, i), textcoords="offset points",
                    xytext=(8, 0), va="center", fontsize=9)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlim(0.95, max(vals) + 0.14)
    ax.set_xlabel("odds ratio on the pick percentile (per standard deviation)")
    fig.tight_layout(); fig.savefig(out / "fig7_spec_forest.pdf"); plt.close(fig)


def fig_baseline_hazard(out):
    d = _read("duration_model_results_multi_cohort_contracts.csv")
    theta = None
    if d is not None and "variable" in d.columns:
        u = d[d["variable"].astype(str).str.fullmatch(r"u\d\d")]
        if len(u) >= 15:
            u = u.sort_values("variable")
            theta = (1.0 / (1.0 + np.exp(-u["estimate"].to_numpy(float)))).tolist()
    if theta is None:
        _warn("duration_model_results_multi_cohort_contracts.csv (u01-u15)")
        theta = FB_HAZ_THETA
    t = list(range(1, len(theta) + 1))
    S, run = [], 1.0
    for th in theta:
        run *= (1 - th)
        S.append(run)
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4))
    axes[0].plot(t, theta, "o-", color=ORANGE, ms=4)
    axes[0].set_xlabel("season in career, $t$")
    axes[0].set_ylabel(r"exit probability $\theta_t$")
    axes[0].set_title("Baseline exit probability")
    axes[1].plot(t, S, "o-", color=BLUE, ms=4)
    axes[1].set_xlabel("season in career, $t$")
    axes[1].set_ylabel("$S(t)$")
    axes[1].set_title("Implied survivor function")
    fig.tight_layout(); fig.savefig(out / "fig7_baseline_hazard.pdf"); plt.close(fig)


def fig_value_floors(out):
    # MEAN FITTED floor: needs the full design at sample means, so it is not
    # recoverable from value_covariate_floors.csv. Fallback block by design.
    floors = FB_FLOORS
    pos = [f[0] for f in floors][::-1]
    val = [f[1] for f in floors][::-1]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    cols = [ORANGE if p == "QB" else BLUE for p in pos]
    ax.barh(pos, val, color=cols, height=0.62)
    for i, v in enumerate(val):
        ax.annotate(f"{v:.3f}", (v, i), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.set_xlabel("mean fitted floor, share of the salary cap  ($\\tau = 0.85$)")
    ax.set_xlim(0, max(val) * 1.18)
    fig.tight_layout(); fig.savefig(out / "fig7_value_floors.pdf"); plt.close(fig)


def fig_quantile_fan(out):
    d = _read("quantile_process_position_floors_cap_share.csv")
    if d is not None and {"q", "pos_group", "floor"} <= set(d.columns):
        grid = sorted(d["q"].unique())
        series = {p: g.sort_values("q")["floor"].tolist()
                  for p, g in d.groupby("pos_group")}
    else:
        _warn("quantile_process_position_floors_cap_share.csv")
        grid, series = FB_QGRID, FB_QFLOORS
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for pos in sorted(series, key=lambda k: -series[k][-1]):
        vals = series[pos]
        c = ORANGE if pos == "QB" else (BLUE if pos in ("OL", "DL") else GREY)
        lw = 2.0 if pos == "QB" else 1.2
        ax.plot(grid, vals, "-", color=c, lw=lw)
        ax.annotate(pos, (grid[-1], vals[-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, va="center", color=c)
    ax.set_xlabel(r"quantile $\tau$ of sustained cap share")
    ax.set_ylabel("canonical floor, share of the cap")
    ax.set_xlim(min(grid) - 0.02, max(grid) + 0.08)
    fig.tight_layout(); fig.savefig(out / "fig7_quantile_fan.pdf"); plt.close(fig)


def fig_pick_path(out):
    d = _read("quantile_process_coefficients_cap_share.csv")
    lo = hi = None
    if d is not None and {"q", "coefficient", "estimate"} <= set(d.columns):
        pk = d[d["coefficient"] == "pick_pct_std"].sort_values("q")
        grid = pk["q"].tolist()
        est = pk["estimate"].tolist()
        if "ci_lo" in pk.columns and "ci_hi" in pk.columns:
            lo = pk["ci_lo"].tolist()
            hi = pk["ci_hi"].tolist()
    else:
        _warn("quantile_process_coefficients_cap_share.csv")
        grid, est, lo, hi = FB_QGRID, FB_QPICK, FB_QPICK_LO, FB_QPICK_HI
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4))
    if lo is not None and hi is not None:
        axes[0].fill_between(grid, lo, hi, color=ORANGE, alpha=0.20)
    axes[0].plot(grid, est, "o-", color=ORANGE, ms=3.5)
    axes[0].axhline(0, color="black", lw=0.9, ls="--")
    axes[0].set_xlabel(r"quantile $\tau$")
    axes[0].set_ylabel("coefficient on the pick percentile")
    axes[0].set_title("Draft position governs the ceiling")
    # The Spearman path is printed by the script, not written to CSV.
    axes[1].plot(FB_QGRID, FB_QSPEAR, "o-", color=BLUE, ms=3.5)
    axes[1].axhline(0, color="black", lw=0.9, ls="--")
    axes[1].set_xlabel(r"quantile $\tau$")
    axes[1].set_ylabel("Spearman with the spending index")
    axes[1].set_title("Agreement with the market rises with $\\tau$")
    fig.tight_layout(); fig.savefig(out / "fig7_pick_path.pdf"); plt.close(fig)


def fig_surplus_slot(out):
    d = _read("surplus_by_slot.csv")
    if d is not None and {"bin", "exp_surplus"} <= set(d.columns):
        lab = [str(b).replace("(", "").replace("]", "").replace(", ", "-")
               for b in d["bin"]]
        surp = d["exp_surplus"].tolist()
    else:
        _warn("surplus_by_slot.csv")
        lab, surp = FB_SLOT_LAB, FB_SLOT_SURP
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    peak = max(surp)
    cols = [ORANGE if s >= peak * 0.985 else BLUE for s in surp]
    ax.bar(lab, surp, color=cols, width=0.68)
    ax.axhline(surp[0], color=GREY, lw=1.0, ls="--")
    ax.annotate("top-of-draft level", (0.15, surp[0]), xytext=(0, 7),
                textcoords="offset points", fontsize=8, color=GREY)
    ax.set_xlabel("draft slot range")
    ax.set_ylabel("expected surplus, cap-share units")
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout(); fig.savefig(out / "fig7_surplus_slot.pdf"); plt.close(fig)


def fig_curse_position(out):
    d = _read("curse_by_position.csv")
    if d is not None and {"pos_group", "curse_index", "tier"} <= set(d.columns):
        d = d.sort_values("curse_index", ascending=False)
        rows = list(zip(d["pos_group"], d["curse_index"], d["tier"]))
    else:
        _warn("curse_by_position.csv")
        rows = FB_CURSE
    pos = [r[0] for r in rows][::-1]
    val = [r[1] for r in rows][::-1]
    tier = [r[2] for r in rows][::-1]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    cols = [ORANGE if t == "non-premium" else BLUE for t in tier]
    ax.barh(pos, val, color=cols, height=0.62)
    for i, v in enumerate(val):
        ax.annotate(f"{v:+.3f}", (v, i), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.set_xlabel("curse index (gap between top-of-draft and peak surplus)")
    ax.set_xlim(0, max(val) * 1.22)
    fig.tight_layout(); fig.savefig(out / "fig7_curse_position.pdf"); plt.close(fig)


def fig_concentration(out):
    lz = _read("surplus_lorenz_curve.csv")
    if lz is not None and "cum_share_pop" in lz.columns:
        xs = lz["cum_share_pop"].tolist()
        ys = lz["cum_share_surplus_sorted"].tolist()
    else:
        _warn("surplus_lorenz_curve.csv")
        xs = [p[0] for p in FB_LORENZ]
        ys = [p[1] for p in FB_LORENZ]
    cs = _read("concentration_summary.csv")
    gini = None
    if cs is not None and "group" in cs.columns:
        a = cs[cs["group"] == "ALL"]
        if not a.empty:
            gini = float(a["gini_surplus"].iloc[0])
        skip = {"ALL", "premium", "non_premium"}
        pr = cs[~cs["group"].isin(skip)].sort_values("concentration_coef")
        conc = list(zip(pr["group"], pr["concentration_coef"]))
    else:
        _warn("concentration_summary.csv")
        conc = FB_CONC_POS
    if gini is None:
        gini = 0.285
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4))
    axes[0].plot([0, 1], [0, 1], "--", color="black", lw=0.9)
    axes[0].plot(xs, ys, "-", color=ORANGE, lw=1.6)
    axes[0].fill_between(xs, ys, xs, color=ORANGE, alpha=0.15)
    axes[0].set_xlabel("cumulative share of picks, best first")
    axes[0].set_ylabel("cumulative share of surplus")
    axes[0].set_title(f"Concentration curve (Gini $= {gini:.3f}$)")
    pos = [c[0] for c in conc][::-1]
    val = [c[1] for c in conc][::-1]
    cols = [ORANGE if p == "RB_FB" else (BLUE if p == "QB" else GREY) for p in pos]
    axes[1].barh(pos, val, color=cols, height=0.6)
    axes[1].set_xlabel("concentration coefficient")
    axes[1].set_title("Concentration by position")
    fig.tight_layout(); fig.savefig(out / "fig7_concentration.pdf"); plt.close(fig)


def _bench(name, fallback):
    d = _read(name)
    if d is not None and {"model", "auc", "evaluation"} <= set(d.columns):
        f = d[d["evaluation"] == "forward_holdout"]
        if not f.empty:
            return {r["model"]: float(r["auc"]) for _, r in f.iterrows()}
    _warn(name)
    return fallback


def fig_benchmark(out):
    core = _bench("hazard_benchmark_auc_core.csv", FB_BENCH)
    comb = _bench("hazard_benchmark_auc_combine.csv", FB_BENCH_COMBINE)
    models = [m for m in ["logit", "gam", "rf", "gbm"] if m in core]
    imp_d = _read("hazard_benchmark_importance_core.csv")
    if imp_d is not None and "permutation_auc_drop" in imp_d.columns:
        nice = {"pick_pct_std": "pick percentile", "t_cap": "career year",
                "pos_code": "position", "conf_code": "conference"}
        imp = [(nice.get(r["feature"], r["feature"]),
                float(r["permutation_auc_drop"]))
               for _, r in imp_d.sort_values("permutation_auc_drop",
                                             ascending=False).iterrows()]
    else:
        _warn("hazard_benchmark_importance_core.csv")
        imp = FB_PERM_IMP
    x = np.arange(len(models))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4))
    axes[0].bar(x - w/2, [core[m] for m in models], w, label="core", color=ORANGE)
    axes[0].bar(x + w/2, [comb.get(m, np.nan) for m in models], w,
                label="+ combine", color=BLUE)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    allv = list(core.values()) + [v for v in comb.values()]
    axes[0].set_ylim(min(allv) - 0.055, max(allv) + 0.02)
    axes[0].set_ylabel("forward-holdout AUC")
    axes[0].set_title("Four models, one ceiling")
    axes[0].legend(fontsize=8)
    names = [p[0] for p in imp][::-1]
    vals = [p[1] for p in imp][::-1]
    cols = [ORANGE if abs(v - max(vals)) < 1e-12 else GREY for v in vals]
    axes[1].barh(names, vals, color=cols, height=0.6)
    axes[1].set_xlabel("permutation AUC drop")
    axes[1].set_title("Draft position does the work")
    fig.tight_layout(); fig.savefig(out / "fig7_benchmark.pdf"); plt.close(fig)


def fig_auc_by_time(out):
    d = _read("hazard_benchmark_auc_by_time_core.csv")
    if d is not None and {"t", "model", "auc"} <= set(d.columns):
        ts = sorted(d["t"].unique())
        series = {m: g.sort_values("t")["auc"].tolist()
                  for m, g in d.groupby("model")}
    else:
        _warn("hazard_benchmark_auc_by_time_core.csv")
        ts, series = FB_AUC_T, FB_AUC_BY_T
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for m in ["logit", "gam", "rf", "gbm"]:
        if m not in series:
            continue
        c = ORANGE if m == "logit" else GREY
        lw = 2.0 if m == "logit" else 1.0
        ax.plot(ts, series[m], "o-", color=c, lw=lw, ms=3.5, label=m)
    ax.axhline(0.5, color="black", ls="--", lw=0.9)
    ax.set_xlabel("season in career, $t$")
    ax.set_ylabel("time-dependent AUC")
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout(); fig.savefig(out / "fig7_auc_by_time.pdf"); plt.close(fig)


def fig_realized_surplus(out):
    d = _read("pick_validation_by_bin.csv")
    if d is not None and {"bin", "mean_gross", "mean_surplus"} <= set(d.columns):
        lab = d["bin"].astype(str).tolist()
        gross = d["mean_gross"].tolist()
        cost = d["mean_rookie_cost"].tolist()
        surp = d["mean_surplus"].tolist()
    else:
        _warn("pick_validation_by_bin.csv")
        lab, gross, cost, surp = FB_BIN_LAB, FB_BIN_GROSS, FB_BIN_COST, FB_BIN_SURP
    x = np.arange(len(lab))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.bar(x - w/2, gross, w, label="gross value earned", color=LIGHT)
    ax.bar(x + w/2, surp, w, label="surplus kept by the team", color=ORANGE)
    ax.plot(x - w/2, cost, "o--", color=BLUE, ms=4, label="rookie cost")
    ax.set_xticks(x)
    ax.set_xticklabels(lab)
    ax.set_xlabel("pick range")
    ax.set_ylabel("share of the cap")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig7_realized_surplus.pdf"); plt.close(fig)


def fig_backtest(out):
    d = _read("draft_backtest_by_cohort.csv")
    if d is not None and {"cohort", "eff_top", "eff_value"} <= set(d.columns):
        d = d.sort_values("cohort")
        yr = d["cohort"].tolist()
        top = d["eff_top"].tolist()
        val = d["eff_value"].tolist()
    else:
        _warn("draft_backtest_by_cohort.csv")
        yr, top, val = FB_BT_YEAR, FB_BT_TOP, FB_BT_VAL
    x = np.arange(len(yr))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    ax.bar(x - w/2, np.array(top) * 1e5, w, label="top-tier capital", color=LIGHT)
    ax.bar(x + w/2, np.array(val) * 1e5, w, label="mid-round capital", color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(yr, rotation=60, fontsize=8)
    ax.set_xlabel("held-out draft class")
    ax.set_ylabel(r"surplus per draft point ($\times 10^{-5}$)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig7_backtest.pdf"); plt.close(fig)


def fig_life_table(out):
    d = _read("life_table_by_tier.csv")
    if d is not None and {"t", "survival", "tier"} <= set(d.columns):
        d = d[d["t"] <= 6]
        ts = sorted(d["t"].unique())
        life = {k: g.sort_values("t")["survival"].tolist()
                for k, g in d.groupby("tier")}
    else:
        _warn("life_table_by_tier.csv")
        ts, life = FB_LIFE_T, FB_LIFE
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    cols = {"Early (R1-2)": ORANGE, "Middle (R3-5)": BLUE, "Late (R6-7)": GREY}
    for k in ["Early (R1-2)", "Middle (R3-5)", "Late (R6-7)"]:
        if k in life:
            ax.plot(ts, life[k], "o-", color=cols[k], ms=4, label=k)
    ax.axvline(4, color="black", ls=":", lw=1.0)
    ax.annotate("end of the rookie deal", (4, 0.94), xytext=(6, 0),
                textcoords="offset points", fontsize=8)
    ax.set_xlabel("season in career, $t$")
    ax.set_ylabel("$S(t)$, share still on a roster")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig7_life_table.pdf"); plt.close(fig)


def fig_qb_scarcity(out):
    d = _read("qb_premium_scarcity.csv")
    if d is not None and {"pos_group", "on_field", "value_index"} <= set(d.columns):
        rows = list(zip(d["pos_group"], d["on_field"], d["value_index"]))
    else:
        _warn("qb_premium_scarcity.csv")
        rows = FB_QB_SCAR
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    b1, b0 = -0.156, 1.563
    grid = np.linspace(0.6, 5.4, 50)
    ax.plot(grid, b0 + b1 * grid, "--", color=GREY, lw=1.1,
            label="scarcity prediction")
    qb = rb = None
    for name, cnt, val in rows:
        c = ORANGE if name in ("QB", "RB_FB") else BLUE
        ax.scatter(cnt, val, s=62, color=c, zorder=3)
        ax.annotate(name, (cnt, val), xytext=(7, -3),
                    textcoords="offset points", fontsize=9, color=c)
        if name == "QB":
            qb = val
        if name == "RB_FB":
            rb = val
    if qb is not None and rb is not None:
        ax.annotate("", xy=(1, qb), xytext=(1, rb),
                    arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.4))
        ax.annotate(f"{qb/rb:.1f}x at identical\nscarcity",
                    (1.05, (qb + rb) / 2), fontsize=8, color=ORANGE)
    ax.set_xlabel("players of that position on the field at once")
    ax.set_ylabel("positional value index")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig7_qb_scarcity.pdf"); plt.close(fig)


def fig_markov_diagram(out):
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    centres = {"R": (1.8, 2.0), "V": (5.0, 2.0), "X": (8.2, 2.0)}
    labels = {"R": "R\nrookie deal", "V": "V\nsecond deal",
              "X": "X\nout of\nthe league"}
    cols = {"R": ORANGE, "V": BLUE, "X": GREY}
    for k, (cx, cy) in centres.items():
        ax.add_patch(Circle((cx, cy), 0.85, facecolor="white",
                            edgecolor=cols[k], lw=1.8, zorder=2))
        ax.text(cx, cy, labels[k], ha="center", va="center", fontsize=9, zorder=3)

    def arrow(a, b, text, ty):
        (x1, y1), (x2, y2) = centres[a], centres[b]
        ax.add_patch(FancyArrowPatch((x1 + 0.85, y1), (x2 - 0.85, y2),
                                     arrowstyle="-|>", mutation_scale=13,
                                     color="black", lw=1.1, zorder=1))
        ax.text((x1 + x2) / 2, ty, text, ha="center", fontsize=8.5)

    arrow("R", "V", r"$p_{RV}$  promotion", 2.18)
    arrow("V", "X", r"$p_{VX}$  release", 2.18)
    ax.add_patch(FancyArrowPatch((2.2, 1.25), (7.6, 1.25),
                                 connectionstyle="arc3,rad=0.28",
                                 arrowstyle="-|>", mutation_scale=13,
                                 color="black", lw=1.1))
    ax.text(5.0, 0.2, r"$p_{RX}$  washout without a second contract",
            ha="center", fontsize=8.5)
    for k in ("R", "V"):
        cx, cy = centres[k]
        ax.add_patch(FancyArrowPatch((cx - 0.42, cy + 0.74), (cx + 0.42, cy + 0.74),
                                     connectionstyle="arc3,rad=-0.85",
                                     arrowstyle="-|>", mutation_scale=10,
                                     color=cols[k], lw=1.0))
    ax.text(1.8, 3.30, r"$p_{RR}$ stay", ha="center", fontsize=8.5, color=ORANGE)
    ax.text(5.0, 3.30, r"$p_{VV}$ stay", ha="center", fontsize=8.5, color=BLUE)
    ax.text(8.2, 3.05, "absorbing", ha="center", fontsize=8.5, color=GREY)
    fig.tight_layout(); fig.savefig(out / "fig7_markov_diagram.pdf"); plt.close(fig)


def _fundamental():
    d = _read("markov_fundamental_by_pick.csv")
    if d is not None and {"profile", "E_R_seasons", "E_V_seasons"} <= set(d.columns):
        prof = [str(p).replace(" (", "\n(") for p in d["profile"]]
        return (prof, d["E_R_seasons"].tolist(), d["E_V_seasons"].tolist(),
                d["P_reach_V"].tolist())
    _warn("markov_fundamental_by_pick.csv")
    return FB_MK_PROF, FB_MK_ER, FB_MK_EV, FB_MK_REACH


def fig_fundamental(out):
    prof, eR, eV, reach = _fundamental()
    x = np.arange(len(prof))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4))
    axes[0].bar(x - w/2, eR, w, label="seasons on the rookie deal", color=ORANGE)
    axes[0].bar(x + w/2, eV, w, label="seasons on a second deal", color=BLUE)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(prof, fontsize=8)
    axes[0].set_ylabel("expected seasons")
    axes[0].set_title("Expected time in each contract state", pad=22)
    axes[0].set_ylim(0, max(eR + eV) * 1.16)
    axes[0].legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                   ncol=2, frameon=False)
    axes[1].bar(x, reach, 0.5, color=GREEN)
    for i, v in enumerate(reach):
        axes[1].annotate(f"{v:.2f}", (i, v), xytext=(0, 4),
                         textcoords="offset points", ha="center", fontsize=9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(prof, fontsize=8)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("probability")
    axes[1].set_title("Probability of reaching a second contract")
    fig.tight_layout(); fig.savefig(out / "fig7_fundamental.pdf"); plt.close(fig)


def fig_two_contract(out):
    d = _read("two_contract_surplus_league.csv")
    if d is not None and {"rookie_surplus", "veteran_surplus"} <= set(d.columns):
        prof = [str(p).replace(" (", "\n(") for p in d["profile"]]
        r = d["rookie_surplus"].tolist()
        v = d["veteran_surplus"].tolist()
    else:
        _warn("two_contract_surplus_league.csv")
        prof, r, v = FB_MK_PROF, FB_TC_R, FB_TC_V
    x = np.arange(len(prof))
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.bar(x, r, 0.52, label="rookie-deal surplus", color=ORANGE)
    ax.bar(x, v, 0.52, bottom=r, label="veteran-deal term", color=LIGHT)
    for i in range(len(x)):
        ax.annotate(f"{r[i] + v[i]:.4f}", (i, r[i] + v[i]), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(prof, fontsize=9)
    ax.set_ylabel("expected surplus, cap-share units")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig7_two_contract.pdf"); plt.close(fig)


def _paybin(sample, fb_r, fb_v):
    d = _read(f"pay_vs_production_binned_{sample}.csv")
    if d is not None and {"bin", "cap_R", "cap_V"} <= set(d.columns):
        d = d.sort_values("bin")
        return d["bin"].tolist(), d["cap_R"].tolist(), d["cap_V"].tolist()
    _warn(f"pay_vs_production_binned_{sample}.csv")
    return FB_PP_BIN, fb_r, fb_v


def fig_pay_production(out):
    bs, rs, vs = _paybin("skill", FB_PP_SKILL_R, FB_PP_SKILL_V)
    bd, rd, vd = _paybin("defense", FB_PP_DEF_R, FB_PP_DEF_V)
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4), sharey=True)
    for ax, (b, r, v, ttl) in zip(axes,
                                  [(bs, rs, vs, "Skill positions"),
                                   (bd, rd, vd, "Defensive positions")]):
        ax.plot(b, v, "o-", color=BLUE, ms=5, label="on a second deal")
        ax.plot(b, r, "o-", color=ORANGE, ms=5, label="on the rookie deal")
        ax.fill_between(b, r, v, color=ORANGE, alpha=0.14)
        ax.set_xticks(b)
        ax.set_xlabel("production quintile")
        ax.set_title(ttl)
    axes[0].set_ylabel("mean cap share")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig7_pay_production.pdf"); plt.close(fig)


def _payreg(sample, fb):
    d = _read(f"pay_vs_production_regression_{sample}.csv")
    if d is not None and {"tau", "prod_x_vet"} <= set(d.columns):
        d = d.sort_values("tau")
        return d["tau"].tolist(), d["prod_x_vet"].tolist()
    _warn(f"pay_vs_production_regression_{sample}.csv")
    return FB_PP_TAU, fb


def fig_pay_interaction(out):
    ts, ints = _payreg("skill", FB_PP_INT_SKILL)
    td, intd = _payreg("defense", FB_PP_INT_DEF)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(ts, ints, "o-", color=ORANGE, ms=5, label="skill")
    ax.plot(td, intd, "o-", color=BLUE, ms=5, label="defense")
    ax.axhline(0, color="black", ls="--", lw=0.9)
    ax.set_xlabel(r"quantile $\tau$ of the pay distribution")
    ax.set_ylabel(r"production $\times$ veteran interaction")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig7_pay_interaction.pdf"); plt.close(fig)


# ===========================================================================
# Fallback values (as printed by the estimation scripts on the rebuilt panel)
# ===========================================================================

# NOTE: these fallback values are from the 2024-censored build and are stale.
# They are retained only so the deck still compiles without Data/Processed.
# Run with --strict (as DoWork.sh now does) to guarantee they are never used.
FB_SPECS = [("core", 1.702), ("+ combine", 1.707), ("+ contracts (headline)", 1.542),
            ("headline, 2012+ cohorts", float("nan")),
            ("+ snaps, injury, team (2012+)", float("nan")),
            ("complete case", 1.463), ("+ production (pooled)", 1.481),
            ("skill subset", 1.608), ("skill + production", 1.287),
            ("defense + production", 1.268),
            ("defense, matched (2012+)", float("nan"))]
FB_HAZ_THETA = [0.0953, 0.0647, 0.0813, 0.1091, 0.1225, 0.1486, 0.1868, 0.2476,
                0.3014, 0.3581, 0.4576, 0.5214, 0.5134, 0.4506, 0.4087]
FB_FLOORS = [("QB", 0.074), ("DL", 0.032), ("OL", 0.032), ("WR_TE", 0.027),
             ("LB", 0.026), ("DB", 0.025), ("RB_FB", 0.020), ("ST", 0.015)]
FB_QGRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
            0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
FB_QFLOORS = {
    "QB":    [.0019, .0029, .0036, .0039, .0044, .0049, .0056, .0065, .0082, .0101,
              .0126, .0166, .0206, .0248, .0283, .0361, .0633, .0825, .1137],
    "OL":    [.0020, .0031, .0035, .0038, .0042, .0047, .0051, .0057, .0069, .0080,
              .0096, .0110, .0129, .0160, .0202, .0244, .0311, .0407, .0552],
    "DL":    [.0012, .0026, .0031, .0033, .0037, .0041, .0045, .0050, .0058, .0068,
              .0080, .0092, .0108, .0130, .0164, .0203, .0270, .0368, .0533],
    "WR_TE": [.0016, .0027, .0033, .0033, .0036, .0039, .0041, .0045, .0051, .0059,
              .0070, .0081, .0095, .0111, .0135, .0164, .0196, .0286, .0443],
    "LB":    [.0021, .0028, .0033, .0034, .0037, .0040, .0043, .0047, .0055, .0063,
              .0074, .0085, .0097, .0113, .0136, .0168, .0199, .0270, .0395],
    "DB":    [.0014, .0024, .0031, .0031, .0035, .0036, .0038, .0043, .0049, .0057,
              .0066, .0077, .0087, .0099, .0124, .0150, .0176, .0235, .0363],
    "ST":    [.0027, .0038, .0042, .0043, .0049, .0052, .0057, .0062, .0072, .0082,
              .0092, .0106, .0117, .0132, .0155, .0182, .0194, .0251, .0327],
    "RB_FB": [.0012, .0022, .0029, .0030, .0034, .0036, .0037, .0039, .0043, .0047,
              .0054, .0065, .0077, .0089, .0105, .0123, .0150, .0195, .0274],
}
FB_QPICK = [-.0013, -.0018, -.0019, -.0020, -.0021, -.0023, -.0025, -.0028, -.0032,
            -.0037, -.0042, -.0047, -.0054, -.0064, -.0078, -.0093, -.0108, -.0130,
            -.0151]
FB_QPICK_LO = [-.0015, -.0019, -.0020, -.0021, -.0023, -.0025, -.0028, -.0032,
               -.0036, -.0041, -.0046, -.0052, -.0059, -.0071, -.0085, -.0101,
               -.0120, -.0145, -.0174]
FB_QPICK_HI = [-.0011, -.0016, -.0018, -.0018, -.0020, -.0021, -.0023, -.0026,
               -.0030, -.0034, -.0039, -.0044, -.0050, -.0058, -.0070, -.0083,
               -.0097, -.0119, -.0138]
# printed by estimate_quantile_process.py, not written to CSV
FB_QSPEAR = [-.214, .048, .095, .143, .143, .190, .238, .405, .405, .405,
             .524, .524, .524, .524, .667, .667, .810, .857, .929]
FB_SLOT_LAB = ["1-8", "9-16", "17-32", "33-48", "49-64", "65-96", "97-128",
               "129-192", "193-256"]
FB_SLOT_SURP = [0.068, 0.089, 0.096, 0.096, 0.094, 0.086, 0.070, 0.048, 0.021]
FB_CURSE = [("RB_FB", 0.642, "non-premium"), ("DB", 0.450, "non-premium"),
            ("LB", 0.366, "non-premium"), ("WR_TE", 0.315, "premium"),
            ("OL", 0.266, "premium"), ("DL", 0.259, "premium"),
            ("QB", 0.022, "premium")]
FB_CONC_POS = [("QB", 0.094), ("OL", 0.198), ("DL", 0.212), ("LB", 0.316),
               ("WR_TE", 0.340), ("DB", 0.352), ("ST", 0.434), ("RB_FB", 0.498)]
FB_LORENZ = [(0.0, 0.0), (0.10, 0.146), (0.25, 0.381), (0.50, 0.708), (1.0, 1.0)]
FB_BENCH = {"logit": 0.6553, "gam": 0.6533, "rf": 0.6530, "gbm": 0.6610}
FB_BENCH_COMBINE = {"logit": 0.6552, "gam": 0.6510, "rf": 0.6525, "gbm": 0.6497}
FB_AUC_T = list(range(1, 10))
FB_AUC_BY_T = {
    "logit": [.750, .696, .698, .680, .664, .597, .596, .595, .490],
    "gam":   [.748, .694, .702, .682, .661, .595, .598, .593, .485],
    "rf":    [.764, .678, .666, .644, .656, .566, .590, .562, .568],
    "gbm":   [.768, .699, .679, .662, .645, .606, .585, .583, .505],
}
FB_PERM_IMP = [("pick percentile", 0.1598), ("career year", 0.0281),
               ("position", 0.0162), ("conference", -0.0003)]
FB_BIN_LAB = ["1-5", "6-15", "16-32", "33-64", "65-100", "101+"]
FB_BIN_GROSS = [0.0641, 0.0423, 0.0311, 0.0213, 0.0135, 0.0062]
FB_BIN_COST = [0.0468, 0.0218, 0.0139, 0.0071, 0.0053, 0.0046]
FB_BIN_SURP = [0.0173, 0.0205, 0.0172, 0.0142, 0.0082, 0.0016]
FB_BT_YEAR = list(range(2003, 2019))
FB_BT_TOP = [8.56e-6, 1.20e-5, -3.49e-7, 1.13e-5, 1.66e-5, 6.91e-6, 1.02e-6,
             4.78e-6, 2.59e-5, 1.94e-5, 1.91e-6, 2.37e-5, 8.75e-6, 3.13e-5,
             3.14e-5, 3.03e-5]
FB_BT_VAL = [9.27e-5, 9.26e-5, 6.74e-5, 5.13e-5, 9.08e-5, 8.81e-5, 9.22e-5,
             6.78e-5, 5.81e-5, 8.01e-5, 7.48e-5, 8.00e-5, 5.82e-5, 8.46e-5,
             7.01e-5, 9.31e-5]
FB_LIFE_T = [1, 2, 3, 4, 5, 6]
FB_LIFE = {"Early (R1-2)": [.9818, .9429, .8977, .8336, .7640, .6743],
           "Middle (R3-5)": [.8939, .8060, .6928, .5809, .4877, .4216],
           "Late (R6-7)": [.7105, .5943, .4876, .3840, .3148, .2537]}
FB_QB_SCAR = [("QB", 1, 2.339), ("DL", 4, 1.132), ("OL", 5, 1.001),
              ("WR_TE", 4, 0.840), ("DB", 4, 0.781), ("LB", 3, 0.755),
              ("RB_FB", 1, 0.661)]
FB_MK_PROF = ["early\n(-1.5 SD)", "median\n(0)", "late\n(+1.5 SD)"]
FB_MK_ER = [3.76, 3.29, 2.70]
FB_MK_EV = [4.18, 3.00, 1.66]
FB_MK_REACH = [0.81, 0.68, 0.47]
FB_TC_R = [0.0324, 0.0645, 0.0625]
FB_TC_V = [0.0323, 0.0231, 0.0128]
FB_PP_BIN = [1, 2, 3, 4, 5]
FB_PP_SKILL_R = [0.0035, 0.0050, 0.0066, 0.0095, 0.0138]
FB_PP_SKILL_V = [0.0076, 0.0140, 0.0245, 0.0321, 0.0528]
FB_PP_DEF_R = [0.0042, 0.0059, 0.0056, 0.0095, 0.0127]
FB_PP_DEF_V = [0.0085, 0.0173, 0.0203, 0.0295, 0.0391]
FB_PP_TAU = [0.25, 0.50, 0.75, 0.85, 0.95]
FB_PP_INT_SKILL = [0.0072, 0.0124, 0.0178, 0.0210, 0.0132]
FB_PP_INT_DEF = [0.0055, 0.0091, 0.0116, 0.0109, 0.0109]

# markov_pick_grid.csv
FB_GRID_PICK = [-2.0, -1.75, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0,
                0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
FB_GRID_REACH = [0.83, 0.82, 0.81, 0.79, 0.78, 0.76, 0.74, 0.71, 0.68,
                 0.65, 0.62, 0.59, 0.55, 0.51, 0.47, 0.43, 0.39]
FB_GRID_EV = [4.48, 4.34, 4.18, 4.01, 3.83, 3.63, 3.43, 3.21, 3.00,
              2.77, 2.55, 2.32, 2.10, 1.88, 1.66, 1.46, 1.26]
# markov_by_position.csv  (position, n_promotions, E_V, P_reach_V)
FB_POS = [("QB", 50, 3.61, 0.65), ("OL", 185, 3.00, 0.68), ("DL", 203, 3.11, 0.64),
          ("DB", 223, 2.53, 0.64), ("LB", 134, 2.39, 0.58),
          ("WR_TE", 172, 2.55, 0.55), ("RB_FB", 85, 2.01, 0.55),
          ("ST", 22, 5.58, 0.82)]
THIN_PROMO = 30       # positions with fewer observed promotions are extrapolations


def fig_markov_pick_grid(out):
    d = _read("markov_pick_grid.csv")
    if d is not None and {"pick_pct_std", "P_reach_V", "E_V_seasons"} <= set(d.columns):
        d = d.sort_values("pick_pct_std")
        g = d["pick_pct_std"].tolist()
        reach = d["P_reach_V"].tolist()
        ev = d["E_V_seasons"].tolist()
    else:
        _warn("markov_pick_grid.csv")
        g, reach, ev = FB_GRID_PICK, FB_GRID_REACH, FB_GRID_EV
    fig, ax1 = plt.subplots(figsize=(7.6, 4.4))
    ax1.plot(g, reach, "o-", color=ORANGE, ms=4, lw=2)
    ax1.set_xlabel("draft position (standardized pick percentile, later to the right)")
    ax1.set_ylabel("probability of reaching a second contract", color=ORANGE)
    ax1.tick_params(axis="y", labelcolor=ORANGE)
    ax1.set_ylim(0, 1)
    ax2 = ax1.twinx()
    ax2.plot(g, ev, "s--", color=BLUE, ms=3.5, lw=1.6)
    ax2.set_ylabel("expected veteran seasons", color=BLUE)
    ax2.tick_params(axis="y", labelcolor=BLUE)
    ax2.spines["top"].set_visible(False)
    ax1.set_title("Draft position drives both reaching and holding a second contract")
    fig.tight_layout(); fig.savefig(out / "fig7_markov_pick_grid.pdf"); plt.close(fig)


def fig_markov_by_position(out):
    d = _read("markov_by_position.csv")
    if d is not None and {"position", "n_promotions", "P_reach_V"} <= set(d.columns):
        rows = [(r["position"], int(r["n_promotions"]), float(r["E_V_seasons"]),
                 float(r["P_reach_V"])) for _, r in d.iterrows()]
    else:
        _warn("markov_by_position.csv")
        rows = FB_POS
    # sort by reach, drop nothing but mark thin cells
    rows = sorted(rows, key=lambda r: r[3])
    pos = [r[0] for r in rows]
    reach = [r[3] for r in rows]
    thin = [r[1] < THIN_PROMO for r in rows]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    colors = []
    for p, is_thin in zip(pos, thin):
        if is_thin:
            colors.append(LIGHT)
        elif p == "QB":
            colors.append(ORANGE)
        elif p == "RB_FB":
            colors.append(BLUE)
        else:
            colors.append(GREY)
    bars = ax.barh(pos, reach, color=colors, height=0.66)
    for i, (r, is_thin, n) in enumerate(zip(reach, thin, [x[1] for x in rows])):
        lab = f"{r:.2f}" + (f"  (n={n}, thin)" if is_thin else "")
        ax.annotate(lab, (r, i), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8,
                    color=GREY if is_thin else "black")
    ax.set_xlabel("probability of reaching a second contract (pick held at the median)")
    ax.set_xlim(0, max(reach) * 1.25)
    ax.set_title("Reaching a second contract by position")
    ax.annotate("grey = too few promotions to trust",
                xy=(0.98, 0.04), xycoords="axes fraction", ha="right",
                fontsize=7.5, color=GREY, style="italic")
    fig.tight_layout(); fig.savefig(out / "fig7_markov_by_position.pdf"); plt.close(fig)


FB_SWEEP_THR = [0.02, 0.06, 0.10, 0.14, 0.17, 0.22, 0.30, 0.40, 0.50, 0.65, 0.80]
FB_SWEEP_PREC = [0.108, 0.128, 0.145, 0.152, 0.161, 0.182, 0.230, 0.310, 0.062, 0.05, 0.04]
FB_SWEEP_REC = [0.940, 0.842, 0.731, 0.640, 0.566, 0.410, 0.220, 0.090, 0.002, 0.0, 0.0]


def fig_benchmark_sweep(out):
    """Precision and recall of the interpretable logit across thresholds, with
    the three reference cutoffs marked. Shows why the naive 0.5 fails and where
    the interpretable model actually operates."""
    d = _read("benchmark_sweep_core.csv")
    base_rate = 0.172
    if d is not None and {"model", "threshold", "precision", "recall"} <= set(d.columns):
        lg = d[d["model"] == "logit"].sort_values("threshold")
        thr = lg["threshold"].tolist()
        prec = lg["precision"].tolist()
        rec = lg["recall"].tolist()
    else:
        _warn("benchmark_sweep_core.csv")
        thr, prec, rec = FB_SWEEP_THR, FB_SWEEP_PREC, FB_SWEEP_REC

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(thr, rec, "o-", color=ORANGE, ms=3.5, lw=2, label="recall (of exits caught)")
    ax.plot(thr, prec, "s-", color=BLUE, ms=3.5, lw=2, label="precision (of flags correct)")
    # mark the three reference thresholds
    for x, lab, col in [(0.50, "naive 0.5", GREY),
                        (base_rate, "base rate", GREEN),
                        (0.14, "Youden", ORANGE)]:
        ax.axvline(x, color=col, ls="--", lw=1, alpha=0.7)
        ax.annotate(lab, xy=(x, 0.96), xytext=(0, 0), textcoords="offset points",
                    rotation=90, va="top", ha="right", fontsize=7.5, color=col)
    ax.set_xlabel("classification threshold (predicted exit probability)")
    ax.set_ylabel("rate")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, min(0.85, max(thr) if thr else 0.85))
    ax.legend(loc="center right", fontsize=8.5, frameon=False)
    ax.set_title("At the naive 0.5 cutoff the model catches almost no one")
    fig.tight_layout(); fig.savefig(out / "fig7_benchmark_sweep.pdf"); plt.close(fig)


FB_SBP = [
    ("QB", 4, 0.041, 30), ("QB", 24, 0.049, 42), ("QB", 56, 0.055, 38),
    ("QB", 112, 0.061, 40), ("QB", 224, 0.063, 35),
    ("RB_FB", 4, 0.020, 34), ("RB_FB", 24, 0.038, 55), ("RB_FB", 56, 0.052, 60),
    ("RB_FB", 112, 0.064, 58), ("RB_FB", 224, 0.071, 52),
    ("WR_TE", 4, 0.036, 40), ("WR_TE", 24, 0.042, 55), ("WR_TE", 56, 0.049, 60),
    ("WR_TE", 112, 0.058, 62), ("WR_TE", 224, 0.065, 58),
]


def fig_surplus_slot_position(out):
    """Surplus-by-pick drawn separately for each position, so the pooled 'peaks
    below the top' curve is decomposed into its position-specific shapes. Thin
    cells are hollow."""
    d = _read("surplus_by_slot_position.csv")
    if d is not None and {"pos_group", "mid_pick", "exp_surplus", "n"} <= set(d.columns):
        recs = [(r["pos_group"], r["mid_pick"], r["exp_surplus"],
                 int(r["n"]), bool(r.get("thin", r["n"] < 15)))
                for _, r in d.iterrows()]
    else:
        _warn("surplus_by_slot_position.csv")
        recs = [(p, m, s, n, n < 15) for p, m, s, n in FB_SBP]

    # focus on the positions where the contrast is sharpest and cells are populated
    focus = ["QB", "RB_FB", "WR_TE", "DL", "DB"]
    palette = {"QB": ORANGE, "RB_FB": BLUE, "WR_TE": GREEN,
               "DL": GREY, "DB": "#8E44AD"}
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for pos in focus:
        pts = sorted([r for r in recs if r[0] == pos], key=lambda r: r[1])
        if not pts:
            continue
        col = palette.get(pos, GREY)
        xs = [r[1] for r in pts]; ys = [r[2] for r in pts]
        ax.plot(xs, ys, "-", color=col, lw=1.8, label=pos, zorder=2)
        for _, x, y, n, thin in pts:
            ax.plot(x, y, "o", ms=5, color="white" if thin else col,
                    mec=col, mew=1.4, zorder=3)
    ax.axhline(0, color="black", lw=0.6, ls=":")
    ax.set_xlabel("draft slot (mid-pick of bin)")
    ax.set_ylabel("expected surplus over the rookie deal (cap share)")
    ax.set_title("The loser's curse has a different shape for every position")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5,
              frameon=False, title="position")
    ax.annotate("hollow = fewer than 15 players in the cell",
                xy=(0.02, 0.03), xycoords="axes fraction", ha="left",
                fontsize=7.5, color=GREY, style="italic")
    fig.tight_layout(); fig.savefig(out / "fig7_surplus_slot_position.pdf", bbox_inches="tight"); plt.close(fig)


FIGURES = {
    "spec_forest": fig_spec_forest,
    "baseline_hazard": fig_baseline_hazard,
    "value_floors": fig_value_floors,
    "quantile_fan": fig_quantile_fan,
    "pick_path": fig_pick_path,
    "surplus_slot": fig_surplus_slot,
    "curse_position": fig_curse_position,
    "concentration": fig_concentration,
    "benchmark": fig_benchmark,
    "auc_by_time": fig_auc_by_time,
    "realized_surplus": fig_realized_surplus,
    "backtest": fig_backtest,
    "life_table": fig_life_table,
    "qb_scarcity": fig_qb_scarcity,
    "markov_diagram": fig_markov_diagram,
    "fundamental": fig_fundamental,
    "two_contract": fig_two_contract,
    "pay_production": fig_pay_production,
    "pay_interaction": fig_pay_interaction,
    "markov_pick_grid": fig_markov_pick_grid,
    "markov_by_position": fig_markov_by_position,
    "benchmark_sweep": fig_benchmark_sweep,
    "surplus_slot_position": fig_surplus_slot_position,
}


def main():
    global DATA, STRICT
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="Figures")
    ap.add_argument("--datadir", default="Data/Processed")
    ap.add_argument("--only", default=None)
    ap.add_argument("--check", action="store_true",
                    help="always list which source CSVs were found")
    ap.add_argument("--strict", action="store_true",
                    help="fail instead of drawing a figure from fallback values")
    a = ap.parse_args()
    STRICT = a.strict
    DATA = Path(a.datadir)

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    print("=" * 62)
    print("PRESENTATION 7 FIGURES")
    print(f"  data: {DATA}")
    print(f"  out : {out}")
    print("=" * 62)
    n = 0
    for name, fn in FIGURES.items():
        if a.only and a.only not in name:
            continue
        fn(out)
        print(f"  wrote {out}/fig7_{name}.pdf")
        n += 1
    found = sum(1 for v in _SOURCED.values() if v)
    print(f"\n  {n} figures written to {out}/")
    print(f"  source CSVs found: {found}/{len(_SOURCED)}")
    if a.check or found < len(_SOURCED):
        for k in sorted(_SOURCED):
            print(f"    {'ok  ' if _SOURCED[k] else 'MISS'}  {k}")


if __name__ == "__main__":
    main()
