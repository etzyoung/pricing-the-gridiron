"""
make_pick_value_fig.py
Regenerates the pick trade-value figure. Reads surplus_by_slot.csv and
writes fig_pick_value.pdf.

Local paths:
  reads  Data/Processed/surplus_by_slot.csv
  writes Figures/fig_pick_value.pdf
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ---- LOCAL PATHS ----
SURPLUS = Path("Data/Processed/surplus_by_slot.csv")
OUT     = Path("Figures/fig_pick_value.pdf")
OUT.parent.mkdir(parents=True, exist_ok=True)

ACCENT = "#C04000"; GREY = "#555555"

# Standard "Jimmy Johnson" conventional trade-value chart (public convention).
JJ_PICKS = [1, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224]
JJ_VALS  = [3000, 1800, 1400, 1200, 1000, 740, 590, 500, 420, 340, 270, 190, 112, 68, 44, 27.6, 11.2, 2]

plt.rcParams.update({
    "font.family": "serif", "font.size": 13, "axes.titlesize": 14,
    "axes.labelsize": 12, "legend.fontsize": 10, "axes.grid": True,
    "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})

s = pd.read_csv(SURPLUS).sort_values("mid_pick").copy()
s["jj"] = np.interp(s["mid_pick"], JJ_PICKS, JJ_VALS)
s["sp"] = np.clip(s["exp_surplus"], 0, None)
# normalize each curve to its own total, so they are on a comparable 0-100 scale
s["surplus_share"] = 100 * s["sp"] / s["sp"].sum()
s["jj_share"]      = 100 * s["jj"] / s["jj"].sum()

fig, ax = plt.subplots(figsize=(8.2, 5.0))
ax.plot(s["mid_pick"], s["jj_share"], marker="s", ms=5, lw=2.4, color=GREY,
        label="Conventional chart (what teams trade on)")
ax.plot(s["mid_pick"], s["surplus_share"], marker="o", ms=5, lw=2.6, color=ACCENT,
        label="Surplus-based value (what picks are worth)")
ax.set_xlabel("Draft pick")
ax.set_ylabel("Share of total draft value (%)")
ax.set_xlim(0, 200)
ax.legend(frameon=False, loc="upper right")
# No in-figure title and no floating annotation: the slide supplies both.

fig.savefig(OUT)
print("wrote", OUT)
