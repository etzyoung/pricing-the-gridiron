"""
estimate_player_value.py
========================
Position values from revealed preference (Option B), one-sided version.

The economic model: a club keeps player n iff V_n >= lambda * S_nt. In cap-share
units, w_tau = V_tau / lambda is the value of position tau as a fraction of the
cap, and the keep rule is w_tau + eps >= S. Two margins are informative, and one
that an earlier version used is NOT:

  (A) DRAFT ORDERING (valid). Under the rookie wage scale salary attaches to the
      slot, so a club takes the highest-value available player. Draft order
      reveals the gross value ordering of positions.

  (B) RETENTION FLOOR (valid). A type-tau player retained at cap share S reveals
      w_tau + eps >= S, so a high quantile of the cap shares a position sustains
      on rosters is a lower bound (a floor) on its value.

  (C) RELEASE-BASED UPPER BOUND (NOT valid on observational data, removed). It
      assumed players are released when cost exceeds value, so release cap shares
      would bound value from above. In the data most exits are cheap players cut
      for performance or injury, not expensive cap casualties, so release cap
      shares are LOW and do not bound value from above. Using them produced an
      inverted, empty identified set. They are reported only as a diagnostic.

The deliverable is therefore one-sided: a floor on each position's value, plus
the value ordering. The draft ordering sharpens the floors: because a position
drafted earlier is worth at least as much as any drafted later, its floor is
raised to the largest floor among positions below it (a cumulative maximum along
the draft order). Two-sided intervals need either exogenous salary variation or
the passed-over-in-the-draft inequalities, both of which are extensions.

USAGE:
  python3 estimate_player_value.py --synthetic
  python3 estimate_player_value.py \
      --panel Data/Processed/retention_panel.csv \
      --draft Data/Processed/draft_cross_section.csv
OPTIONS:
  --q-floor 0.85    quantile of retained cap share used for the floor
OUTPUT (real data):
  Data/Processed/position_value_bounds.csv
"""

import argparse
import numpy as np
import pandas as pd


def position_table(panel, draft, q_floor):
    """Per-position floor (retained cap share quantile), release diagnostic, mean pick."""
    rows = []
    mean_pick = draft.groupby("pos_group")["pick"].mean()
    for pos, g in panel.groupby("pos_group"):
        retained = g.loc[g["exited"] == 0, "cap_share"].to_numpy()
        released = g.loc[g["exited"] == 1, "cap_share"].to_numpy()
        floor = np.quantile(retained, q_floor) if retained.size >= 10 else np.nan
        rel_q = np.quantile(released, 0.90) if released.size >= 10 else np.nan
        rows.append({
            "pos_group": pos,
            "n_player_seasons": len(g),
            "n_retained": retained.size,
            "n_released": released.size,
            "mean_pick": float(mean_pick.get(pos, np.nan)),
            "mean_cap_share": float(g["cap_share"].mean()),
            "floor_retain": float(floor) if np.isfinite(floor) else np.nan,
            "release_cap_q90_diagnostic": float(rel_q) if np.isfinite(rel_q) else np.nan,
        })
    return pd.DataFrame(rows)


def sharpen_floors(tbl):
    """Raise each floor to the largest floor among positions drafted later
    (cumulative max along the draft order). w_earlier >= w_later implies
    w_earlier >= max floor below it."""
    t = tbl.sort_values("mean_pick").reset_index(drop=True)   # earliest pick first
    floors = t["floor_retain"].to_numpy(dtype=float)
    sharp = np.full_like(floors, np.nan)
    running = -np.inf
    for i in range(len(floors) - 1, -1, -1):                 # bottom of board up
        if np.isfinite(floors[i]):
            running = max(running, floors[i])
        sharp[i] = running if np.isfinite(running) else np.nan
    t["floor_sharpened"] = sharp
    return t


def spearman(a, b):
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if np.std(ra) == 0 or np.std(rb) == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def report(t):
    print("\nDraft value ordering (earliest mean pick first = highest gross value):")
    for _, r in t.iterrows():
        print(f"    {r['pos_group']:<7}  mean pick {r['mean_pick']:6.1f}")

    print("\nPosition value floor as a share of the cap "
          "(lower bound; ordered by draft):")
    print(f"    {'pos':<7}  {'floor':>7}  {'sharpened':>9}   "
          f"{'mean_S':>7}  {'releaseQ90':>10}  {'n_ret':>6}")
    for _, r in t.iterrows():
        fr = f"{r['floor_retain']:6.3f}" if np.isfinite(r['floor_retain']) else "   -  "
        fs = f"{r['floor_sharpened']:6.3f}" if np.isfinite(r['floor_sharpened']) else "   -  "
        print(f"    {r['pos_group']:<7}  {fr:>7}  {fs:>9}   "
              f"{r['mean_cap_share']:7.3f}  {r['release_cap_q90_diagnostic']:10.3f}  "
              f"{int(r['n_retained']):>6}")

    # Agreement between the draft ordering and the cap-floor ordering
    have = t.dropna(subset=["floor_retain"])
    rho = spearman(-have["mean_pick"].to_numpy(), have["floor_retain"].to_numpy())
    print(f"\nDraft order vs cap-floor order, Spearman rho = {rho:.2f}")
    if np.isfinite(rho):
        if rho >= 0.6:
            print("  The two margins broadly agree: the homogeneous-value model is")
            print("  consistent. Positions drafted earlier also sustain more cap.")
        else:
            print("  The two margins disagree: a single value per position cannot")
            print("  reconcile the draft ranking with sustained cap, which is the")
            print("  signal for the heterogeneous-value (positional-need) extension.")
    # Largest individual ranking disagreement
    h = have.copy()
    h["draft_rank"] = h["mean_pick"].rank()
    h["cap_rank"] = (-h["floor_retain"]).rank()
    h["gap"] = (h["draft_rank"] - h["cap_rank"]).abs()
    worst = h.sort_values("gap", ascending=False).head(2)
    print("  Largest draft-vs-cap rank gaps:")
    for _, r in worst.iterrows():
        print(f"    {r['pos_group']:<7}  draft rank {r['draft_rank']:.0f}, "
              f"cap-floor rank {r['cap_rank']:.0f}")


# ---------------------------------------------------------------------------
# Synthetic self-test with salary (salary tracks value, exits are
# performance-driven, so released players are cheap, as in real data).
# ---------------------------------------------------------------------------
def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    positions = ["QB", "WR_TE", "DL", "DB", "RB_FB", "LB", "OL", "ST"]
    w_true = {"QB": 0.16, "WR_TE": 0.11, "DL": 0.10, "DB": 0.085,
              "RB_FB": 0.07, "LB": 0.065, "OL": 0.09, "ST": 0.02}
    n_per = {"QB": 60, "WR_TE": 220, "DL": 240, "DB": 260,
             "RB_FB": 150, "LB": 200, "OL": 230, "ST": 40}
    players = []
    for pos in positions:
        for _ in range(n_per[pos]):
            wi = max(w_true[pos] + rng.normal(0, 0.03), 0.004)   # within-position spread
            players.append((pos, wi))
    scored = sorted(players, key=lambda pv: -(pv[1] + rng.normal(0, 0.01)))
    draft_rows, panel_rows = [], []
    for j, (pos, wi) in enumerate(scored, start=1):
        pid = f"P{j:04d}"
        draft_rows.append({"player_id": pid, "pos_group": pos, "pick": j,
                           "conf_group": "x", "rookie_cap_share": 0.02})
        for t in range(1, 16):
            # salary tracks value: club pays a fraction of value (so kept players
            # have S <= w); exit is performance-driven, more likely for low value.
            S = max(wi * rng.uniform(0.35, 0.95), 0.003)
            exit_prob = 1 / (1 + np.exp(-(-1.3 + 0.18 * t - 12.0 * (wi - 0.08))))
            exited = int(rng.random() < exit_prob)
            panel_rows.append({"player_id": pid, "pos_group": pos, "season": 2000 + t,
                               "t": t, "cap_share": S, "exited": exited})
            if exited:
                break
    return pd.DataFrame(panel_rows), pd.DataFrame(draft_rows), positions, w_true


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=str, default=None)
    ap.add_argument("--draft", type=str, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--q-floor", type=float, default=0.85)
    args = ap.parse_args()

    if args.synthetic:
        panel, draft, positions, w_true = synthetic()
        print("=" * 60); print("SYNTHETIC SELF-TEST (endogenous salary)"); print("=" * 60)
    else:
        if not (args.panel and args.draft):
            raise SystemExit("Provide --panel and --draft, or use --synthetic.")
        panel = pd.read_csv(args.panel); draft = pd.read_csv(args.draft)
        w_true = None
        print("=" * 60); print("POSITION VALUE FLOORS (revealed preference, Option B)"); print("=" * 60)

    tbl = position_table(panel, draft, args.q_floor)
    t = sharpen_floors(tbl)
    report(t)

    if w_true is not None:
        print("\nValidation (floor should be a valid lower bound: floor <= w_true;"
              " ordering should match):")
        ok_floor = ok_order = 0
        order_true = sorted(w_true, key=lambda p: -w_true[p])
        order_est = t.sort_values("mean_pick")["pos_group"].tolist()
        for _, r in t.iterrows():
            p = r["pos_group"]; tr = w_true[p]; fl = r["floor_retain"]
            valid = np.isfinite(fl) and fl <= tr + 1e-9
            ok_floor += valid
            print(f"    {p:<7}  w_true {tr:6.3f}   floor {fl:6.3f}   "
                  f"{'valid floor' if valid else 'OVERSHOOT'}")
        print(f"\n    valid floors: {ok_floor}/{len(t)}")
        print(f"    draft ordering : {order_est}")
        print(f"    true ordering  : {order_true}")
        print(f"    Spearman(draft rank, true value) = "
              f"{spearman([-x for x in t.sort_values('pos_group')['mean_pick']], [w_true[p] for p in sorted(w_true)]):.2f}")
    else:
        path = "Data/Processed/position_value_bounds.csv"
        t.to_csv(path, index=False)
        print(f"\n  Saved: {path}")


if __name__ == "__main__":
    main()
