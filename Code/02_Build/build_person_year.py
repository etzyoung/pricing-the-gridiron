"""
build_person_year.py
====================
Restructures NFL career data into person-year (discrete-time) format
for Paarsch's discrete-time hazard model.

USAGE:
    python3 build_person_year.py

OUTPUT:
    Data/Processed/person_year_full.csv     -- all drafted players 1985-2020
    Data/Processed/person_year_heisman.csv  -- Heisman winners only (proof of concept)

STRUCTURE OF PERSON-YEAR TABLE:
    One row per player per season in the league.
    If a player played 8 seasons, they contribute 8 rows.
    In each row:
        exit = 1  if the player left the league at end of this season
        exit = 0  if the player returned next season (or still active)

    This is exactly Paarsch's tree diagram from May 21 lecture:
        At each t: stay (exit=0) with prob 1-theta_t
                   leave (exit=1) with prob theta_t

    The discrete-time logit model then estimates:
        log(theta_t / (1 - theta_t)) = x_t * beta

COVARIATES (the u, v, w vectors from the whiteboard):
    u_t: year-in-league dummies (t=1, t=2, ...) -- allow baseline hazard to vary
    v_t: pre-draft fixed characteristics:
         draft_round, draft_pick, position, conference, combine measurables,
         drafting team prior win pct
    w_t: time-varying career events (where available):
         injury flag for that season (from nflverse injuries 2009+)
         weighted AV for prior season (performance signal)
"""

import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR       = Path("Data/Raw")
PROCESSED_DIR = Path("Data/Processed")
RAW_TABLES_DIR = Path("Data/Raw/tables")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Building Person-Year Dataset")
print("=" * 60)

# =============================================================================
# SECTION 1: Load source tables
# =============================================================================

print("\n[1] Loading source tables...")

duration  = pd.read_csv(PROCESSED_DIR / "duration_table.csv")
draft_ev  = pd.read_csv(RAW_TABLES_DIR / "table_draft_events.csv")
teams     = pd.read_csv(RAW_TABLES_DIR / "table_teams.csv")
heisman   = pd.read_csv(RAW_DIR / "heisman_finalists.csv")

print(f"    Duration table:   {len(duration)} rows")
print(f"    Draft events:     {len(draft_ev)} rows")
print(f"    Teams:            {len(teams)} rows")
print(f"    Heisman finalists: {len(heisman)} rows")

# =============================================================================
# SECTION 2: Build person-year table from duration table
# =============================================================================

print("\n[2] Building person-year table...")

CURRENT_SEASON = 2024
rows = []

for _, player in duration.iterrows():
    entry = int(player["entry_season"])
    cs    = int(player["career_seasons"])
    event = int(player["event"])

    # Skip players who never played (career_seasons = 0, never activated)
    # They contribute a single row with t=1 and exit=1
    if cs == 0:
        rows.append({
            "pfr_player_id":   player.get("pfr_player_id"),
            "pfr_player_name": player.get("pfr_player_name"),
            "entry_season":    entry,
            "season":          entry,
            "t":               1,          # year in league
            "exit":            1,          # left immediately
            "censored":        0,
            "round":           player.get("round"),
            "pick":            player.get("pick"),
            "position":        player.get("position"),
            "pos_group":       player.get("pos_group"),
            "college":         player.get("college"),
            "conf_group":      player.get("conf_group"),
            "team":            player.get("team"),
            "w_av":            player.get("w_av"),
            "allpro":          player.get("allpro"),
            "probowls":        player.get("probowls"),
            "team_prior_win_pct": player.get("team_prior_win_pct"),
        })
        continue

    # For players with cs > 0, expand to one row per season
    for t in range(1, cs + 1):
        season_t = entry + t - 1

        # Last observed season: exit = event (1 if career ended, 0 if censored)
        # All prior seasons: exit = 0 (player returned)
        if t == cs:
            exit_t    = event
            censored_t = 1 - event
        else:
            exit_t    = 0
            censored_t = 0

        rows.append({
            "pfr_player_id":   player.get("pfr_player_id"),
            "pfr_player_name": player.get("pfr_player_name"),
            "entry_season":    entry,
            "season":          season_t,
            "t":               t,
            "exit":            exit_t,
            "censored":        censored_t,
            "round":           player.get("round"),
            "pick":            player.get("pick"),
            "position":        player.get("position"),
            "pos_group":       player.get("pos_group"),
            "college":         player.get("college"),
            "conf_group":      player.get("conf_group"),
            "team":            player.get("team"),
            "w_av":            player.get("w_av"),
            "allpro":          player.get("allpro"),
            "probowls":        player.get("probowls"),
            "team_prior_win_pct": player.get("team_prior_win_pct"),
        })

py = pd.DataFrame(rows)
print(f"    Person-year rows: {len(py)}")
print(f"    Unique players:   {py['pfr_player_id'].nunique()}")
print(f"    Exit events:      {py['exit'].sum()}")
print(f"    Censored obs:     {py['censored'].sum()}")

# =============================================================================
# SECTION 3: Add time dummies (u_t vector)
# =============================================================================

print("\n[3] Adding year-in-league dummies (u_t vector)...")

# Cap at t=20 to avoid sparse cells for very long careers
MAX_T = 20
py["t_capped"] = py["t"].clip(upper=MAX_T)

# Create dummies for t = 1..20 (t=1 is reference category, omitted)
for t_val in range(2, MAX_T + 1):
    py[f"t{t_val}"] = (py["t_capped"] == t_val).astype(int)

print(f"    Added {MAX_T - 1} year-in-league dummies (t2..t{MAX_T})")

# =============================================================================
# SECTION 4: Add v_t covariates (pre-draft fixed characteristics)
# =============================================================================

print("\n[4] Adding pre-draft characteristics (v_t vector)...")

# Draft round group dummies
round_map = {
    1: "R1", 2: "R2", 3: "R3", 4: "R45", 5: "R45", 6: "R67", 7: "R67"
}
py["round_group"] = py["round"].map(round_map).fillna("R67")

# Log pick (better functional form than linear pick)
py["log_pick"] = np.log(py["pick"].clip(lower=1))

# Position group dummies
pos_map = {
    "QB": "QB", "RB": "RB_FB", "FB": "RB_FB",
    "WR": "WR_TE", "TE": "WR_TE",
    "T": "OL", "G": "OL", "C": "OL", "OL": "OL",
    "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL",
    "LB": "LB", "OLB": "LB", "ILB": "LB",
    "CB": "DB", "S": "DB", "DB": "DB",
    "K": "ST", "P": "ST", "LS": "ST"
}
py["pos_group"] = py["position"].map(pos_map).fillna("Other")

# Join combine measurables from players table
players_tbl = pd.read_csv(RAW_TABLES_DIR / "table_players.csv")
combine = players_tbl[["pfr_id","season","forty","wt","bench","ht"]].copy()
combine = combine.rename(columns={"pfr_id":"pfr_player_id","season":"entry_season"})
combine = combine.drop_duplicates(subset=["pfr_player_id"], keep="first")

py = py.merge(
    combine[["pfr_player_id","forty","wt","bench","ht"]],
    on="pfr_player_id",
    how="left"
)

print(f"    Combine joined for: {py['forty'].notna().sum()} rows")

# =============================================================================
# SECTION 5: Add w_t covariates (time-varying, injury signal)
# =============================================================================

print("\n[5] Adding time-varying covariates (w_t vector)...")

# Load injuries (2009-2024)
inj_path = RAW_DIR / "injuries" / "injuries_2009_2024.csv"
if inj_path.exists():
    injuries = pd.read_csv(inj_path)

    # Build season-level injury flag per player
    # A player is "injured" in a season if they appear on IR or out/doubtful
    # Use gsis_id as the player identifier
    injury_season = injuries[
        injuries["report_status"].isin(["Out", "Doubtful", "IR"])
        | injuries["practice_status"].str.contains("Did Not Practice", na=False)
    ].groupby(["season","gsis_id"]).size().reset_index(name="injury_count")

    injury_season["injured_flag"] = 1

    # Join to person-year on season + gsis_id
    # Need gsis_id in person-year -- get from duration table
    gsis_lookup = duration[["pfr_player_id","gsis_id"]].dropna().drop_duplicates()
    py = py.merge(gsis_lookup, on="pfr_player_id", how="left")
    py = py.merge(
        injury_season[["season","gsis_id","injured_flag"]],
        on=["season","gsis_id"],
        how="left"
    )
    py["injured_flag"] = py["injured_flag"].fillna(0).astype(int)

    print(f"    Injury flags added: {py['injured_flag'].sum()} injured player-seasons")
    print(f"    Coverage: seasons 2009+ only")
else:
    py["injured_flag"] = np.nan
    print("    [WARN] Injuries file not found -- injured_flag set to NA")

# =============================================================================
# SECTION 6: Add lagged performance (prior season w_av as career signal)
# =============================================================================

print("\n[6] Adding lagged performance covariate...")

# Prior season weighted AV -- use career AV as a proxy
# (we don't have season-level AV, so use career AV / career seasons as average)
py["avg_av_per_season"] = (py["w_av"] / py["t"].clip(lower=1)).round(3)

# =============================================================================
# SECTION 7: Standardize continuous covariates
# =============================================================================

print("\n[7] Standardizing continuous covariates...")

for col in ["log_pick", "forty", "wt", "bench", "avg_av_per_season",
            "team_prior_win_pct"]:
    if col in py.columns:
        mu  = py[col].mean()
        sd  = py[col].std()
        if sd > 0:
            py[f"{col}_std"] = ((py[col] - mu) / sd).round(4)
        else:
            py[f"{col}_std"] = 0.0

# =============================================================================
# SECTION 8: Save full person-year table
# =============================================================================

py.to_csv(PROCESSED_DIR / "person_year_full.csv", index=False)
print(f"\n    Saved: Data/Processed/person_year_full.csv")
print(f"    Rows: {len(py)} | Columns: {len(py.columns)}")

# =============================================================================
# SECTION 9: Build Heisman person-year table (proof of concept)
# =============================================================================

print("\n[8] Building Heisman person-year table...")

heisman_rows = []

for _, h in heisman.iterrows():
    if h["nfl_entry_season"] == 0:
        # Never played (undrafted/went to NBA)
        continue

    entry = int(h["nfl_entry_season"])
    cs    = int(h["career_seasons"])
    event = 0 if h["still_active"] else 1

    if cs == 0:
        heisman_rows.append({
            "player_name":     h["player_name"],
            "heisman_year":    h["heisman_year"],
            "college":         h["college"],
            "position":        h["position"],
            "heisman_finish":  h["heisman_finish"],
            "draft_round":     h.get("draft_round", h.get("draft_round", 0)),
            "draft_pick":      h.get("draft_pick", 0),
            "nfl_team":        h.get("nfl_team_drafted", h.get("nfl_team", "")),
            "entry_season":    entry,
            "season":          entry,
            "t":               1,
            "exit":            1,
            "censored":        0,
            "still_active":    int(h["still_active"]),
        })
        continue

    for t in range(1, cs + 1):
        season_t = entry + t - 1
        exit_t    = event if t == cs else 0
        censored_t = (1 - event) if t == cs else 0

        heisman_rows.append({
            "player_name":     h["player_name"],
            "heisman_year":    h["heisman_year"],
            "college":         h["college"],
            "position":        h["position"],
            "heisman_finish":  h["heisman_finish"],
            "draft_round":     h.get("draft_round", 0),
            "draft_pick":      h.get("draft_pick", 0),
            "nfl_team":        h.get("nfl_team_drafted", h.get("nfl_team", "")),
            "entry_season":    entry,
            "season":          season_t,
            "t":               t,
            "exit":            exit_t,
            "censored":        censored_t,
            "still_active":    int(h["still_active"]),
        })

py_heisman = pd.DataFrame(heisman_rows)

# Add t dummies
MAX_T_H = 15
py_heisman["t_capped"] = py_heisman["t"].clip(upper=MAX_T_H)
for t_val in range(2, MAX_T_H + 1):
    py_heisman[f"t{t_val}"] = (py_heisman["t_capped"] == t_val).astype(int)

# Add log pick
py_heisman["log_pick"] = np.log(py_heisman["draft_pick"].clip(lower=1))

# Position dummies for Heisman (QB/RB are the main groups)
py_heisman["is_qb"] = (py_heisman["position"] == "QB").astype(int)
py_heisman["is_rb"] = (py_heisman["position"] == "RB").astype(int)

py_heisman.to_csv(PROCESSED_DIR / "person_year_heisman.csv", index=False)

print(f"    Saved: Data/Processed/person_year_heisman.csv")
print(f"    Heisman player-seasons: {len(py_heisman)}")
print(f"    Unique Heisman players: {py_heisman['player_name'].nunique()}")
print(f"    Exit events:            {py_heisman['exit'].sum()}")

# Summary
print("\n" + "=" * 60)
print("Person-year datasets complete.")
print(f"  Full sample:    {len(py):,} rows ({py['pfr_player_id'].nunique()} players)")
print(f"  Heisman sample: {len(py_heisman)} rows ({py_heisman['player_name'].nunique()} players)")
print("\nNext step: run NFLDiscreteHazard.R")
print("=" * 60)
