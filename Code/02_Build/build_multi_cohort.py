"""
build_multi_cohort.py
=====================
Builds the person-year dataset for multiple NFL draft cohorts.
Extends build_2010_cohort.py with:

NEW COVARIATES (per Paarsch feedback May 2026):
  v_n (pre-draft fixed):
    - pick_pct       : draft pick as raw percentile 0-100
                       (replaces log_pick; Paarsch preference)
    - bmi            : weight (lbs) / height (in)^2 * 703
                       (pre-draft body composition metric)
    - wt_forty_inter : weight_std * forty_std
                       (interaction: heavier players tend to be slower)
    - cap_rookie     : cap_percent from first season of rookie contract
                       (normalized rookie contract value, from nflverse_contracts)

  w_nt (time-varying):
    - cap_pct_std    : player cap hit as % of salary cap in season t
                       (from nflverse_contracts cols list-column)
    - snap_pct_std   : player snap percentage (2012+, fixed join)
    - weeks_missed_std
    - team_winpct_std

Original code joined snap on cohort["player_id"] vs snap["pfr_player_id"]
  -- column name mismatch caused all-zero snap values.
  --join on pfr_player_id throughout, with gsis_id fallback.

MULTI-COHORT EXPANSION:
  Runs for each cohort year in COHORT_YEARS, then stacks into one
  combined person-year table.

USAGE:
  # Single verification cohort first:
  python3 build_multi_cohort.py --cohort 2005

  # Full stack 2000-2020:
  python3 build_multi_cohort.py --all

OUTPUT:
  Data/Processed/cohort_{YEAR}_person_year.csv   per cohort
  Data/Processed/multi_cohort_person_year.csv    full stacked table
  Data/Processed/multi_cohort_summary.txt
"""

import argparse
import pandas as pd
import numpy as np
import ast
import re
import json
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────
RAW_DIR        = Path("Data/Raw")
PROCESSED_DIR  = Path("Data/Processed")
RAW_TABLES_DIR = Path("Data/Raw/tables")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

J              = 15        # max year-in-league dummies
CURRENT_SEASON = 2025      # right-censoring point
ALL_COHORTS    = list(range(2000, 2021))  # 2000-2020 inclusive

# ── Argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--cohort", type=int, default=None,
                    help="Single cohort year, e.g. --cohort 2005")
parser.add_argument("--all", action="store_true",
                    help="Run all cohorts 2000-2020 and stack")
args = parser.parse_args()

if args.cohort:
    COHORT_YEARS = [args.cohort]
elif args.all:
    COHORT_YEARS = ALL_COHORTS
else:
    # Default: single verification cohort
    COHORT_YEARS = [2005]
    print("[INFO] No flag given. Defaulting to --cohort 2005 for verification.")
    print("       Run with --all to build full 2000-2020 stack.")

print("=" * 60)
print(f"Building Multi-Cohort Person-Year Dataset")
print(f"Cohorts: {COHORT_YEARS}")
print("=" * 60)

# =============================================================================
# SECTION 1: Load shared raw data (load once, reuse across cohorts)
# =============================================================================

print("\n[1] Loading shared raw data...")

draft   = pd.read_csv(RAW_TABLES_DIR / "table_draft_events.csv")
teams   = pd.read_csv(RAW_TABLES_DIR / "table_teams.csv")
combine = pd.read_csv(RAW_DIR / "combine" / "combine_2000_2020.csv")

print(f"    Draft events:  {len(draft)} rows")
print(f"    Teams:         {len(teams)} rows")
print(f"    Combine:       {len(combine)} rows")

# Injuries (2009+)
inj_path = RAW_DIR / "injuries" / "injuries_2009_2024.csv"
injuries = pd.read_csv(inj_path)
print(f"    Injuries:      {len(injuries)} rows")

# Snap counts (2012+) -- FIXED JOIN
snap_path = RAW_DIR / "player_stats" / "snap_counts_2012_2024.parquet"
snaps = pd.read_parquet(snap_path)
print(f"    Snap counts:   {len(snaps)} rows")
print(f"    Snap columns:  {list(snaps.columns)}")

# NOTE: rosters_seasonal_2000_2024.parquet is a 1-byte placeholder.
# Actual-team-per-season is now derived from depth_charts_2001_2024.parquet
# in Section 6. No roster load needed here.

# =============================================================================
# SECTION 2: Parse nflverse contracts -- cap hit per player per season
# =============================================================================

print("\n[2] Parsing nflverse contracts (cap_pct per player per season)...")

contracts_path = RAW_DIR / "contracts" / "nflverse_contracts.csv"
cap_rows = []

try:
    contracts = pd.read_csv(contracts_path)
    print(f"    Contracts file: {len(contracts)} rows")

    for _, row in contracts.iterrows():
        gsis = row.get("gsis_id", np.nan)
        if pd.isna(gsis):
            continue

        raw = str(row["cols"]).strip()
        # Fix missing commas between dict entries (newline-separated format)
        fixed = re.sub(r'\}\s*\{', '},{', raw)
        try:
            fixed_json = (fixed
                .replace("'", '"')
                .replace("None", "null")
                .replace("True", "true")
                .replace("False", "false")
            )
            year_entries = json.loads(fixed_json)
        except Exception:
            continue

        for entry in year_entries:
            yr = entry.get("year")
            cap_pct = entry.get("cap_percent")
            cap_num = entry.get("cap_number")
            if yr is None or cap_pct is None:
                continue
            try:
                cap_rows.append({
                    "gsis_id":    gsis,
                    "season":     int(yr),
                    "cap_pct":    float(cap_pct),
                    "cap_number": float(cap_num) if cap_num is not None else np.nan,
                })
            except (ValueError, TypeError):
                continue

    cap_df = pd.DataFrame(cap_rows)
    # Keep one row per player per season (take max cap pct if multiple contracts)
    cap_df = (cap_df
        .sort_values("cap_pct", ascending=False)
        .drop_duplicates(subset=["gsis_id","season"])
        .reset_index(drop=True)
    )
    print(f"    Player-seasons with cap data: {len(cap_df)}")
    print(f"    Season range: {cap_df['season'].min()} - {cap_df['season'].max()}")
    print(f"    cap_pct: mean={cap_df['cap_pct'].mean():.4f}, "
          f"max={cap_df['cap_pct'].max():.4f}")

    # Rookie contract cap pct: first season for each gsis_id
    cap_rookie = (cap_df
        .sort_values("season")
        .groupby("gsis_id")
        .first()
        .reset_index()
        [["gsis_id","cap_pct"]]
        .rename(columns={"cap_pct": "cap_rookie"})
    )
    print(f"    Rookie cap entries: {len(cap_rookie)}")

except Exception as e:
    print(f"    [WARN] Contracts parse failed: {e}")
    cap_df     = pd.DataFrame(columns=["gsis_id","season","cap_pct","cap_number"])
    cap_rookie = pd.DataFrame(columns=["gsis_id","cap_rookie"])

# =============================================================================
# SECTION 3: Build combine lookup with BMI
# =============================================================================

print("\n[3] Building combine lookup with BMI...")

# Standardize combine column names
col_rename = {}
for c in combine.columns:
    cl = c.lower()
    if "forty" in cl:                          col_rename[c] = "forty"
    elif cl in ["wt","weight"]:                col_rename[c] = "wt"
    elif cl in ["ht","height"]:                col_rename[c] = "ht"
    elif "bench" in cl:                        col_rename[c] = "bench"
    elif "pfr_id" in cl or "pfr_player_id" in cl: col_rename[c] = "pfr_player_id"
    elif "season" in cl or "draft_year" in cl: col_rename[c] = "combine_season"
    elif "player_name" in cl or cl == "name":  col_rename[c] = "player_name"

combine_c = combine.rename(columns=col_rename)

def parse_ht(h):
    """Convert height from '6-4' string or numeric inches to float inches."""
    try:
        if pd.isna(h): return np.nan
        h = str(h)
        if "-" in h:
            parts = h.split("-")
            return int(parts[0]) * 12 + int(parts[1])
        return float(h)
    except Exception:
        return np.nan

combine_c["ht_inches"] = combine_c["ht"].apply(parse_ht) if "ht" in combine_c.columns else np.nan

# BMI = (weight_lbs / height_in^2) * 703
combine_c["bmi"] = np.where(
    combine_c["ht_inches"].notna() & combine_c["wt"].notna() & (combine_c["ht_inches"] > 0),
    combine_c["wt"] / (combine_c["ht_inches"] ** 2) * 703,
    np.nan
)

keep_cols = [c for c in ["pfr_player_id","combine_season","player_name",
                          "forty","wt","ht_inches","bench","bmi"]
             if c in combine_c.columns]

combine_lookup = combine_c[keep_cols].copy()

# Deduplicate: keep one combine row per pfr_player_id
if "pfr_player_id" in combine_lookup.columns:
    combine_lookup = (combine_lookup
        .dropna(subset=["pfr_player_id"])
        .sort_values("pfr_player_id")
        .drop_duplicates(subset=["pfr_player_id"], keep="first")
    )
    print(f"    Combine lookup: {len(combine_lookup)} unique players")
    print(f"    BMI available: {combine_lookup['bmi'].notna().sum()}")
else:
    print("    [WARN] pfr_player_id not in combine -- name join only")

# =============================================================================
# SECTION 4: Build injury weeks table (2009+)
# =============================================================================

print("\n[4] Building injury weeks table...")

inj_relevant = injuries[
    injuries["report_status"].isin(["Out","Doubtful","IR","Injured Reserve"]) |
    injuries["practice_status"].str.contains("Did Not Practice|DNP", na=False, case=False)
].copy()

inj_weeks = (inj_relevant
    .groupby(["gsis_id","season"])["week"]
    .nunique()
    .reset_index()
    .rename(columns={"week": "weeks_missed"})
)
print(f"    Player-seasons with injury data: {len(inj_weeks)}")

# =============================================================================
# SECTION 5: Build snap percentage table (2012+) -- FIXED JOIN
# =============================================================================

print("\n[5] Building snap percentage table (2012+)...")
print(f"    Snap columns: {list(snaps.columns)}")

pct_cols = [c for c in snaps.columns if "pct" in c.lower()]
id_col   = None
for candidate in ["pfr_player_id","gsis_id","player_id","player"]:
    if candidate in snaps.columns:
        id_col = candidate
        break

if id_col and pct_cols and "season" in snaps.columns:
    snap_season = (snaps
        .groupby([id_col,"season"])[pct_cols]
        .mean()
        .reset_index()
    )
    snap_season["snap_pct"] = snap_season[pct_cols].max(axis=1)
    snap_season = snap_season[[id_col,"season","snap_pct"]].rename(
        columns={id_col: "snap_id"}
    )
    print(f"    Snap id column used: {id_col}")
    print(f"    Player-seasons with snap data: {len(snap_season)}")
    print(f"    snap_pct mean: {snap_season['snap_pct'].mean():.3f}")
    SNAP_ID_COL = id_col
else:
    snap_season = pd.DataFrame(columns=["snap_id","season","snap_pct"])
    SNAP_ID_COL = None
    print("    [WARN] snap join columns not found")

# =============================================================================
# SECTION 6: Build team win pct lag table from schedules
# Now built from schedules_2000_2024.csv so any team's record is available.
# Player's actual team per season comes from depth_charts_2001_2024.parquet
# (modal club_code in REG weeks). Fallback to drafting team where missing.
# =============================================================================

print("\n[6] Building team win pct lag from schedules...")

sched_path = RAW_DIR / "schedules" / "schedules_2000_2024.csv"
sched = pd.read_csv(sched_path)
sched_reg = sched[sched["game_type"] == "REG"].copy()

_home = sched_reg[["season","home_team","home_score","away_score"]].copy()
_home.columns = ["season","team","scored","allowed"]
_home["win"] = (_home["scored"] > _home["allowed"]).astype(int)

_away = sched_reg[["season","away_team","away_score","home_score"]].copy()
_away.columns = ["season","team","scored","allowed"]
_away["win"] = (_away["scored"] > _away["allowed"]).astype(int)

_games = pd.concat([_home, _away], ignore_index=True)
team_winpct_by_season = (
    _games.groupby(["season","team"])
    .agg(win_pct=("win", lambda x: x.sum() / x.count()))
    .reset_index()
)

# Lag: season t row holds t-1 win_pct
team_winpct_lag = (team_winpct_by_season
    .assign(join_season=lambda d: d["season"] + 1)
    .rename(columns={"win_pct": "team_winpct_lag", "team": "join_team"})
    [["join_season", "join_team", "team_winpct_lag"]]
)
print(f"    Team-season records: {len(team_winpct_by_season)}")
print(f"    Season coverage: {team_winpct_by_season['season'].min()}"
      f" - {team_winpct_by_season['season'].max()}")

# Player actual team per season from depth charts (modal REG club_code)
dc_path = RAW_DIR / "rosters" / "depth_charts_2001_2024.parquet"
try:
    dc = pd.read_parquet(dc_path)
    dc_reg = dc[dc["game_type"] == "REG"].copy()
    player_actual_team = (
        dc_reg.groupby(["gsis_id","season"])["club_code"]
        .agg(lambda x: x.value_counts().index[0])
        .reset_index()
        .rename(columns={"club_code": "actual_team_dc"})
    )
    print(f"    Depth chart player-seasons: {len(player_actual_team)}")
    DC_AVAILABLE = True
except Exception as e:
    player_actual_team = pd.DataFrame(columns=["gsis_id","season","actual_team_dc"])
    DC_AVAILABLE = False
    print(f"    [WARN] Depth charts failed: {e}")

# Remap: nflverse draft-table team codes -> schedules team codes
# (only needed for the drafting-team fallback path)
TEAM_REMAP = {
    "TAM": "TB",  "NWE": "NE",  "KAN": "KC",
    "GNB": "GB",  "SFO": "SF",  "NOR": "NO",
    "LAR": "LA",  "SDG": "LAC", "LVR": "LV",
}

# =============================================================================
# SECTION 7: Position and conference maps
# =============================================================================

POS_MAP = {
    "QB":"QB","RB":"RB_FB","FB":"RB_FB",
    "WR":"WR_TE","TE":"WR_TE",
    "T":"OL","G":"OL","C":"OL","OL":"OL",
    "DE":"DL","DT":"DL","NT":"DL","DL":"DL",
    "LB":"LB","OLB":"LB","ILB":"LB",
    "CB":"DB","S":"DB","DB":"DB","FS":"DB","SS":"DB",
    "K":"ST","P":"ST","LS":"ST",
}

CONF_MAP = {
    "SEC":"SEC","Big Ten":"Big_Ten","ACC":"ACC",
    "Big 12":"Big_12","Pac-10":"Pac","Pac-12":"Pac",
    "Big East":"Big_East",
}

# =============================================================================
# SECTION 8: Standardization helper
# =============================================================================

def standardize(series, name="", sample_mask=None):
    """Standardize series to mean 0, SD 1. Optionally compute stats on a mask."""
    if sample_mask is not None:
        mu = series[sample_mask].mean()
        sd = series[sample_mask].std()
    else:
        mu = series.mean()
        sd = series.std()
    if sd > 0:
        result = (series - mu) / sd
        if name:
            print(f"    {name}: mean={mu:.3f}, sd={sd:.3f}, "
                  f"n_valid={series.notna().sum()}")
        return result
    return pd.Series(np.zeros(len(series)), index=series.index)

# =============================================================================
# SECTION 9: Per-cohort builder function
# =============================================================================

def build_cohort(cohort_year):
    """Build person-year table for one draft cohort. Returns DataFrame."""
    print(f"\n{'='*50}")
    print(f"  COHORT {cohort_year}")
    print(f"{'='*50}")

    # ── 9a. Filter to cohort ──────────────────────────────────────────────────
    cohort = draft[draft["season"] == cohort_year].copy()
    print(f"  Raw cohort size: {len(cohort)} players")
    if len(cohort) == 0:
        print(f"  [WARN] No players found for {cohort_year}, skipping.")
        return pd.DataFrame()

    # ── 9b. Career duration ───────────────────────────────────────────────────
    cohort["entry_season"] = cohort_year
    cohort["exit_season"]  = cohort["to"].fillna(cohort_year).astype(int)
    cohort["t_n"]          = (cohort["exit_season"] - cohort["entry_season"]).clip(lower=0)
    cohort["active_at_censor"]  = (cohort["exit_season"] >= CURRENT_SEASON).astype(int)
    cohort["event"]        = 1 - cohort["active_at_censor"]

    print(f"  t_n: min={cohort['t_n'].min()}, "
          f"median={cohort['t_n'].median():.0f}, "
          f"max={cohort['t_n'].max()}")
    print(f"  Events: {cohort['event'].sum()}  Censored: {cohort['active_at_censor'].sum()}")

    # ── 9c. Position and conference ───────────────────────────────────────────
    cohort["pos_group"]  = cohort["position"].map(POS_MAP).fillna("Other")
    cohort["conf_group"] = cohort["college_conference"].map(CONF_MAP).fillna("Other_G5")

    # -- 9c-bis. Stable player id (fixes player_id == 0 artifact) --------------
    # Priority: pfr_player_id -> gsis_id -> deterministic synthetic. Never null,
    # never 0, unique within the panel. The ~256 draftees with no pfr/gsis are
    # zero-season washouts; they get syn_{entry_season}_{pick} ids instead of
    # collapsing onto a single shared 0 bucket.
    def _resolve_pid(r):
        p = r.get("pfr_player_id")
        if isinstance(p, str) and p.strip():
            return p.strip()
        g = r.get("gsis_id")
        if isinstance(g, str) and g.strip():
            return g.strip()
        pk = r.get("pick")
        pk = int(pk) if pd.notna(pk) else r.name
        return f"syn_{int(r['entry_season'])}_{pk}"
    cohort["stable_pid"] = cohort.apply(_resolve_pid, axis=1)
    n_syn = int(cohort["stable_pid"].str.startswith("syn_").sum())
    print(f"  player id: {len(cohort) - n_syn} real, {n_syn} synthetic (no pfr/gsis)")

    # ── 9d. Join combine -- FIXED: use pfr_player_id throughout ──────────────
    if "pfr_player_id" in combine_lookup.columns and "pfr_player_id" in cohort.columns:
        cohort = cohort.merge(
            combine_lookup,
            on="pfr_player_id",
            how="left"
        )
        print(f"  forty joined: {cohort['forty'].notna().sum()}/{len(cohort)}")
        print(f"  bmi joined:   {cohort['bmi'].notna().sum()}/{len(cohort)}")
    else:
        for c in ["forty","wt","ht_inches","bench","bmi"]:
            cohort[c] = np.nan
        print("  [WARN] combine join unavailable")

    # ── 9e. Pick percentile (standardized) ───────────────────────────────────────
    # Raw 0-100 then standardized so NR Hessian is well-conditioned.
    # pick 1 = 0th percentile (best), last pick = 100th (worst).
    total_picks = cohort["pick"].max()
    cohort["pick_pct_raw"] = ((cohort["pick"] - 1) / max(total_picks - 1, 1)) * 100
    cohort["pick_pct_std"] = standardize(cohort["pick_pct_raw"], "pick_pct")
    print(f"  pick_pct_raw: min={cohort['pick_pct_raw'].min():.1f}, "
          f"max={cohort['pick_pct_raw'].max():.1f}")

    # ── 9f. Standardize continuous v_n covariates ─────────────────────────────
    # wt_std and ht_std dropped: collinear with bmi_std (BMI = f(wt, ht)).
    # bmi_std is the single body composition measure.
    # wt_forty_inter uses a temporary wt_std for the interaction only.
    cohort["forty_std"]    = standardize(cohort["forty"],      "forty")
    _wt_std_tmp            = standardize(cohort["wt"],         "wt(for interaction)")
    cohort["bench_std"]    = standardize(cohort["bench"],      "bench")
    cohort["bmi_std"]      = standardize(cohort["bmi"],        "bmi")

    # Weight x forty interaction (heavier players tend to be slower)
    cohort["wt_forty_inter"] = _wt_std_tmp.fillna(0) * cohort["forty_std"].fillna(0)
    print(f"  wt_forty_inter: mean={cohort['wt_forty_inter'].mean():.3f}")

    # ── 9g. Rookie cap pct (v_n fixed) ───────────────────────────────────────
    if "gsis_id" in cohort.columns and len(cap_rookie) > 0:
        cohort = cohort.merge(cap_rookie, on="gsis_id", how="left")
        print(f"  cap_rookie joined: {cohort['cap_rookie'].notna().sum()}/{len(cohort)}")
    else:
        cohort["cap_rookie"] = np.nan

    cohort["cap_rookie_std"] = standardize(cohort["cap_rookie"], "cap_rookie")

    # ── 9h. Expand to person-year ─────────────────────────────────────────────
    rows = []
    for _, player in cohort.iterrows():
        t_n   = int(player["t_n"])
        entry = int(player["entry_season"])
        event = int(player["event"])
        gsis  = player.get("gsis_id", np.nan)
        pfr   = player.get("stable_pid", "")   # was pfr_player_id; now the resolved id

        v_fixed = {
            "cohort_year":     cohort_year,
            "player_id":       pfr,
            "player_name":     player.get("pfr_player_name",""),
            "gsis_id":         gsis,
            "entry_season":    entry,
            "pick":            player.get("pick", np.nan),
            "pick_pct_raw":    player.get("pick_pct_raw", np.nan),
            "pick_pct_std":    player.get("pick_pct_std", np.nan),
            "pos_group":       player.get("pos_group","Other"),
            "conf_group":      player.get("conf_group","Other_G5"),
            # continuous v_n
            "forty_std":       player.get("forty_std", np.nan),

            "bench_std":       player.get("bench_std", np.nan),
            "bmi_std":         player.get("bmi_std", np.nan),
            "wt_forty_inter":  player.get("wt_forty_inter", np.nan),
            "cap_rookie_std":  player.get("cap_rookie_std", np.nan),
            "t_n":             t_n,
            "censored":        1 - event,
        }

        for t in range(1, t_n + 1):
            season_t = entry + t - 1
            rows.append({"y":0, "t":t, "season":season_t,
                         "nfl_team": player.get("team",""), **v_fixed})

        # Exit row
        rows.append({"y": event, "t": t_n + 1, "season": entry + t_n,
                     "nfl_team": player.get("team",""), **v_fixed})

    py = pd.DataFrame(rows)
    print(f"  Expanded to {len(py)} rows (T = {cohort['t_n'].sum()} + {len(cohort)})")

    # ── 9i. Year-in-league dummies (u_nt) ────────────────────────────────────
    for j in range(1, J + 1):
        py[f"u{j:02d}"] = (py["t"] == j).astype(int)

    # ── 9j. Position and conference dummies ──────────────────────────────────
    pos_dummies  = pd.get_dummies(py["pos_group"],  prefix="pos",  drop_first=False)
    conf_dummies = pd.get_dummies(py["conf_group"], prefix="conf", drop_first=False)

    for ref in ["pos_OL", "conf_Other_G5"]:
        if ref in pos_dummies.columns:  pos_dummies  = pos_dummies.drop(columns=[ref])
        if ref in conf_dummies.columns: conf_dummies = conf_dummies.drop(columns=[ref])

    py = pd.concat([py, pos_dummies, conf_dummies], axis=1)

    # ── 9k. Join injury weeks (w_nt) ─────────────────────────────────────────
    py = py.merge(inj_weeks, on=["gsis_id","season"], how="left")
    py["weeks_missed"] = py["weeks_missed"].fillna(0)
    py["weeks_missed_std"] = standardize(py["weeks_missed"], "weeks_missed")

    # ── 9l. Join snap percentage (w_nt) -- FIXED ─────────────────────────────
    # py carries "player_id" (= pfr_player_id from draft table).
    # snap_season has snap_id = pfr_player_id value.
    # We rename snap key to match py column name dynamically.
    if SNAP_ID_COL and len(snap_season) > 0:
        if SNAP_ID_COL == "pfr_player_id":
            # py stores this as "player_id" -- rename snap to match
            snap_join = snap_season.rename(columns={"snap_id": "player_id"})
            if "player_id" in py.columns:
                py = py.merge(snap_join, on=["player_id", "season"], how="left")
            else:
                py["snap_pct"] = np.nan
        elif SNAP_ID_COL == "gsis_id":
            py = py.merge(
                snap_season.rename(columns={"snap_id": "gsis_id"}),
                on=["gsis_id", "season"],
                how="left"
            )
        else:
            py["snap_pct"] = np.nan
    else:
        py["snap_pct"] = np.nan

    # Standardize on seasons where snap data exists (2012+)
    has_snap = (py["season"] >= 2012) & py["snap_pct"].notna()
    py["snap_pct"] = py["snap_pct"].fillna(0.0)
    py["snap_pct_std"] = standardize(
        py["snap_pct"], "snap_pct", sample_mask=(py["season"] >= 2012)
    )
    # NOTE: snap_missing dropped -- causes perfect multicollinearity
    # in cohorts where entry years = snap-missing years (e.g. 2010 cohort).
    # u01 + u02 dummies already absorb that effect.
    print(f"  snap_pct: {has_snap.sum()} player-seasons with real data")

    # ── 9m. Join time-varying cap hit (w_nt) ─────────────────────────────────
    if len(cap_df) > 0:
        py = py.merge(cap_df[["gsis_id","season","cap_pct"]], 
                      on=["gsis_id","season"], how="left")
        py["cap_pct_std"] = standardize(
            py["cap_pct"].fillna(0), "cap_pct"
        )
        print(f"  cap_pct: {py['cap_pct'].notna().sum()} player-seasons joined")
    else:
        py["cap_pct"]     = np.nan
        py["cap_pct_std"] = 0.0

    # ── 9n. Join actual team per season from depth charts (for win pct lag) ────
    # use player's actual team each season (modal club_code in REG weeks)
    # rather than drafting team. Depth charts cover 2001+; fall back to
    # drafting team (nfl_team, remapped to schedules codes) for 2000 and any
    # missing entries. 10,323 / 30,046 person-seasons had a different actual
    # team than the drafting team -- this was materially biasing the covariate.
    if DC_AVAILABLE and len(player_actual_team) > 0:
        py = py.merge(player_actual_team, on=["gsis_id","season"], how="left")
        # Remap drafting-team codes to schedules codes for the fallback
        py["nfl_team_mapped"] = py["nfl_team"].map(
            lambda t: TEAM_REMAP.get(t, t) if pd.notna(t) else t
        )
        py["nfl_team_use"] = py["actual_team_dc"].fillna(py["nfl_team_mapped"])
        n_dc = py["actual_team_dc"].notna().sum()
        n_fb = py["actual_team_dc"].isna().sum()
        print(f"  team source: {n_dc} from depth charts, {n_fb} from drafting team fallback")
    else:
        py["nfl_team_mapped"] = py["nfl_team"].map(
            lambda t: TEAM_REMAP.get(t, t) if pd.notna(t) else t
        )
        py["nfl_team_use"] = py["nfl_team_mapped"]
        print("  team source: drafting team only (depth charts unavailable)")

    py = py.merge(
        team_winpct_lag,
        left_on=["season","nfl_team_use"],
        right_on=["join_season","join_team"],
        how="left"
    )
    fill_winpct = team_winpct_lag["team_winpct_lag"].mean()
    py["team_winpct_lag"]  = py["team_winpct_lag"].fillna(fill_winpct)
    py["team_winpct_std"]  = standardize(py["team_winpct_lag"], "team_winpct")

    # ── 9o. Fill any remaining NA in design matrix ────────────────────────────
    u_cols    = [f"u{j:02d}" for j in range(1, J+1)]
    pos_cols  = [c for c in py.columns if c.startswith("pos_") and c not in ["pos_group"]]
    conf_cols = [c for c in py.columns if c.startswith("conf_") and c not in ["conf_group"]]
    v_cont    = ["pick_pct_std","forty_std","bench_std",
                 "bmi_std","wt_forty_inter","cap_rookie_std"]
    w_cols    = ["weeks_missed_std","snap_pct_std","cap_pct_std","team_winpct_std"]

    all_x = u_cols + pos_cols + conf_cols + v_cont + w_cols
    for col in all_x:
        if col not in py.columns:
            py[col] = 0.0
        n_na = py[col].isna().sum()
        if n_na > 0:
            py[col] = py[col].fillna(0.0)

    # ── 9p. Select final columns ──────────────────────────────────────────────
    id_cols = ["cohort_year","y","player_id","player_name","gsis_id",
               "entry_season","season","t","t_n","censored",
               "pos_group","conf_group","pick","pick_pct_raw","pick_pct_std","nfl_team_use"]
    id_cols = [c for c in id_cols if c in py.columns]
    final   = py[id_cols + all_x].copy()

    # Deduplicate columns before return (guards against .1 suffixed
    # duplicates from earlier pipeline runs or re-merges)
    final = final.loc[:, ~final.columns.duplicated()]
    final = final[[c for c in final.columns
                   if not (c.endswith('.1') or c.endswith('.2'))]]

    print(f"  Final shape: {final.shape}")
    print(f"  k (design matrix cols): {len(all_x)}")
    print(f"  y=1 (exits): {final['y'].sum()}")

    return final

# =============================================================================
# SECTION 10: Run builder for each cohort and stack
# =============================================================================

all_cohort_dfs = []

for yr in COHORT_YEARS:
    df = build_cohort(yr)
    if len(df) > 0:
        # Save individual cohort file
        out = PROCESSED_DIR / f"cohort_{yr}_person_year.csv"
        df.to_csv(out, index=False)
        print(f"  Saved: {out}")
        all_cohort_dfs.append(df)

# =============================================================================
# SECTION 11: Stack all cohorts into combined table
# =============================================================================

if len(all_cohort_dfs) > 1:
    print(f"\n[Stack] Combining {len(all_cohort_dfs)} cohorts...")
    # align=True handles different dummy column sets across cohorts
    # (e.g. a conference present in 2005 but absent in 2020)
    combined = pd.concat(all_cohort_dfs, ignore_index=True, sort=False)
    # Fill only numeric/design columns. Never fillna(0) on id columns -- that is
    # exactly what stamped the ~256 null-id washouts onto a single player_id == 0
    # bucket in the first place.
    _idc  = [c for c in ["player_id", "player_name", "gsis_id",
                         "pos_group", "conf_group", "nfl_team_use"]
             if c in combined.columns]
    _numc = [c for c in combined.columns if c not in _idc]
    combined[_numc] = combined[_numc].fillna(0)
    # Remove any duplicate columns that snuck in (e.g. pick_pct_std.1
    # from earlier pipeline runs that left a renamed duplicate)
    combined = combined.loc[:, ~combined.columns.duplicated()]
    # Also drop any auto-renamed .1 / .2 suffixed duplicates
    combined = combined[[c for c in combined.columns
                          if not (c.endswith('.1') or c.endswith('.2'))]]

    out_combined = PROCESSED_DIR / "multi_cohort_person_year.csv"
    combined.to_csv(out_combined, index=False)
    print(f"  Stacked table: {len(combined)} rows, {len(combined.columns)} cols")
    print(f"  Saved: {out_combined}")

    # Summary
    summary = f"""
Multi-Cohort Person-Year Dataset
=================================
Cohorts: {COHORT_YEARS[0]} -- {COHORT_YEARS[-1]}
Total cohorts: {len(all_cohort_dfs)}
Total rows T:  {len(combined)}
y=1 exits:     {int(combined['y'].sum())}
y=0 other:     {int((combined['y']==0).sum())}

NEW COVARIATES vs 2010-only model
----------------------------------
pick_pct        : raw percentile 0-100 (replaces log_pick per Paarsch)
bmi_std         : (wt/ht^2)*703 standardized
wt_forty_inter  : wt_std * forty_std interaction
cap_rookie_std  : normalized rookie contract cap pct
cap_pct_std     : annual cap hit pct (time-varying)
snap_pct_std    : snap percentage 2012+ (FIXED join)

SNAP JOIN FIX
-------------
Original: joined on cohort player_id vs snap pfr_player_id (mismatch)
Fixed:    detects snap id column dynamically, joins correctly

snap_missing DROPPED
--------------------
snap_missing = u01+u02 in 2010 cohort (perfect multicollinearity).
u01 and u02 dummies absorb the year-1/year-2 effect already.
"""
    with open(PROCESSED_DIR / "multi_cohort_summary.txt", "w") as f:
        f.write(summary)
    print(f"  Summary saved: {PROCESSED_DIR}/multi_cohort_summary.txt")

elif len(all_cohort_dfs) == 1:
    print(f"\n[Single cohort] No stacking needed.")
    print(f"  File saved as: cohort_{COHORT_YEARS[0]}_person_year.csv")

print("\n" + "=" * 60)
print("BUILD COMPLETE")
print(f"  Cohorts processed: {len(all_cohort_dfs)}")
if all_cohort_dfs:
    total_rows = sum(len(d) for d in all_cohort_dfs)
    total_exits = sum(d['y'].sum() for d in all_cohort_dfs)
    print(f"  Total rows: {total_rows}")
    print(f"  Total exits: {total_exits}")
print("=" * 60)
print("\nNext steps:")
print("  Single cohort verify: python3 build_multi_cohort.py --cohort 2005")
print("  Full stack:           python3 build_multi_cohort.py --all")
print("  Then run:             python3 estimate_duration_model.py --input multi_cohort")
