"""
collect_nfl_data.py
====================
NFL Draft Matching Project -- Data Collection Script
Ethan Young, UCF MSBA Capstone 2026

INSTALL DEPENDENCIES FIRST:
    pip3 install --only-binary=:all: nfl_data_py requests beautifulsoup4 lxml tqdm pyarrow certifi

USAGE:
    python3 collect_nfl_data.py

OUTPUT DIRECTORY STRUCTURE:
    data/
    ├── raw/
    │   ├── combine/
    │   ├── draft_picks/
    │   ├── rosters/
    │   ├── player_stats/
    │   ├── injuries/
    │   ├── contracts/
    │   ├── schedules/
    │   ├── pfr_advanced/
    │   └── nextgen/
    └── processed/
        ├── table_players.csv
        ├── table_teams.csv
        ├── table_draft_events.csv
        └── table_career_outcomes.csv

SOURCES USED:
    1. nfl_data_py     -- primary NFL data wrapper (nflverse ecosystem)
    2. Pro Football Reference (PFR) via requests + BeautifulSoup
    3. College Football Data API (CFBD) -- free, no key needed
    4. Over The Cap (OTC) -- salary/contract data
"""

import os
import ssl
import time
import json
import warnings
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm

warnings.filterwarnings("ignore")


try:
    import certifi
    os.environ["SSL_CERT_FILE"]       = certifi.where()
    os.environ["REQUESTS_CA_BUNDLE"]  = certifi.where()
    ssl._create_default_https_context = ssl.create_default_context
    print(f"SSL certificates loaded from: {certifi.where()}")
except ImportError:
    print("[WARN] certifi not found. Run: pip3 install certifi")

# ── Configuration ─────────────────────────────────────────────────────────────

DRAFT_YEARS   = list(range(1985, 2021))   # 1985-2020 inclusive (combine reliable from 1987)
SEASON_YEARS  = list(range(1999, 2025))   # career outcomes through 2024 (stats reliable from 1999)
OUTPUT_DIR    = Path("Data")
RAW_DIR       = OUTPUT_DIR / "Raw"
PROCESSED_DIR = OUTPUT_DIR / "Processed"
RAW_TABLES_DIR = Path("Data/Raw/tables")

PFR_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# PFR rate limit: 20 requests/minute is safe; 4-second sleep keeps us under it
PFR_SLEEP = 4.0

# ── Directory setup ───────────────────────────────────────────────────────────

for subdir in [
    "combine", "draft_picks", "rosters", "player_stats",
    "injuries", "contracts", "schedules", "pfr_advanced", "nextgen",
]:
    (RAW_DIR / subdir).mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("NFL Draft Matching Project -- Data Collection")
print("=" * 60)


# =============================================================================
# SECTION 1: nfl_data_py (nflverse ecosystem)
# Using nfl_data_py 0.3.2 function names throughout.
# Verified available functions:
#   import_combine_data, import_draft_picks, import_seasonal_rosters,
#   import_weekly_rosters, import_seasonal_data, import_weekly_data,
#   import_injuries, import_schedules, import_team_desc, import_ngs_data,
#   import_seasonal_pfr, import_weekly_pfr, import_snap_counts,
#   import_depth_charts, import_ids, import_players, import_contracts,
#   import_draft_values, import_qbr, import_win_totals
# =============================================================================

def collect_nflverse():
    try:
        import nfl_data_py as nfl
    except ImportError:
        print("[ERROR] nfl_data_py not installed.")
        print("        Run: pip3 install --only-binary=:all: nfl_data_py")
        return

    print("\n── SECTION 1: nflverse (nfl_data_py 0.3.2) ────────────────")

    # ── 1a. NFL Combine (2000-2020) ───────────────────────────────────────────
    # Columns: season, draft_year, draft_round, draft_pick, draft_ovr,
    # player_name, pos, school, ht, wt, forty, vertical, bench_reps,
    # broad_jump, cone, shuttle, team, pfr_id, cfb_id
    print("  [1a] Combine data...")
    try:
        combine = nfl.import_combine_data(DRAFT_YEARS)
        combine.to_parquet(RAW_DIR / "combine" / "combine_2000_2020.parquet", index=False)
        combine.to_csv(RAW_DIR / "combine" / "combine_2000_2020.csv", index=False)
        print(f"     Saved {len(combine)} combine records.")
    except Exception as e:
        print(f"     [WARN] Combine failed: {e}")

    # ── 1b. Draft picks (2000-2020) ───────────────────────────────────────────
    # Columns: season, round, pick, team, player_name, position, college,
    # pfr_player_id, approximate_value, games, starts, ...
    print("  [1b] Draft picks...")
    try:
        draft = nfl.import_draft_picks(DRAFT_YEARS)
        draft.to_parquet(RAW_DIR / "draft_picks" / "draft_picks_2000_2020.parquet", index=False)
        draft.to_csv(RAW_DIR / "draft_picks" / "draft_picks_2000_2020.csv", index=False)
        print(f"     Saved {len(draft)} draft picks.")
    except Exception as e:
        print(f"     [WARN] Draft picks failed: {e}")

    # ── 1c. Seasonal rosters (2000-2024) ──────────────────────────────────────
    # NOTE: correct function name in 0.3.2 is import_seasonal_rosters
    # Columns: season, team, position, depth_chart_position,
    # jersey_number, status, player_name, player_id, birth_date,
    # height, weight, college, gsis_id, espn_id, pfr_id, ...
    print("  [1c] Seasonal rosters (2000-2024)... [may take a minute]")
    try:
        rosters = nfl.import_seasonal_rosters(SEASON_YEARS)
        rosters.to_parquet(
            RAW_DIR / "rosters" / "rosters_seasonal_2000_2024.parquet", index=False
        )
        rosters.to_csv(RAW_DIR / "rosters" / "rosters_seasonal_2000_2024.csv", index=False)
        print(f"     Saved {len(rosters)} seasonal roster records.")
    except Exception as e:
        print(f"     [WARN] Seasonal rosters failed: {e}")

    # ── 1d. Weekly rosters (2000-2024) ────────────────────────────────────────
    # Captures week-by-week team membership -- identifies exact week of
    # roster separation events for the duration model
    print("  [1d] Weekly rosters (2000-2024)... [large download]")
    try:
        weekly_rosters = nfl.import_weekly_rosters(SEASON_YEARS)
        weekly_rosters.to_parquet(
            RAW_DIR / "rosters" / "rosters_weekly_2000_2024.parquet", index=False
        )
        print(f"     Saved {len(weekly_rosters)} weekly roster records (parquet only).")
    except Exception as e:
        print(f"     [WARN] Weekly rosters failed: {e}")

    # ── 1e. Season-level player stats (2000-2024) ─────────────────────────────
    # Columns: player_id, player_name, position, recent_team, season,
    # completions, attempts, passing_yards, passing_tds, interceptions,
    # carries, rushing_yards, rushing_tds, receptions, targets,
    # receiving_yards, receiving_tds, target_share, fantasy_points, games, ...
    print("  [1e] Player stats (seasonal, 2000-2024)...")
    try:
        stats = nfl.import_seasonal_data(SEASON_YEARS)
        stats.to_parquet(RAW_DIR / "player_stats" / "player_stats_seasonal.parquet", index=False)
        stats.to_csv(RAW_DIR / "player_stats" / "player_stats_seasonal.csv", index=False)
        print(f"     Saved {len(stats)} player-season records.")
    except Exception as e:
        print(f"     [WARN] Seasonal stats failed: {e}")

    # ── 1f. Weekly player stats (2000-2024) ───────────────────────────────────
    print("  [1f] Player stats (weekly, 2000-2024)... [large download]")
    try:
        weekly = nfl.import_weekly_data(SEASON_YEARS)
        weekly.to_parquet(RAW_DIR / "player_stats" / "player_stats_weekly.parquet", index=False)
        print(f"     Saved {len(weekly)} player-week records (parquet only).")
    except Exception as e:
        print(f"     [WARN] Weekly stats failed: {e}")

    # ── 1g. Injury reports (2009-2024) ────────────────────────────────────────
    # Columns: season, week, team, gsis_id, player_name,
    # report_primary_injury, report_secondary_injury,
    # report_status, practice_status, date_modified
    print("  [1g] Injury reports (2009-2024)...")
    try:
        inj_years = [y for y in SEASON_YEARS if y >= 2009]
        injuries = nfl.import_injuries(inj_years)
        injuries.to_parquet(RAW_DIR / "injuries" / "injuries_2009_2024.parquet", index=False)
        injuries.to_csv(RAW_DIR / "injuries" / "injuries_2009_2024.csv", index=False)
        print(f"     Saved {len(injuries)} injury records.")
    except Exception as e:
        print(f"     [WARN] Injuries failed: {e}")

    # ── 1h. Schedules / game results (2000-2024) ──────────────────────────────
    # Columns: game_id, season, game_type, week, gameday, away_team,
    # away_score, home_team, home_score, result, spread_line,
    # away_moneyline, home_moneyline, total_line, away_coach, home_coach,
    # referee, roof, surface, temp, wind, stadium, ...
    print("  [1h] Schedules and results (2000-2024)...")
    try:
        sched = nfl.import_schedules(SEASON_YEARS)
        sched.to_parquet(RAW_DIR / "schedules" / "schedules_2000_2024.parquet", index=False)
        sched.to_csv(RAW_DIR / "schedules" / "schedules_2000_2024.csv", index=False)
        print(f"     Saved {len(sched)} game records.")
    except Exception as e:
        print(f"     [WARN] Schedules failed: {e}")

    # ── 1i. Team descriptions ─────────────────────────────────────────────────
    print("  [1i] Team descriptions...")
    try:
        team_desc = nfl.import_team_desc()
        team_desc.to_csv(RAW_DIR / "rosters" / "team_descriptions.csv", index=False)
        print(f"     Saved {len(team_desc)} team descriptions.")
    except Exception as e:
        print(f"     [WARN] Team descriptions failed: {e}")

    # ── 1j. Next Gen Stats (2016-2024) ────────────────────────────────────────
    # Tracking metrics: avg separation, cushion, intended air yards,
    # time to throw, avg yac above expectation, etc.
    print("  [1j] Next Gen Stats (2016-2024)...")
    ngs_years = [y for y in SEASON_YEARS if y >= 2016]
    for stat_type in ["passing", "rushing", "receiving"]:
        try:
            ngs = nfl.import_ngs_data(stat_type, ngs_years)
            ngs.to_parquet(
                RAW_DIR / "nextgen" / f"ngs_{stat_type}_2016_2024.parquet", index=False
            )
            print(f"     NGS {stat_type}: {len(ngs)} records.")
        except Exception as e:
            print(f"     [WARN] NGS {stat_type} failed: {e}")

    # ── 1k. PFR seasonal advanced stats (2018-2024) ───────────────────────────
    # NOTE: correct function name in 0.3.2 is import_seasonal_pfr
    # Captures: pocket time, times pressured, drops, adot, yac, etc.
    print("  [1k] PFR seasonal advanced stats (2018-2024)...")
    pfr_years = [y for y in SEASON_YEARS if y >= 2018]
    for stat_type in ["pass", "rush", "rec"]:
        try:
            pfr_s = nfl.import_seasonal_pfr(stat_type, pfr_years)
            pfr_s.to_parquet(
                RAW_DIR / "pfr_advanced" / f"pfr_seasonal_{stat_type}_2018_2024.parquet",
                index=False
            )
            print(f"     PFR seasonal {stat_type}: {len(pfr_s)} records.")
        except Exception as e:
            print(f"     [WARN] PFR seasonal {stat_type} failed: {e}")

    # ── 1l. Snap counts (2012-2024) ───────────────────────────────────────────
    # Columns: player, pfr_player_id, position, team, game_id, week, season,
    # offense_snaps, offense_pct, defense_snaps, defense_pct, st_snaps, st_pct
    print("  [1l] Snap counts (2012-2024)...")
    try:
        snap_years = [y for y in SEASON_YEARS if y >= 2012]
        snaps = nfl.import_snap_counts(snap_years)
        snaps.to_parquet(RAW_DIR / "player_stats" / "snap_counts_2012_2024.parquet", index=False)
        print(f"     Saved {len(snaps)} snap count records.")
    except Exception as e:
        print(f"     [WARN] Snap counts failed: {e}")

    # ── 1m. Depth charts (2001-2024) ──────────────────────────────────────────
    print("  [1m] Depth charts (2001-2024)...")
    try:
        dc_years = [y for y in SEASON_YEARS if y >= 2001]
        depth = nfl.import_depth_charts(dc_years)
        depth.to_parquet(RAW_DIR / "rosters" / "depth_charts_2001_2024.parquet", index=False)
        print(f"     Saved {len(depth)} depth chart records.")
    except Exception as e:
        print(f"     [WARN] Depth charts failed: {e}")

    # ── 1n. Player ID crosswalk ───────────────────────────────────────────────
    # Maps gsis_id, espn_id, pfr_id, cfb_id across all data sources.
    # Critical for joining nflverse to PFR and CFBD tables.
    print("  [1n] Player ID crosswalk...")
    try:
        ids = nfl.import_ids()
        ids.to_csv(RAW_DIR / "rosters" / "player_id_crosswalk.csv", index=False)
        print(f"     Saved {len(ids)} player ID records.")
    except Exception as e:
        print(f"     [WARN] Player IDs failed: {e}")

    # ── 1o. Player biographical info ──────────────────────────────────────────
    print("  [1o] Player biographical info...")
    try:
        players = nfl.import_players()
        players.to_csv(RAW_DIR / "rosters" / "players_bio.csv", index=False)
        print(f"     Saved {len(players)} player bio records.")
    except Exception as e:
        print(f"     [WARN] Player bios failed: {e}")

    # ── 1p. Historical contracts (nflverse) ───────────────────────────────────
    print("  [1p] Historical contracts (nflverse)...")
    try:
        contracts = nfl.import_contracts()
        contracts.to_parquet(RAW_DIR / "contracts" / "nflverse_contracts.parquet", index=False)
        contracts.to_csv(RAW_DIR / "contracts" / "nflverse_contracts.csv", index=False)
        print(f"     Saved {len(contracts)} contract records.")
    except Exception as e:
        print(f"     [WARN] Contracts failed: {e}")

    # ── 1q. Draft pick trade values ───────────────────────────────────────────
    print("  [1q] Draft pick trade values...")
    try:
        dv = nfl.import_draft_values()
        dv.to_csv(RAW_DIR / "draft_picks" / "draft_pick_values.csv", index=False)
        print(f"     Saved {len(dv)} draft value records.")
    except Exception as e:
        print(f"     [WARN] Draft values failed: {e}")

    # ── 1r. Win totals (Vegas preseason projections 2000-2024) ────────────────
    # Useful as a pre-season team quality proxy in Table 2
    print("  [1r] Win totals (preseason Vegas lines)...")
    try:
        wt = nfl.import_win_totals(SEASON_YEARS)
        wt.to_csv(RAW_DIR / "schedules" / "win_totals.csv", index=False)
        print(f"     Saved {len(wt)} win total records.")
    except Exception as e:
        print(f"     [WARN] Win totals failed: {e}")

    # ── 1s. QBR (ESPN Total QBR, 2006-2024) ──────────────────────────────────
    print("  [1s] ESPN QBR (2006-2024)...")
    try:
        qbr_years = [y for y in SEASON_YEARS if y >= 2006]
        qbr = nfl.import_qbr(qbr_years)
        qbr.to_csv(RAW_DIR / "player_stats" / "espn_qbr_2006_2024.csv", index=False)
        print(f"     Saved {len(qbr)} QBR records.")
    except Exception as e:
        print(f"     [WARN] QBR failed: {e}")

    print("  [nflverse] Complete.")


# =============================================================================
# SECTION 2: Pro Football Reference (PFR) scraping
# Adds: career AV, college conference per player, team SRS/OSRS/DSRS,
# coaching records. Rate limit: 4-second sleep between requests.
# =============================================================================

def pfr_get(url, sleep=PFR_SLEEP):
    """GET a PFR page with polite rate limiting. Returns BeautifulSoup or None."""
    from bs4 import BeautifulSoup
    time.sleep(sleep)
    try:
        r = requests.get(url, headers=PFR_HEADERS, timeout=15)
        if r.status_code == 200:
            return BeautifulSoup(r.text, "lxml")
        elif r.status_code == 429:
            print(f"     [RATE LIMIT] Sleeping 60s then retrying {url}")
            time.sleep(60)
            r = requests.get(url, headers=PFR_HEADERS, timeout=15)
            return BeautifulSoup(r.text, "lxml") if r.status_code == 200 else None
        else:
            print(f"     [HTTP {r.status_code}] {url}")
            return None
    except Exception as e:
        print(f"     [ERROR] {url}: {e}")
        return None


def collect_pfr_draft():
    """
    Scrape PFR draft pages 2000-2020.
    Captures: player, position, college, team, round, pick,
    age at draft, career AV, first-year AV, games, starts.
    """
    print("\n── SECTION 2a: PFR Draft Pages ────────────────────────────")
    all_rows = []

    for year in tqdm(DRAFT_YEARS, desc="  PFR draft years"):
        url  = f"https://www.pro-football-reference.com/draft/{year}-nfl-draft.htm"
        soup = pfr_get(url)
        if soup is None:
            continue
        table = soup.find("table", {"id": "drafts"})
        if table is None:
            continue
        for row in table.find("tbody").find_all("tr"):
            if row.get("class") and "thead" in row.get("class"):
                continue
            cells = row.find_all(["td", "th"])
            if len(cells) < 10:
                continue
            try:
                all_rows.append({
                    "draft_year":  year,
                    "round":       cells[0].get_text(strip=True),
                    "pick":        cells[1].get_text(strip=True),
                    "team":        cells[2].get_text(strip=True),
                    "player_name": cells[3].get_text(strip=True),
                    "position":    cells[4].get_text(strip=True),
                    "age":         cells[5].get_text(strip=True),
                    "college":     cells[6].get_text(strip=True),
                    "career_av":   cells[7].get_text(strip=True),
                    "draft_av":    cells[8].get_text(strip=True),
                    "games":       cells[9].get_text(strip=True),
                    "pfr_href":    cells[3].find("a")["href"] if cells[3].find("a") else "",
                })
            except Exception:
                continue

    df = pd.DataFrame(all_rows)
    df.to_csv(RAW_DIR / "draft_picks" / "pfr_draft_2000_2020.csv", index=False)
    print(f"  Saved {len(df)} PFR draft rows.")
    return df


def collect_pfr_combine():
    """
    Scrape PFR combine pages 2000-2020.
    Adds college conference label not available in nflverse combine.
    """
    print("\n── SECTION 2b: PFR Combine Pages ──────────────────────────")
    all_rows = []

    for year in tqdm(DRAFT_YEARS, desc="  PFR combine years"):
        url  = f"https://www.pro-football-reference.com/draft/{year}-combine.htm"
        soup = pfr_get(url)
        if soup is None:
            continue
        table = soup.find("table", {"id": "combine"})
        if table is None:
            continue
        for row in table.find("tbody").find_all("tr"):
            if row.get("class") and "thead" in row.get("class"):
                continue
            cells = row.find_all(["td", "th"])
            if len(cells) < 12:
                continue
            try:
                all_rows.append({
                    "draft_year":    year,
                    "player_name":   cells[0].get_text(strip=True),
                    "position":      cells[1].get_text(strip=True),
                    "school":        cells[2].get_text(strip=True),
                    "college_conf":  cells[3].get_text(strip=True),
                    "height_in":     cells[4].get_text(strip=True),
                    "weight_lbs":    cells[5].get_text(strip=True),
                    "forty_yd":      cells[6].get_text(strip=True),
                    "vertical_in":   cells[7].get_text(strip=True),
                    "broad_jump_in": cells[8].get_text(strip=True),
                    "bench_reps":    cells[9].get_text(strip=True),
                    "three_cone":    cells[10].get_text(strip=True),
                    "shuttle":       cells[11].get_text(strip=True),
                    "pfr_href":      cells[0].find("a")["href"] if cells[0].find("a") else "",
                })
            except Exception:
                continue

    df = pd.DataFrame(all_rows)
    df.to_csv(RAW_DIR / "combine" / "pfr_combine_2000_2020.csv", index=False)
    print(f"  Saved {len(df)} PFR combine rows.")
    return df


def collect_pfr_team_records():
    """
    Scrape PFR team season records 2000-2024.
    Captures wins, losses, pts for/against, SRS, OSRS, DSRS.
    Used to build Table 2: Teams.
    """
    print("\n── SECTION 2c: PFR Team Season Records ────────────────────")
    all_rows = []

    for year in tqdm(SEASON_YEARS, desc="  PFR team seasons"):
        url  = f"https://www.pro-football-reference.com/years/{year}/"
        soup = pfr_get(url)
        if soup is None:
            continue
        for table_id in ["AFC", "NFC"]:
            table = soup.find("table", {"id": table_id})
            if table is None:
                continue
            for row in table.find("tbody").find_all("tr"):
                if row.get("class") and "thead" in row.get("class"):
                    continue
                cells = row.find_all(["td", "th"])
                if len(cells) < 8:
                    continue
                try:
                    all_rows.append({
                        "season":      year,
                        "conference":  table_id,
                        "team":        cells[0].get_text(strip=True),
                        "wins":        cells[1].get_text(strip=True),
                        "losses":      cells[2].get_text(strip=True),
                        "ties":        cells[3].get_text(strip=True),
                        "pts_for":     cells[5].get_text(strip=True),
                        "pts_against": cells[6].get_text(strip=True),
                        "srs":         cells[8].get_text(strip=True)  if len(cells) > 8  else "",
                        "osrs":        cells[9].get_text(strip=True)  if len(cells) > 9  else "",
                        "dsrs":        cells[10].get_text(strip=True) if len(cells) > 10 else "",
                    })
                except Exception:
                    continue

    df = pd.DataFrame(all_rows)
    df.to_csv(RAW_DIR / "schedules" / "pfr_team_records_2000_2024.csv", index=False)
    print(f"  Saved {len(df)} team-season records.")
    return df


def collect_pfr_coaches():
    """
    Scrape PFR coaching records page.
    Used as team stability covariate in Table 2.
    """
    print("\n── SECTION 2d: PFR Coaching Records ───────────────────────")
    url  = "https://www.pro-football-reference.com/coaches/"
    soup = pfr_get(url)
    all_rows = []

    if soup:
        table = soup.find("table", {"id": "coaches"})
        if table:
            for row in table.find("tbody").find_all("tr"):
                if row.get("class") and "thead" in row.get("class"):
                    continue
                cells = row.find_all(["td", "th"])
                if len(cells) < 6:
                    continue
                try:
                    all_rows.append({
                        "coach_name": cells[0].get_text(strip=True),
                        "from_year":  cells[1].get_text(strip=True),
                        "to_year":    cells[2].get_text(strip=True),
                        "games":      cells[3].get_text(strip=True),
                        "wins":       cells[4].get_text(strip=True),
                        "losses":     cells[5].get_text(strip=True),
                        "win_pct":    cells[6].get_text(strip=True) if len(cells) > 6 else "",
                        "pfr_href":   cells[0].find("a")["href"] if cells[0].find("a") else "",
                    })
                except Exception:
                    continue

    df = pd.DataFrame(all_rows)
    df.to_csv(RAW_DIR / "schedules" / "pfr_coaches.csv", index=False)
    print(f"  Saved {len(df)} coaching records.")
    return df


# =============================================================================
# SECTION 3: College Football Data API (CFBD)
# Free, no API key needed.
# =============================================================================

CFBD_BASE    = "https://api.collegefootballdata.com"
CFBD_HEADERS = {"User-Agent": "Mozilla/5.0", "accept": "application/json"}


def cfbd_get(endpoint, params=None):
    try:
        r = requests.get(
            f"{CFBD_BASE}{endpoint}",
            headers=CFBD_HEADERS, params=params, timeout=15
        )
        return r.json() if r.status_code == 200 else []
    except Exception as e:
        print(f"     [CFBD ERROR] {endpoint}: {e}")
        return []


def collect_cfbd_draft():
    print("\n── SECTION 3a: CFBD Draft Picks ────────────────────────────")
    all_picks = []
    cfbd_draft_years = [y for y in DRAFT_YEARS if y >= 2000]
    for year in tqdm(cfbd_draft_years, desc="  CFBD draft years"):
        picks = cfbd_get("/draft/picks", params={"year": year})
        for p in picks:
            p["draft_year"] = year
        all_picks.extend(picks)
        time.sleep(0.3)
    df = pd.DataFrame(all_picks)
    df.to_csv(RAW_DIR / "draft_picks" / "cfbd_draft_picks_2000_2020.csv", index=False)
    print(f"  Saved {len(df)} CFBD draft picks.")
    return df


def collect_cfbd_player_stats():
    print("\n── SECTION 3b: CFBD Player Season Stats ────────────────────")
    all_stats = []
    for year in tqdm(range(1997, 2021), desc="  CFBD player stats"):
        stats = cfbd_get("/stats/player/season", params={"year": year})
        for s in stats:
            s["stat_year"] = year
        all_stats.extend(stats)
        time.sleep(0.3)
    df = pd.DataFrame(all_stats)
    df.to_csv(RAW_DIR / "player_stats" / "cfbd_player_stats_1997_2020.csv", index=False)
    print(f"  Saved {len(df)} CFBD player stat records.")
    return df


def collect_cfbd_recruiting():
    print("\n── SECTION 3c: CFBD Recruiting Ratings ────────────────────")
    all_recruits = []
    for year in tqdm(range(1996, 2021), desc="  CFBD recruiting"):
        recruits = cfbd_get("/recruiting/players", params={"year": year})
        for r in recruits:
            r["recruit_year"] = year
        all_recruits.extend(recruits)
        time.sleep(0.3)
    df = pd.DataFrame(all_recruits)
    df.to_csv(RAW_DIR / "draft_picks" / "cfbd_recruiting_1996_2020.csv", index=False)
    print(f"  Saved {len(df)} recruiting records.")
    return df


def collect_cfbd_teams():
    print("\n── SECTION 3d: CFBD Team / Conference Info ─────────────────")
    teams = cfbd_get("/teams/fbs")
    pd.DataFrame(teams).to_csv(RAW_DIR / "draft_picks" / "cfbd_teams.csv", index=False)
    print(f"  Saved {len(teams)} college team records.")

    conf_records = []
    for year in tqdm(range(2000, 2021), desc="  CFBD conferences"):
        confs = cfbd_get("/conferences")
        for c in confs:
            c["year"] = year
        conf_records.extend(confs)
        time.sleep(0.2)
    conf_df = pd.DataFrame(conf_records).drop_duplicates()
    conf_df.to_csv(RAW_DIR / "draft_picks" / "cfbd_conferences.csv", index=False)
    print(f"  Saved {len(conf_df)} conference records.")


def collect_cfbd_sos():
    print("\n── SECTION 3e: CFBD SP+ Ratings (SOS proxy) ───────────────")
    all_sp = []
    for year in tqdm(range(1997, 2021), desc="  CFBD SP+ ratings"):
        sp = cfbd_get("/ratings/sp", params={"year": year})
        for s in sp:
            s["rating_year"] = year
        all_sp.extend(sp)
        time.sleep(0.3)
    df = pd.DataFrame(all_sp)
    df.to_csv(RAW_DIR / "draft_picks" / "cfbd_sp_ratings_1997_2020.csv", index=False)
    print(f"  Saved {len(df)} SP+ rating records.")
    return df


# =============================================================================
# SECTION 4: Over The Cap (OTC) -- Salary / Contract Data
# =============================================================================

OTC_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://overthecap.com/",
}


def collect_otc_contracts():
    print("\n── SECTION 4a: Over The Cap -- Contract Database ───────────")
    from bs4 import BeautifulSoup
    all_rows = []
    positions = [
        "quarterback", "running-back", "wide-receiver", "tight-end",
        "offensive-tackle", "offensive-guard", "center",
        "defensive-end", "defensive-tackle", "linebacker",
        "cornerback", "safety", "kicker", "punter", "long-snapper"
    ]
    for pos in tqdm(positions, desc="  OTC positions"):
        try:
            time.sleep(PFR_SLEEP)
            r = requests.get(
                f"https://overthecap.com/position/{pos}",
                headers=OTC_HEADERS, timeout=15
            )
            if r.status_code != 200:
                continue
            soup  = BeautifulSoup(r.text, "lxml")
            table = soup.find("table")
            if table is None:
                continue
            for row in table.find_all("tr")[1:]:
                cells = row.find_all("td")
                if len(cells) < 6:
                    continue
                all_rows.append({
                    "position":     pos,
                    "player_name":  cells[0].get_text(strip=True),
                    "team":         cells[1].get_text(strip=True),
                    "years":        cells[2].get_text(strip=True),
                    "total_value":  cells[3].get_text(strip=True),
                    "avg_per_year": cells[4].get_text(strip=True),
                    "guaranteed":   cells[5].get_text(strip=True),
                    "otc_href":     cells[0].find("a")["href"] if cells[0].find("a") else "",
                })
        except Exception as e:
            print(f"     [OTC ERROR] {pos}: {e}")

    df = pd.DataFrame(all_rows)
    df.to_csv(RAW_DIR / "contracts" / "otc_contracts.csv", index=False)
    print(f"  Saved {len(df)} OTC contract records.")
    return df


def collect_otc_cap_hits():
    print("\n── SECTION 4b: Over The Cap -- Annual Cap Hits ─────────────")
    from bs4 import BeautifulSoup
    all_rows = []
    for year in tqdm(SEASON_YEARS, desc="  OTC cap years"):
        try:
            time.sleep(PFR_SLEEP)
            r = requests.get(
                f"https://overthecap.com/salary-cap-space/{year}",
                headers=OTC_HEADERS, timeout=15
            )
            if r.status_code != 200:
                continue
            soup  = BeautifulSoup(r.text, "lxml")
            table = soup.find("table")
            if table is None:
                continue
            for row in table.find_all("tr")[1:]:
                cells = row.find_all("td")
                if len(cells) < 4:
                    continue
                all_rows.append({
                    "season":    year,
                    "team":      cells[0].get_text(strip=True),
                    "cap_space": cells[1].get_text(strip=True),
                    "cap_used":  cells[2].get_text(strip=True),
                    "dead_cap":  cells[3].get_text(strip=True),
                })
        except Exception as e:
            print(f"     [OTC cap ERROR] {year}: {e}")

    df = pd.DataFrame(all_rows)
    df.to_csv(RAW_DIR / "contracts" / "otc_cap_hits_by_team_season.csv", index=False)
    print(f"  Saved {len(df)} team-season cap records.")
    return df



# =============================================================================
# SECTION 5: Build processed relational tables
# Works from collected data -- no PFR dependency
# =============================================================================

def build_processed_tables():
    print("\n── SECTION 5: Building Processed Tables ────────────────────")

    # ── Table 1: Players ─────────────────────────────────────────────────────
    # Source: nflverse combine (primary) + CFBD draft picks (adds college info)
    print("  Building Table 1: Players...")
    try:
        combine = pd.read_csv(RAW_DIR / "combine" / "combine_2000_2020.csv")

        # CFBD draft picks has college, conference, position for each pick
        cfbd_path = RAW_DIR / "draft_picks" / "cfbd_draft_picks_2000_2020.csv"
        if cfbd_path.exists():
            cfbd = pd.read_csv(cfbd_path)
            print(f"     CFBD columns available: {list(cfbd.columns)}")
            # Keep only the columns we need for joining
            keep = [c for c in ["year", "overall", "name", "college",
                                 "collegeConference", "position",
                                 "collegeAthleteId", "collegeId",
                                 "nflTeam", "pick", "round"] if c in cfbd.columns]
            cfbd_slim = cfbd[keep].rename(columns={
                "year":              "draft_year",
                "overall":           "overall_pick",
                "name":              "cfbd_name",
                "college":           "college_name",
                "collegeConference": "college_conference",
                "collegeAthleteId":  "college_athlete_id",
                "collegeId":         "college_id",
                "nflTeam":           "nfl_team",
            })
            # Join on draft_year + overall_pick to combine on draft_ovr
            if "draft_ovr" in combine.columns and "overall_pick" in cfbd_slim.columns:
                players = combine.merge(
                    cfbd_slim,
                    left_on=["draft_year", "draft_ovr"],
                    right_on=["draft_year", "overall_pick"],
                    how="left"
                )
            else:
                players = combine.copy()
        else:
            players = combine.copy()

        players.to_csv(RAW_TABLES_DIR / "table_players.csv", index=False)
        print(f"     table_players.csv: {len(players)} rows, {len(players.columns)} cols")
    except Exception as e:
        print(f"     [WARN] table_players failed: {e}")

    # ── Table 2: Teams ────────────────────────────────────────────────────────
    # Source: computed from schedules (win-loss per team per season)
    # + coach names from away_coach/home_coach columns
    print("  Building Table 2: Teams...")
    try:
        sched = pd.read_csv(RAW_DIR / "schedules" / "schedules_2000_2024.csv")

        # Build one row per team per season from schedule data
        rows = []
        for season, grp in sched[sched["game_type"] == "REG"].groupby("season"):
            teams_in_season = set(grp["home_team"].tolist() + grp["away_team"].tolist())
            for team in teams_in_season:
                home = grp[grp["home_team"] == team]
                away = grp[grp["away_team"] == team]
                # Wins: home result > 0 means home won; away result < 0 means home won
                home_wins   = (home["result"] > 0).sum()
                home_losses = (home["result"] < 0).sum()
                home_ties   = (home["result"] == 0).sum()
                away_wins   = (away["result"] < 0).sum()
                away_losses = (away["result"] > 0).sum()
                away_ties   = (away["result"] == 0).sum()
                wins   = home_wins + away_wins
                losses = home_losses + away_losses
                ties   = home_ties + away_ties
                games  = wins + losses + ties
                pts_for     = home["home_score"].sum() + away["away_score"].sum()
                pts_against = home["away_score"].sum() + away["home_score"].sum()
                # Get most recent coach for this team this season
                coaches = pd.concat([
                    home[["home_coach"]].rename(columns={"home_coach": "coach"}),
                    away[["away_coach"]].rename(columns={"away_coach": "coach"})
                ])
                coach = coaches["coach"].mode()[0] if len(coaches) > 0 else ""
                rows.append({
                    "season":      season,
                    "team":        team,
                    "wins":        int(wins),
                    "losses":      int(losses),
                    "ties":        int(ties),
                    "games":       int(games),
                    "win_pct":     round(wins / games, 4) if games > 0 else 0,
                    "pts_for":     int(pts_for),
                    "pts_against": int(pts_against),
                    "pt_diff":     int(pts_for - pts_against),
                    "head_coach":  coach,
                })

        teams_df = pd.DataFrame(rows).sort_values(["season", "team"])
        teams_df.to_csv(RAW_TABLES_DIR / "table_teams.csv", index=False)
        print(f"     table_teams.csv: {len(teams_df)} rows, {len(teams_df.columns)} cols")
    except Exception as e:
        print(f"     [WARN] table_teams failed: {e}")

    # ── Table 3: Draft Events ─────────────────────────────────────────────────
    # Source: nflverse draft picks + CFBD draft picks (college info)
    print("  Building Table 3: Draft Events...")
    try:
        draft = pd.read_csv(RAW_DIR / "draft_picks" / "draft_picks_2000_2020.csv")
        print(f"     nflverse draft columns: {list(draft.columns)}")

        cfbd_path = RAW_DIR / "draft_picks" / "cfbd_draft_picks_2000_2020.csv"
        if cfbd_path.exists():
            cfbd = pd.read_csv(cfbd_path)
            # Rename CFBD columns to standard names
            rename_map = {}
            for old, new in [("year","draft_year"), ("overall","overall_pick"),
                              ("name","cfbd_player_name"), ("college","cfbd_college"),
                              ("collegeConference","college_conference"),
                              ("position","cfbd_position"), ("nflTeam","cfbd_nfl_team"),
                              ("collegeAthleteId","college_athlete_id")]:
                if old in cfbd.columns:
                    rename_map[old] = new
            cfbd = cfbd.rename(columns=rename_map)

            # Join on season + overall pick number
            # Exclude draft_year from join_cols to avoid duplicate column
            join_cols = [c for c in ["draft_year", "overall_pick", "cfbd_player_name",
                                      "cfbd_college", "college_conference",
                                      "college_athlete_id"] if c in cfbd.columns]
            if "overall_pick" in cfbd.columns and "pick" in draft.columns:
                draft_events = draft.merge(
                    cfbd[join_cols],
                    left_on=["season", "pick"],
                    right_on=["draft_year", "overall_pick"],
                    how="left"
                )
                # Drop redundant CFBD merge keys to avoid duplicate columns
                drop_cols = [c for c in ["draft_year", "overall_pick"] if c in draft_events.columns]
                draft_events = draft_events.drop(columns=drop_cols)
            else:
                draft_events = draft.copy()
        else:
            draft_events = draft.copy()

        draft_events.to_csv(RAW_TABLES_DIR / "table_draft_events.csv", index=False)
        print(f"     table_draft_events.csv: {len(draft_events)} rows, {len(draft_events.columns)} cols")
    except Exception as e:
        print(f"     [WARN] table_draft_events failed: {e}")

    # ── Table 4: Career Outcomes ──────────────────────────────────────────────
    # Source: nflverse seasonal player stats + player bios (has team by season)
    print("  Building Table 4: Career Outcomes...")
    try:
        stats = pd.read_csv(RAW_DIR / "player_stats" / "player_stats_seasonal.csv")
        bios  = pd.read_csv(RAW_DIR / "rosters" / "players_bio.csv")
        print(f"     Stats columns: {list(stats.columns[:8])}")
        print(f"     Bios columns:  {list(bios.columns[:8])}")

        # player_stats_seasonal already has player_id, season, recent_team
        # Add player bio info (position, college, birth_date, etc.)
        bio_cols = [c for c in ["gsis_id", "display_name", "position",
                                  "college_name", "birth_date", "height",
                                  "weight", "years_exp", "entry_year",
                                  "rookie_year", "draft_club", "draft_number",
                                  "status"] if c in bios.columns]
        if "gsis_id" in bios.columns and "player_id" in stats.columns:
            outcomes = stats.merge(
                bios[bio_cols],
                left_on="player_id",
                right_on="gsis_id",
                how="left"
            )
        else:
            outcomes = stats.copy()

        outcomes.to_csv(RAW_TABLES_DIR / "table_career_outcomes.csv", index=False)
        print(f"     table_career_outcomes.csv: {len(outcomes)} rows, {len(outcomes.columns)} cols")
    except Exception as e:
        print(f"     [WARN] table_career_outcomes failed: {e}")

    print("  Processed tables complete.")

# =============================================================================
# SECTION 6: Data manifest
# =============================================================================

def write_manifest():
    print("\n── SECTION 6: Writing Data Manifest ───────────────────────")
    manifest = {"raw": {}, "processed": {}}

    for category in RAW_DIR.iterdir():
        if category.is_dir():
            manifest["raw"][category.name] = {}
            for f in sorted(category.iterdir()):
                if f.suffix in [".csv", ".parquet"]:
                    try:
                        if f.suffix == ".csv":
                            df   = pd.read_csv(f, nrows=0)
                            rows = sum(1 for _ in open(f)) - 1
                        else:
                            df   = pd.read_parquet(f)
                            rows = len(df)
                        manifest["raw"][category.name][f.name] = {
                            "rows":    rows,
                            "cols":    len(df.columns),
                            "columns": list(df.columns),
                            "size_mb": round(f.stat().st_size / 1e6, 2),
                        }
                    except Exception as e:
                        manifest["raw"][category.name][f.name] = {"error": str(e)}

    for f in sorted(PROCESSED_DIR.iterdir()):
        if f.suffix == ".csv":
            try:
                df   = pd.read_csv(f, nrows=0)
                rows = sum(1 for _ in open(f)) - 1
                manifest["processed"][f.name] = {
                    "rows":    rows,
                    "cols":    len(df.columns),
                    "columns": list(df.columns),
                    "size_mb": round(f.stat().st_size / 1e6, 2),
                }
            except Exception as e:
                manifest["processed"][f.name] = {"error": str(e)}

    with open(OUTPUT_DIR / "manifest.json", "w") as fp:
        json.dump(manifest, fp, indent=2)
    print(f"  Manifest written to {OUTPUT_DIR / 'manifest.json'}")


# =============================================================================
# MAIN -- run phases one at a time, checking manifest after each
# =============================================================================

if __name__ == "__main__":

    # -- PHASE 1: extended year ranges (1985-2020 draft, 1999-2024 seasons)
    collect_nflverse()
    write_manifest()

    print("\n" + "=" * 60)
    print("Phase 1 complete (extended years).")
    print(f"Raw data saved under: {RAW_DIR.resolve()}")
    print("Run Phase 3 (CFBD) and Phase 5 (processed tables) next.")
    print("=" * 60)
