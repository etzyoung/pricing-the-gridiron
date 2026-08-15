# =============================================================================
# build_duration_table.R
# Build the player-level duration table from the collected raw tables.
# Ethan Young, UCF MSBA Capstone 2026
#
# This is a STAGE-1 BUILD step. It was factored out of NFLSurvivalAnalysis.R so
# that the duration table is produced ONCE, early, from the raw tables, and then
# read by everything that needs it: build_person_year.py (Python build) and the
# R survival, Cox, Nelson-Aalen, and college-stats scripts. Producing it inside
# the survival script (as before) created a circular ordering -- a stage-1 build
# step needed a file a stage-7 analysis step wrote.
#
# INPUT   (provided raw tables, produced by the collection step):
#   Data/Raw/tables/table_draft_events.csv
#   Data/Raw/tables/table_players.csv
#   Data/Raw/tables/table_teams.csv
# OUTPUT:
#   Data/Processed/duration_table.csv   -- one row per drafted player
# =============================================================================

library(dplyr)
library(readr)
library(tidyr)

dir.create("Data/Processed", showWarnings = FALSE, recursive = TRUE)

cat("=============================================================\n")
cat("Build duration table (one row per drafted player)\n")
cat("=============================================================\n\n")

# =============================================================================
# SECTION 1: Load data
# =============================================================================
cat("[1] Loading data...\n")

draft    <- read_csv("Data/Raw/tables/table_draft_events.csv",
                     show_col_types = FALSE)
players  <- read_csv("Data/Raw/tables/table_players.csv",
                     show_col_types = FALSE)
teams    <- read_csv("Data/Raw/tables/table_teams.csv",
                     show_col_types = FALSE)

cat(sprintf("    Draft events:    %d rows\n", nrow(draft)))
cat(sprintf("    Players:         %d rows\n", nrow(players)))
cat(sprintf("    Teams:           %d rows\n", nrow(teams)))

# =============================================================================
# SECTION 2: Position group mapping
# =============================================================================
cat("\n[2] Mapping position groups...\n")

pos_map <- c(
  "QB"  = "QB",
  "RB"  = "RB_FB",  "FB"  = "RB_FB",
  "WR"  = "WR_TE",  "TE"  = "WR_TE",
  "T"   = "OL",     "G"   = "OL",  "C"  = "OL",  "OL" = "OL",
  "DE"  = "DL",     "DT"  = "DL",  "NT" = "DL",  "DL" = "DL",
  "LB"  = "LB",     "OLB" = "LB",  "ILB"= "LB",
  "CB"  = "DB",     "S"   = "DB",  "DB" = "DB",
  "K"   = "ST",     "P"   = "ST",  "LS" = "ST"
)

pos_labels <- c(
  "QB"     = "Quarterback",
  "RB_FB"  = "Running Back",
  "WR_TE"  = "Wide Receiver / Tight End",
  "OL"     = "Offensive Line",
  "DL"     = "Defensive Line",
  "LB"     = "Linebacker",
  "DB"     = "Defensive Back",
  "ST"     = "Special Teams"
)

draft <- draft %>%
  mutate(
    pos_group = pos_map[position],
    pos_group = ifelse(is.na(pos_group), "Other", pos_group),
    pos_label = pos_labels[pos_group],
    pos_label = ifelse(is.na(pos_label), "Other", pos_label)
  )

cat("    Position group counts:\n")
print(table(draft$pos_group))

# =============================================================================
# SECTION 3: Conference consolidation
# =============================================================================
cat("\n[3] Consolidating conference labels...\n")

conf_map <- function(conf) {
  case_when(
    conf %in% c("SEC")                          ~ "SEC",
    conf %in% c("Big Ten")                      ~ "Big Ten",
    conf %in% c("ACC")                          ~ "ACC",
    conf %in% c("Big 12", "Big Eight",
                "Big 12 Conference")            ~ "Big 12",
    conf %in% c("Pac-10", "Pac-12",
                "Pac-12 Conference")            ~ "Pac-10/12",
    conf %in% c("Big East")                     ~ "Big East",
    is.na(conf)                                 ~ "Unknown",
    TRUE                                        ~ "Other/G5"
  )
}

draft <- draft %>%
  mutate(conf_group = conf_map(college_conference))

cat("    Conference group counts:\n")
print(table(draft$conf_group))

# =============================================================================
# SECTION 4: Draft round grouping
# =============================================================================
draft <- draft %>%
  mutate(
    round_group = case_when(
      round == 1             ~ "Round 1",
      round == 2             ~ "Round 2",
      round == 3             ~ "Round 3",
      round %in% c(4, 5)    ~ "Rounds 4-5",
      round %in% c(6, 7)    ~ "Rounds 6-7",
      TRUE                   ~ NA_character_
    )
  )

# =============================================================================
# SECTION 5: Drafting team quality covariate
# =============================================================================
cat("\n[4] Joining drafting team quality...\n")

team_quality <- teams %>%
  select(season, team, win_pct, pt_diff, head_coach) %>%
  rename(
    team_prior_season    = season,
    drafting_team        = team,
    team_prior_win_pct   = win_pct,
    team_prior_pt_diff   = pt_diff,
    team_prior_coach     = head_coach
  ) %>%
  mutate(draft_season = team_prior_season + 1)

draft <- draft %>%
  left_join(
    team_quality,
    by = c("season" = "draft_season", "team" = "drafting_team")
  )

cat(sprintf("    Team quality joined for %d / %d players\n",
            sum(!is.na(draft$team_prior_win_pct)), nrow(draft)))

# =============================================================================
# SECTION 6: Build the duration table
# =============================================================================
cat("\n[5] Building duration table...\n")

CURRENT_SEASON <- 2024   # right-censoring point

duration_table <- draft %>%
  mutate(
    entry_season = season,
    exit_season  = to,
    censored = case_when(
      is.na(to)         ~ FALSE,
      to >= CURRENT_SEASON ~ TRUE,
      TRUE              ~ FALSE
    ),
    career_seasons = case_when(
      is.na(to)             ~ 0,
      to >= CURRENT_SEASON  ~ as.numeric(CURRENT_SEASON - entry_season),
      TRUE                  ~ as.numeric(to - entry_season)
    ),
    event = ifelse(censored, 0L, 1L),
    career_seasons = pmax(career_seasons, 0)
  ) %>%
  select(
    gsis_id, pfr_player_id, pfr_player_name,
    entry_season, round, pick,
    team,
    exit_season, career_seasons, event, censored,
    position, pos_group, pos_label,
    college, college_conference, conf_group,
    w_av, dr_av, games, seasons_started,
    allpro, probowls, hof,
    preDraftGrade, preDraftRanking, preDraftPositionRanking,
    team_prior_win_pct, team_prior_pt_diff, team_prior_coach,
    round_group
  )

combine_cols <- players %>%
  filter(!is.na(pfr_id)) %>%
  select(season, pfr_id, player_name,
         forty, bench, vertical, broad_jump, cone, shuttle, ht, wt) %>%
  rename(combine_season = season) %>%
  group_by(pfr_id) %>%
  slice_min(order_by = abs(combine_season - combine_season[1]),
            n = 1, with_ties = FALSE) %>%
  ungroup()

duration_table <- duration_table %>%
  left_join(
    combine_cols %>% select(-combine_season),
    by = c("pfr_player_id" = "pfr_id")
  )

cat(sprintf("    Duration table: %d rows, %d columns\n",
            nrow(duration_table), ncol(duration_table)))
cat(sprintf("    Events (career ended):  %d\n", sum(duration_table$event == 1)))
cat(sprintf("    Censored (still active): %d\n", sum(duration_table$event == 0)))
cat(sprintf("    Null 'to' (never played): %d\n",
            sum(is.na(draft$to))))
cat("\n    Career length summary:\n")
print(summary(duration_table$career_seasons))

write_csv(duration_table, "Data/Processed/duration_table.csv")
cat("\n    Saved: Data/Processed/duration_table.csv\n")
