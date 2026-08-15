# =============================================================================
# NFLCollegeStats.R
# NFL Career Duration -- College Production Covariates + Model 2b
# 
#
# USAGE:
#   Rscript NFLCollegeStats.R
#
# OUTPUT:
#   Data/Processed/duration_table_college.csv
#   Figures/round_hr_comparison.pdf
#   Figures/cox_hazard_ratios_m2b.pdf
#   Data/Processed/cox_results_college.csv
# =============================================================================

library(survival)
library(survminer)
library(ggplot2)
library(dplyr)
library(readr)
library(tidyr)
library(scales)
library(broom)

dir.create("Figures", showWarnings = FALSE)

cat("=============================================================\n")
cat("NFL College Production Analysis + Model 2b\n")
cat("=============================================================\n\n")

# =============================================================================
# SECTION 1: Load data
# =============================================================================

cat("[1] Loading data...\n")

dt        <- read_csv("Data/Processed/duration_table.csv",
                      show_col_types = FALSE)
stats_raw <- read_csv("Data/Raw/player_stats/cfbd_player_stats_1997_2020.csv",
                      show_col_types = FALSE)
recruit   <- read_csv("Data/Raw/draft_picks/cfbd_recruiting_1996_2020.csv",
                      show_col_types = FALSE)
sp_plus   <- read_csv("Data/Raw/draft_picks/cfbd_sp_ratings_1997_2020.csv",
                      show_col_types = FALSE)

cat(sprintf("    Duration table:   %d rows\n", nrow(dt)))
cat(sprintf("    CFBD stats:       %d rows\n", nrow(stats_raw)))
cat(sprintf("    Recruiting:       %d rows\n", nrow(recruit)))
cat(sprintf("    SP+ ratings:      %d rows\n", nrow(sp_plus)))

# =============================================================================
# SECTION 2: Understand actual CFBD stat column structure
# =============================================================================
# From inspection the CFBD file has:
#   playerId, player, team, statType, stat, stat_year
# statType values: YDS, TD, ATT, CAR, REC, COMPLETIONS, SACKS, INT,
#                  SOLO, TFL, AVG, PCT, YPA, YPC, YPR, PD, etc.
# These are GENERIC -- YDS means yards for whatever that row's category is.
# The 'category' column (passing/rushing/receiving/defensive) disambiguates.

cat("\n[2] Inspecting CFBD stat structure...\n")
cat("    Categories:\n")
print(table(stats_raw$category))
cat("\n    Stat types by category (sample):\n")
cat("    passing:  ", paste(unique(stats_raw$statType[stats_raw$category=="passing"])[1:8], collapse=", "), "\n")
cat("    rushing:  ", paste(unique(stats_raw$statType[stats_raw$category=="rushing"])[1:8], collapse=", "), "\n")
cat("    receiving:", paste(unique(stats_raw$statType[stats_raw$category=="receiving"])[1:8], collapse=", "), "\n")
cat("    defensive:", paste(unique(stats_raw$statType[stats_raw$category=="defensive"])[1:8], collapse=", "), "\n")

# =============================================================================
# SECTION 3: Extract key stats by category
# =============================================================================
# Strategy: filter to each category separately, keep only the stats we need,
# then join them together. This avoids ambiguous YDS/TD column collisions.

cat("\n[3] Extracting stats by category...\n")

# Helper: extract one stat from one category for all players
get_stat <- function(df, cat_name, stat_name, new_col) {
  df %>%
    filter(category == cat_name, statType == stat_name) %>%
    select(playerId, stat_year, team, val = stat) %>%
    mutate(val = as.numeric(val)) %>%
    rename(!!new_col := val)
}

# -- Passing --
pass_yds  <- get_stat(stats_raw, "passing",  "YDS",         "pass_yds")
pass_td   <- get_stat(stats_raw, "passing",  "TD",          "pass_td")
pass_att  <- get_stat(stats_raw, "passing",  "ATT",         "pass_att")
pass_cmp  <- get_stat(stats_raw, "passing",  "COMPLETIONS", "pass_cmp")

# -- Rushing --
rush_yds  <- get_stat(stats_raw, "rushing",  "YDS",  "rush_yds")
rush_td   <- get_stat(stats_raw, "rushing",  "TD",   "rush_td")
rush_att  <- get_stat(stats_raw, "rushing",  "CAR",  "rush_att")

# -- Receiving --
rec_yds   <- get_stat(stats_raw, "receiving","YDS",  "rec_yds")
rec_td    <- get_stat(stats_raw, "receiving","TD",   "rec_td")
rec_rec   <- get_stat(stats_raw, "receiving","REC",  "rec")

# -- Defensive --
def_sacks <- get_stat(stats_raw, "defensive","SACKS","def_sacks")
def_int   <- get_stat(stats_raw, "defensive","INT",  "def_int")
def_tfl   <- get_stat(stats_raw, "defensive","TFL",  "def_tfl")
def_solo  <- get_stat(stats_raw, "defensive","SOLO", "def_solo")

# Merge all into one player-season table
# Start from all unique player-year-team combinations
base <- stats_raw %>%
  select(playerId, stat_year, team) %>%
  distinct() %>%
  mutate(playerId  = as.numeric(playerId),
         stat_year = as.numeric(stat_year))

join_stat <- function(base_df, stat_df, col_name) {
  stat_df <- stat_df %>%
    mutate(playerId  = as.numeric(playerId),
           stat_year = as.numeric(stat_year))
  base_df %>%
    left_join(stat_df, by = c("playerId","stat_year","team")) %>%
    mutate(!!col_name := replace_na(.data[[col_name]], 0))
}

stats_wide <- base
for (df_list in list(
  list(pass_yds, "pass_yds"), list(pass_td, "pass_td"),
  list(pass_att, "pass_att"), list(pass_cmp, "pass_cmp"),
  list(rush_yds, "rush_yds"), list(rush_td, "rush_td"),
  list(rush_att, "rush_att"), list(rec_yds, "rec_yds"),
  list(rec_td,   "rec_td"),   list(rec_rec, "rec"),
  list(def_sacks,"def_sacks"),list(def_int, "def_int"),
  list(def_tfl,  "def_tfl"),  list(def_solo,"def_solo")
)) {
  stats_wide <- join_stat(stats_wide, df_list[[1]], df_list[[2]])
}

cat(sprintf("    Stats wide: %d player-seasons\n", nrow(stats_wide)))
cat(sprintf("    Passing yards > 0: %d\n", sum(stats_wide$pass_yds > 0)))
cat(sprintf("    Rushing yards > 0: %d\n", sum(stats_wide$rush_yds > 0)))
cat(sprintf("    Receiving yards > 0: %d\n", sum(stats_wide$rec_yds > 0)))
cat(sprintf("    Sacks > 0: %d\n", sum(stats_wide$def_sacks > 0)))

# =============================================================================
# SECTION 4: Join SP+ competition ratings
# =============================================================================

cat("\n[4] Joining SP+ competition strength...\n")

sp_clean <- sp_plus %>%
  select(year, team, rating) %>%
  rename(sp_year = year, sp_team = team, sp_rating = rating) %>%
  mutate(sp_year   = as.numeric(sp_year),
         sp_rating = as.numeric(sp_rating)) %>%
  filter(!is.na(sp_rating))

mean_sp <- mean(sp_clean$sp_rating, na.rm = TRUE)
cat(sprintf("    Mean SP+ rating: %.1f\n", mean_sp))

stats_wide <- stats_wide %>%
  left_join(sp_clean, by = c("team" = "sp_team", "stat_year" = "sp_year")) %>%
  mutate(sp_rating = ifelse(is.na(sp_rating), mean_sp, sp_rating),
         sp_weight = sp_rating / mean_sp)

cat(sprintf("    SP+ matched: %d / %d\n",
            sum(stats_wide$sp_rating != mean_sp), nrow(stats_wide)))

# =============================================================================
# SECTION 5: Aggregate to player-level (last 2 college seasons before draft)
# =============================================================================

cat("\n[5] Aggregating to player level (last 2 seasons before draft)...\n")

# college_athlete_id was not carried into duration_table.csv
# Load it directly from table_draft_events which has it
draft_events <- read_csv("Data/Raw/tables/table_draft_events.csv",
                         show_col_types = FALSE)

player_draftyear <- draft_events %>%
  select(college_athlete_id, season) %>%
  rename(entry_season = season) %>%
  filter(!is.na(college_athlete_id)) %>%
  mutate(college_athlete_id = as.numeric(college_athlete_id)) %>%
  distinct()

# Also build a lookup: college_athlete_id -> entry_season for the final join
athlete_id_lookup <- draft_events %>%
  select(college_athlete_id, season) %>%
  rename(entry_season = season) %>%
  filter(!is.na(college_athlete_id)) %>%
  mutate(college_athlete_id = as.numeric(college_athlete_id)) %>%
  distinct()

stats_joined <- stats_wide %>%
  inner_join(player_draftyear,
             by = c("playerId" = "college_athlete_id")) %>%
  filter(stat_year >= entry_season - 4,
         stat_year <  entry_season)

cat(sprintf("    Player-seasons in window: %d\n", nrow(stats_joined)))
cat(sprintf("    Unique players matched:   %d\n",
            n_distinct(stats_joined$playerId)))

# Keep last 2 seasons per player
stats_last2 <- stats_joined %>%
  group_by(playerId, entry_season) %>%
  arrange(desc(stat_year)) %>%
  slice_head(n = 2) %>%
  ungroup()

# Aggregate
college_agg <- stats_last2 %>%
  group_by(playerId, entry_season) %>%
  summarise(
    n_seasons      = n(),
    avg_sp_rating  = mean(sp_rating, na.rm = TRUE),
    sp_weight      = mean(sp_weight, na.rm = TRUE),
    
    # Raw totals
    pass_yds  = sum(pass_yds,  na.rm = TRUE),
    pass_td   = sum(pass_td,   na.rm = TRUE),
    pass_att  = sum(pass_att,  na.rm = TRUE),
    rush_yds  = sum(rush_yds,  na.rm = TRUE),
    rush_td   = sum(rush_td,   na.rm = TRUE),
    rush_att  = sum(rush_att,  na.rm = TRUE),
    rec_yds   = sum(rec_yds,   na.rm = TRUE),
    rec_td    = sum(rec_td,    na.rm = TRUE),
    rec       = sum(rec,       na.rm = TRUE),
    def_sacks = sum(def_sacks, na.rm = TRUE),
    def_int   = sum(def_int,   na.rm = TRUE),
    def_tfl   = sum(def_tfl,   na.rm = TRUE),
    def_solo  = sum(def_solo,  na.rm = TRUE),
    
    .groups = "drop"
  ) %>%
  mutate(
    # Efficiency rates (avoid divide-by-zero)
    pass_yds_per_att = ifelse(pass_att > 5,  pass_yds / pass_att, NA),
    rush_yds_per_att = ifelse(rush_att > 10, rush_yds / rush_att, NA),
    rec_yds_per_rec  = ifelse(rec      > 5,  rec_yds  / rec,      NA),
    
    # Total offensive production
    total_off_yds = pass_yds + rush_yds + rec_yds,
    total_off_td  = pass_td  + rush_td  + rec_td,
    
    # Total defensive production
    total_def_prod = def_sacks * 3 + def_int * 2 + def_tfl * 1.5 + def_solo * 0.5,
    
    # Competition-adjusted versions (multiply by SP+ weight)
    adj_off_yds    = total_off_yds * sp_weight,
    adj_off_td     = total_off_td  * sp_weight,
    adj_def_prod   = total_def_prod * sp_weight,
    
    # Universal production: max of offensive or defensive
    # This lets us use one metric across all positions
    adj_production = pmax(adj_off_yds / 100, adj_def_prod)
  )

cat(sprintf("\n    College aggregation: %d players\n", nrow(college_agg)))
cat(sprintf("    Pass yds/att (QBs):  mean=%.1f  n=%d\n",
            mean(college_agg$pass_yds_per_att, na.rm=TRUE),
            sum(!is.na(college_agg$pass_yds_per_att))))
cat(sprintf("    Rush yds/att (RBs):  mean=%.1f  n=%d\n",
            mean(college_agg$rush_yds_per_att, na.rm=TRUE),
            sum(!is.na(college_agg$rush_yds_per_att))))
cat(sprintf("    Rec yds/rec (WR/TE): mean=%.1f  n=%d\n",
            mean(college_agg$rec_yds_per_rec, na.rm=TRUE),
            sum(!is.na(college_agg$rec_yds_per_rec))))

# =============================================================================
# SECTION 6: Join recruiting ratings
# =============================================================================

cat("\n[6] Joining recruiting ratings...\n")

recruit_clean <- recruit %>%
  rename(rec_id     = athleteId,
         rec_rating = rating,
         rec_stars  = stars,
         rec_year   = recruit_year) %>%
  mutate(rec_id     = as.numeric(rec_id),
         rec_rating = as.numeric(rec_rating),
         rec_stars  = as.numeric(rec_stars)) %>%
  filter(!is.na(rec_id), !is.na(rec_rating)) %>%
  group_by(rec_id) %>%
  slice_max(order_by = rec_rating, n = 1, with_ties = FALSE) %>%
  ungroup() %>%
  select(rec_id, rec_rating, rec_stars)

college_agg <- college_agg %>%
  left_join(recruit_clean, by = c("playerId" = "rec_id"))

cat(sprintf("    Recruiting matched: %d / %d\n",
            sum(!is.na(college_agg$rec_rating)), nrow(college_agg)))

# =============================================================================
# SECTION 7: Join to duration table
# =============================================================================

cat("\n[7] Joining to duration table...\n")

# college_athlete_id not in duration_table -- add it from draft_events
# Join on entry_season + pfr_player_id (the reliable shared key)
id_bridge <- draft_events %>%
  select(pfr_player_id, season, college_athlete_id) %>%
  rename(entry_season = season) %>%
  filter(!is.na(college_athlete_id)) %>%
  mutate(college_athlete_id = as.numeric(college_athlete_id)) %>%
  distinct(pfr_player_id, entry_season, .keep_all = TRUE)

dt_with_id <- dt %>%
  left_join(id_bridge, by = c("pfr_player_id", "entry_season"))

cat(sprintf("    college_athlete_id added for %d / %d players\n",
            sum(!is.na(dt_with_id$college_athlete_id)), nrow(dt_with_id)))

dt_college <- dt_with_id %>%
  mutate(college_athlete_id = as.numeric(college_athlete_id)) %>%
  left_join(
    college_agg %>% select(
      playerId, entry_season,
      n_seasons, avg_sp_rating, sp_weight,
      pass_yds_per_att, rush_yds_per_att, rec_yds_per_rec,
      adj_off_yds, adj_off_td, adj_def_prod, adj_production,
      total_off_yds, total_off_td, total_def_prod,
      def_sacks, def_int, def_tfl,
      rec_rating, rec_stars
    ),
    by = c("college_athlete_id" = "playerId",
           "entry_season"       = "entry_season")
  )

cat(sprintf("    College stats joined: %d / %d (%.0f%%)\n",
            sum(!is.na(dt_college$avg_sp_rating)), nrow(dt_college),
            mean(!is.na(dt_college$avg_sp_rating)) * 100))
cat(sprintf("    Recruiting joined:    %d / %d (%.0f%%)\n",
            sum(!is.na(dt_college$rec_rating)), nrow(dt_college),
            mean(!is.na(dt_college$rec_rating)) * 100))

# Standardize covariates
dt_college <- dt_college %>%
  mutate(
    # Existing combine vars
    ht_numeric  = suppressWarnings(as.numeric(ht)),
    ht_inches   = case_when(
      !is.na(ht_numeric)           ~ ht_numeric,
      grepl("-", ht, fixed = TRUE) ~ {
        parts <- strsplit(ht, "-")
        sapply(parts, function(x) as.numeric(x[1])*12 + as.numeric(x[2]))
      },
      TRUE ~ NA_real_
    ),
    forty_std        = as.numeric(scale(forty)),
    wt_std           = as.numeric(scale(wt)),
    bench_std        = as.numeric(scale(bench)),
    ht_std           = as.numeric(scale(ht_inches)),
    team_winpct_std  = as.numeric(scale(team_prior_win_pct)),
    
    # College covariates -- standardize only if enough non-NA values
    sp_rating_std    = as.numeric(scale(avg_sp_rating)),
    adj_prod_std     = as.numeric(scale(adj_production)),
    adj_off_yds_std  = as.numeric(scale(adj_off_yds)),
    adj_def_prod_std = as.numeric(scale(adj_def_prod)),
    rec_rating_std   = as.numeric(scale(rec_rating)),
    
    # Factor levels
    pos_group   = factor(pos_group,
                         levels = c("OL","QB","RB_FB","WR_TE","DL","LB","DB","ST")),
    conf_group  = factor(conf_group,
                         levels = c("Other/G5","SEC","Big Ten","ACC",
                                    "Big 12","Pac-10/12","Big East","Unknown")),
    round_group = factor(round_group,
                         levels = c("Round 1","Round 2","Round 3","Rounds 4-5","Rounds 6-7"))
  )

write_csv(dt_college, "Data/Processed/duration_table_college.csv")
cat(sprintf("\n    Saved duration_table_college.csv (%d rows, %d cols)\n",
            nrow(dt_college), ncol(dt_college)))

# =============================================================================
# SECTION 8: Model 2b -- Core + Combine + College
# =============================================================================

cat("\n[8] Estimating Model 2b: Core + Combine + College...\n")

# Sample: needs combine AND college stats AND team quality
dt_m2b <- dt_college %>%
  filter(!is.na(forty), !is.na(wt), !is.na(ht_inches), !is.na(bench),
         !is.na(avg_sp_rating), !is.na(team_prior_win_pct),
         !is.na(adj_prod_std))

cat(sprintf("    Model 2b sample: %d players\n", nrow(dt_m2b)))

if (nrow(dt_m2b) < 100) {
  cat("    WARNING: very small sample. Check coverage above.\n")
}

m2b <- coxph(
  Surv(career_seasons, event) ~
    round_group + pos_group + conf_group +
    team_winpct_std +
    forty_std + wt_std + bench_std + ht_std +
    sp_rating_std + adj_prod_std + rec_rating_std,
  data = dt_m2b, ties = "efron"
)

cat("\n    Model 2b summary:\n")
print(summary(m2b))

# =============================================================================
# SECTION 9: Model 2b -- College only (no combine requirement)
# =============================================================================
# This uses a larger sample by dropping the combine requirement.
# Useful since college stats cover 36% of players but combine only 55%.

cat("\n[9] Model 2c: Core + College only (no combine required)...\n")

dt_m2c <- dt_college %>%
  filter(!is.na(avg_sp_rating), !is.na(team_prior_win_pct),
         !is.na(adj_prod_std))

cat(sprintf("    Model 2c sample: %d players\n", nrow(dt_m2c)))

m2c <- coxph(
  Surv(career_seasons, event) ~
    round_group + pos_group + conf_group +
    team_winpct_std + sp_rating_std + adj_prod_std + rec_rating_std,
  data = dt_m2c, ties = "efron"
)

cat("\n    Model 2c (college only, no combine) round HRs:\n")
broom::tidy(m2c, exponentiate=TRUE, conf.int=TRUE) %>%
  filter(grepl("round_group", term)) %>%
  mutate(across(c(estimate,conf.low,conf.high), ~round(.,3)),
         p.value = round(p.value,4)) %>%
  print()

# =============================================================================
# SECTION 10: Three-model round HR comparison
# =============================================================================

cat("\n[10] Building M1 vs M2 vs M2b vs M2c comparison...\n")

# Refit M1 and M2 on same base sample as M2b for fair comparison
dt_base <- dt_college %>% filter(!is.na(team_prior_win_pct))
dt_comb <- dt_college %>%
  filter(!is.na(forty), !is.na(wt), !is.na(ht_inches),
         !is.na(bench), !is.na(team_prior_win_pct))

m1_r <- coxph(Surv(career_seasons, event) ~
                round_group + pos_group + conf_group + team_winpct_std,
              data = dt_base, ties = "efron")

m2_r <- coxph(Surv(career_seasons, event) ~
                round_group + pos_group + conf_group + team_winpct_std +
                forty_std + wt_std + bench_std + ht_std,
              data = dt_comb, ties = "efron")

extract_rounds <- function(model, label, n) {
  broom::tidy(model, exponentiate=TRUE, conf.int=TRUE) %>%
    filter(grepl("round_group", term)) %>%
    mutate(model = sprintf("%s (n=%d)", label, n),
           round = gsub("round_group","",term),
           HR    = round(estimate, 3),
           lower = round(conf.low, 3),
           upper = round(conf.high, 3),
           p     = round(p.value, 4)) %>%
    select(model, round, HR, lower, upper, p)
}

comparison <- bind_rows(
  extract_rounds(m1_r, "M1: Core only",        nrow(dt_base)),
  extract_rounds(m2_r, "M2: + Combine",         nrow(dt_comb)),
  extract_rounds(m2c,  "M2c: + College",         nrow(dt_m2c)),
  extract_rounds(m2b,  "M2b: + Combine+College", nrow(dt_m2b))
)

cat("\n    === ROUND HR COMPARISON ACROSS MODELS ===\n\n")
print(comparison, n = Inf)

# =============================================================================
# SECTION 11: Visualization
# =============================================================================

cat("\n[11] Saving plots...\n")

comp_plot <- comparison %>%
  mutate(
    round = factor(round,
                   levels = c("Round 2","Round 3","Rounds 4-5","Rounds 6-7")),
    model = factor(model, levels = unique(model))
  )

p_compare <- ggplot(comp_plot,
                    aes(x = HR, y = round, color = model, shape = model)) +
  geom_vline(xintercept = 1, linetype = "dashed",
             color = "gray50", linewidth = 0.5) +
  geom_point(size = 3.5,
             position = position_dodge(width = 0.6)) +
  geom_errorbarh(
    aes(xmin = lower, xmax = upper),
    height = 0.25, linewidth = 0.7,
    position = position_dodge(width = 0.6)
  ) +
  scale_x_log10(breaks = c(1, 1.5, 2, 3, 4, 5),
                labels = c("1.0","1.5","2.0","3.0","4.0","5.0")) +
  scale_color_manual(values = c(
    "#2166ac","#d73027","#4dac26","#7b3294"
  )) +
  scale_shape_manual(values = c(16, 17, 15, 18)) +
  labs(
    title    = "Round Hazard Ratios Across Specifications",
    subtitle = paste0(
      "Does adding observable pre-draft information explain the round gradient?\n",
      "If HRs persist, draft round contains information beyond measurables."
    ),
    x = "Hazard Ratio (log scale) -- HR > 1 = exits faster than Round 1",
    y = "Draft Round Group",
    color = "Model", shape = "Model"
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom",
        plot.title = element_text(face="bold", size=12),
        plot.subtitle = element_text(size=9, color="gray40"),
        panel.grid.minor = element_blank())

ggsave("Figures/round_hr_comparison.pdf", p_compare, width=11, height=6)
cat("    Saved: Figures/round_hr_comparison.pdf\n")

# Model 2b forest plot
m2b_coef <- broom::tidy(m2b, exponentiate=TRUE, conf.int=TRUE) %>%
  filter(!is.na(estimate)) %>%
  mutate(
    term_clean = term %>%
      gsub("round_group",  "Round: ",        .) %>%
      gsub("pos_group",    "Position: ",     .) %>%
      gsub("conf_group",   "Conference: ",   .) %>%
      gsub("sp_rating_std","Competition SP+",.) %>%
      gsub("adj_prod_std", "Adj. Production",.) %>%
      gsub("rec_rating_std","Recruiting",    .) %>%
      gsub("forty_std",    "40-Yard Dash",   .) %>%
      gsub("wt_std",       "Weight",         .) %>%
      gsub("bench_std",    "Bench Press",    .) %>%
      gsub("ht_std",       "Height",         .) %>%
      gsub("team_winpct_std","Team Win %",   .),
    category = case_when(
      grepl("Round",       term_clean) ~ "Draft Round",
      grepl("Position",    term_clean) ~ "Position",
      grepl("Conference",  term_clean) ~ "Conference",
      grepl("40-Yard|Weight|Bench|Height", term_clean) ~ "Combine",
      grepl("SP\\+|Production|Recruiting", term_clean) ~ "College",
      TRUE ~ "Team Quality"
    )
  )

p_m2b <- ggplot(m2b_coef,
                aes(x=estimate, y=reorder(term_clean,-estimate),
                    color=category)) +
  geom_vline(xintercept=1, linetype="dashed",
             color="gray50", linewidth=0.5) +
  geom_point(size=2.5) +
  geom_errorbarh(aes(xmin=conf.low, xmax=conf.high),
                 height=0.25, linewidth=0.6) +
  scale_x_log10() +
  scale_color_manual(values=c(
    "Draft Round"="red3","Position"="#2166ac",
    "Conference"="#4dac26","Combine"="#d01c8b",
    "College"="#e6a817","Team Quality"="#7b3294"
  )) +
  labs(title=sprintf("Model 2b: Combine + College (n=%d)", nrow(dt_m2b)),
       subtitle="HR > 1 = higher exit hazard relative to baseline",
       x="Hazard Ratio (log scale)", y=NULL, color="Group") +
  theme_minimal(base_size=9.5) +
  theme(legend.position="bottom",
        panel.grid.minor=element_blank(),
        plot.title=element_text(face="bold"))

ggsave("Figures/cox_hazard_ratios_m2b.pdf", p_m2b, width=10, height=9)
cat("    Saved: Figures/cox_hazard_ratios_m2b.pdf\n")

# =============================================================================
# SECTION 12: Save results
# =============================================================================

write_csv(comparison, "Data/Processed/cox_results_college.csv")
cat("    Saved: Data/Processed/cox_results_college.csv\n")

cat("\n=============================================================\n")
cat("COMPLETE\n\n")
cat(sprintf("  M1  (core):              %d players, concordance=%.3f\n",
            nrow(dt_base), summary(m1_r)$concordance[1]))
cat(sprintf("  M2  (+combine):          %d players, concordance=%.3f\n",
            nrow(dt_comb), summary(m2_r)$concordance[1]))
cat(sprintf("  M2c (+college):          %d players, concordance=%.3f\n",
            nrow(dt_m2c), summary(m2c)$concordance[1]))
cat(sprintf("  M2b (+combine+college):  %d players, concordance=%.3f\n",
            nrow(dt_m2b), summary(m2b)$concordance[1]))
cat("\nFiles saved:\n")
cat("  Data/Processed/duration_table_college.csv\n")
cat("  Data/Processed/cox_results_college.csv\n")
cat("  Figures/round_hr_comparison.pdf\n")
cat("  Figures/cox_hazard_ratios_m2b.pdf\n")
cat("=============================================================\n")