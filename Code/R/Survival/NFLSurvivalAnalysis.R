# =============================================================================
# nfl_survival_analysis.R
# NFL Career Duration Analysis -- Duration Table + Kaplan-Meier Curves
#
# USAGE:
#   Rscript nfl_survival_analysis.R
#   Or open in RStudio and run sections interactively.
#
# OUTPUT:
#   Data/Processed/duration_table.csv   -- one row per drafted player
#   Figures/km_by_round.pdf
#   Figures/km_by_position.pdf
#   Figures/km_by_conference.pdf
#   Figures/km_overall.pdf
#   Figures/km_by_round_position.pdf
# =============================================================================

library(survival)
library(survminer)
library(ggplot2)
library(dplyr)
library(readr)
library(tidyr)
library(scales)

# ── Working directory: must be run from CAPSTONE folder ──────────────────────
# setwd("~/Desktop/CAPSTONE")  # uncomment if needed

# ── Output directory for figures ─────────────────────────────────────────────
dir.create("Figures", showWarnings = FALSE)
dir.create("Data/Processed", showWarnings = FALSE, recursive = TRUE)

cat("=============================================================\n")
cat("NFL Career Duration Analysis\n")
cat("=============================================================\n\n")

# =============================================================================
# SECTION 1: Load data
# =============================================================================

cat("[1] Loading the duration table (built in stage 1)...\n")

duration_table <- read_csv("Data/Processed/duration_table.csv",
                           show_col_types = FALSE)
cat(sprintf("    Duration table: %d rows, %d columns\n",
            nrow(duration_table), ncol(duration_table)))

# =============================================================================
# SECTION 7: Kaplan-Meier survival curves
# =============================================================================
# S(t) = product over tau <= t of (1 - d_tau / n_tau)
# where d_tau = exits at time tau, n_tau = at-risk count at tau.
#
# The survfit() function in R implements this exactly.
# Right-censored observations contribute to n_tau but not d_tau
# at their censoring time.

cat("\n[6] Estimating Kaplan-Meier survival curves...\n")

# Helper: clean ggsurvplot theme in Paarsch's style (minimal, no clutter)
km_theme <- theme_minimal(base_size = 11) +
  theme(
    legend.position   = "bottom",
    legend.title      = element_text(size = 9),
    plot.title        = element_text(size = 13, face = "bold"),
    plot.subtitle     = element_text(size = 9, color = "gray40"),
    axis.title        = element_text(size = 10),
    panel.grid.minor  = element_blank()
  )

# ── 7a. Overall survival curve ────────────────────────────────────────────────
cat("    [7a] Overall KM curve...\n")

surv_obj <- Surv(time  = duration_table$career_seasons,
                 event = duration_table$event)

fit_overall <- survfit(surv_obj ~ 1, data = duration_table)

cat(sprintf("    Median career length: %.1f seasons\n",
            summary(fit_overall)$table["median"]))

p_overall <- ggsurvplot(
  fit_overall,
  data          = duration_table,
  conf.int      = TRUE,
  risk.table    = TRUE,
  risk.table.height = 0.25,
  xlab          = "Seasons Since Draft",
  ylab          = "Probability of Remaining in League",
  title         = "NFL Career Survival: All Drafted Players (2000-2020)",
  subtitle      = "Kaplan-Meier product-limit estimator with 95% confidence band\nRight-censored at 2024 season",
  legend        = "none",
  palette       = "#2166ac",
  ggtheme       = km_theme,
  surv.median.line = "hv"
)

pdf("Figures/km_overall.pdf", width = 9, height = 6)
print(p_overall)
dev.off()
cat("    Saved: Figures/km_overall.pdf\n")

# ── 7b. Survival by draft round group ─────────────────────────────────────────
cat("    [7b] KM by draft round...\n")

dt_round <- duration_table %>%
  filter(!is.na(round_group))

surv_round <- Surv(time  = dt_round$career_seasons,
                   event = dt_round$event)

fit_round <- survfit(surv_round ~ round_group, data = dt_round)

round_palette <- c(
  "Round 1"   = "#053061",
  "Round 2"   = "#2166ac",
  "Round 3"   = "#4393c3",
  "Rounds 4-5"= "#92c5de",
  "Rounds 6-7"= "#d1e5f0"
)

p_round <- ggsurvplot(
  fit_round,
  data            = dt_round,
  conf.int        = FALSE,
  risk.table      = TRUE,
  risk.table.height = 0.30,
  xlab            = "Seasons Since Draft",
  ylab            = "Probability of Remaining in League",
  title           = "NFL Career Survival by Draft Round (2000-2020)",
  subtitle        = "Higher rounds drafted = shorter expected career\nRight-censored at 2024 season",
  legend.title    = "Draft Round",
  legend.labs     = names(round_palette),
  palette         = unname(round_palette),
  ggtheme         = km_theme,
  surv.median.line = "hv",
  pval            = TRUE,
  pval.method     = TRUE
)

pdf("Figures/km_by_round.pdf", width = 10, height = 7)
print(p_round)
dev.off()
cat("    Saved: Figures/km_by_round.pdf\n")

# Print median survival by round
cat("\n    Median career length by round:\n")
round_medians <- surv_median(fit_round)
print(round_medians)

# ── 7c. Survival by position group ───────────────────────────────────────────
cat("\n    [7c] KM by position group...\n")

dt_pos <- duration_table %>%
  filter(pos_group %in% c("QB","RB_FB","WR_TE","OL","DL","LB","DB")) %>%
  mutate(pos_group = factor(pos_group,
                            levels = c("QB","RB_FB","WR_TE","OL","DL","LB","DB")))

surv_pos <- Surv(time  = dt_pos$career_seasons,
                 event = dt_pos$event)

fit_pos <- survfit(surv_pos ~ pos_group, data = dt_pos)

pos_palette <- c(
  "QB"    = "#a50026",
  "RB_FB" = "#d73027",
  "WR_TE" = "#f46d43",
  "OL"    = "#fdae61",
  "DL"    = "#74add1",
  "LB"    = "#4575b4",
  "DB"    = "#313695"
)

p_pos <- ggsurvplot(
  fit_pos,
  data              = dt_pos,
  conf.int          = FALSE,
  risk.table        = TRUE,
  risk.table.height = 0.35,
  xlab              = "Seasons Since Draft",
  ylab              = "Probability of Remaining in League",
  title             = "NFL Career Survival by Position Group (2000-2020)",
  subtitle          = "Kaplan-Meier product-limit estimator\nRight-censored at 2024 season",
  legend.title      = "Position",
  legend.labs       = c("QB","RB/FB","WR/TE","OL","DL","LB","DB"),
  palette           = unname(pos_palette),
  ggtheme           = km_theme,
  pval              = TRUE,
  pval.method       = TRUE
)

pdf("Figures/km_by_position.pdf", width = 10, height = 8)
print(p_pos)
dev.off()
cat("    Saved: Figures/km_by_position.pdf\n")

cat("\n    Median career length by position:\n")
pos_medians <- surv_median(fit_pos)
print(pos_medians)

# ── 7d. Survival by college conference ────────────────────────────────────────
cat("\n    [7d] KM by college conference...\n")

dt_conf <- duration_table %>%
  filter(conf_group %in% c("SEC","Big Ten","ACC","Big 12",
                           "Pac-10/12","Big East","Other/G5"))

surv_conf <- Surv(time  = dt_conf$career_seasons,
                  event = dt_conf$event)

fit_conf <- survfit(surv_conf ~ conf_group, data = dt_conf)

conf_palette <- c(
  "SEC"       = "#b2182b",
  "Big Ten"   = "#d6604d",
  "ACC"       = "#f4a582",
  "Big 12"    = "#4393c3",
  "Pac-10/12" = "#2166ac",
  "Big East"  = "#053061",
  "Other/G5"  = "#969696"
)

p_conf <- ggsurvplot(
  fit_conf,
  data              = dt_conf,
  conf.int          = FALSE,
  risk.table        = TRUE,
  risk.table.height = 0.35,
  xlab              = "Seasons Since Draft",
  ylab              = "Probability of Remaining in League",
  title             = "NFL Career Survival by College Conference (2000-2020)",
  subtitle          = "Does conference strength predict career longevity?\nRight-censored at 2024 season",
  legend.title      = "Conference",
  palette           = unname(conf_palette),
  ggtheme           = km_theme,
  pval              = TRUE,
  pval.method       = TRUE
)

pdf("Figures/km_by_conference.pdf", width = 10, height = 8)
print(p_conf)
dev.off()
cat("    Saved: Figures/km_by_conference.pdf\n")

cat("\n    Median career length by conference:\n")
conf_medians <- surv_median(fit_conf)
print(conf_medians)

# ── 7e. Round 1 vs Rounds 6-7 by position (the key mispricing comparison) ───
cat("\n    [7e] KM: Round 1 vs Rounds 6-7 within position groups...\n")

# This is the core diagnostic plot. If rounds 6-7 players in a position
# have survival curves close to round 1, those positions have mispriced picks.

dt_extremes <- duration_table %>%
  filter(round_group %in% c("Round 1","Rounds 6-7"),
         pos_group %in% c("QB","RB_FB","WR_TE","OL","DL","LB","DB")) %>%
  mutate(
    strata = paste0(pos_group, " - ", round_group),
    pos_group = factor(pos_group,
                       levels = c("QB","RB_FB","WR_TE","OL","DL","LB","DB"))
  )

surv_ext <- Surv(time  = dt_extremes$career_seasons,
                 event = dt_extremes$event)

fit_ext <- survfit(surv_ext ~ strata, data = dt_extremes)

p_ext <- ggsurvplot(
  fit_ext,
  data              = dt_extremes,
  conf.int          = FALSE,
  risk.table        = FALSE,
  xlab              = "Seasons Since Draft",
  ylab              = "Probability of Remaining in League",
  title             = "Round 1 vs Rounds 6-7 Career Survival by Position (2000-2020)",
  subtitle          = "Gap between curves = round premium beyond position\nRight-censored at 2024 season",
  legend.title      = "Position - Round",
  ggtheme           = km_theme,
  linetype          = "strata"
)

pdf("Figures/km_by_round_position.pdf", width = 12, height = 7)
print(p_ext)
dev.off()
cat("    Saved: Figures/km_by_round_position.pdf\n")

# =============================================================================
# SECTION 8: Log-rank tests
# =============================================================================
# The log-rank test tests H0: all survival curves are identical.
# the log-rank test gives us the formal inference.

cat("\n[7] Log-rank tests...\n")

# By round
lr_round <- survdiff(
  Surv(career_seasons, event) ~ round_group,
  data = dt_round
)
cat("\n    Log-rank test: draft round groups\n")
cat(sprintf("    Chi-squared = %.2f, df = %d, p-value = %.4f\n",
            lr_round$chisq,
            length(lr_round$n) - 1,
            1 - pchisq(lr_round$chisq, length(lr_round$n) - 1)))

# By position
lr_pos <- survdiff(
  Surv(career_seasons, event) ~ pos_group,
  data = dt_pos
)
cat("\n    Log-rank test: position groups\n")
cat(sprintf("    Chi-squared = %.2f, df = %d, p-value = %.4f\n",
            lr_pos$chisq,
            length(lr_pos$n) - 1,
            1 - pchisq(lr_pos$chisq, length(lr_pos$n) - 1)))

# By conference
lr_conf <- survdiff(
  Surv(career_seasons, event) ~ conf_group,
  data = dt_conf
)
cat("\n    Log-rank test: college conference\n")
cat(sprintf("    Chi-squared = %.2f, df = %d, p-value = %.4f\n",
            lr_conf$chisq,
            length(lr_conf$n) - 1,
            1 - pchisq(lr_conf$chisq, length(lr_conf$n) - 1)))

# =============================================================================
# SECTION 9: Descriptive summary table for the paper
# =============================================================================

cat("\n[8] Summary statistics for duration table...\n")

summary_by_round <- duration_table %>%
  filter(!is.na(round_group)) %>%
  group_by(round_group) %>%
  summarise(
    n_players        = n(),
    n_events         = sum(event),
    n_censored       = sum(1 - event),
    pct_censored     = round(mean(1 - event) * 100, 1),
    mean_career      = round(mean(career_seasons), 2),
    median_career    = round(median(career_seasons), 2),
    mean_w_av        = round(mean(w_av, na.rm = TRUE), 2),
    mean_probowls    = round(mean(probowls, na.rm = TRUE), 2),
    .groups          = "drop"
  )

cat("\n    Summary by draft round:\n")
print(summary_by_round, n = Inf)

summary_by_pos <- duration_table %>%
  filter(pos_group %in% c("QB","RB_FB","WR_TE","OL","DL","LB","DB")) %>%
  group_by(pos_group) %>%
  summarise(
    n_players     = n(),
    n_events      = sum(event),
    pct_censored  = round(mean(1 - event) * 100, 1),
    mean_career   = round(mean(career_seasons), 2),
    median_career = round(median(career_seasons), 2),
    .groups       = "drop"
  ) %>%
  arrange(desc(median_career))

cat("\n    Summary by position group:\n")
print(summary_by_pos, n = Inf)

write_csv(summary_by_round, "Data/Processed/summary_by_round.csv")
write_csv(summary_by_pos,   "Data/Processed/summary_by_position.csv")

# =============================================================================
# SECTION 10: Prochnow/Boeing heterogeneity check
# =============================================================================
# Following sta 03/04: if the observed hazard rate DECREASES over time,
# it may be a selection artifact (weak players exit early, survivors
# have lower individual hazard rates).
# We check by plotting the Nelson-Aalen cumulative hazard estimator.
# If the cumulative hazard is concave (slope decreasing), this suggests
# apparent decreasing hazard from unobserved heterogeneity.

cat("\n[9] Nelson-Aalen cumulative hazard (Prochnow check)...\n")

fit_na <- survfit(Surv(career_seasons, event) ~ 1,
                  data = duration_table,
                  type = "fh")  # Fleming-Harrington = Nelson-Aalen

# Extract cumulative hazard
na_df <- data.frame(
  time    = fit_na$time,
  cumhaz  = fit_na$cumhaz,
  upper   = fit_na$upper,
  lower   = fit_na$lower
)

p_na <- ggplot(na_df, aes(x = time, y = cumhaz)) +
  geom_step(color = "#2166ac", linewidth = 0.8) +
  geom_ribbon(aes(ymin = lower, ymax = upper),
              alpha = 0.15, fill = "#2166ac") +
  geom_abline(intercept = 0, slope = na_df$cumhaz[nrow(na_df)] /
                max(na_df$time),
              linetype = "dashed", color = "gray50", linewidth = 0.5) +
  labs(
    title    = "Nelson-Aalen Cumulative Hazard Estimator",
    subtitle = paste0("Dashed line = constant hazard reference\n",
                      "Concave curve suggests apparent decreasing hazard",
                      " from selection (Prochnow/Boeing effect)"),
    x        = "Seasons Since Draft",
    y        = "Cumulative Hazard H(t)"
  ) +
  km_theme

ggsave("Figures/nelson_aalen.pdf", p_na, width = 8, height = 5)
cat("    Saved: Figures/nelson_aalen.pdf\n")

# =============================================================================
# SECTION 11: Final summary
# =============================================================================

cat("\n=============================================================\n")
cat("Analysis complete.\n\n")
cat("Files saved:\n")
cat("  Data/Processed/duration_table.csv\n")
cat("  Data/Processed/summary_by_round.csv\n")
cat("  Data/Processed/summary_by_position.csv\n")
cat("  Figures/km_overall.pdf\n")
cat("  Figures/km_by_round.pdf\n")
cat("  Figures/km_by_position.pdf\n")
cat("  Figures/km_by_conference.pdf\n")
cat("  Figures/km_by_round_position.pdf\n")
cat("  Figures/nelson_aalen.pdf\n")
cat("\nNext steps:\n")
cat("  1. Inspect km_by_round.pdf -- do higher rounds show faster exit?\n")
cat("  2. Inspect nelson_aalen.pdf -- is the curve concave?\n")
cat("     If concave: Prochnow heterogeneity present, need frailty model.\n")
cat("  3. Run Cox proportional hazard model (next script).\n")
cat("=============================================================\n")