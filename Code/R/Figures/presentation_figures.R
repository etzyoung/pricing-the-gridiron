# =============================================================================
# presentation_figures.R
# NFL Career Duration -- Figures for Second Presentation
# 
#
# PRODUCES:
#   Figures/draft_cluster_plot.pdf          -- pick# by position, color=conference
#   Figures/model_comparison_forest.pdf     -- 2010 vs multi-cohort OR comparison
#   Figures/baseline_hazard_cohorts.pdf     -- baseline hazard across cohorts
#   Figures/timevarying_effects.pdf         -- cap hit + snap pct visual
#   Figures/spec_comparison_forest.pdf      -- multi-cohort spec comparison
#
# USAGE (from CAPSTONE folder):
#   Rscript presentation_figures.R
# =============================================================================

library(ggplot2)
library(dplyr)
library(readr)
library(tidyr)
library(scales)
library(forcats)

dir.create("Figures", showWarnings = FALSE)

km_theme <- theme_minimal(base_size = 11) +
  theme(
    legend.position   = "bottom",
    plot.title        = element_text(face = "bold", size = 13),
    plot.subtitle     = element_text(size = 9, color = "gray40"),
    panel.grid.minor  = element_blank(),
    axis.title        = element_text(size = 10)
  )

cat("=============================================================\n")
cat("Building Presentation Figures\n")
cat("=============================================================\n\n")

# =============================================================================
# FIGURE 1: Draft cluster plot
# Pick number by position group, colored by conference
# =============================================================================

cat("[1] Draft cluster plot...\n")

duration <- read_csv("Data/Processed/duration_table.csv",
                     show_col_types = FALSE)

# Position and conference maps (same as build_multi_cohort.py)
pos_map <- c(
  "QB"="QB","RB"="RB/FB","FB"="RB/FB",
  "WR"="WR/TE","TE"="WR/TE",
  "T"="OL","G"="OL","C"="OL","OL"="OL",
  "DE"="DL","DT"="DL","NT"="DL","DL"="DL",
  "LB"="LB","OLB"="LB","ILB"="LB",
  "CB"="DB","S"="DB","DB"="DB","FS"="DB","SS"="DB",
  "K"="ST","P"="ST","LS"="ST"
)

conf_clean <- function(conf) {
  dplyr::case_when(
    conf %in% c("SEC")                        ~ "SEC",
    conf %in% c("Big Ten")                    ~ "Big Ten",
    conf %in% c("ACC")                        ~ "ACC",
    conf %in% c("Big 12","Big Eight",
                "Big 12 Conference")          ~ "Big 12",
    conf %in% c("Pac-10","Pac-12",
                "Pac-12 Conference")          ~ "Pac-10/12",
    conf %in% c("Big East")                   ~ "Big East",
    is.na(conf)                               ~ NA_character_,
    TRUE                                      ~ "Other/G5"
  )
}

cluster_df <- duration %>%
  filter(!is.na(pick), !is.na(position)) %>%
  mutate(
    pos_group  = pos_map[position],
    conf_group = conf_clean(college_conference)
  ) %>%
  filter(
    pos_group %in% c("QB","RB/FB","WR/TE","OL","DL","LB","DB"),
    conf_group %in% c("SEC","Big Ten","ACC","Big 12",
                      "Pac-10/12","Big East","Other/G5"),
    !is.na(conf_group)
  ) %>%
  mutate(
    pos_group  = factor(pos_group,
                        levels = c("QB","RB/FB","WR/TE","OL","DL","LB","DB")),
    conf_group = factor(conf_group,
                        levels = c("SEC","Big Ten","ACC","Big 12",
                                   "Pac-10/12","Big East","Other/G5"))
  )

conf_palette <- c(
  "SEC"       = "#b2182b",
  "Big Ten"   = "#2166ac",
  "ACC"       = "#4dac26",
  "Big 12"    = "#d01c8b",
  "Pac-10/12" = "#f1a340",
  "Big East"  = "#762a83",
  "Other/G5"  = "#bababa"
)

# Median pick per position-conference for annotation
med_df <- cluster_df %>%
  group_by(pos_group, conf_group) %>%
  summarise(median_pick = median(pick, na.rm = TRUE),
            n = n(), .groups = "drop")

p1 <- ggplot(cluster_df, aes(x = pos_group, y = pick, color = conf_group)) +
  geom_jitter(width = 0.30, alpha = 0.18, size = 0.7) +
  stat_summary(aes(group = conf_group, fill = conf_group),
               fun = median, geom = "point",
               size = 5, shape = 23, color = "black", stroke = 0.4,
               position = position_dodge(width = 0.6)) +
  stat_summary(aes(group = interaction(conf_group, pos_group)),
               fun = median, geom = "line",
               linewidth = 0.5, alpha = 0.6,
               position = position_dodge(width = 0.6)) +
  scale_y_reverse(
    breaks = c(1, 32, 64, 100, 150, 200, 256),
    labels = c("1\n(Round 1)","32","64","100","150","200","256\n(Round 7)")
  ) +
  scale_color_manual(values = conf_palette, name = "College Conference") +
  scale_fill_manual(values  = conf_palette, guide = "none") +
  facet_wrap(~pos_group, nrow = 1, scales = "free_x") +
  labs(
    title    = "Where Players Get Drafted: Pick Number by Position and Conference",
    subtitle = paste0(
      "Dots = individual players (jittered)  |  Diamond = median pick for each conference\n",
      "Higher on y-axis = earlier draft pick  |  Draft years 1985-2020, n = ",
      scales::comma(nrow(cluster_df))
    ),
    x = "Position Group",
    y = "Draft Pick Number"
  ) +
  km_theme +
  theme(
    strip.text       = element_text(face = "bold", size = 9),
    axis.text.x      = element_blank(),
    axis.ticks.x     = element_blank(),
    legend.key.size  = unit(0.5, "cm"),
    legend.text      = element_text(size = 8)
  )

ggsave("Figures/draft_cluster_plot.pdf", p1, width = 14, height = 7)
cat("    Saved: Figures/draft_cluster_plot.pdf\n")

# =============================================================================
# FIGURE 1b: Position-specific draft cluster plots (7 figures, 2-per-page)
# Each figure shows pick number (x-axis 1-256) for one position group,
# colored by conference, with a star median marker per conference.
# Figures are saved as draft_cluster_QB.pdf ... draft_cluster_DB.pdf
# and also as combined 2-per-page pages for the slide deck.
# =============================================================================

cat("\n[1b] Position-specific draft cluster plots...\n")

positions_ordered <- c("QB","RB/FB","WR/TE","OL","DL","LB","DB")

# Median picks per conference for each position (for annotation)
med_pos <- cluster_df %>%
  group_by(pos_group, conf_group) %>%
  summarise(median_pick = median(pick, na.rm = TRUE),
            n_players   = n(),
            .groups     = "drop")

make_pos_plot <- function(pos) {
  df_pos <- cluster_df %>% filter(pos_group == pos)
  med_p  <- med_pos      %>% filter(pos_group == pos)

  n_pos  <- nrow(df_pos)

  ggplot() +
    # Individual player dots as strip/jitter
    geom_jitter(data = df_pos,
                aes(x = pick, y = conf_group, color = conf_group),
                height = 0.25, width = 0, alpha = 0.45, size = 1.2) +
    # Median marker: filled star (shape 8 = asterisk-star, shape 23 = diamond,
    # use shape 23 filled for a solid larger diamond distinct from the dots)
    geom_point(data = med_p,
               aes(x = median_pick, y = conf_group, fill = conf_group),
               shape = 23, size = 5, color = "black", stroke = 0.6) +
    scale_color_manual(values = conf_palette, guide = "none") +
    scale_fill_manual(values  = conf_palette, guide = "none") +
    scale_x_continuous(
      limits = c(1, 256),
      breaks = c(1, 32, 64, 100, 150, 200, 256),
      labels = c("1\n(R1)","32","64","100","150","200","256\n(R7)")
    ) +
    scale_y_discrete(limits = rev(levels(df_pos$conf_group))) +
    labs(
      title    = pos,
      subtitle = paste0("n = ", scales::comma(n_pos),
                        " players  |  Dots = individual picks  |  ",
                        "\u25c6 = median pick per conference"),
      x        = "Draft Pick Number",
      y        = NULL
    ) +
    km_theme +
    theme(
      plot.title    = element_text(face = "bold", size = 14),
      plot.subtitle = element_text(size = 8, color = "gray40"),
      axis.text.y   = element_text(size = 9, face = "bold"),
      panel.grid.major.y = element_line(color = "gray90"),
      panel.grid.major.x = element_line(color = "gray88")
    )
}

# Save individual PDFs directly to presentation 2/figs/
P2_FIGS <- "Figures"
dir.create(P2_FIGS, recursive = TRUE, showWarnings = FALSE)

pos_plot_list <- list()
for (pos in positions_ordered) {
  safe_name <- gsub("/", "", pos)  # "RB/FB" -> "RBFB"
  p_pos <- make_pos_plot(pos)
  pos_plot_list[[pos]] <- p_pos
  out_path <- file.path(P2_FIGS, sprintf("draft_cluster_%s.pdf", safe_name))
  ggsave(out_path, p_pos, width = 9, height = 4)
  cat(sprintf("    Saved: %s\n", out_path))
}

# Also save combined 4-panel pages for convenience
# Page 1: QB, RB/FB, WR/TE, OL  (4 up)
# Page 2: DL, LB, DB             (3 up)
library(gridExtra)

page1 <- gridExtra::arrangeGrob(
  pos_plot_list[["QB"]],
  pos_plot_list[["RB/FB"]],
  pos_plot_list[["WR/TE"]],
  pos_plot_list[["OL"]],
  nrow = 2, ncol = 2
)
page2 <- gridExtra::arrangeGrob(
  pos_plot_list[["DL"]],
  pos_plot_list[["LB"]],
  pos_plot_list[["DB"]],
  nrow = 2, ncol = 2
)

pdf(file.path(P2_FIGS, "draft_cluster_bypos_page1.pdf"), width = 14, height = 8)
grid::grid.draw(page1)
dev.off()
pdf(file.path(P2_FIGS, "draft_cluster_bypos_page2.pdf"), width = 14, height = 8)
grid::grid.draw(page2)
dev.off()
cat(sprintf("    Saved: %s/draft_cluster_bypos_page1.pdf\n", P2_FIGS))
cat(sprintf("    Saved: %s/draft_cluster_bypos_page2.pdf\n", P2_FIGS))

# (The 2010-vs-multi-cohort comparison figure was removed: the single
#  2010 cohort is not part of the final analysis. The multi-cohort model
#  stands on its own.)


# =============================================================================
# FIGURE 3: Baseline hazard comparison across cohorts
# Most compelling: early cohorts (fully observed) vs recent (heavily censored)
# =============================================================================

cat("\n[3] Baseline hazard comparison across cohorts...\n")

# Load a selection of cohort result files
# Choose: 2000 (fully observed, oldest), 2005, 2010, 2015, 2020 (most censored)
cohort_years  <- c(2003, 2005, 2010, 2015, 2017)
cohort_labels <- c("2003 (0% censored)","2005 (0.4% censored)",
                   "2010 (2.4% censored)","2015 (19% censored)",
                   "2017 (42% censored)")


# Max observed career year per cohort. Years beyond this have no data;
# BFGS sets those year dummies to ~0 -> sigmoid(0) = 0.5, a boundary
# artifact, not a real estimate. Truncate to observed years only.
cohort_max_t <- c("2003" = 15, "2005" = 15, "2010" = 15,
                  "2015" = 10, "2017" =  8)

hazard_rows <- list()

for (i in seq_along(cohort_years)) {
  yr   <- cohort_years[i]
  path <- sprintf("Data/Processed/duration_model_results_cohort_%d.csv", yr)
  if (!file.exists(path)) {
    cat(sprintf("    [WARN] %s not found, skipping\n", path))
    next
  }
  res <- read_csv(path, show_col_types = FALSE)
  max_t <- cohort_max_t[as.character(yr)]
  u_rows <- res %>%
    filter(grepl("^u[0-9]", variable)) %>%
    mutate(
      t        = as.integer(gsub("u0*","", variable)),
      theta_t  = exp(estimate) / (1 + exp(estimate)),
      cohort   = as.character(yr),
      label    = cohort_labels[i]
    ) %>%
    filter(t <= max_t) %>%
    select(t, theta_t, cohort, label)
  hazard_rows[[i]] <- u_rows
}

if (length(hazard_rows) == 0) {
  cat("    [SKIP] No per-cohort duration results found; skipping FIGURE 3.\n")
} else {
  hazard_df <- bind_rows(hazard_rows) %>%
    mutate(label = factor(label, levels = cohort_labels))

  # Compute implied S(t)
  hazard_df <- hazard_df %>%
    group_by(label) %>%
    arrange(t) %>%
    mutate(S_t = cumprod(1 - theta_t)) %>%
    ungroup()

  cohort_palette <- c(
    "2003 (0% censored)"     = "#053061",
    "2005 (0.4% censored)"   = "#2166ac",
    "2010 (2.4% censored)"   = "#4393c3",
    "2015 (19% censored)"    = "#f4a582",
    "2017 (42% censored)"    = "#b2182b"
  )

  p3a <- ggplot(hazard_df, aes(x = t, y = theta_t, color = label)) +
    geom_line(linewidth = 0.9) +
    geom_point(size = 2) +
    scale_color_manual(values = cohort_palette, name = NULL) +
    scale_x_continuous(breaks = 1:15) +
    scale_y_continuous(labels = scales::percent_format(accuracy = 1),
                       limits = c(0, NA)) +
    labs(
      title    = "Baseline Annual Exit Probability by Career Year",
      subtitle = "Reference: OL, Other/G5. Each cohort shown only for observed years.",
      x        = "Year in NFL",
      y        = expression(hat(theta)[t])
    ) +
    km_theme +
    theme(
      legend.position  = "bottom",
      legend.text      = element_text(size = 7),
      legend.key.size  = unit(0.35, "cm"),
      legend.spacing.x = unit(0.2, "cm")
    )

  p3b <- ggplot(hazard_df, aes(x = t, y = S_t, color = label)) +
    geom_line(linewidth = 0.9) +
    geom_hline(yintercept = 0.5, linetype = "dashed",
               color = "gray50", linewidth = 0.4) +
    scale_color_manual(values = cohort_palette, name = NULL) +
    scale_x_continuous(breaks = 1:15) +
    scale_y_continuous(labels = scales::percent_format(accuracy = 1),
                       limits = c(0, 1)) +
    labs(
      title    = "Model-Implied Survival Curve by Cohort",
      subtitle = "Dashed line = 50% survival (median career)",
      x        = "Year in NFL",
      y        = expression(hat(S)(t))
    ) +
    km_theme +
    theme(
      legend.position  = "bottom",
      legend.text      = element_text(size = 7),
      legend.key.size  = unit(0.35, "cm"),
      legend.spacing.x = unit(0.2, "cm")
    )

  # Combine into one figure
  library(gridExtra)
  pdf("Figures/baseline_hazard_cohorts.pdf", width = 13, height = 6)
  grid.arrange(p3a, p3b, ncol = 2)
  dev.off()
  cat("    Saved: Figures/baseline_hazard_cohorts.pdf\n")
}

# =============================================================================
# FIGURE 4: Time-varying covariate effects (cap hit + snap %)
# Shows how cap hit and snap % relate to career exit in the data
# =============================================================================

cat("\n[4] Time-varying covariate effects figure...\n")

# Load multi-cohort person-year table
py <- read_csv("Data/Processed/multi_cohort_person_year.csv",
               show_col_types = FALSE)

# Cap hit quintiles vs exit rate
if ("cap_pct_std" %in% names(py) && "y" %in% names(py)) {

  cap_quintile_df <- py %>%
    filter(!is.na(cap_pct_std)) %>%
    mutate(cap_quintile = ntile(cap_pct_std, 5)) %>%
    group_by(cap_quintile) %>%
    summarise(
      exit_rate  = mean(y),
      n          = n(),
      mean_cap   = mean(cap_pct_std),
      .groups    = "drop"
    ) %>%
    mutate(
      label = paste0("Q", cap_quintile, "\n(cap ",
                     c("lowest","low","mid","high","highest"), ")")
    )

  p4a <- ggplot(cap_quintile_df,
                aes(x = factor(cap_quintile), y = exit_rate,
                    fill = factor(cap_quintile))) +
    geom_col(width = 0.65, color = "white") +
    geom_text(aes(label = scales::percent(exit_rate, accuracy = 0.1)),
              vjust = -0.4, size = 3.5, fontface = "bold") +
    scale_fill_manual(
      values = c("#b2182b","#ef8a62","#fddbc7","#74add1","#313695"),
      guide  = "none"
    ) +
    scale_y_continuous(labels = scales::percent_format(accuracy = 1),
                       limits = c(0, max(cap_quintile_df$exit_rate) * 1.15)) +
    scale_x_discrete(labels = cap_quintile_df$label) +
    labs(
      title    = "Annual Career Exit Rate by Cap Hit Quintile",
      subtitle = paste0(
        "Cap hit as % of salary cap in season t  |  ",
        "Lower cap hit = higher exit probability\n",
        "OR = 0.382 (p < 0.001) from multi-cohort discrete-time logit"
      ),
      x = "Cap Hit Quintile",
      y = "Annual Exit Probability"
    ) +
    km_theme

} else {
  p4a <- ggplot() +
    labs(title = "Cap hit data not available") +
    km_theme
}

# Snap % quintiles vs exit rate
if ("snap_pct_std" %in% names(py)) {

  snap_quintile_df <- py %>%
    filter(!is.na(snap_pct_std), snap_pct_std != 0 | cohort_year >= 2012) %>%
    mutate(snap_quintile = ntile(snap_pct_std, 5)) %>%
    group_by(snap_quintile) %>%
    summarise(
      exit_rate   = mean(y),
      n           = n(),
      mean_snap   = mean(snap_pct_std),
      .groups     = "drop"
    ) %>%
    mutate(
      label = paste0("Q", snap_quintile, "\n(snap ",
                     c("lowest","low","mid","high","highest"), ")")
    )

  p4b <- ggplot(snap_quintile_df,
                aes(x = factor(snap_quintile), y = exit_rate,
                    fill = factor(snap_quintile))) +
    geom_col(width = 0.65, color = "white") +
    geom_text(aes(label = scales::percent(exit_rate, accuracy = 0.1)),
              vjust = -0.4, size = 3.5, fontface = "bold") +
    scale_fill_manual(
      values = c("#b2182b","#ef8a62","#fddbc7","#74add1","#313695"),
      guide  = "none"
    ) +
    scale_y_continuous(labels = scales::percent_format(accuracy = 1),
                       limits = c(0, max(snap_quintile_df$exit_rate) * 1.15)) +
    scale_x_discrete(labels = snap_quintile_df$label) +
    labs(
      title    = "Annual Career Exit Rate by Snap Percentage Quintile",
      subtitle = paste0(
        "Snap % in season t  |  Lower snap % = higher exit probability\n",
        "OR = 0.873 (p < 0.001) from multi-cohort discrete-time logit"
      ),
      x = "Snap Percentage Quintile",
      y = "Annual Exit Probability"
    ) +
    km_theme

} else {
  p4b <- ggplot() +
    labs(title = "Snap data not available") +
    km_theme
}

pdf("Figures/timevarying_effects.pdf", width = 13, height = 6)
grid.arrange(p4a, p4b, ncol = 2)
dev.off()
cat("    Saved: Figures/timevarying_effects.pdf\n")

# =============================================================================
# FIGURE 5: Multi-cohort specification comparison
# Compares several specifications within the multi-cohort model
# Requires re-running estimate_duration_model.py with subsets of covariates
# This figure builds from saved results files if they exist,
# or uses the full model results to show covariate group contributions
# =============================================================================

cat("\n[5] Multi-cohort specification comparison...\n")

# Check which spec result files exist
spec_files <- list(
  "Core\n(pick + position + conf)"       = "Data/Processed/duration_model_results_multi_cohort_core.csv",
  "+ Combine\n(BMI, forty, bench)"       = "Data/Processed/duration_model_results_multi_cohort_combine.csv",
  "+ Contracts\n(cap rookie + cap hit)"  = "Data/Processed/duration_model_results_multi_cohort_contracts.csv",
  "Full Model\n(all covariates)"         = "Data/Processed/duration_model_results_multi_cohort_contracts.csv"
)

# Focus on pick_pct_std OR across specs as the headline result
pick_spec_rows <- list()
for (spec_name in names(spec_files)) {
  path <- spec_files[[spec_name]]
  if (file.exists(path)) {
    res <- read_csv(path, show_col_types = FALSE)
    row <- res %>%
      filter(variable == "pick_pct_std") %>%
      mutate(
        spec    = spec_name,
        ci_low  = exp(estimate - 1.96 * std_err),
        ci_high = exp(estimate + 1.96 * std_err)
      ) %>%
      select(spec, OR = odds_ratio, ci_low, ci_high, p_value)
    pick_spec_rows[[spec_name]] <- row
  }
}

if (length(pick_spec_rows) >= 2) {

  spec_df <- bind_rows(pick_spec_rows) %>%
    mutate(spec = factor(spec, levels = rev(names(spec_files))))

  p5 <- ggplot(spec_df, aes(x = OR, y = spec)) +
    geom_vline(xintercept = 1, linetype = "dashed",
               color = "gray50", linewidth = 0.5) +
    geom_errorbarh(aes(xmin = ci_low, xmax = ci_high),
                   height = 0.25, linewidth = 0.8,
                   color = "#2166ac") +
    geom_point(size = 4, color = "#b2182b") +
    geom_text(aes(label = sprintf("OR = %.3f", OR)),
              hjust = -0.15, nudge_x = 0.02, size = 3.5, color = "gray30") +
    scale_x_log10(limits = c(0.9, 2.8)) +
    labs(
      title    = "Pick Percentile OR Across Specifications (Multi-Cohort)",
      subtitle = paste0(
        "Does controlling for combine, contracts, and time-varying performance\n",
        "explain the pick gradient? OR > 1 = later picks exit faster."
      ),
      x = "Odds Ratio for Pick Percentile (log scale)",
      y = NULL
    ) +
    km_theme +
    theme(axis.text.y = element_text(size = 9))

  ggsave("Figures/spec_comparison_forest.pdf", p5, width = 9, height = 5)
  cat("    Saved: Figures/spec_comparison_forest.pdf\n")

} else {
  cat("    [INFO] Only full model results found.\n")
  cat("    To build spec comparison, run:\n")
  cat("      python3 estimate_duration_model.py --input multi_cohort_core\n")
  cat("      python3 estimate_duration_model.py --input multi_cohort_combine\n")
  cat("      python3 estimate_duration_model.py --input multi_cohort_contracts\n")
  cat("    See build_multi_cohort_specs.py for how to create these subsets.\n")

  # Fall back: show all covariates from full model as a clean forest plot
  res_full <- read_csv("Data/Processed/duration_model_results_multi_cohort_contracts.csv",
                       show_col_types = FALSE)

  key_vars <- c("pick_pct_std","forty_std","bench_std","bmi_std",
                "cap_rookie_std","cap_pct_std","snap_pct_std",
                "weeks_missed_std","team_winpct_std",
                "pos_RB_FB","pos_WR_TE","pos_ST","pos_QB",
                "pos_LB","pos_DB","pos_DL")

  key_labels <- c(
    pick_pct_std    = "Pick Percentile (std)",
    forty_std       = "40-Yard Dash (std)",
    bench_std       = "Bench Press (std)",
    bmi_std         = "BMI (std)",
    cap_rookie_std  = "Rookie Cap % (std)",
    cap_pct_std     = "Annual Cap % (std)",
    snap_pct_std    = "Snap Percentage (std)",
    weeks_missed_std= "Weeks Missed - Injury (std)",
    team_winpct_std = "Team Win % Lag (std)",
    pos_RB_FB       = "Position: RB/FB",
    pos_WR_TE       = "Position: WR/TE",
    pos_ST          = "Position: ST",
    pos_QB          = "Position: QB",
    pos_LB          = "Position: LB",
    pos_DB          = "Position: DB",
    pos_DL          = "Position: DL"
  )

  key_groups <- c(
    pick_pct_std="Draft", forty_std="Combine", bench_std="Combine",
    bmi_std="Combine", cap_rookie_std="Contract", cap_pct_std="Contract",
    snap_pct_std="Performance", weeks_missed_std="Injury",
    team_winpct_std="Team Quality",
    pos_RB_FB="Position", pos_WR_TE="Position", pos_ST="Position",
    pos_QB="Position", pos_LB="Position", pos_DB="Position", pos_DL="Position"
  )

  full_forest <- res_full %>%
    filter(variable %in% key_vars) %>%
    mutate(
      label   = key_labels[variable],
      group   = factor(key_groups[variable],
                       levels = c("Draft","Combine","Contract",
                                  "Performance","Injury","Team Quality",
                                  "Position")),
      ci_low  = exp(estimate - 1.96 * std_err),
      ci_high = exp(estimate + 1.96 * std_err),
      sig     = p_value < 0.05,
      label   = fct_reorder(label, odds_ratio)
    )

  group_cols2 <- c(
    "Draft"       = "#b2182b",
    "Combine"     = "#d01c8b",
    "Contract"    = "#1a9641",
    "Performance" = "#2166ac",
    "Injury"      = "#e08214",
    "Team Quality"= "#762a83",
    "Position"    = "#bababa"
  )

  p5b <- ggplot(full_forest,
                aes(x = odds_ratio, y = label, color = group)) +
    geom_vline(xintercept = 1, linetype = "dashed",
               color = "gray50", linewidth = 0.5) +
    geom_errorbarh(aes(xmin = ci_low, xmax = ci_high),
                   height = 0.3, linewidth = 0.7) +
    geom_point(aes(size = sig), shape = 16) +
    scale_size_manual(values = c("TRUE" = 3.5, "FALSE" = 2),
                      guide = "none") +
    scale_x_log10(
      breaks = c(0.3, 0.5, 0.75, 1.0, 1.5, 2.0),
      labels = c("0.3","0.5","0.75","1.0","1.5","2.0")
    ) +
    scale_color_manual(values = group_cols2, name = "Covariate Group") +
    labs(
      title    = "Full Multi-Cohort Model: All Covariate Effects",
      subtitle = paste0(
        "n = 30,046 person-seasons  |  2000-2020 draft cohorts\n",
        "Larger points = statistically significant (p < 0.05)  |  log scale"
      ),
      x = "Odds Ratio (log scale)  —  OR > 1 = higher exit probability",
      y = NULL
    ) +
    km_theme +
    theme(axis.text.y = element_text(size = 9))

  ggsave("Figures/spec_comparison_forest.pdf", p5b, width = 10, height = 8)
  cat("    Saved: Figures/spec_comparison_forest.pdf\n")
}

# =============================================================================
# FIGURE 6: Draft position regression
# OLS of pick number on position-group and conference dummies.
# Formal statistical companion to draft_cluster_plot (Figure 1).
# Sample: 2000-2020 draft picks; "Unknown" conference dropped (pre-CFBD era).
# =============================================================================

cat("\n[6] Draft position regression...\n")

reg_data <- duration %>%
  filter(
    entry_season >= 2000,
    entry_season <= 2020,
    !conf_group %in% c("Unknown"),
    !pos_group  %in% c("ST", "Other")
  ) %>%
  mutate(
    conf_group = relevel(factor(conf_group), ref = "Other/G5"),
    pos_group  = relevel(factor(pos_group),  ref = "OL")
  )

cat(sprintf("    Regression n = %d\n", nrow(reg_data)))

fit6 <- lm(pick ~ pos_group + conf_group, data = reg_data)
r2_6 <- round(summary(fit6)$r.squared, 3)
cat(sprintf("    R-squared = %s\n", r2_6))

# Extract coefficients and 95% CIs
ci6      <- as.data.frame(confint(fit6, level = 0.95))
coef6_df <- data.frame(
  term     = rownames(ci6),
  lo       = ci6[, 1],
  hi       = ci6[, 2],
  estimate = coef(fit6)[rownames(ci6)],
  stringsAsFactors = FALSE
) %>%
  filter(term != "(Intercept)") %>%
  mutate(
    group = case_when(
      grepl("pos_group",  term) ~ "Position (ref: OL)",
      grepl("conf_group", term) ~ "Conference (ref: Other/G5)"
    ),
    label = gsub("pos_group|conf_group", "", term),
    label = gsub("RB_FB", "RB/FB", label),
    label = gsub("WR_TE", "WR/TE", label),
    label = trimws(label)
  ) %>%
  arrange(group, estimate) %>%
  mutate(label = factor(label, levels = unique(label)))

group_cols6 <- c(
  "Position (ref: OL)"         = "#2166ac",
  "Conference (ref: Other/G5)" = "#b2182b"
)

p6 <- ggplot(coef6_df, aes(x = estimate, y = label, colour = group)) +
  geom_vline(xintercept = 0, linetype = "dashed",
             colour = "gray50", linewidth = 0.5) +
  geom_errorbarh(aes(xmin = lo, xmax = hi),
                 height = 0.25, linewidth = 0.8) +
  geom_point(size = 3) +
  facet_wrap(~ group, scales = "free_y", ncol = 1) +
  scale_colour_manual(values = group_cols6, guide = "none") +
  labs(
    title    = "Draft Pick Number: Position and Conference Effects (OLS)",
    subtitle = paste0("n = ", scales::comma(nrow(reg_data)),
                      " players, 2000-2020  |  R2 = ", r2_6,
                      "  |  Ref: OL, Other/G5  |  95% CI"),
    x       = "Change in pick number relative to reference",
    y       = NULL,
    caption = "Unknown conference (pre-2000) and ST excluded."
  ) +
  km_theme +
  theme(axis.text.y = element_text(size = 9))

ggsave("Figures/draft_position_regression.pdf", p6, width = 9, height = 6.5)
cat("    Saved: Figures/draft_position_regression.pdf\n")

# Save coefficient table for potential slide table use
coef6_out <- coef6_df %>%
  select(group, label, estimate, lo, hi) %>%
  mutate(across(c(estimate, lo, hi), ~ round(.x, 2)))
write.csv(coef6_out, "Figures/draft_position_regression_coefs.csv",
          row.names = FALSE)
cat("    Saved: Figures/draft_position_regression_coefs.csv\n")

# =============================================================================
# FIGURE 7: Performance metrics and annual exit rate by position group
# Offensive positions (QB, RB/FB, WR/TE): position-specific per-game metric
#   QB    -> passing EPA per game
#   RB/FB -> rushing yards per carry
#   WR/TE -> receiving yards per target
# Defensive / OL positions (DB, DL, LB, OL): snap_pct_std already in mc table
#   Coverage for offensive stats: QB 97%, RB/FB 97%, WR/TE 96%
#   Coverage for defensive stats via player_stats_seasonal: < 17% -- snap % used
# =============================================================================

cat("\n[7] Performance metrics exit rate figure...\n")

ps <- read_csv("Data/Raw/player_stats/player_stats_seasonal.csv",
               show_col_types = FALSE) %>%
  filter(season >= 2000)

# ── Panel A: offensive positions ─────────────────────────────────────────
off_mc <- py %>%
  filter(pos_group %in% c("QB", "RB_FB", "WR_TE")) %>%
  select(gsis_id, season, pos_group, y)

off_joined <- off_mc %>%
  left_join(
    ps %>% select(player_id, season, passing_epa, rushing_yards,
                  receiving_yards, carries, targets, games),
    by = c("gsis_id" = "player_id", "season" = "season")
  ) %>%
  filter(!is.na(games), games > 0) %>%
  mutate(
    metric = case_when(
      pos_group == "QB"    ~ passing_epa / games,
      pos_group == "RB_FB" ~ ifelse(carries > 0,
                                    rushing_yards / carries, NA_real_),
      pos_group == "WR_TE" ~ ifelse(targets > 0,
                                    receiving_yards / targets, NA_real_)
    ),
    pos_label = case_when(
      pos_group == "QB"    ~ "QB\n(EPA / game)",
      pos_group == "RB_FB" ~ "RB / FB\n(rush yds / carry)",
      pos_group == "WR_TE" ~ "WR / TE\n(rec yds / target)"
    )
  ) %>%
  filter(!is.na(metric)) %>%
  group_by(pos_group) %>%
  mutate(quintile = paste0("Q", ntile(metric, 5))) %>%
  ungroup()

off_rates <- off_joined %>%
  group_by(pos_label, quintile) %>%
  summarise(exit_rate = mean(y, na.rm = TRUE),
            n = n(), .groups = "drop") %>%
  mutate(panel = "Offensive positions\n(position-specific metric)")

# ── Panel B: defensive / OL positions ────────────────────────────────────
def_rates <- py %>%
  filter(pos_group %in% c("DB", "DL", "LB", "OL"),
         !is.na(snap_pct_std)) %>%
  group_by(pos_group) %>%
  mutate(quintile = paste0("Q", ntile(snap_pct_std, 5))) %>%
  ungroup() %>%
  group_by(pos_group, quintile) %>%
  summarise(exit_rate = mean(y, na.rm = TRUE),
            n = n(), .groups = "drop") %>%
  rename(pos_label = pos_group) %>%
  mutate(panel = "Defensive / OL positions\n(snap percentage)")

# ── Combine and plot ──────────────────────────────────────────────────────
all_rates <- bind_rows(off_rates, def_rates) %>%
  mutate(
    pos_label = factor(pos_label,
                       levels = c("QB\n(EPA / game)",
                                  "RB / FB\n(rush yds / carry)",
                                  "WR / TE\n(rec yds / target)",
                                  "DB", "DL", "LB", "OL")),
    quintile  = factor(quintile, levels = paste0("Q", 1:5))
  )

panel_fills <- c(
  "Offensive positions\n(position-specific metric)" = "#2166ac",
  "Defensive / OL positions\n(snap percentage)"     = "#b2182b"
)

p7 <- ggplot(all_rates,
             aes(x = quintile, y = exit_rate,
                 fill = panel)) +
  geom_col(width = 0.65, colour = "white", linewidth = 0.3) +
  geom_text(aes(label = scales::percent(exit_rate, accuracy = 1)),
            vjust = -0.4, size = 2.8) +
  facet_wrap(~ pos_label, nrow = 2) +
  scale_fill_manual(values = panel_fills, name = NULL) +
  scale_y_continuous(
    labels = scales::percent_format(accuracy = 1),
    expand = expansion(mult = c(0, 0.15))
  ) +
  labs(
    title    = "Annual Exit Rate by Performance Quintile and Position",
    subtitle = "Q1 = lowest performance, Q5 = highest  |  Cohorts 2000-2020  |  Offensive: position-specific metric  |  Defensive/OL: snap %",
    x       = "Performance quintile",
    y       = "Annual exit probability",
    caption = "Defensive/OL: snap % proxy (player_stats_seasonal covers <17% of those player-seasons)."
  ) +
  km_theme +
  theme(
    legend.position = "bottom",
    strip.text      = element_text(face = "bold", size = 8)
  )

ggsave("Figures/performance_exit_rate.pdf", p7, width = 10, height = 6)
cat("    Saved: Figures/performance_exit_rate.pdf\n")

# =============================================================================
# Summary
# =============================================================================

cat("\n=============================================================\n")
cat("All figures complete.\n\n")
cat("Files saved:\n")
cat("  Figures/draft_cluster_plot.pdf\n")
cat("  Figures/draft_cluster_QB.pdf\n")
cat("  Figures/draft_cluster_RBFB.pdf\n")
cat("  Figures/draft_cluster_WRTE.pdf\n")
cat("  Figures/draft_cluster_OL.pdf\n")
cat("  Figures/draft_cluster_DL.pdf\n")
cat("  Figures/draft_cluster_LB.pdf\n")
cat("  Figures/draft_cluster_DB.pdf\n")
cat("  Figures/draft_cluster_bypos_page1.pdf\n")
cat("  Figures/draft_cluster_bypos_page2.pdf\n")
cat("  Figures/model_comparison_forest.pdf\n")
cat("  Figures/baseline_hazard_cohorts.pdf\n")
cat("  Figures/timevarying_effects.pdf\n")
cat("  Figures/spec_comparison_forest.pdf\n")
cat("  Figures/draft_position_regression.pdf\n")
cat("  Figures/draft_position_regression_coefs.csv\n")
cat("  Figures/performance_exit_rate.pdf\n")
cat("\nNote: For the full spec comparison forest (Figure 5),\n")
cat("run build_multi_cohort_specs.py to create covariate subsets,\n")
cat("then re-run this script.\n")
cat("=============================================================\n")
