# =============================================================================
# Generate revised Nelson-Aalen plot
# Run from CAPSTONE folder: Rscript nelson_aalen_new.R
# Output: Figures/nelson_aalen_new.pdf
# =============================================================================

library(survival)
library(ggplot2)
library(dplyr)
library(readr)

dir.create("Figures", showWarnings = FALSE)

dt <- read_csv("Data/Processed/duration_table.csv",
               show_col_types = FALSE) %>%
  mutate(event = as.integer(event))

# ── Overall Nelson-Aalen ──────────────────────────────────────────────────────
fit_overall <- survfit(Surv(career_seasons, event) ~ 1,
                       data = dt, type = "fh")

na_overall <- data.frame(
  time   = fit_overall$time,
  cumhaz = fit_overall$cumhaz
)

# ── Stratified by round group ─────────────────────────────────────────────────
dt_round <- dt %>% filter(!is.na(round_group))

fit_round <- survfit(Surv(career_seasons, event) ~ round_group,
                     data = dt_round, type = "fh")

strata_labels <- gsub("round_group=", "", names(fit_round$strata))

na_strata <- data.frame(
  time       = fit_round$time,
  cumhaz     = fit_round$cumhaz,
  strata_raw = rep(strata_labels, times = fit_round$strata)
) %>%
  mutate(strata = factor(strata_raw,
                         levels = c("Round 1","Round 2","Round 3",
                                    "Rounds 4-5","Rounds 6-7")))

# ── Constant-hazard reference slope ─────────────────────────────────────────
ref_slope <- max(na_overall$cumhaz) / max(na_overall$time)

round_palette <- c(
  "Round 1"    = "#053061",
  "Round 2"    = "#2166ac",
  "Round 3"    = "#4393c3",
  "Rounds 4-5" = "#f4a582",
  "Rounds 6-7" = "#b2182b"
)

p <- ggplot() +
  # constant hazard reference
  geom_abline(intercept = 0, slope = ref_slope,
              linetype = "dashed", color = "gray60", linewidth = 0.5) +
  # overall curve in light gray behind strata
  geom_step(data = na_overall,
            aes(x = time, y = cumhaz),
            color = "gray80", linewidth = 0.6, alpha = 0.6) +
  # stratified curves
  geom_step(data = na_strata,
            aes(x = time, y = cumhaz, color = strata),
            linewidth = 0.75) +
  scale_color_manual(values = round_palette, name = "Draft Round") +
  scale_x_continuous(breaks = seq(0, 25, by = 5)) +
  labs(
    title    = "Nelson-Aalen Cumulative Hazard Estimator",
    subtitle = paste0(
      "Stratified by draft round  |  Dashed line = constant hazard reference\n",
      "Separation between curves reflects unobserved player heterogeneity,",
      " motivating the frailty correction"
    ),
    x = "Seasons Since Draft",
    y = "Cumulative Hazard H(t)"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    legend.position  = "bottom",
    legend.title     = element_text(size = 9),
    legend.text      = element_text(size = 8),
    plot.title       = element_text(face = "bold", size = 12),
    plot.subtitle    = element_text(size = 8.5, color = "gray40"),
    panel.grid.minor = element_blank(),
    axis.title       = element_text(size = 10)
  )

ggsave("Figures/nelson_aalen_new.pdf", p, width = 8, height = 5)
cat("Saved: Figures/nelson_aalen_new.pdf\n")
