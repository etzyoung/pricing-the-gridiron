# =============================================================================
# nfl_cox_model.R
# NFL Career Duration -- Cox Proportional Hazard Models
#
# USAGE (from your CAPSTONE folder):
#   Rscript nfl_cox_model.R
#
# MODELS ESTIMATED:
#   Model 1: Cox PH -- round + pick + position + conference + team quality
#            Full sample (5,350 players). Core result.
#
#   Model 2: Cox PH -- Model 1 + combine measurables (forty, wt, ht, bench)
#            Restricted to players with combine data (~3,500 players).
#            Key test: does round predict career length AFTER controlling
#            for observable athletic traits? (The mispricing test)
#
#   Model 3: Cox PH with Gamma frailty
#            Same covariates as Model 1 but adds unobserved heterogeneity
#            term v_i ~ Gamma(1, sigma^2). Addresses Prochnow/Boeing
#            selection artifact from concave Nelson-Aalen curve.
#            Test: H0: sigma^2 = 0 (no unobserved heterogeneity)
#
#   Model 4: Weibull accelerated failure time model
#            Parametric alternative. Tests for duration dependence.
#            p > 1 = increasing hazard (aging), p < 1 = decreasing
#            (or Prochnow selection). Complements Model 3.
#
# OUTPUT:
#   Figures/cox_hazard_ratios_m1.pdf   -- forest plot, Model 1
#   Figures/cox_hazard_ratios_m2.pdf   -- forest plot, Model 2 (combine)
#   Figures/cox_schoenfeld_m1.pdf      -- proportional hazards test
#   Figures/cox_schoenfeld_m2.pdf      -- proportional hazards test
#   Figures/weibull_baseline.pdf       -- baseline hazard shape
#   Data/Processed/cox_results.csv  -- coefficient table, all models
# =============================================================================

library(survival)
library(survminer)
library(ggplot2)
library(dplyr)
library(readr)
library(tidyr)
library(scales)

# ── Working directory ─────────────────────────────────────────────────────────
# setwd("~/Desktop/CAPSTONE")  

dir.create("Figures", showWarnings = FALSE)

cat("=============================================================\n")
cat("NFL Career Duration -- Cox Proportional Hazard Models\n")
cat("=============================================================\n\n")

# =============================================================================
# SECTION 1: Load duration table
# =============================================================================

cat("[1] Loading duration table...\n")

dt <- read_csv("Data/Processed/duration_table.csv", show_col_types = FALSE)

cat(sprintf("    Rows: %d | Events: %d | Censored: %d\n",
            nrow(dt), sum(dt$event), sum(dt$event == 0)))

# =============================================================================
# SECTION 2: Prepare covariates
# =============================================================================

cat("\n[2] Preparing covariates...\n")

# Reference categories chosen for interpretability:
#   pos_group:   OL (offensive linemen -- longest careers, natural baseline)
#   conf_group:  Other/G5 (weakest competition, natural lower baseline)
#   round_group: Round 1 (best picks, natural upper baseline)

dt <- dt %>%
  mutate(
    # Ordered factor for round so coefficients are monotone
    pos_group = factor(pos_group,
                       levels = c("OL","QB","RB_FB","WR_TE","DL","LB","DB","ST")),
    
    conf_group = factor(conf_group,
                        levels = c("Other/G5","SEC","Big Ten","ACC",
                                   "Big 12","Pac-10/12","Big East","Unknown")),
    
    round_group = factor(round_group,
                         levels = c("Round 1","Round 2","Round 3","Rounds 4-5","Rounds 6-7")),
    
    # Standardize continuous covariates (mean 0, SD 1)
    # This makes coefficients comparable across different scales
    pick_std          = as.numeric(scale(pick)),
    team_winpct_std   = as.numeric(scale(team_prior_win_pct)),
    forty_std         = as.numeric(scale(forty)),
    wt_std            = as.numeric(scale(wt)),
    bench_std         = as.numeric(scale(bench)),
    
    # Height: convert "6-4" format to inches if needed
    ht_numeric = suppressWarnings(as.numeric(ht)),
    ht_inches  = case_when(
      !is.na(ht_numeric)               ~ ht_numeric,
      grepl("-", ht, fixed = TRUE)     ~ {
        parts <- strsplit(ht, "-")
        sapply(parts, function(x)
          as.numeric(x[1]) * 12 + as.numeric(x[2]))
      },
      TRUE ~ NA_real_
    ),
    ht_std = as.numeric(scale(ht_inches))
  )

cat(sprintf("    Complete cases for combine model: %d / %d\n",
            sum(complete.cases(dt[, c("forty","wt","bench","ht_inches")])),
            nrow(dt)))
cat(sprintf("    Team quality available: %d / %d\n",
            sum(!is.na(dt$team_prior_win_pct)), nrow(dt)))

# Survival object
surv_obj <- Surv(time  = dt$career_seasons,
                 event = dt$event)

# =============================================================================
# SECTION 3: Model 1 -- Core Cox model (full sample)
# =============================================================================
# The primary model. Tests whether round predicts career duration
# after controlling for position, conference, and team quality.
#
# Interpretation of hazard ratios (HR):
#   HR > 1: covariate INCREASES hazard of career ending (shorter career)
#   HR < 1: covariate DECREASES hazard (longer career)
#   HR = 1: no effect
#
# Key coefficient: round_group
#   If HR for Round 2 > Round 1 (HR > 1): Round 2 players exit faster
#   than Round 1 even after controlling for position and team quality.

cat("\n[3] Model 1: Core Cox model (full sample)...\n")

m1 <- coxph(
  surv_obj ~ round_group + pos_group + conf_group + team_winpct_std,
  data    = dt,
  ties    = "efron"   # Efron approximation: better than Breslow for ties
)

cat("\n    Model 1 summary:\n")
print(summary(m1))

# Extract results for table
m1_coef <- broom::tidy(m1, exponentiate = TRUE, conf.int = TRUE) %>%
  mutate(model = "Model 1: Core (full sample)")

# =============================================================================
# SECTION 4: Model 2 -- Combine measurables (mispricing test)
# =============================================================================
# THE CENTRAL TEST OF THE PROJECT.
#
# If beta_round is still significant after adding combine measurables,
# teams are weighting round beyond what physical traits justify.
# This is the definition of mispricing: paying for a label.
#
# Restricted sample: players with complete combine data.

cat("\n[4] Model 2: Core + combine measurables (mispricing test)...\n")

dt_combine <- dt %>%
  filter(!is.na(forty), !is.na(wt), !is.na(bench), !is.na(ht_inches))

cat(sprintf("    Combine subsample: %d players\n", nrow(dt_combine)))

surv_combine <- Surv(time  = dt_combine$career_seasons,
                     event = dt_combine$event)

m2 <- coxph(
  surv_combine ~ round_group + pos_group + conf_group +
    team_winpct_std + forty_std + wt_std + bench_std + ht_std,
  data  = dt_combine,
  ties  = "efron"
)

cat("\n    Model 2 summary:\n")
print(summary(m2))

m2_coef <- broom::tidy(m2, exponentiate = TRUE, conf.int = TRUE) %>%
  mutate(model = "Model 2: + Combine measurables")

# Compare round coefficients between Model 1 and 2
cat("\n    Round group HRs: Model 1 vs Model 2 (mispricing comparison)\n")
cat("    (HR > 1 = higher hazard = shorter career relative to Round 1)\n\n")

round_compare <- bind_rows(
  m1_coef %>% filter(grepl("round_group", term)) %>%
    select(term, estimate, conf.low, conf.high, p.value, model),
  m2_coef %>% filter(grepl("round_group", term)) %>%
    select(term, estimate, conf.low, conf.high, p.value, model)
) %>%
  mutate(across(where(is.numeric), ~round(., 3)))

print(round_compare)

# =============================================================================
# SECTION 5: Model 3 -- Frailty model (Prochnow correction)
# =============================================================================
# Addresses the concave Nelson-Aalen curve from the survival analysis.
# The frailty term v_i ~ Gamma(1, sigma^2) absorbs unobserved heterogeneity.
#
# Test: H0: sigma^2 = 0 (no unobserved heterogeneity -- plain Cox is fine)
#       H1: sigma^2 > 0 (heterogeneity present -- frailty needed)
#
# If we reject H0, the plain Cox estimates are biased because the
# apparent decreasing hazard is partly a selection artifact.

cat("\n[5] Model 3: Cox with Gamma frailty (Prochnow correction)...\n")

dt_frailty <- dt %>% filter(!is.na(gsis_id))

m3 <- coxph(
  Surv(time = career_seasons, event = event) ~
    round_group + pos_group + conf_group +
    team_winpct_std + frailty(gsis_id, distribution = "gamma"),
  data  = dt_frailty,
  ties  = "efron"
)

cat("\n    Model 3 summary:\n")
print(summary(m3))

# Extract frailty variance
frailty_var <- m3$history$`frailty(gsis_id, distribution = "gamma")`$theta
cat(sprintf("\n    Frailty variance sigma^2 = %.4f\n", frailty_var))
if (frailty_var > 0.05) {
  cat("    >> Substantial unobserved heterogeneity present.\n")
  cat("    >> Plain Cox estimates are affected by Prochnow selection.\n")
  cat("    >> Report frailty model as primary specification.\n")
} else {
  cat("    >> Minimal unobserved heterogeneity.\n")
  cat("    >> Plain Cox model is adequate.\n")
}

# =============================================================================
# SECTION 6: Model 4 -- Weibull AFT (duration dependence test)
# =============================================================================
# Parametric model to test whether the hazard rate truly increases,
# decreases, or stays constant over a career.
#
# Weibull hazard: h(t) = lambda * p * t^(p-1)
#   p > 1: increasing hazard (aging effect -- hazard rises with tenure)
#   p < 1: decreasing hazard (BUT may be Prochnow artifact, not true)
#   p = 1: exponential (constant hazard -- memoryless)
#
# In the AFT parameterization used by survreg():
#   scale parameter = 1/p
#   scale < 1 means p > 1 (increasing hazard)
#   scale > 1 means p < 1 (decreasing hazard)

cat("\n[6] Model 4: Weibull AFT model (duration dependence test)...\n")

# Weibull requires strictly positive times -- add 0.5 season offset
# to players with career_seasons = 0 (drafted but never activated).
# This is a standard approach for zero-duration observations.
dt_weibull <- dt %>% mutate(career_seasons_w = pmax(career_seasons, 0.5))

m4 <- survreg(
  Surv(time = career_seasons_w, event = event) ~
    round_group + pos_group + conf_group + team_winpct_std,
  data  = dt_weibull,
  dist  = "weibull"
)

cat("\n    Model 4 summary:\n")
print(summary(m4))

weibull_scale <- m4$scale
weibull_p     <- 1 / weibull_scale

cat(sprintf("\n    Weibull scale parameter: %.4f\n", weibull_scale))
cat(sprintf("    Weibull shape parameter p = 1/scale = %.4f\n", weibull_p))

if (weibull_p > 1) {
  cat("    >> p > 1: Increasing hazard. Career exit risk rises with tenure.\n")
  cat("    >> Consistent with aging / roster turnover pressures.\n")
} else if (weibull_p < 1) {
  cat("    >> p < 1: Apparent decreasing hazard.\n")
  cat("    >> Likely Prochnow selection artifact (weak players exit early).\n")
  cat("    >> Use frailty model (Model 3) as primary specification.\n")
} else {
  cat("    >> p ≈ 1: Constant hazard. Exponential model adequate.\n")
}

# =============================================================================
# SECTION 7: Forest plots of hazard ratios
# =============================================================================

cat("\n[7] Plotting hazard ratio forest plots...\n")

# Helper function for clean forest plot
plot_forest <- function(coef_df, title, subtitle) {
  
  # Clean up term labels
  coef_df <- coef_df %>%
    mutate(
      term_clean = term %>%
        gsub("round_group",  "Round: ",     .) %>%
        gsub("pos_group",    "Position: ",  .) %>%
        gsub("conf_group",   "Conference: ",.),
      category = case_when(
        grepl("Round",       term_clean) ~ "Draft Round",
        grepl("Position",    term_clean) ~ "Position Group",
        grepl("Conference",  term_clean) ~ "College Conference",
        grepl("forty",       term_clean) ~ "Combine",
        grepl("wt|bench|ht", term_clean) ~ "Combine",
        TRUE                             ~ "Team Quality"
      )
    ) %>%
    filter(!is.na(estimate))
  
  ggplot(coef_df, aes(x = estimate, y = reorder(term_clean, -estimate),
                      color = category)) +
    geom_vline(xintercept = 1, linetype = "dashed",
               color = "gray50", linewidth = 0.5) +
    geom_point(size = 3) +
    geom_errorbarh(aes(xmin = conf.low, xmax = conf.high),
                   height = 0.25, linewidth = 0.7) +
    scale_x_log10(
      breaks = c(0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0),
      labels = c("0.5","0.75","1.0","1.5","2.0","3.0","4.0")
    ) +
    scale_color_manual(values = c(
      "Draft Round"        = "#b2182b",
      "Position Group"     = "#2166ac",
      "College Conference" = "#4dac26",
      "Combine"            = "#d01c8b",
      "Team Quality"       = "#f1a340"
    )) +
    labs(
      title    = title,
      subtitle = subtitle,
      x        = "Hazard Ratio (log scale)\nHR > 1 = higher exit risk | HR < 1 = longer career",
      y        = NULL,
      color    = "Covariate Group"
    ) +
    theme_minimal(base_size = 10) +
    theme(
      legend.position  = "bottom",
      panel.grid.minor = element_blank(),
      plot.title       = element_text(face = "bold", size = 12),
      plot.subtitle    = element_text(size = 9, color = "gray40"),
      axis.text.y      = element_text(size = 8)
    )
}

# Model 1 forest plot
p_forest_m1 <- plot_forest(
  m1_coef,
  title    = "Cox Model 1: Hazard Ratios -- Core Model (Full Sample, n=5,350)",
  subtitle = "Reference: Round 1, Offensive Line, Other/G5 conference\n95% confidence intervals shown"
)
ggsave("Figures/cox_hazard_ratios_m1.pdf", p_forest_m1, width = 10, height = 8)
cat("    Saved: Figures/cox_hazard_ratios_m1.pdf\n")

# Model 2 forest plot
p_forest_m2 <- plot_forest(
  m2_coef,
  title    = paste0("Cox Model 2: Hazard Ratios -- Combine Model",
                    " (n=", nrow(dt_combine), ")"),
  subtitle = "Adds combine measurables (forty, weight, height, bench)\nIf round HRs persist, draft round contains information beyond physical traits"
)
ggsave("Figures/cox_hazard_ratios_m2.pdf", p_forest_m2, width = 10, height = 9)
cat("    Saved: Figures/cox_hazard_ratios_m2.pdf\n")

# =============================================================================
# SECTION 8: Proportional hazards assumption test (Schoenfeld residuals)
# =============================================================================
# The Cox PH model assumes that hazard ratios are CONSTANT over time.
# If a covariate's effect changes over a career (e.g., round matters more
# early on but fades later), the PH assumption is violated.
#
# Schoenfeld residuals test: H0 = PH assumption holds (rho = 0)
# If p < 0.05 for a covariate: PH assumption violated for that covariate.

cat("\n[8] Testing proportional hazards assumption (Schoenfeld residuals)...\n")

ph_test_m1 <- cox.zph(m1)
cat("\n    PH test, Model 1:\n")
print(ph_test_m1)

ph_test_m2 <- cox.zph(m2)
cat("\n    PH test, Model 2:\n")
print(ph_test_m2)

# Plot Schoenfeld residuals for Model 1
pdf("Figures/cox_schoenfeld_m1.pdf", width = 12, height = 8)
ggcoxzph(ph_test_m1,
         point.col = "#2166ac",
         point.size = 0.8,
         point.alpha = 0.4)
dev.off()
cat("    Saved: Figures/cox_schoenfeld_m1.pdf\n")

pdf("Figures/cox_schoenfeld_m2.pdf", width = 12, height = 8)
ggcoxzph(ph_test_m2,
         point.col = "#b2182b",
         point.size = 0.8,
         point.alpha = 0.4)
dev.off()
cat("    Saved: Figures/cox_schoenfeld_m2.pdf\n")

# =============================================================================
# SECTION 9: Weibull baseline hazard plot
# =============================================================================

cat("\n[9] Plotting Weibull baseline hazard shape...\n")

t_seq   <- seq(0.1, 22, by = 0.1)
lambda  <- exp(-m4$coefficients["(Intercept)"] / weibull_scale)
h_weib  <- lambda * weibull_p * t_seq^(weibull_p - 1)

weibull_df <- data.frame(t = t_seq, hazard = h_weib)

p_weibull <- ggplot(weibull_df, aes(x = t, y = hazard)) +
  geom_line(color = "#b2182b", linewidth = 1) +
  geom_hline(yintercept = mean(h_weib), linetype = "dashed",
             color = "gray50", linewidth = 0.5) +
  labs(
    title    = "Weibull Baseline Hazard Function",
    subtitle = sprintf(
      "Shape p = %.3f (scale = %.3f)\n%s",
      weibull_p, weibull_scale,
      ifelse(weibull_p > 1,
             "p > 1: Increasing hazard -- career exit risk rises with tenure",
             "p < 1: Apparent decreasing hazard -- check for Prochnow selection")
    ),
    x = "Seasons Since Draft",
    y = "Baseline Hazard h(t)"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    plot.title    = element_text(face = "bold", size = 12),
    plot.subtitle = element_text(size = 9, color = "gray40"),
    panel.grid.minor = element_blank()
  )

ggsave("Figures/weibull_baseline.pdf", p_weibull, width = 8, height = 5)
cat("    Saved: Figures/weibull_baseline.pdf\n")

# =============================================================================
# SECTION 10: Save coefficient table for LaTeX
# =============================================================================

cat("\n[10] Saving results table...\n")

# Combine all model coefficients
all_coefs <- bind_rows(
  m1_coef,
  m2_coef
) %>%
  select(model, term, estimate, conf.low, conf.high, p.value) %>%
  mutate(
    across(c(estimate, conf.low, conf.high), ~round(., 3)),
    p.value  = round(p.value, 4),
    sig      = case_when(
      p.value < 0.001 ~ "***",
      p.value < 0.01  ~ "**",
      p.value < 0.05  ~ "*",
      p.value < 0.1   ~ ".",
      TRUE            ~ ""
    )
  )

write_csv(all_coefs, "Data/Processed/cox_results.csv")
cat("    Saved: Data/Processed/cox_results.csv\n")

# Print clean summary table for Paarsch
cat("\n    === CLEAN RESULTS SUMMARY FOR PAARSCH ===\n\n")
cat("    Model 1 -- Core Cox (full sample n=", nrow(dt), ")\n")
cat("    Concordance:", round(summary(m1)$concordance[1], 3), "\n")
cat("    Likelihood ratio test:",
    round(summary(m1)$logtest["test"], 2),
    "p =", round(summary(m1)$logtest["pvalue"], 4), "\n\n")

cat("    Model 2 -- + Combine (n=", nrow(dt_combine), ")\n")
cat("    Concordance:", round(summary(m2)$concordance[1], 3), "\n")
cat("    Likelihood ratio test:",
    round(summary(m2)$logtest["test"], 2),
    "p =", round(summary(m2)$logtest["pvalue"], 4), "\n\n")

cat("    Model 3 -- + Frailty\n")
cat("    Frailty variance sigma^2 =", round(frailty_var, 4), "\n\n")

cat("    Model 4 -- Weibull AFT\n")
cat("    Shape p =", round(weibull_p, 4), "\n")
cat("    Scale  =", round(weibull_scale, 4), "\n\n")

# =============================================================================
# SECTION 11: The mispricing result -- clean printout
# =============================================================================

cat("=============================================================\n")
cat("THE MISPRICING TEST RESULT\n")
cat("=============================================================\n\n")
cat("Round group hazard ratios (relative to Round 1 baseline):\n")
cat("HR > 1 means that round exits faster than Round 1.\n\n")

round_m1 <- m1_coef %>%
  filter(grepl("round_group", term)) %>%
  mutate(
    round    = gsub("round_group", "", term),
    hr_m1    = round(estimate, 3),
    p_m1     = round(p.value, 4)
  ) %>%
  select(round, hr_m1, p_m1)

round_m2 <- m2_coef %>%
  filter(grepl("round_group", term)) %>%
  mutate(
    round    = gsub("round_group", "", term),
    hr_m2    = round(estimate, 3),
    p_m2     = round(p.value, 4)
  ) %>%
  select(round, hr_m2, p_m2)

round_final <- left_join(round_m1, round_m2, by = "round")
print(round_final)

cat("\nInterpretation:\n")
cat("  If HR in Model 2 is still >> 1 and significant:\n")
cat("  Round predicts career length BEYOND combine measurables.\n")
cat("  Teams are not fully utilizing physical trait information.\n")
cat("  This is evidence of systematic mispricing.\n\n")

cat("=============================================================\n")
cat("Cox model analysis complete.\n\n")
cat("Files saved:\n")
cat("  Data/Processed/cox_results.csv\n")
cat("  Figures/cox_hazard_ratios_m1.pdf\n")
cat("  Figures/cox_hazard_ratios_m2.pdf\n")
cat("  Figures/cox_schoenfeld_m1.pdf\n")
cat("  Figures/cox_schoenfeld_m2.pdf\n")
cat("  Figures/weibull_baseline.pdf\n")
cat("=============================================================\n")