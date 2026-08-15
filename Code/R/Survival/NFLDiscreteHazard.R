# =============================================================================
# NFLDiscreteHazard.R
# NFL Career Duration -- Discrete-Time Hazard Model
# 
# Framework:
#
#   log(theta_t / (1 - theta_t)) = x_t * beta
#
#   where x_t = {u_t, v_t, w_t}
#     u_t = year-in-league dummies (allow baseline hazard to vary freely)
#     v_t = pre-draft fixed characteristics (round, pick, position, combine)
#     w_t = time-varying career events (injuries, prior performance)
#
#   At each year t, the player either:
#     exits  (exit = 1) with probability theta_t
#     stays  (exit = 0) with probability 1 - theta_t
#
#   This is a sequence of logistic regressions -- exactly what Paarsch
#   described in sta 04/13 with the Amazon shipping example.
#
# RELATIONSHIP TO COX MODEL:
#   The discrete-time logit model is the grouped-time approximation to
#   the Cox proportional hazard model. As the time intervals shrink to
#   zero they become identical. The advantage of discrete-time is that
#   time-varying covariates (w_t) are natural -- each row gets its own
#   covariate values for that specific year.
#
# USAGE:
#   Rscript NFLDiscreteHazard.R
#
# OUTPUT:
#   Figures/dth_heisman_survival.pdf     -- proof of concept: Heisman survival
#   Figures/dth_baseline_hazard.pdf      -- estimated baseline theta_t by year
#   Figures/dth_round_effects.pdf        -- round effects from discrete-time model
#   Figures/dth_vs_cox_comparison.pdf    -- compare DT logit vs Cox HR estimates
#   Data/Processed/dth_results.csv    -- full coefficient table
# =============================================================================

library(survival)
library(ggplot2)
library(dplyr)
library(readr)
library(tidyr)
library(broom)
library(scales)

dir.create("Figures", showWarnings = FALSE)

cat("=============================================================\n")
cat("NFL Career Duration -- Discrete-Time Hazard Model\n")
cat("Framework: log(theta_t/(1-theta_t)) = x_t * beta\n")
cat("=============================================================\n\n")

# =============================================================================
# SECTION 1: Load person-year data
# =============================================================================

cat("[1] Loading person-year data...\n")

py       <- read_csv("Data/Processed/person_year_full.csv",
                     show_col_types = FALSE)
py_heis  <- read_csv("Data/Processed/person_year_heisman.csv",
                     show_col_types = FALSE)

cat(sprintf("    Full sample:    %d rows, %d players\n",
            nrow(py), n_distinct(py$pfr_player_id)))
cat(sprintf("    Heisman sample: %d rows, %d players\n",
            nrow(py_heis), n_distinct(py_heis$player_name)))

# =============================================================================
# SECTION 2: Prepare covariates
# =============================================================================

cat("\n[2] Preparing covariates...\n")

py <- py %>%
  mutate(
    # Reference categories: Round 1, OL, Other/G5, t=1
    round_group = factor(round_group,
      levels = c("R1","R2","R3","R45","R67")),
    pos_group   = factor(pos_group,
      levels = c("OL","QB","RB_FB","WR_TE","DL","LB","DB","ST","Other")),
    conf_group  = factor(conf_group,
      levels = c("Other/G5","SEC","Big Ten","ACC",
                 "Big 12","Pac-10/12","Big East","Unknown")),

    # Year in league as factor (t=1 is reference, absorbed into intercept)
    t_factor = factor(pmin(t, 20))
  )

py_heis <- py_heis %>%
  mutate(
    position = factor(position,
      levels = c("QB","RB","WR","TE","OL","DE","CB","LB","DT")),
    heisman_finish = factor(heisman_finish, levels = c(1,2,3,4)),
    t_factor = factor(pmin(t, 15))
  )

# =============================================================================
# SECTION 3: PROOF OF CONCEPT -- Heisman winners discrete-time model
# =============================================================================

cat("\n[3] PROOF OF CONCEPT: Heisman discrete-time model...\n")
cat("    (Following Paarsch May 21: start with ~50 Heisman winners)\n\n")

# Model H1: baseline + year dummies only (pure duration dependence)
mH1 <- glm(
  exit ~ t_factor,
  data   = py_heis %>% filter(!is.na(exit)),
  family = binomial(link = "logit")
)

cat("    Model H1: Baseline hazard (year dummies only)\n")
cat(sprintf("    n = %d, deviance = %.1f\n",
            nrow(model.frame(mH1)), deviance(mH1)))

# Model H2: + position + draft pick
mH2 <- glm(
  exit ~ t_factor + position + log_pick,
  data   = py_heis %>% filter(!is.na(exit), !is.na(log_pick)),
  family = binomial(link = "logit")
)

cat("\n    Model H2: + position + log(pick)\n")
cat(sprintf("    n = %d, AIC = %.1f\n", nrow(model.frame(mH2)), AIC(mH2)))

# Model H3: + heisman_finish (does finishing 2nd vs 1st predict career length?)
mH3 <- glm(
  exit ~ t_factor + position + log_pick + heisman_finish,
  data   = py_heis %>%
    filter(!is.na(exit), !is.na(log_pick), !is.na(heisman_finish)),
  family = binomial(link = "logit")
)

cat("\n    Model H3: + heisman_finish (does award rank predict career?)\n")
cat(sprintf("    n = %d, AIC = %.1f\n", nrow(model.frame(mH3)), AIC(mH3)))
h3_rows <- rownames(summary(mH3)$coefficients)
h3_keep <- h3_rows[grepl("heisman_finish|log_pick|position", h3_rows)]
if (length(h3_keep) > 0) {
  cat("\n    Key coefficients (H3):\n")
  print(round(summary(mH3)$coefficients[h3_keep,,drop=FALSE], 4))
}
cat(sprintf("\n    Heisman finish 2nd OR: %.3f | finish 3rd OR: %.3f\n",
            exp(coef(mH3)["heisman_finish2"]),
            exp(coef(mH3)["heisman_finish3"])))
# Print position and log_pick coefficients (use available names only)
m2_rows <- rownames(summary(mH2)$coefficients)
keep    <- m2_rows[grepl("log_pick|position", m2_rows)]
if (length(keep) > 0) print(summary(mH2)$coefficients[keep,,drop=FALSE])

# Baseline survival curve for Heisman winners
# S(t) = product_{tau=1}^{t} (1 - theta_tau)
heis_baseline <- py_heis %>%
  group_by(t) %>%
  summarise(
    n_at_risk = n(),
    n_exit    = sum(exit, na.rm=TRUE),
    theta_hat = n_exit / n_at_risk,   # empirical exit probability
    .groups = "drop"
  ) %>%
  filter(n_at_risk >= 3) %>%
  arrange(t) %>%
  mutate(
    S_hat = cumprod(1 - theta_hat)    # product-limit estimator
  )

cat("\n    Heisman baseline survival (empirical):\n")
print(heis_baseline %>% select(t, n_at_risk, theta_hat, S_hat) %>%
      mutate(across(c(theta_hat, S_hat), ~round(., 3))))

# Plot Heisman survival curve
p_heis_surv <- ggplot(heis_baseline, aes(x = t, y = S_hat)) +
  geom_step(color = "#b2182b", linewidth = 1.2) +
  geom_point(color = "#b2182b", size = 2) +
  geom_hline(yintercept = 0.5, linetype = "dashed",
             color = "gray50", linewidth = 0.5) +
  annotate("text", x = 14, y = 0.52, label = "50% survival",
           color = "gray40", size = 3) +
  scale_x_continuous(breaks = 1:20) +
  scale_y_continuous(labels = percent_format(), limits = c(0, 1)) +
  labs(
    title    = "Heisman Trophy Winners: NFL Career Survival Curve (1970-2023)",
    subtitle = paste0(
      "Proof of concept (n = ", n_distinct(py_heis$player_name),
      " winners, ", nrow(py_heis), " player-seasons)\n",
      "Product-limit estimator: S(t) = prod_{tau=1}^{t} (1 - theta_tau)"
    ),
    x = "Years in NFL Since Draft",
    y = "Probability of Still Being in League"
  ) +
  theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold"))

ggsave("Figures/dth_heisman_survival.pdf", p_heis_surv, width = 9, height = 5)
cat("\n    Saved: Figures/dth_heisman_survival.pdf\n")

# Heisman survival by position
# With finalists we now have enough WRs too
heis_by_pos <- py_heis %>%
  filter(position %in% c("QB","RB","WR")) %>%
  group_by(position, t) %>%
  summarise(n = n(), exits = sum(exit, na.rm=TRUE), .groups="drop") %>%
  filter(n >= 3) %>%
  group_by(position) %>%
  arrange(t) %>%
  mutate(S_hat = cumprod(1 - exits/n))

p_heis_pos <- ggplot(heis_by_pos, aes(x = t, y = S_hat, color = position)) +
  geom_step(linewidth = 1) +
  scale_color_manual(values = c("QB" = "#2166ac", "RB" = "#d73027",
                                 "WR" = "#4dac26")) +
  scale_y_continuous(labels = percent_format(), limits = c(0, 1)) +
  scale_x_continuous(breaks = 1:20) +
  labs(
    title    = "Heisman Winners: QB vs RB Career Survival",
    subtitle = "QBs historically outlast RBs in the NFL",
    x = "Years in NFL", y = "Survival Probability", color = "Position"
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom",
        plot.title = element_text(face = "bold"))

ggsave("Figures/dth_heisman_by_position.pdf", p_heis_pos, width = 8, height = 5)
cat("    Saved: Figures/dth_heisman_by_position.pdf\n")

# =============================================================================
# SECTION 4: FULL SAMPLE -- Discrete-time logit models
# =============================================================================

cat("\n[4] Full sample discrete-time models...\n")

# Model DT1: Core model -- year dummies + round + position + conference
# This is the discrete-time analog of Cox Model 1
# The t_factor dummies play the role of the non-parametric baseline hazard h_0(t)

cat("    Model DT1: Year dummies + round + position + conference\n")
cat("    (Discrete-time analog of Cox Model 1)\n")

mDT1 <- glm(
  exit ~ t_factor + round_group + pos_group + conf_group +
    team_prior_win_pct_std,
  data   = py %>% filter(!is.na(team_prior_win_pct_std)),
  family = binomial(link = "logit")
)

cat(sprintf("    n = %d, AIC = %.1f\n",
            nrow(model.frame(mDT1)), AIC(mDT1)))
print(summary(mDT1)$coefficients[
  grep("round_group", rownames(summary(mDT1)$coefficients)), ,
  drop = FALSE
])

# Model DT2: + combine measurables (mispricing test in discrete time)
cat("\n    Model DT2: + combine measurables\n")
cat("    (Discrete-time mispricing test -- analog of Cox Model 2)\n")

mDT2 <- glm(
  exit ~ t_factor + round_group + pos_group + conf_group +
    team_prior_win_pct_std + forty_std + wt_std,
  data   = py %>%
    filter(!is.na(team_prior_win_pct_std),
           !is.na(forty_std), !is.na(wt_std)),
  family = binomial(link = "logit")
)

cat(sprintf("    n = %d, AIC = %.1f\n",
            nrow(model.frame(mDT2)), AIC(mDT2)))

# Model DT3: + log(pick) replacing round dummies
# More continuous specification -- Paarsch's suggested improvement
cat("\n    Model DT3: log(pick) instead of round dummies\n")
cat("    (Continuous pick-number specification)\n")

mDT3 <- glm(
  exit ~ t_factor + log_pick_std + pos_group + conf_group +
    team_prior_win_pct_std,
  data   = py %>% filter(!is.na(log_pick_std),
                          !is.na(team_prior_win_pct_std)),
  family = binomial(link = "logit")
)

cat(sprintf("    n = %d, AIC = %.1f\n",
            nrow(model.frame(mDT3)), AIC(mDT3)))
cat(sprintf("    log(pick) coefficient: %.4f (OR = %.3f, p = %.4f)\n",
            coef(mDT3)["log_pick_std"],
            exp(coef(mDT3)["log_pick_std"]),
            summary(mDT3)$coefficients["log_pick_std", "Pr(>|z|)"]))

# Model DT4: + injury flag (w_t time-varying covariate)
# Only available for 2009+ cohorts
cat("\n    Model DT4: + injury flag (w_t time-varying covariate)\n")
cat("    (Adds Paarsch's w_t vector -- available 2009+ only)\n")

py_inj <- py %>%
  filter(!is.na(injured_flag),
         !is.na(team_prior_win_pct_std))

if (nrow(py_inj) > 100) {
  mDT4 <- glm(
    exit ~ t_factor + round_group + pos_group + conf_group +
      team_prior_win_pct_std + injured_flag,
    data   = py_inj,
    family = binomial(link = "logit")
  )
  cat(sprintf("    n = %d, AIC = %.1f\n",
              nrow(model.frame(mDT4)), AIC(mDT4)))
  cat(sprintf("    Injury flag OR = %.3f (p = %.4f)\n",
              exp(coef(mDT4)["injured_flag"]),
              summary(mDT4)$coefficients["injured_flag","Pr(>|z|)"]))
} else {
  cat("    [SKIP] Insufficient injury data\n")
  mDT4 <- NULL
}

# =============================================================================
# SECTION 5: Baseline hazard plot (theta_t over career tenure)
# =============================================================================

cat("\n[5] Plotting estimated baseline hazard...\n")

# Extract the baseline exit probability theta_t from year dummies
# At the reference category values (Round 1, OL, Other/G5)
# theta_t = logistic(intercept + t_dummy_coef)

coefs   <- coef(mDT1)
t_coefs <- coefs[grep("t_factor", names(coefs))]

# Build baseline: t=1 is the reference
baseline_df <- data.frame(
  t        = 1:20,
  log_odds = c(
    coefs["(Intercept)"],
    coefs["(Intercept)"] + t_coefs
  )[1:20]
) %>%
  mutate(
    theta_t = 1 / (1 + exp(-log_odds)),
    S_t     = cumprod(1 - theta_t)
  )

p_baseline <- ggplot(baseline_df, aes(x = t)) +
  geom_col(aes(y = theta_t), fill = "#2166ac", alpha = 0.7, width = 0.7) +
  geom_line(aes(y = S_t), color = "#b2182b", linewidth = 1, linetype = "dashed") +
  scale_y_continuous(labels = percent_format(), limits = c(0, 1)) +
  scale_x_continuous(breaks = 1:20) +
  labs(
    title    = "Estimated Baseline Exit Probability by Year in League",
    subtitle = paste0(
      "Bars = theta_t (exit probability at year t, Round 1 / OL reference)\n",
      "Red dashed line = implied survival curve S(t)"
    ),
    x = "Year in NFL (t)",
    y = "Probability"
  ) +
  theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold"))

ggsave("Figures/dth_baseline_hazard.pdf", p_baseline, width = 10, height = 5)
cat("    Saved: Figures/dth_baseline_hazard.pdf\n")

# =============================================================================
# SECTION 6: Round effects -- odds ratios from discrete-time model
# =============================================================================

cat("\n[6] Plotting round effects (odds ratios)...\n")

round_or <- broom::tidy(mDT1, exponentiate = TRUE, conf.int = TRUE) %>%
  filter(grepl("round_group", term)) %>%
  mutate(
    round = gsub("round_group", "", term),
    round = factor(round, levels = c("R2","R3","R45","R67"))
  )

p_round <- ggplot(round_or, aes(x = estimate, y = round)) +
  geom_vline(xintercept = 1, linetype = "dashed",
             color = "gray50", linewidth = 0.5) +
  geom_point(color = "#b2182b", size = 3.5) +
  geom_errorbarh(aes(xmin = conf.low, xmax = conf.high),
                 height = 0.25, linewidth = 0.8, color = "#b2182b") +
  scale_x_log10(breaks = c(0.5, 1, 1.5, 2, 3, 4, 5),
                labels = c("0.5","1.0","1.5","2.0","3.0","4.0","5.0")) +
  labs(
    title    = "Discrete-Time Logit: Draft Round Odds Ratios",
    subtitle = paste0(
      "Reference: Round 1\n",
      "OR > 1 = higher annual exit probability relative to Round 1"
    ),
    x = "Odds Ratio (log scale)",
    y = "Draft Round Group"
  ) +
  theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold"))

ggsave("Figures/dth_round_effects.pdf", p_round, width = 8, height = 4)
cat("    Saved: Figures/dth_round_effects.pdf\n")

cat("\n    Round odds ratios from DT model:\n")
print(round_or[, c("round","estimate","conf.low","conf.high","p.value")] %>%
      mutate(across(where(is.numeric), ~round(., 3))))

# =============================================================================
# SECTION 7: Compare DT logit vs Cox hazard ratios
# =============================================================================

cat("\n[7] Comparing DT logit OR vs Cox HR...\n")

# Reload Cox results if available
cox_path <- "Data/Processed/cox_results.csv"
if (file.exists(cox_path)) {
  cox_res <- read_csv(cox_path, show_col_types = FALSE) %>%
    filter(model == "M1_core", grepl("round_group", term)) %>%
    mutate(
      round = gsub("round_group", "", term),
      model_type = "Cox PH (continuous time)"
    ) %>%
    select(round, HR = estimate, lower = conf.low, upper = conf.high, model_type)

  dt_res <- round_or %>%
    mutate(model_type = "Discrete-Time Logit") %>%
    select(round, HR = estimate, lower = conf.low,
           upper = conf.high, model_type)

  compare <- bind_rows(cox_res, dt_res) %>%
    mutate(round = factor(round,
      levels = c("R2","R3","R45","R67","Round 2","Round 3",
                 "Rounds 4-5","Rounds 6-7")))

  p_compare <- ggplot(compare,
                      aes(x = HR, y = round,
                          color = model_type, shape = model_type)) +
    geom_vline(xintercept = 1, linetype = "dashed",
               color = "gray50", linewidth = 0.5) +
    geom_point(size = 3,
               position = position_dodge(width = 0.5)) +
    geom_errorbarh(aes(xmin = lower, xmax = upper),
                   height = 0.2, linewidth = 0.7,
                   position = position_dodge(width = 0.5)) +
    scale_x_log10() +
    scale_color_manual(values = c(
      "Cox PH (continuous time)" = "#2166ac",
      "Discrete-Time Logit"      = "#b2182b"
    )) +
    labs(
      title    = "Cox PH vs Discrete-Time Logit: Round Effects Comparison",
      subtitle = "Both models tell the same story -- DT logit accommodates time-varying covariates",
      x = "Hazard/Odds Ratio (log scale)",
      y = "Round Group",
      color = "Model", shape = "Model"
    ) +
    theme_minimal(base_size = 11) +
    theme(legend.position = "bottom",
          plot.title = element_text(face = "bold"))

  ggsave("Figures/dth_vs_cox_comparison.pdf", p_compare, width = 9, height = 5)
  cat("    Saved: Figures/dth_vs_cox_comparison.pdf\n")
} else {
  cat("    [SKIP] cox_results.csv not found\n")
}

# =============================================================================
# SECTION 8: Save results table
# =============================================================================

cat("\n[8] Saving results...\n")

dth_results <- bind_rows(
  broom::tidy(mDT1, exponentiate=TRUE, conf.int=TRUE) %>%
    mutate(model="DT1_core"),
  broom::tidy(mDT2, exponentiate=TRUE, conf.int=TRUE) %>%
    mutate(model="DT2_combine"),
  broom::tidy(mDT3, exponentiate=TRUE, conf.int=TRUE) %>%
    mutate(model="DT3_logpick")
) %>%
  filter(!grepl("t_factor", term)) %>%
  select(model, term, OR=estimate, conf.low, conf.high, p.value) %>%
  mutate(across(c(OR, conf.low, conf.high), ~round(., 3)),
         p.value = round(p.value, 4))

write_csv(dth_results, "Data/Processed/dth_results.csv")
cat("    Saved: Data/Processed/dth_results.csv\n")

# =============================================================================
# FINAL SUMMARY
# =============================================================================

cat("\n=============================================================\n")
cat("DISCRETE-TIME HAZARD MODEL COMPLETE\n\n")

cat("Heisman finalists proof of concept:\n")
cat(sprintf("  Players: %d | Player-seasons: %d\n",
            n_distinct(py_heis$player_name), nrow(py_heis)))
cat(sprintf("  (Winners: %d | Runners-up: %d | 3rd place: %d)\n",
            sum(py_heis$heisman_finish == 1, na.rm=TRUE),
            sum(py_heis$heisman_finish == 2, na.rm=TRUE),
            sum(py_heis$heisman_finish == 3, na.rm=TRUE)))

cat("\nFull sample models:\n")
cat(sprintf("  DT1 (core):      n=%-6d  AIC=%.0f\n",
            nrow(model.frame(mDT1)), AIC(mDT1)))
cat(sprintf("  DT2 (+combine):  n=%-6d  AIC=%.0f\n",
            nrow(model.frame(mDT2)), AIC(mDT2)))
cat(sprintf("  DT3 (log pick):  n=%-6d  AIC=%.0f\n",
            nrow(model.frame(mDT3)), AIC(mDT3)))

cat("\nRound odds ratios -- DT1 (analog of Cox M1 HR):\n")
print(round_or[, c("round","estimate","p.value")] %>%
      mutate(across(where(is.numeric), ~round(., 3))))

cat("\nFiles saved:\n")
cat("  Data/Processed/person_year_full.csv\n")
cat("  Data/Processed/person_year_heisman.csv\n")
cat("  Data/Processed/dth_results.csv\n")
cat("  Figures/dth_heisman_survival.pdf\n")
cat("  Figures/dth_heisman_by_position.pdf\n")
cat("  Figures/dth_baseline_hazard.pdf\n")
cat("  Figures/dth_round_effects.pdf\n")
cat("  Figures/dth_vs_cox_comparison.pdf\n")
cat("=============================================================\n")
