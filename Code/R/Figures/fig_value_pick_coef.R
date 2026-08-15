# fig_value_pick_coef.R
# The pick percentile coefficient on player value, one row per pay measure.
# Every point sits left of zero: a later pick means a lower sustained share
# of the cap than position, pick slot, and combine explain. The skill-only
# cap-share point (production controlled) is shown to make the point that
# the result survives the production control.
#
# The three full-sample numbers are read straight from your saved value-floor
# outputs (results_cap.txt, results_apy.txt, results_gtd.txt) so they are
# exact. The skill-only cap-share value is from the production-controlled
# value run; edit it on the marked line if it ever changes.
#
# Slide: Figures/value_pick_coef.pdf

setwd("~/Desktop/CAPSTONE")          # adjust if your project path differs
dir.create("Figures", showWarnings = FALSE)
suppressMessages(library(ggplot2))

read_pick <- function(path) {
  if (!file.exists(path)) stop(paste("missing file:", path))
  ln  <- readLines(path, warn = FALSE)
  hit <- grep("pick_pct_std", ln, value = TRUE)
  if (length(hit) == 0) stop(paste("no pick_pct_std line found in", path))
  num <- regmatches(hit[1], regexpr("[-+]?[0-9]*\\.[0-9]+", hit[1]))
  as.numeric(num)
}

cap <- read_pick("results_cap.txt")
apy <- read_pick("results_apy.txt")
gtd <- read_pick("results_gtd.txt")
cap_skill <- -0.0058           # <-- skill-only cap share, production controlled

cat(sprintf("parsed pick coefficients: cap=%.4f  apy=%.4f  gtd=%.4f  cap_skill=%.4f\n",
            cap, apy, gtd, cap_skill))

d <- data.frame(
  measure = c("Cap share",
              "Annual pay share (APY)",
              "Guaranteed-money share",
              "Cap share, skill only\n(production controlled)"),
  coef = c(cap, apy, gtd, cap_skill),
  grp  = c("Full sample, observable controls",
           "Full sample, observable controls",
           "Full sample, observable controls",
           "Skill only, with production")
)
d$measure <- factor(d$measure, levels = rev(d$measure))   # cap share on top
d$grp <- factor(d$grp, levels = c("Full sample, observable controls",
                                  "Skill only, with production"))

cols <- c("Full sample, observable controls" = "#0072B2",
          "Skill only, with production"       = "#D55E00")

p <- ggplot(d, aes(x = coef, y = measure, color = grp)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey45") +
  geom_segment(aes(x = 0, xend = coef, y = measure, yend = measure),
               color = "grey80", linewidth = 0.7) +
  geom_point(size = 5) +
  geom_text(aes(label = sprintf("%.4f", coef)),
            hjust = 1.25, vjust = -0.8, size = 4.3, show.legend = FALSE) +
  scale_color_manual(values = cols, name = NULL) +
  scale_x_continuous(limits = c(min(d$coef) * 1.45, 0.004)) +
  labs(title = "Earlier picks are paid more than the observables justify",
       subtitle = "Pick percentile coefficient on player value; negative for every pay measure",
       x = "Pick coefficient on value (left of zero = earlier picks paid more)",
       y = NULL) +
  theme_minimal(base_size = 15) +
  theme(legend.position = "bottom", legend.text = element_text(size = 12),
        panel.grid.major.y = element_blank(),
        plot.title = element_text(face = "bold", size = 15.5),
        plot.subtitle = element_text(color = "grey30", size = 12),
        axis.text.y = element_text(color = "grey10", size = 12),
        axis.text.x = element_text(color = "grey15"))

pdf("Figures/value_pick_coef.pdf", width = 8.0, height = 4.2, useDingbats = FALSE)
print(p); dev.off()
cat("wrote Figures/value_pick_coef.pdf\n")
