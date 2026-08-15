# fig_production_robustness.R
# Pick percentile odds ratio before and after adding on-field production,
# full sample and skill-position-only sample. 95% intervals.
# Values from the duration runs (pick_pct_std estimate and SE).
#
# Slide: Figures/production_robustness.pdf

setwd("~/Desktop/CAPSTONE")          # adjust if your project path differs
dir.create("Figures", showWarnings = FALSE)
suppressMessages(library(ggplot2))

d <- data.frame(
  sample = c("Full sample", "Full sample", "Skill only", "Skill only"),
  spec   = c("Controls only", "With production",
             "Controls only", "With production"),
  est    = c(0.4383, 0.3928, 0.4751, 0.2521),
  se     = c(0.0210, 0.0214, 0.0365, 0.0399)
)
d$OR <- exp(d$est); d$lo <- exp(d$est - 1.96*d$se); d$hi <- exp(d$est + 1.96*d$se)
d$sample <- factor(d$sample, levels = c("Skill only", "Full sample"))
d$spec   <- factor(d$spec,   levels = c("Controls only", "With production"))

w <- data.frame(
  sample = factor(c("Skill only", "Full sample"),
                  levels = c("Skill only", "Full sample")),
  x_controls = c(exp(0.4751), exp(0.4383)),
  x_prod     = c(exp(0.2521), exp(0.3928))
)

cols <- c("Controls only" = "#0072B2", "With production" = "#D55E00")

p <- ggplot() +
  geom_vline(xintercept = 1, linetype = "dashed", color = "grey55") +
  geom_segment(data = w,
               aes(x = x_controls, xend = x_prod, y = sample, yend = sample),
               color = "grey65", linewidth = 1.4) +
  geom_errorbarh(data = d, aes(y = sample, xmin = lo, xmax = hi, color = spec),
                 height = 0.12, linewidth = 0.9) +
  geom_point(data = d, aes(x = OR, y = sample, color = spec), size = 5.5) +
  geom_text(data = subset(d, spec == "Controls only"),
            aes(x = OR, y = sample, label = sprintf("%.2f", OR)),
            vjust = -1.5, size = 5, fontface = "bold", color = "#0072B2") +
  geom_text(data = subset(d, spec == "With production"),
            aes(x = OR, y = sample, label = sprintf("%.2f", OR)),
            vjust = 2.4, size = 5, fontface = "bold", color = "#D55E00") +
  scale_color_manual(values = cols, name = NULL) +
  scale_x_continuous(limits = c(0.95, 1.85), breaks = seq(1.0, 1.8, 0.2)) +
  labs(title = "The draft effect survives controlling for production",
       subtitle = "Pick percentile odds ratio, with 95 percent intervals",
       x = "Odds ratio (exit after a season)", y = NULL) +
  theme_minimal(base_size = 16) +
  theme(legend.position = "bottom", legend.text = element_text(size = 14),
        panel.grid.major.y = element_blank(),
        plot.title = element_text(face = "bold", size = 17),
        plot.subtitle = element_text(color = "grey30", size = 13),
        axis.text = element_text(color = "grey15"))

pdf("Figures/production_robustness.pdf", width = 7.6, height = 4.4, useDingbats = FALSE)
print(p); dev.off()
cat("wrote Figures/production_robustness.pdf\n")
