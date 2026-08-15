# surplus_by_slot_figure.R
# Plots expected surplus by draft slot from surplus_by_slot.csv.

library(ggplot2)

setwd("~/Desktop/Capstone")              # adjust if your project path differs
dir.create("Figures", showWarnings = FALSE)

d <- read.csv("Data/Processed/surplus_by_slot.csv", stringsAsFactors = FALSE)

# long form for the two series
long <- data.frame(
  mid_pick = rep(d$mid_pick, 2),
  surplus  = c(d$exp_surplus, d$naive_surplus),
  series   = factor(rep(c("Expected (survival weighted)", "Naive (survivors only)"),
                        each = nrow(d)),
                    levels = c("Expected (survival weighted)", "Naive (survivors only)"))
)

peak <- d[which.max(d$exp_surplus), ]

p <- ggplot(long, aes(x = mid_pick, y = surplus, color = series, linetype = series)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2) +
  geom_vline(xintercept = peak$mid_pick, linetype = "dotted", color = "grey40") +
  annotate("text", x = peak$mid_pick, y = max(long$surplus),
           label = paste0(" "),
           hjust = -0.08, vjust = 1, size = 3.5, color = "grey20") +
  scale_color_manual(values = c("#1b4965", "#9aa0a6")) +
  scale_linetype_manual(values = c("solid", "dashed")) +
  labs(x = "Draft pick (bin midpoint)",
       y = "Expected surplus over rookie contract (share of cap)",
       color = NULL, linetype = NULL,
       title = "Expected surplus value by draft slot",
       subtitle = "Surplus peaks below the top of the draft, the Loser's Curse under the rookie wage scale") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom",
        plot.subtitle = element_text(size = 9, color = "grey30"))

pdf("Figures/surplus_by_slot.pdf", width = 8, height = 5)
print(p)
dev.off()
