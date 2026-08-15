# fig_value_floor_vs_market.R
# Revealed-preference value floor vs what the market pays, one point per
# position, each position a distinct color with a legend. White point
# borders keep the near-identical OL and DL points readable where they
# overlap.
#
# Slide: Figures/value_floor_vs_market.pdf

setwd("~/Desktop/CAPSTONE")          # adjust if your project path differs
dir.create("Figures", showWarnings = FALSE)
suppressMessages(library(ggplot2))

d <- data.frame(
  pos   = c("QB", "OL", "DL", "WR/TE", "LB", "DB", "RB/FB", "ST"),
  index = c(2.11, 1.07, 1.08, 0.94, 0.91, 0.82, 0.60, 0.48),
  floor = c(0.074, 0.032, 0.032, 0.027, 0.026, 0.025, 0.020, 0.015)
)
# DL is drawn after OL above so its color sits on top where they nearly coincide
# legend order: by market value index, high to low
d$pos <- factor(d$pos, levels = c("QB", "DL", "OL", "WR/TE",
                                  "LB", "DB", "RB/FB", "ST"))

# colorblind-safe, projector-readable palette (Okabe-Ito, no pure yellow)
pal <- c("QB"    = "#D55E00",  # vermillion
         "DL"    = "#0072B2",  # blue
         "OL"    = "#009E73",  # green
         "WR/TE" = "#CC79A7",  # purple
         "LB"    = "#E69F00",  # orange
         "DB"    = "#56B4E9",  # sky blue
         "RB/FB" = "#000000",  # black
         "ST"    = "#999999")  # grey

p <- ggplot(d, aes(x = index, y = floor)) +
  geom_smooth(method = "lm", se = FALSE, color = "grey75",
              linewidth = 0.8, formula = y ~ x) +
  geom_point(aes(fill = pos), shape = 21, size = 6, stroke = 0.6, color = "white") +
  annotate("text", x = 0.42, y = 0.073,
           label = "Spearman rank correlation = 0.976",
           hjust = 0, size = 4.6, color = "grey20") +
  scale_fill_manual(values = pal, name = "Position") +
  scale_x_continuous(limits = c(0.35, 2.30)) +
  scale_y_continuous(limits = c(0.008, 0.082)) +
  labs(title = "Revealed-preference floors recover the market",
       subtitle = "One point per position; the model is never shown a price",
       x = "Market value index (mean cap share, indexed to the mean)",
       y = "Fitted value floor (share of the cap)") +
  guides(fill = guide_legend(override.aes = list(size = 5))) +
  theme_minimal(base_size = 16) +
  theme(plot.title = element_text(face = "bold", size = 17),
        plot.subtitle = element_text(color = "grey30", size = 13),
        panel.grid.minor = element_blank(),
        axis.text = element_text(color = "grey15"),
        axis.title = element_text(size = 14),
        legend.title = element_text(face = "bold", size = 13),
        legend.text = element_text(size = 12),
        legend.position = "right")

pdf("Figures/value_floor_vs_market.pdf", width = 7.6, height = 5.2, useDingbats = FALSE)
print(p); dev.off()
cat("wrote Figures/value_floor_vs_market.pdf\n")
