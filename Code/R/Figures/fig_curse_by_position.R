# fig_curse_by_position.R
# Loser's Curse by position as a dumbbell: top-of-draft surplus vs peak
# surplus, ordered by curse index. Curse-index labels are aligned in a
# right-hand column so they never overlap the points.
# Reads Data/Processed/curse_by_position.csv (surplus_by_position.py).
#
# Slide: Figures/curse_by_position.pdf

setwd("~/Desktop/CAPSTONE")          # adjust if your project path differs
dir.create("Figures", showWarnings = FALSE)
suppressMessages(library(ggplot2))

ct <- read.csv("Data/Processed/curse_by_position.csv", stringsAsFactors = FALSE)
ct <- ct[is.finite(ct$curse_index), ]          # drop positions with no defined curse (e.g. ST)
ct$pos <- ct$pos_group
ct$pos[ct$pos == "RB_FB"] <- "RB/FB"
ct$pos[ct$pos == "WR_TE"] <- "WR/TE"
ct <- ct[order(ct$curse_index), ]
ct$pos <- factor(ct$pos, levels = ct$pos)

pts <- rbind(
  data.frame(pos = ct$pos, surplus = ct$top_surplus,  type = "Top of draft"),
  data.frame(pos = ct$pos, surplus = ct$peak_surplus, type = "Peak slot")
)
pts$type <- factor(pts$type, levels = c("Top of draft", "Peak slot"))

cols <- c("Top of draft" = "#0072B2", "Peak slot" = "#D55E00")

p <- ggplot() +
  geom_segment(data = ct,
               aes(x = top_surplus, xend = peak_surplus, y = pos, yend = pos),
               color = "grey65", linewidth = 1.4) +
  geom_point(data = pts, aes(x = surplus, y = pos, color = type), size = 5) +
  geom_text(data = ct, aes(x = Inf, y = pos, label = sprintf("%+.2f", curse_index)),
            hjust = 1.1, size = 4.6, fontface = "bold", color = "grey20") +
  scale_color_manual(values = cols, name = NULL) +
  scale_x_continuous(expand = expansion(mult = c(0.05, 0.16))) +
  labs(title = "The Loser's Curse is positional",
       subtitle = "Gap from top-of-draft to peak surplus; right label is the curse index",
       x = "Expected surplus over the rookie contract (cap-share units)", y = NULL) +
  theme_minimal(base_size = 16) +
  theme(legend.position = "bottom", legend.text = element_text(size = 14),
        panel.grid.major.y = element_blank(),
        plot.title = element_text(face = "bold", size = 17),
        plot.subtitle = element_text(color = "grey30", size = 12.5),
        axis.text = element_text(color = "grey15"))

pdf("Figures/curse_by_position.pdf", width = 7.8, height = 5.2, useDingbats = FALSE)
print(p); dev.off()
cat("wrote Figures/curse_by_position.pdf\n")
