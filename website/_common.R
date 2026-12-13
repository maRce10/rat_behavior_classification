library(ggplot2); library(knitr)
INK <- "#555555"
BEH <- c("Locomotion", "Grooming", "Immobility", "Rearing", "Resting")
BC <- c(Locomotion = "#257de0", Grooming = "#e8384f", Immobility = "#a0a0a0", Rearing = "#00b894", Resting = "#f4a62a")
th <- theme_minimal(base_size = 16) +
  theme(panel.grid.minor = element_blank(), panel.grid.major.y = element_line(colour = "#f0f0f0"), panel.grid.major.x = element_line(colour = "#e6e6e6"),
        axis.text = element_text(colour = INK), axis.title = element_text(colour = INK), legend.text = element_text(colour = INK),
        strip.text = element_text(colour = INK, face = "bold", hjust = 0),
        legend.title = element_blank(), legend.position = "top", legend.justification = "left", plot.title.position = "plot")
pct <- function(x) sprintf("%.0f %%", 100 * x); f2 <- function(x) sprintf("%.2f", x)
rd <- function(f) read.csv(file.path("data", f), check.names = FALSE)
# sequence of behaviors of one or more clips (rows: annotator 1, annotator 2, model)
TRK <- c("Annotator 1", "Annotator 2", "Model")
etho <- function(d, facet = TRUE) {
  # one invisible (zero-width) row per behavior, so that every behavior has its colour in the legend
  d <- rbind(d[, c("clip", "track", "t", "behavior")], data.frame(clip = d$clip[1], track = "Model", t = 0, behavior = BEH))
  d$w <- c(rep(1/6, nrow(d) - length(BEH)), rep(0, length(BEH)))
  d$behavior <- factor(d$behavior, BEH); d$track <- factor(d$track, rev(TRK))
  p <- ggplot(d, aes(xmin = t, xmax = t + w, ymin = as.numeric(track) - 0.38, ymax = as.numeric(track) + 0.38, fill = behavior)) + geom_rect() +
    scale_fill_manual(values = BC, drop = FALSE) + scale_y_continuous(breaks = 1:3, labels = levels(d$track)) + labs(x = "Time (s)", y = NULL) + th +
    theme(panel.grid.major.y = element_blank()) + guides(fill = guide_legend(nrow = 2))
  if (facet) p <- p + facet_wrap(~clip, ncol = 1, scales = "free_x")
  p
}
