library(ggplot2); library(knitr)
INK <- "#555555"
BEH <- c("Locomotion", "Grooming", "Immobility", "Rearing", "Resting")
BC <- c(Locomotion = "#257de0", Grooming = "#e8384f", Immobility = "#a0a0a0", Rearing = "#00b894", Resting = "#f4a62a")
th <- theme_minimal(base_size = 13) +
  theme(panel.grid.minor = element_blank(), panel.grid.major.y = element_line(colour = "#f0f0f0"), panel.grid.major.x = element_line(colour = "#e6e6e6"),
        axis.text = element_text(colour = INK), axis.title = element_text(colour = INK), legend.text = element_text(colour = INK),
        strip.text = element_text(colour = INK, face = "bold", hjust = 0),
        legend.title = element_blank(), legend.position = "top", legend.justification = "left", plot.title.position = "plot")
pct <- function(x) sprintf("%.0f %%", 100 * x); f2 <- function(x) sprintf("%.2f", x)
rd <- function(f) read.csv(file.path("data", f), check.names = FALSE)
