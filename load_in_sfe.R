#!/usr/bin/env Rscript
#' Load Tissue Segmentation Results into SpatialFeatureExperiment
#'
#' This script demonstrates how to load tissue segmentation results exported
#' by export_for_sfe.py into R's SpatialFeatureExperiment framework.
#'
#' Prerequisites:
#'   1. Run run_segmentation.py to generate TIAToolbox predictions
#'   2. Run export_for_sfe.py to transform to SFE coordinates
#'
#' Usage:
#'   Rscript load_in_sfe.R <xenium_dir> <segmentation_dir>
#'
#' Example:
#'   Rscript load_in_sfe.R data/HGSC_SP24_24824 output/sfe_aligned/HGSC_SP24_24824
#'

library(SpatialFeatureExperiment)
library(sf)
library(ggplot2)

# =============================================================================
# Configuration
# =============================================================================

args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 2) {
  message("Usage: Rscript load_in_sfe.R <xenium_dir> <segmentation_dir>")
  message("")
  message("Example:")
  message("  Rscript load_in_sfe.R data/HGSC_SP24_24824 output/sfe_aligned/HGSC_SP24_24824")
  quit(status = 1)
}

xenium_dir <- args[1]
seg_dir <- args[2]

message("=" %>% rep(70) %>% paste(collapse = ""))
message("Loading Tissue Segmentation into SFE")
message("=" %>% rep(70) %>% paste(collapse = ""))
message("")
message("Xenium directory: ", xenium_dir)
message("Segmentation directory: ", seg_dir)

# =============================================================================
# Load Xenium Data
# =============================================================================

message("\n--- Loading Xenium Data ---")

# IMPORTANT: Use default flip (flip = "geometry")
# This matches the coordinate system used by export_for_sfe.py
sfe <- readXenium(xenium_dir, row.names = "symbol", add_molecules = FALSE)

message(sprintf("Loaded %d cells", ncol(sfe)))

# Check coordinate ranges
centroids <- colGeometry(sfe, "centroids")
coords <- st_coordinates(centroids)
message(sprintf("Cell X range: [%.1f, %.1f]", min(coords[,1]), max(coords[,1])))
message(sprintf("Cell Y range: [%.1f, %.1f]", min(coords[,2]), max(coords[,2])))

# =============================================================================
# Load Tissue Region Assignments
# =============================================================================

message("\n--- Loading Cell Assignments ---")

# Load assignments with proper NA handling
# The CSV has empty strings for cells outside tissue - these should be NA
regions <- read.csv(
  file.path(seg_dir, "cell_region_assignments.csv"),
  na.strings = c("", "NA")
)

# Match to SFE cells
colData(sfe)$tissue_region <- regions$tissue_region[
  match(colnames(sfe), regions$cell_id)
]

# Print distribution
message("\nCell distribution:")
region_table <- table(colData(sfe)$tissue_region, useNA = "ifany")
print(region_table)

total <- ncol(sfe)
for (region in c("tumour", "stroma", "inflammatory", "necrosis")) {
  n <- sum(colData(sfe)$tissue_region == region, na.rm = TRUE)
  pct <- 100 * n / total
  message(sprintf("  %s: %d (%.1f%%)", region, n, pct))
}
na_count <- sum(is.na(colData(sfe)$tissue_region))
message(sprintf("  NA: %d (%.1f%%)", na_count, 100 * na_count / total))

# =============================================================================
# Load Polygons
# =============================================================================

message("\n--- Loading Polygons ---")

load_polygon <- function(class_name) {
  path <- file.path(seg_dir, paste0(class_name, "_polygons.geojson"))
  if (file.exists(path)) {
    poly <- st_read(path, quiet = TRUE)
    st_crs(poly) <- NA  # Remove CRS to avoid warnings
    message(sprintf("  %s: %d polygons", class_name, nrow(poly)))
    return(poly)
  } else {
    message(sprintf("  %s: not found", class_name))
    return(NULL)
  }
}

tumour <- load_polygon("tumour")
stroma <- load_polygon("stroma")
inflammatory <- load_polygon("inflammatory")
necrosis <- load_polygon("necrosis")

# Check alignment
if (!is.null(tumour)) {
  tumour_bbox <- st_bbox(tumour)
  message(sprintf("\nTumour polygon bounds:"))
  message(sprintf("  X: [%.0f, %.0f]", tumour_bbox["xmin"], tumour_bbox["xmax"]))
  message(sprintf("  Y: [%.0f, %.0f]", tumour_bbox["ymin"], tumour_bbox["ymax"]))
}

# =============================================================================
# Create Visualization
# =============================================================================

message("\n--- Creating Visualization ---")

# Prepare centroids for plotting
centroids_df <- st_as_sf(centroids)
centroids_df$tissue_region <- colData(sfe)$tissue_region

# Calculate percentages for subtitle
tumour_pct <- 100 * sum(colData(sfe)$tissue_region == "tumour", na.rm = TRUE) / total
stroma_pct <- 100 * sum(colData(sfe)$tissue_region == "stroma", na.rm = TRUE) / total
na_pct <- 100 * sum(is.na(colData(sfe)$tissue_region)) / total

# Build plot
p <- ggplot()

# Add polygons (if available)
if (!is.null(stroma)) {
  p <- p + geom_sf(data = stroma, fill = "#4169E1", alpha = 0.4, color = NA)
}
if (!is.null(tumour)) {
  p <- p + geom_sf(data = tumour, fill = "#DC143C", alpha = 0.4, color = NA)
}
if (!is.null(inflammatory)) {
  p <- p + geom_sf(data = inflammatory, fill = "#32CD32", alpha = 0.4, color = NA)
}
if (!is.null(necrosis)) {
  p <- p + geom_sf(data = necrosis, fill = "#FFA500", alpha = 0.4, color = NA)
}

# Add cells
p <- p +
  geom_sf(data = centroids_df, aes(color = tissue_region), size = 0.01, alpha = 0.3) +
  scale_color_manual(
    values = c(
      "tumour" = "darkred",
      "stroma" = "darkblue",
      "inflammatory" = "darkgreen",
      "necrosis" = "darkorange"
    ),
    na.value = "gray50"
  ) +
  theme_minimal() +
  labs(
    title = "Tissue Segmentation with SFE",
    subtitle = sprintf("Tumour: %.1f%%, Stroma: %.1f%%, NA: %.1f%%",
                       tumour_pct, stroma_pct, na_pct),
    x = "X (microns)",
    y = "Y (microns)",
    color = "Region"
  )

# Save
output_path <- file.path(seg_dir, "sfe_visualization.png")
ggsave(output_path, p, width = 12, height = 10, dpi = 150)
message(sprintf("Saved: %s", output_path))

# =============================================================================
# Example Analyses
# =============================================================================

message("\n--- Example Analyses ---")

# 1. Subset to tumour cells only
message("\n1. Subsetting to tumour cells:")
tumour_cells <- sfe[, colData(sfe)$tissue_region == "tumour" & !is.na(colData(sfe)$tissue_region)]
message(sprintf("   Tumour cells: %d", ncol(tumour_cells)))

# 2. Gene expression by region
message("\n2. Example: Compare gene expression by region")
message("   # Get mean expression per region:")
message("   # aggregate(t(logcounts(sfe)), by = list(colData(sfe)$tissue_region), FUN = mean)")

# 3. Spatial queries with polygons
message("\n3. Example: Spatial queries with polygons")
message("   # Find cells within a specific tumour polygon:")
message("   # cells_in_tumour <- st_intersects(centroids, tumour[1,])")

message("\n" %>% paste(rep("=", 70), collapse = ""))
message("Complete!")
message("=" %>% rep(70) %>% paste(collapse = ""))
