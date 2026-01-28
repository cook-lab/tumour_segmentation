# Xenium Tissue Segmentation

Segments tumor epithelium from stroma in 10x Genomics Xenium histology images using deep learning, with proper coordinate transformation for integration with SpatialFeatureExperiment (SFE) in R.

## Overview

This pipeline uses [TIAToolbox](https://tia-toolbox.readthedocs.io/)'s pre-trained semantic segmentation model to classify tissue regions in H&E histology images, then transforms the results to align with Xenium cell coordinates in SFE.

**Tissue classes detected:**
- Tumour (epithelium)
- Stroma
- Inflammatory
- Necrosis

**Key features:**
- Principled coordinate transformation using 10x's histology registration matrix
- Compatible with SFE's default coordinate system (`flip="geometry"`)
- Per-cell tissue region assignments
- GeoJSON polygon export for spatial analyses in R

![H&E with segmentation overlay](images/HGSC_SP24_24824_HE_segmentation.png)

## Quick Start

```bash
# 1. Setup environment
conda env create -f environment.yml
conda activate tia_segmentation

# 2. Run segmentation (Step 1)
python run_segmentation.py data/HGSC_SP24_24824

# 3. Export for SFE (Step 2)
python export_for_sfe.py data/HGSC_SP24_24824 -o output/sfe_aligned/HGSC_SP24_24824

# 4. Load in R
Rscript load_in_sfe.R data/HGSC_SP24_24824 output/sfe_aligned/HGSC_SP24_24824
```

## Workflow

### Step 1: Run Segmentation

```bash
python run_segmentation.py /path/to/xenium_bundle [-o output_dir]
```

This runs TIAToolbox's BCSS model on the H&E image and saves raw predictions. Output:
- `tiatoolbox_output/0.raw.0.npy` - Raw probability maps
- `segmentation_qc.png` - QC visualization

### Step 2: Export for SFE

```bash
python export_for_sfe.py /path/to/xenium_bundle -o output_dir
```

This transforms the segmentation to SFE-compatible coordinates. Output:
- `cell_region_assignments.csv` - Per-cell tissue type assignments
- `tumour_polygons.geojson` - Tumor region boundaries
- `stroma_polygons.geojson` - Stroma region boundaries
- `inflammatory_polygons.geojson` - Inflammatory region boundaries
- `necrosis_polygons.geojson` - Necrosis region boundaries

### Step 3: Load in R

```r
library(SpatialFeatureExperiment)
library(sf)

# Load Xenium data with default flip
sfe <- readXenium("data/HGSC_SP24_24824")

# Add tissue region assignments
regions <- read.csv("output/sfe_aligned/HGSC_SP24_24824/cell_region_assignments.csv",
                    na.strings = c("", "NA"))
colData(sfe)$tissue_region <- regions$tissue_region[match(colnames(sfe), regions$cell_id)]

# Load polygons
tumour <- st_read("output/sfe_aligned/HGSC_SP24_24824/tumour_polygons.geojson", quiet = TRUE)
stroma <- st_read("output/sfe_aligned/HGSC_SP24_24824/stroma_polygons.geojson", quiet = TRUE)
st_crs(tumour) <- NA  # Remove CRS to avoid warnings
st_crs(stroma) <- NA

# Visualize
library(ggplot2)
centroids <- colGeometry(sfe, "centroids")
ggplot() +
  geom_sf(data = tumour, fill = "red", alpha = 0.3, color = NA) +
  geom_sf(data = stroma, fill = "blue", alpha = 0.3, color = NA) +
  geom_sf(data = centroids, aes(color = colData(sfe)$tissue_region), size = 0.1) +
  theme_minimal()
```

Or use the provided R script:
```bash
Rscript load_in_sfe.R data/HGSC_SP24_24824 output/sfe_aligned/HGSC_SP24_24824
```

![SFE visualization with tissue regions](images/HGSC_SP24_24824_SFE_segmentation.png)

## Setup

### Prerequisites

- [Miniforge](https://github.com/conda-forge/miniforge) or Anaconda/Miniconda
- R with SpatialFeatureExperiment and sf packages

### Create Python Environment

```bash
conda env create -f environment.yml
conda activate tia_segmentation
```

### R Dependencies

```r
if (!require("BiocManager")) install.packages("BiocManager")
BiocManager::install("SpatialFeatureExperiment")
install.packages(c("sf", "ggplot2"))
```

## Command Reference

### run_segmentation.py

| Option | Default | Description |
|--------|---------|-------------|
| `xenium_bundle` | (required) | Path to Xenium output bundle |
| `-o`, `--output` | `output/segmentation/<sample>` | Output directory |
| `--device` | `mps` | Compute device: `mps` (Mac), `cuda` (NVIDIA), `cpu` |
| `--batch-size` | `4` | Batch size for inference |
| `--force` | `False` | Re-run even if cached results exist |

### export_for_sfe.py

| Option | Default | Description |
|--------|---------|-------------|
| `xenium_bundle` | (required) | Path to Xenium output bundle |
| `-o`, `--output` | (required) | Output directory |
| `--seg-dir` | `output/segmentation/<sample>` | Segmentation directory |

## Technical Details

### Coordinate Transformation

The transformation from H&E pixel coordinates to SFE coordinates uses:

1. **10x Registration Matrix** (`histology_matrix.csv`): Transforms H&E pixels to Xenium Explorer pixels
2. **Xenium Pixel Size** (`experiment.xenium`): Converts Xenium pixels to microns
3. **Coordinate Flips**: Accounts for Y-axis flips in both source and destination coordinate systems
4. **Horizontal Flip Correction**: Corrects for mirror effect in the transformation

The full transformation chain:
```
A_um = F_dest_um @ S_x @ Mpx @ F_src_px @ S_he_inv
```

Where:
- `S_he_inv`: Scale H&E microns to pixels
- `F_src_px`: Flip Y in H&E pixel space
- `Mpx`: 10x registration matrix
- `S_x`: Scale Xenium pixels to microns
- `F_dest_um`: Flip Y for SFE default coordinates

### Segmentation Model

Uses TIAToolbox's `fcn_resnet50_unet-bcss` model:
- Architecture: FCN with ResNet50 encoder, U-Net decoder
- Training data: Breast Cancer Semantic Segmentation (BCSS) dataset
- Input resolution: 0.5 mpp
- Output resolution: 2.0 mpp

The "exclude other" strategy is applied by default: class 4 ("other/background") probabilities are zeroed before argmax, redistributing uncertain pixels to tissue classes.

### Tissue Masking

Background is excluded using HSV color space thresholding:
- H&E stained tissue has saturation; background is white/gray
- Pixels brighter than threshold (default 210) are excluded
- Small artifacts are removed; holes are preserved

Cells in non-tissue regions are assigned `NA` in the tissue region column.

## Troubleshooting

### "OpenSlide not found"
```bash
conda install openslide -y
```

### Out of memory
```bash
python run_segmentation.py data/sample --batch-size 2
```

### Coordinate mismatch in R
Make sure you're using `readXenium()` with default flip (don't set `flip="none"`):
```r
sfe <- readXenium(xenium_dir)  # default flip="geometry"
```

### High NA percentage
NA cells are those outside the detected tissue mask. If too many cells are NA:
- Check `segmentation_qc.png` for tissue mask coverage
- The tissue mask uses HSV thresholding which may miss faint tissue edges

## Citation

If using TIAToolbox, please cite:

> Pocock J, Graham S, Vu QD, et al. TIAToolbox as an end-to-end library for advanced tissue image analytics. Communications Medicine. 2022;2:120. https://doi.org/10.1038/s43856-022-00186-5
