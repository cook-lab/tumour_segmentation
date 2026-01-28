#!/usr/bin/env python3
"""
Xenium Tissue Segmentation - Step 2: Export for SpatialFeatureExperiment

Transforms segmentation results from H&E pixel coordinates to SFE-compatible
micron coordinates using the 10x histology registration matrix.

This script:
1. Loads the raw TIAToolbox segmentation predictions
2. Applies the "exclude other" strategy (redistributes class 4 to other classes)
3. Applies tissue masking to set background regions to NA
4. Transforms polygon coordinates using the 10x histology_matrix.csv
5. Exports GeoJSON polygons compatible with SFE's default flip coordinate system
6. Assigns each Xenium cell to a tissue region

Coordinate System:
    The output uses SFE's default coordinate system where:
    - X coordinates are in microns
    - Y coordinates are negated (flip="geometry" in readXenium)

    The transformation pipeline:
    1. H&E pixels -> H&E microns (scale by MPP)
    2. H&E microns -> Xenium microns (via 10x registration matrix with flips)
    3. Apply horizontal flip to correct mirror effect

Usage:
    python export_for_sfe.py /path/to/xenium_bundle -o output_dir

Example:
    python export_for_sfe.py data/HGSC_SP24_24824 -o output/sfe_aligned/HGSC_SP24_24824

Prerequisites:
    Run run_segmentation.py first to generate TIAToolbox predictions.

Output:
    - cell_region_assignments.csv: Per-cell tissue region assignments
    - tumour_polygons.geojson: Tumor region boundaries
    - stroma_polygons.geojson: Stroma region boundaries
    - inflammatory_polygons.geojson: Inflammatory region boundaries
    - necrosis_polygons.geojson: Necrosis region boundaries

Author: Generated with Claude Code
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio.features
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, mapping
from skimage import filters, morphology

CLASS_NAMES = {0: 'tumour', 1: 'stroma', 2: 'inflammatory', 3: 'necrosis'}


def load_xenium_pixel_size(xenium_dir):
    """Load Xenium pixel size from experiment.xenium metadata."""
    with open(xenium_dir / "experiment.xenium") as f:
        data = json.load(f)
    return data.get('pixel_size', 0.2125)


def build_transformation_matrix(xenium_dir, he_mpp, he_height_px):
    """
    Build the full transformation matrix from H&E microns to SFE coordinates.

    The transformation chain:
        A_um = F_dest_um @ S_x @ Mpx @ F_src_px @ S_he_inv

    Where:
        S_he_inv:  Scale H&E microns to pixels (1/mpp)
        F_src_px:  Flip Y in H&E pixel space before matrix
        Mpx:       10x registration matrix (histology_matrix.csv)
        S_x:       Scale Xenium pixels to microns
        F_dest_um: Flip Y for SFE default coordinate system

    Args:
        xenium_dir: Path to Xenium bundle
        he_mpp: H&E microns per pixel
        he_height_px: H&E image height in pixels

    Returns:
        3x3 transformation matrix
    """
    # Load 10x registration matrix
    Mpx = np.loadtxt(xenium_dir / "histology_matrix.csv", delimiter=',')

    # Xenium pixel size
    xenium_px = load_xenium_pixel_size(xenium_dir)

    # Build transformation components
    S_he_inv = np.diag([1/he_mpp, 1/he_mpp, 1])  # H&E microns -> pixels
    F_src_px = np.array([[1, 0, 0], [0, -1, he_height_px], [0, 0, 1]])  # Flip Y source
    S_x = np.diag([xenium_px, xenium_px, 1])  # Xenium pixels -> microns
    F_dest_um = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]])  # Flip Y dest

    return F_dest_um @ S_x @ Mpx @ F_src_px @ S_he_inv


def compute_flip_center(he_width_um, he_height_um, transform_matrix):
    """
    Compute the horizontal flip center from transformed H&E image bounds.

    The flip center is the X-center of the transformed H&E image. This is
    a principled approach that uses only the known geometry (H&E dimensions
    and transformation matrix) rather than empirical offsets.

    Args:
        he_width_um: H&E width in microns
        he_height_um: H&E height in microns
        transform_matrix: 3x3 transformation matrix

    Returns:
        X coordinate of flip center
    """
    # Transform H&E corners
    corners = np.array([
        [0, 0, 1],
        [he_width_um, 0, 1],
        [he_width_um, he_height_um, 1],
        [0, he_height_um, 1]
    ]).T

    transformed = transform_matrix @ corners

    # Flip center is X-center of transformed bounds
    return (transformed[0].min() + transformed[0].max()) / 2


def transform_polygon(poly, matrix):
    """Apply affine transformation matrix to a polygon."""
    a, b, c = matrix[0, 0], matrix[0, 1], matrix[0, 2]
    d, e, f = matrix[1, 0], matrix[1, 1], matrix[1, 2]
    return affine_transform(poly, [a, b, d, e, c, f])


def horizontal_flip_polygon(poly, center_x):
    """Flip polygon horizontally around center_x."""
    return affine_transform(poly, [-1, 0, 0, 1, 2*center_x, 0])


def detect_tissue_mask(image):
    """Detect tissue regions using HSV thresholding."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]

    thresh = filters.threshold_otsu(sat)
    tissue = (sat > thresh * 0.4) & (hsv[:, :, 2] < 210)

    tissue = morphology.binary_closing(tissue, morphology.disk(3))
    tissue = morphology.binary_opening(tissue, morphology.disk(2))
    tissue = morphology.remove_small_objects(tissue.astype(bool), min_size=1000)

    return tissue.astype(np.uint8)


def extract_and_transform_polygons(mask, class_id, seg_mpp, transform_matrix, flip_center,
                                    min_area_um2=100, simplify_tolerance=2.0):
    """
    Extract polygons from segmentation mask and transform to SFE coordinates.

    Args:
        mask: Segmentation mask array
        class_id: Class ID to extract
        seg_mpp: Segmentation resolution in microns/pixel
        transform_matrix: 3x3 transformation matrix
        flip_center: X coordinate for horizontal flip
        min_area_um2: Minimum polygon area in square microns
        simplify_tolerance: Simplification tolerance in microns

    Returns:
        List of transformed Shapely polygons
    """
    binary = (mask == class_id).astype(np.uint8)
    shapes = list(rasterio.features.shapes(binary, mask=binary.astype(bool)))

    polygons = []
    for geom, value in shapes:
        if value != 1:
            continue

        coords = geom['coordinates']
        scaled_coords = []
        for ring in coords:
            scaled_ring = [(x * seg_mpp, y * seg_mpp) for x, y in ring]
            scaled_coords.append(scaled_ring)

        try:
            poly = Polygon(scaled_coords[0], scaled_coords[1:] if len(scaled_coords) > 1 else [])
            if not poly.is_valid:
                poly = poly.buffer(0)

            if poly.is_valid and poly.area >= min_area_um2:
                # Transform to SFE coordinates
                poly = transform_polygon(poly, transform_matrix)
                # Apply horizontal flip correction
                poly = horizontal_flip_polygon(poly, flip_center)

                if poly.is_valid:
                    poly = poly.simplify(simplify_tolerance, preserve_topology=True)
                    if poly.is_valid and not poly.is_empty:
                        polygons.append(poly)
        except Exception:
            continue

    return polygons


def export_geojson(polygons, output_path, class_name):
    """Export polygons to GeoJSON format."""
    features = [
        {
            "type": "Feature",
            "geometry": mapping(p),
            "properties": {
                "id": i,
                "class_name": class_name,
                "area_um2": p.area
            }
        }
        for i, p in enumerate(polygons)
    ]

    geojson = {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "coordinate_system": "SFE_default_flip",
            "units": "microns",
            "note": "Compatible with readXenium() default flip='geometry'"
        }
    }

    with open(output_path, 'w') as f:
        json.dump(geojson, f, indent=2)

    return len(features)


def main():
    parser = argparse.ArgumentParser(
        description="Transform tissue segmentation to SFE-compatible coordinates",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Prerequisites:
    Run run_segmentation.py first to generate TIAToolbox predictions.

Example workflow:
    1. python run_segmentation.py data/HGSC_SP24_24824
    2. python export_for_sfe.py data/HGSC_SP24_24824 -o output/sfe_aligned/HGSC_SP24_24824
    3. Load in R with readXenium() and st_read()

See README.md for complete R loading instructions.
        """
    )

    parser.add_argument("xenium_bundle", help="Path to Xenium output bundle")
    parser.add_argument("-o", "--output", required=True, help="Output directory")
    parser.add_argument("--seg-dir", help="Segmentation directory (default: output/segmentation/<sample>)")

    args = parser.parse_args()

    xenium_dir = Path(args.xenium_bundle).resolve()
    output_dir = Path(args.output).resolve()
    sample_name = xenium_dir.name

    if args.seg_dir:
        seg_dir = Path(args.seg_dir).resolve()
    else:
        seg_dir = Path("output/segmentation") / sample_name

    # Validate inputs
    if not xenium_dir.exists():
        print(f"Error: Xenium bundle not found: {xenium_dir}", file=sys.stderr)
        sys.exit(1)

    pred_path = seg_dir / "tiatoolbox_output" / "0.raw.0.npy"
    if not pred_path.exists():
        print(f"Error: Segmentation not found: {pred_path}", file=sys.stderr)
        print("Run run_segmentation.py first.", file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    seg_mpp = 2.0  # TIAToolbox output resolution

    print("=" * 70)
    print("Xenium Tissue Segmentation - Step 2: Export for SFE")
    print("=" * 70)
    print(f"\nSample: {sample_name}")
    print(f"Xenium bundle: {xenium_dir}")
    print(f"Segmentation: {seg_dir}")
    print(f"Output: {output_dir}")

    # Load H&E info
    print(f"\n--- Loading Data ---")
    from tiatoolbox.wsicore.wsireader import WSIReader
    reader = WSIReader.open(xenium_dir / "histology.ome.tif")
    he_dims = reader.info.slide_dimensions
    he_mpp = reader.info.mpp[0]
    he_width_um = he_dims[0] * he_mpp
    he_height_um = he_dims[1] * he_mpp

    print(f"  H&E: {he_dims[0]} x {he_dims[1]} px, {he_mpp:.4f} mpp")
    print(f"  H&E: {he_width_um:.0f} x {he_height_um:.0f} microns")

    # Build transformation matrix
    A_um = build_transformation_matrix(xenium_dir, he_mpp, he_dims[1])

    # Compute flip center
    flip_center = compute_flip_center(he_width_um, he_height_um, A_um)
    print(f"  Flip center: {flip_center:.1f} microns")

    # Load cells
    cells_df = pd.read_parquet(xenium_dir / "cells.parquet")
    cell_x = cells_df['x_centroid'].values
    cell_y_flipped = -cells_df['y_centroid'].values
    print(f"  Cells: {len(cells_df):,}")
    print(f"  Cell X range: [{cell_x.min():.1f}, {cell_x.max():.1f}]")

    # Load and process segmentation
    print(f"\n--- Processing Segmentation ---")
    pred_raw = np.load(pred_path)

    # Apply "exclude other" strategy
    pred_processed = pred_raw.copy()
    pred_processed[:, :, 4] = 0
    seg_mask = np.argmax(pred_processed, axis=-1).astype(np.uint8)

    # Apply tissue mask
    thumb = reader.slide_thumbnail(resolution=2.0, units="mpp")
    if thumb.shape[:2] != seg_mask.shape:
        thumb = cv2.resize(thumb, (seg_mask.shape[1], seg_mask.shape[0]))
    tissue_mask = detect_tissue_mask(thumb)
    seg_mask[tissue_mask == 0] = 255  # Mark non-tissue as 255 (will become NA)

    # Assign cells to regions
    print(f"\n--- Assigning Cells to Regions ---")

    # Inverse transform: SFE coords -> H&E coords
    cell_x_unflipped = 2 * flip_center - cell_x  # Undo horizontal flip
    A_inv = np.linalg.inv(A_um)
    cell_coords = np.vstack([cell_x_unflipped, cell_y_flipped, np.ones(len(cell_x))])
    he_coords = A_inv @ cell_coords

    # Map to segmentation pixels
    col = (he_coords[0] / seg_mpp).astype(int)
    row = (he_coords[1] / seg_mpp).astype(int)
    h, w = seg_mask.shape
    col = np.clip(col, 0, w - 1)
    row = np.clip(row, 0, h - 1)
    cell_classes = seg_mask[row, col]

    # Convert to region names (None for cells outside tissue)
    cell_regions = [CLASS_NAMES.get(c) if c != 255 else None for c in cell_classes]

    # Save assignments
    assignments_df = pd.DataFrame({
        'cell_id': cells_df['cell_id'].values,
        'tissue_region': cell_regions
    })
    assignments_df.to_csv(output_dir / "cell_region_assignments.csv", index=False)

    # Print distribution
    region_counts = Counter(r for r in cell_regions if r is not None)
    na_count = sum(1 for r in cell_regions if r is None)
    total = len(cell_regions)

    print("\n  Cell distribution:")
    for region in ['tumour', 'stroma', 'inflammatory', 'necrosis']:
        n = region_counts.get(region, 0)
        pct = 100 * n / total
        print(f"    {region}: {n:,} ({pct:.1f}%)")
    print(f"    NA (outside tissue): {na_count:,} ({100*na_count/total:.1f}%)")

    # Extract and export polygons
    print(f"\n--- Exporting Polygons ---")
    for class_id, class_name in CLASS_NAMES.items():
        polygons = extract_and_transform_polygons(
            seg_mask, class_id, seg_mpp, A_um, flip_center
        )
        if polygons:
            output_path = output_dir / f"{class_name}_polygons.geojson"
            n = export_geojson(polygons, output_path, class_name)
            print(f"  {class_name}: {n} polygons")

    # Summary
    print(f"\n" + "=" * 70)
    print("Export Complete!")
    print("=" * 70)
    print(f"\nOutputs in: {output_dir}")
    print(f"\nTo load in R:")
    print(f"  library(SpatialFeatureExperiment)")
    print(f"  library(sf)")
    print(f"  ")
    print(f"  # Load Xenium data with default flip")
    print(f"  sfe <- readXenium(\"{xenium_dir}\")")
    print(f"  ")
    print(f"  # Add tissue region assignments")
    print(f"  regions <- read.csv(\"{output_dir}/cell_region_assignments.csv\", na.strings=c(\"\", \"NA\"))")
    print(f"  colData(sfe)$tissue_region <- regions$tissue_region[match(colnames(sfe), regions$cell_id)]")
    print(f"  ")
    print(f"  # Load polygons")
    print(f"  tumour <- st_read(\"{output_dir}/tumour_polygons.geojson\", quiet=TRUE)")
    print(f"  st_crs(tumour) <- NA  # Remove CRS warning")


if __name__ == "__main__":
    main()
