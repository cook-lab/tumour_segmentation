#!/usr/bin/env python3
"""
Xenium Tissue Segmentation - Step 1: Run TIAToolbox BCSS Model

Segments H&E histology images into tissue classes using TIAToolbox's pre-trained
BCSS (Breast Cancer Semantic Segmentation) model.

Classes:
    0: tumour       - Tumor/epithelial tissue
    1: stroma       - Stromal tissue
    2: inflammatory - Inflammatory infiltrate
    3: necrosis     - Necrotic tissue
    4: other        - Background/other (excluded by default)

Usage:
    python run_segmentation.py /path/to/xenium_bundle [-o output_dir]

Example:
    python run_segmentation.py data/HGSC_SP24_24824

Output:
    - tiatoolbox_output/0.raw.0.npy: Raw prediction probabilities (5 classes)
    - segmentation_qc.png: QC visualization

Note:
    After running this script, use export_for_sfe.py to transform the
    segmentation to SFE-compatible coordinates.

Author: Generated with Claude Code
"""

import argparse
import shutil
import sys
import warnings
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage import filters, morphology

warnings.filterwarnings("ignore")

CLASS_NAMES = {0: "tumour", 1: "stroma", 2: "inflammatory", 3: "necrosis", 4: "other"}
CLASS_COLORS = {
    0: [220, 20, 60],    # Crimson - tumour
    1: [65, 105, 225],   # Royal blue - stroma
    2: [50, 205, 50],    # Lime green - inflammatory
    3: [255, 165, 0],    # Orange - necrosis
    4: [200, 200, 200],  # Gray - other/background
}


def detect_tissue_mask(image, saturation_sensitivity=0.4, brightness_threshold=210):
    """Detect tissue regions using HSV thresholding."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    sat_thresh = filters.threshold_otsu(sat)
    tissue = (sat > sat_thresh * saturation_sensitivity) & (val < brightness_threshold)

    tissue = morphology.binary_closing(tissue, morphology.disk(3))
    tissue = morphology.binary_opening(tissue, morphology.disk(2))
    tissue = morphology.remove_small_objects(tissue, min_size=1000)

    return tissue.astype(np.uint8)


def run_tiatoolbox_inference(input_image, save_dir, device="mps", batch_size=4):
    """Run TIAToolbox BCSS semantic segmentation."""
    from tiatoolbox.models.engine.semantic_segmentor import (
        IOSegmentorConfig,
        SemanticSegmentor,
    )

    print(f"  Model: fcn_resnet50_unet-bcss")
    print(f"  Device: {device}")

    segmentor = SemanticSegmentor(
        pretrained_model="fcn_resnet50_unet-bcss",
        num_loader_workers=4,
        batch_size=batch_size,
    )

    wsi_ioconfig = IOSegmentorConfig(
        input_resolutions=[{"units": "mpp", "resolution": 0.5}],
        output_resolutions=[{"units": "mpp", "resolution": 0.5}],
        patch_input_shape=[1024, 1024],
        patch_output_shape=[512, 512],
        stride_shape=[512, 512],
        save_resolution={"units": "mpp", "resolution": 2.0},
    )

    print(f"  Running inference...")

    segmentor.predict(
        imgs=[str(input_image)],
        save_dir=str(save_dir),
        mode="wsi",
        ioconfig=wsi_ioconfig,
        device=device,
        crash_on_exception=True,
    )

    npy_files = list(save_dir.rglob("*.npy"))
    if not npy_files:
        raise RuntimeError(f"No prediction output found in {save_dir}")

    return npy_files[0]


def create_qc_visualization(image, pred_raw, tissue_mask, output_path, sample_name):
    """Create QC visualization showing segmentation results."""
    # Apply "exclude other" strategy
    pred_processed = pred_raw.copy()
    pred_processed[:, :, 4] = 0
    segmentation = np.argmax(pred_processed, axis=-1).astype(np.uint8)

    # Apply tissue mask
    segmentation[tissue_mask == 0] = 4

    # Create colored overlay
    overlay = np.zeros((*segmentation.shape, 3), dtype=np.uint8)
    for class_id, color in CLASS_COLORS.items():
        overlay[segmentation == class_id] = color

    # Resize image if needed
    if image.shape[:2] != segmentation.shape:
        image = cv2.resize(image, (segmentation.shape[1], segmentation.shape[0]))

    # Blend
    blended = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(image)
    axes[0].set_title("H&E Image", fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(tissue_mask, cmap='gray')
    axes[1].set_title("Tissue Mask", fontsize=12)
    axes[1].axis('off')

    axes[2].imshow(blended)
    axes[2].set_title("Segmentation (exclude-other)", fontsize=12)
    axes[2].axis('off')

    # Legend
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, facecolor=np.array(CLASS_COLORS[i])/255, label=CLASS_NAMES[i])
        for i in range(4)
    ]
    axes[2].legend(handles=legend_elements, loc='upper right', fontsize=9)

    # Class distribution
    tissue_pixels = segmentation[tissue_mask == 1]
    unique, counts = np.unique(tissue_pixels, return_counts=True)
    total = counts.sum()
    dist_text = "Class distribution:\n"
    for class_id, count in zip(unique, counts):
        if class_id < 4:
            pct = 100 * count / total
            dist_text += f"  {CLASS_NAMES[class_id]}: {pct:.1f}%\n"

    fig.text(0.02, 0.02, dist_text, fontsize=9, family='monospace',
             verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.suptitle(f"Segmentation QC: {sample_name}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Run TIAToolbox BCSS tissue segmentation on Xenium H&E images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
After running this script, use export_for_sfe.py to transform the
segmentation to SFE-compatible coordinates:

    python export_for_sfe.py /path/to/xenium_bundle -o output/aligned
        """
    )

    parser.add_argument("xenium_bundle", help="Path to Xenium output bundle")
    parser.add_argument("-o", "--output", help="Output directory (default: output/segmentation/<sample>)")
    parser.add_argument("--device", default="mps", help="Compute device: mps, cuda, or cpu (default: mps)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for inference (default: 4)")
    parser.add_argument("--force", action="store_true", help="Force re-run even if cached results exist")

    args = parser.parse_args()

    xenium_dir = Path(args.xenium_bundle).resolve()
    sample_name = xenium_dir.name
    histology_path = xenium_dir / "histology.ome.tif"

    if args.output:
        output_dir = Path(args.output).resolve()
    else:
        output_dir = Path("output/segmentation") / sample_name

    # Validate
    if not histology_path.exists():
        print(f"Error: histology.ome.tif not found in {xenium_dir}", file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    tiatoolbox_dir = output_dir / "tiatoolbox_output"

    print("=" * 70)
    print("Xenium Tissue Segmentation - Step 1: TIAToolbox Inference")
    print("=" * 70)
    print(f"\nSample: {sample_name}")
    print(f"Input: {histology_path}")
    print(f"Output: {output_dir}")

    # Check for cached results
    pred_path = tiatoolbox_dir / "0.raw.0.npy"
    need_inference = args.force or not pred_path.exists()

    if need_inference:
        if tiatoolbox_dir.exists():
            shutil.rmtree(tiatoolbox_dir)

        print(f"\n--- Running TIAToolbox Inference ---")
        pred_path = run_tiatoolbox_inference(
            histology_path, tiatoolbox_dir,
            device=args.device, batch_size=args.batch_size
        )
    else:
        print(f"\nUsing cached predictions: {pred_path}")

    # Load for QC
    print(f"\n--- Creating QC Visualization ---")

    from tiatoolbox.wsicore.wsireader import WSIReader
    reader = WSIReader.open(histology_path)
    thumb = reader.slide_thumbnail(resolution=2.0, units="mpp")

    pred_raw = np.load(pred_path)
    print(f"  Prediction shape: {pred_raw.shape}")

    if thumb.shape[:2] != pred_raw.shape[:2]:
        thumb = cv2.resize(thumb, (pred_raw.shape[1], pred_raw.shape[0]))

    tissue_mask = detect_tissue_mask(thumb)
    tissue_pct = 100 * tissue_mask.mean()
    print(f"  Tissue coverage: {tissue_pct:.1f}%")

    qc_path = output_dir / "segmentation_qc.png"
    create_qc_visualization(thumb, pred_raw, tissue_mask, qc_path, sample_name)
    print(f"  Saved: {qc_path}")

    print(f"\n" + "=" * 70)
    print("Step 1 Complete!")
    print("=" * 70)
    print(f"\nNext step - transform to SFE coordinates:")
    print(f"  python export_for_sfe.py {xenium_dir} -o output/sfe_aligned/{sample_name}")


if __name__ == "__main__":
    main()
