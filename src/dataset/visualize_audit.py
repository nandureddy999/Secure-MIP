"""
Visualization Generator for Dataset Audit.
Produces scientific comparison plots and forensic distributions for Module 1.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import cv2

# Set clean scientific plotting style
sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.size": 10, "figure.autolayout": True})


def generate_audit_visualizations(
    manifest_csv: str = "data/manifests/corrected_dataset_manifest.csv",
    output_dir: str = "outputs/dataset_audit"
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest_csv)

    print("Generating audit visualization plots...")

    # 1. Class Distribution Comparison: Original vs Corrected Split
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Original Split counts
    orig_counts = df.groupby(["original_split", "original_label"]).size().unstack(fill_value=0)
    orig_counts.plot(kind="bar", stacked=True, ax=axes[0], color=["#2b83ba", "#d7191c"], alpha=0.85)
    axes[0].set_title("Original Kaggle Splits (Severe Val Starvation)")
    axes[0].set_xlabel("Split")
    axes[0].set_ylabel("Number of Images")
    axes[0].legend(title="Class")

    # Corrected Split counts
    corr_counts = df.groupby(["corrected_split", "corrected_label"]).size().unstack(fill_value=0)
    corr_counts = corr_counts.reindex(["TRAIN", "VAL", "TEST"])
    corr_counts.plot(kind="bar", stacked=True, ax=axes[1], color=["#2b83ba", "#d7191c"], alpha=0.85)
    axes[1].set_title("Corrected Frozen Splits (Patient-Grouped 70/15/15)")
    axes[1].set_xlabel("Split")
    axes[1].set_ylabel("Number of Images")
    axes[1].legend(title="Class")

    plt.suptitle("Dataset Split Comparison: Original vs Leakage-Free Stratified", fontsize=13, fontweight="bold")
    split_plot_path = out_path / "class_distribution_comparison.png"
    plt.savefig(split_plot_path, dpi=200)
    plt.close()
    print(f"  [x] Saved: {split_plot_path}")

    # 2. Dimensions & Aspect Ratios
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.scatterplot(
        data=df,
        x="width",
        y="height",
        hue="corrected_label",
        palette={"NORMAL": "#2b83ba", "PNEUMONIA": "#d7191c"},
        alpha=0.35,
        s=20,
        ax=axes[0]
    )
    axes[0].set_title("Image Dimensions (Width vs Height)")
    axes[0].set_xlabel("Width (pixels)")
    axes[0].set_ylabel("Height (pixels)")

    sns.histplot(
        data=df,
        x="aspect_ratio",
        hue="corrected_label",
        palette={"NORMAL": "#2b83ba", "PNEUMONIA": "#d7191c"},
        kde=True,
        bins=35,
        ax=axes[1]
    )
    axes[1].set_title("Aspect Ratio Distribution (Width / Height)")
    axes[1].set_xlabel("Aspect Ratio")
    axes[1].set_ylabel("Frequency")

    plt.suptitle("Forensic Dimension and Aspect Ratio Analysis", fontsize=13, fontweight="bold")
    dim_plot_path = out_path / "dimension_and_aspect_ratio.png"
    plt.savefig(dim_plot_path, dpi=200)
    plt.close()
    print(f"  [x] Saved: {dim_plot_path}")

    # 3. Intensity Distribution: NORMAL vs PNEUMONIA
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.histplot(
        data=df,
        x="mean_intensity",
        hue="corrected_label",
        palette={"NORMAL": "#2b83ba", "PNEUMONIA": "#d7191c"},
        kde=True,
        bins=40,
        element="step",
        ax=axes[0]
    )
    axes[0].set_title("Mean Pixel Intensity Distribution")
    axes[0].set_xlabel("Mean Grayscale Value [0 - 255]")
    axes[0].set_ylabel("Count")

    sns.histplot(
        data=df,
        x="std_intensity",
        hue="corrected_label",
        palette={"NORMAL": "#2b83ba", "PNEUMONIA": "#d7191c"},
        kde=True,
        bins=40,
        element="step",
        ax=axes[1]
    )
    axes[1].set_title("Pixel Intensity Standard Deviation (Contrast)")
    axes[1].set_xlabel("Standard Deviation [0 - 255]")
    axes[1].set_ylabel("Count")

    plt.suptitle("Radiographic Intensity Telemetry", fontsize=13, fontweight="bold")
    intensity_plot_path = out_path / "intensity_distribution.png"
    plt.savefig(intensity_plot_path, dpi=200)
    plt.close()
    print(f"  [x] Saved: {intensity_plot_path}")

    # 4. Representative Sample Grid
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    normal_samples = df[df["corrected_label"] == "NORMAL"].head(2)
    bacteria_samples = df[df["pathogen_subtype"] == "bacteria"].head(2)
    virus_samples = df[df["pathogen_subtype"] == "virus"].head(2)

    categories = [
        ("NORMAL", normal_samples),
        ("BACTERIAL PNEUMONIA", bacteria_samples),
        ("VIRAL PNEUMONIA", virus_samples)
    ]

    for col_idx, (cat_name, sample_rows) in enumerate(categories):
        for row_idx, (_, row) in enumerate(sample_rows.iterrows()):
            ax = axes[row_idx, col_idx]
            img = cv2.imread(row["filepath"], cv2.IMREAD_GRAYSCALE)
            if img is not None:
                ax.imshow(img, cmap="gray")
                ax.set_title(f"{cat_name}\n({row['width']}x{row['height']}, $\\mu$={row['mean_intensity']})", fontsize=9)
            ax.axis("off")

    plt.suptitle("Representative Chest X-Ray Samples Across Pathologies", fontsize=13, fontweight="bold")
    samples_plot_path = out_path / "representative_samples.png"
    plt.savefig(samples_plot_path, dpi=200)
    plt.close()
    print(f"  [x] Saved: {samples_plot_path}")


if __name__ == "__main__":
    generate_audit_visualizations()
