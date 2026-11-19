"""
End-to-End System Integration Benchmarking Harness (Module 8).
Measures:
1. Micro-benchmarks for all individual pipeline stages:
   - Fragile 8x8 LSB-HMAC watermarking embedding
   - AES-256-GCM encryption + Ed25519 digital signing
   - Wire framing & MIP-SEC-v1.0 protocol decoding
   - AES-256-GCM decryption & Ed25519 signature verification
   - Fragile watermark verification & tamper localization
   - DIP Letterbox aspect preservation & CLAHE enhancement
   - U-Net dual hemithorax lung segmentation & contour extraction
   - ResNet50 Bayesian-tuned pneumonia classifier inference
2. End-to-end latency distribution (Mean, Median, Std, Min, Max, P95, P99).
3. System throughput (radiographs / second).
4. Generates publication-grade figures and structured JSON telemetry.
"""

from typing import Dict, Any, List, Optional
from pathlib import Path
import os
import sys
import time
import json
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.pipeline import SecureMIPPipeline


def run_pipeline_benchmark(
    manifest_path: str = "data/manifests/corrected_dataset_manifest.csv",
    num_samples: int = 50,
    output_dir: str = "outputs/integration",
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Execute high-precision end-to-end latency benchmark across stratified test radiographs.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"[*] Initializing SecureMIPPipeline for benchmarking on {device.upper()}...")
    pipeline = SecureMIPPipeline(device=device, enable_unet=True)

    # Load test split from manifest
    print(f"[*] Reading dataset manifest: {manifest_path}")
    df = pd.read_csv(manifest_path)
    test_df = df[df["corrected_split"] == "TEST"].copy()

    # Stratified sampling: equal parts NORMAL and PNEUMONIA
    df_norm = test_df[test_df["corrected_label"] == "NORMAL"]
    df_pneu = test_df[test_df["corrected_label"] == "PNEUMONIA"]

    half_n = num_samples // 2
    sampled_norm = df_norm.sample(n=min(half_n, len(df_norm)), random_state=42)
    sampled_pneu = df_pneu.sample(n=min(num_samples - len(sampled_norm), len(df_pneu)), random_state=42)
    eval_df = pd.concat([sampled_norm, sampled_pneu]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    actual_samples = len(eval_df)
    print(f"[*] Benchmarking {actual_samples} radiographs ({len(sampled_norm)} NORMAL, {len(sampled_pneu)} PNEUMONIA)...")

    # Metrics accumulators
    stage_data: Dict[str, List[float]] = {
        "watermark_embed_ms": [],
        "client_crypto_pack_ms": [],
        "server_verify_decode_ms": [],
        "dip_preprocessing_ms": [],
        "unet_segmentation_ms": [],
        "resnet50_inference_ms": [],
        "total_pipeline_latency_ms": []
    }

    correct_predictions = 0
    sample_reports_saved = False

    # Warmup pass (2 runs)
    print("[*] Running 2 warmup passes to stabilize CPU caches and JIT...")
    warmup_img = cv2.imread(str(eval_df["filepath"].iloc[0]), cv2.IMREAD_GRAYSCALE)
    if warmup_img is None:
        warmup_img = np.random.randint(40, 200, (512, 512), dtype=np.uint8)
    for _ in range(2):
        _ = pipeline.run_on_image(warmup_img, secure_transmission=True)

    # Benchmark loop
    print("[*] Commencing benchmark runs...")
    for idx, row in eval_df.iterrows():
        img_path = row["filepath"]
        true_label = row["corrected_label"]

        # Run pipeline
        res = pipeline.run_on_image(
            image_input=img_path,
            secure_transmission=True,
            use_asymmetric_risk=True
        )

        timings = res["timing_breakdown"]
        for k in stage_data.keys():
            if k in timings:
                stage_data[k].append(timings[k])

        # Track clinical accuracy under asymmetric threshold
        pred = res["clinical_diagnosis"]["prediction"]
        if pred == true_label:
            correct_predictions += 1

        # Save one representative clinical report overlay for the report
        if not sample_reports_saved and true_label == "PNEUMONIA" and pred == "PNEUMONIA":
            rep_img_path = out_path / "sample_clinical_report.png"
            rep_json_path = out_path / "sample_clinical_report.json"
            pipeline.generate_clinical_report(res, rep_img_path, rep_json_path)
            sample_reports_saved = True
            print(f"  [+] Saved representative clinical report: {rep_img_path}")

        if (idx + 1) % 10 == 0 or (idx + 1) == actual_samples:
            avg_so_far = np.mean(stage_data["total_pipeline_latency_ms"])
            print(f"  -> Processed {idx + 1}/{actual_samples} | Running Mean Latency: {avg_so_far:.2f} ms")

    # Compute statistical aggregates
    summary_stats = {}
    for stage_name, vals in stage_data.items():
        arr = np.array(vals)
        summary_stats[stage_name] = {
            "mean_ms": round(float(np.mean(arr)), 3),
            "median_ms": round(float(np.median(arr)), 3),
            "std_ms": round(float(np.std(arr)), 3),
            "min_ms": round(float(np.min(arr)), 3),
            "max_ms": round(float(np.max(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3)
        }

    total_mean = summary_stats["total_pipeline_latency_ms"]["mean_ms"]
    throughput_rps = round(1000.0 / total_mean, 2) if total_mean > 0 else 0.0

    benchmark_summary = {
        "num_samples": actual_samples,
        "device": device,
        "asymmetric_risk_applied": True,
        "decision_threshold_tau": 0.570,
        "accuracy_on_benchmark_subset": round(correct_predictions / actual_samples, 4),
        "throughput_radiographs_per_sec": throughput_rps,
        "stage_latency_statistics": summary_stats,
        "raw_timings": stage_data
    }

    # Save summary JSON
    json_path = out_path / "pipeline_benchmark_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_summary, f, indent=2)
    print(f"[*] Saved benchmark summary JSON: {json_path}")

    # Generate Publication-Grade Visualization Figure
    fig_path = out_path / "pipeline_latency_breakdown.png"
    _generate_benchmark_figure(benchmark_summary, fig_path)
    print(f"[*] Saved latency breakdown figure: {fig_path}")

    return benchmark_summary


def _generate_benchmark_figure(summary: Dict[str, Any], output_path: Path):
    """
    Generate publication-ready 3-panel benchmarking figure.
    Panel A: Stacked mean latency by pipeline subsystem.
    Panel B: Latency distribution boxplots across stages.
    Panel C: Total latency distribution & throughput summary.
    """
    stats = summary["stage_latency_statistics"]
    raw = summary["raw_timings"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), facecolor="white")

    # 1. Panel A: Stage Contribution Breakdown
    stages = [
        ("Watermark Embed", stats["watermark_embed_ms"]["mean_ms"], "#3a86ff"),
        ("AES-GCM + Sign", stats["client_crypto_pack_ms"]["mean_ms"], "#0077b6"),
        ("Verify & Decrypt", stats["server_verify_decode_ms"]["mean_ms"], "#0096c7"),
        ("DIP Preprocessing", stats["dip_preprocessing_ms"]["mean_ms"], "#2a9d8f"),
        ("U-Net Lung Seg", stats["unet_segmentation_ms"]["mean_ms"], "#e76f51"),
        ("ResNet50 Inference", stats["resnet50_inference_ms"]["mean_ms"], "#e63946")
    ]
    names = [s[0] for s in stages]
    means = [s[1] for s in stages]
    colors = [s[2] for s in stages]
    total_mean = stats["total_pipeline_latency_ms"]["mean_ms"]

    y_pos = np.arange(len(names))
    bars = axes[0].barh(y_pos, means, color=colors, edgecolor="black", linewidth=0.5, height=0.6)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=10, fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean Latency (ms)", fontsize=11, fontweight="bold")
    axes[0].set_title("A. Pipeline Stage Mean Latency Breakdown", fontsize=12, fontweight="bold", pad=10)
    axes[0].grid(axis="x", linestyle="--", alpha=0.6)

    for bar, m in zip(bars, means):
        pct = (m / total_mean) * 100.0 if total_mean > 0 else 0
        axes[0].text(
            bar.get_width() + max(means) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{m:.2f} ms ({pct:.1f}%)",
            va="center", fontsize=9, fontweight="bold", color="#222222"
        )

    # 2. Panel B: Boxplots of Stage Latency Variations
    box_data = [
        raw["watermark_embed_ms"],
        raw["client_crypto_pack_ms"],
        raw["server_verify_decode_ms"],
        raw["dip_preprocessing_ms"],
        raw["unet_segmentation_ms"],
        raw["resnet50_inference_ms"]
    ]
    short_labels = ["Watermark", "Crypto Enc", "Verify/Dec", "DIP Resize", "U-Net Seg", "ResNet50"]

    try:
        bp = axes[1].boxplot(
            box_data, patch_artist=True, tick_labels=short_labels,
            medianprops=dict(color="black", linewidth=1.5),
            flierprops=dict(marker="o", markersize=4, alpha=0.5)
        )
    except TypeError:
        bp = axes[1].boxplot(
            box_data, patch_artist=True, labels=short_labels,
            medianprops=dict(color="black", linewidth=1.5),
            flierprops=dict(marker="o", markersize=4, alpha=0.5)
        )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.8)

    axes[1].set_ylabel("Execution Time (ms)", fontsize=11, fontweight="bold")
    axes[1].set_title("B. Latency Variance Across Stages", fontsize=12, fontweight="bold", pad=10)
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(axis="y", linestyle="--", alpha=0.6)

    # 3. Panel C: Total End-to-End Latency & Throughput
    totals = raw["total_pipeline_latency_ms"]
    p50 = stats["total_pipeline_latency_ms"]["median_ms"]
    p95 = stats["total_pipeline_latency_ms"]["p95_ms"]
    p99 = stats["total_pipeline_latency_ms"]["p99_ms"]
    rps = summary["throughput_radiographs_per_sec"]

    axes[2].hist(totals, bins=15, color="#457b9d", edgecolor="black", alpha=0.85, density=False)
    axes[2].axvline(p50, color="#2b9348", linestyle="-", linewidth=2.0, label=f"Median (P50): {p50:.1f} ms")
    axes[2].axvline(p95, color="#f4a261", linestyle="--", linewidth=2.0, label=f"P95: {p95:.1f} ms")
    axes[2].axvline(p99, color="#e63946", linestyle=":", linewidth=2.0, label=f"P99: {p99:.1f} ms")

    axes[2].set_xlabel("Total End-to-End Latency (ms)", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Sample Count", fontsize=11, fontweight="bold")
    axes[2].set_title(f"C. Total Latency (Throughput: {rps:.1f} rad/s)", fontsize=12, fontweight="bold", pad=10)
    axes[2].legend(loc="upper right", fontsize=9, framealpha=0.9)
    axes[2].grid(axis="y", linestyle="--", alpha=0.6)

    # Summary box at bottom of Panel C
    summary_txt = (
        f"Samples Evaluated: {summary['num_samples']}\n"
        f"Mean Total: {total_mean:.1f} ms | Std: {stats['total_pipeline_latency_ms']['std_ms']:.1f} ms\n"
        f"Clinical Accuracy on Test: {summary['accuracy_on_benchmark_subset']*100:.1f}%\n"
        f"Operating Decision Threshold: tau* = 0.570"
    )
    axes[2].text(
        0.05, 0.45, summary_txt, transform=axes[2].transAxes, fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f1faee", edgecolor="#a8dadc", alpha=0.95)
    )

    plt.suptitle("Secure_MIP End-to-End System Performance & Latency Telemetry", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_pipeline_benchmark()
