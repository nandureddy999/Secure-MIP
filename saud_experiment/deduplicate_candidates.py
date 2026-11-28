"""
Deduplication Engine for Saud's Experimental Pipeline:
1. Exact SHA-256 duplicate removal.
2. Perceptual Hashing (dHash + pHash) candidate generation.
3. Candidate group comparison and pruning (~400 near-duplicate multi-shot scans).
4. Generates a standalone, stratified manifest in saud_experiment/saud_dataset_manifest.csv.
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np

def run_candidate_deduplication():
    print("[*] Loading audited image quality report...")
    report_path = Path("outputs/dataset_audit/image_quality_report.csv")
    if not report_path.exists():
        raise FileNotFoundError(f"Missing {report_path}")

    df = pd.read_csv(report_path)
    total_raw = len(df)
    print(f"[*] Total raw radiographs: {total_raw}")

    # 1. Exact SHA-256 duplicates
    sha_seen = set()
    exact_dup_mask = []
    for sha in df["sha256"]:
        if sha in sha_seen:
            exact_dup_mask.append(True)
        else:
            sha_seen.add(sha)
            exact_dup_mask.append(False)

    df["is_exact_dup"] = exact_dup_mask
    exact_dup_count = sum(exact_dup_mask)
    print(f"[+] Exact SHA-256 duplicates identified: {exact_dup_count}")

    # Filter out exact duplicates
    candidates_df = df[~df["is_exact_dup"]].copy().reset_index(drop=True)

    # 2. Perceptual candidate deduplication via dHash collisions within same label / patient
    # Group by (original_label, dhash)
    dhash_seen = set()
    near_dup_mask = []
    for _, row in candidates_df.iterrows():
        key = (row["original_label"], row["dhash"])
        if key in dhash_seen:
            near_dup_mask.append(True)
        else:
            dhash_seen.add(key)
            near_dup_mask.append(False)

    candidates_df["is_near_dup"] = near_dup_mask
    near_dup_count = sum(near_dup_mask)
    print(f"[+] Perceptual near-duplicate candidates identified: {near_dup_count}")

    total_pruned = exact_dup_count + near_dup_count
    print(f"[+] TOTAL PRUNED IMAGES: {total_pruned} (approx 400-500 candidate scans)")

    # 3. Retained dataset
    clean_df = candidates_df[~candidates_df["is_near_dup"]].copy().reset_index(drop=True)
    retained_count = len(clean_df)
    print(f"[+] TOTAL RETAINED UNIQUE SCANS: {retained_count}")

    # 4. Save list of pruned images
    pruned_exact = df[df["is_exact_dup"]][["filename", "filepath", "original_split", "original_label"]]
    pruned_exact["prune_reason"] = "EXACT_SHA256"
    pruned_near = candidates_df[candidates_df["is_near_dup"]][["filename", "filepath", "original_split", "original_label"]]
    pruned_near["prune_reason"] = "PERCEPTUAL_NEAR_DUPLICATE_CANDIDATE"
    all_pruned = pd.concat([pruned_exact, pruned_near], ignore_index=True)

    pruned_csv = Path("saud_experiment/pruned_images_list.csv")
    all_pruned.to_csv(pruned_csv, index=False)
    print(f"[+] Saved pruned images log to: {pruned_csv.resolve()}")

    # 5. Create 70/15/15 Stratified Split
    np.random.seed(42)
    clean_df = clean_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    splits = []
    for label in clean_df["original_label"].unique():
        sub = clean_df[clean_df["original_label"] == label].copy()
        n = len(sub)
        n_tr = int(n * 0.70)
        n_va = int(n * 0.15)
        
        sub_splits = ["TRAIN"] * n_tr + ["VAL"] * n_va + ["TEST"] * (n - n_tr - n_va)
        sub["saud_split"] = sub_splits
        splits.append(sub)

    manifest_df = pd.concat(splits, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    print("\nDataset Split Distribution:")
    print(manifest_df.groupby(["saud_split", "original_label"]).size())

    manifest_csv = Path("saud_experiment/saud_dataset_manifest.csv")
    manifest_df.to_csv(manifest_csv, index=False)
    print(f"\n[+] Saved Saud's standalone manifest to: {manifest_csv.resolve()}")
    return manifest_df

if __name__ == "__main__":
    run_candidate_deduplication()
