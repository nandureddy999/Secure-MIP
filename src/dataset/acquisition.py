"""
Dataset Acquisition Module for Chest X-Ray Images (Pneumonia).
Kaggle identifier: paultimothymooney/chest-xray-pneumonia

Handles official Kaggle download or safe extraction from verified local archive.
Excludes archive nesting anomalies and OS metadata.
"""

import os
import sys
import shutil
import zipfile
import logging
from pathlib import Path

logger = logging.getLogger("Secure_MIP.DatasetAcquisition")


def check_kaggle_credentials() -> bool:
    """Check if Kaggle credentials are configured via file or environment."""
    kaggle_file = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_file.exists():
        return True
    if "KAGGLE_USERNAME" in os.environ and "KAGGLE_KEY" in os.environ:
        return True
    return False


def get_available_local_archives():
    """Look for pre-downloaded official Kaggle dataset archives."""
    candidates = [
        Path("data/raw/archive.zip"),
        Path("data/raw/chest-xray-pneumonia.zip"),
        Path.home() / "Downloads" / "archive.zip",
        Path.home() / "Downloads" / "chest-xray-pneumonia.zip",
        Path.home() / "Downloads" / "chest_xray.zip",
    ]
    found = [p for p in candidates if p.exists()]
    return found


def extract_canonical_dataset(archive_path: Path, target_dir: Path) -> dict:
    """
    Extract canonical chest X-ray images from archive to target_dir.
    Filters out duplicate nested trees (e.g. chest_xray/chest_xray) and Mac OS metadata.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted_counts = {"TRAIN": 0, "TEST": 0, "VAL": 0, "UNKNOWN": 0}
    total_extracted = 0

    print(f"Extracting canonical images from {archive_path} to {target_dir}...")
    with zipfile.ZipFile(archive_path, 'r') as z:
        for member in z.infolist():
            filename = member.filename
            # Skip Mac metadata and nested duplicate directory
            if "__MACOSX" in filename or os.path.basename(filename).startswith("._"):
                continue
            if filename.startswith("chest_xray/chest_xray/"):
                continue
            if not filename.lower().endswith(('.jpeg', '.jpg', '.png')):
                continue

            # Standard path inside archive: chest_xray/{split}/{label}/{filename}
            parts = filename.replace('\\', '/').split('/')
            # Find split and label
            split_name = None
            label_name = None
            for p in parts:
                pu = p.upper()
                if pu in ["TRAIN", "TEST", "VAL"]:
                    split_name = pu
                elif pu in ["NORMAL", "PNEUMONIA"]:
                    label_name = pu

            if split_name and label_name:
                dest_folder = target_dir / split_name.lower() / label_name.upper()
                dest_folder.mkdir(parents=True, exist_ok=True)
                dest_path = dest_folder / os.path.basename(filename)

                if not dest_path.exists():
                    with z.open(member) as src, open(dest_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)

                extracted_counts[split_name] = extracted_counts.get(split_name, 0) + 1
                total_extracted += 1

    print(f"Extraction complete. Total canonical images extracted: {total_extracted}")
    for k, v in extracted_counts.items():
        print(f"  - {k}: {v} images")

    return {"total": total_extracted, "splits": extracted_counts}


def acquire_dataset(target_dir: str = "data/raw/chest_xray") -> Path:
    """
    Acquire the Kaggle Chest X-Ray dataset.
    Prioritizes local archive if available to preserve disk space; otherwise uses Kaggle API.
    """
    target_path = Path(target_dir)
    
    # Check if already extracted
    if target_path.exists():
        images = list(target_path.glob("**/*.[jJ][pP][eE][gG]")) + list(target_path.glob("**/*.[jJ][pP][gG]")) + list(target_path.glob("**/*.[pP][nN][gG]"))
        if len(images) >= 5000:
            print(f"Dataset already acquired at {target_path} ({len(images)} images found).")
            return target_path

    local_archives = get_available_local_archives()
    if local_archives:
        archive_path = local_archives[0]
        print(f"Discovered official Kaggle archive at: {archive_path}")
        extract_canonical_dataset(archive_path, target_path)
        return target_path

    # If no local archive, check Kaggle credentials
    if not check_kaggle_credentials():
        raise RuntimeError(
            "Kaggle authentication is not configured and no local archive was found.\n"
            "To authenticate securely without exposing credentials:\n"
            "1. Download your kaggle.json API token from https://www.kaggle.com/settings -> 'Create New Token'.\n"
            "2. Place kaggle.json in ~/.kaggle/kaggle.json (or %USERPROFILE%\\.kaggle\\kaggle.json).\n"
            "   Or set environment variables KAGGLE_USERNAME and KAGGLE_KEY.\n"
            "Never commit kaggle.json to Git or share it in chat."
        )

    # If credentials exist, download via kaggle API
    print("Kaggle credentials found. Downloading paultimothymooney/chest-xray-pneumonia via Kaggle API...")
    import kaggle
    kaggle.api.authenticate()
    download_dir = Path("data/raw")
    download_dir.mkdir(parents=True, exist_ok=True)
    kaggle.api.dataset_download_files("paultimothymooney/chest-xray-pneumonia", path=str(download_dir), unzip=False)
    
    archive = download_dir / "chest-xray-pneumonia.zip"
    if archive.exists():
        extract_canonical_dataset(archive, target_path)
        archive.unlink()  # Free up space
    return target_path


if __name__ == "__main__":
    acquire_dataset()
