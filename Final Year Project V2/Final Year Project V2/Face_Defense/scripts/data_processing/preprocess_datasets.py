#!/usr/bin/env python3

import os
import argparse
import subprocess
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.helper_utilities.visualization_and_metrics import create_directory
def setup_directories(preserve_original=True):
        preserve_original: If True, keep original dataset intact
    Returns:
        dict: Dictionary of dataset directory paths
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    face_dir = os.path.join(data_dir, "face")
    lfw_dir = os.path.join(face_dir, "LFW")
    casia_dir = os.path.join(face_dir, "CASIA-WebFace")
    fingerprint_dir = os.path.join(data_dir, "fingerprint")
    nist_dir = os.path.join(fingerprint_dir, "NIST-SD4")
    fvc_dir = os.path.join(fingerprint_dir, "FVC2004")
    dataset_dirs = {
        "lfw": {
            "input": lfw_dir,
            "output": lfw_dir,
        },
        "casia": {
            "input": casia_dir,
            "output": casia_dir,
        },
        "nist": {
            "input": nist_dir,
            "output": nist_dir,
        },
        "fvc": {
            "input": fvc_dir,
            "output": fvc_dir,
        },
    }
    return dataset_dirs
def run_preprocessing(datasets=None, preserve_original=True):
    Run preprocessing for specified datasets.
    Args:
        datasets: List of dataset names to preprocess (if None, process all)
        preserve_original: If True, keep original dataset intact
    if datasets is None:
        datasets = ["lfw", "casia", "nist", "fvc"]
    dataset_dirs = setup_directories(preserve_original)
    preprocess_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preprocessing")
    face_script = os.path.join(preprocess_dir, "face_preprocessing.py")
    fingerprint_script = os.path.join(preprocess_dir, "fingerprint_preprocessing.py")
    if "lfw" in datasets:
        print("\n=== Preprocessing LFW Dataset ===")
        cmd = [
            sys.executable, face_script,
            "--dataset", "lfw",
            "--input_dir", dataset_dirs["lfw"]["input"],
            "--output_dir", dataset_dirs["lfw"]["output"]
        ]
        subprocess.run(cmd)
    if "casia" in datasets:
        print("\n=== Preprocessing CASIA-WebFace Dataset ===")
        cmd = [
            sys.executable, face_script,
            "--dataset", "casia",
            "--input_dir", dataset_dirs["casia"]["input"],
            "--output_dir", dataset_dirs["casia"]["output"],
            "--subset"
        ]
        subprocess.run(cmd)
    if "nist" in datasets:
        print("\n=== Preprocessing NIST SD4 Dataset ===")
        cmd = [
            sys.executable, fingerprint_script,
            "--dataset", "nist",
            "--input_dir", dataset_dirs["nist"]["input"],
            "--output_dir", dataset_dirs["nist"]["output"]
        ]
        subprocess.run(cmd)
    if "fvc" in datasets:
        print("\n=== Preprocessing FVC2004 Dataset ===")
        cmd = [
            sys.executable, fingerprint_script,
            "--dataset", "fvc",
            "--input_dir", dataset_dirs["fvc"]["input"],
            "--output_dir", dataset_dirs["fvc"]["output"]
        ]
        subprocess.run(cmd)
    print("\n=== Preprocessing Complete ===")
    print("Processed datasets:")
    for dataset in datasets:
        print(f"- {dataset.upper()}: {dataset_dirs[dataset]['output']}")
def main():
    parser = argparse.ArgumentParser(description="Preprocess all datasets for AdvBiom project")
    parser.add_argument("--datasets", type=str, nargs="+",
                        choices=["lfw", "casia", "nist", "fvc", "all"],
                        default=["all"], help="Datasets to preprocess")
    parser.add_argument("--preserve-original", action="store_true",
                        help="Preserve original dataset files")
    args = parser.parse_args()
    if "all" in args.datasets:
        datasets = ["lfw", "casia", "nist", "fvc"]
    else:
        datasets = args.datasets
    run_preprocessing(datasets, args.preserve_original)
if __name__ == "__main__":
    main()
