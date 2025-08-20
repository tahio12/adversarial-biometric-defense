#!/usr/bin/env python3

import os
import subprocess
import sys
import argparse
from pathlib import Path
def run_preprocessing(input_dir, output_dir, img_size, use_gpu, debug):
    if not os.path.exists(input_dir):
        print(f"❌ Skipping {input_dir} - directory not found")
    script_path = os.path.join("scripts", "fingerprint_preprocessing.py")
    if not os.path.exists(script_path):
        print(f"❌ Critical Error: Preprocessing script not found at {script_path}")
        return False
    cmd = [
        sys.executable, script_path,
        "--input_dir", input_dir,
        "--output_dir", output_dir,
        "--img_size", str(img_size)
    ]
    if use_gpu:
        cmd.append("--use_gpu")
    if debug:
        cmd.append("--debug")
    print(f"🔄 Processing: {Path(input_dir).name}")
    print(f"   -> Output: {output_dir}")
    if use_gpu:
        print("   -> Mode: 🚀 GPU Accelerated")
    else:
        print("   -> Mode: 💻 CPU Processing")
    try:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in iter(process.stdout.readline, ''):
            if line.strip():
                print(f"   {line.strip()}")
        process.wait()
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, cmd)
        print(f"✅ Successfully processed {Path(input_dir).name}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error processing {Path(input_dir).name}:")
        print(f"   - Script exited with error code {e.returncode}")
        return False
def discover_datasets(base_dir):
    datasets = []
    if not os.path.exists(base_dir):
        print(f"❌ Base directory not found: {base_dir}")
        return datasets
    for fvc_year in ["FVC2000", "FVC2002", "FVC2004"]:
        fvc_path = os.path.join(base_dir, fvc_year)
        if os.path.exists(fvc_path):
            dbs_path = os.path.join(fvc_path, "Dbs")
            if os.path.exists(dbs_path):
                for db_dir in os.listdir(dbs_path):
                    if db_dir.startswith("Db") and os.path.isdir(os.path.join(dbs_path, db_dir)):
                        input_path = f"{fvc_year}/Dbs/{db_dir}"
                        output_name = f"{fvc_year.lower()}_{db_dir.lower()}"
                        description = f"{fvc_year} {db_dir}"
                        datasets.append((input_path, output_name, description))
    socofing_path = os.path.join(base_dir, "SOCOFing")
    if os.path.exists(socofing_path):
        for subdir in ["Real", "Altered"]:
            subdir_path = os.path.join(socofing_path, subdir)
            if os.path.exists(subdir_path):
                input_path = f"SOCOFing/{subdir}"
                output_name = f"socofing_{subdir.lower()}"
                description = f"SOCOFing {subdir}"
                datasets.append((input_path, output_name, description))
    nist_variants = [
        ("NIST-SD4/images", "nist_sd4", "NIST SD4"),
        ("NIST-SD14/images", "nist_sd14", "NIST SD14"),
        ("NIST_SD4", "nist_sd4_alt", "NIST SD4 Alt"),
        ("NIST_SD14", "nist_sd14_alt", "NIST SD14 Alt"),
    ]
    for input_path, output_name, description in nist_variants:
        full_path = os.path.join(base_dir, input_path)
        if os.path.exists(full_path):
            datasets.append((input_path, output_name, description))
    other_datasets = [
        ("FingerNet", "fingernet", "FingerNet"),
        ("FingerprintNet", "fingerprintnet", "FingerprintNet"),
        ("PolyU", "polyu", "PolyU Fingerprint"),
    ]
    for input_path, output_name, description in other_datasets:
        full_path = os.path.join(base_dir, input_path)
        if os.path.exists(full_path):
            datasets.append((input_path, output_name, description))
    return datasets
def main(args):
    fingerprint_data_dir = "data/fingerprint"
    output_base_dir = "data/fingerprint_processed"
    os.makedirs(output_base_dir, exist_ok=True)
    print("🔍 Discovering available datasets...")
    datasets = discover_datasets(fingerprint_data_dir)
    if not datasets:
        print(f"❌ No datasets found in {fingerprint_data_dir}")
        print("💡 Make sure your datasets are properly organized in the fingerprint directory")
        return
    print("=" * 80)
    print("🔬 FINGERPRINT DATASET BATCH PROCESSING")
    print("=" * 80)
    if args.gpu:
        print("🚀 GPU acceleration enabled")
    else:
        print("💻 CPU processing mode")
    print(f"📊 Total datasets to process: {len(datasets)}")
    print(f"📁 Output directory: {output_base_dir}")
    print("=" * 80)
    if args.only:
        datasets = [d for d in datasets if d[1] == args.only]
        if not datasets:
            print(f"❌ Dataset '{args.only}' not found.")
            print("Available datasets:")
            all_datasets = discover_datasets(fingerprint_data_dir)
            for _, name, desc in all_datasets:
                print(f"  - {name} ({desc})")
            return
    successful, failed, skipped = 0, 0, 0
    for i, (input_path, output_name, description) in enumerate(datasets, 1):
        print(f"\n📋 Dataset {i}/{len(datasets)}: {description}")
        print("-" * 60)
        input_dir = os.path.join(fingerprint_data_dir, input_path)
        output_dir = os.path.join(output_base_dir, output_name)
        if not args.force and os.path.exists(output_dir) and os.listdir(output_dir):
            print(f"⏭️  Skipping {output_name} - already processed. Use --force to re-process.")
            skipped += 1
            continue
        if run_preprocessing(input_dir, output_dir, args.img_size, args.gpu, args.debug):
            successful += 1
        else:
            failed += 1
    print("\n" + "=" * 80)
    print("📊 BATCH PROCESSING SUMMARY")
    print("=" * 80)
    print(f"✅ Successfully processed: {successful} datasets")
    print(f"⏭️  Skipped (already done): {skipped} datasets")
    print(f"❌ Failed: {failed} datasets")
    print(f"📈 Success rate: {(successful/(successful+failed)*100):.1f}%" if (successful+failed) > 0 else "N/A")
    if failed > 0:
        print("\n⚠️  Some datasets failed to process. Consider running with --debug for more details.")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch preprocess fingerprint datasets with optional GPU acceleration.")
    parser.add_argument("--gpu", action="store_true", help="Enable GPU acceleration for preprocessing.")
    parser.add_argument("--force", action="store_true", help="Force reprocessing of datasets that are already processed.")
    parser.add_argument("--debug", action="store_true", help="Enable debug output for individual scripts.")
    parser.add_argument("--img_size", type=int, default=256, help="Image size for preprocessing (default: 256)")
    parser.add_argument("--only", type=str, help="Process only this specific dataset (e.g., 'nist_sd4')")
    args = parser.parse_args()
    main(args)
