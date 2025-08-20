#!/usr/bin/env python3

import os
import argparse
from collections import defaultdict
import glob
from PIL import Image
import json
from tqdm import tqdm
def count_files(directory, extensions=None):
    count = 0
    for root, _, files in os.walk(directory):
        for file in files:
            if extensions is None or any(file.lower().endswith(ext) for ext in extensions):
                count += 1
    return count
def analyze_lfw(lfw_dir):
    print(f"\n=== Analyzing LFW Dataset: {lfw_dir} ===")
    if not os.path.isdir(lfw_dir):
        print(f"Directory not found: {lfw_dir}")
        return None
    person_dirs = [d for d in os.listdir(lfw_dir) if os.path.isdir(os.path.join(lfw_dir, d))]
    if not person_dirs:
        print("No person directories found.")
        return None
    stats = {
        "num_identities": len(person_dirs),
        "num_images": 0,
        "min_images_per_identity": float('inf'),
        "max_images_per_identity": 0,
        "identities_with_multiple_images": 0,
        "image_extensions": defaultdict(int)
    }
    images_per_identity = []
    for person in tqdm(person_dirs, desc="Analyzing identities"):
        person_dir = os.path.join(lfw_dir, person)
        image_files = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']:
            for file in glob.glob(os.path.join(person_dir, f"*{ext}")):
                image_files.append(file)
                stats["image_extensions"][ext] += 1
        num_images = len(image_files)
        images_per_identity.append(num_images)
        stats["num_images"] += num_images
        if num_images > 0:
            stats["min_images_per_identity"] = min(stats["min_images_per_identity"], num_images)
            stats["max_images_per_identity"] = max(stats["max_images_per_identity"], num_images)
            if num_images > 1:
                stats["identities_with_multiple_images"] += 1
    if stats["num_identities"] > 0:
        stats["avg_images_per_identity"] = stats["num_images"] / stats["num_identities"]
    print(f"Number of identities: {stats['num_identities']}")
    print(f"Total images: {stats['num_images']}")
    print(f"Images per identity: Avg={stats['avg_images_per_identity']:.2f}, Min={stats['min_images_per_identity']}, Max={stats['max_images_per_identity']}")
    print(f"Identities with multiple images: {stats['identities_with_multiple_images']} ({stats['identities_with_multiple_images']/stats['num_identities']*100:.2f}%)")
    print("Image extensions:")
    for ext, count in stats["image_extensions"].items():
        print(f"  {ext}: {count}")
    return stats
def analyze_casia(casia_dir):
    print(f"\n=== Analyzing CASIA-WebFace Dataset: {casia_dir} ===")
    if not os.path.isdir(casia_dir):
        print(f"Directory not found: {casia_dir}")
        return None
    person_dirs = [d for d in os.listdir(casia_dir) if os.path.isdir(os.path.join(casia_dir, d))]
    if not person_dirs:
        print("No person directories found.")
        return None
    stats = {
        "num_identities": len(person_dirs),
        "num_images": 0,
        "min_images_per_identity": float('inf'),
        "max_images_per_identity": 0,
        "image_extensions": defaultdict(int)
    }
    images_per_identity = []
    for person in tqdm(person_dirs, desc="Analyzing identities"):
        person_dir = os.path.join(casia_dir, person)
        image_files = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']:
            for file in glob.glob(os.path.join(person_dir, f"*{ext}")):
                image_files.append(file)
                stats["image_extensions"][ext] += 1
        num_images = len(image_files)
        images_per_identity.append(num_images)
        stats["num_images"] += num_images
        if num_images > 0:
            stats["min_images_per_identity"] = min(stats["min_images_per_identity"], num_images)
            stats["max_images_per_identity"] = max(stats["max_images_per_identity"], num_images)
    if stats["num_identities"] > 0:
        stats["avg_images_per_identity"] = stats["num_images"] / stats["num_identities"]
    print(f"Number of identities: {stats['num_identities']}")
    print(f"Total images: {stats['num_images']}")
    print(f"Images per identity: Avg={stats['avg_images_per_identity']:.2f}, Min={stats['min_images_per_identity']}, Max={stats['max_images_per_identity']}")
    print("Image extensions:")
    for ext, count in stats["image_extensions"].items():
        print(f"  {ext}: {count}")
    return stats
def analyze_fingerprints(dataset_dir, dataset_name):
    print(f"\n=== Analyzing {dataset_name} Dataset: {dataset_dir} ===")
    if not os.path.isdir(dataset_dir):
        print(f"Directory not found: {dataset_dir}")
        return None
    stats = {
        "num_images": 0,
        "subdirectories": [],
        "image_extensions": defaultdict(int),
        "image_dimensions": defaultdict(int)
    }
    image_files = []
    for ext in ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.wsq']:
        image_files.extend(glob.glob(os.path.join(dataset_dir, '**', f"*{ext}"), recursive=True))
    sample_size = min(100, len(image_files))
    sampled_files = image_files[:sample_size] if sample_size < len(image_files) else image_files
    for img_path in tqdm(sampled_files, desc=f"Analyzing {dataset_name} images"):
        try:
            ext = os.path.splitext(img_path)[1].lower()
            stats["image_extensions"][ext] += 1
            try:
                img = Image.open(img_path)
                dimensions = f"{img.width}x{img.height}"
                stats["image_dimensions"][dimensions] += 1
                img.close()
            except Exception as e:
                pass
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    subdirs = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    stats["subdirectories"] = subdirs
    stats["num_images"] = len(image_files)
    print(f"Total images: {stats['num_images']}")
    if subdirs:
        print("Subdirectories:")
        for subdir in subdirs:
            subdir_path = os.path.join(dataset_dir, subdir)
            subdir_image_count = count_files(subdir_path, extensions=['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.wsq'])
            print(f"  {subdir}: {subdir_image_count} images")
    print("Image extensions:")
    for ext, count in stats["image_extensions"].items():
        percentage = (count / sample_size) * 100 if sample_size > 0 else 0
        print(f"  {ext}: {count} ({percentage:.2f}% of sample)")
    print("Image dimensions (sampled):")
    for dims, count in stats["image_dimensions"].items():
        percentage = (count / sample_size) * 100 if sample_size > 0 else 0
        print(f"  {dims}: {count} ({percentage:.2f}% of sample)")
    return stats
def save_stats(stats, output_file):
    try:
        with open(output_file, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"Statistics saved to {output_file}")
    except Exception as e:
        print(f"Error saving statistics: {e}")
def main():
    parser = argparse.ArgumentParser(description="Analyze dataset statistics for AdvBiom project")
    parser.add_argument("--lfw", type=str, help="Path to LFW dataset")
    parser.add_argument("--casia", type=str, help="Path to CASIA-WebFace dataset")
    parser.add_argument("--nist", type=str, help="Path to NIST-SD4 dataset")
    parser.add_argument("--fvc", type=str, help="Path to FVC2004 dataset")
    parser.add_argument("--output", type=str, default="dataset_stats.json",
                        help="Output JSON file for statistics")
    args = parser.parse_args()
    all_stats = {}
    if args.lfw:
        all_stats["lfw"] = analyze_lfw(args.lfw)
    if args.casia:
        all_stats["casia"] = analyze_casia(args.casia)
    if args.nist:
        all_stats["nist"] = analyze_fingerprints(args.nist, "NIST-SD4")
    if args.fvc:
        all_stats["fvc"] = analyze_fingerprints(args.fvc, "FVC2004")
    if all_stats and args.output:
        save_stats(all_stats, args.output)
    if not (args.lfw or args.casia or args.nist or args.fvc):
        parser.print_help()
if __name__ == "__main__":
    main()
