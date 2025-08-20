#!/usr/bin/env python3

import os
import argparse
import sys
import hashlib
from tqdm import tqdm
import requests
import zipfile
import tarfile
import shutil
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.helper_utilities.visualization_and_metrics import create_directory
DATASETS = {
    'lfw': {
        'name': 'Labeled Faces in the Wild',
        'urls': [
            'http://vis-www.cs.umass.edu/lfw/lfw.tgz',
            'http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz'
        ],
        'dest_dir': 'data/face/LFW/raw',
        'size_mb': 180,
        'md5': {
            'lfw.tgz': '93152e5753f347d7fc4841e0734f5289',
            'lfw-deepfunneled.tgz': '68331da3eb755a505a502b5aacb3c201'
        }
    },
    'celeba': {
        'name': 'CelebA Dataset',
        'urls': [
            'https://mmlab.ie.cuhk.edu.hk/projects/CelebA/files/img_align_celeba.zip'
        ],
        'dest_dir': 'data/face/CelebA/raw',
        'size_mb': 1300,
        'md5': {
            'img_align_celeba.zip': '00d2c5bc6d35e252742224ab0c1e8fcb'
        },
        CelebA requires manual download from:
        https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
        Please download the 'Aligned&Cropped Images' file and place it in:
        {dest_dir}
    },
    'nist': {
        'name': 'NIST Special Database 4',
        'urls': [],
        'dest_dir': 'data/fingerprint/NIST-SD4/raw',
        'size_mb': 40,
        NIST SD4 requires manual download due to license agreement:
        https://www.nist.gov/srd/nist-special-database-4
        Please download the dataset and place it in:
        {dest_dir}
    },
    'fvc2004': {
        'name': 'FVC2004 Dataset',
        'urls': [],
        'dest_dir': 'data/fingerprint/FVC2004/raw',
        'size_mb': 50,
        FVC2004 requires manual download due to license agreement:
        http://bias.csr.unibo.it/fvc2004/download.asp
        Please download the dataset and place it in:
        {dest_dir}
    }
}
def calculate_md5(file_path):
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()
def download_file(url, dest_path, desc=None):
    Download a file from URL to destination path with progress bar.
    Args:
        url: URL to download from
        dest_path: Path to save the file
        desc: Description for progress bar
    Returns:
        bool: True if successful, False otherwise
    try:
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024
        desc = desc or os.path.basename(url)
        with open(dest_path, 'wb') as f, tqdm(
                desc=desc,
                total=total_size,
                unit='iB',
                unit_scale=True,
                unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(block_size):
                size = f.write(data)
                bar.update(size)
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        if os.path.exists(dest_path):
            os.remove(dest_path)
        return False
def extract_archive(file_path, dest_dir):
    Extract an archive file.
    Args:
        file_path: Path to the archive file
        dest_dir: Directory to extract to
    Returns:
        bool: True if successful, False otherwise
    try:
        print(f"Extracting {file_path} to {dest_dir}...")
        if file_path.endswith('.zip'):
            with zipfile.ZipFile(file_path, 'r') as zip_ref:
                zip_ref.extractall(dest_dir)
        elif file_path.endswith(('.tar.gz', '.tgz')):
            with tarfile.open(file_path, 'r:gz') as tar_ref:
                tar_ref.extractall(dest_dir)
        elif file_path.endswith('.tar'):
            with tarfile.open(file_path, 'r:') as tar_ref:
                tar_ref.extractall(dest_dir)
        else:
            print(f"Unsupported archive format: {file_path}")
            return False
        print(f"Extraction complete: {file_path}")
        return True
    except Exception as e:
        print(f"Error extracting {file_path}: {e}")
        return False
def download_dataset(dataset_key, force=False, no_extract=False):
    Download and extract a dataset.
    Args:
        dataset_key: Key of the dataset in DATASETS dictionary
        force: Force download even if files exist
        no_extract: Don't extract the downloaded archives
    Returns:
        bool: True if successful, False otherwise
    if dataset_key not in DATASETS:
        print(f"Dataset '{dataset_key}' not found!")
        return False
    dataset = DATASETS[dataset_key]
    dest_dir = dataset['dest_dir']
    create_directory(dest_dir)
    if not dataset['urls']:
        print(f"\n{dataset['name']} requires manual download:")
        print(dataset['manual_download_info'].format(dest_dir=os.path.abspath(dest_dir)))
        return True
    all_success = True
    downloaded_files = []
    for url in dataset['urls']:
        filename = os.path.basename(url)
        dest_path = os.path.join(dest_dir, filename)
        if os.path.exists(dest_path) and not force:
            if 'md5' in dataset and filename in dataset['md5']:
                if calculate_md5(dest_path) == dataset['md5'][filename]:
                    print(f"{filename} already exists with correct MD5 hash.")
                    downloaded_files.append(dest_path)
                    continue
                else:
                    print(f"{filename} exists but MD5 hash is incorrect. Re-downloading...")
            else:
                print(f"{filename} already exists. Use --force to re-download.")
                downloaded_files.append(dest_path)
                continue
        print(f"Downloading {dataset['name']} from {url}...")
        if download_file(url, dest_path, desc=f"Downloading {filename}"):
            if 'md5' in dataset and filename in dataset['md5']:
                if calculate_md5(dest_path) != dataset['md5'][filename]:
                    print(f"MD5 hash mismatch for {filename}! The download may be corrupted.")
                    all_success = False
                    continue
            downloaded_files.append(dest_path)
        else:
            all_success = False
    if not no_extract and all_success and downloaded_files:
        for file_path in downloaded_files:
            if not extract_archive(file_path, dest_dir):
                all_success = False
    if all_success:
        print(f"\n{dataset['name']} downloaded and ready for preprocessing!")
    else:
        print(f"\nThere were issues downloading {dataset['name']}. Please try again or download manually.")
    return all_success
def setup_data_directory():
    directory_structure = {
        'data/face/LFW/raw': None,
        'data/face/LFW/processed': None,
        'data/face/CelebA/raw': None,
        'data/face/CelebA/processed': None,
        'data/fingerprint/NIST-SD4/raw': None,
        'data/fingerprint/NIST-SD4/processed': None,
        'data/fingerprint/FVC2004/raw': None,
        'data/fingerprint/FVC2004/processed': None,
    }
    for directory in directory_structure:
        create_directory(directory)
    print("Data directory structure created.")
def main():
    parser = argparse.ArgumentParser(description="Download datasets for AdvBiom project")
    parser.add_argument("--datasets", type=str, nargs="+",
                        choices=['lfw', 'celeba', 'nist', 'fvc2004', 'all'],
                        default=['all'], help="Datasets to download")
    parser.add_argument("--force", action="store_true",
                        help="Force download even if files exist")
    parser.add_argument("--no-extract", action="store_true",
                        help="Don't extract the downloaded archives")
    parser.add_argument("--setup-only", action="store_true",
                        help="Only set up directory structure, don't download datasets")
    args = parser.parse_args()
    setup_data_directory()
    if args.setup_only:
        return
    if 'all' in args.datasets:
        datasets_to_download = list(DATASETS.keys())
    else:
        datasets_to_download = args.datasets
    for dataset_key in datasets_to_download:
        print(f"\n{'='*20} Downloading {DATASETS[dataset_key]['name']} {'='*20}")
        download_dataset(dataset_key, args.force, args.no_extract)
if __name__ == "__main__":
    main()
