Script to download and extract the LFW (Labeled Faces in the Wild) dataset
import os
import sys
import urllib.request
import tarfile
import shutil
from pathlib import Path
LFW_URL = "http://vis-www.cs.umass.edu/lfw/lfw.tgz"
DOWNLOAD_PATH = "lfw.tgz"
EXTRACT_PATH = "lfw"
TARGET_DIR = "."
def download_lfw():
    Download the LFW dataset if it doesn't exist locally
    if os.path.exists(DOWNLOAD_PATH):
        print(f"Found existing download at {DOWNLOAD_PATH}")
        return
    print(f"Downloading LFW dataset from {LFW_URL}...")
    try:
        urllib.request.urlretrieve(LFW_URL, DOWNLOAD_PATH)
        print("Download complete!")
    except Exception as e:
        print(f"Error downloading LFW dataset: {e}")
        sys.exit(1)
def extract_lfw():
    Extract the downloaded LFW dataset
    if not os.path.exists(DOWNLOAD_PATH):
        print(f"Download file {DOWNLOAD_PATH} not found!")
        return
    print(f"Extracting {DOWNLOAD_PATH}...")
    try:
        with tarfile.open(DOWNLOAD_PATH, "r:gz") as tar:
            tar.extractall(path=".")
        print("Extraction complete!")
    except Exception as e:
        print(f"Error extracting LFW dataset: {e}")
        sys.exit(1)
def organize_files():
    Organize the extracted files and clean up
    if not os.path.exists(EXTRACT_PATH):
        print(f"Extracted folder {EXTRACT_PATH} not found!")
        return
    if EXTRACT_PATH == TARGET_DIR:
        print("Files already in the correct location.")
        return
    print(f"Moving files from {EXTRACT_PATH} to {TARGET_DIR}...")
    extracted_path = Path(EXTRACT_PATH)
    target_path = Path(TARGET_DIR)
    for item in extracted_path.iterdir():
        if item.is_dir():
            dest_dir = target_path / item.name
            dest_dir.mkdir(exist_ok=True)
            for file in item.iterdir():
                shutil.copy2(file, dest_dir / file.name)
        else:
            shutil.copy2(item, target_path / item.name)
    print("File organization complete!")
    print("Cleaning up temporary files...")
    if os.path.exists(DOWNLOAD_PATH):
        os.remove(DOWNLOAD_PATH)
    if os.path.exists(EXTRACT_PATH) and EXTRACT_PATH != TARGET_DIR:
        shutil.rmtree(EXTRACT_PATH)
    print("Cleanup complete!")
def count_subjects_and_images():
    Count the number of subjects and images in the dataset
    subjects = 0
    images = 0
    for root, dirs, files in os.walk(TARGET_DIR):
        if root == TARGET_DIR:
            subjects = len(dirs)
        for file in files:
            if file.endswith(('.jpg', '.jpeg', '.png')):
                images += 1
    print(f"LFW Dataset statistics:")
    print(f"- Total subjects: {subjects}")
    print(f"- Total images: {images}")
    subjects_with_multiple_images = 0
    for root, dirs, files in os.walk(TARGET_DIR):
        if root != TARGET_DIR and len([f for f in files if f.endswith(('.jpg', '.jpeg', '.png'))]) >= 2:
            subjects_with_multiple_images += 1
    print(f"- Subjects with 2+ images: {subjects_with_multiple_images}")
def main():
    Main function to download and extract the LFW dataset
    print("=== LFW Dataset Downloader ===")
    if os.path.exists(TARGET_DIR) and any(os.scandir(TARGET_DIR)):
        print(f"Files already exist in {TARGET_DIR}.")
        user_input = input("Do you want to redownload the dataset? (y/n): ")
        if user_input.lower() != 'y':
            print("Skipping download.")
            count_subjects_and_images()
            return
    download_lfw()
    extract_lfw()
    organize_files()
    count_subjects_and_images()
    print("LFW dataset has been successfully downloaded and extracted!")
    print("You can now proceed with preprocessing steps.")
if __name__ == "__main__":
    main()
