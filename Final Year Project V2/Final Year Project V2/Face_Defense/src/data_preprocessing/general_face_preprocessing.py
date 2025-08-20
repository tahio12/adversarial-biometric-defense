#!/usr/bin/env python3

import os
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from facenet_pytorch import MTCNN
from tqdm import tqdm
import shutil
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.helper_utilities.visualization_and_metrics import create_directory
STANDARD_SIZE = (112, 112)
MTCNN_MARGIN = 20
def setup_face_detector(device='cuda' if torch.cuda.is_available() else 'cpu',
                        image_size=STANDARD_SIZE[0], margin=MTCNN_MARGIN):
    Set up MTCNN face detector and aligner.
    Args:
        device: Device to run detection on ('cuda' or 'cpu')
        image_size: Output image size
        margin: Margin around the face in pixels
    Returns:
        MTCNN detector instance
    print(f"Setting up MTCNN on device: {device}")
    return MTCNN(
        image_size=image_size,
        margin=margin,
        device=device,
        keep_all=False,
        post_process=True,
    )
def process_image(img_path, detector, output_path, min_confidence=0.9):
    Process a single face image.
    Args:
        img_path: Path to input image
        detector: MTCNN detector
        output_path: Path to save processed image
        min_confidence: Minimum confidence for face detection
    Returns:
        True if face was detected and saved, False otherwise
    try:
        img = Image.open(img_path).convert('RGB')
        boxes, probs = detector.detect(img)
        if boxes is None or len(boxes) == 0 or probs[0] < min_confidence:
            return False
        face = detector(img)
        if face is None:
            return False
        face_pil = transforms.ToPILImage()(face)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        face_pil.save(output_path)
        return True
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return False
def process_lfw_dataset(input_dir, output_dir, detector, min_confidence=0.9):
    Process the LFW dataset.
    Args:
        input_dir: Directory containing LFW dataset
        output_dir: Directory to save processed images
        detector: MTCNN detector
        min_confidence: Minimum confidence for face detection
    create_directory(output_dir)
    lfw_dirs = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]
    print(f"Processing LFW dataset: {len(lfw_dirs)} identities found")
    total_images = 0
    processed_images = 0
    identities_with_multiple = 0
    for identity in tqdm(lfw_dirs, desc="Processing LFW identities"):
        identity_dir = os.path.join(input_dir, identity)
        output_identity_dir = os.path.join(output_dir, identity)
        create_directory(output_identity_dir)
        image_files = [f for f in os.listdir(identity_dir)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if len(image_files) >= 1:
            total_images += len(image_files)
            processed_count = 0
            for img_file in image_files:
                input_path = os.path.join(identity_dir, img_file)
                output_path = os.path.join(output_identity_dir, img_file)
                if process_image(input_path, detector, output_path, min_confidence):
                    processed_count += 1
            processed_images += processed_count
            if processed_count >= 2:
                identities_with_multiple += 1
            if processed_count == 0:
                shutil.rmtree(output_identity_dir)
    print(f"LFW processing complete:")
    print(f"Total images: {total_images}")
    print(f"Successfully processed images: {processed_images} ({processed_images/total_images*100:.2f}%)")
    print(f"Identities with 2+ images: {identities_with_multiple}")
def process_casia_webface(input_dir, output_dir, detector, min_confidence=0.9, max_per_identity=None):
    Process the CASIA-WebFace dataset.
    Args:
        input_dir: Directory containing CASIA-WebFace dataset
        output_dir: Directory to save processed images
        detector: MTCNN detector
        min_confidence: Minimum confidence for face detection
        max_per_identity: Maximum number of images to process per identity (for subset creation)
    create_directory(output_dir)
    identity_dirs = [d for d in os.listdir(input_dir)
                    if os.path.isdir(os.path.join(input_dir, d))]
    print(f"Processing CASIA-WebFace dataset: {len(identity_dirs)} identities found")
    total_images = 0
    processed_images = 0
    for identity in tqdm(identity_dirs, desc="Processing CASIA identities"):
        identity_dir = os.path.join(input_dir, identity)
        output_identity_dir = os.path.join(output_dir, identity)
        create_directory(output_identity_dir)
        image_files = [f for f in os.listdir(identity_dir)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if max_per_identity and len(image_files) > max_per_identity:
            image_files = image_files[:max_per_identity]
        if len(image_files) >= 1:
            total_images += len(image_files)
            processed_count = 0
            for img_file in image_files:
                input_path = os.path.join(identity_dir, img_file)
                output_path = os.path.join(output_identity_dir, img_file)
                if process_image(input_path, detector, output_path, min_confidence):
                    processed_count += 1
            processed_images += processed_count
            if processed_count == 0:
                shutil.rmtree(output_identity_dir)
    print(f"CASIA-WebFace processing complete:")
    print(f"Total images: {total_images}")
    print(f"Successfully processed images: {processed_images} ({processed_images/total_images*100:.2f}%)")
def preprocess_lfw(input_base_dir, output_base_dir):
    Preprocess the LFW dataset.
    Args:
        input_base_dir: Base directory containing raw LFW data
        output_base_dir: Base directory to save processed LFW data
    lfw_input_dir = os.path.join(input_base_dir, "raw", "lfw-deepfunneled")
    lfw_output_dir = os.path.join(output_base_dir, "processed")
    detector = setup_face_detector()
    process_lfw_dataset(lfw_input_dir, lfw_output_dir, detector)
    print("LFW preprocessing complete.")
def preprocess_casia_webface(input_base_dir, output_base_dir, subset_size=None):
    Preprocess the CASIA-WebFace dataset.
    Args:
        input_base_dir: Base directory containing raw CASIA-WebFace data
        output_base_dir: Base directory to save processed CASIA-WebFace data
        subset_size: If not None, create a subset with specified max identities
    casia_input_dir = os.path.join(input_base_dir, "raw")
    casia_output_dir = os.path.join(output_base_dir, "processed")
    detector = setup_face_detector()
    process_casia_webface(casia_input_dir, casia_output_dir, detector,
                          max_per_identity=50 if subset_size else None)
    print("CASIA-WebFace preprocessing complete.")
def main():
    parser = argparse.ArgumentParser(description="Preprocess face recognition datasets")
    parser.add_argument("--dataset", type=str, choices=['lfw', 'casia', 'all'],
                        required=True, help="Dataset to preprocess")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory containing the raw dataset")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save the processed dataset")
    parser.add_argument("--subset", action="store_true",
                        help="Create a smaller subset of the CASIA-WebFace dataset")
    args = parser.parse_args()
    if args.dataset == 'lfw' or args.dataset == 'all':
        preprocess_lfw(args.input_dir, args.output_dir)
    if args.dataset == 'casia' or args.dataset == 'all':
        preprocess_casia_webface(args.input_dir, args.output_dir,
                                subset_size=1000 if args.subset else None)
if __name__ == "__main__":
    main()
