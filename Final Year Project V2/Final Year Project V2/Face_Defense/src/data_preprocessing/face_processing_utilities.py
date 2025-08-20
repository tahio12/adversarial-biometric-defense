#!/usr/bin/env python3

import os
import sys
import glob
import numpy as np
from PIL import Image
import logging
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.helper_utilities.visualization_and_metrics import create_directory, save_image
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
DEFAULT_SIZE = (224, 224)
def normalize_face(image, size=DEFAULT_SIZE, rgb=True):
    Normalize a face image for use with recognition models.
    Args:
        image: PIL Image or numpy array
        size: Target size (height, width)
        rgb: Whether to convert to RGB (True) or grayscale (False)
    Returns:
        PIL Image: Normalized face image
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if rgb and image.mode != 'RGB':
        image = image.convert('RGB')
    elif not rgb and image.mode != 'L':
        image = image.convert('L')
    image = image.resize(size, Image.BILINEAR)
    return image
def detect_faces(image, detector_type='haarcascade'):
    Detect faces in an image using various detectors.
    Args:
        image: PIL Image or numpy array
        detector_type: Type of detector to use ('haarcascade', 'dlib', etc.)
    Returns:
        list: List of detected face bounding boxes (x, y, width, height)
    if isinstance(image, Image.Image):
        if image.mode == 'RGB':
            image_np = np.array(image)
        else:
            image_np = np.array(image.convert('RGB'))
    else:
        image_np = image
    faces = []
    if detector_type == 'haarcascade':
        try:
            import cv2
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
        except ImportError:
            logger.error("OpenCV (cv2) is required for Haar Cascade face detection")
    elif detector_type == 'dlib':
        try:
            import dlib
            detector = dlib.get_frontal_face_detector()
            if len(image_np.shape) == 3:
                gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_np
            dlib_faces = detector(gray, 1)
            for face in dlib_faces:
                x = face.left()
                y = face.top()
                w = face.right() - face.left()
                h = face.bottom() - face.top()
                faces.append((x, y, w, h))
        except ImportError:
            logger.error("dlib is required for dlib face detection")
    return faces
def crop_face(image, padding=0.2):
    Detect and crop a face from an image with padding.
    Args:
        image: PIL Image or numpy array
        padding: Padding around the face as a fraction of face size
    Returns:
        PIL Image: Cropped face image or None if no face found
    faces = detect_faces(image)
    if not faces:
        return None
    x, y, w, h = faces[0]
    padding_x = int(w * padding)
    padding_y = int(h * padding)
    if isinstance(image, Image.Image):
        img_w, img_h = image.size
    else:
        img_h, img_w = image.shape[:2]
    x1 = max(0, x - padding_x)
    y1 = max(0, y - padding_y)
    x2 = min(img_w, x + w + padding_x)
    y2 = min(img_h, y + h + padding_y)
    if isinstance(image, Image.Image):
        cropped_face = image.crop((x1, y1, x2, y2))
    else:
        cropped_face = Image.fromarray(image[y1:y2, x1:x2])
    return cropped_face
def preprocess_lfw(input_dir, output_dir, crop_faces=True, preserve_original=False):
    Preprocess the Labeled Faces in the Wild (LFW) dataset.
    Args:
        input_dir: Path to the LFW dataset
        output_dir: Path to store preprocessed images
        crop_faces: Whether to detect and crop faces
        preserve_original: Whether to keep a copy of original images
    logger.info(f"Preprocessing LFW dataset from {input_dir}")
    processed_dir = create_directory(os.path.join(output_dir, 'processed'))
    if preserve_original:
        original_dir = create_directory(os.path.join(output_dir, 'original'))
    person_dirs = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]
    if not person_dirs:
        logger.error(f"No person directories found in {input_dir}")
        return
    logger.info(f"Found {len(person_dirs)} person directories")
    for person in tqdm(person_dirs, desc="Processing people"):
        person_dir = os.path.join(input_dir, person)
        person_processed_dir = create_directory(os.path.join(processed_dir, person))
        if preserve_original:
            person_original_dir = create_directory(os.path.join(original_dir, person))
        image_files = []
        for ext in ['jpg', 'jpeg', 'png', 'bmp', 'tif', 'tiff']:
            image_files.extend(glob.glob(os.path.join(person_dir, f'*.{ext}')))
        if not image_files:
            logger.warning(f"No images found for person {person}")
            continue
        for img_path in image_files:
            try:
                img_name = os.path.basename(img_path)
                image = Image.open(img_path)
                if preserve_original:
                    orig_save_path = os.path.join(person_original_dir, img_name)
                    save_image(image, orig_save_path)
                if crop_faces:
                    cropped_face = crop_face(image)
                    if cropped_face is not None:
                        processed_image = normalize_face(cropped_face)
                    else:
                        logger.warning(f"No face detected in {img_path}, using full image")
                        processed_image = normalize_face(image)
                else:
                    processed_image = normalize_face(image)
                processed_save_path = os.path.join(person_processed_dir, os.path.splitext(img_name)[0] + '.png')
                save_image(processed_image, processed_save_path)
            except Exception as e:
                logger.error(f"Error processing {img_path}: {e}")
    logger.info(f"Finished preprocessing LFW dataset. Processed images saved to {processed_dir}")
def preprocess_celeba(input_dir, output_dir, crop_faces=True, preserve_original=False, annotations_file=None):
    Preprocess the CelebA dataset.
    Args:
        input_dir: Path to the CelebA dataset images
        output_dir: Path to store preprocessed images
        crop_faces: Whether to detect and crop faces
        preserve_original: Whether to keep a copy of original images
        annotations_file: Path to annotations file (if available)
    logger.info(f"Preprocessing CelebA dataset from {input_dir}")
    processed_dir = create_directory(os.path.join(output_dir, 'processed'))
    if preserve_original:
        original_dir = create_directory(os.path.join(output_dir, 'original'))
    bbox_dict = {}
    if annotations_file and os.path.exists(annotations_file):
        try:
            logger.info(f"Loading annotations from {annotations_file}")
            with open(annotations_file, 'r') as f:
                lines = f.readlines()
                start_idx = 1 if lines[0].startswith('image_id') else 0
                for line in lines[start_idx:]:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        img_id = parts[0]
                        bbox = tuple(map(int, parts[1:5]))
                        bbox_dict[img_id] = bbox
            logger.info(f"Loaded {len(bbox_dict)} bounding box annotations")
        except Exception as e:
            logger.error(f"Error loading annotations: {e}")
    image_files = []
    for ext in ['jpg', 'jpeg', 'png', 'bmp']:
        image_files.extend(glob.glob(os.path.join(input_dir, f'*.{ext}')))
    if not image_files:
        logger.error(f"No images found in {input_dir}")
        return
    logger.info(f"Found {len(image_files)} images to process")
    for img_path in tqdm(image_files, desc="Processing CelebA images"):
        try:
            img_name = os.path.basename(img_path)
            img_id = os.path.splitext(img_name)[0]
            image = Image.open(img_path)
            if preserve_original:
                orig_save_path = os.path.join(original_dir, img_name)
                save_image(image, orig_save_path)
            if img_id in bbox_dict and crop_faces:
                x, y, w, h = bbox_dict[img_id]
                padding = 0.2
                padding_x = int(w * padding)
                padding_y = int(h * padding)
                img_w, img_h = image.size
                x1 = max(0, x - padding_x)
                y1 = max(0, y - padding_y)
                x2 = min(img_w, x + w + padding_x)
                y2 = min(img_h, y + h + padding_y)
                cropped_face = image.crop((x1, y1, x2, y2))
                processed_image = normalize_face(cropped_face)
            elif crop_faces:
                cropped_face = crop_face(image)
                if cropped_face is not None:
                    processed_image = normalize_face(cropped_face)
                else:
                    logger.warning(f"No face detected in {img_path}, using full image")
                    processed_image = normalize_face(image)
            else:
                processed_image = normalize_face(image)
            processed_save_path = os.path.join(processed_dir, f"{img_id}.png")
            save_image(processed_image, processed_save_path)
        except Exception as e:
            logger.error(f"Error processing {img_path}: {e}")
    logger.info(f"Finished preprocessing CelebA dataset. Processed images saved to {processed_dir}")
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Preprocess face datasets")
    parser.add_argument("--lfw", type=str, help="Path to LFW dataset")
    parser.add_argument("--celeba", type=str, help="Path to CelebA dataset")
    parser.add_argument("--celeba_annotations", type=str, help="Path to CelebA bounding box annotations file")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for preprocessed data")
    parser.add_argument("--no_crop", action="store_true", help="Disable face cropping")
    parser.add_argument("--preserve_original", action="store_true", help="Keep copies of original images")
    args = parser.parse_args()
    crop_faces = not args.no_crop
    if args.lfw:
        preprocess_lfw(args.lfw, os.path.join(args.output_dir, 'lfw'), crop_faces, args.preserve_original)
    if args.celeba:
        preprocess_celeba(args.celeba, os.path.join(args.output_dir, 'celeba'),
                          crop_faces, args.preserve_original, args.celeba_annotations)
    if not (args.lfw or args.celeba):
        parser.print_help()
