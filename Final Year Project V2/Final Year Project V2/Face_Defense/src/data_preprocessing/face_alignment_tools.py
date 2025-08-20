#!/usr/bin/env python3

import os
import numpy as np
import cv2
from PIL import Image
import torch
from torchvision import transforms
from facenet_pytorch import MTCNN
import dlib
from tqdm import tqdm
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.helper_utilities.visualization_and_metrics import create_directory
DEFAULT_IMAGE_SIZE = (112, 112)
DEFAULT_MARGIN = 20
LEFT_EYE_INDICES = list(range(36, 42))
RIGHT_EYE_INDICES = list(range(42, 48))
NOSE_INDICES = list(range(27, 36))
def get_mtcnn_detector(device='cuda' if torch.cuda.is_available() else 'cpu',
                       image_size=DEFAULT_IMAGE_SIZE[0], margin=DEFAULT_MARGIN):
    Initialize MTCNN face detector with specified parameters.
    Args:
        device: Device to run the model on ('cuda' or 'cpu')
        image_size: Output image size
        margin: Margin around the face in pixels
    Returns:
        MTCNN detector instance
    print(f"Initializing MTCNN face detector on {device}")
    return MTCNN(
        image_size=image_size,
        margin=margin,
        device=device,
        keep_all=False,
        post_process=True,
    )
def get_dlib_detector_and_predictor():
    Initialize dlib's face detector and landmark predictor.
    Returns:
        detector: dlib face detector
        predictor: dlib 68-point landmark predictor
    print("Initializing dlib face detector and landmark predictor")
    detector = dlib.get_frontal_face_detector()
    predictor_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "models", "shape_predictor_68_face_landmarks.dat"
    )
    if not os.path.exists(predictor_path):
        raise FileNotFoundError(
            f"Dlib landmark predictor model not found at: {predictor_path}. "
            "Please download it from http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
        )
    predictor = dlib.shape_predictor(predictor_path)
    return detector, predictor
def align_face_mtcnn(image_path, detector, output_size=DEFAULT_IMAGE_SIZE, min_confidence=0.9):
    Detect and align a face using MTCNN.
    Args:
        image_path: Path to the input image
        detector: MTCNN detector instance
        output_size: Desired output image size
        min_confidence: Minimum confidence threshold for face detection
    Returns:
        Aligned face as PIL Image, or None if no face was detected
    try:
        img = Image.open(image_path).convert('RGB')
        boxes, probs = detector.detect(img)
        if boxes is None or len(boxes) == 0 or probs[0] < min_confidence:
            return None
        face_tensor = detector(img)
        if face_tensor is not None:
            face_pil = transforms.ToPILImage()(face_tensor)
            if face_pil.size != output_size:
                face_pil = face_pil.resize(output_size)
            return face_pil
        return None
    except Exception as e:
        print(f"Error aligning face in {image_path}: {e}")
        return None
def get_landmarks_dlib(image, detector, predictor):
    Detect facial landmarks using dlib.
    Args:
        image: Input image (numpy array, BGR format)
        detector: dlib face detector
        predictor: dlib landmark predictor
    Returns:
        landmarks: numpy array of shape (68, 2) with landmark coordinates
        rect: dlib rectangle representing the face bounding box
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 1)
    if len(rects) == 0:
        return None, None
    rect = rects[0]
    shape = predictor(gray, rect)
    landmarks = np.array([[p.x, p.y] for p in shape.parts()])
    return landmarks, rect
def align_face_dlib(image_path, detector, predictor, output_size=DEFAULT_IMAGE_SIZE):
    Align face using dlib's landmark detector.
    Args:
        image_path: Path to the input image
        detector: dlib face detector
        predictor: dlib landmark predictor
        output_size: Desired output image size
    Returns:
        Aligned face as PIL Image, or None if no face was detected
    try:
        image = cv2.imread(image_path)
        if image is None:
            return None
        landmarks, rect = get_landmarks_dlib(image, detector, predictor)
        if landmarks is None:
            return None
        left_eye_center = np.mean(landmarks[LEFT_EYE_INDICES], axis=0).astype(int)
        right_eye_center = np.mean(landmarks[RIGHT_EYE_INDICES], axis=0).astype(int)
        dy = right_eye_center[1] - left_eye_center[1]
        dx = right_eye_center[0] - left_eye_center[0]
        angle = np.degrees(np.arctan2(dy, dx))
        eye_distance = np.sqrt((dx ** 2) + (dy ** 2))
        desired_eye_distance = output_size[0] * 0.33
        scale = desired_eye_distance / eye_distance
        center = tuple(np.mean([left_eye_center, right_eye_center], axis=0).astype(int))
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale)
        tx = output_size[0] * 0.5 - center[0]
        ty = output_size[1] * 0.33 - center[1]
        rotation_matrix[0, 2] += tx
        rotation_matrix[1, 2] += ty
        aligned_face = cv2.warpAffine(
            image, rotation_matrix, output_size,
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
        )
        aligned_face_rgb = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2RGB)
        aligned_face_pil = Image.fromarray(aligned_face_rgb)
        return aligned_face_pil
    except Exception as e:
        print(f"Error aligning face in {image_path}: {e}")
        return None
def batch_align_faces(image_paths, output_dir, method='mtcnn', output_size=DEFAULT_IMAGE_SIZE):
    Batch process and align multiple face images.
    Args:
        image_paths: List of paths to input images
        output_dir: Directory to save aligned faces
        method: Alignment method ('mtcnn' or 'dlib')
        output_size: Desired output image size
    Returns:
        List of paths to successfully aligned faces
    create_directory(output_dir)
    if method.lower() == 'mtcnn':
        detector = get_mtcnn_detector(image_size=output_size[0])
        align_func = lambda path: align_face_mtcnn(path, detector, output_size)
    elif method.lower() == 'dlib':
        detector, predictor = get_dlib_detector_and_predictor()
        align_func = lambda path: align_face_dlib(path, detector, predictor, output_size)
    else:
        raise ValueError(f"Unknown alignment method: {method}. Use 'mtcnn' or 'dlib'")
    aligned_paths = []
    for img_path in tqdm(image_paths, desc=f"Aligning faces using {method}"):
        base_name = os.path.basename(img_path)
        output_path = os.path.join(output_dir, base_name)
        aligned_face = align_func(img_path)
        if aligned_face is not None:
            aligned_face.save(output_path)
            aligned_paths.append(output_path)
    print(f"Aligned {len(aligned_paths)} faces out of {len(image_paths)} images")
    return aligned_paths
def process_dir_with_subdirs(input_dir, output_dir, method='mtcnn', output_size=DEFAULT_IMAGE_SIZE):
    Process a directory containing subdirectories of images (e.g., for identity-based datasets).
    Args:
        input_dir: Input directory containing subdirectories with images
        output_dir: Output directory to mirror the structure with aligned faces
        method: Alignment method ('mtcnn' or 'dlib')
        output_size: Desired output image size
    create_directory(output_dir)
    subdirs = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]
    print(f"Processing {len(subdirs)} subdirectories in {input_dir}")
    for subdir in tqdm(subdirs, desc="Processing subdirectories"):
        input_subdir = os.path.join(input_dir, subdir)
        output_subdir = os.path.join(output_dir, subdir)
        create_directory(output_subdir)
        image_paths = [
            os.path.join(input_subdir, f) for f in os.listdir(input_subdir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
        ]
        batch_align_faces(image_paths, output_subdir, method, output_size)
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Align faces in images")
    parser.add_argument("--input", required=True, help="Input directory or image path")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--method", choices=["mtcnn", "dlib"], default="mtcnn",
                        help="Face alignment method")
    parser.add_argument("--width", type=int, default=DEFAULT_IMAGE_SIZE[0],
                        help="Output image width")
    parser.add_argument("--height", type=int, default=DEFAULT_IMAGE_SIZE[1],
                        help="Output image height")
    parser.add_argument("--recursive", action="store_true",
                        help="Process directory recursively (for datasets with identity subdirs)")
    args = parser.parse_args()
    output_size = (args.width, args.height)
    if os.path.isfile(args.input):
        if args.method == "mtcnn":
            detector = get_mtcnn_detector(image_size=output_size[0])
            aligned_face = align_face_mtcnn(args.input, detector, output_size)
        else:
            detector, predictor = get_dlib_detector_and_predictor()
            aligned_face = align_face_dlib(args.input, detector, predictor, output_size)
        if aligned_face is not None:
            create_directory(args.output)
            output_path = os.path.join(args.output, os.path.basename(args.input))
            aligned_face.save(output_path)
            print(f"Aligned face saved to {output_path}")
        else:
            print(f"No face detected in {args.input}")
    elif os.path.isdir(args.input):
        if args.recursive:
            process_dir_with_subdirs(args.input, args.output, args.method, output_size)
        else:
            image_paths = [
                os.path.join(args.input, f) for f in os.listdir(args.input)
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
            ]
            batch_align_faces(image_paths, args.output, args.method, output_size)
    else:
        print(f"Input path {args.input} does not exist")
