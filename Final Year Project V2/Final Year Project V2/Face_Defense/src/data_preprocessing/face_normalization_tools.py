2. Different normalization strategies (pixel normalization, histogram equalization)
import os
import numpy as np
import cv2
from PIL import Image
import torch
from torchvision import transforms
from tqdm import tqdm
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.helper_utilities.visualization_and_metrics import create_directory
DEFAULT_IMAGE_SIZE = (112, 112)
def basic_normalize(img_array):
    Basic pixel normalization to range [0,1].
    Args:
        img_array: numpy array of image (H,W,C) with values [0,255]
    Returns:
        Normalized numpy array with values [0,1]
    return img_array.astype(np.float32) / 255.0
def normalize_for_arcface(img_array):
    Normalize image according to ArcFace preprocessing.
    Args:
        img_array: numpy array of image (H,W,C) with values [0,255]
    Returns:
        Normalized numpy array with specific channel means and stds
    img_float = img_array.astype(np.float32)
    img_normalized = img_float / 255.0
    mean = np.array([0.5, 0.5, 0.5])
    std = np.array([0.5, 0.5, 0.5])
    img_normalized = (img_normalized - mean) / std
    return img_normalized
def normalize_for_facenet(img_array):
    Normalize image according to FaceNet preprocessing.
    Args:
        img_array: numpy array of image (H,W,C) with values [0,255]
    Returns:
        Normalized numpy array for FaceNet input
    img_float = img_array.astype(np.float32)
    img_normalized = (img_float - 127.5) / 128.0
    return img_normalized
def adjust_gamma(img_array, gamma=1.0):
    Adjust gamma of the image.
    Args:
        img_array: numpy array of image (H,W,C) with values [0,255]
        gamma: gamma correction value
    Returns:
        Gamma-corrected image array
    if gamma <= 0:
        raise ValueError("Gamma must be a positive value")
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img_array, table)
def apply_clahe(img_array, clip_limit=2.0, tile_grid_size=(8, 8)):
    Apply Contrast Limited Adaptive Histogram Equalization to enhance contrast.
    Args:
        img_array: numpy array of image (H,W,C) with values [0,255]
        clip_limit: Clipping limit to prevent over-amplification of the histogram
        tile_grid_size: Size of the grid for histogram equalization
    Returns:
        Contrast-enhanced image array
    lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
    lab_planes = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    lab_planes[0] = clahe.apply(lab_planes[0])
    lab = cv2.merge(lab_planes)
    enhanced_img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return enhanced_img
def normalize_illumination(img_array):
    Normalize illumination using a combination of techniques.
    Args:
        img_array: numpy array of image (H,W,C) with values [0,255]
    Returns:
        Illumination-normalized image array
    lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    normalized_lab = cv2.merge((cl, a, b))
    normalized_rgb = cv2.cvtColor(normalized_lab, cv2.COLOR_LAB2RGB)
    return normalized_rgb
def get_torch_transform(model_type='arcface', augment=False):
    Get torch transform for the specified model type.
    Args:
        model_type: Type of model ('arcface', 'facenet', or 'general')
        augment: Whether to include data augmentation (for training)
    Returns:
        torchvision.transforms composition for the model
    transform_list = [
        transforms.ToTensor(),
    ]
    if model_type.lower() == 'arcface':
        transform_list.append(transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]))
    elif model_type.lower() == 'facenet':
        transform_list.append(transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]))
    elif model_type.lower() == 'general':
        transform_list.append(transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
    if augment:
        basic_transforms = transform_list
        transform_list = [
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            *basic_transforms
        ]
    return transforms.Compose(transform_list)
def prepare_batch_torch(image_paths, model_type='arcface', image_size=DEFAULT_IMAGE_SIZE, augment=False):
    Prepare a batch of images for torch model input.
    Args:
        image_paths: List of paths to images
        model_type: Type of model for normalization ('arcface', 'facenet', or 'general')
        image_size: Target image size (width, height)
        augment: Whether to include data augmentation
    Returns:
        torch.Tensor of normalized images (B,C,H,W)
    transform = get_torch_transform(model_type, augment)
    batch = []
    for img_path in image_paths:
        try:
            img = Image.open(img_path).convert('RGB')
            if img.size != image_size:
                img = img.resize(image_size)
            img_tensor = transform(img)
            batch.append(img_tensor)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    if batch:
        return torch.stack(batch)
    else:
        return None
def process_and_save_normalized(image_paths, output_dir, normalization='basic',
                               image_size=DEFAULT_IMAGE_SIZE, enhance_contrast=False):
    Process and save normalized versions of face images.
    Args:
        image_paths: List of paths to images
        output_dir: Directory to save processed images
        normalization: Normalization method ('basic', 'arcface', 'facenet', 'illumination')
        image_size: Target image size (width, height)
        enhance_contrast: Whether to enhance contrast with CLAHE
    Returns:
        List of paths to normalized images
    create_directory(output_dir)
    output_paths = []
    for img_path in tqdm(image_paths, desc=f"Normalizing faces ({normalization})"):
        try:
            img = Image.open(img_path).convert('RGB')
            if img.size != image_size:
                img = img.resize(image_size)
            img_array = np.array(img)
            if enhance_contrast:
                img_array = apply_clahe(img_array)
            if normalization == 'basic':
                normalized = img_array
            elif normalization == 'arcface':
                normalized = normalize_illumination(img_array)
            elif normalization == 'facenet':
                normalized = normalize_illumination(img_array)
            elif normalization == 'illumination':
                normalized = normalize_illumination(img_array)
            else:
                raise ValueError(f"Unknown normalization method: {normalization}")
            base_name = os.path.basename(img_path)
            output_path = os.path.join(output_dir, base_name)
            Image.fromarray(normalized.astype(np.uint8)).save(output_path)
            output_paths.append(output_path)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    print(f"Normalized {len(output_paths)} images")
    return output_paths
def process_directory(input_dir, output_dir, normalization='basic',
                     image_size=DEFAULT_IMAGE_SIZE, enhance_contrast=False, recursive=False):
    Process all images in a directory.
    Args:
        input_dir: Input directory with images
        output_dir: Directory to save processed images
        normalization: Normalization method
        image_size: Target image size
        enhance_contrast: Whether to enhance contrast
        recursive: Whether to process subdirectories recursively
    if recursive:
        subdirs = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]
        for subdir in tqdm(subdirs, desc="Processing subdirectories"):
            input_subdir = os.path.join(input_dir, subdir)
            output_subdir = os.path.join(output_dir, subdir)
            create_directory(output_subdir)
            image_paths = [
                os.path.join(input_subdir, f) for f in os.listdir(input_subdir)
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
            ]
            process_and_save_normalized(
                image_paths, output_subdir, normalization, image_size, enhance_contrast
            )
    else:
        image_paths = [
            os.path.join(input_dir, f) for f in os.listdir(input_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
        ]
        process_and_save_normalized(
            image_paths, output_dir, normalization, image_size, enhance_contrast
        )
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Normalize face images")
    parser.add_argument("--input", required=True, help="Input directory with face images")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--norm", choices=["basic", "arcface", "facenet", "illumination"],
                        default="basic", help="Normalization method")
    parser.add_argument("--width", type=int, default=DEFAULT_IMAGE_SIZE[0],
                        help="Output image width")
    parser.add_argument("--height", type=int, default=DEFAULT_IMAGE_SIZE[1],
                        help="Output image height")
    parser.add_argument("--enhance", action="store_true",
                        help="Enhance contrast using CLAHE")
    parser.add_argument("--recursive", action="store_true",
                        help="Process directory recursively (for datasets with identity subdirs)")
    args = parser.parse_args()
    image_size = (args.width, args.height)
    process_directory(
        args.input, args.output,
        normalization=args.norm,
        image_size=image_size,
        enhance_contrast=args.enhance,
        recursive=args.recursive
    )
