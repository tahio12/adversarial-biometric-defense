#!/usr/bin/env python3

import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
def create_directory(directory_path):
    Create a directory if it doesn't exist.
    Args:
        directory_path: Path to the directory to create
    Returns:
        str: Path to the created directory
    if not os.path.exists(directory_path):
        os.makedirs(directory_path, exist_ok=True)
        logger.info(f"Created directory: {directory_path}")
    return directory_path
def save_image(image, save_path, format=None):
    Save an image to disk.
    Args:
        image: PIL Image to save
        save_path: Path where to save the image
        format: Image format (if None, inferred from filename)
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    try:
        image.save(save_path, format=format)
    except Exception as e:
        logger.error(f"Error saving image to {save_path}: {e}")
        raise
def load_image(image_path, convert_to_rgb=True):
    Load an image from disk.
    Args:
        image_path: Path to the image file
        convert_to_rgb: Whether to convert the image to RGB
    Returns:
        PIL Image: Loaded image
    try:
        image = Image.open(image_path)
        if convert_to_rgb and image.mode != 'RGB':
            image = image.convert('RGB')
        return image
    except Exception as e:
        logger.error(f"Error loading image from {image_path}: {e}")
        raise
def array_to_image(array):
    Convert a numpy array to a PIL Image.
    Args:
        array: Numpy array representing an image
    Returns:
        PIL Image: Converted image
    if array.dtype == np.float32 or array.dtype == np.float64:
        if array.max() <= 1.0:
            array = (array * 255).astype(np.uint8)
        else:
            array = array.astype(np.uint8)
    if len(array.shape) == 2:
        return Image.fromarray(array, mode='L')
    elif len(array.shape) == 3 and array.shape[2] == 3:
        return Image.fromarray(array, mode='RGB')
    elif len(array.shape) == 3 and array.shape[2] == 4:
        return Image.fromarray(array, mode='RGBA')
    elif len(array.shape) == 3 and array.shape[2] == 1:
        return Image.fromarray(array.squeeze(2), mode='L')
    else:
        raise ValueError(f"Unsupported array shape: {array.shape}")
def image_to_array(image, dtype=np.float32, normalize=True):
    Convert a PIL Image to a numpy array.
    Args:
        image: PIL Image
        dtype: Data type of the output array
        normalize: Whether to normalize the array to range [0, 1]
    Returns:
        numpy.ndarray: Array representation of the image
    if image.mode != 'RGB' and image.mode != 'L':
        image = image.convert('RGB')
    array = np.array(image)
    if normalize and dtype in [np.float32, np.float64]:
        array = array.astype(dtype) / 255.0
    else:
        array = array.astype(dtype)
    return array
def get_file_paths(directory, extensions=None, recursive=True):
    Get all file paths in a directory with specific extensions.
    Args:
        directory: Directory to search in
        extensions: List of file extensions to include (e.g., ['.jpg', '.png'])
                   If None, all files are included
        recursive: Whether to search recursively in subdirectories
    Returns:
        list: List of file paths
    file_paths = []
    if not os.path.isdir(directory):
        logger.error(f"Directory not found: {directory}")
        return file_paths
    if extensions:
        extensions = [ext.lower() if ext.startswith('.') else f'.{ext.lower()}' for ext in extensions]
    if recursive:
        for root, _, files in os.walk(directory):
            for file in files:
                if extensions is None or os.path.splitext(file)[1].lower() in extensions:
                    file_paths.append(os.path.join(root, file))
    else:
        for item in os.listdir(directory):
            item_path = os.path.join(directory, item)
            if os.path.isfile(item_path):
                if extensions is None or os.path.splitext(item)[1].lower() in extensions:
                    file_paths.append(item_path)
    return file_paths
def visualize_comparison(original, perturbed, difference=None, save_path=None,
                         title="Original vs Perturbed", show=True):
    Visualize a comparison between original and perturbed images.
    Args:
        original: Original image (numpy array or PIL Image)
        perturbed: Perturbed image (numpy array or PIL Image)
        difference: Difference between images (if None, computed)
        save_path: Path to save the visualization (if None, not saved)
        title: Title for the visualization
        show: Whether to display the visualization
    Returns:
        fig: Matplotlib figure
    if isinstance(original, Image.Image):
        original = np.array(original)
    if isinstance(perturbed, Image.Image):
        perturbed = np.array(perturbed)
    original_f = original.astype(float)
    perturbed_f = perturbed.astype(float)
    if difference is None:
        difference = np.abs(perturbed_f - original_f)
        if difference.max() > 0:
            difference = difference / difference.max() * 255
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(original, cmap='gray' if len(original.shape) == 2 else None)
    axs[0].set_title("Original")
    axs[0].axis('off')
    axs[1].imshow(perturbed, cmap='gray' if len(perturbed.shape) == 2 else None)
    axs[1].set_title("Perturbed")
    axs[1].axis('off')
    im = axs[2].imshow(difference, cmap='hot')
    axs[2].set_title("Difference")
    axs[2].axis('off')
    plt.colorbar(im, ax=axs[2], fraction=0.046, pad=0.04)
    plt.suptitle(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved visualization to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
def get_device_info():
    Get information about available compute devices.
    Returns:
        dict: Dictionary with device information
    import torch
    device_info = {
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "current_device": torch.cuda.current_device() if torch.cuda.is_available() else None,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }
    if torch.cuda.is_available():
        try:
            device_info["total_memory"] = torch.cuda.get_device_properties(0).total_memory
            device_info["allocated_memory"] = torch.cuda.memory_allocated(0)
            device_info["reserved_memory"] = torch.cuda.memory_reserved(0)
            device_info["available_memory"] = (device_info["total_memory"] -
                                               device_info["allocated_memory"])
        except Exception as e:
            logger.warning(f"Could not get GPU memory info: {e}")
    return device_info
def print_device_info():
    Print information about available compute devices.
    device_info = get_device_info()
    print(f"CUDA Available: {device_info['cuda_available']}")
    print(f"Device Count: {device_info['device_count']}")
    print(f"Current Device: {device_info['current_device']}")
    print(f"Device Name: {device_info['device_name']}")
def set_seed(seed):
    Set random seed for reproducibility across various libraries.
    Args:
        seed: Integer seed for random number generators
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {seed} for reproducibility")
def compute_psnr(original, perturbed, max_value=1.0):
    Compute Peak Signal-to-Noise Ratio between two images.
    Args:
        original: Original image array
        perturbed: Perturbed image array
        max_value: Maximum possible pixel value (1.0 for normalized, 255 for uint8)
    Returns:
        float: PSNR value in decibels
    import numpy as np
    if isinstance(original, Image.Image):
        original = np.array(original).astype(np.float32) / 255.0
    if isinstance(perturbed, Image.Image):
        perturbed = np.array(perturbed).astype(np.float32) / 255.0
    original = original.astype(np.float32)
    perturbed = perturbed.astype(np.float32)
    if original.max() > 1.1 or perturbed.max() > 1.1:
        original = original / 255.0
        perturbed = perturbed / 255.0
        max_value = 1.0
    mse = np.mean((original - perturbed) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * np.log10(max_value / np.sqrt(mse))
    return psnr
def visualize_attack(original, perturbation, adversarial, save_path=None, title="Adversarial Attack Visualization", show=True):
    Visualize an adversarial attack by showing original image, perturbation, and resulting adversarial example.
    Args:
        original: Original image (numpy array or PIL Image)
        perturbation: Perturbation applied (numpy array or PIL Image)
        adversarial: Resulting adversarial example (numpy array or PIL Image)
        save_path: Path to save the visualization (if None, not saved)
        title: Title for the visualization
        show: Whether to display the visualization
    Returns:
        fig: Matplotlib figure
    if isinstance(original, Image.Image):
        original = np.array(original)
    if isinstance(perturbation, Image.Image):
        perturbation = np.array(perturbation)
    if isinstance(adversarial, Image.Image):
        adversarial = np.array(adversarial)
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(original, cmap='gray' if len(original.shape) == 2 else None)
    axs[0].set_title("Original")
    axs[0].axis('off')
    enhanced_perturbation = perturbation.copy()
    if enhanced_perturbation.max() <= 1.0:
        enhanced_perturbation = np.clip(enhanced_perturbation * 10, -1, 1)
        enhanced_perturbation = (enhanced_perturbation + 1) / 2
    axs[1].imshow(enhanced_perturbation, cmap='gray' if len(enhanced_perturbation.shape) == 2 else None)
    axs[1].set_title("Perturbation (Enhanced)")
    axs[1].axis('off')
    axs[2].imshow(adversarial, cmap='gray' if len(adversarial.shape) == 2 else None)
    axs[2].set_title("Adversarial Example")
    axs[2].axis('off')
    plt.suptitle(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved attack visualization to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
