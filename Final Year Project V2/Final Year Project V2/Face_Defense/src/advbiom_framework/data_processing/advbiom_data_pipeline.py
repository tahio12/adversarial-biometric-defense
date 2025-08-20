1. MTCNN face detection with 5 landmarks (two eyes, nose, two mouth corners)
4. Normalization: (pixel - 127.5) / 128
import os
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
from facenet_pytorch import MTCNN
from tqdm import tqdm
import cv2
from typing import Optional, Tuple, List
import warnings
warnings.filterwarnings('ignore')
class AdvBiomPreprocessor:
    AdvBiom-compliant face preprocessing pipeline.
    Implements the exact preprocessing used in the AdvBiom paper:
    - MTCNN face detection with 5 landmarks
    - Similarity transformation alignment
    - 160×160 resize
    - (pixel - 127.5) / 128 normalization
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        Initialize the AdvBiom preprocessor.
        Args:
            device: Device to run MTCNN on ('cuda' or 'cpu')
        self.device = device
        self.mtcnn = MTCNN(
            image_size=160,
            margin=0,
            min_face_size=20,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=False,
            device=device,
            keep_all=False,
            select_largest=True
        )
        print(f"AdvBiom preprocessor initialized on device: {device}")
    def detect_landmarks(self, image: Image.Image) -> Optional[np.ndarray]:
        Detect 5 facial landmarks using MTCNN.
        Args:
            image: PIL Image
        Returns:
            Landmarks array of shape (5, 2) or None if detection fails
            Order: [left_eye, right_eye, nose, left_mouth, right_mouth]
        try:
            img_tensor = transforms.ToTensor()(image).unsqueeze(0)
            boxes, probs, landmarks = self.mtcnn.detect(image, landmarks=True)
            if boxes is None or landmarks is None:
                return None
            return landmarks[0]
        except Exception as e:
            print(f"Landmark detection failed: {e}")
            return None
    def align_face(self, image: Image.Image, landmarks: np.ndarray) -> Optional[Image.Image]:
        Align face using similarity transformation based on 5 landmarks.
        Args:
            image: PIL Image
            landmarks: Facial landmarks array of shape (5, 2)
        Returns:
            Aligned PIL Image or None if alignment fails
        try:
            img_array = np.array(image)
            reference_landmarks = np.array([
                [38.2946, 51.6963],
                [73.5318, 51.5014],
                [56.0252, 71.7366],
                [41.5493, 92.3655],
                [70.7299, 92.2041]
            ], dtype=np.float32)
            reference_landmarks = reference_landmarks * (160.0 / 112.0)
            landmarks = landmarks.astype(np.float32)
            src_points = landmarks[[0, 1, 3, 4]]
            dst_points = reference_landmarks[[0, 1, 3, 4]]
            transform_matrix = cv2.estimateAffinePartial2D(src_points, dst_points)[0]
            if transform_matrix is None:
                return None
            aligned_img = cv2.warpAffine(
                img_array,
                transform_matrix,
                (160, 160),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT
            )
            return Image.fromarray(aligned_img)
        except Exception as e:
            print(f"Face alignment failed: {e}")
            return None
    def normalize_advbiom(self, image: Image.Image) -> torch.Tensor:
        Apply AdvBiom normalization: (pixel - 127.5) / 128.
        Args:
            image: PIL Image (should be 160×160)
        Returns:
            Normalized tensor of shape (3, 160, 160)
        transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor()
        ])
        tensor = transform(image)
        tensor = tensor * 255.0
        tensor = (tensor - 127.5) / 128.0
        return tensor
    def process_single_image(self, image_path: str, save_path: Optional[str] = None) -> Optional[torch.Tensor]:
        Process a single image with the complete AdvBiom pipeline.
        Args:
            image_path: Path to input image
            save_path: Optional path to save processed image
        Returns:
            Processed tensor or None if processing fails
        try:
            image = Image.open(image_path).convert('RGB')
            landmarks = self.detect_landmarks(image)
            if landmarks is None:
                print(f"No landmarks detected in {image_path}")
                return None
            aligned_image = self.align_face(image, landmarks)
            if aligned_image is None:
                print(f"Face alignment failed for {image_path}")
                return None
            normalized_tensor = self.normalize_advbiom(aligned_image)
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                aligned_image.save(save_path)
            return normalized_tensor
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None
    def process_dataset(self, input_dir: str, output_dir: str,
                       dataset_name: str = "dataset") -> Tuple[int, int]:
        Process an entire dataset with AdvBiom preprocessing.
        Args:
            input_dir: Input directory containing identity folders
            output_dir: Output directory for processed images
            dataset_name: Name for progress display
        Returns:
            Tuple of (total_images, successfully_processed)
        os.makedirs(output_dir, exist_ok=True)
        identity_dirs = [d for d in os.listdir(input_dir)
                        if os.path.isdir(os.path.join(input_dir, d))]
        print(f"Processing {dataset_name}: {len(identity_dirs)} identities found")
        total_images = 0
        processed_images = 0
        for identity in tqdm(identity_dirs, desc=f"Processing {dataset_name}"):
            identity_input_dir = os.path.join(input_dir, identity)
            identity_output_dir = os.path.join(output_dir, identity)
            image_files = [f for f in os.listdir(identity_input_dir)
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            total_images += len(image_files)
            for img_file in image_files:
                input_path = os.path.join(identity_input_dir, img_file)
                output_path = os.path.join(identity_output_dir, img_file)
                result = self.process_single_image(input_path, output_path)
                if result is not None:
                    processed_images += 1
        success_rate = (processed_images / total_images * 100) if total_images > 0 else 0
        print(f"{dataset_name} processing complete:")
        print(f"Total images: {total_images}")
        print(f"Successfully processed: {processed_images} ({success_rate:.2f}%)")
        return total_images, processed_images
class AdvBiomNormalize:
    def __call__(self, x):
        return (x * 255.0 - 127.5) / 128.0
def get_advbiom_transform() -> transforms.Compose:
    Get the AdvBiom-compliant transform for already preprocessed images.
    Returns:
        Transform that applies AdvBiom normalization
    return transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        AdvBiomNormalize()
    ])
def process_casia_webface_advbiom(input_dir: str, output_dir: str,
                                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
    Process CASIA-WebFace dataset with AdvBiom preprocessing.
    Args:
        input_dir: Path to raw CASIA-WebFace dataset
        output_dir: Path to save processed dataset
        device: Device for MTCNN processing
    preprocessor = AdvBiomPreprocessor(device=device)
    return preprocessor.process_dataset(input_dir, output_dir, "CASIA-WebFace")
def process_lfw_advbiom(input_dir: str, output_dir: str,
                       device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
    Process LFW dataset with AdvBiom preprocessing.
    Args:
        input_dir: Path to raw LFW dataset
        output_dir: Path to save processed dataset
        device: Device for MTCNN processing
    preprocessor = AdvBiomPreprocessor(device=device)
    return preprocessor.process_dataset(input_dir, output_dir, "LFW")
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="AdvBiom-compliant face preprocessing")
    parser.add_argument("--input_dir", required=True, help="Input dataset directory")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument("--dataset", choices=["casia", "lfw"], required=True,
                       help="Dataset type")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                       help="Device for processing")
    args = parser.parse_args()
    if args.dataset == "casia":
        process_casia_webface_advbiom(args.input_dir, args.output_dir, args.device)
    elif args.dataset == "lfw":
        process_lfw_advbiom(args.input_dir, args.output_dir, args.device)
