#!/usr/bin/env python3
"""Projected Gradient Descent (PGD) attack implementation."""

import os
import json
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Callable, Dict, List, Optional, Tuple, Union
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from torchvision.utils import save_image
from facenet_pytorch import InceptionResnetV1
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from src.neural_network_models.face.facenet_recognition_model import FaceNetModel
class PGD:
    """Projected Gradient Descent (PGD) attack implementation.
    
    Iteratively applies small perturbations and projects back onto an ε-ball around the original image.
    
    Reference:
        Madry et al., "Towards Deep Learning Models Resistant to Adversarial Attacks", ICLR 2018
    """
    def __init__(
        self,
        model: torch.nn.Module,
        eps: float = 0.15,
        alpha: float = 0.01,
        num_iter: int = 20,
        device: str = 'cpu',
        clip_min: float = -1.0,
        clip_max: float = 1.0
    ):
        Initialize PGD attack.
        Args:
            model: Target model to attack
            eps: Maximum perturbation size (default: 0.15)
            alpha: Step size for each iteration (default: 0.01)
            num_iter: Number of iterations (default: 20)
            device: Device to use (default: 'cpu')
            clip_min: Minimum value for clipping the adversarial example
            clip_max: Maximum value for clipping the adversarial example
        self.model = model
        self.eps = eps
        self.alpha = alpha
        self.num_iter = num_iter
        self.device = device
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.model.eval()
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        try:
            embeddings = self.model(x)
            embeddings = F.normalize(embeddings, p=2, dim=1)
            return embeddings
        except Exception as e:
            print(f"Error getting embeddings: {str(e)}")
            return None
    def generate(
        self,
        x: torch.Tensor,
        y: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Generate adversarial examples using PGD.
        For untargeted attacks (current implementation):
        - Minimizes similarity with original image
        - Goal: Make the model output ANY incorrect identity
        Args:
            x: Input images to perturb
            y: Target labels (unused in untargeted attack)
        Returns:
            Tuple of (adversarial examples, perturbation visualization)
        self.model.eval()
        try:
            x_adv = x + torch.zeros_like(x).uniform_(-self.eps, self.eps)
            x_adv = torch.clamp(x_adv, self.clip_min, self.clip_max)
            orig_embeddings = self.get_embeddings(x)
            if orig_embeddings is None:
                return x, torch.zeros_like(x)
            orig_embeddings = orig_embeddings.detach()
            init_embeddings = self.get_embeddings(x_adv)
            if init_embeddings is None:
                return x, torch.zeros_like(x)
            init_similarity = F.cosine_similarity(init_embeddings, orig_embeddings, dim=1).mean().item()
            for i in range(self.num_iter):
                x_adv.requires_grad_(True)
                embeddings = self.get_embeddings(x_adv)
                if embeddings is None:
                    return x, torch.zeros_like(x)
                loss = F.cosine_similarity(embeddings, orig_embeddings, dim=1).mean()
                loss.backward()
                with torch.no_grad():
                    grad_sign = x_adv.grad.sign()
                    x_adv = x_adv - self.alpha * grad_sign
                    delta = torch.clamp(x_adv - x, -self.eps, self.eps)
                    x_adv = x + delta
                    x_adv = torch.clamp(x_adv, self.clip_min, self.clip_max)
                x_adv.grad = None
            return x_adv, None
        except Exception as e:
            print(f"Error generating adversarial example: {str(e)}")
            return x, torch.zeros_like(x)
    def generate_defense_dataset(self, input_dir: str, output_dir: str, num_samples: int = 4300, similarity_threshold: float = 0.7):
        Generate a defense dataset by applying PGD to a directory of images.
        Args:
            input_dir: Directory containing input images
            output_dir: Directory to save adversarial examples
            num_samples: Number of successful adversarial examples to generate (default: 4300)
            similarity_threshold: Threshold for cosine similarity to consider attack successful
        os.makedirs(output_dir, exist_ok=True)
        image_files = []
        for root, _, files in os.walk(input_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_files.append(os.path.join(root, file))
        random.shuffle(image_files)
        print(f"Found {len(image_files)} images")
        print(f"Generating {num_samples} successful adversarial examples...")
        successful_attacks = 0
        total_attacks = 0
        pbar = tqdm(total=num_samples, desc="Generating adversarial examples")
        for img_path in image_files:
            if successful_attacks >= num_samples:
                break
            try:
                img = Image.open(img_path).convert('RGB')
                img = transforms.Resize((160, 160))(img)
                img = transforms.ToTensor()(img)
                img = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])(img)
                img = img.unsqueeze(0).to(self.device)
                adv_img, _ = self.generate(img)
                orig_emb = self.get_embeddings(img)
                adv_emb = self.get_embeddings(adv_img)
                similarity = F.cosine_similarity(orig_emb, adv_emb).item()
                is_successful = similarity < similarity_threshold
                if is_successful:
                    successful_attacks += 1
                    pbar.update(1)
                    base_name = os.path.basename(img_path)
                    name_without_ext = os.path.splitext(base_name)[0]
                    adv_path = os.path.join(output_dir, f"{name_without_ext}_adv.png")
                    save_image(adv_img * 0.5 + 0.5, adv_path)
                    if successful_attacks % 100 == 0:
                        print(f"\nProgress: {successful_attacks}/{num_samples} successful attacks")
                total_attacks += 1
            except Exception as e:
                print(f"Error processing {img_path}: {str(e)}")
                continue
        pbar.close()
        print(f"\nCompleted! Generated {successful_attacks} adversarial examples.")
if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. Please ensure GPU is properly set up.")
        sys.exit(1)
    device = torch.device("cuda")
    print(f"Using device: {device}")
    print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory Available: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    model_path = os.path.join(project_root, 'models', 'face', 'facenet_final.pt')
    print(f"\nLoading model from: {model_path}")
    base_model = InceptionResnetV1(pretrained=None, classify=True, num_classes=10575).to(device)
    model = FaceNetModel(pretrained=None, device=device)
    model.model = base_model
    model.load_model(model_path)
    model.eval()
    print(f"GPU Memory Used after model loading: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"GPU Memory Reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    pgd = PGD(
        model=model.model,
        eps=0.15,
        alpha=0.01,
        num_iter=20,
        device=device
    )
    input_dir = os.path.join(project_root, "data", "face", "LFW", "raw", "lfw-deepfunneled")
    output_dir = os.path.join(project_root, "data", "defense_dataset", "pgd")
    print("\nStarting PGD attack generation...")
    print(f"Target: Generate {4300} adversarial examples")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    pgd.generate_defense_dataset(
        input_dir=input_dir,
        output_dir=output_dir,
        num_samples=4300,
        similarity_threshold=0.7
    )
    print(f"\nFinal GPU Memory Stats:")
    print(f"Memory Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"GPU Memory Reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    torch.cuda.empty_cache()
