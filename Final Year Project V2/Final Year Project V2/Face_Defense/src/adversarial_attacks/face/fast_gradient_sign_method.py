#!/usr/bin/env python3
"""Fast Gradient Sign Method (FGSM) implementation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Callable, Dict, List, Optional, Tuple, Union
import os
import sys
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from facenet_pytorch import InceptionResnetV1
import random
import json
from torchvision.utils import save_image
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from src.neural_network_models.face.facenet_recognition_model import FaceNetModel
class FGSM:
    """Implementation of the Fast Gradient Sign Method (FGSM) attack.
    
    FGSM is a simple one-step attack that perturbs the input by taking the sign of the gradient
    of the loss with respect to the input.
    
    Reference:
        Goodfellow et al., "Explaining and Harnessing Adversarial Examples", ICLR 2015
    """
    def __init__(
        self,
        model: torch.nn.Module,
        eps: float = 0.15,
        targeted: bool = False,
        device: str = 'cpu',
        clip_min: float = -1.0,
        clip_max: float = 1.0
    ):
        """Initialize FGSM attack.
        
        Args:
            model: Target model to attack
            eps: Maximum perturbation size (default: 0.15)
            targeted: Whether to perform targeted attack (default: False for untargeted)
            device: Device to use (default: 'cpu')
            clip_min: Minimum value for clipping the adversarial example
            clip_max: Maximum value for clipping the adversarial example
        """
        self.model = model
        self.eps = eps
        self.targeted = targeted
        self.device = device
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.model.eval()
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        try:
            if hasattr(self.model, 'extract_embedding'):
                embeddings = self.model.extract_embedding(x)
            else:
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
        Generate adversarial examples using FGSM.
        For untargeted attacks (current implementation):
        - Minimizes similarity with original image
        - Goal: Make the model output ANY incorrect identity
        For targeted attacks (not currently used):
        - Would maximize similarity with target identity
        - Goal: Make the model output a SPECIFIC identity
        For obfuscation (would require different implementation):
        - Would aim to make embeddings meaningless
        - Goal: Prevent meaningful feature extraction
        Args:
            x: Input images to perturb
            y: Target labels (unused in untargeted attack)
        Returns:
            Tuple of (adversarial examples, perturbation visualization)
        self.model.eval()
        try:
            x_adv = x.clone().detach().requires_grad_(True)
            orig_embeddings = self.get_embeddings(x)
            if orig_embeddings is None:
                return x, torch.zeros_like(x)
            orig_embeddings = orig_embeddings.detach()
            init_embeddings = self.get_embeddings(x_adv)
            if init_embeddings is None:
                return x, torch.zeros_like(x)
            init_similarity = F.cosine_similarity(init_embeddings, orig_embeddings, dim=1).mean().item()
            print(f"\nInitial similarity: {init_similarity:.4f}")
            embeddings = self.get_embeddings(x_adv)
            if embeddings is None:
                return x, torch.zeros_like(x)
            if self.targeted:
                loss = -F.cosine_similarity(embeddings, orig_embeddings, dim=1).mean()
            else:
                loss = F.cosine_similarity(embeddings, orig_embeddings, dim=1).mean()
            loss.backward()
            grad_sign = x_adv.grad.sign()
            with torch.no_grad():
                perturbation = self.eps * grad_sign
                print(f"\nPerturbation statistics:")
                print(f"Mean absolute value: {perturbation.abs().mean().item():.6f}")
                print(f"Max absolute value: {perturbation.abs().max().item():.6f}")
                print(f"Min absolute value: {perturbation.abs().min().item():.6f}")
                x_adv = x + perturbation
                diff = (x_adv - x).abs()
                print(f"\nImage change statistics:")
                print(f"Mean absolute change: {diff.mean().item():.6f}")
                print(f"Max absolute change: {diff.max().item():.6f}")
                print(f"Min absolute change: {diff.min().item():.6f}")
                x_adv = torch.clamp(x_adv, self.clip_min, self.clip_max)
                final_embeddings = self.get_embeddings(x_adv)
                if final_embeddings is not None:
                    final_similarity = F.cosine_similarity(final_embeddings, orig_embeddings, dim=1).mean().item()
                    print(f"Final similarity: {final_similarity:.4f}")
                    print(f"Similarity change: {final_similarity - init_similarity:.4f}")
                perturbation_vis = perturbation.abs().mean(dim=1, keepdim=True)
                perturbation_vis = (perturbation_vis - perturbation_vis.min()) / (perturbation_vis.max() - perturbation_vis.min() + 1e-8)
                perturbation_vis = perturbation_vis.repeat(1, 3, 1, 1)
                perturbation_vis = (perturbation_vis * 255).clamp(0, 255) / 255
            return x_adv, perturbation_vis
        except Exception as e:
            print(f"Error generating adversarial example: {str(e)}")
            return x, torch.zeros_like(x)
    def generate_defense_dataset(self, input_dir: str, output_dir: str, num_samples: int = 4300, similarity_threshold: float = 0.7):
        Generate a defense dataset by applying FGSM to a directory of images.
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
def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')
if __name__ == "__main__":
    device = select_device()
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory Available: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    elif device.type == 'mps':
        print("Using Apple Metal Performance Shaders")
    else:
        print("Using CPU (this will be slower)")
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    model_path = os.path.join(project_root, 'models', 'face', 'facenet_best.pt')
    print(f"\nLoading model from: {model_path}")
    try:
        base_model = InceptionResnetV1(pretrained=None, classify=True, num_classes=10575).to(device)
        model = FaceNetModel(pretrained=None, device=device)
        model.model = base_model
        if os.path.exists(model_path):
            model.load_model(model_path)
        else:
            print(f"Warning: Model file not found at {model_path}")
            print("Using pretrained weights instead")
            base_model = InceptionResnetV1(pretrained='vggface2').to(device)
            model.model = base_model
        model.eval()
    except Exception as e:
        print(f"Error loading FaceNetModel: {e}")
        print("Falling back to direct InceptionResnetV1...")
        base_model = InceptionResnetV1(pretrained=None).to(device)
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)
            state_dict = checkpoint['model_state_dict']
            filtered_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('logits.')}
            base_model.load_state_dict(filtered_state_dict, strict=False)
        else:
            print("Warning: Using pretrained weights")
            base_model = InceptionResnetV1(pretrained='vggface2').to(device)
        base_model.eval()
        model = base_model
    if device.type == 'cuda':
        print(f"GPU Memory Used after model loading: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"GPU Memory Reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    attack_model = model.model if hasattr(model, 'model') else model
    fgsm = FGSM(
        model=attack_model,
        eps=0.15,
        targeted=False,
        device=device
    )
    possible_input_dirs = [
        os.path.join(project_root, "data", "face", "LFW", "processed"),
        os.path.join(project_root, "data", "face", "LFW", "raw", "lfw-deepfunneled"),
        os.path.join(project_root, "data", "face", "CASIA-WebFace-AdvBiom")
    ]
    input_dir = None
    for dir_path in possible_input_dirs:
        if os.path.exists(dir_path):
            input_dir = dir_path
            break
    if input_dir is None:
        print("Error: No valid input directory found. Tried:")
        for dir_path in possible_input_dirs:
            print(f"  - {dir_path}")
        sys.exit(1)
    output_dir = os.path.join(project_root, "data", "defense_dataset", "fgsm")
    print("\nStarting FGSM attack generation...")
    print(f"Target: Generate {4300} adversarial examples")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    fgsm.generate_defense_dataset(
        input_dir=input_dir,
        output_dir=output_dir,
        num_samples=4300,
        similarity_threshold=0.7
    )
    if device.type == 'cuda':
        print(f"\nFinal GPU Memory Stats:")
        print(f"Memory Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"Memory Reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
        torch.cuda.empty_cache()
