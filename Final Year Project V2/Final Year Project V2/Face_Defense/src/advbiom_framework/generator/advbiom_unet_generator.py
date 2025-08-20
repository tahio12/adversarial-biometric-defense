#!/usr/bin/env python3
"""AdvBiom U-Net Generator implementation.

Configuration:
- ADAM optimizer with β1=0.5, β2=0.9
- Learning rate: 0.0001 (fixed)  
- Identity loss weight λi = 10.0
- Perceptual loss weight λp = 1.0
- Epsilon values: ε=3.0 (obfuscation), ε=8.0 (impersonation)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from typing import Dict, Tuple, Optional, List
import numpy as np
from pathlib import Path
import os
from facenet_pytorch import InceptionResnetV1
class AdvBiomGenerator(nn.Module):
    """AdvBiom Generator Network.
    
    Generates adversarial perturbations for face images while maintaining
    visual quality and achieving high attack success rates.
    """
    
    def __init__(self, input_channels: int = 3, epsilon: float = 3.0):
        """Initialize the AdvBiom generator.
        
        Args:
            input_channels: Number of input channels (3 for RGB)
            epsilon: Maximum perturbation magnitude (3.0 for obfuscation, 8.0 for impersonation)
        """
        super(AdvBiomGenerator, self).__init__()
        self.epsilon = epsilon
        self.encoder1 = self._conv_block(input_channels, 64, stride=1)
        self.encoder2 = self._conv_block(64, 128, stride=2)
        self.encoder3 = self._conv_block(128, 256, stride=2)
        self.encoder4 = self._conv_block(256, 512, stride=2)
        self.encoder5 = self._conv_block(512, 512, stride=2)
        self.bottleneck = self._conv_block(512, 512, stride=2)
        self.decoder5 = self._upconv_block(512, 512)
        self.decoder4 = self._upconv_block(1024, 512)
        self.decoder3 = self._upconv_block(1024, 256)
        self.decoder2 = self._upconv_block(512, 128)
        self.decoder1 = self._upconv_block(256, 64)
        self.final_conv = nn.Conv2d(128, input_channels, kernel_size=3, padding=1)
        self.tanh = nn.Tanh()
    def _conv_block(self, in_channels: int, out_channels: int, stride: int = 1) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )
    def _upconv_block(self, in_channels: int, out_channels: int) -> nn.Module:
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the generator.
        
        Args:
            x: Input face image tensor [B, 3, 160, 160]
            
        Returns:
            Adversarial perturbation tensor [B, 3, 160, 160]
        """
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        e5 = self.encoder5(e4)
        bottleneck = self.bottleneck(e5)
        d5 = self.decoder5(bottleneck)
        if d5.shape[2:] != e5.shape[2:]:
            d5 = F.interpolate(d5, size=e5.shape[2:], mode='bilinear', align_corners=False)
        d5 = torch.cat([d5, e5], dim=1)
        d4 = self.decoder4(d5)
        if d4.shape[2:] != e4.shape[2:]:
            d4 = F.interpolate(d4, size=e4.shape[2:], mode='bilinear', align_corners=False)
        d4 = torch.cat([d4, e4], dim=1)
        d3 = self.decoder3(d4)
        if d3.shape[2:] != e3.shape[2:]:
            d3 = F.interpolate(d3, size=e3.shape[2:], mode='bilinear', align_corners=False)
        d3 = torch.cat([d3, e3], dim=1)
        d2 = self.decoder2(d3)
        if d2.shape[2:] != e2.shape[2:]:
            d2 = F.interpolate(d2, size=e2.shape[2:], mode='bilinear', align_corners=False)
        d2 = torch.cat([d2, e2], dim=1)
        d1 = self.decoder1(d2)
        if d1.shape[2:] != e1.shape[2:]:
            d1 = F.interpolate(d1, size=e1.shape[2:], mode='bilinear', align_corners=False)
        d1 = torch.cat([d1, e1], dim=1)
        perturbation = self.final_conv(d1)
        perturbation = self.tanh(perturbation)
        if perturbation.shape[2:] != x.shape[2:]:
            perturbation = F.interpolate(perturbation, size=x.shape[2:], mode='bilinear', align_corners=False)
        perturbation = perturbation * self.epsilon
        return perturbation
class AdvBiomLoss(nn.Module):
    """AdvBiom Loss Function.
    
    Combines identity loss and perceptual loss as described in the paper:
    L = λi * L_identity + λp * L_perceptual
    Where:
    - λi = 10.0 (identity loss weight)
    - λp = 1.0 (perceptual loss weight)
    """
    
    def __init__(self,
                 face_model: nn.Module,
                 lambda_identity: float = 10.0,
                 lambda_perceptual: float = 1.0,
                 device: str = 'cuda'):
        """Initialize the AdvBiom loss function.
        
        Args:
            face_model: Pre-trained face recognition model (e.g., FaceNet)
            lambda_identity: Weight for identity loss (λi = 10.0)
            lambda_perceptual: Weight for perceptual loss (λp = 1.0)
            device: Device for computation
        """
        super(AdvBiomLoss, self).__init__()
        self.face_model = face_model
        self.face_model.eval()
        self.lambda_identity = lambda_identity
        self.lambda_perceptual = lambda_perceptual
        self.device = device
        for param in self.face_model.parameters():
            param.requires_grad = False
    def compute_identity_loss(self,
                            original_images: torch.Tensor,
                            adversarial_images: torch.Tensor,
                            attack_type: str = 'obfuscation') -> torch.Tensor:
        """Compute identity loss for adversarial examples.
        
        Args:
            original_images: Original face images [B, 3, 160, 160]
            adversarial_images: Adversarial face images [B, 3, 160, 160]
            attack_type: 'obfuscation' or 'impersonation'
            
        Returns:
            Identity loss tensor
        """
        with torch.no_grad():
            original_embeddings = self.face_model(original_images)
        adversarial_embeddings = self.face_model(adversarial_images)
        if attack_type == 'obfuscation':
            similarity = F.cosine_similarity(original_embeddings, adversarial_embeddings, dim=1)
            identity_loss = torch.mean(similarity)
        else:
            similarity = F.cosine_similarity(original_embeddings, adversarial_embeddings, dim=1)
            identity_loss = torch.mean(1.0 - similarity)
        return identity_loss
    def compute_perceptual_loss(self,
                              original_images: torch.Tensor,
                              adversarial_images: torch.Tensor) -> torch.Tensor:
        """Compute perceptual loss to maintain visual quality.
        
        Args:
            original_images: Original face images [B, 3, 160, 160]
            adversarial_images: Adversarial face images [B, 3, 160, 160]
            
        Returns:
            Perceptual loss tensor
        """
        perceptual_loss = F.mse_loss(adversarial_images, original_images)
        return perceptual_loss
    def forward(self,
                original_images: torch.Tensor,
                adversarial_images: torch.Tensor,
                attack_type: str = 'obfuscation') -> Dict[str, torch.Tensor]:
        """Compute total AdvBiom loss.
        
        Args:
            original_images: Original face images [B, 3, 160, 160]
            adversarial_images: Adversarial face images [B, 3, 160, 160]
            attack_type: 'obfuscation' or 'impersonation'
            
        Returns:
            Dictionary containing loss components and total loss
        """
        identity_loss = self.compute_identity_loss(original_images, adversarial_images, attack_type)
        perceptual_loss = self.compute_perceptual_loss(original_images, adversarial_images)
        total_loss = (self.lambda_identity * identity_loss +
                     self.lambda_perceptual * perceptual_loss)
        return {
            'total_loss': total_loss,
            'identity_loss': identity_loss,
            'perceptual_loss': perceptual_loss
        }
class AdvBiomTrainer:
    """AdvBiom Training Pipeline.
    
    Implements the exact training procedure from the paper:
    - ADAM optimizer with β1=0.5, β2=0.9
    - Batch size: 32
    - Training steps: 200,000
    - Learning rate: 0.0001 (fixed)
    """
    
    def __init__(self,
                 generator: AdvBiomGenerator,
                 face_model: nn.Module,
                 device: str = 'cuda',
                 learning_rate: float = 0.0001,
                 beta1: float = 0.5,
                 beta2: float = 0.9):
        """Initialize the AdvBiom trainer.
        
        Args:
            generator: AdvBiom generator model
            face_model: Pre-trained face recognition model
            device: Device for training
            learning_rate: Learning rate (0.0001 as per paper)
            beta1: Adam beta1 parameter (0.5 as per paper)
            beta2: Adam beta2 parameter (0.9 as per paper)
        """
        self.generator = generator.to(device)
        self.face_model = face_model.to(device)
        self.device = device
        self.criterion = AdvBiomLoss(face_model, device=device)
        self.optimizer = optim.Adam(
            self.generator.parameters(),
            lr=learning_rate,
            betas=(beta1, beta2)
        )
        self.step_count = 0
        self.max_steps = 200000
    def train_step(self,
                   batch: torch.Tensor,
                   attack_type: str = 'obfuscation') -> Dict[str, float]:
        """Perform one training step.
        
        Args:
            batch: Batch of face images [B, 3, 160, 160]
            attack_type: 'obfuscation' or 'impersonation'
            
        Returns:
            Dictionary containing loss values
        """
        self.generator.train()
        self.optimizer.zero_grad()
        original_images = batch.to(self.device)
        perturbations = self.generator(original_images)
        adversarial_images = original_images + perturbations
        adversarial_images = torch.clamp(adversarial_images, -1.0, 1.0)
        loss_dict = self.criterion(original_images, adversarial_images, attack_type)
        loss_dict['total_loss'].backward()
        self.optimizer.step()
        self.step_count += 1
        return {k: v.item() for k, v in loss_dict.items()}
    def train(self,
              dataloader: DataLoader,
              attack_type: str = 'obfuscation',
              save_dir: str = 'models/advbiom',
              log_interval: int = 50,
              save_interval: int = 10000,
              eval_interval: int = 1000) -> None:
        """Train the AdvBiom generator.
        
        Args:
            dataloader: DataLoader for training data
            attack_type: 'obfuscation' or 'impersonation'
            save_dir: Directory to save model checkpoints
            log_interval: Steps between logging (default: 50 for frequent updates)
            save_interval: Steps between saving checkpoints
            eval_interval: Steps between evaluation (attack success rate)
        """
        import time
        from tqdm import tqdm
        os.makedirs(save_dir, exist_ok=True)
        print(f"Starting AdvBiom training for {attack_type} attack")
        print(f"Target steps: {self.max_steps:,}")
        print(f"Epsilon: {self.generator.epsilon}")
        print("=" * 60)
        running_losses = {'total_loss': 0.0, 'identity_loss': 0.0, 'perceptual_loss': 0.0}
        loss_history = []
        attack_success_history = []
        start_time = time.time()
        pbar = tqdm(total=self.max_steps, desc="AdvBiom Training",
                   bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
        while self.step_count < self.max_steps:
            for batch in dataloader:
                if self.step_count >= self.max_steps:
                    break
                losses = self.train_step(batch['image'], attack_type)
                for key in running_losses:
                    running_losses[key] += losses[key]
                pbar.set_postfix({
                    'Total': f"{losses['total_loss']:.4f}",
                    'Identity': f"{losses['identity_loss']:.4f}",
                    'Perceptual': f"{losses['perceptual_loss']:.4f}"
                })
                pbar.update(1)
                if self.step_count % log_interval == 0 and self.step_count > 0:
                    avg_losses = {k: v / log_interval for k, v in running_losses.items()}
                    loss_history.append(avg_losses.copy())
                    elapsed = time.time() - start_time
                    steps_per_sec = self.step_count / elapsed
                    eta_seconds = (self.max_steps - self.step_count) / steps_per_sec if steps_per_sec > 0 else 0
                    eta_hours = eta_seconds / 3600
                    print(f"\n📊 Step {self.step_count:6d}/{self.max_steps:6d} | "
                          f"Total: {avg_losses['total_loss']:.4f} | "
                          f"Identity: {avg_losses['identity_loss']:.4f} | "
                          f"Perceptual: {avg_losses['perceptual_loss']:.4f} | "
                          f"Speed: {steps_per_sec:.1f} steps/s | "
                          f"ETA: {eta_hours:.1f}h")
                    running_losses = {k: 0.0 for k in running_losses}
                if self.step_count % eval_interval == 0 and self.step_count > 0:
                    success_rate = self.evaluate_attack_success(dataloader, attack_type, num_samples=100)
                    attack_success_history.append((self.step_count, success_rate))
                    print(f"🎯 Attack Success Rate: {success_rate:.2f}%")
                if self.step_count % save_interval == 0 and self.step_count > 0:
                    self.save_checkpoint(save_dir, attack_type)
                    print(f"💾 Checkpoint saved at step {self.step_count}")
        pbar.close()
        print("\n🎉 Training completed!")
        self.save_checkpoint(save_dir, attack_type, final=True)
        import json
        history = {
            'loss_history': loss_history,
            'attack_success_history': attack_success_history,
            'total_steps': self.step_count,
            'attack_type': attack_type,
            'epsilon': self.generator.epsilon
        }
        with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)
        print(f"📈 Training history saved to: {os.path.join(save_dir, 'training_history.json')}")
    def evaluate_attack_success(self, dataloader, attack_type: str, num_samples: int = 100) -> float:
        """Evaluate attack success rate on a small sample.
        
        Args:
            dataloader: DataLoader for evaluation
            attack_type: Type of attack
            num_samples: Number of samples to evaluate
            
        Returns:
            Attack success rate as percentage
        """
        self.generator.eval()
        successful_attacks = 0
        total_samples = 0
        with torch.no_grad():
            for batch in dataloader:
                if total_samples >= num_samples:
                    break
                original_images = batch['image'].to(self.device)
                batch_size = original_images.size(0)
                perturbations = self.generator(original_images)
                adversarial_images = original_images + perturbations
                adversarial_images = torch.clamp(adversarial_images, -1.0, 1.0)
                original_embeddings = self.face_model(original_images)
                adversarial_embeddings = self.face_model(adversarial_images)
                similarities = torch.nn.functional.cosine_similarity(
                    original_embeddings, adversarial_embeddings, dim=1
                )
                if attack_type == 'obfuscation':
                    successful_attacks += (similarities < 0.5).sum().item()
                else:
                    successful_attacks += (similarities > 0.8).sum().item()
                total_samples += batch_size
                if total_samples >= num_samples:
                    break
        self.generator.train()
        return (successful_attacks / total_samples) * 100.0 if total_samples > 0 else 0.0
    def save_checkpoint(self, save_dir: str, attack_type: str, final: bool = False) -> None:
        suffix = 'final' if final else f'step_{self.step_count}'
        checkpoint_path = os.path.join(save_dir, f'advbiom_{attack_type}_{suffix}.pth')
        torch.save({
            'step': self.step_count,
            'generator_state_dict': self.generator.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.generator.epsilon,
            'attack_type': attack_type
        }, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")
def create_advbiom_models(epsilon: float = 3.0, device: str = 'cuda') -> Tuple[AdvBiomGenerator, nn.Module]:
    """Create AdvBiom generator and face recognition model.
    
    Args:
        epsilon: Perturbation magnitude (3.0 for obfuscation, 8.0 for impersonation)
        device: Device for models
        
    Returns:
        Tuple of (generator, face_model)
    """
    generator = AdvBiomGenerator(epsilon=epsilon)
    print("Using pre-trained VGGFace2 model (AdvBiom paper approach)")
    face_model = InceptionResnetV1(pretrained='vggface2').eval()
    return generator, face_model
if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    generator, face_model = create_advbiom_models(epsilon=3.0, device=device)
    trainer = AdvBiomTrainer(generator, face_model, device=device)
    print("AdvBiom models created successfully!")
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Device: {device}")
