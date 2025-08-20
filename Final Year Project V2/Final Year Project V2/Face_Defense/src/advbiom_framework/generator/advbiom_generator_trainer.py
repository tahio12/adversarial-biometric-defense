1. Loading face recognition models (FaceNet and/or ArcFace)
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import random
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from models.face.facenet.model import load_facenet
from models.face.arcface.model import load_arcface
from src.advbiom_framework.generator.advbiom_generator_models import create_generator, create_discriminator, PerceptualLoss, LATENT_DIM
DEFAULT_IMAGE_SIZE = 112
BATCH_SIZE = 32
LEARNING_RATE_G = 2e-4
LEARNING_RATE_D = 2e-4
BETA1 = 0.5
BETA2 = 0.999
class FaceDataset(Dataset):
    Dataset for loading face images for adversarial training.
    def __init__(self, face_dir, transform=None, max_samples=None):
        Initialize the face dataset.
        Args:
            face_dir: Directory containing aligned face images
            transform: Optional image transformations
            max_samples: Maximum number of samples to use
        self.face_dir = face_dir
        self.transform = transform
        self.image_paths = []
        for root, _, files in os.walk(face_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(root, file))
        if max_samples and max_samples < len(self.image_paths):
            self.image_paths = random.sample(self.image_paths, max_samples)
        print(f"Loaded {len(self.image_paths)} face images for training")
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, img_path
class AdvBiomTrainer:
    Trainer for the AdvBiom adversarial face generator.
    def __init__(self,
                 data_dir,
                 output_dir,
                 target_model='facenet',
                 device=None,
                 image_size=DEFAULT_IMAGE_SIZE,
                 batch_size=BATCH_SIZE,
                 lr_g=LEARNING_RATE_G,
                 lr_d=LEARNING_RATE_D):
        Initialize the trainer.
        Args:
            data_dir: Directory containing aligned face images for training
            output_dir: Directory to save checkpoints and samples
            target_model: Target face recognition model ('facenet', 'arcface', or 'both')
            device: Device to run training on
            image_size: Size of input face images
            batch_size: Batch size for training
            lr_g: Learning rate for generator
            lr_d: Learning rate for discriminator
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.target_model_name = target_model
        self.image_size = image_size
        self.batch_size = batch_size
        os.makedirs(output_dir, exist_ok=True)
        self.checkpoint_dir = os.path.join(output_dir, 'checkpoints')
        self.sample_dir = os.path.join(output_dir, 'samples')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.sample_dir, exist_ok=True)
        self.setup_models()
        self.optimizer_G = optim.Adam(self.generator.parameters(), lr=lr_g, betas=(BETA1, BETA2))
        self.optimizer_D = optim.Adam(self.discriminator.parameters(), lr=lr_d, betas=(BETA1, BETA2))
        self.setup_losses()
        self.setup_data()
        self.stats = {
            'g_losses': [],
            'd_losses': [],
            'adv_losses': [],
            'recon_losses': [],
            'gan_losses': []
        }
    def setup_models(self):
        print(f"Setting up models on {self.device}...")
        self.generator = create_generator(device=self.device)
        self.discriminator = create_discriminator(device=self.device)
        if self.target_model_name.lower() == 'facenet':
            self.target_models = [load_facenet(device=self.device)]
            print("Using FaceNet as target model")
        elif self.target_model_name.lower() == 'arcface':
            self.target_models = [load_arcface(device=self.device)]
            print("Using ArcFace as target model")
        elif self.target_model_name.lower() == 'both':
            self.target_models = [
                load_facenet(device=self.device),
                load_arcface(device=self.device)
            ]
            print("Using both FaceNet and ArcFace as target models")
        else:
            raise ValueError(f"Unknown target model: {self.target_model_name}")
        for model in self.target_models:
            for param in model.get_model().parameters():
                param.requires_grad = False
        self.feature_extractor = models.vgg16(weights='DEFAULT').features.to(self.device)
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    def setup_losses(self):
        self.gan_loss = nn.BCEWithLogitsLoss()
        content_layers = ['3', '8', '15']
        style_layers = ['1', '6', '11', '20', '25']
        self.perceptual_loss = PerceptualLoss(
            self.feature_extractor,
            content_layers,
            style_layers,
            content_weight=1.0,
            style_weight=1.0,
            tv_weight=0.3
        ).to(self.device)
        self.mse_loss = nn.MSELoss()
    def setup_data(self):
        transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
        self.dataset = FaceDataset(self.data_dir, transform=transform)
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
    def compute_adversarial_loss(self, real_imgs, adv_imgs):
        Compute adversarial loss against face recognition models.
        The goal is to maximize the distance between embeddings of real and adversarial images.
        adv_loss = 0.0
        for target_model in self.target_models:
            with torch.no_grad():
                real_embeddings = target_model.get_model()(real_imgs)
            adv_embeddings = target_model.get_model()(adv_imgs)
            sim = torch.sum(real_embeddings * adv_embeddings, dim=1) / (
                torch.norm(real_embeddings, dim=1) * torch.norm(adv_embeddings, dim=1)
            )
            current_loss = (1 - sim).mean()
            adv_loss += current_loss
        adv_loss /= len(self.target_models)
        return adv_loss
    def train_step(self, real_imgs):
        Perform a single training step for both generator and discriminator.
        Args:
            real_imgs: Batch of real face images
        Returns:
            Dictionary of losses
        batch_size = real_imgs.size(0)
        real_label = torch.ones(batch_size, 1, 7, 7, device=self.device)
        fake_label = torch.zeros(batch_size, 1, 7, 7, device=self.device)
        latent = torch.randn(batch_size, LATENT_DIM, device=self.device)
        self.optimizer_D.zero_grad()
        d_real = self.discriminator(real_imgs)
        d_real_loss = self.gan_loss(d_real, real_label)
        with torch.no_grad():
            perturbation, adv_imgs = self.generator(real_imgs, latent)
        d_fake = self.discriminator(adv_imgs.detach())
        d_fake_loss = self.gan_loss(d_fake, fake_label)
        d_loss = d_real_loss + d_fake_loss
        d_loss.backward()
        self.optimizer_D.step()
        self.optimizer_G.zero_grad()
        perturbation, adv_imgs = self.generator(real_imgs, latent)
        d_fake = self.discriminator(adv_imgs)
        g_gan_loss = self.gan_loss(d_fake, real_label)
        adv_loss = self.compute_adversarial_loss(real_imgs, adv_imgs)
        percep_loss, _, _, _ = self.perceptual_loss(adv_imgs, real_imgs)
        pert_loss = self.mse_loss(perturbation, torch.zeros_like(perturbation))
        g_loss = g_gan_loss + 10.0 * adv_loss + 5.0 * percep_loss + 1.0 * pert_loss
        g_loss.backward()
        self.optimizer_G.step()
        return {
            'g_loss': g_loss.item(),
            'g_gan_loss': g_gan_loss.item(),
            'adv_loss': adv_loss.item(),
            'percep_loss': percep_loss.item(),
            'pert_loss': pert_loss.item(),
            'd_loss': d_loss.item(),
        }
    def train(self, num_epochs):
        Train the adversarial face generator.
        Args:
            num_epochs: Number of epochs to train
        Returns:
            Training statistics
        print(f"Starting training for {num_epochs} epochs...")
        for epoch in range(num_epochs):
            epoch_losses = {
                'g_loss': 0.0,
                'g_gan_loss': 0.0,
                'adv_loss': 0.0,
                'percep_loss': 0.0,
                'pert_loss': 0.0,
                'd_loss': 0.0,
            }
            start_time = time.time()
            pbar = tqdm(self.dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
            for batch_idx, (real_imgs, _) in enumerate(pbar):
                real_imgs = real_imgs.to(self.device)
                step_losses = self.train_step(real_imgs)
                for k, v in step_losses.items():
                    epoch_losses[k] += v
                pbar.set_postfix({
                    'g_loss': step_losses['g_loss'],
                    'adv_loss': step_losses['adv_loss'],
                    'd_loss': step_losses['d_loss']
                })
                if batch_idx % 100 == 0:
                    self.generate_samples(epoch, batch_idx)
            num_batches = len(self.dataloader)
            for k in epoch_losses:
                epoch_losses[k] /= num_batches
            self.stats['g_losses'].append(epoch_losses['g_loss'])
            self.stats['d_losses'].append(epoch_losses['d_loss'])
            self.stats['adv_losses'].append(epoch_losses['adv_loss'])
            self.stats['recon_losses'].append(epoch_losses['percep_loss'])
            self.stats['gan_losses'].append(epoch_losses['g_gan_loss'])
            epoch_time = time.time() - start_time
            print(f"Epoch {epoch+1}/{num_epochs} completed in {epoch_time:.2f}s")
            print(f"G Loss: {epoch_losses['g_loss']:.4f}, D Loss: {epoch_losses['d_loss']:.4f}")
            print(f"Adv Loss: {epoch_losses['adv_loss']:.4f}, Percep Loss: {epoch_losses['percep_loss']:.4f}")
            if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1:
                self.save_checkpoint(epoch)
        return self.stats
    def generate_samples(self, epoch, batch_idx):
        Generate and save sample adversarial images.
        Args:
            epoch: Current epoch
            batch_idx: Current batch index
        with torch.no_grad():
            real_imgs, _ = next(iter(DataLoader(self.dataset, batch_size=8, shuffle=True)))
            real_imgs = real_imgs.to(self.device)
            latent = torch.randn(real_imgs.size(0), LATENT_DIM, device=self.device)
            perturbation, adv_imgs = self.generator(real_imgs, latent)
            vis_perturbation = perturbation * 5.0
            def denormalize(imgs):
                return imgs * 0.5 + 0.5
            real_imgs = denormalize(real_imgs)
            adv_imgs = denormalize(adv_imgs)
            vis_perturbation = denormalize(vis_perturbation)
            sample_dir = os.path.join(self.sample_dir, f"epoch_{epoch+1}")
            os.makedirs(sample_dir, exist_ok=True)
            for i in range(real_imgs.size(0)):
                real_img = real_imgs[i].cpu().numpy().transpose(1, 2, 0)
                adv_img = adv_imgs[i].cpu().numpy().transpose(1, 2, 0)
                pert_img = vis_perturbation[i].cpu().numpy().transpose(1, 2, 0)
                real_img = np.clip(real_img, 0.0, 1.0)
                adv_img = np.clip(adv_img, 0.0, 1.0)
                pert_img = np.clip(pert_img, 0.0, 1.0)
                fig, axs = plt.subplots(1, 3, figsize=(15, 5))
                axs[0].imshow(real_img)
                axs[0].set_title("Original")
                axs[0].axis('off')
                axs[1].imshow(pert_img)
                axs[1].set_title("Perturbation (x5)")
                axs[1].axis('off')
                axs[2].imshow(adv_img)
                axs[2].set_title("Adversarial")
                axs[2].axis('off')
                plt.tight_layout()
                plt.savefig(os.path.join(sample_dir, f"sample_{batch_idx}_{i}.png"))
                plt.close()
    def save_checkpoint(self, epoch):
        Save model checkpoint.
        Args:
            epoch: Current epoch
        checkpoint = {
            'epoch': epoch,
            'generator': self.generator.state_dict(),
            'discriminator': self.discriminator.state_dict(),
            'optimizer_G': self.optimizer_G.state_dict(),
            'optimizer_D': self.optimizer_D.state_dict(),
            'stats': self.stats
        }
        torch.save(checkpoint, os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch+1}.pt"))
        print(f"Checkpoint saved for epoch {epoch+1}")
    def load_checkpoint(self, checkpoint_path):
        Load model checkpoint.
        Args:
            checkpoint_path: Path to the checkpoint file
        Returns:
            Epoch number of the loaded checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.generator.load_state_dict(checkpoint['generator'])
        self.discriminator.load_state_dict(checkpoint['discriminator'])
        self.optimizer_G.load_state_dict(checkpoint['optimizer_G'])
        self.optimizer_D.load_state_dict(checkpoint['optimizer_D'])
        self.stats = checkpoint['stats']
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']+1}")
        return checkpoint['epoch']
def main(args):
    trainer = AdvBiomTrainer(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        target_model=args.target_model,
        device=torch.device(args.device),
        image_size=args.image_size,
        batch_size=args.batch_size,
        lr_g=args.lr_g,
        lr_d=args.lr_d
    )
    start_epoch = 0
    if args.checkpoint:
        start_epoch = trainer.load_checkpoint(args.checkpoint) + 1
    trainer.train(args.epochs)
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train AdvBiom face generator")
    parser.add_argument("--data_dir", required=True, help="Directory with aligned face images")
    parser.add_argument("--output_dir", required=True, help="Directory to save outputs")
    parser.add_argument("--target_model", choices=["facenet", "arcface", "both"], default="facenet",
                        help="Target face recognition model to attack")
    parser.add_argument("--device", default="cuda", help="Device to use (cuda or cpu)")
    parser.add_argument("--image_size", type=int, default=DEFAULT_IMAGE_SIZE, help="Image size")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr_g", type=float, default=LEARNING_RATE_G, help="Generator learning rate")
    parser.add_argument("--lr_d", type=float, default=LEARNING_RATE_D, help="Discriminator learning rate")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--checkpoint", default=None, help="Path to checkpoint to resume training")
    args = parser.parse_args()
    main(args)
