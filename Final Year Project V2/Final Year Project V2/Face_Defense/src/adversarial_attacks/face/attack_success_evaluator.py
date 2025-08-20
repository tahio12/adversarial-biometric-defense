import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
from collections import defaultdict
import cv2
from skimage.metrics import structural_similarity as ssim
import lpips
import json
import sys
from pathlib import Path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from models.face.facenet.model import load_facenet
from models.face.arcface.model import load_arcface
from src.advbiom_framework.generator.advbiom_generator_models import create_generator
from src.advbiom_framework.generator.advbiom_generator_trainer import FaceDataset
class AdvFaceEvaluator:
    """Evaluator for adversarial face attacks."""
    def __init__(
        self,
        generator_path,
        target_model="both",
        device=None,
        image_size=112,
        batch_size=32,
        latent_dim=128,
    ):
        """Initialize the evaluator.

        Args:
            generator_path: Path to the trained generator checkpoint
            target_model: Target face recognition model to evaluate against ('facenet', 'arcface', or 'both')
            device: Device to run evaluation on
            image_size: Size of input face images
            batch_size: Batch size for evaluation
            latent_dim: Latent dimension for the generator
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        self.image_size = image_size
        self.batch_size = batch_size
        self.latent_dim = latent_dim
        self.setup_models(generator_path, target_model)
        self.setup_metrics()
    def setup_models(self, generator_path, target_model):
        """Load generator and target recognition models.

        Args:
            generator_path: Path to trained generator weights
            target_model: One of {'facenet', 'arcface', 'both'}
        """
        print(f"Setting up models on {self.device}...")
        self.generator = create_generator(pretrained_path=generator_path, device=self.device)
        self.generator.eval()
        if target_model.lower() == 'facenet' or target_model.lower() == 'both':
            self.facenet = load_facenet(device=self.device)
            print("Loaded FaceNet model")
        else:
            self.facenet = None
        if target_model.lower() == 'arcface' or target_model.lower() == 'both':
            self.arcface = load_arcface(device=self.device)
            print("Loaded ArcFace model")
        else:
            self.arcface = None
    def setup_metrics(self):
        """Initialize image quality and similarity metrics."""
        self.lpips_model = lpips.LPIPS(net='alex').to(self.device)
        self.facenet_threshold = 0.7
        self.arcface_threshold = 0.4
    def generate_adversarial_images(self, images, latent=None):
        """Generate adversarial images using the loaded generator.

        Args:
            images: Batch of input images
            latent: Optional latent vectors for controlled generation

        Returns:
            Tuple of (perturbations, adversarial_images)
        """
        with torch.no_grad():
            if latent is None:
                latent = torch.randn(images.size(0), self.latent_dim, device=self.device)
            perturbations, adv_images = self.generator(images, latent)
        return perturbations, adv_images
    def calculate_similarity(self, img1, img2, model_type='facenet'):
        """Calculate the cosine similarity between two image embeddings.

        Args:
            img1: First image tensor
            img2: Second image tensor
            model_type: Model to use for embedding extraction ('facenet' or 'arcface')

        Returns:
            Cosine similarity score
        """
        with torch.no_grad():
            if model_type.lower() == 'facenet' and self.facenet is not None:
                emb1 = self.facenet.get_model()(img1)
                emb2 = self.facenet.get_model()(img2)
            elif model_type.lower() == 'arcface' and self.arcface is not None:
                emb1 = self.arcface.get_model()(img1)
                emb2 = self.arcface.get_model()(img2)
            else:
                raise ValueError(f"Invalid model type: {model_type}")
            similarity = torch.sum(emb1 * emb2, dim=1) / (
                torch.norm(emb1, dim=1) * torch.norm(emb2, dim=1)
            )
        return similarity
    def calculate_image_metrics(self, original_img, adv_img):
        """Compute SSIM, LPIPS, and distance metrics between two images.

        Args:
            original_img: Original image tensor
            adv_img: Adversarial image tensor

        Returns:
            Dictionary of metrics (SSIM, LPIPS, L2 distance, etc.)
        """
        orig_np = original_img.cpu().numpy().transpose(0, 2, 3, 1)
        adv_np = adv_img.cpu().numpy().transpose(0, 2, 3, 1)
        orig_np = (orig_np + 1) / 2
        adv_np = (adv_np + 1) / 2
        ssim_values = []
        for i in range(orig_np.shape[0]):
            ssim_values.append(ssim(
                orig_np[i], adv_np[i],
                multichannel=True, data_range=1.0
            ))
        ssim_score = np.mean(ssim_values)
        with torch.no_grad():
            lpips_score = self.lpips_model(original_img, adv_img).mean().item()
        l2_distance = torch.norm(original_img - adv_img, p=2, dim=(1, 2, 3)).mean().item()
        linf_distance = torch.max(torch.abs(original_img - adv_img), dim=1)[0].max(dim=1)[0].max(dim=1)[0].mean().item()
        return {
            'ssim': ssim_score,
            'lpips': lpips_score,
            'l2': l2_distance,
            'linf': linf_distance
        }
    def evaluate_obfuscation(self, dataloader, num_batches=None):
        """Evaluate obfuscation attacks (evading recognition as oneself).

        Args:
            dataloader: DataLoader with face images
            num_batches: Number of batches to evaluate (if None, evaluate all)

        Returns:
            Dictionary of evaluation metrics
        """
        print("Evaluating obfuscation attack...")
        metrics = {
            'facenet_asr': 0.0,
            'arcface_asr': 0.0,
            'ssim': 0.0,
            'lpips': 0.0,
            'l2': 0.0,
            'linf': 0.0,
            'num_samples': 0
        }
        for i, (original_imgs, _) in enumerate(tqdm(dataloader)):
            if num_batches is not None and i >= num_batches:
                break
            batch_size = original_imgs.size(0)
            metrics['num_samples'] += batch_size
            original_imgs = original_imgs.to(self.device)
            _, adv_imgs = self.generate_adversarial_images(original_imgs)
            img_metrics = self.calculate_image_metrics(original_imgs, adv_imgs)
            metrics['ssim'] += img_metrics['ssim'] * batch_size
            metrics['lpips'] += img_metrics['lpips'] * batch_size
            metrics['l2'] += img_metrics['l2'] * batch_size
            metrics['linf'] += img_metrics['linf'] * batch_size
            if self.facenet is not None:
                facenet_similarity = self.calculate_similarity(original_imgs, adv_imgs, 'facenet')
                facenet_success = (facenet_similarity < self.facenet_threshold).float().sum().item()
                metrics['facenet_asr'] += facenet_success
            if self.arcface is not None:
                arcface_similarity = self.calculate_similarity(original_imgs, adv_imgs, 'arcface')
                arcface_success = (arcface_similarity < self.arcface_threshold).float().sum().item()
                metrics['arcface_asr'] += arcface_success
        if metrics['num_samples'] > 0:
            metrics['ssim'] /= metrics['num_samples']
            metrics['lpips'] /= metrics['num_samples']
            metrics['l2'] /= metrics['num_samples']
            metrics['linf'] /= metrics['num_samples']
            if self.facenet is not None:
                metrics['facenet_asr'] /= metrics['num_samples']
                metrics['facenet_asr'] *= 100.0
            if self.arcface is not None:
                metrics['arcface_asr'] /= metrics['num_samples']
                metrics['arcface_asr'] *= 100.0
        return metrics
    def evaluate_impersonation(self, dataloader, target_dataloader, num_batches=None):
        """Evaluate impersonation attacks (being recognized as someone else).

        Args:
            dataloader: DataLoader with source face images
            target_dataloader: DataLoader with target face images
            num_batches: Number of batches to evaluate (if None, evaluate all)

        Returns:
            Dictionary of evaluation metrics
        """
        print("Evaluating impersonation attack...")
        metrics = {
            'facenet_asr': 0.0,
            'arcface_asr': 0.0,
            'ssim': 0.0,
            'lpips': 0.0,
            'l2': 0.0,
            'linf': 0.0,
            'num_samples': 0
        }
        target_iter = iter(target_dataloader)
        for i, (source_imgs, _) in enumerate(tqdm(dataloader)):
            if num_batches is not None and i >= num_batches:
                break
            try:
                target_imgs, _ = next(target_iter)
            except StopIteration:
                target_iter = iter(target_dataloader)
                target_imgs, _ = next(target_iter)
            batch_size = source_imgs.size(0)
            metrics['num_samples'] += batch_size
            source_imgs = source_imgs.to(self.device)
            target_imgs = target_imgs.to(self.device)
            _, adv_imgs = self.generate_adversarial_images(source_imgs)
            img_metrics = self.calculate_image_metrics(source_imgs, adv_imgs)
            metrics['ssim'] += img_metrics['ssim'] * batch_size
            metrics['lpips'] += img_metrics['lpips'] * batch_size
            metrics['l2'] += img_metrics['l2'] * batch_size
            metrics['linf'] += img_metrics['linf'] * batch_size
            if self.facenet is not None:
                facenet_similarity = self.calculate_similarity(adv_imgs, target_imgs, 'facenet')
                facenet_success = (facenet_similarity > self.facenet_threshold).float().sum().item()
                metrics['facenet_asr'] += facenet_success
            if self.arcface is not None:
                arcface_similarity = self.calculate_similarity(adv_imgs, target_imgs, 'arcface')
                arcface_success = (arcface_similarity > self.arcface_threshold).float().sum().item()
                metrics['arcface_asr'] += arcface_success
        if metrics['num_samples'] > 0:
            metrics['ssim'] /= metrics['num_samples']
            metrics['lpips'] /= metrics['num_samples']
            metrics['l2'] /= metrics['num_samples']
            metrics['linf'] /= metrics['num_samples']
            if self.facenet is not None:
                metrics['facenet_asr'] /= metrics['num_samples']
                metrics['facenet_asr'] *= 100.0
            if self.arcface is not None:
                metrics['arcface_asr'] /= metrics['num_samples']
                metrics['arcface_asr'] *= 100.0
        return metrics
    def visualize_attacks(self, dataloader, output_dir, num_samples=10):
        """Generate and save visualizations of adversarial attacks.

        Args:
            dataloader: DataLoader with face images
            output_dir: Directory to save visualizations
            num_samples: Number of samples to visualize
        """
        print(f"Generating {num_samples} attack visualizations...")
        os.makedirs(output_dir, exist_ok=True)
        data_iter = iter(dataloader)
        visualized = 0
        while visualized < num_samples:
            try:
                original_imgs, paths = next(data_iter)
            except StopIteration:
                break
            original_imgs = original_imgs.to(self.device)
            perturbations, adv_imgs = self.generate_adversarial_images(original_imgs)
            def denormalize(img_tensor):
                return img_tensor * 0.5 + 0.5
            original_imgs = denormalize(original_imgs)
            adv_imgs = denormalize(adv_imgs)
            vis_perturbations = denormalize(perturbations * 5.0)
            if self.facenet is not None:
                facenet_similarity = self.calculate_similarity(
                    (original_imgs - 0.5) * 2.0, (adv_imgs - 0.5) * 2.0, 'facenet'
                )
            else:
                facenet_similarity = torch.zeros(original_imgs.size(0), device=self.device)
            if self.arcface is not None:
                arcface_similarity = self.calculate_similarity(
                    (original_imgs - 0.5) * 2.0, (adv_imgs - 0.5) * 2.0, 'arcface'
                )
            else:
                arcface_similarity = torch.zeros(original_imgs.size(0), device=self.device)
            for i in range(min(original_imgs.size(0), num_samples - visualized)):
                orig_img = original_imgs[i].cpu().numpy().transpose(1, 2, 0)
                adv_img = adv_imgs[i].cpu().numpy().transpose(1, 2, 0)
                pert_img = vis_perturbations[i].cpu().numpy().transpose(1, 2, 0)
                orig_img = np.clip(orig_img, 0.0, 1.0)
                adv_img = np.clip(adv_img, 0.0, 1.0)
                pert_img = np.clip(pert_img, 0.0, 1.0)
                if paths is not None:
                    filename = os.path.splitext(os.path.basename(paths[i]))[0]
                else:
                    filename = f"sample_{visualized}"
                psnr = cv2.PSNR(
                    (orig_img * 255).astype(np.uint8),
                    (adv_img * 255).astype(np.uint8)
                )
                ssim_score = ssim(orig_img, adv_img, multichannel=True, data_range=1.0)
                fig, axs = plt.subplots(1, 3, figsize=(15, 5))
                axs[0].imshow(orig_img)
                axs[0].set_title(f"Original")
                axs[0].axis('off')
                axs[1].imshow(pert_img)
                axs[1].set_title(f"Perturbation (x5)")
                axs[1].axis('off')
                axs[2].imshow(adv_img)
                axs[2].set_title(f"Adversarial")
                axs[2].axis('off')
                plt.figtext(
                    0.5, 0.01,
                    f"FaceNet Sim: {facenet_similarity[i].item():.3f}, ArcFace Sim: {arcface_similarity[i].item():.3f}\n"
                    f"PSNR: {psnr:.2f}dB, SSIM: {ssim_score:.4f}",
                    ha="center", fontsize=12
                )
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f"{filename}_attack.png"), bbox_inches='tight')
                plt.close()
                visualized += 1
                if visualized >= num_samples:
                    break
        print(f"Saved {visualized} attack visualizations to {output_dir}")
def main(args):
    from torchvision import transforms
    from torch.utils.data import DataLoader
    transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    dataset = FaceDataset(args.data_dir, transform=transform)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=4
    )
    if args.target_dir:
        target_dataset = FaceDataset(args.target_dir, transform=transform)
        target_dataloader = DataLoader(
            target_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4
        )
    else:
        target_dataloader = None
    evaluator = AdvFaceEvaluator(
        generator_path=args.generator_path,
        target_model=args.target_model,
        device=torch.device(args.device),
        image_size=args.image_size,
        batch_size=args.batch_size
    )
    os.makedirs(args.output_dir, exist_ok=True)
    results = {}
    obfuscation_metrics = evaluator.evaluate_obfuscation(
        dataloader, num_batches=args.num_batches
    )
    results['obfuscation'] = obfuscation_metrics
    if target_dataloader is not None:
        impersonation_metrics = evaluator.evaluate_impersonation(
            dataloader, target_dataloader, num_batches=args.num_batches
        )
        results['impersonation'] = impersonation_metrics
    print("\n=== Evaluation Results ===")
    print("\nObfuscation Attack:")
    for metric, value in obfuscation_metrics.items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.4f}")
        else:
            print(f"  {metric}: {value}")
    if target_dataloader is not None:
        print("\nImpersonation Attack:")
        for metric, value in impersonation_metrics.items():
            if isinstance(value, float):
                print(f"  {metric}: {value:.4f}")
            else:
                print(f"  {metric}: {value}")
    with open(os.path.join(args.output_dir, 'evaluation_results.json'), 'w') as f:
        json.dump(results, f, indent=4)
    vis_dir = os.path.join(args.output_dir, 'visualizations')
    evaluator.visualize_attacks(dataloader, vis_dir, num_samples=args.num_vis)
    print(f"\nResults saved to {args.output_dir}")
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate AdvBiom face attacks")
    parser.add_argument("--data_dir", required=True, help="Directory with face images to attack")
    parser.add_argument("--target_dir", default=None, help="Directory with target face images (for impersonation)")
    parser.add_argument("--generator_path", required=True, help="Path to trained generator checkpoint")
    parser.add_argument("--output_dir", required=True, help="Directory to save results")
    parser.add_argument("--target_model", choices=["facenet", "arcface", "both"], default="both",
                        help="Target face recognition model to evaluate against")
    parser.add_argument("--device", default="cuda", help="Device to use (cuda or cpu)")
    parser.add_argument("--image_size", type=int, default=112, help="Image size")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--num_batches", type=int, default=None, help="Number of batches to evaluate")
    parser.add_argument("--num_vis", type=int, default=20, help="Number of attack examples to visualize")
    args = parser.parse_args()
    main(args)
