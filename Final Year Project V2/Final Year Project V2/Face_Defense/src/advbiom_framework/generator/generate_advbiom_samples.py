#!/usr/bin/env python3

import os
import torch
import argparse
from tqdm import tqdm
from PIL import Image
import numpy as np
from torchvision import transforms
from torchvision.utils import save_image
from advbiom_generator_models import create_generator, LATENT_DIM
from advbiom_generator_trainer import FaceDataset
def generate_adversarial_examples(
    generator,
    data_loader,
    output_dir,
    device,
    max_samples=4300
):
    os.makedirs(output_dir, exist_ok=True)
    generator.eval()
    sample_count = 0
    with torch.no_grad():
        for real_imgs, img_paths in tqdm(data_loader, desc="Generating adversarial examples"):
            if sample_count >= max_samples:
                break
            real_imgs = real_imgs.to(device)
            batch_size = real_imgs.size(0)
            latent = torch.randn(batch_size, LATENT_DIM, device=device)
            _, adv_imgs = generator(real_imgs, latent)
            adv_imgs = adv_imgs * 0.5 + 0.5
            for i in range(batch_size):
                if sample_count >= max_samples:
                    break
                base_name = os.path.splitext(os.path.basename(img_paths[i]))[0]
                save_image(adv_imgs[i], os.path.join(output_dir, f"{base_name}_adv.png"))
                if sample_count % 100 == 0:
                    print(f"\nProgress: {sample_count}/{max_samples} adversarial examples generated")
                sample_count += 1
    print(f"\nCompleted! Generated {sample_count} adversarial examples")
def main():
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    data_dir = os.path.join(project_root, "data", "face", "LFW", "raw", "lfw-deepfunneled")
    output_dir = os.path.join(project_root, "data", "defense_dataset", "Advbiom")
    checkpoint_path = os.path.join(project_root, "models", "face", "advbiom", "advbiom_obfuscation_final.pth")
    parser = argparse.ArgumentParser(description="Generate adversarial examples using trained AdvBiom generator")
    parser.add_argument("--data_dir", default=data_dir, help="Directory with aligned face images")
    parser.add_argument("--output_dir", default=output_dir, help="Directory to save adversarial examples")
    parser.add_argument("--checkpoint", default=checkpoint_path, help="Path to generator checkpoint")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--max_samples", type=int, default=4300, help="Maximum number of samples to generate")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. Please ensure GPU is properly set up.")
        exit(1)
    device = torch.device("cuda")
    print(f"Using device: {device}")
    print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory Available: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    transform = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    dataset = FaceDataset(args.data_dir, transform=transform)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    print(f"\nLoading generator from: {args.checkpoint}")
    generator = create_generator(device=device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    if 'generator_state_dict' in checkpoint:
        generator.load_state_dict(checkpoint['generator_state_dict'])
    elif 'generator' in checkpoint:
        generator.load_state_dict(checkpoint['generator'])
    else:
        generator.load_state_dict(checkpoint)
    generator.eval()
    print(f"GPU Memory Used after model loading: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"GPU Memory Reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    print("\nStarting AdvBiom adversarial example generation...")
    print(f"Target: Generate {args.max_samples} adversarial examples")
    print(f"Input directory: {args.data_dir}")
    print(f"Output directory: {args.output_dir}")
    generate_adversarial_examples(
        generator=generator,
        data_loader=data_loader,
        output_dir=args.output_dir,
        device=device,
        max_samples=args.max_samples
    )
    print(f"\nFinal GPU Memory Stats:")
    print(f"Memory Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"GPU Memory Reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    torch.cuda.empty_cache()
if __name__ == "__main__":
    main()
