#!/usr/bin/env python3

import os
import sys
import argparse
import torch
import json
import time
from pathlib import Path
from tqdm import tqdm
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
from torch.utils.data import DataLoader
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data_preprocessing.general_face_preprocessing import setup_face_detector, process_image
from src.data_preprocessing.face_alignment_tools import batch_align_faces, process_dir_with_subdirs
from src.data_preprocessing.face_normalization_tools import process_directory
from models.face.facenet.model import load_facenet
from models.face.arcface.model import load_arcface
from src.advbiom_framework.generator.advbiom_generator_models import create_generator
from src.advbiom_framework.generator.advbiom_generator_trainer import AdvBiomTrainer, FaceDataset
from src.adversarial_attacks.face.attack_success_evaluator import AdvFaceEvaluator
from src.helper_utilities.visualization_and_metrics import create_directory
def preprocess_faces(args):
    Preprocess face images for attack training and evaluation.
    Args:
        args: Command-line arguments
    print(f"Preprocessing face images from {args.input_dir}")
    aligned_dir = os.path.join(args.output_dir, 'aligned')
    normalized_dir = os.path.join(args.output_dir, 'normalized')
    create_directory(aligned_dir)
    create_directory(normalized_dir)
    print("Step 1: Aligning faces...")
    if args.recursive:
        process_dir_with_subdirs(
            args.input_dir,
            aligned_dir,
            method=args.align_method,
            output_size=(args.image_size, args.image_size)
        )
    else:
        image_paths = []
        for root, _, files in os.walk(args.input_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    image_paths.append(os.path.join(root, file))
        batch_align_faces(
            image_paths,
            aligned_dir,
            method=args.align_method,
            output_size=(args.image_size, args.image_size)
        )
    print("Step 2: Normalizing aligned faces...")
    process_directory(
        aligned_dir,
        normalized_dir,
        normalization=args.norm_method,
        image_size=(args.image_size, args.image_size),
        enhance_contrast=args.enhance_contrast,
        recursive=args.recursive
    )
    print(f"Preprocessing completed. Results saved to {args.output_dir}")
    print(f"Aligned faces: {aligned_dir}")
    print(f"Normalized faces: {normalized_dir}")
    return normalized_dir
def train_generator(args):
    Train the adversarial face generator.
    Args:
        args: Command-line arguments
    Returns:
        Path to the trained generator
    print(f"Training adversarial face generator...")
    trainer = AdvBiomTrainer(
        data_dir=args.train_dir,
        output_dir=args.output_dir,
        target_model=args.target_model,
        device=torch.device(args.device),
        image_size=args.image_size,
        batch_size=args.batch_size,
        lr_g=args.lr_g,
        lr_d=args.lr_d
    )
    trainer.train(args.epochs)
    checkpoint_path = os.path.join(
        args.output_dir, 'checkpoints', f"checkpoint_epoch_{args.epochs}.pt"
    )
    print(f"Training completed. Model saved to {checkpoint_path}")
    return checkpoint_path
def generate_attacks(args):
    Generate adversarial face images.
    Args:
        args: Command-line arguments
    print(f"Generating adversarial face images...")
    create_directory(args.output_dir)
    transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    dataset = FaceDataset(args.input_dir, transform=transform)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
    )
    device = torch.device(args.device)
    generator = create_generator(pretrained_path=args.generator_path, device=device)
    generator.eval()
    all_paths = []
    all_adv_paths = []
    with torch.no_grad():
        for i, (imgs, paths) in enumerate(tqdm(dataloader, desc="Generating attacks")):
            imgs = imgs.to(device)
            latent = torch.randn(imgs.size(0), 128, device=device)
            perturbations, adv_imgs = generator(imgs, latent)
            for j in range(imgs.size(0)):
                path = paths[j]
                filename = os.path.basename(path)
                rel_dir = os.path.relpath(os.path.dirname(path), args.input_dir)
                output_dir = os.path.join(args.output_dir, rel_dir)
                create_directory(output_dir)
                adv_img = adv_imgs[j].cpu()
                adv_img = (adv_img * 0.5 + 0.5) * 255
                adv_img = adv_img.permute(1, 2, 0).numpy().astype(np.uint8)
                adv_path = os.path.join(output_dir, filename)
                Image.fromarray(adv_img).save(adv_path)
                all_paths.append(path)
                all_adv_paths.append(adv_path)
                if args.save_perturbations:
                    pert_img = perturbations[j].cpu()
                    pert_img = pert_img * 5.0
                    pert_img = (pert_img * 0.5 + 0.5) * 255
                    pert_img = pert_img.permute(1, 2, 0).numpy().astype(np.uint8)
                    pert_path = os.path.join(output_dir, f"pert_{filename}")
                    Image.fromarray(pert_img).save(pert_path)
    print(f"Generated {len(all_adv_paths)} adversarial images in {args.output_dir}")
    return all_adv_paths
def evaluate_attacks(args):
    Evaluate the effectiveness of adversarial face attacks.
    Args:
        args: Command-line arguments
    print(f"Evaluating adversarial face attacks...")
    evaluator = AdvFaceEvaluator(
        generator_path=args.generator_path,
        target_model=args.target_model,
        device=torch.device(args.device),
        image_size=args.image_size,
        batch_size=args.batch_size
    )
    transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    dataset = FaceDataset(args.input_dir, transform=transform)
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
    create_directory(args.output_dir)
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
    return results
def run_full_pipeline(args):
    Run the complete face attack pipeline.
    Args:
        args: Command-line arguments
    print("Running complete AdvBiom face attack pipeline...")
    if args.preprocess:
        preprocess_args = argparse.Namespace(
            input_dir=args.input_dir,
            output_dir=os.path.join(args.output_dir, 'preprocessed'),
            align_method=args.align_method,
            norm_method=args.norm_method,
            image_size=args.image_size,
            enhance_contrast=args.enhance_contrast,
            recursive=args.recursive
        )
        preprocessed_dir = preprocess_faces(preprocess_args)
    else:
        preprocessed_dir = args.input_dir
        print(f"Skipping preprocessing, using images from: {preprocessed_dir}")
    if args.train:
        train_args = argparse.Namespace(
            train_dir=preprocessed_dir,
            output_dir=os.path.join(args.output_dir, 'generator'),
            target_model=args.target_model,
            device=args.device,
            image_size=args.image_size,
            batch_size=args.batch_size,
            lr_g=args.lr_g,
            lr_d=args.lr_d,
            epochs=args.epochs
        )
        generator_path = train_generator(train_args)
    else:
        generator_path = args.generator_path
        print(f"Skipping training, using generator from: {generator_path}")
    if args.generate:
        generate_args = argparse.Namespace(
            input_dir=preprocessed_dir,
            output_dir=os.path.join(args.output_dir, 'adversarial'),
            generator_path=generator_path,
            device=args.device,
            image_size=args.image_size,
            batch_size=args.batch_size,
            save_perturbations=True
        )
        adversarial_dir = generate_attacks(generate_args)
    else:
        adversarial_dir = args.output_dir
        print(f"Skipping generation, using existing adversarial images")
    if args.evaluate:
        evaluate_args = argparse.Namespace(
            input_dir=preprocessed_dir,
            target_dir=args.target_dir,
            generator_path=generator_path,
            output_dir=os.path.join(args.output_dir, 'evaluation'),
            target_model=args.target_model,
            device=args.device,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_batches=args.num_batches,
            num_vis=args.num_vis
        )
        results = evaluate_attacks(evaluate_args)
    print("\nFull pipeline completed successfully!")
    print(f"All outputs saved to: {args.output_dir}")
def main():
    parser = argparse.ArgumentParser(description="AdvBiom Face Attack Framework")
    subparsers = parser.add_subparsers(dest='operation', help='Operation to perform')
    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument("--device", default="cuda", help="Device to use (cuda or cpu)")
    parent_parser.add_argument("--image_size", type=int, default=112, help="Image size for processing")
    parent_parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    preprocess_parser = subparsers.add_parser('preprocess', parents=[parent_parser],
                                             help='Preprocess face images')
    preprocess_parser.add_argument("--input_dir", required=True, help="Input directory with raw face images")
    preprocess_parser.add_argument("--output_dir", required=True, help="Output directory for preprocessed images")
    preprocess_parser.add_argument("--align_method", choices=["mtcnn", "dlib"], default="mtcnn",
                                 help="Face alignment method")
    preprocess_parser.add_argument("--norm_method", choices=["basic", "arcface", "facenet", "illumination"],
                                 default="basic", help="Normalization method")
    preprocess_parser.add_argument("--enhance_contrast", action="store_true",
                                 help="Enhance contrast using CLAHE")
    preprocess_parser.add_argument("--recursive", action="store_true",
                                 help="Process directory recursively (for datasets with identity subdirs)")
    train_parser = subparsers.add_parser('train', parents=[parent_parser],
                                       help='Train adversarial face generator')
    train_parser.add_argument("--train_dir", required=True, help="Directory with preprocessed face images")
    train_parser.add_argument("--output_dir", required=True, help="Directory to save outputs")
    train_parser.add_argument("--target_model", choices=["facenet", "arcface", "both"], default="facenet",
                            help="Target face recognition model to attack")
    train_parser.add_argument("--lr_g", type=float, default=2e-4, help="Generator learning rate")
    train_parser.add_argument("--lr_d", type=float, default=2e-4, help="Discriminator learning rate")
    train_parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    generate_parser = subparsers.add_parser('generate', parents=[parent_parser],
                                          help='Generate adversarial face images')
    generate_parser.add_argument("--input_dir", required=True, help="Directory with preprocessed face images")
    generate_parser.add_argument("--output_dir", required=True, help="Directory to save adversarial images")
    generate_parser.add_argument("--generator_path", required=True, help="Path to trained generator checkpoint")
    generate_parser.add_argument("--save_perturbations", action="store_true",
                               help="Save perturbation visualizations")
    evaluate_parser = subparsers.add_parser('evaluate', parents=[parent_parser],
                                          help='Evaluate adversarial face attacks')
    evaluate_parser.add_argument("--input_dir", required=True, help="Directory with face images to attack")
    evaluate_parser.add_argument("--target_dir", default=None,
                               help="Directory with target face images (for impersonation)")
    evaluate_parser.add_argument("--generator_path", required=True, help="Path to trained generator checkpoint")
    evaluate_parser.add_argument("--output_dir", required=True, help="Directory to save results")
    evaluate_parser.add_argument("--target_model", choices=["facenet", "arcface", "both"], default="both",
                               help="Target face recognition model to evaluate against")
    evaluate_parser.add_argument("--num_batches", type=int, default=None,
                               help="Number of batches to evaluate")
    evaluate_parser.add_argument("--num_vis", type=int, default=20,
                               help="Number of attack examples to visualize")
    pipeline_parser = subparsers.add_parser('pipeline', parents=[parent_parser],
                                          help='Run the complete attack pipeline')
    pipeline_parser.add_argument("--input_dir", required=True, help="Input directory with raw face images")
    pipeline_parser.add_argument("--output_dir", required=True, help="Base output directory")
    pipeline_parser.add_argument("--target_dir", default=None,
                               help="Directory with target face images (for impersonation)")
    pipeline_parser.add_argument("--generator_path", default=None,
                               help="Path to pretrained generator (skip training if provided)")
    pipeline_parser.add_argument("--target_model", choices=["facenet", "arcface", "both"], default="facenet",
                               help="Target face recognition model")
    pipeline_parser.add_argument("--preprocess", action="store_true", help="Run preprocessing step")
    pipeline_parser.add_argument("--train", action="store_true", help="Run training step")
    pipeline_parser.add_argument("--generate", action="store_true", help="Run generation step")
    pipeline_parser.add_argument("--evaluate", action="store_true", help="Run evaluation step")
    pipeline_parser.add_argument("--align_method", choices=["mtcnn", "dlib"], default="mtcnn",
                               help="Face alignment method")
    pipeline_parser.add_argument("--norm_method", choices=["basic", "arcface", "facenet", "illumination"],
                               default="basic", help="Normalization method")
    pipeline_parser.add_argument("--enhance_contrast", action="store_true",
                               help="Enhance contrast using CLAHE")
    pipeline_parser.add_argument("--recursive", action="store_true",
                               help="Process directory recursively")
    pipeline_parser.add_argument("--lr_g", type=float, default=2e-4, help="Generator learning rate")
    pipeline_parser.add_argument("--lr_d", type=float, default=2e-4, help="Discriminator learning rate")
    pipeline_parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    pipeline_parser.add_argument("--num_batches", type=int, default=None,
                               help="Number of batches to evaluate")
    pipeline_parser.add_argument("--num_vis", type=int, default=20,
                               help="Number of attack examples to visualize")
    args = parser.parse_args()
    if args.operation == 'preprocess':
        preprocess_faces(args)
    elif args.operation == 'train':
        train_generator(args)
    elif args.operation == 'generate':
        generate_attacks(args)
    elif args.operation == 'evaluate':
        evaluate_attacks(args)
    elif args.operation == 'pipeline':
        run_full_pipeline(args)
    else:
        parser.print_help()
if __name__ == "__main__":
    main()
