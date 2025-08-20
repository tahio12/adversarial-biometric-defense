#!/usr/bin/env python3

import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import random
from tqdm import tqdm
import json
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(project_root)
from src.neural_network_models.face import FaceNetModel
from src.dataset_loaders.face_dataset import get_lfw_dataloader
from src.attacks import CarliniWagnerL2
from src.utils import set_seed, create_directory
def parse_args():
    parser = argparse.ArgumentParser(description='Generate face recognition adversarial examples with C&W')
    parser.add_argument('--data_dir', type=str, default='data/face/LFW',
                        help='Path to LFW dataset directory')
    parser.add_argument('--processed_dir', type=str, default='data/face/LFW/processed',
                        help='Path to preprocessed LFW images')
    parser.add_argument('--model_path', type=str, default='models/face/facenet_final.pt',
                        help='Path to trained model checkpoint')
    parser.add_argument('--pretrained', type=str, default='vggface2',
                        choices=['vggface2', 'casia-webface'],
                        help='Pretrained model to use as base')
    parser.add_argument('--c', type=float, default=1.0,
                        help='Initial value of constant c for C&W attack')
    parser.add_argument('--confidence', type=float, default=0.0,
                        help='Confidence margin for the attack')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='Learning rate for optimization')
    parser.add_argument('--binary_search_steps', type=int, default=9,
                        help='Number of binary search steps')
    parser.add_argument('--max_iterations', type=int, default=1000,
                        help='Maximum number of iterations per binary search step')
    parser.add_argument('--targeted', action='store_true',
                        help='Whether to perform targeted attacks')
    parser.add_argument('--num_examples', type=int, default=10,
                        help='Number of adversarial examples to generate')
    parser.add_argument('--results_dir', type=str, default='results/face/cw',
                        help='Directory to save adversarial examples and results')
    parser.add_argument('--save_images', action='store_true',
                        help='Whether to save adversarial images')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use (cpu or cuda)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    return parser.parse_args()
def denormalize_image(img_tensor):
    img_tensor = (img_tensor + 1) / 2
    img_tensor = torch.clamp(img_tensor, 0, 1)
    return img_tensor
def save_comparison_image(original, adversarial, perturbation, save_path, title_info):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    orig_img = denormalize_image(original.squeeze(0)).permute(1, 2, 0).detach().cpu().numpy()
    adv_img = denormalize_image(adversarial.squeeze(0)).permute(1, 2, 0).detach().cpu().numpy()
    pert_img = perturbation.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    orig_img = np.clip(orig_img, 0, 1)
    adv_img = np.clip(adv_img, 0, 1)
    pert_img = (pert_img - pert_img.min()) / (pert_img.max() - pert_img.min())
    axes[0].imshow(orig_img)
    axes[0].set_title('Original')
    axes[0].axis('off')
    axes[1].imshow(adv_img)
    axes[1].set_title('Adversarial')
    axes[1].axis('off')
    axes[2].imshow(pert_img)
    axes[2].set_title('Perturbation (Enhanced)')
    axes[2].axis('off')
    fig.suptitle(title_info, fontsize=12, y=0.95)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Comparison image saved to: {save_path}")
def generate_adversarial_examples(args):
    Generate adversarial examples using C&W.
    Args:
        args: Command line arguments
    set_seed(args.seed)
    create_directory(args.results_dir)
    device = torch.device(args.device)
    print(f"Using device: {device}")
    print(f"Loading dataset from {args.data_dir}")
    _, dataset = get_lfw_dataloader(
        root_dir=args.data_dir,
        processed_dir=args.processed_dir,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        face_detection=False,
        mtcnn_device=args.device
    )
    print(f"Dataset loaded: {len(dataset)} images, {len(dataset.identity_to_idx)} identities")
    print(f"Loading model from {args.model_path}")
    model = FaceNetModel(
        pretrained=args.pretrained,
        device=args.device
    )
    try:
        model.load_model(args.model_path)
    except RuntimeError as e:
        if "size mismatch" in str(e) and "logits" in str(e):
            print(f"⚠️ Model has classification layer from training dataset, loading embedding weights only...")
            checkpoint = torch.load(args.model_path, map_location=model.device)
            model_state_dict = checkpoint['model_state_dict']
            filtered_state_dict = {k: v for k, v in model_state_dict.items()
                                 if not k.startswith('logits.')}
            model.model.load_state_dict(filtered_state_dict, strict=False)
            model.model.eval()
            print(f"✅ Successfully loaded embedding weights (classification layer ignored)")
        else:
            raise e
    model.eval()
    print(f"Initializing C&W attack with c={args.c}, confidence={args.confidence}")
    print(f"Binary search steps: {args.binary_search_steps}, Max iterations: {args.max_iterations}")
    cw = CarliniWagnerL2(
        model=model,
        targeted=args.targeted,
        c=args.c,
        confidence=args.confidence,
        lr=args.lr,
        binary_search_steps=args.binary_search_steps,
        max_iterations=args.max_iterations,
        clip_min=-1.0,
        clip_max=1.0,
        similarity_threshold=0.7,
        device=args.device
    )
    indices = random.sample(range(len(dataset)), args.num_examples)
    results = []
    for i, idx in enumerate(indices):
        print(f"\nGenerating adversarial example {i+1}/{args.num_examples}")
        sample = dataset[idx]
        original_img = sample['image'].unsqueeze(0).to(device)
        identity = sample['identity']
        class_idx = sample['class_idx']
        print(f"Original identity: {identity} (class {class_idx})")
        target_idx = None
        target_img = None
        target_identity = None
        if args.targeted:
            different_identities = [j for j in range(len(dataset))
                                    if dataset[j]['class_idx'] != class_idx]
            if different_identities:
                target_idx = random.choice(different_identities)
                target_sample = dataset[target_idx]
                target_img = target_sample['image'].unsqueeze(0).to(device)
                target_identity = target_sample['identity']
                print(f"Target identity: {target_identity}")
        print("Generating adversarial example (this may take a while)...")
        adv_img = cw.generate(original_img, target_img=target_img)
        verification_results = cw.verify_attack_success(
            original_img=original_img,
            adv_img=adv_img,
            target_img=target_img,
            threshold=0.7
        )
        perturbation_metrics = cw.compute_perturbation_metrics(
            original_img=original_img,
            adv_img=adv_img
        )
        result = {
            'index': idx,
            'original_identity': identity,
            'original_class_idx': class_idx,
            'target_identity': target_identity if args.targeted else None,
            'verification': verification_results,
            'perturbation': perturbation_metrics
        }
        results.append(result)
        print(f"Attack results:")
        print(f"  Similarity (orig vs adv): {verification_results['similarity_orig_adv']:.4f}")
        print(f"  Is same person: {verification_results['is_same_person']}")
        print(f"  Attack successful: {verification_results['attack_success']}")
        if args.targeted and 'similarity_adv_target' in verification_results:
            print(f"  Similarity (adv vs target): {verification_results['similarity_adv_target']:.4f}")
            print(f"  Matches target: {verification_results['matches_target']}")
        print(f"  L2 distance: {perturbation_metrics['l2_distance']:.6f}")
        print(f"  L-inf distance: {perturbation_metrics['linf_distance']:.6f}")
        print(f"  MAE: {perturbation_metrics['mae']:.6f}")
        if args.save_images:
            perturbation = adv_img - original_img
            title_info = f"{'Targeted' if args.targeted else 'Untargeted'} - Success: {verification_results['attack_success']}"
            save_path = os.path.join(args.results_dir, f"comparison_{i+1}.png")
            save_comparison_image(original_img, adv_img, perturbation, save_path, title_info)
            print(f"  Comparison image saved: {save_path}")
    save_overall_results(results, args)
    print(f"\nC&W attack completed! Results saved to {args.results_dir}")
def save_overall_results(results, args):
    Save overall attack results.
    Args:
        results: List of attack results
        args: Command line arguments
    if args.targeted:
        successful = sum(1 for r in results if r['verification'].get('matches_target', False))
    else:
        successful = sum(1 for r in results if not r['verification']['is_same_person'])
    success_rate = successful / len(results) if results else 0
    avg_l2 = sum(r['perturbation']['l2_distance'] for r in results) / len(results) if results else 0
    avg_linf = sum(r['perturbation']['linf_distance'] for r in results) / len(results) if results else 0
    avg_mae = sum(r['perturbation']['mae'] for r in results) / len(results) if results else 0
    with open(os.path.join(args.results_dir, "summary.txt"), 'w') as f:
        f.write(f"Attack: C&W\n")
        f.write(f"Constant c: {args.c}\n")
        f.write(f"Confidence: {args.confidence}\n")
        f.write(f"Learning rate: {args.lr}\n")
        f.write(f"Binary search steps: {args.binary_search_steps}\n")
        f.write(f"Max iterations: {args.max_iterations}\n")
        f.write(f"Targeted: {args.targeted}\n")
        f.write(f"Number of examples: {len(results)}\n")
        if args.targeted:
            fooled_original = sum(1 for r in results if not r['verification']['is_same_person'])
            f.write(f"No longer matches original: {fooled_original / len(results):.2f} ({fooled_original}/{len(results)})\n")
            f.write(f"Successfully matches target: {success_rate:.2f} ({successful}/{len(results)})\n\n")
        else:
            f.write(f"Success rate: {success_rate:.2f} ({successful}/{len(results)})\n\n")
        f.write("Average perturbation metrics:\n")
        f.write(f"  L2 distance: {avg_l2:.6f}\n")
        f.write(f"  L-infinity distance: {avg_linf:.6f}\n")
        f.write(f"  MAE: {avg_mae:.6f}\n")
    with open(os.path.join(args.results_dir, "detailed_results.json"), 'w') as f:
        json.dump(results, f, indent=2)
    plt.figure(figsize=(10, 6))
    sorted_results = sorted(results, key=lambda r: r['perturbation']['l2_distance'])
    if args.targeted:
        cum_success = [sum(1 for r in sorted_results[:i+1] if r['verification'].get('matches_target', False)) / (i+1)
                      for i in range(len(sorted_results))]
    else:
        cum_success = [sum(1 for r in sorted_results[:i+1] if not r['verification']['is_same_person']) / (i+1)
                      for i in range(len(sorted_results))]
    l2_distances = [r['perturbation']['l2_distance'] for r in sorted_results]
    plt.plot(l2_distances, cum_success, 'ro-')
    plt.xlabel('L2 Perturbation Distance')
    plt.ylabel('Attack Success Rate')
    plt.title('C&W Attack Success Rate vs. Perturbation Size')
    plt.grid(True)
    plt.savefig(os.path.join(args.results_dir, "success_vs_perturbation.png"))
    plt.close()
    print(f"Overall results saved to {args.results_dir}/summary.txt")
    print(f"Detailed results saved to {args.results_dir}/detailed_results.json")
    if args.targeted:
        print(f"Successfully matches target: {success_rate:.2f} ({successful}/{len(results)})")
    else:
        print(f"Success rate: {success_rate:.2f} ({successful}/{len(results)})")
if __name__ == '__main__':
    args = parse_args()
    generate_adversarial_examples(args)
