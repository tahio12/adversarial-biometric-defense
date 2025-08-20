#!/usr/bin/env python3

import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import random
from tqdm import tqdm
from src.neural_network_models.face import FaceNetModel
from src.dataset_loaders.face_dataset import get_lfw_dataloader
from src.attacks import PGD
from src.utils import set_seed, create_directory
def parse_args():
    parser = argparse.ArgumentParser(description='Generate face recognition adversarial examples with PGD')
    parser.add_argument('--data_dir', type=str, default='data/face/LFW',
                        help='Path to LFW dataset directory')
    parser.add_argument('--processed_dir', type=str, default='data/face/LFW/processed',
                        help='Path to preprocessed LFW images')
    parser.add_argument('--model_path', type=str, default='models/face/facenet_final.pt',
                        help='Path to trained model checkpoint')
    parser.add_argument('--pretrained', type=str, default='vggface2',
                        choices=['vggface2', 'casia-webface'],
                        help='Pretrained model to use as base')
    parser.add_argument('--eps', type=float, default=0.03,
                        help='Epsilon for PGD attack (maximum perturbation size)')
    parser.add_argument('--alpha', type=float, default=0.01,
                        help='Step size for PGD attack')
    parser.add_argument('--num_iter', type=int, default=10,
                        help='Number of iterations for PGD attack')
    parser.add_argument('--targeted', action='store_true',
                        help='Whether to perform targeted attacks')
    parser.add_argument('--num_examples', type=int, default=10,
                        help='Number of adversarial examples to generate')
    parser.add_argument('--random_start', action='store_true', default=True,
                        help='Whether to start with random noise')
    parser.add_argument('--results_dir', type=str, default='results/face/adversarial_pgd',
                        help='Directory to save adversarial examples and results')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='',
                        help='Device to use (empty for auto-detection)')
    args = parser.parse_args()
    if not args.device:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return args
def generate_adversarial_examples(args):
    Generate adversarial examples using PGD.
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
    model.load_model(args.model_path)
    model.eval()
    print(f"Initializing PGD attack with epsilon={args.eps}, alpha={args.alpha}, iterations={args.num_iter}")
    pgd = PGD(
        model=model,
        eps=args.eps,
        alpha=args.alpha,
        num_iter=args.num_iter,
        random_start=args.random_start,
        clip_min=-1.0,
        clip_max=1.0,
        targeted=args.targeted,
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
        if args.targeted:
            different_identities = [j for j in range(len(dataset))
                                    if dataset[j]['class_idx'] != class_idx]
            if different_identities:
                target_idx = random.choice(different_identities)
                target_sample = dataset[target_idx]
                target_img = target_sample['image'].unsqueeze(0).to(device)
                target_identity = target_sample['identity']
                print(f"Target identity: {target_identity}")
        if args.targeted and target_img is not None:
            adv_img = pgd.generate(original_img, target_embedding=model.extract_embedding(target_img))
        else:
            adv_img = pgd.generate(original_img)
        verification_results = pgd.verify_attack_success(
            original_img=original_img,
            adv_img=adv_img,
            target_img=target_img if args.targeted else None,
            threshold=0.7
        )
        perturbation_metrics = pgd.compute_perturbation_metrics(
            original_img=original_img,
            adv_img=adv_img
        )
        result = {
            'index': idx,
            'identity': identity,
            'verification': verification_results,
            'perturbation': perturbation_metrics
        }
        if args.targeted and target_img is not None:
            result['target_index'] = target_idx
            result['target_identity'] = target_identity
        results.append(result)
        save_and_visualize(
            original_img=original_img,
            adv_img=adv_img,
            target_img=target_img if args.targeted else None,
            result=result,
            args=args,
            example_num=i+1
        )
    save_overall_results(results, args)
def save_and_visualize(original_img, adv_img, target_img, result, args, example_num):
    Save and visualize adversarial examples.
    Args:
        original_img: Original image
        adv_img: Adversarial image
        target_img: Target image (for targeted attacks)
        result: Attack result dictionary
        args: Command line arguments
        example_num: Example number
    example_dir = os.path.join(args.results_dir, f"example_{example_num}")
    create_directory(example_dir)
    def tensor_to_img(tensor):
        img_np = tensor.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
        img_np = (img_np + 1) / 2
        return np.clip(img_np, 0, 1)
    original_np = tensor_to_img(original_img)
    adv_np = tensor_to_img(adv_img)
    perturbation_np = np.abs(adv_np - original_np)
    plt.figure(figsize=(15, 5))
    plt.subplot(131)
    plt.imshow(original_np)
    plt.title(f"Original\nIdentity: {result['identity']}")
    plt.axis('off')
    plt.subplot(132)
    plt.imshow(adv_np)
    if args.targeted:
        if 'target_identity' in result:
            plt.title(f"Adversarial\nTarget: {result['target_identity']}")
        else:
            plt.title("Adversarial")
    else:
        plt.title(f"Adversarial (PGD)\nEpsilon: {args.eps}")
    plt.axis('off')
    plt.subplot(133)
    plt.imshow(perturbation_np * 5)
    plt.title(f"Perturbation (x5)\nL2: {result['perturbation']['l2_distance']:.4f}\nL∞: {result['perturbation']['linf_distance']:.4f}")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(example_dir, "visualization.png"))
    plt.close()
    plt.imsave(os.path.join(example_dir, "original.png"), original_np)
    plt.imsave(os.path.join(example_dir, "adversarial.png"), adv_np)
    plt.imsave(os.path.join(example_dir, "perturbation.png"), perturbation_np)
    plt.imsave(os.path.join(example_dir, "perturbation_magnified.png"), np.clip(perturbation_np * 10, 0, 1))
    with open(os.path.join(example_dir, "results.txt"), 'w') as f:
        f.write(f"Original Identity: {result['identity']}\n\n")
        if args.targeted and 'target_identity' in result:
            f.write(f"Target Identity: {result['target_identity']}\n\n")
        f.write("Verification Results:\n")
        for k, v in result['verification'].items():
            f.write(f"  {k}: {v}\n")
        f.write("\nPerturbation Metrics:\n")
        for k, v in result['perturbation'].items():
            f.write(f"  {k}: {v}\n")
        f.write("\nAttack Parameters:\n")
        f.write(f"  Attack: PGD\n")
        f.write(f"  Epsilon: {args.eps}\n")
        f.write(f"  Step Size (Alpha): {args.alpha}\n")
        f.write(f"  Iterations: {args.num_iter}\n")
        f.write(f"  Random Start: {args.random_start}\n")
        f.write(f"  Targeted: {args.targeted}\n")
    print(f"Results saved to {example_dir}")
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
        f.write(f"Attack: PGD\n")
        f.write(f"Epsilon: {args.eps}\n")
        f.write(f"Step Size (Alpha): {args.alpha}\n")
        f.write(f"Iterations: {args.num_iter}\n")
        f.write(f"Random Start: {args.random_start}\n")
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
    plt.figure(figsize=(10, 6))
    sorted_results = sorted(results, key=lambda r: r['perturbation']['l2_distance'])
    if args.targeted:
        cum_success = [sum(1 for r in sorted_results[:i+1] if r['verification'].get('matches_target', False)) / (i+1)
                    for i in range(len(sorted_results))]
    else:
        cum_success = [sum(1 for r in sorted_results[:i+1] if not r['verification']['is_same_person']) / (i+1)
                    for i in range(len(sorted_results))]
    l2_distances = [r['perturbation']['l2_distance'] for r in sorted_results]
    plt.plot(l2_distances, cum_success, 'bo-')
    plt.xlabel('L2 Perturbation Distance')
    plt.ylabel('Attack Success Rate')
    plt.title('Attack Success Rate vs. Perturbation Size')
    plt.grid(True)
    plt.savefig(os.path.join(args.results_dir, "success_vs_perturbation.png"))
    plt.close()
    print(f"Overall results saved to {args.results_dir}/summary.txt")
    if args.targeted:
        print(f"Successfully matches target: {success_rate:.2f} ({successful}/{len(results)})")
    else:
        print(f"Success rate: {success_rate:.2f} ({successful}/{len(results)})")
if __name__ == "__main__":
    args = parse_args()
    generate_adversarial_examples(args)
