#!/usr/bin/env python3

import os
import argparse
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt
import time
from src.neural_network_models.face import FaceNetModel, FaceVerifier
from src.dataset_loaders.face_dataset_loader import get_lfw_dataloader
from src.helper_utilities.visualization_and_metrics import set_seed, create_directory
def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate face recognition model')
    parser.add_argument('--data_dir', type=str, default='data/face/LFW',
                        help='Path to LFW dataset directory')
    parser.add_argument('--processed_dir', type=str, default='data/face/LFW/processed',
                        help='Path to preprocessed LFW images')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--embedding_size', type=int, default=512,
                        help='Size of face embedding')
    parser.add_argument('--pretrained', type=str, default='vggface2',
                        choices=['vggface2', 'casia-webface'],
                        help='Pretrained model used as base')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--num_pairs', type=int, default=2000,
                        help='Number of pairs for verification evaluation')
    parser.add_argument('--threshold', type=float, default=0.7,
                        help='Similarity threshold for verification')
    parser.add_argument('--results_dir', type=str, default='results/face',
                        help='Directory to save evaluation results')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of workers for data loading')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='',
                        help='Device to use (empty for auto-detection)')
    args = parser.parse_args()
    if not args.device:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return args
def evaluate_verification(model, dataset, num_pairs, threshold, device):
    Evaluate the model on face verification task.
    Args:
        model: FaceNet model
        dataset: LFW dataset
        num_pairs: Number of pairs to evaluate
        threshold: Similarity threshold for verification
        device: Device to use
    Returns:
        Dictionary of evaluation metrics
    print(f"Evaluating verification performance on {num_pairs} pairs...")
    verifier = FaceVerifier(model=model, threshold=threshold, device=device)
    pairs = dataset.get_pairs(num_pairs=num_pairs)
    predictions = []
    labels = []
    similarities = []
    correct = 0
    total = 0
    for idx1, idx2, is_same in tqdm(pairs, desc="Evaluating pairs"):
        img1 = dataset[idx1]['image'].unsqueeze(0).to(device)
        img2 = dataset[idx2]['image'].unsqueeze(0).to(device)
        embedding1 = model.extract_embedding(img1)
        embedding2 = model.extract_embedding(img2)
        similarity = model.compute_similarity(embedding1, embedding2).item()
        pred_same = similarity > threshold
        if pred_same == bool(is_same):
            correct += 1
        total += 1
        predictions.append(pred_same)
        labels.append(is_same)
        similarities.append(similarity)
    accuracy = correct / total if total > 0 else 0
    fpr, tpr, thresholds = roc_curve(labels, similarities)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(labels, similarities)
    ap = average_precision_score(labels, similarities)
    best_accuracy = 0
    best_threshold = threshold
    threshold_results = []
    for t in np.linspace(0.1, 0.9, 9):
        correct_t = sum([(s > t) == bool(l) for s, l in zip(similarities, labels)])
        acc_t = correct_t / len(labels) if len(labels) > 0 else 0
        threshold_results.append((t, acc_t))
        if acc_t > best_accuracy:
            best_accuracy = acc_t
            best_threshold = t
    tpr_at_fpr = {}
    for target_fpr in [0.01, 0.001, 0.0001]:
        idx = np.argmax(fpr <= target_fpr) - 1
        if idx >= 0:
            tpr_at_fpr[target_fpr] = tpr[idx]
        else:
            tpr_at_fpr[target_fpr] = 0.0
    return {
        'accuracy': accuracy,
        'correct': correct,
        'total': total,
        'roc_auc': roc_auc,
        'fpr': fpr,
        'tpr': tpr,
        'thresholds': thresholds,
        'precision': precision,
        'recall': recall,
        'average_precision': ap,
        'threshold_results': threshold_results,
        'best_threshold': best_threshold,
        'best_accuracy': best_accuracy,
        'tpr_at_fpr': tpr_at_fpr
    }
def evaluate_model(args):
    Evaluate the face recognition model.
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
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        face_detection=False,
        mtcnn_device=args.device
    )
    print(f"Dataset loaded: {len(dataset)} images, {len(dataset.identity_to_idx)} identities")
    print(f"Loading model from {args.model_path}")
    model = FaceNetModel(
        pretrained=args.pretrained,
        embedding_size=args.embedding_size,
        device=args.device
    )
    model.load_model(args.model_path)
    model.eval()
    start_time = time.time()
    verification_results = evaluate_verification(
        model=model,
        dataset=dataset,
        num_pairs=args.num_pairs,
        threshold=args.threshold,
        device=args.device
    )
    end_time = time.time()
    evaluation_time = end_time - start_time
    print(f"Evaluation completed in {evaluation_time:.2f} seconds")
    print("\n=== Verification Results ===")
    print(f"Accuracy: {verification_results['accuracy']:.4f}")
    print(f"ROC AUC: {verification_results['roc_auc']:.4f}")
    print(f"Average Precision: {verification_results['average_precision']:.4f}")
    print(f"Best Threshold: {verification_results['best_threshold']:.4f}")
    print(f"Best Accuracy: {verification_results['best_accuracy']:.4f}")
    print("\nTPR at different FPR levels:")
    for fpr, tpr in verification_results['tpr_at_fpr'].items():
        print(f"  FPR={fpr:.6f}: TPR={tpr:.4f}")
    plt.figure(figsize=(10, 8))
    plt.subplot(2, 1, 1)
    plt.plot(verification_results['fpr'], verification_results['tpr'], 'b', label=f"AUC = {verification_results['roc_auc']:.4f}")
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.subplot(2, 1, 2)
    plt.plot(verification_results['recall'], verification_results['precision'], 'g', label=f"AP = {verification_results['average_precision']:.4f}")
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True)
    plt.tight_layout()
    plot_path = os.path.join(args.results_dir, "verification_curves.png")
    plt.savefig(plot_path)
    print(f"Verification curves saved to {plot_path}")
    plt.figure(figsize=(8, 6))
    thresholds, accuracies = zip(*verification_results['threshold_results'])
    plt.plot(thresholds, accuracies, 'bo-')
    plt.axvline(x=verification_results['best_threshold'], color='r', linestyle='--',
                label=f"Best Threshold = {verification_results['best_threshold']:.4f}")
    plt.xlabel('Threshold')
    plt.ylabel('Accuracy')
    plt.title('Accuracy at Different Thresholds')
    plt.legend()
    plt.grid(True)
    threshold_plot_path = os.path.join(args.results_dir, "threshold_accuracy.png")
    plt.savefig(threshold_plot_path)
    print(f"Threshold accuracy plot saved to {threshold_plot_path}")
if __name__ == "__main__":
    args = parse_args()
    evaluate_model(args)
