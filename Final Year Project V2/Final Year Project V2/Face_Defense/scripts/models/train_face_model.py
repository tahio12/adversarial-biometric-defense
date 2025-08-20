#!/usr/bin/env python3
"""Face recognition model training script with identity-level splits."""

import os
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / "src"))
import argparse
import json
import time
from datetime import datetime
from collections import defaultdict
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, random_split, Subset
from tqdm import tqdm
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from src.neural_network_models.face import FaceNetModel, FaceVerifier
from src.dataset_loaders.face_dataset_loader import get_lfw_dataloader, get_casia_dataloader
from src.advbiom_framework.dataset_loaders.advbiom_dataset_loader import get_advbiom_casia_dataloader, get_advbiom_lfw_dataloader
from src.advbiom_framework.generator.advbiom_unet_generator import AdvBiomGenerator, AdvBiomTrainer, create_advbiom_models
from src.helper_utilities.visualization_and_metrics import set_seed, create_directory, compute_psnr
class CenterLoss(nn.Module):
    def __init__(self, num_classes: int, feat_dim: int, device="cpu"):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim, device=device))
    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        batch_size, feat_dim = x.shape
        centers_batch = self.centers.index_select(0, labels)
        distances = (x - centers_batch).pow(2).sum(dim=1)
        return distances.mean()
class TripletLoss(nn.Module):
    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = margin
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        d_pos = (anchor - positive).pow(2).sum(1)
        d_neg = (anchor - negative).pow(2).sum(1)
        return torch.relu(d_pos - d_neg + self.margin).mean()
def get_embeddings(model: nn.Module, images: torch.Tensor, device: torch.device) -> torch.Tensor:
    images = images.to(device)
    return model(images)
def create_random_triplets(batch, num_classes):
    images, labels = batch["image"], batch["class_idx"]
    triplets = []
    for i, lbl in enumerate(labels):
        pos = np.where((labels == lbl) & (np.arange(len(labels)) != i))[0]
        neg = np.where(labels != lbl)[0]
        if len(pos) and len(neg):
            triplets.append((i, np.random.choice(pos), np.random.choice(neg)))
    if not triplets:
        return (None,) * 4
    triplets = torch.as_tensor(triplets)
    return tuple(images[triplets[:, k]] for k in range(3)) + (labels[triplets[:, 0]],)
def create_semi_hard_triplets(model, batch, device, margin=0.2, mining_strategy="semi-hard"):
    images, labels = batch["image"], batch["class_idx"]
    training_flag = model.training
    model.eval()
    with torch.no_grad():
        embeddings = get_embeddings(model, images, device)
    if training_flag:
        model.train()
    triplets = []
    for i, lbl in enumerate(labels):
        pos_idx = torch.where((labels == lbl) & (torch.arange(len(labels)) != i))[0]
        neg_idx = torch.where(labels != lbl)[0]
        if not len(pos_idx) or not len(neg_idx):
            continue
        pos = np.random.choice(pos_idx)
        pos_dist = torch.sum((embeddings[i] - embeddings[pos]) ** 2).item()
        neg_dists = ((embeddings[i] - embeddings[neg_idx]).pow(2).sum(1)).cpu().numpy()
        neg_sorted = neg_idx[neg_dists.argsort()]
        if mining_strategy == "hard":
            neg = neg_sorted[0]
        else:
            semi = [n for n, d in zip(neg_sorted, neg_dists[neg_dists.argsort()]) if pos_dist < d < pos_dist + margin]
            neg = semi[0] if semi else neg_sorted[0]
        triplets.append((i, pos, neg))
    if not triplets:
        return (None,) * 4
    triplets = torch.as_tensor(triplets)
    return tuple(images[triplets[:, k]] for k in range(3)) + (labels[triplets[:, 0]],)
def evaluate_at_thresholds(model, dataset, num_pairs: int, device):
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    model.eval()
    if hasattr(dataset, 'get_pairs'):
        pairs = dataset.get_pairs(num_pairs=num_pairs)
        eval_dataset = dataset
    else:
        underlying_dataset = dataset.dataset
        subset_indices = dataset.indices
        pairs = []
        identities_in_subset = {}
        for subset_idx, original_idx in enumerate(subset_indices):
            identity = underlying_dataset.identities[original_idx]
            if identity not in identities_in_subset:
                identities_in_subset[identity] = []
            identities_in_subset[identity].append(subset_idx)
        import random
        random.seed(42)
        same_pairs = 0
        max_same_pairs = min(num_pairs // 2, 1000)
        attempts = 0
        while same_pairs < max_same_pairs and attempts < max_same_pairs * 10:
            attempts += 1
            identities_with_multiple = [id for id, indices in identities_in_subset.items() if len(indices) >= 2]
            if not identities_with_multiple:
                break
            identity = random.choice(identities_with_multiple)
            indices = identities_in_subset[identity]
            if len(indices) >= 2:
                idx1, idx2 = random.sample(indices, 2)
                pairs.append((idx1, idx2, 1))
                same_pairs += 1
        diff_pairs = 0
        max_diff_pairs = min(num_pairs // 2, 1000)
        identities_list = list(identities_in_subset.keys())
        attempts = 0
        while diff_pairs < max_diff_pairs and len(identities_list) >= 2 and attempts < max_diff_pairs * 10:
            attempts += 1
            identity1, identity2 = random.sample(identities_list, 2)
            idx1 = random.choice(identities_in_subset[identity1])
            idx2 = random.choice(identities_in_subset[identity2])
            pairs.append((idx1, idx2, 0))
            diff_pairs += 1
        eval_dataset = dataset
    with torch.no_grad():
        similarities, gt_same = [], []
        for idx1, idx2, is_same in pairs:
            e1 = model.extract_embedding(eval_dataset[idx1]["image"].unsqueeze(0).to(device))
            e2 = model.extract_embedding(eval_dataset[idx2]["image"].unsqueeze(0).to(device))
            similarities.append(model.compute_similarity(e1, e2).item())
            gt_same.append(bool(is_same))
    results = {}
    for thr in thresholds:
        preds = [s > thr for s in similarities]
        correct = sum(p == g for p, g in zip(preds, gt_same))
        results[thr] = {"accuracy": correct / len(gt_same), "correct": correct, "total": len(gt_same)}
    return results
class TransformSubset(Subset):
    """A Subset that can apply custom transforms to the underlying dataset."""
    def __init__(self, dataset, indices, transform=None):
        super().__init__(dataset, indices)
        self.custom_transform = transform
    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        if self.custom_transform is not None:
            original_transform = self.dataset.transform
            self.dataset.transform = self.custom_transform
            original_idx = self.indices[idx]
            item = self.dataset[original_idx]
            self.dataset.transform = original_transform
        return item
def create_identity_split(dataset, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """Split dataset by identities into train/val/test sets to prevent data leakage.
    
    Args:
        dataset: The full dataset (CASIAWebFaceDataset or LFWDataset)
        train_ratio: Proportion of identities for training (0.7 = 70%)
        val_ratio: Proportion of identities for validation (0.15 = 15%)
        test_ratio: Proportion of identities for testing (0.15 = 15%)
        seed: Random seed for reproducible splits
        
    Returns:
        train_dataset, val_dataset, test_dataset (as Subset objects)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    identity_to_indices = defaultdict(list)
    for idx, identity in enumerate(dataset.identities):
        identity_to_indices[identity].append(idx)
    random.seed(seed)
    all_identities = list(identity_to_indices.keys())
    random.shuffle(all_identities)
    n_total = len(all_identities)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    train_identities = all_identities[:n_train]
    val_identities = all_identities[n_train:n_train + n_val]
    test_identities = all_identities[n_train + n_val:]
    train_indices = []
    val_indices = []
    test_indices = []
    for identity in train_identities:
        train_indices.extend(identity_to_indices[identity])
    for identity in val_identities:
        val_indices.extend(identity_to_indices[identity])
    for identity in test_identities:
        test_indices.extend(identity_to_indices[identity])
    total_identities = len(identity_to_indices)
    total_images = len(dataset)
    print(f"✅ Identity-level split completed:")
    print(f"   📊 Total identities: {total_identities}")
    print(f"   📊 Total images: {total_images}")
    print(f"")
    print(f"   🏋️ Training:")
    print(f"      - Identities: {len(train_identities)} ({len(train_identities)/total_identities:.1%})")
    print(f"      - Images: {len(train_indices)} ({len(train_indices)/total_images:.1%})")
    print(f"")
    print(f"   🔍 Validation:")
    print(f"      - Identities: {len(val_identities)} ({len(val_identities)/total_identities:.1%})")
    print(f"      - Images: {len(val_indices)} ({len(val_indices)/total_images:.1%})")
    print(f"")
    print(f"   🧪 Test:")
    print(f"      - Identities: {len(test_identities)} ({len(test_identities)/total_identities:.1%})")
    print(f"      - Images: {len(test_indices)} ({len(test_indices)/total_images:.1%})")
    print(f"")
    print(f"   ✅ No identity overlap between any sets!")
    train_set = set(train_identities)
    val_set = set(val_identities)
    test_set = set(test_identities)
    train_val_overlap = train_set.intersection(val_set)
    train_test_overlap = train_set.intersection(test_set)
    val_test_overlap = val_set.intersection(test_set)
    if train_val_overlap or train_test_overlap or val_test_overlap:
        print(f"❌ ERROR: Found identity overlaps!")
        if train_val_overlap:
            print(f"   Train-Val overlap: {len(train_val_overlap)} identities")
        if train_test_overlap:
            print(f"   Train-Test overlap: {len(train_test_overlap)} identities")
        if val_test_overlap:
            print(f"   Val-Test overlap: {len(val_test_overlap)} identities")
        raise ValueError("Identity overlap detected!")
    train_dataset = TransformSubset(dataset, train_indices)
    val_dataset = TransformSubset(dataset, val_indices)
    test_dataset = TransformSubset(dataset, test_indices)
    return train_dataset, val_dataset, test_dataset
def parse_args():
    p = argparse.ArgumentParser("Train FaceNet")
    p.add_argument("--dataset", choices=["lfw", "casia"], default="casia", help="Dataset to use for training")
    p.add_argument("--data_dir", default="data/face/CASIA-WebFace/casia dataset")
    p.add_argument("--processed_dir", default=None, help="Directory containing preprocessed images (None to use raw)")
    p.add_argument("--pretrained", choices=["vggface2", "casia-webface"], default="casia-webface")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--margin", type=float, default=0.2)
    p.add_argument("--embedding_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--center_loss_weight", type=float, default=0.01)
    p.add_argument("--center_lr", type=float, default=0.5)
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--save_dir", default="models/face")
    p.add_argument("--num_pairs", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="")
    p.add_argument("--mining_strategy", choices=["random", "hard", "semi-hard"], default="semi-hard")
    p.add_argument("--use_identity_split", action="store_true", help="Use identity-level split to prevent data leakage")
    p.add_argument("--train_ratio", type=float, default=0.7, help="Proportion of identities for training")
    p.add_argument("--val_ratio", type=float, default=0.15, help="Proportion of identities for validation")
    p.add_argument("--test_ratio", type=float, default=0.15, help="Proportion of identities for testing")
    p.add_argument("--train_advbiom", action="store_true", help="Train AdvBiom generator instead of face recognition model")
    p.add_argument("--advbiom_preprocessed_dir", default=None, help="Directory containing AdvBiom preprocessed images")
    p.add_argument("--attack_type", choices=["obfuscation", "impersonation"], default="obfuscation", help="Type of adversarial attack")
    p.add_argument("--epsilon", type=float, default=3.0, help="Perturbation magnitude (3.0 for obfuscation, 8.0 for impersonation)")
    p.add_argument("--lambda_identity", type=float, default=10.0, help="Identity loss weight (λi)")
    p.add_argument("--lambda_perceptual", type=float, default=1.0, help="Perceptual loss weight (λp)")
    p.add_argument("--advbiom_steps", type=int, default=200000, help="Number of training steps for AdvBiom")
    p.add_argument("--advbiom_lr", type=float, default=0.0001, help="Learning rate for AdvBiom (0.0001 as per paper)")
    p.add_argument("--beta1", type=float, default=0.5, help="Adam beta1 parameter (0.5 as per paper)")
    p.add_argument("--beta2", type=float, default=0.9, help="Adam beta2 parameter (0.9 as per paper)")
    return p.parse_args()
def train_model(args):
    set_seed(args.seed)
    create_directory(args.save_dir)
    if not args.device:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(0.1, 0.1, 0.1),
        transforms.RandomRotation(5),
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    if args.dataset == "casia":
        dl, ds_full = get_casia_dataloader(
            root_dir=args.data_dir,
            processed_dir=args.processed_dir,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            face_detection=False,
            mtcnn_device=device,
        )
    else:
        dl, ds_full = get_lfw_dataloader(
            root_dir=args.data_dir,
            processed_dir=args.processed_dir,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            face_detection=False,
            mtcnn_device=device,
        )
    print(f"Loaded {len(ds_full)} images / {len(ds_full.identity_to_idx)} identities")
    if args.use_identity_split:
        print(f"🔧 Using identity-level split to prevent data leakage")
        train_ds, val_ds, test_ds = create_identity_split(
            ds_full,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed
        )
        ds_full.transform = val_tf
        train_ds.custom_transform = train_tf
        val_ds.custom_transform = val_tf
        test_ds.custom_transform = val_tf
    else:
        print(f"⚠️ Using random image split (may have data leakage)")
        train_size = int(0.8 * len(ds_full))
        val_size = len(ds_full) - train_size
        train_ds, val_ds = random_split(ds_full, [train_size, val_size])
        test_ds = None
        train_ds.dataset.transform = train_tf
        val_ds.dataset.transform = val_tf
    if args.use_identity_split:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
        if test_ds is not None:
            test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
        else:
            test_loader = None
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
        test_loader = None
    model = FaceNetModel(pretrained=args.pretrained, embedding_size=args.embedding_size, device=device)
    triplet_criterion = TripletLoss(args.margin)
    center_criterion = CenterLoss(len(ds_full.identity_to_idx), args.embedding_size, device)
    optim_backbone = optim.Adam(model.parameters(), lr=args.lr)
    optim_center = optim.SGD(center_criterion.parameters(), lr=args.center_lr)
    scheduler = StepLR(optim_backbone, step_size=5, gamma=0.3)
    train_losses, val_losses, accuracies, eval_epochs = [], [], [], []
    best_acc, best_thr = 0.0, 0.5
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        with tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}") as bar:
            for batch in bar:
                if args.mining_strategy == "random":
                    anc, pos, neg, lbl = create_random_triplets(batch, len(ds_full.identity_to_idx))
                else:
                    anc, pos, neg, lbl = create_semi_hard_triplets(model, batch, device, args.margin, args.mining_strategy)
                if anc is None:
                    continue
                anc, pos, neg, lbl = (x.to(device) for x in (anc, pos, neg, lbl))
                emb_a, emb_p, emb_n = model(anc), model(pos), model(neg)
                loss_tri = triplet_criterion(emb_a, emb_p, emb_n)
                loss_ctr = center_criterion(emb_a, lbl)
                loss = loss_tri + args.center_loss_weight * loss_ctr
                optim_backbone.zero_grad(); optim_center.zero_grad()
                loss.backward()
                for p in center_criterion.parameters():
                    if p.grad is not None:
                        p.grad.data *= 1.0 / args.center_loss_weight
                optim_backbone.step(); optim_center.step()
                running += loss.item()
                bar.set_postfix(loss=f"{loss.item():.4f}")
        scheduler.step()
        train_losses.append(running / len(train_loader))
        print(f"Epoch {epoch} train loss: {train_losses[-1]:.4f}")
        if epoch % args.eval_every == 0:
            model.eval(); val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    if args.mining_strategy == "random":
                        anc, pos, neg, lbl = create_random_triplets(batch, len(ds_full.identity_to_idx))
                    else:
                        anc, pos, neg, lbl = create_semi_hard_triplets(model, batch, device, args.margin, args.mining_strategy)
                    if anc is None:
                        continue
                    anc, pos, neg, lbl = (x.to(device) for x in (anc, pos, neg, lbl))
                    loss_tri = triplet_criterion(model(anc), model(pos), model(neg))
                    loss_ctr = center_criterion(model(anc), lbl)
                    val_loss += (loss_tri + args.center_loss_weight * loss_ctr).item()
            val_losses.append(val_loss / len(val_loader))
            print(f"  val loss: {val_losses[-1]:.4f}")
            print("  evaluating verification…", end=" ")
            if args.use_identity_split:
                val_dataset = val_ds
            else:
                val_dataset = val_ds.dataset
            metrics = evaluate_at_thresholds(model, val_dataset, args.num_pairs, device)
            ep_thr = max(metrics, key=lambda t: metrics[t]["accuracy"])
            ep_acc = metrics[ep_thr]["accuracy"]
            accuracies.append(ep_acc)
            eval_epochs.append(epoch)
            print(f"acc={ep_acc:.4f} @ thr={ep_thr:.2f}")
            ckpt = os.path.join(args.save_dir, f"facenet_epoch_{epoch}.pt")
            model.save_model(ckpt)
            if ep_acc > best_acc:
                best_acc, best_thr = ep_acc, ep_thr
                model.save_model(os.path.join(args.save_dir, "facenet_best.pt"))
                print("  ↑ new best saved")
    secs = time.time() - t0
    print(f"Finished in {secs/60:.1f} min – best acc {best_acc:.4f} @ {best_thr:.2f}")
    if args.use_identity_split and test_ds is not None:
        print(f"\n🧪 Final Test Set Evaluation (unseen identities):")
        print(f"   Loading best model for final evaluation...")
        best_model_path = os.path.join(args.save_dir, "facenet_best.pt")
        if os.path.exists(best_model_path):
            model.load_model(best_model_path)
        test_metrics = evaluate_at_thresholds(model, test_ds, args.num_pairs, device)
        test_thr = max(test_metrics, key=lambda t: test_metrics[t]["accuracy"])
        test_acc = test_metrics[test_thr]["accuracy"]
        print(f"   🎯 Test accuracy: {test_acc:.4f} @ threshold={test_thr:.2f}")
        print(f"   📊 This is the TRUE generalization performance!")
        print(f"   💡 Use this accuracy for adversarial attack research!")
        test_results = {
            "test_accuracy": test_acc,
            "test_threshold": test_thr,
            "test_metrics": test_metrics,
            "validation_accuracy": best_acc,
            "validation_threshold": best_thr
        }
        with open(os.path.join(args.save_dir, "test_results.json"), "w") as f:
            json.dump(test_results, f, indent=2)
        print(f"   📁 Test results saved to: {os.path.join(args.save_dir, 'test_results.json')}")
    model.save_model(os.path.join(args.save_dir, "facenet_final.pt"))
    meta = {"args": vars(args), "git": os.popen("git rev-parse --short HEAD").read().strip(), "date": str(datetime.now())}
    with open(os.path.join(args.save_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(range(1, len(train_losses) + 1), train_losses, label="train")
    ax[0].plot(eval_epochs, val_losses, label="val")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].grid(True)
    ax[1].plot(eval_epochs, accuracies, label="val acc")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].legend(); ax[1].grid(True)
    plt.tight_layout()
    fig.savefig(os.path.join(args.save_dir, "training_curves.png"))
def train_advbiom(args):
    set_seed(args.seed)
    create_directory(args.save_dir)
    if not args.device:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")
    print("=" * 60)
    print("🚀 AdvBiom Generator Training")
    print("=" * 60)
    print(f"Attack type: {args.attack_type}")
    print(f"Epsilon (ε): {args.epsilon}")
    print(f"Identity loss weight (λi): {args.lambda_identity}")
    print(f"Perceptual loss weight (λp): {args.lambda_perceptual}")
    print(f"Training steps: {args.advbiom_steps:,}")
    print(f"Learning rate: {args.advbiom_lr}")
    print(f"Adam parameters: β1={args.beta1}, β2={args.beta2}")
    print(f"Batch size: {args.batch_size}")
    print("=" * 60)
    if args.dataset == "casia":
        casia_root = args.data_dir
        if args.advbiom_preprocessed_dir:
            casia_preprocessed = args.advbiom_preprocessed_dir
        else:
            casia_preprocessed = "data/face/CASIA-WebFace-AdvBiom"
        dataloader, dataset = get_advbiom_casia_dataloader(
            root_dir=casia_root,
            preprocessed_dir=casia_preprocessed,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            use_preprocessed=True,
            device='cpu'
        )
    else:
        lfw_root = args.data_dir
        if args.advbiom_preprocessed_dir:
            lfw_preprocessed = args.advbiom_preprocessed_dir
        else:
            lfw_preprocessed = "data/face/LFW-AdvBiom"
        dataloader, dataset = get_advbiom_lfw_dataloader(
            root_dir=lfw_root,
            preprocessed_dir=lfw_preprocessed,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            use_preprocessed=True,
            device='cpu'
        )
    print(f"Loaded AdvBiom dataset: {len(dataset)} images")
    generator, face_model = create_advbiom_models(epsilon=args.epsilon, device=device)
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    trainer = AdvBiomTrainer(
        generator=generator,
        face_model=face_model,
        device=device,
        learning_rate=args.advbiom_lr,
        beta1=args.beta1,
        beta2=args.beta2
    )
    trainer.criterion.lambda_identity = args.lambda_identity
    trainer.criterion.lambda_perceptual = args.lambda_perceptual
    trainer.max_steps = args.advbiom_steps
    advbiom_save_dir = os.path.join(args.save_dir, "advbiom")
    trainer.train(
        dataloader=dataloader,
        attack_type=args.attack_type,
        save_dir=advbiom_save_dir,
        log_interval=50,
        save_interval=10000,
        eval_interval=1000
    )
    print("🎉 AdvBiom training completed!")
    meta = {
        "args": vars(args),
        "attack_type": args.attack_type,
        "epsilon": args.epsilon,
        "lambda_identity": args.lambda_identity,
        "lambda_perceptual": args.lambda_perceptual,
        "total_steps": args.advbiom_steps,
        "generator_params": sum(p.numel() for p in generator.parameters()),
        "date": str(datetime.now())
    }
    with open(os.path.join(advbiom_save_dir, "advbiom_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"📁 Training metadata saved to: {os.path.join(advbiom_save_dir, 'advbiom_meta.json')}")
if __name__ == "__main__":
    args = parse_args()
    if args.train_advbiom:
        print("🎯 Starting AdvBiom generator training...")
        train_advbiom(args)
    else:
        print("🎯 Starting face recognition model training...")
        train_model(args)
