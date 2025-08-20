#!/usr/bin/env python3

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1
from PIL import Image
import numpy as np
from pathlib import Path
import random
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import json
import warnings
Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=UserWarning, module='torchvision')
class AdvBiomAwareTransforms:
    def __init__(self):
        self.strong_transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.RandomApply([
                transforms.RandomAffine(degrees=5, translate=(0.02, 0.02), scale=(0.98, 1.02)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5))
            ], p=0.8),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])
        self.weak_transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])
        self.advbiom_aware_transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.RandomApply([
                transforms.RandomAffine(degrees=0, translate=(0.01, 0.01)),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.2)),
                transforms.ColorJitter(brightness=0.1, contrast=0.1)
            ], p=0.9),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])
class EnhancedTripletDataset(Dataset):
    def __init__(self, benign_dir, adv_dirs, adv_weights, max_samples=5000):
        self.transforms = AdvBiomAwareTransforms()
        self.benign_dir = Path(benign_dir)
        print(f"Initializing dataset with:")
        print(f"- Benign directory: {self.benign_dir}")
        print(f"- Adversarial directories: {adv_dirs}")
        self.adv_dirs = [Path(d) for d in adv_dirs]
        if adv_weights is None:
            self.adv_weights = [1.0] * len(self.adv_dirs)
        else:
            self.adv_weights = adv_weights
        self.adv_paths = {d: [] for d in self.adv_dirs}
        total_adv_files = 0
        for adv_dir in self.adv_dirs:
            if not adv_dir.exists():
                print(f"Warning: Directory {adv_dir} does not exist!")
                continue
            adv_files = list(adv_dir.rglob('*_adv.png'))
            self.adv_paths[adv_dir] = adv_files
            total_adv_files += len(adv_files)
            print(f"Found {len(adv_files)} adversarial images in {adv_dir.name}")
        sample_size = min(total_adv_files, max_samples)
        print("\nLoading benign samples...")
        all_benign_paths = []
        for ext in ('png', 'jpg', 'jpeg'):
            paths = [p for p in self.benign_dir.rglob(f'*.{ext}') if not p.name.endswith('_adv.png')]
            all_benign_paths.extend(paths)
        if len(all_benign_paths) < sample_size:
             print(f"Warning: Only {len(all_benign_paths)} benign samples found, less than the desired {sample_size}.")
             sample_size = len(all_benign_paths)
        print(f"\nBalancing dataset to use {sample_size} benign samples.")
        random.shuffle(all_benign_paths)
        self.benign_paths = all_benign_paths[:sample_size]
        print(f"\nFinal dataset composition:")
        print(f"- Benign samples to be used: {len(self.benign_paths)}")
        print(f"- Total adversarial samples available: {total_adv_files}")
    def __len__(self):
        return len(self.benign_paths)
    def __getitem__(self, idx):
        anchor_path = self.benign_paths[idx]
        try:
            anchor_img = Image.open(anchor_path).convert('RGB')
        except Exception as e:
            print(f"Error loading anchor image {anchor_path}: {e}")
            return self.__getitem__((idx + 1) % len(self))
        positive1 = self.transforms.weak_transform(anchor_img.copy())
        positive2 = self.transforms.strong_transform(anchor_img.copy())
        positive3 = self.transforms.advbiom_aware_transform(anchor_img.copy())
        anchor = self.transforms.weak_transform(anchor_img)
        valid_dirs = [d for d in self.adv_dirs if self.adv_paths[d]]
        if not valid_dirs:
            negative = self.transforms.strong_transform(anchor_img)
            return anchor, positive1, positive2, positive3, negative
        weights = [w for d, w in zip(self.adv_dirs, self.adv_weights) if d in valid_dirs]
        chosen_dir = random.choices(valid_dirs, weights=weights, k=1)[0]
        neg_path = random.choice(self.adv_paths[chosen_dir])
        try:
            negative_img = Image.open(neg_path).convert('RGB')
            negative = self.transforms.weak_transform(negative_img)
        except Exception as e:
            print(f"Error loading negative image {neg_path}: {e}")
            negative = self.transforms.strong_transform(anchor_img)
        return anchor, positive1, positive2, positive3, negative
class HybridAdvBiomDefense(nn.Module):
    def __init__(self, facenet_path, embedding_dim=512, projection_dim=128):
        super().__init__()
        self.backbone = InceptionResnetV1(pretrained=None)
        if facenet_path:
            try:
                checkpoint = torch.load(facenet_path, map_location='cpu')
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
                backbone_state_dict = {}
                model_keys = set(self.backbone.state_dict().keys())
                for key, value in state_dict.items():
                    if key in model_keys:
                        backbone_state_dict[key] = value
                    else:
                        print(f"Skipping unexpected key: {key}")
                missing_keys, unexpected_keys = self.backbone.load_state_dict(backbone_state_dict, strict=False)
                if missing_keys:
                    print(f"⚠ Missing keys in FaceNet model: {len(missing_keys)} keys")
                if unexpected_keys:
                    print(f"⚠ Unexpected keys in FaceNet model: {len(unexpected_keys)} keys")
                print("✅ FaceNet model loaded successfully")
            except Exception as e:
                print(f"⚠ Warning: Could not load FaceNet weights from {facenet_path}")
                print(f"Error: {e}")
                print("Proceeding with randomly initialized backbone...")
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.defense_layers = nn.Sequential(
            nn.Linear(embedding_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )
        self.projection = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, projection_dim)
        )
    def get_recognition_embedding(self, x):
        self.backbone.eval()
        with torch.no_grad():
            return self.backbone(x)
    def forward(self, x):
        with torch.no_grad():
            facenet_embedding = self.backbone(x)
        defense_features = self.defense_layers(facenet_embedding.detach())
        projection = self.projection(defense_features)
        return facenet_embedding, F.normalize(projection, p=2, dim=1)
class HybridLoss(nn.Module):
    def __init__(self, margin=1.0, consistency_weight=0.5, positive_loss_weight=0.5):
        super().__init__()
        self.margin = margin
        self.consistency_weight = consistency_weight
        self.positive_loss_weight = positive_loss_weight
    def forward(self, anchor_out, pos1_out, pos2_out, pos3_out, neg_out):
        _, anchor_proj = anchor_out
        _, pos1_proj = pos1_out
        _, pos2_proj = pos2_out
        _, pos3_proj = pos3_out
        _, neg_proj = neg_out
        triplet_loss = (
            F.triplet_margin_loss(anchor_proj, pos1_proj, neg_proj, margin=self.margin) +
            F.triplet_margin_loss(anchor_proj, pos2_proj, neg_proj, margin=self.margin) +
            F.triplet_margin_loss(anchor_proj, pos3_proj, neg_proj, margin=self.margin)
        ) / 3.0
        consistency_loss = (
            F.mse_loss(pos1_proj, pos2_proj) +
            F.mse_loss(pos1_proj, pos3_proj) +
            F.mse_loss(pos2_proj, pos3_proj)
        ) / 3.0
        pos_dist1 = F.pairwise_distance(anchor_proj, pos1_proj)
        pos_dist2 = F.pairwise_distance(anchor_proj, pos2_proj)
        pos_dist3 = F.pairwise_distance(anchor_proj, pos3_proj)
        positive_pair_loss = (pos_dist1 + pos_dist2 + pos_dist3).mean() / 3.0
        total_loss = triplet_loss + \
                     self.consistency_weight * consistency_loss + \
                     self.positive_loss_weight * positive_pair_loss
        return {
            "total_loss": total_loss,
            "triplet": triplet_loss.item(),
            "consistency": consistency_loss.item(),
            "positive_pair": positive_pair_loss.item()
        }
def find_optimal_threshold_and_metrics(pos_dists, neg_dists):
    if pos_dists is None or neg_dists is None or len(pos_dists) == 0 or len(neg_dists) == 0:
        return {
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0,
            'fpr': 0.0,
            'fnr': 0.0,
            'benign_acceptance_rate': 0.0
        }, 0.0
    all_dists = np.concatenate([pos_dists, neg_dists])
    thresholds = np.linspace(all_dists.min(), all_dists.max(), num=500)
    best_f1 = -1
    best_threshold = 0
    best_metrics = {}
    for threshold in thresholds:
        tp = np.sum(neg_dists >= threshold)
        fn = np.sum(neg_dists < threshold)
        tn = np.sum(pos_dists < threshold)
        fp = np.sum(pos_dists >= threshold)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
            accuracy = (tp + tn) / (len(pos_dists) + len(neg_dists))
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
            benign_acceptance_rate = tn / len(pos_dists)
            best_metrics = {
                'accuracy': accuracy, 'precision': precision, 'recall': recall,
                'f1_score': f1, 'fpr': fpr, 'fnr': fnr,
                'benign_acceptance_rate': benign_acceptance_rate
            }
    return best_metrics, best_threshold
def train_hybrid_defense(args):
    try:
        seed = getattr(args, 'seed', 42)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    checkpoint_dir = args.output_dir / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(args.output_dir / 'logs'))
    with open(args.output_dir / 'training_config.json', 'w') as f:
        json.dump(vars(args), f, indent=4, default=str)
    dataset = EnhancedTripletDataset(
        args.benign_dir, args.adv_dirs, args.adv_weights, max_samples=args.max_samples
    )
    if len(dataset) == 0:
        print("❌ No training samples available. Check --benign-dir and --adv-dirs paths and contents.")
        writer.close()
        return
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    if train_size == 0 or val_size == 0:
        train_dataset = dataset
        val_dataset = dataset
        print(f"Warning: Dataset too small for a split (train_size={train_size}, val_size={val_size}). Using full dataset for both training and validation.")
    else:
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    print(f"Training on {len(train_dataset)} samples, validating on {len(val_dataset)} samples")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=(device.type == 'cuda'), prefetch_factor=2 if torch.cuda.is_available() else 2
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=(device.type == 'cuda'), prefetch_factor=2 if torch.cuda.is_available() else 2
    )
    if len(train_loader) == 0:
        print("❌ No training batches produced by DataLoader. Reduce batch size or verify dataset.")
        writer.close()
        return
    facenet_path_resolved = None
    try:
        if args.facenet_path and Path(args.facenet_path).exists():
            facenet_path_resolved = Path(args.facenet_path)
        else:
            project_root = Path(__file__).resolve().parents[2]
            candidate_paths = [
                project_root / 'models' / 'face' / 'facenet_final.pt',
                project_root / 'models' / 'face' / 'facenet_best.pt'
            ]
            for p in candidate_paths:
                if p.exists():
                    facenet_path_resolved = p
                    break
            if facenet_path_resolved is None:
                print("⚠ Warning: No FaceNet weights found. Proceeding with randomly initialized backbone.")
    except Exception:
        print("⚠ Warning: Failed to resolve FaceNet path. Proceeding without preloaded weights.")
        facenet_path_resolved = None
    model = HybridAdvBiomDefense(facenet_path_resolved, projection_dim=args.projection_dim).to(device)
    criterion = HybridLoss(args.margin, args.consistency_weight, args.positive_loss_weight)
    trainable_params = list(model.defense_layers.parameters()) + list(model.projection.parameters())
    optimizer = optim.AdamW(trainable_params, lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    best_f1 = 0.0
    patience_counter = 0
    for epoch in range(args.epochs):
        model.train()
        total_loss_sum, triplet_sum, consistency_sum, positive_sum = 0, 0, 0, 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} Training")
        for batch in progress:
            batch = [b.to(device, non_blocking=True) for b in batch]
            anchor, pos1, pos2, pos3, negative = batch
            anchor_out, pos1_out, pos2_out, pos3_out, neg_out = model(anchor), model(pos1), model(pos2), model(pos3), model(negative)
            loss_dict = criterion(anchor_out, pos1_out, pos2_out, pos3_out, neg_out)
            loss = loss_dict["total_loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss_sum += loss.item()
            triplet_sum += loss_dict["triplet"]
            consistency_sum += loss_dict["consistency"]
            positive_sum += loss_dict["positive_pair"]
            progress.set_postfix({'loss': loss.item()})
        num_batches = len(train_loader)
        if num_batches == 0:
            print("❌ No training batches to log. Exiting.")
            break
        writer.add_scalar('Loss/Train_Total', total_loss_sum / num_batches, epoch)
        writer.add_scalar('Loss/Train_Triplet', triplet_sum / num_batches, epoch)
        writer.add_scalar('Loss/Train_Consistency', consistency_sum / num_batches, epoch)
        writer.add_scalar('Loss/Train_PositivePair', positive_sum / num_batches, epoch)
        model.eval()
        all_pos_dists, all_neg_dists = [], []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                batch = [b.to(device, non_blocking=True) for b in batch]
                anchor, pos1, _, _, negative = batch
                _, anchor_proj = model(anchor)
                _, pos1_proj = model(pos1)
                _, neg_proj = model(negative)
                all_pos_dists.extend(F.pairwise_distance(anchor_proj, pos1_proj).cpu().numpy())
                all_neg_dists.extend(F.pairwise_distance(anchor_proj, neg_proj).cpu().numpy())
        val_metrics, optimal_threshold = find_optimal_threshold_and_metrics(np.array(all_pos_dists), np.array(all_neg_dists))
        writer.add_scalar('Validation/F1_Score', val_metrics['f1_score'], epoch)
        writer.add_scalar('Validation/Accuracy', val_metrics['accuracy'], epoch)
        writer.add_scalar('Validation/FPR', val_metrics['fpr'], epoch)
        writer.add_scalar('Validation/Benign_Acceptance_Rate', val_metrics['benign_acceptance_rate'], epoch)
        writer.add_scalar('Validation/Optimal_Threshold', optimal_threshold, epoch)
        print(
            f"Epoch {epoch+1}: Train Loss: {total_loss_sum / num_batches:.4f} | "
            f"Val F1: {val_metrics['f1_score']:.4f} | "
            f"FPR: {val_metrics['fpr']:.4f} | "
            f"Benign Accept: {val_metrics['benign_acceptance_rate']:.2%} | "
            f"Best Thresh: {optimal_threshold:.4f}"
        )
        if val_metrics['f1_score'] > best_f1:
            print(f"New best F1 score: {val_metrics['f1_score']:.4f}. Saving model...")
            best_f1 = val_metrics['f1_score']
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': val_metrics,
                'detection_threshold': optimal_threshold
            }
            torch.save(checkpoint, args.output_dir / 'best_model.pt')
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping triggered after {args.patience} epochs.")
                break
        scheduler.step()
    print(f"\nTraining completed. Best F1 Score: {best_f1:.4f}")
    writer.close()
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train a Hybrid Adversarial Biometric Defense Model")
    parser.add_argument('--benign-dir', type=Path, required=True)
    parser.add_argument('--adv-dirs', type=Path, nargs='+', required=True)
    parser.add_argument('--adv-weights', nargs='+', type=float, default=None)
    parser.add_argument('--facenet-path', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=Path('./hybrid_defense_output'))
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--margin', type=float, default=1.0)
    parser.add_argument('--consistency-weight', type=float, default=0.5)
    parser.add_argument('--positive-loss-weight', type=float, default=0.2, help='Weight for the positive pair distance loss term.')
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--max-samples', type=int, default=20000)
    parser.add_argument('--projection-dim', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.adv_weights is not None and len(args.adv_weights) != len(args.adv_dirs):
        raise ValueError("Number of --adv-weights must match number of --adv-dirs when provided.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_hybrid_defense(args)
