#!/usr/bin/env python3

import torch
import torch.nn.functional as F
from torchvision import transforms
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import random
import json
import hashlib
import argparse
from tqdm import tqdm
import sys
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve, average_precision_score
import pandas as pd
sys.path.append(str(Path(__file__).parent))
from hybrid_face_defense import HybridAdvBiomDefense
class DefenseEvaluator:
    def __init__(self, model_path, detection_threshold=None, identity_aware_benign=True, target_fpr=None):
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = torch.device('mps')
        else:
            self.device = torch.device('cpu')
        self.identity_aware_benign = identity_aware_benign
        self.target_fpr = target_fpr
        self.detection_threshold = detection_threshold
        print(f"Loading model from {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)
        try:
            with open(model_path, 'rb') as f:
                self.model_sha256 = hashlib.sha256(f.read()).hexdigest()
            print(f"Model SHA256: {self.model_sha256}")
        except Exception:
            self.model_sha256 = None
        config = checkpoint.get('config', {})
        facenet_path = config.get('facenet_path')
        projection_dim = config.get('projection_dim', 128)
        if not facenet_path:
            project_root = Path(__file__).parent.parent.parent
            facenet_path = project_root / 'models' / 'face' / 'facenet_best.pt'
            if not facenet_path.exists():
                facenet_path = project_root / 'models' / 'face' / 'facenet_final.pt'
        self.model = HybridAdvBiomDefense(facenet_path, projection_dim=projection_dim)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        self._bench_input = torch.randn(1, 3, 160, 160, device=self.device)
        if self.detection_threshold is None:
            self.detection_threshold = checkpoint.get('detection_threshold', 1.0)
        print(f"Model loaded successfully on {self.device}")
        print(f"Detection threshold: {self.detection_threshold}")
        if 'seed' in config:
            print(f"Training seed: {config['seed']}")
        self.transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])
    def compute_distance(self, img1_path, img2_path):
        try:
            img1 = Image.open(img1_path).convert('RGB')
            img2 = Image.open(img2_path).convert('RGB')
            img1_tensor = self.transform(img1).unsqueeze(0).to(self.device)
            img2_tensor = self.transform(img2).unsqueeze(0).to(self.device)
            with torch.no_grad():
                _, proj1 = self.model(img1_tensor)
                _, proj2 = self.model(img2_tensor)
                distance = F.pairwise_distance(proj1, proj2).item()
            return distance
        except Exception as e:
            print(f"Error computing distance for {img1_path} and {img2_path}: {e}")
            return None
    def benchmark_latency(self, warmup=20, iters=100):
        import time
        with torch.no_grad():
            for _ in range(warmup):
                _ = self.model.facenet(self._bench_input)
                _ = self.model(self._bench_input)
        torch.cuda.synchronize() if self.device.type == 'cuda' else None
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(iters):
                _ = self.model.facenet(self._bench_input)
        torch.cuda.synchronize() if self.device.type == 'cuda' else None
        t1 = time.perf_counter()
        baseline_ms = (t1 - t0) * 1000 / iters
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(iters):
                _, proj = self.model(self._bench_input)
        torch.cuda.synchronize() if self.device.type == 'cuda' else None
        t1 = time.perf_counter()
        with_head_ms = (t1 - t0) * 1000 / iters
        return float(baseline_ms), float(with_head_ms)
    def find_optimal_threshold(self, benign_distances, adversarial_distances):
        all_distances = np.concatenate([benign_distances, adversarial_distances])
        thresholds = np.linspace(all_distances.min(), all_distances.max(), num=500)
        best_f1 = -1
        best_threshold = self.detection_threshold
        best_metrics = {}
        for threshold in thresholds:
            benign_correct = np.sum(np.array(benign_distances) < threshold)
            adv_correct = np.sum(np.array(adversarial_distances) >= threshold)
            total_benign = len(benign_distances)
            total_adv = len(adversarial_distances)
            tp = adv_correct
            fp = total_benign - benign_correct
            fn = total_adv - adv_correct
            tn = benign_correct
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
                accuracy = (tp + tn) / (total_benign + total_adv)
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
                benign_acceptance = tn / total_benign if total_benign > 0 else 0
                attack_detection = tp / total_adv if total_adv > 0 else 0
                best_metrics = {
                    'threshold': best_threshold,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'fpr': fpr,
                    'fnr': fnr,
                    'benign_acceptance_rate': benign_acceptance,
                    'attack_detection_rate': attack_detection
                }
        return best_metrics
    @staticmethod
    def compute_metrics_at_threshold(benign_distances, adversarial_distances, threshold):
        benign_distances = np.array(benign_distances)
        adversarial_distances = np.array(adversarial_distances)
        total_benign = len(benign_distances)
        total_adv = len(adversarial_distances)
        if total_benign == 0 or total_adv == 0:
            return {
                'threshold': threshold,
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'fpr': 0.0,
                'fnr': 0.0,
                'benign_acceptance_rate': 0.0,
                'attack_detection_rate': 0.0
            }
        benign_correct = np.sum(benign_distances < threshold)
        adv_correct = np.sum(adversarial_distances >= threshold)
        tp = adv_correct
        tn = benign_correct
        fp = total_benign - benign_correct
        fn = total_adv - adv_correct
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / (total_benign + total_adv)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        benign_acceptance = tn / total_benign
        attack_detection = tp / total_adv
        return {
            'threshold': threshold,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'fpr': fpr,
            'fnr': fnr,
            'benign_acceptance_rate': benign_acceptance,
            'attack_detection_rate': attack_detection
        }
    def evaluate_attack_type(self, benign_dir, attack_dir, attack_name, max_samples=1000):
        print(f"\n🔍 Evaluating {attack_name} attack...")
        benign_files = []
        for ext in ['png', 'jpg', 'jpeg']:
            benign_files.extend(list(Path(benign_dir).rglob(f'*.{ext}')))
        if "defense_dataset" in str(attack_dir):
            attack_files = list(Path(attack_dir).rglob('*_adv.png'))
        else:
            attack_files = []
            for ext in ['png', 'jpg', 'jpeg']:
                attack_files.extend(list(Path(attack_dir).rglob(f'*.{ext}')))
        benign_files = benign_files[:max_samples]
        attack_files = attack_files[:max_samples]
        print(f"  Benign samples: {len(benign_files)}")
        print(f"  Attack samples: {len(attack_files)}")
        if len(benign_files) == 0 or len(attack_files) == 0:
            print(f"  ⚠ Insufficient samples for {attack_name}")
            return None
        benign_distances = []
        print("  Computing benign pair distances...")
        if self.identity_aware_benign:
            id_to_paths = {}
            for p in benign_files:
                pid = p.parent
                id_to_paths.setdefault(pid, []).append(p)
            valid_ids = [pid for pid, paths in id_to_paths.items() if len(paths) >= 2]
            if len(valid_ids) == 0:
                print("  ⚠ No identities with ≥2 images. Falling back to arbitrary benign pairs.")
                self.identity_aware_benign = False
            else:
                num_pairs = min(sum(len(v)//2 for v in id_to_paths.values()), max_samples//2)
                for _ in tqdm(range(num_pairs)):
                    pid = random.choice(valid_ids)
                    paths = id_to_paths[pid]
                    if len(paths) < 2:
                        continue
                    a, b = random.sample(paths, 2)
                    dist = self.compute_distance(a, b)
                    if dist is not None:
                        benign_distances.append(dist)
        if not self.identity_aware_benign:
            for i in tqdm(range(min(len(benign_files)//2, max_samples//2))):
                dist = self.compute_distance(benign_files[i*2], benign_files[i*2+1])
                if dist is not None:
                    benign_distances.append(dist)
        adversarial_distances = []
        print("  Computing adversarial pair distances...")
        for i in tqdm(range(min(len(attack_files)//2, max_samples//2))):
            benign_idx = i % len(benign_files)
            dist = self.compute_distance(benign_files[benign_idx], attack_files[i])
            if dist is not None:
                adversarial_distances.append(dist)
        metrics = self.find_optimal_threshold(benign_distances, adversarial_distances)
        model_thr_metrics = self.compute_metrics_at_threshold(benign_distances, adversarial_distances, self.detection_threshold)
        y_true = np.concatenate([
            np.zeros(len(benign_distances), dtype=int),
            np.ones(len(adversarial_distances), dtype=int)
        ])
        scores = np.concatenate([np.array(benign_distances), np.array(adversarial_distances)])
        thr_opt = metrics['threshold']
        y_pred_opt = (scores >= thr_opt).astype(int)
        cm_opt = confusion_matrix(y_true, y_pred_opt, labels=[0, 1])
        tn_opt, fp_opt, fn_opt, tp_opt = cm_opt.ravel()
        thr_model = self.detection_threshold
        y_pred_model = (scores >= thr_model).astype(int)
        cm_model = confusion_matrix(y_true, y_pred_model, labels=[0, 1])
        tn_model, fp_model, fn_model, tp_model = cm_model.ravel()
        thr_target = None
        cm_target = None
        tn_target = fp_target = fn_target = tp_target = None
        metrics_target = None
        if self.target_fpr is not None and len(benign_distances) > 0:
            thr_target = float(np.quantile(np.array(benign_distances), 1.0 - self.target_fpr))
            metrics_target = self.compute_metrics_at_threshold(benign_distances, adversarial_distances, thr_target)
            y_pred_target = (scores >= thr_target).astype(int)
            cm_target = confusion_matrix(y_true, y_pred_target, labels=[0, 1])
            tn_target, fp_target, fn_target, tp_target = cm_target.ravel()
        metrics.update({
            'attack_name': attack_name,
            'benign_dist_mean': np.mean(benign_distances),
            'benign_dist_std': np.std(benign_distances),
            'adv_dist_mean': np.mean(adversarial_distances),
            'adv_dist_std': np.std(adversarial_distances),
            'num_benign_samples': len(benign_distances),
            'num_adv_samples': len(adversarial_distances),
            'benign_distances': benign_distances,
            'adversarial_distances': adversarial_distances,
            'threshold_optimal': metrics['threshold'],
            'threshold_model': self.detection_threshold,
            'accuracy_model_thr': model_thr_metrics['accuracy'],
            'f1_model_thr': model_thr_metrics['f1_score'],
            'precision_model_thr': model_thr_metrics['precision'],
            'recall_model_thr': model_thr_metrics['recall'],
            'fpr_model_thr': model_thr_metrics['fpr'],
            'fnr_model_thr': model_thr_metrics['fnr'],
            'benign_acceptance_rate_model_thr': model_thr_metrics['benign_acceptance_rate'],
            'attack_detection_rate_model_thr': model_thr_metrics['attack_detection_rate'],
            'confusion_matrix_opt': [[int(cm_opt[0,0]), int(cm_opt[0,1])], [int(cm_opt[1,0]), int(cm_opt[1,1])]],
            'tn_opt': int(tn_opt), 'fp_opt': int(fp_opt), 'fn_opt': int(fn_opt), 'tp_opt': int(tp_opt),
            'adv_success_count_opt': int(fn_opt),
            'adv_success_rate_opt': (int(fn_opt) / (int(fn_opt) + int(tp_opt))) if (int(fn_opt) + int(tp_opt)) > 0 else 0.0,
            'confusion_matrix_model': [[int(cm_model[0,0]), int(cm_model[0,1])], [int(cm_model[1,0]), int(cm_model[1,1])]],
            'tn_model': int(tn_model), 'fp_model': int(fp_model), 'fn_model': int(fn_model), 'tp_model': int(tp_model),
            'adv_success_count_model': int(fn_model),
            'adv_success_rate_model': (int(fn_model) / (int(fn_model) + int(tp_model))) if (int(fn_model) + int(tp_model)) > 0 else 0.0,
            'threshold_target_fpr': thr_target,
            'metrics_target_fpr': metrics_target,
            'confusion_matrix_target_fpr': None if cm_target is None else [[int(cm_target[0,0]), int(cm_target[0,1])], [int(cm_target[1,0]), int(cm_target[1,1])]],
            'tn_target': None if tn_target is None else int(tn_target),
            'fp_target': None if fp_target is None else int(fp_target),
            'fn_target': None if fn_target is None else int(fn_target),
            'tp_target': None if tp_target is None else int(tp_target)
        })
        return metrics
    def plot_distance_distributions(self, results_dict, output_dir):
        plt.figure(figsize=(15, 10))
        attack_types = list(results_dict.keys())
        n_attacks = len(attack_types)
        for i, attack in enumerate(attack_types):
            if results_dict[attack] is None:
                continue
            plt.subplot(2, (n_attacks + 1) // 2, i + 1)
            benign_dists = results_dict[attack]['benign_distances']
            adv_dists = results_dict[attack]['adversarial_distances']
            threshold = results_dict[attack]['threshold']
            sns.kdeplot(data=benign_dists, label='Benign', color='green', alpha=0.7)
            sns.kdeplot(data=adv_dists, label='Adversarial', color='red', alpha=0.7)
            plt.axvline(threshold, color='black', linestyle='--',
                       label=f'Threshold ({threshold:.3f})')
            metrics = results_dict[attack]
            plt.title(f'{attack} Attack\n' +
                     f'F1: {metrics["f1_score"]:.3f}, ' +
                     f'FPR: {metrics["fpr"]:.3f}, ' +
                     f'BAR: {metrics["benign_acceptance_rate"]:.3f}')
            plt.xlabel('Distance')
            plt.ylabel('Density')
            plt.legend()
            plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / 'distance_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        plt.figure(figsize=(10, 8))
        for attack in attack_types:
            if results_dict[attack] is None:
                continue
            benign_dists = np.array(results_dict[attack]['benign_distances'])
            adv_dists = np.array(results_dict[attack]['adversarial_distances'])
            y_true = np.concatenate([np.zeros_like(benign_dists), np.ones_like(adv_dists)])
            scores = np.concatenate([benign_dists, adv_dists])
            fpr, tpr, _ = roc_curve(y_true, scores)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{attack} (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves for Different Attack Types')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / 'roc_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
    def plot_pr_curves(self, results_dict, output_dir):
        plt.figure(figsize=(10, 8))
        for attack, res in results_dict.items():
            if res is None:
                continue
            benign = np.array(res['benign_distances'])
            adv = np.array(res['adversarial_distances'])
            y_true = np.concatenate([np.zeros_like(benign), np.ones_like(adv)])
            scores = np.concatenate([benign, adv])
            precision, recall, _ = precision_recall_curve(y_true, scores)
            ap = average_precision_score(y_true, scores)
            plt.plot(recall, precision, label=f"{attack} (AP = {ap:.3f})")
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves (All Attacks)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / 'pr_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
    def plot_confusion_matrices(self, results_dict, output_dir):
        for attack, res in results_dict.items():
            if res is None:
                continue
            cm_opt = np.array(res['confusion_matrix_opt'])
            plt.figure(figsize=(4, 3))
            sns.heatmap(cm_opt, annot=True, fmt='d', cmap='Blues', cbar=False,
                        xticklabels=['Benign', 'Adversarial'],
                        yticklabels=['Benign', 'Adversarial'])
            plt.title(f'{attack} - Confusion (Optimal thr={res["threshold_optimal"]:.3f})')
            plt.xlabel('Predicted')
            plt.ylabel('True')
            plt.tight_layout()
            plt.savefig(output_dir / f'confusion_{attack}_optimal.png', dpi=300)
            plt.close()
            cm_model = np.array(res['confusion_matrix_model'])
            plt.figure(figsize=(4, 3))
            sns.heatmap(cm_model, annot=True, fmt='d', cmap='Oranges', cbar=False,
                        xticklabels=['Benign', 'Adversarial'],
                        yticklabels=['Benign', 'Adversarial'])
            plt.title(f'{attack} - Confusion (Model thr={res["threshold_model"]:.3f})')
            plt.xlabel('Predicted')
            plt.ylabel('True')
            plt.tight_layout()
            plt.savefig(output_dir / f'confusion_{attack}_model.png', dpi=300)
            plt.close()
    def plot_comparison_bars(self, results_dict, output_dir):
        attacks = []
        det_opt = []
        fpr_opt = []
        adv_succ_opt = []
        det_model = []
        fpr_model = []
        adv_succ_model = []
        for attack, res in results_dict.items():
            if res is None:
                continue
            attacks.append(attack)
            det_opt.append(res['attack_detection_rate'])
            fpr_opt.append(res['fpr'])
            adv_succ_opt.append(res['adv_success_rate_opt'])
            det_model.append(res['attack_detection_rate_model_thr'])
            fpr_model.append(res['fpr_model_thr'])
            adv_succ_model.append(res['adv_success_rate_model'])
        x = np.arange(len(attacks))
        width = 0.35
        plt.figure(figsize=(10, 6))
        plt.bar(x - width/2, det_opt, width, label='Optimal thr')
        plt.bar(x + width/2, det_model, width, label='Model thr')
        plt.xticks(x, attacks)
        plt.ylim(0, 1)
        plt.ylabel('Attack Detection Rate')
        plt.title('Attack Detection Rate by Attack Type')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / 'compare_detection_rate.png', dpi=300)
        plt.close()
        plt.figure(figsize=(10, 6))
        plt.bar(x - width/2, fpr_opt, width, label='Optimal thr')
        plt.bar(x + width/2, fpr_model, width, label='Model thr')
        plt.xticks(x, attacks)
        plt.ylim(0, 1)
        plt.ylabel('False Positive Rate (Benign -> Adv)')
        plt.title('FPR by Attack Type')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / 'compare_fpr.png', dpi=300)
        plt.close()
        plt.figure(figsize=(10, 6))
        plt.bar(x - width/2, adv_succ_opt, width, label='Optimal thr')
        plt.bar(x + width/2, adv_succ_model, width, label='Model thr')
        plt.xticks(x, attacks)
        plt.ylim(0, 1)
        plt.ylabel('Adversarial Success Rate')
        plt.title('Adversarial Success Rate by Attack Type')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / 'compare_adversarial_success.png', dpi=300)
        plt.close()
    def save_thresholds_summary(self, results_dict, output_dir):
        rows = []
        for attack, res in results_dict.items():
            if res is None:
                continue
            benign = np.array(res['benign_distances'])
            adv = np.array(res['adversarial_distances'])
            y_true = np.concatenate([np.zeros_like(benign), np.ones_like(adv)])
            scores = np.concatenate([benign, adv])
            fpr, tpr, _ = roc_curve(y_true, scores)
            roc_auc = auc(fpr, tpr)
            ap = average_precision_score(y_true, scores)
            rows.append({
                'Attack Type': attack,
                'Threshold (optimal)': f"{res['threshold_optimal']:.6f}",
                'Threshold (model)': f"{res['threshold_model']:.6f}",
                'ROC AUC': f"{roc_auc:.4f}",
                'AP': f"{ap:.4f}"
            })
        df = pd.DataFrame(rows)
        df.to_csv(output_dir / 'thresholds_auc_ap_summary.csv', index=False)
    def compute_global_deploy_threshold(self, results_dict, target_fpr=None):
        thr_list = []
        for attack, res in results_dict.items():
            if res is None:
                continue
            thr = res.get('threshold_target_fpr')
            if thr is not None:
                thr_list.append(float(thr))
        if not thr_list:
            for attack, res in results_dict.items():
                if res is None:
                    continue
                thr_list.append(float(res['threshold_optimal']))
        if not thr_list:
            return None
        global_thr = max(thr_list)
        return global_thr
    def create_summary_table(self, results_dict, output_dir):
        data = []
        for attack, results in results_dict.items():
            if results is None:
                continue
            row = {
                'Attack Type': attack,
                'Accuracy': f"{results['accuracy']:.3f}",
                'F1 Score': f"{results['f1_score']:.3f}",
                'Precision': f"{results['precision']:.3f}",
                'Recall': f"{results['recall']:.3f}",
                'FPR': f"{results['fpr']:.3f}",
                'FNR': f"{results['fnr']:.3f}",
                'Attack Detection Rate': f"{results['attack_detection_rate']:.3f}",
                'Benign Acceptance Rate': f"{results['benign_acceptance_rate']:.3f}",
                'Optimal Threshold': f"{results['threshold']:.3f}",
                'Benign Dist (μ±σ)': f"{results['benign_dist_mean']:.3f}±{results['benign_dist_std']:.3f}",
                'Adv Dist (μ±σ)': f"{results['adv_dist_mean']:.3f}±{results['adv_dist_std']:.3f}",
                'Samples (B/A)': f"{results['num_benign_samples']}/{results['num_adv_samples']}",
                'TP_opt': results['tp_opt'], 'FP_opt': results['fp_opt'],
                'TN_opt': results['tn_opt'], 'FN_opt': results['fn_opt'],
                'Adv Success (count)_opt': results['adv_success_count_opt'],
                'Adv Success (rate)_opt': f"{results['adv_success_rate_opt']:.3f}",
                'F1 (model thr)': f"{results['f1_model_thr']:.3f}",
                'Accuracy (model thr)': f"{results['accuracy_model_thr']:.3f}",
                'Adv Success (rate) (model thr)': f"{results['adv_success_rate_model']:.3f}"
            }
            if results.get('metrics_target_fpr') is not None:
                mt = results['metrics_target_fpr']
                row.update({
                    'Threshold (target FPR)': f"{results['threshold_target_fpr']:.3f}",
                    'F1 (target FPR)': f"{mt['f1_score']:.3f}",
                    'Accuracy (target FPR)': f"{mt['accuracy']:.3f}",
                    'Precision (target FPR)': f"{mt['precision']:.3f}",
                    'Recall (target FPR)': f"{mt['recall']:.3f}",
                    'FPR (target FPR)': f"{mt['fpr']:.3f}",
                    'FNR (target FPR)': f"{mt['fnr']:.3f}"
                })
            data.append(row)
        df = pd.DataFrame(data)
        df.to_csv(output_dir / 'evaluation_summary.csv', index=False)
        metrics_by_attack = {}
        for attack, results in results_dict.items():
            if results is None:
                continue
            metrics_by_attack[attack] = {
                k: v for k, v in results.items()
                if k not in ['benign_distances', 'adversarial_distances']
            }
        with open(output_dir / 'detailed_metrics.json', 'w') as f:
            json.dump(metrics_by_attack, f, indent=4)
        print("\n" + "="*120)
        print("EVALUATION SUMMARY")
        print("="*120)
        print(df.to_string(index=False))
        return df
def main():
    parser = argparse.ArgumentParser(description="Evaluate Hybrid Adversarial Biometric Defense")
    parser.add_argument('--model-path', type=Path,
                       help='Path to trained model checkpoint')
    parser.add_argument('--benign-dir', type=Path,
                       help='Directory containing benign images')
    parser.add_argument('--defense-dataset-dir', type=Path,
                       help='Directory containing defense dataset with attacks')
    parser.add_argument('--output-dir', type=Path, default=Path('./evaluation_results'),
                       help='Output directory for results')
    parser.add_argument('--attacks', nargs='+',
                       choices=['Advbiom', 'fgsm', 'pgd', 'cw', 'deepfool'],
                       default=['Advbiom', 'fgsm', 'pgd'],
                       help='Attack types to evaluate')
    parser.add_argument('--max-samples', type=int, default=1000,
                       help='Maximum samples per attack type')
    parser.add_argument('--detection-threshold', type=float, default=None,
                       help='Detection threshold (uses model default if not specified)')
    parser.add_argument('--identity-aware-benign', action='store_true', default=True,
                        help='Use same-identity benign pairs for benign distance estimates')
    parser.add_argument('--no-identity-aware-benign', action='store_false', dest='identity_aware_benign')
    parser.add_argument('--target-fpr', type=float, default=None,
                        help='Evaluate additional metrics at a fixed target FPR (e.g., 0.10 for 10%%)')
    args = parser.parse_args()
    if not args.model_path or not args.benign_dir or not args.defense_dataset_dir:
        project_root = Path(__file__).parent.parent.parent
        if not args.model_path:
            args.model_path = project_root / 'models' / 'defence' / 'hybrid_defense_output' / 'best_model.pt'
        if not args.benign_dir:
            args.benign_dir = project_root / 'data' / 'face' / 'CASIA-WebFace'
        if not args.defense_dataset_dir:
            args.defense_dataset_dir = project_root / 'data' / 'defense_dataset'
    if not args.model_path.exists():
        print(f"❌ Model not found at {args.model_path}")
        print("Make sure the hybrid defense model has been trained first.")
        return
    if not args.benign_dir.exists():
        print(f"❌ Benign dataset not found at {args.benign_dir}")
        return
    if not args.defense_dataset_dir.exists():
        print(f"❌ Defense dataset not found at {args.defense_dataset_dir}")
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("\n🛡️ HYBRID DEFENSE EVALUATION")
    print("="*50)
    print(f"Model: {args.model_path}")
    print(f"Benign dataset: {args.benign_dir}")
    print(f"Defense dataset: {args.defense_dataset_dir}")
    print(f"Attack types: {args.attacks}")
    print(f"Max samples: {args.max_samples}")
    print("="*50)
    evaluator = DefenseEvaluator(
        args.model_path,
        detection_threshold=args.detection_threshold,
        identity_aware_benign=args.identity_aware_benign,
        target_fpr=args.target_fpr
    )
    results = {}
    for attack in args.attacks:
        attack_dir = args.defense_dataset_dir / attack
        if attack_dir.exists():
            results[attack] = evaluator.evaluate_attack_type(
                args.benign_dir, attack_dir, attack, args.max_samples
            )
        else:
            print(f"⚠ Attack directory not found: {attack_dir}")
            results[attack] = None
    print("\n📊 Generating results...")
    evaluator.plot_distance_distributions(results, args.output_dir)
    evaluator.plot_pr_curves(results, args.output_dir)
    evaluator.plot_confusion_matrices(results, args.output_dir)
    evaluator.plot_comparison_bars(results, args.output_dir)
    evaluator.save_thresholds_summary(results, args.output_dir)
    global_thr = evaluator.compute_global_deploy_threshold(results, target_fpr=args.target_fpr)
    if global_thr is not None:
        with open(args.output_dir / 'deploy_config.json', 'w') as f:
            json.dump({'detection_threshold': float(global_thr),
                       'identity_aware_benign': args.identity_aware_benign,
                       'target_fpr': args.target_fpr}, f, indent=2)
    provenance = {
        'model_path': str(args.model_path),
        'model_sha256': getattr(evaluator, 'model_sha256', None),
        'detection_threshold': evaluator.detection_threshold,
        'identity_aware_benign': args.identity_aware_benign,
        'target_fpr': args.target_fpr,
        'attacks': args.attacks,
        'benign_dir': str(args.benign_dir),
        'defense_dataset_dir': str(args.defense_dataset_dir)
    }
    try:
        base_ms, head_ms = evaluator.benchmark_latency()
        provenance.update({'latency_ms_baseline_160': base_ms,
                           'latency_ms_with_head_160': head_ms,
                           'latency_ms_added': head_ms - base_ms})
    except Exception as e:
        print(f"Latency benchmark failed: {e}")
    try:
        mem = {}
        if evaluator.device.type == 'cuda':
            torch.cuda.empty_cache()
            mem['vram_bytes_alloc'] = int(torch.cuda.memory_allocated())
            mem['vram_bytes_reserved'] = int(torch.cuda.memory_reserved())
        provenance['memory'] = mem
    except Exception as e:
        print(f"Memory profiling failed: {e}")
    with open(args.output_dir / 'provenance.json', 'w') as f:
        json.dump(provenance, f, indent=2)
    summary_df = evaluator.create_summary_table(results, args.output_dir)
    print(f"\n✅ Evaluation completed!")
    print(f"📁 Results saved to: {args.output_dir}")
    print(f"📊 Summary: {args.output_dir / 'evaluation_summary.csv'}")
    print(f"📈 Plots: {args.output_dir / 'distance_distributions.png'}")
    print(f"📈 ROC Curves: {args.output_dir / 'roc_curves.png'}")
    print(f"📋 Detailed Metrics: {args.output_dir / 'detailed_metrics.json'}")
if __name__ == "__main__":
    main()
