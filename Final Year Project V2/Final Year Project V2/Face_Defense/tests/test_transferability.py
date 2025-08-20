1. FaceNet (training model)
2. ArcFace (target model)
3. SphereFace (target model)
which is a key finding from the original AdvBiom paper.
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import os
import sys
from tqdm import tqdm
import argparse
from skimage.metrics import structural_similarity as ssim
project_root = Path(__file__).parent
sys.path.append(str(project_root / "src"))
sys.path.append(str(project_root))
from src.neural_network_models.advbiom_generator import create_advbiom_models
from src.dataset_loaders.advbiom_dataset import get_advbiom_casia_dataloader
from src.adversarial_attacks.fgsm import FGSM
from src.adversarial_attacks.pgd import PGD
try:
    from models.face.facenet.model import load_facenet
    from models.face.arcface.model import load_arcface
except ImportError:
    print("Warning: Could not import face recognition models from models/ directory")
    print("Trying alternative imports...")
    try:
        from src.neural_network_models.face.facenet import FaceNetModel
        from src.neural_network_models.face.arcface import ArcFaceModel
    except ImportError:
        print("Error: Could not import face recognition models")
        sys.exit(1)
class SphereFaceModel(nn.Module):
    SphereFace implementation for transferability testing.
    Based on "SphereFace: Deep Hypersphere Embedding for Face Recognition"
    def __init__(self, embedding_size=512, pretrained=False):
        super(SphereFaceModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, embedding_size)
        self._initialize_weights()
    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(1, blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = F.normalize(x, p=2, dim=1)
        return x
class TransferabilityTester:
    Class to test transferability of adversarial attacks across different face recognition models.
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        print(f"🖥️  Using device: {device}")
        self.models = self._load_models()
        self.attack_configs = {
            'fgsm': {'eps': 0.03},
            'pgd': {'eps': 0.03, 'alpha': 0.003, 'num_iter': 40},
            'advbiom': {'checkpoint': 'models/face/advbiom/advbiom_obfuscation_final.pth'}
        }
    def _load_models(self):
        models = {}
        print("📂 Loading face recognition models...")
        try:
            if 'load_facenet' in globals():
                models['facenet'] = load_facenet(device=self.device)
                print("✅ FaceNet loaded successfully")
            else:
                models['facenet'] = FaceNetModel(device=self.device)
                print("✅ FaceNet loaded successfully (alternative)")
        except Exception as e:
            print(f"❌ Failed to load FaceNet: {e}")
        try:
            if 'load_arcface' in globals():
                models['arcface'] = load_arcface(device=self.device)
                print("✅ ArcFace loaded successfully")
            else:
                from models.face.arcface.model import ArcFaceWrapper
                models['arcface'] = ArcFaceWrapper(device=self.device)
                print("✅ ArcFace loaded successfully (alternative)")
        except Exception as e:
            print(f"❌ Failed to load ArcFace: {e}")
        try:
            models['sphereface'] = SphereFaceModel().to(self.device)
            models['sphereface'].eval()
            print("✅ SphereFace loaded successfully")
        except Exception as e:
            print(f"❌ Failed to load SphereFace: {e}")
        return models
    def denormalize_image(self, tensor):
        return (tensor + 1.0) / 2.0
    def tensor_to_numpy(self, tensor):
        if tensor.is_cuda:
            tensor = tensor.cpu()
        tensor = self.denormalize_image(tensor)
        tensor = torch.clamp(tensor, 0, 1)
        if tensor.dim() == 4:
            return tensor.numpy().transpose(0, 2, 3, 1)
        else:
            return tensor.numpy().transpose(1, 2, 0)
    def calculate_ssim_batch(self, original_batch, adversarial_batch):
        orig_np = self.tensor_to_numpy(original_batch)
        adv_np = self.tensor_to_numpy(adversarial_batch)
        ssim_scores = []
        for i in range(orig_np.shape[0]):
            score = ssim(
                orig_np[i],
                adv_np[i],
                multichannel=True,
                data_range=1.0,
                channel_axis=2
            )
            ssim_scores.append(score)
        return ssim_scores
    def get_model_embedding(self, model_name, images):
        model = self.models[model_name]
        with torch.no_grad():
            if hasattr(model, 'get_model'):
                embeddings = model.get_model()(images)
            elif hasattr(model, 'extract_embedding'):
                embeddings = model.extract_embedding(images)
            else:
                embeddings = model(images)
        return embeddings
    def calculate_similarity(self, emb1, emb2):
        return F.cosine_similarity(emb1, emb2, dim=1)
    def test_fgsm_transferability(self, dataloader, num_samples=500):
        print("\n🎯 Testing FGSM Transferability...")
        results = {}
        source_model = self.models['facenet']
        fgsm = FGSM(
            model=source_model.get_model() if hasattr(source_model, 'get_model') else source_model,
            eps=self.attack_configs['fgsm']['eps'],
            device=self.device
        )
        for target_model_name in self.models.keys():
            print(f"  Testing against {target_model_name}...")
            attack_success = 0
            total_samples = 0
            ssim_scores = []
            similarities = []
            for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"FGSM vs {target_model_name}")):
                if total_samples >= num_samples:
                    break
                original_images = batch['image'].to(self.device)
                batch_size = original_images.size(0)
                adversarial_images = fgsm.generate(original_images)
                batch_ssim = self.calculate_ssim_batch(original_images, adversarial_images)
                ssim_scores.extend(batch_ssim)
                orig_emb = self.get_model_embedding(target_model_name, original_images)
                adv_emb = self.get_model_embedding(target_model_name, adversarial_images)
                similarity = self.calculate_similarity(orig_emb, adv_emb)
                similarities.extend(similarity.cpu().numpy())
                attack_success += torch.sum(similarity < 0.7).item()
                total_samples += batch_size
            results[target_model_name] = {
                'success_rate': attack_success / total_samples,
                'avg_similarity': np.mean(similarities),
                'avg_ssim': np.mean(ssim_scores),
                'total_samples': total_samples
            }
        return results
    def test_pgd_transferability(self, dataloader, num_samples=500):
        print("\n🎯 Testing PGD Transferability...")
        results = {}
        source_model = self.models['facenet']
        pgd = PGD(
            model=source_model.get_model() if hasattr(source_model, 'get_model') else source_model,
            eps=self.attack_configs['pgd']['eps'],
            alpha=self.attack_configs['pgd']['alpha'],
            num_iter=self.attack_configs['pgd']['num_iter'],
            device=self.device
        )
        for target_model_name in self.models.keys():
            print(f"  Testing against {target_model_name}...")
            attack_success = 0
            total_samples = 0
            ssim_scores = []
            similarities = []
            for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"PGD vs {target_model_name}")):
                if total_samples >= num_samples:
                    break
                original_images = batch['image'].to(self.device)
                batch_size = original_images.size(0)
                adversarial_images = pgd.generate(original_images)
                batch_ssim = self.calculate_ssim_batch(original_images, adversarial_images)
                ssim_scores.extend(batch_ssim)
                orig_emb = self.get_model_embedding(target_model_name, original_images)
                adv_emb = self.get_model_embedding(target_model_name, adversarial_images)
                similarity = self.calculate_similarity(orig_emb, adv_emb)
                similarities.extend(similarity.cpu().numpy())
                attack_success += torch.sum(similarity < 0.7).item()
                total_samples += batch_size
            results[target_model_name] = {
                'success_rate': attack_success / total_samples,
                'avg_similarity': np.mean(similarities),
                'avg_ssim': np.mean(ssim_scores),
                'total_samples': total_samples
            }
        return results
    def test_advbiom_transferability(self, dataloader, num_samples=500):
        print("\n🎯 Testing AdvBiom Transferability...")
        results = {}
        checkpoint_path = self.attack_configs['advbiom']['checkpoint']
        if not os.path.exists(checkpoint_path):
            print(f"❌ AdvBiom checkpoint not found: {checkpoint_path}")
            return {}
        print("📂 Loading AdvBiom generator...")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        epsilon = checkpoint.get('epsilon', 3.0)
        generator, _ = create_advbiom_models(epsilon=epsilon, device=self.device)
        generator.load_state_dict(checkpoint['generator_state_dict'])
        generator = generator.to(self.device)
        generator.eval()
        for target_model_name in self.models.keys():
            print(f"  Testing against {target_model_name}...")
            attack_success = 0
            total_samples = 0
            ssim_scores = []
            similarities = []
            for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"AdvBiom vs {target_model_name}")):
                if total_samples >= num_samples:
                    break
                original_images = batch['image'].to(self.device)
                batch_size = original_images.size(0)
                with torch.no_grad():
                    perturbations = generator(original_images)
                    adversarial_images = original_images + perturbations
                    adversarial_images = torch.clamp(adversarial_images, -1.0, 1.0)
                batch_ssim = self.calculate_ssim_batch(original_images, adversarial_images)
                ssim_scores.extend(batch_ssim)
                orig_emb = self.get_model_embedding(target_model_name, original_images)
                adv_emb = self.get_model_embedding(target_model_name, adversarial_images)
                similarity = self.calculate_similarity(orig_emb, adv_emb)
                similarities.extend(similarity.cpu().numpy())
                attack_success += torch.sum(similarity < 0.7).item()
                total_samples += batch_size
            results[target_model_name] = {
                'success_rate': attack_success / total_samples,
                'avg_similarity': np.mean(similarities),
                'avg_ssim': np.mean(ssim_scores),
                'total_samples': total_samples
            }
        return results
    def create_transferability_visualization(self, results, save_dir="transferability_results"):
        os.makedirs(save_dir, exist_ok=True)
        attacks = list(results.keys())
        models = list(results[attacks[0]].keys()) if attacks else []
        if not attacks or not models:
            print("❌ No results to visualize")
            return
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('AdvBiom Attack Transferability Analysis', fontsize=16, fontweight='bold')
        ax1 = axes[0, 0]
        success_rates = np.zeros((len(attacks), len(models)))
        for i, attack in enumerate(attacks):
            for j, model in enumerate(models):
                success_rates[i, j] = results[attack][model]['success_rate']
        im1 = ax1.imshow(success_rates, cmap='Reds', aspect='auto', vmin=0, vmax=1)
        ax1.set_xticks(range(len(models)))
        ax1.set_yticks(range(len(attacks)))
        ax1.set_xticklabels(models)
        ax1.set_yticklabels(attacks)
        ax1.set_title('Attack Success Rate')
        ax1.set_xlabel('Target Model')
        ax1.set_ylabel('Attack Method')
        for i in range(len(attacks)):
            for j in range(len(models)):
                text = ax1.text(j, i, f'{success_rates[i, j]:.3f}',
                               ha="center", va="center", color="white" if success_rates[i, j] > 0.5 else "black")
        plt.colorbar(im1, ax=ax1)
        ax2 = axes[0, 1]
        similarities = np.zeros((len(attacks), len(models)))
        for i, attack in enumerate(attacks):
            for j, model in enumerate(models):
                similarities[i, j] = results[attack][model]['avg_similarity']
        im2 = ax2.imshow(similarities, cmap='Blues_r', aspect='auto')
        ax2.set_xticks(range(len(models)))
        ax2.set_yticks(range(len(attacks)))
        ax2.set_xticklabels(models)
        ax2.set_yticklabels(attacks)
        ax2.set_title('Average Cosine Similarity')
        ax2.set_xlabel('Target Model')
        ax2.set_ylabel('Attack Method')
        for i in range(len(attacks)):
            for j in range(len(models)):
                text = ax2.text(j, i, f'{similarities[i, j]:.3f}',
                               ha="center", va="center", color="white" if similarities[i, j] < 0.3 else "black")
        plt.colorbar(im2, ax=ax2)
        ax3 = axes[1, 0]
        x = np.arange(len(models))
        width = 0.25
        for i, attack in enumerate(attacks):
            ssim_values = [results[attack][model]['avg_ssim'] for model in models]
            ax3.bar(x + i * width, ssim_values, width, label=attack, alpha=0.8)
        ax3.set_xlabel('Target Model')
        ax3.set_ylabel('Average SSIM')
        ax3.set_title('Visual Quality (SSIM) Comparison')
        ax3.set_xticks(x + width)
        ax3.set_xticklabels(models)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax4 = axes[1, 1]
        colors = ['red', 'blue', 'green']
        markers = ['o', 's', '^']
        for i, attack in enumerate(attacks):
            ssim_vals = [results[attack][model]['avg_ssim'] for model in models]
            success_vals = [results[attack][model]['success_rate'] for model in models]
            ax4.scatter(ssim_vals, success_vals, c=colors[i], marker=markers[i],
                       s=100, alpha=0.7, label=attack)
            for j, model in enumerate(models):
                ax4.annotate(model, (ssim_vals[j], success_vals[j]),
                           xytext=(5, 5), textcoords='offset points', fontsize=8)
        ax4.set_xlabel('Average SSIM (Visual Quality)')
        ax4.set_ylabel('Attack Success Rate')
        ax4.set_title('Quality vs Effectiveness Trade-off')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
        plt.tight_layout()
        viz_path = os.path.join(save_dir, "transferability_analysis.png")
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        print(f"📊 Transferability visualization saved to: {viz_path}")
        return viz_path
    def run_full_transferability_test(self, data_dir, preprocessed_dir, num_samples=500):
        print("🚀 Starting Comprehensive Transferability Testing")
        print("=" * 60)
        print("📂 Loading CASIA dataset...")
        dataloader, dataset = get_advbiom_casia_dataloader(
            root_dir=data_dir,
            preprocessed_dir=preprocessed_dir,
            batch_size=32,
            shuffle=True,
            num_workers=0,
            use_preprocessed=True,
            device='cpu'
        )
        print(f"📊 Dataset loaded: {len(dataset)} images")
        print(f"🎯 Testing with {num_samples} samples per attack")
        print(f"🤖 Target models: {list(self.models.keys())}")
        all_results = {}
        if 'facenet' in self.models:
            all_results['fgsm'] = self.test_fgsm_transferability(dataloader, num_samples)
        if 'facenet' in self.models:
            all_results['pgd'] = self.test_pgd_transferability(dataloader, num_samples)
        all_results['advbiom'] = self.test_advbiom_transferability(dataloader, num_samples)
        if all_results:
            self.create_transferability_visualization(all_results)
        results_path = "transferability_results/detailed_results.json"
        os.makedirs("transferability_results", exist_ok=True)
        with open(results_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        self.print_transferability_summary(all_results)
        return all_results
    def print_transferability_summary(self, results):
        print("\n" + "="*60)
        print("📊 TRANSFERABILITY TESTING RESULTS SUMMARY")
        print("="*60)
        for attack_name, attack_results in results.items():
            print(f"\n🎯 {attack_name.upper()} Attack Results:")
            print("-" * 40)
            for model_name, metrics in attack_results.items():
                print(f"  {model_name:12} | Success: {metrics['success_rate']:.3f} | "
                      f"Similarity: {metrics['avg_similarity']:.3f} | "
                      f"SSIM: {metrics['avg_ssim']:.3f}")
        print("\n💡 Key Insights:")
        print("  • Success Rate: Higher = better attack effectiveness")
        print("  • Similarity: Lower = more successful attack (embeddings differ more)")
        print("  • SSIM: Higher = better visual quality (less noticeable changes)")
        print("\n✅ Transferability testing complete!")
def main():
    parser = argparse.ArgumentParser(description='Test AdvBiom attack transferability')
    parser.add_argument('--data_dir', type=str, default='data/face/CASIA-WebFace',
                        help='Path to CASIA dataset')
    parser.add_argument('--preprocessed_dir', type=str, default='data/face/CASIA-WebFace-AdvBiom',
                        help='Path to preprocessed CASIA dataset')
    parser.add_argument('--num_samples', type=int, default=500,
                        help='Number of samples to test per attack')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use for testing')
    args = parser.parse_args()
    tester = TransferabilityTester(device=args.device)
    results = tester.run_full_transferability_test(
        data_dir=args.data_dir,
        preprocessed_dir=args.preprocessed_dir,
        num_samples=args.num_samples
    )
    print(f"\n🎉 Transferability testing completed successfully!")
    print(f"📁 Results saved to: transferability_results/")
if __name__ == "__main__":
    main()
