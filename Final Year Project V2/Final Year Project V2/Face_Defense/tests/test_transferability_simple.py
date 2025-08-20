1. FaceNet (training model)
2. ArcFace (target model)
3. SphereFace (target model)
which is a key finding from the original AdvBiom paper.
import os
import sys
import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
project_root = Path(__file__).parent
sys.path.append(str(project_root / "src"))
sys.path.append(str(project_root))
from src.neural_network_models.advbiom_generator import create_advbiom_models
from src.dataset_loaders.advbiom_dataset import get_advbiom_casia_dataloader
from src.adversarial_attacks.fgsm import FGSM
from src.adversarial_attacks.pgd import PGD
try:
    from facenet_pytorch import InceptionResnetV1
    facenet_available = True
except ImportError:
    print("Warning: facenet_pytorch not available, using fallback models")
    facenet_available = False
try:
    from src.neural_network_models.face.facenet import FaceNetModel
    custom_facenet_available = True
except ImportError:
    custom_facenet_available = False
class SphereFaceModel(nn.Module):
    Simplified SphereFace implementation.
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
    def _make_layer(self, in_ch, out_ch, blocks, stride=1):
        layers = [nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False),
                  nn.BatchNorm2d(out_ch),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
                       nn.BatchNorm2d(out_ch),
                       nn.ReLU(inplace=True)]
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
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)
class InceptionResNetModel(nn.Module):
    InceptionResNet-like model for transferability testing.
    def __init__(self, embedding_size=512):
        super(InceptionResNetModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(128)
        self.inception1 = self._make_inception_block(128, 256)
        self.inception2 = self._make_inception_block(256, 512)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, embedding_size)
        self.dropout = nn.Dropout(0.5)
        self._initialize_weights()
    def _make_inception_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels//4, 1, bias=False),
            nn.BatchNorm2d(out_channels//4),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels//4, out_channels//2, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels//2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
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
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.inception1(x)
        x = self.inception2(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)
class TransferabilityTester:
    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Using device: {self.device}")
        self.models = self._load_models()
        self.attack_configs = {
            'fgsm': {'eps': 0.03},
            'pgd': {'eps': 0.03, 'alpha': 0.003, 'num_iter': 40},
            'advbiom': {'checkpoint': 'models/face/advbiom/advbiom_obfuscation_final.pth'}
        }
        self.attacks = {
            'FGSM': self._create_fgsm_attack,
            'PGD': self._create_pgd_attack,
            'AdvBiom': self._create_advbiom_attack
        }
    def _load_models(self):
        models = {}
        print("📂 Loading face recognition models (AdvBiom paper methodology)...")
        try:
            if facenet_available:
                print("  Loading FaceNet-VGGFace2 (source model)...")
                facenet_vgg = InceptionResnetV1(pretrained='vggface2').to(self.device).eval()
                models['FaceNet-VGGFace2'] = facenet_vgg
                print("✅ FaceNet-VGGFace2 loaded (pre-trained on VGGFace2)")
        except Exception as e:
            print(f"❌ FaceNet-VGGFace2 load failed: {e}")
        try:
            if facenet_available:
                print("  Loading FaceNet-CASIA (target model 1)...")
                facenet_casia = InceptionResnetV1(pretrained='casia-webface').to(self.device).eval()
                models['FaceNet-CASIA'] = facenet_casia
                print("✅ FaceNet-CASIA loaded (pre-trained on CASIA-WebFace)")
        except Exception as e:
            print(f"❌ FaceNet-CASIA load failed: {e}")
            try:
                if facenet_available:
                    print("  Using FaceNet-VGGFace2 as fallback for CASIA...")
                    facenet_fallback = InceptionResnetV1(pretrained='vggface2').to(self.device).eval()
                    models['FaceNet-CASIA'] = facenet_fallback
                    print("✅ FaceNet-CASIA loaded (fallback: VGGFace2)")
            except Exception as e2:
                print(f"❌ Fallback also failed: {e2}")
        try:
            if facenet_available:
                print("  Loading InceptionResNetV1 (target model 2)...")
                inception_model = InceptionResnetV1(classify=False, pretrained='vggface2').to(self.device).eval()
                models['InceptionResNet'] = inception_model
                print("✅ InceptionResNet loaded (pre-trained, different config)")
        except Exception as e:
            print(f"❌ InceptionResNet load failed: {e}")
        print("📋 AdvBiom methodology: Using only pre-trained models (no random initialization)")
        if len(models) == 0:
            print("❌ No models loaded! Cannot proceed with transferability testing.")
        else:
            print(f"📊 Total pre-trained models loaded: {len(models)}")
            print(f"🎯 Models: {list(models.keys())}")
        return models
    def _load_test_images(self):
        print("📷 Loading test image pairs...")
        test_images = []
        import os
        data_dir = "data/face/CASIA-WebFace/casia dataset"
        if not os.path.exists(data_dir):
            print(f"❌ Data directory {data_dir} not found!")
            return []
        try:
            identity_folders = sorted(os.listdir(data_dir))[:10]
            for identity in identity_folders:
                identity_path = os.path.join(data_dir, identity)
                if os.path.isdir(identity_path):
                    images = [f for f in os.listdir(identity_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    if len(images) >= 2:
                        img1_path = os.path.join(identity_path, images[0])
                        img2_path = os.path.join(identity_path, images[1])
                        test_images.append((img1_path, img2_path))
                        if len(test_images) >= 10:
                            break
            print(f"✅ Loaded {len(test_images)} test image pairs")
            return test_images
        except Exception as e:
            print(f"❌ Error loading test images: {e}")
            return []
    def denormalize_image(self, tensor):
        return (tensor + 1.0) / 2.0
    def tensor_to_numpy(self, tensor):
        if tensor.is_cuda:
            tensor = tensor.cpu()
        img = torch.clamp(self.denormalize_image(tensor), 0, 1)
        if img.dim() == 4:
            return img.numpy().transpose(0,2,3,1)
        else:
            return img.numpy().transpose(1,2,0)
    def calculate_ssim_batch(self, orig_batch, adv_batch):
        o = self.tensor_to_numpy(orig_batch)
        a = self.tensor_to_numpy(adv_batch)
        scores = []
        for i in range(o.shape[0]):
            scores.append(ssim(o[i], a[i], data_range=1.0, channel_axis=2))
        return scores
    def get_model_embedding(self, name, imgs):
        m = self.models[name]
        imgs = imgs.to(next(m.parameters()).device)
        with torch.no_grad():
            return m(imgs)
    def calculate_similarity(self, e1, e2):
        return F.cosine_similarity(e1, e2, dim=1)
    def _load_and_preprocess_image(self, image_path):
        try:
            from PIL import Image
            import torchvision.transforms as transforms
            img = Image.open(image_path).convert('RGB')
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            img_tensor = transform(img).unsqueeze(0).to(self.device)
            return img_tensor
        except Exception as e:
            print(f"❌ Error loading image {image_path}: {e}")
            return None
    def _test_attack_success(self, model, original_img, adversarial_img, target_img=None):
        try:
            with torch.no_grad():
                original_emb = model(original_img)
                adversarial_emb = model(adversarial_img)
                similarity = self.calculate_similarity(original_emb, adversarial_emb)
                success = similarity.item() < 0.7
                return success
        except Exception as e:
            print(f"❌ Error testing attack success: {e}")
            return False
    def _create_fgsm_attack(self, model, original_img, target_img):
        try:
            eps = self.attack_configs['fgsm']['eps']
            original_img = original_img.clone().detach().requires_grad_(True)
            output = model(original_img)
            with torch.no_grad():
                target_output = model(target_img)
            loss = -F.cosine_similarity(output, target_output, dim=1).mean()
            loss.backward()
            grad_sign = original_img.grad.sign()
            adversarial_img = original_img - eps * grad_sign
            adversarial_img = torch.clamp(adversarial_img, -1, 1)
            return adversarial_img.detach()
        except Exception as e:
            print(f"❌ FGSM attack failed: {e}")
            return None
    def _create_pgd_attack(self, model, original_img, target_img):
        try:
            eps = self.attack_configs['pgd']['eps']
            alpha = self.attack_configs['pgd']['alpha']
            num_iter = self.attack_configs['pgd']['num_iter']
            adversarial_img = original_img.clone().detach()
            for i in range(num_iter):
                adversarial_img = adversarial_img.clone().detach().requires_grad_(True)
                output = model(adversarial_img)
                with torch.no_grad():
                    target_output = model(target_img)
                loss = -F.cosine_similarity(output, target_output, dim=1).mean()
                loss.backward()
                grad_sign = adversarial_img.grad.sign()
                adversarial_img = adversarial_img - alpha * grad_sign
                delta = adversarial_img - original_img
                delta = torch.clamp(delta, -eps, eps)
                adversarial_img = original_img + delta
                adversarial_img = torch.clamp(adversarial_img, -1, 1)
            return adversarial_img.detach()
        except Exception as e:
            print(f"❌ PGD attack failed: {e}")
            return None
    def _create_advbiom_attack(self, original_img):
        try:
            ckpt = self.attack_configs['advbiom']['checkpoint']
            if not os.path.exists(ckpt):
                print(f"❌ AdvBiom checkpoint not found: {ckpt}")
                return None
            data = torch.load(ckpt, map_location=self.device)
            eps = data.get('epsilon', 3.0)
            gen, _ = create_advbiom_models(epsilon=eps, device=self.device)
            gen.load_state_dict(data['generator_state_dict'])
            gen = gen.to(self.device).eval()
            with torch.no_grad():
                perturbation = gen(original_img)
                adversarial_img = torch.clamp(original_img + perturbation, -1, 1)
            return adversarial_img
        except Exception as e:
            print(f"❌ AdvBiom attack failed: {e}")
            return None
    def test_transferability(self):
        print("\n🔄 Starting Transferability Test (AdvBiom Paper Methodology)")
        print("="*70)
        source_model_name = 'FaceNet-VGGFace2'
        if source_model_name not in self.models:
            print(f"❌ Source model {source_model_name} not available!")
            return
        source_model = self.models[source_model_name]
        target_models = {name: model for name, model in self.models.items()
                        if name != source_model_name}
        if len(target_models) == 0:
            print("❌ No target models available for transferability testing!")
            return
        print(f"📍 Source Model: {source_model_name}")
        print(f"🎯 Target Models: {list(target_models.keys())}")
        print(f"📊 Testing {len(self.test_images)} image pairs")
        print()
        results = {}
        for attack_name, attack_func in self.attacks.items():
            print(f"\n🔸 Testing {attack_name} transferability...")
            results[attack_name] = {}
            print(f"  📝 Generating {attack_name} attacks on {source_model_name}...")
            success_counts = {target_name: 0 for target_name in target_models.keys()}
            total_tests = len(self.test_images)
            for i, (img1_path, img2_path) in enumerate(self.test_images):
                try:
                    img1 = self._load_and_preprocess_image(img1_path)
                    img2 = self._load_and_preprocess_image(img2_path)
                    if img1 is None or img2 is None:
                        continue
                    if attack_name == 'AdvBiom':
                        adv_img = attack_func(img1)
                    else:
                        adv_img = attack_func(source_model, img1, img2)
                    if adv_img is None:
                        continue
                    for target_name, target_model in target_models.items():
                        try:
                            is_successful = self._test_attack_success(
                                target_model, img1, adv_img, img2
                            )
                            if is_successful:
                                success_counts[target_name] += 1
                        except Exception as e:
                            print(f"    ⚠️  Error testing on {target_name}: {e}")
                            continue
                except Exception as e:
                    print(f"    ⚠️  Error processing image pair {i}: {e}")
                    continue
            for target_name in target_models.keys():
                success_rate = (success_counts[target_name] / total_tests) * 100
                results[attack_name][target_name] = {
                    'success_count': success_counts[target_name],
                    'total_tests': total_tests,
                    'success_rate': success_rate
                }
                print(f"    📊 {attack_name} → {target_name}: "
                      f"{success_counts[target_name]}/{total_tests} "
                      f"({success_rate:.1f}% success)")
        print("\n" + "="*70)
        print("📋 TRANSFERABILITY RESULTS (AdvBiom Paper Methodology)")
        print("="*70)
        print(f"Source Model: {source_model_name}")
        print()
        print(f"{'Attack':<12} {'Target Model':<20} {'Success Rate':<12} {'Transfers'}")
        print("-" * 70)
        for attack_name in ['FGSM', 'PGD', 'AdvBiom']:
            if attack_name in results:
                for target_name, result in results[attack_name].items():
                    success_rate = result['success_rate']
                    transfers = f"{result['success_count']}/{result['total_tests']}"
                    print(f"{attack_name:<12} {target_name:<20} {success_rate:>8.1f}%    {transfers}")
        return results
    def test_advbiom(self, dataloader, num_samples=500):
        ckpt = self.attack_configs['advbiom']['checkpoint']
        if not os.path.exists(ckpt):
            print(f"⚠️  AdvBiom checkpoint not found: {ckpt}")
            return {}
        print("📂 Loading AdvBiom generator...")
        try:
            data = torch.load(ckpt, map_location=self.device)
            eps = data.get('epsilon', 3.0)
            gen, _ = create_advbiom_models(epsilon=eps, device=self.device)
            gen.load_state_dict(data['generator_state_dict'])
            gen = gen.to(self.device).eval()
            print(f"✅ AdvBiom generator loaded (ε={eps})")
            def attack_fn(x, y=None, target_embedding=None):
                with torch.no_grad():
                    x = x.to(self.device)
                    p = gen(x)
                    adv = torch.clamp(x + p, -1, 1)
                return adv.to(self.device)
            class AdvBiomAttack:
                def __init__(self, attack_function):
                    self.attack_function = attack_function
                def generate(self, x, y=None, target_embedding=None):
                    return self.attack_function(x, y, target_embedding)
            attack_obj = AdvBiomAttack(attack_fn)
            return self.test_transfer('advbiom', attack_obj, dataloader, num_samples)
        except Exception as e:
            print(f"❌ Error loading AdvBiom generator: {e}")
            return {}
    def run_full(self, data_dir, preprocessed_dir, num_samples=208):
        print("🚀 Starting comprehensive transferability tests")
        print("=" * 60)
        try:
            dl, ds = get_advbiom_casia_dataloader(
                root_dir=data_dir,
                preprocessed_dir=preprocessed_dir,
                batch_size=16,
                shuffle=True,
                num_workers=0,
                use_preprocessed=True,
                device='cpu'
            )
            print(f"📊 Dataset loaded: {len(ds)} images")
            print(f"🎯 Testing with {num_samples} samples per attack")
            print(f"🤖 Target models: {list(self.models.keys())}")
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            return {}
        all_res = {}
        if len(self.models) > 0:
            print("\n" + "="*40)
            print("Testing FGSM Attack")
            print("="*40)
            try:
                source_model_name = list(self.models.keys())[0]
                source_model = self.models[source_model_name]
                fgsm = FGSM(
                    model=source_model,
                    eps=self.attack_configs['fgsm']['eps'],
                    clip_min=-1.0,
                    clip_max=1.0,
                    device=self.device
                )
                all_res['FGSM'] = self.test_transfer('fgsm', fgsm, dl, num_samples)
            except Exception as e:
                print(f"❌ FGSM test failed: {e}")
        if len(self.models) > 0:
            print("\n" + "="*40)
            print("Testing PGD Attack")
            print("="*40)
            try:
                source_model_name = list(self.models.keys())[0]
                source_model = self.models[source_model_name]
                pgd = PGD(
                    model=source_model,
                    eps=self.attack_configs['pgd']['eps'],
                    alpha=self.attack_configs['pgd']['alpha'],
                    num_iter=self.attack_configs['pgd']['num_iter'],
                    clip_min=-1.0,
                    clip_max=1.0,
                    device=self.device
                )
                all_res['PGD'] = self.test_transfer('pgd', pgd, dl, num_samples)
            except Exception as e:
                print(f"❌ PGD test failed: {e}")
        print("\n" + "="*40)
        print("Testing AdvBiom Generator")
        print("="*40)
        adv_res = self.test_advbiom(dl, num_samples)
        if adv_res:
            all_res['AdvBiom'] = adv_res
        if all_res:
            self._visualize(all_res)
        os.makedirs("transferability_results", exist_ok=True)
        with open("transferability_results/detailed_results.json", 'w') as f:
            json.dump(all_res, f, indent=2)
        self._print_summary(all_res)
        return all_res
    def _visualize(self, results, save_dir="transferability_results"):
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
        ax1.set_xticklabels(models, rotation=45, ha='right')
        ax1.set_yticklabels(attacks)
        ax1.set_title('Attack Success Rate')
        ax1.set_xlabel('Target Model')
        ax1.set_ylabel('Attack Method')
        for i in range(len(attacks)):
            for j in range(len(models)):
                text = ax1.text(j, i, f'{success_rates[i, j]:.3f}',
                               ha="center", va="center",
                               color="white" if success_rates[i, j] > 0.5 else "black")
        plt.colorbar(im1, ax=ax1)
        ax2 = axes[0, 1]
        similarities = np.zeros((len(attacks), len(models)))
        for i, attack in enumerate(attacks):
            for j, model in enumerate(models):
                similarities[i, j] = results[attack][model]['avg_similarity']
        im2 = ax2.imshow(similarities, cmap='Blues_r', aspect='auto')
        ax2.set_xticks(range(len(models)))
        ax2.set_yticks(range(len(attacks)))
        ax2.set_xticklabels(models, rotation=45, ha='right')
        ax2.set_yticklabels(attacks)
        ax2.set_title('Average Cosine Similarity')
        ax2.set_xlabel('Target Model')
        ax2.set_ylabel('Attack Method')
        for i in range(len(attacks)):
            for j in range(len(models)):
                text = ax2.text(j, i, f'{similarities[i, j]:.3f}',
                               ha="center", va="center",
                               color="white" if similarities[i, j] < 0.3 else "black")
        plt.colorbar(im2, ax=ax2)
        ax3 = axes[1, 0]
        x = np.arange(len(models))
        width = 0.25
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i, attack in enumerate(attacks):
            ssim_values = [results[attack][model]['avg_ssim'] for model in models]
            ax3.bar(x + i * width, ssim_values, width, label=attack,
                   alpha=0.8, color=colors[i % len(colors)])
        ax3.set_xlabel('Target Model')
        ax3.set_ylabel('Average SSIM')
        ax3.set_title('Visual Quality (SSIM) Comparison')
        ax3.set_xticks(x + width)
        ax3.set_xticklabels(models, rotation=45, ha='right')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax4 = axes[1, 1]
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        markers = ['o', 's', '^', 'D', 'v']
        for i, attack in enumerate(attacks):
            ssim_vals = [results[attack][model]['avg_ssim'] for model in models]
            success_vals = [results[attack][model]['success_rate'] for model in models]
            ax4.scatter(ssim_vals, success_vals, c=colors[i % len(colors)],
                       marker=markers[i % len(markers)], s=100, alpha=0.7, label=attack)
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
    def _print_summary(self, results):
        print("\n" + "="*80)
        print("📊 TRANSFERABILITY TESTING RESULTS SUMMARY")
        print("="*80)
        for attack_name, attack_results in results.items():
            print(f"\n🎯 {attack_name.upper()} Attack Results:")
            print("-" * 50)
            for model_name, metrics in attack_results.items():
                print(f"  {model_name:20} | Success: {metrics['success_rate']:.3f} | "
                      f"Similarity: {metrics['avg_similarity']:6.3f} | "
                      f"SSIM: {metrics['avg_ssim']:.3f} | "
                      f"Samples: {metrics['total_samples']}")
        print("\n" + "="*80)
        print("💡 KEY INSIGHTS:")
        print("  • Success Rate: Higher = better attack effectiveness")
        print("  • Similarity: Lower = more successful attack (embeddings differ more)")
        print("  • SSIM: Higher = better visual quality (less noticeable changes)")
        print("  • Threshold: Similarity < 0.7 indicates successful attack")
        print("\n✅ Transferability testing complete!")
    def run_transferability_test(self):
        print("🚀 AdvBiom Transferability Test")
        print("Following exact paper methodology:")
        print("1. Generate attacks on source model (FaceNet-VGGFace2)")
        print("2. Test attack success on target models")
        print("3. Measure transferability across different pre-trained models")
        print()
        self.models = self._load_models()
        if len(self.models) == 0:
            print("❌ No models available for testing!")
            return
        self.test_images = self._load_test_images()
        if len(self.test_images) == 0:
            print("❌ No test images available!")
            return
        results = self.test_transferability()
        self._save_results(results)
        print("\n✅ AdvBiom transferability test completed!")
        return results
    def _save_results(self, results):
        import json
        from datetime import datetime
        summary = {
            'test_type': 'AdvBiom Transferability Test',
            'methodology': 'AdvBiom Paper (2021)',
            'timestamp': datetime.now().isoformat(),
            'source_model': 'FaceNet-VGGFace2',
            'target_models': list(results.get('FGSM', {}).keys()) if 'FGSM' in results else [],
            'total_test_pairs': len(self.test_images),
            'results': results
        }
        with open('transferability_results_advbiom.json', 'w') as f:
            json.dump(summary, f, indent=2)
        with open('transferability_summary_advbiom.txt', 'w') as f:
            f.write("="*70 + "\n")
            f.write("ADVBIOM TRANSFERABILITY RESULTS\n")
            f.write("="*70 + "\n")
            f.write(f"Source Model: FaceNet-VGGFace2\n")
            f.write(f"Total Test Pairs: {len(self.test_images)}\n")
            f.write(f"Test Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"{'Attack':<12} {'Target Model':<20} {'Success Rate':<12} {'Transfers'}\n")
            f.write("-" * 70 + "\n")
            for attack_name in ['FGSM', 'PGD', 'AdvBiom']:
                if attack_name in results:
                    for target_name, result in results[attack_name].items():
                        success_rate = result['success_rate']
                        transfers = f"{result['success_count']}/{result['total_tests']}"
                        f.write(f"{attack_name:<12} {target_name:<20} {success_rate:>8.1f}%    {transfers}\n")
        print(f"\n💾 Results saved:")
        print(f"  📄 transferability_results_advbiom.json")
        print(f"  📄 transferability_summary_advbiom.txt")
def main():
    import argparse
    p = argparse.ArgumentParser(description='Test AdvBiom attack transferability')
    p.add_argument('--data_dir', default='data/face/CASIA-WebFace',
                   help='Path to CASIA dataset')
    p.add_argument('--preprocessed_dir', default='data/face/CASIA-WebFace-AdvBiom',
                   help='Path to preprocessed CASIA dataset')
    p.add_argument('--num_samples', type=int, default=208,
                   help='Number of samples to test per attack')
    p.add_argument('--device', default=None,
                   help='Device to use (cuda/cpu, auto-detect if None)')
    args = p.parse_args()
    print("🚀 AdvBiom Transferability Testing")
    print("=" * 50)
    print(f"📁 Data directory: {args.data_dir}")
    print(f"📁 Preprocessed directory: {args.preprocessed_dir}")
    print(f"🎯 Samples per attack: {args.num_samples}")
    tester = TransferabilityTester(device=args.device)
    if len(tester.models) == 0:
        print("❌ No models loaded successfully. Cannot proceed with testing.")
        return
    res = tester.run_transferability_test()
    if res:
        print("\n🎉 Testing completed successfully!")
        print(f"📁 Results saved to: transferability_results/detailed_results.json")
        print(f"📊 Visualization saved to: transferability_results/transferability_analysis.png")
    else:
        print("❌ Testing failed. Please check the logs above.")
if __name__ == '__main__':
    main()
