#!/usr/bin/env python3

import sys
import traceback
from pathlib import Path
def test_imports():
    print("🔍 Testing imports...")
    required_packages = [
        ('torch', 'PyTorch'),
        ('torchvision', 'TorchVision'),
        ('facenet_pytorch', 'FaceNet PyTorch'),
        ('PIL', 'Pillow'),
        ('numpy', 'NumPy'),
        ('tqdm', 'TQDM'),
        ('tensorboard', 'TensorBoard')
    ]
    failed_imports = []
    for package, description in required_packages:
        try:
            __import__(package)
            print(f"  ✅ {description}")
        except ImportError as e:
            print(f"  ❌ {description}: {e}")
            failed_imports.append(package)
    if failed_imports:
        print(f"\n⚠ Missing packages: {', '.join(failed_imports)}")
        print("Install missing packages with:")
        print("conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia")
        print("pip install facenet-pytorch pillow numpy tqdm tensorboard")
        return False
    print("✅ All required packages are available!")
    return True
def test_cuda():
    print("\n🔍 Testing CUDA...")
    try:
        import torch
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            current_device = torch.cuda.current_device()
            device_name = torch.cuda.get_device_name(current_device)
            print(f"  ✅ CUDA available with {device_count} device(s)")
            print(f"  🎮 Current device: {device_name}")
            x = torch.randn(2, 3).cuda()
            y = x * 2
            print(f"  ✅ GPU tensor operations working")
            return True
        else:
            print("  ⚠ CUDA not available, will use CPU")
            return True
    except Exception as e:
        print(f"  ❌ CUDA test failed: {e}")
        return False
def test_facenet_model():
    print("\n🔍 Testing FaceNet model...")
    try:
        project_root = Path(__file__).parent.parent.parent
        facenet_path = project_root / 'models' / 'face' / 'facenet_best.pt'
        if not facenet_path.exists():
            facenet_path = project_root / 'models' / 'face' / 'facenet_final.pt'
        if not facenet_path.exists():
            print(f"  ❌ FaceNet model not found at expected paths")
            print(f"    Expected: {project_root / 'models' / 'face' / 'facenet_best.pt'}")
            print(f"    Or: {project_root / 'models' / 'face' / 'facenet_final.pt'}")
            return False
        import torch
        from facenet_pytorch import InceptionResnetV1
        model = InceptionResnetV1(pretrained=None)
        ckpt = torch.load(facenet_path, map_location='cpu')
        state_dict = ckpt.get('state_dict', ckpt)
        model.load_state_dict(state_dict, strict=False)
        print(f"  ✅ FaceNet model loaded successfully from {facenet_path.name}")
        print(f"  📁 Model size: {facenet_path.stat().st_size / (1024*1024):.1f} MB")
        return True
    except Exception as e:
        print(f"  ❌ FaceNet model test failed: {e}")
        traceback.print_exc()
        return False
def test_datasets():
    print("\n🔍 Testing datasets...")
    project_root = Path(__file__).parent.parent.parent
    benign_paths = [
        project_root / 'data' / 'face' / 'CASIA-WebFace',
        project_root / 'data' / 'defense_dataset'
    ]
    benign_found = False
    for path in benign_paths:
        if path.exists() and any(path.rglob('*.png')) or any(path.rglob('*.jpg')):
            print(f"  ✅ Benign dataset found: {path.relative_to(project_root)}")
            benign_found = True
            break
    if not benign_found:
        print(f"  ⚠ No benign datasets found in expected locations")
        for path in benign_paths:
            print(f"    Checked: {path}")
    defense_dataset_dir = project_root / 'data' / 'defense_dataset'
    attack_types = ['Advbiom', 'fgsm', 'pgd', 'cw', 'deepfool']
    found_attacks = []
    if defense_dataset_dir.exists():
        for attack in attack_types:
            attack_dir = defense_dataset_dir / attack
            if attack_dir.exists():
                adv_files = list(attack_dir.rglob('*_adv.png'))
                if adv_files:
                    found_attacks.append(attack)
                    print(f"  ✅ Adversarial dataset ({attack}): {len(adv_files)} files")
    if not found_attacks:
        print(f"  ⚠ No adversarial datasets found")
        print(f"    Checked: {defense_dataset_dir}")
    return benign_found and len(found_attacks) > 0
def test_hybrid_defense_import():
    print("\n🔍 Testing hybrid defense module...")
    try:
        sys.path.append(str(Path(__file__).parent))
        from hybrid_face_defense import HybridAdvBiomDefense, EnhancedTripletDataset, HybridLoss
        print("  ✅ Hybrid defense classes imported successfully")
        model = HybridAdvBiomDefense(facenet_path=None)
        print("  ✅ HybridAdvBiomDefense model can be instantiated")
        return True
    except Exception as e:
        print(f"  ❌ Hybrid defense import failed: {e}")
        traceback.print_exc()
        return False
def main():
    print("🧪 HYBRID DEFENSE SETUP TEST")
    print("=" * 50)
    tests = [
        ("Package imports", test_imports),
        ("CUDA availability", test_cuda),
        ("FaceNet model", test_facenet_model),
        ("Dataset availability", test_datasets),
        ("Hybrid defense module", test_hybrid_defense_import)
    ]
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"  ❌ Test '{test_name}' crashed: {e}")
            results.append((test_name, False))
    print("\n" + "=" * 50)
    print("📊 TEST SUMMARY")
    print("=" * 50)
    passed = sum(1 for _, result in results if result)
    total = len(results)
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
    print(f"\nOverall: {passed}/{total} tests passed")
    if passed == total:
        print("\n🎉 All tests passed! You're ready to train the hybrid defense model.")
        print("\nTo start training, run:")
        print("python run_hybrid_defense.py")
        print("\nOr with custom parameters:")
        print("python run_hybrid_defense.py --batch-size 8 --epochs 10 --attacks Advbiom pgd")
    else:
        print(f"\n⚠ {total - passed} test(s) failed. Please resolve the issues before training.")
if __name__ == "__main__":
    main()
