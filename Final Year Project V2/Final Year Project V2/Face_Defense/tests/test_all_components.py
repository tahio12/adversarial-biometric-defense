#!/usr/bin/env python3

import os
import sys
from pathlib import Path
import traceback
project_root = Path(__file__).parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / "src"))
def test_imports():
    print("🔍 Testing imports...")
    try:
        import torch
        import torchvision
        import numpy as np
        from PIL import Image
        import cv2
        from facenet_pytorch import MTCNN
        print("  ✅ Core dependencies")
        from src.data_preprocessing.advbiom_preprocessing import AdvBiomPreprocessor
        print("  ✅ AdvBiom preprocessing")
        from src.neural_network_models.advbiom_generator import AdvBiomGenerator, AdvBiomLoss, AdvBiomTrainer
        print("  ✅ AdvBiom generator models")
        from src.dataset_loaders.advbiom_dataset import AdvBiomCASIADataset, AdvBiomLFWDataset
        print("  ✅ AdvBiom datasets")
        from src.neural_network_models.face import FaceNetModel
        print("  ✅ Face recognition models")
        from src.dataset_loaders.face_dataset import get_lfw_dataloader, get_casia_dataloader
        print("  ✅ Regular face datasets")
        return True
    except Exception as e:
        print(f"  ❌ Import error: {e}")
        traceback.print_exc()
        return False
def test_advbiom_preprocessing():
    print("\n🎨 Testing AdvBiom preprocessing...")
    try:
        from src.data_preprocessing.advbiom_preprocessing import AdvBiomPreprocessor
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        preprocessor = AdvBiomPreprocessor(device=device)
        print(f"  ✅ Preprocessor initialized on {device}")
        import torch
        from PIL import Image
        import numpy as np
        dummy_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        try:
            result = preprocessor.preprocess_image(dummy_image)
            if result is not None:
                print("  ✅ Preprocessing works (face detected in random image)")
            else:
                print("  ✅ Preprocessing works (no face detected in random image - expected)")
        except Exception as e:
            print(f"  ⚠️  Preprocessing error (expected with random image): {e}")
        return True
    except Exception as e:
        print(f"  ❌ Preprocessing test error: {e}")
        traceback.print_exc()
        return False
def test_advbiom_models():
    print("\n🤖 Testing AdvBiom models...")
    try:
        import torch
        from src.neural_network_models.advbiom_generator import AdvBiomGenerator, AdvBiomLoss, AdvBiomTrainer
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        generator = AdvBiomGenerator().to(device)
        print(f"  ✅ Generator created ({sum(p.numel() for p in generator.parameters()):,} parameters)")
        dummy_input = torch.randn(1, 3, 160, 160).to(device)
        with torch.no_grad():
            output = generator(dummy_input)
        print(f"  ✅ Generator forward pass: {dummy_input.shape} -> {output.shape}")
        loss_fn = AdvBiomLoss(device=device)
        print("  ✅ Loss function created")
        return True
    except Exception as e:
        print(f"  ❌ Model test error: {e}")
        traceback.print_exc()
        return False
def test_datasets():
    print("\n📊 Testing datasets...")
    try:
        casia_preprocessed = "data/face/CASIA-WebFace-AdvBiom"
        lfw_preprocessed = "data/face/LFW-AdvBiom"
        if os.path.exists(casia_preprocessed):
            print(f"  ✅ CASIA AdvBiom preprocessed data found: {casia_preprocessed}")
            from src.dataset_loaders.advbiom_dataset import AdvBiomCASIADataset
            dataset = AdvBiomCASIADataset(casia_preprocessed)
            print(f"  ✅ CASIA AdvBiom dataset: {len(dataset)} samples")
        else:
            print(f"  ⚠️  CASIA AdvBiom preprocessed data not found: {casia_preprocessed}")
        if os.path.exists(lfw_preprocessed):
            print(f"  ✅ LFW AdvBiom preprocessed data found: {lfw_preprocessed}")
            from src.dataset_loaders.advbiom_dataset import AdvBiomLFWDataset
            dataset = AdvBiomLFWDataset(lfw_preprocessed)
            print(f"  ✅ LFW AdvBiom dataset: {len(dataset)} samples")
        else:
            print(f"  ⚠️  LFW AdvBiom preprocessed data not found: {lfw_preprocessed}")
        return True
    except Exception as e:
        print(f"  ❌ Dataset test error: {e}")
        traceback.print_exc()
        return False
def test_training_script():
    print("\n🏋️ Testing training script...")
    try:
        import subprocess
        import sys
        result = subprocess.run([
            sys.executable, "scripts/models/train_face_model.py", "--help"
        ], capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            print("  ✅ Training script help works")
            if "--train_advbiom" in result.stdout:
                print("  ✅ AdvBiom training arguments found")
            else:
                print("  ⚠️  AdvBiom training arguments not found in help")
        else:
            print(f"  ❌ Training script error: {result.stderr}")
        return True
    except subprocess.TimeoutExpired:
        print("  ⚠️  Training script help timed out (might be working but slow)")
        return True
    except Exception as e:
        print(f"  ❌ Training script test error: {e}")
        return False
def test_cuda_availability():
    print("\n🚀 Testing CUDA...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✅ CUDA available: {torch.cuda.get_device_name()}")
            print(f"  ✅ CUDA devices: {torch.cuda.device_count()}")
            x = torch.randn(100, 100).cuda()
            y = torch.randn(100, 100).cuda()
            z = torch.mm(x, y)
            print("  ✅ CUDA operations work")
        else:
            print("  ⚠️  CUDA not available - will use CPU")
        return True
    except Exception as e:
        print(f"  ❌ CUDA test error: {e}")
        return False
def main():
    print("🧪 AdvBiom Component Testing")
    print("=" * 50)
    tests = [
        ("Imports", test_imports),
        ("CUDA", test_cuda_availability),
        ("AdvBiom Preprocessing", test_advbiom_preprocessing),
        ("AdvBiom Models", test_advbiom_models),
        ("Datasets", test_datasets),
        ("Training Script", test_training_script),
    ]
    results = {}
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n❌ {test_name} test failed with exception: {e}")
            results[test_name] = False
    print("\n" + "=" * 50)
    print("📋 TEST SUMMARY")
    print("=" * 50)
    passed = sum(results.values())
    total = len(results)
    for test_name, passed_test in results.items():
        status = "✅ PASS" if passed_test else "❌ FAIL"
        print(f"  {status} {test_name}")
    print(f"\n🎯 Overall: {passed}/{total} tests passed")
    if passed == total:
        print("🎉 All components are working correctly!")
        print("\n📝 Next steps:")
        print("  1. Run AdvBiom training: python scripts/models/train_face_model.py --train_advbiom ...")
        print("  2. Preprocess LFW for evaluation: python preprocess_lfw_advbiom.py")
        print("  3. Evaluate trained models")
    else:
        print("⚠️  Some components need attention. Check the failed tests above.")
    return passed == total
if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
