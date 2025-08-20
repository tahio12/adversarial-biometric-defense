#!/usr/bin/env python3

import os
import sys
from pathlib import Path
import torch
project_root = Path(__file__).parent
sys.path.append(str(project_root / "src"))
from src.data_preprocessing.advbiom_preprocessing import AdvBiomPreprocessor
from PIL import Image
def test_lfw_preprocessing():
    print("🧪 Testing LFW AdvBiom Preprocessing")
    print("=" * 50)
    lfw_raw_dir = "data/face/LFW/raw"
    possible_dirs = [
        os.path.join(lfw_raw_dir, "lfw-deepfunneled"),
        os.path.join(lfw_raw_dir, "lfw"),
        lfw_raw_dir
    ]
    lfw_dir = None
    for dir_path in possible_dirs:
        if os.path.exists(dir_path):
            subdirs = [d for d in os.listdir(dir_path)
                      if os.path.isdir(os.path.join(dir_path, d))]
            if len(subdirs) > 10:
                lfw_dir = dir_path
                break
    if lfw_dir is None:
        print("❌ LFW dataset not found!")
        print("Expected locations:")
        for dir_path in possible_dirs:
            print(f"   {dir_path}")
        return False
    print(f"✅ Found LFW dataset: {lfw_dir}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🖥️  Using device: {device}")
    try:
        preprocessor = AdvBiomPreprocessor(device=device)
        print("✅ AdvBiom preprocessor initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize preprocessor: {e}")
        return False
    print("\n🔍 Testing on sample images...")
    sample_count = 0
    success_count = 0
    for identity in os.listdir(lfw_dir)[:5]:
        identity_path = os.path.join(lfw_dir, identity)
        if not os.path.isdir(identity_path):
            continue
        print(f"\n📁 Testing identity: {identity}")
        for img_name in os.listdir(identity_path)[:2]:
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img_path = os.path.join(identity_path, img_name)
            sample_count += 1
            try:
                image = Image.open(img_path).convert('RGB')
                print(f"   📸 Original image: {img_name} ({image.size})")
                processed_image = preprocessor.preprocess_image(image)
                if processed_image is not None:
                    print(f"   ✅ Processed successfully: {processed_image.size}")
                    success_count += 1
                else:
                    print(f"   ❌ Preprocessing failed: {img_name}")
            except Exception as e:
                print(f"   ❌ Error processing {img_name}: {str(e)}")
    print(f"\n📊 Test Results:")
    print(f"   Samples tested: {sample_count}")
    print(f"   Successful: {success_count}")
    print(f"   Success rate: {(success_count/sample_count*100):.1f}%" if sample_count > 0 else "N/A")
    if success_count > 0:
        print("✅ LFW preprocessing test PASSED!")
        print("Ready to run full preprocessing with: python preprocess_lfw_advbiom.py")
        return True
    else:
        print("❌ LFW preprocessing test FAILED!")
        return False
if __name__ == "__main__":
    test_lfw_preprocessing()
