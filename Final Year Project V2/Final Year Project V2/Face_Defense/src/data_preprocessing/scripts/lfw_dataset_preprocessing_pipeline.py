1. MTCNN face detection with 5 landmarks (two eyes, nose, two mouth corners)
4. Normalization: (pixel - 127.5) / 128
5. Filter to identities with ≥2 images (target: 1,680 subjects from 5,749 total)
6. Remove any overlapping subjects with CASIA-WebFace (84 subjects as per paper)
Expected Output:
- Target: 9,614 images from 1,680 subjects (as mentioned in AdvBiom paper)
- Filtered LFW dataset ready for adversarial attack evaluation
Usage:
    python preprocess_lfw_advbiom.py
import os
import sys
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
from facenet_pytorch import MTCNN
from tqdm import tqdm
import cv2
from pathlib import Path
import json
import shutil
from collections import defaultdict, Counter
from typing import Optional, Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')
project_root = Path(__file__).parent
sys.path.append(str(project_root / "src"))
from src.data_preprocessing.advbiom_preprocessing import AdvBiomPreprocessor
class LFWAdvBiomProcessor:
    LFW dataset processor following exact AdvBiom paper specifications.
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        Initialize the LFW AdvBiom processor.
        Args:
            device: Device to run MTCNN on ('cuda' or 'cpu')
        self.device = device
        self.preprocessor = AdvBiomPreprocessor(device=device)
        self.target_size = (160, 160)
        self.min_images_per_identity = 2
        self.stats = {
            'total_identities': 0,
            'total_images': 0,
            'filtered_identities': 0,
            'filtered_images': 0,
            'processed_images': 0,
            'failed_images': 0,
            'overlapping_subjects': 0
        }
        print(f"LFW AdvBiom processor initialized on device: {device}")
    def load_casia_identities(self, casia_dir: str) -> set:
        Load CASIA-WebFace identities to identify overlapping subjects.
        Args:
            casia_dir: Path to CASIA-WebFace dataset
        Returns:
            Set of CASIA identity names
        casia_identities = set()
        if os.path.exists(casia_dir):
            print(f"Loading CASIA identities from: {casia_dir}")
            for identity in os.listdir(casia_dir):
                if os.path.isdir(os.path.join(casia_dir, identity)):
                    normalized_name = identity.replace('_', ' ').lower()
                    casia_identities.add(normalized_name)
            print(f"Found {len(casia_identities)} CASIA identities")
        else:
            print(f"Warning: CASIA directory not found: {casia_dir}")
            print("Proceeding without overlap removal")
        return casia_identities
    def normalize_identity_name(self, name: str) -> str:
        Normalize identity name for comparison.
        Args:
            name: Original identity name
        Returns:
            Normalized name
        return name.replace('_', ' ').lower()
    def analyze_lfw_dataset(self, lfw_dir: str) -> Dict:
        Analyze the raw LFW dataset structure and statistics.
        Args:
            lfw_dir: Path to raw LFW dataset
        Returns:
            Dictionary with dataset statistics
        print("📊 Analyzing LFW dataset structure...")
        identity_counts = defaultdict(int)
        total_images = 0
        possible_dirs = [
            os.path.join(lfw_dir, "lfw-deepfunneled"),
            os.path.join(lfw_dir, "lfw"),
            os.path.join(lfw_dir, "raw", "lfw-deepfunneled"),
            os.path.join(lfw_dir, "raw", "lfw"),
            lfw_dir
        ]
        image_dir = None
        for dir_path in possible_dirs:
            if os.path.exists(dir_path) and os.path.isdir(dir_path):
                subdirs = [d for d in os.listdir(dir_path)
                          if os.path.isdir(os.path.join(dir_path, d))]
                if len(subdirs) > 100:
                    image_dir = dir_path
                    break
        if image_dir is None:
            raise ValueError(f"Could not find LFW image directory in {lfw_dir}")
        print(f"Found LFW images in: {image_dir}")
        for identity in tqdm(os.listdir(image_dir), desc="Analyzing identities"):
            identity_path = os.path.join(image_dir, identity)
            if not os.path.isdir(identity_path):
                continue
            image_count = 0
            for img_name in os.listdir(identity_path):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_count += 1
                    total_images += 1
            identity_counts[identity] = image_count
        identities_with_multiple = {k: v for k, v in identity_counts.items() if v >= self.min_images_per_identity}
        analysis = {
            'image_directory': image_dir,
            'total_identities': len(identity_counts),
            'total_images': total_images,
            'identities_with_multiple': len(identities_with_multiple),
            'images_with_multiple': sum(identities_with_multiple.values()),
            'identity_counts': dict(identity_counts),
            'avg_images_per_identity': total_images / len(identity_counts) if identity_counts else 0,
            'max_images_per_identity': max(identity_counts.values()) if identity_counts else 0,
            'min_images_per_identity': min(identity_counts.values()) if identity_counts else 0
        }
        print(f"📈 LFW Dataset Analysis:")
        print(f"   Total identities: {analysis['total_identities']:,}")
        print(f"   Total images: {analysis['total_images']:,}")
        print(f"   Identities with ≥{self.min_images_per_identity} images: {analysis['identities_with_multiple']:,}")
        print(f"   Images from filtered identities: {analysis['images_with_multiple']:,}")
        print(f"   Average images per identity: {analysis['avg_images_per_identity']:.1f}")
        print(f"   Max images per identity: {analysis['max_images_per_identity']}")
        return analysis
    def filter_overlapping_subjects(self, lfw_identities: List[str], casia_identities: set) -> List[str]:
        Remove LFW identities that overlap with CASIA-WebFace.
        Args:
            lfw_identities: List of LFW identity names
            casia_identities: Set of CASIA identity names
        Returns:
            Filtered list of LFW identities
        if not casia_identities:
            print("No CASIA identities provided, skipping overlap removal")
            return lfw_identities
        print("🔍 Filtering overlapping subjects with CASIA-WebFace...")
        filtered_identities = []
        overlapping_count = 0
        for identity in lfw_identities:
            normalized_lfw = self.normalize_identity_name(identity)
            if normalized_lfw in casia_identities:
                overlapping_count += 1
                print(f"   Removing overlapping subject: {identity}")
            else:
                filtered_identities.append(identity)
        print(f"📊 Overlap Analysis:")
        print(f"   Original identities: {len(lfw_identities)}")
        print(f"   Overlapping subjects: {overlapping_count}")
        print(f"   Remaining identities: {len(filtered_identities)}")
        self.stats['overlapping_subjects'] = overlapping_count
        return filtered_identities
    def process_lfw_dataset(self,
                           lfw_dir: str,
                           output_dir: str,
                           casia_dir: Optional[str] = None,
                           save_stats: bool = True) -> Dict:
        Process LFW dataset with AdvBiom specifications.
        Args:
            lfw_dir: Path to raw LFW dataset
            output_dir: Path to save processed dataset
            casia_dir: Path to CASIA dataset for overlap removal
            save_stats: Whether to save processing statistics
        Returns:
            Processing statistics
        print("🎨 Starting LFW AdvBiom preprocessing...")
        print("=" * 60)
        analysis = self.analyze_lfw_dataset(lfw_dir)
        image_dir = analysis['image_directory']
        casia_identities = set()
        if casia_dir:
            casia_identities = self.load_casia_identities(casia_dir)
        identity_counts = analysis['identity_counts']
        valid_identities = [identity for identity, count in identity_counts.items()
                           if count >= self.min_images_per_identity]
        print(f"🔍 Filtering identities with ≥{self.min_images_per_identity} images...")
        print(f"   Valid identities: {len(valid_identities)}")
        if casia_identities:
            valid_identities = self.filter_overlapping_subjects(valid_identities, casia_identities)
        self.stats['total_identities'] = analysis['total_identities']
        self.stats['total_images'] = analysis['total_images']
        self.stats['filtered_identities'] = len(valid_identities)
        self.stats['filtered_images'] = sum(identity_counts[identity] for identity in valid_identities)
        os.makedirs(output_dir, exist_ok=True)
        print(f"🎨 Processing {len(valid_identities)} identities...")
        processed_count = 0
        failed_count = 0
        for identity in tqdm(valid_identities, desc="Processing identities"):
            identity_input_dir = os.path.join(image_dir, identity)
            identity_output_dir = os.path.join(output_dir, identity)
            os.makedirs(identity_output_dir, exist_ok=True)
            for img_name in os.listdir(identity_input_dir):
                if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                input_path = os.path.join(identity_input_dir, img_name)
                output_path = os.path.join(identity_output_dir, img_name)
                try:
                    image = Image.open(input_path).convert('RGB')
                    processed_image = self.preprocessor.preprocess_image(image)
                    if processed_image is not None:
                        processed_image.save(output_path, 'JPEG', quality=95)
                        processed_count += 1
                    else:
                        failed_count += 1
                        print(f"   Failed to process: {input_path}")
                except Exception as e:
                    failed_count += 1
                    print(f"   Error processing {input_path}: {str(e)}")
        self.stats['processed_images'] = processed_count
        self.stats['failed_images'] = failed_count
        if save_stats:
            stats_path = os.path.join(output_dir, 'preprocessing_stats.json')
            with open(stats_path, 'w') as f:
                json.dump(self.stats, f, indent=2)
            identity_list_path = os.path.join(output_dir, 'identity_list.txt')
            with open(identity_list_path, 'w') as f:
                for identity in sorted(valid_identities):
                    f.write(f"{identity}\n")
        self.print_summary(output_dir)
        return self.stats
    def print_summary(self, output_dir: str):
        print("\n" + "=" * 80)
        print("🎯 LFW ADVBIOM PREPROCESSING COMPLETE")
        print("=" * 80)
        print(f"📊 Processing Statistics:")
        print(f"   Original dataset:")
        print(f"     • Total identities: {self.stats['total_identities']:,}")
        print(f"     • Total images: {self.stats['total_images']:,}")
        print(f"   After filtering (≥{self.min_images_per_identity} images per identity):")
        print(f"     • Valid identities: {self.stats['filtered_identities']:,}")
        print(f"     • Valid images: {self.stats['filtered_images']:,}")
        if self.stats['overlapping_subjects'] > 0:
            print(f"   After removing CASIA overlap:")
            print(f"     • Overlapping subjects removed: {self.stats['overlapping_subjects']:,}")
            print(f"     • Final identities: {self.stats['filtered_identities'] - self.stats['overlapping_subjects']:,}")
        print(f"   Processing results:")
        print(f"     • Successfully processed: {self.stats['processed_images']:,}")
        print(f"     • Failed to process: {self.stats['failed_images']:,}")
        print(f"     • Success rate: {(self.stats['processed_images'] / self.stats['filtered_images'] * 100):.2f}%")
        print(f"\n📁 Output directory: {output_dir}")
        print(f"📄 Statistics saved: {os.path.join(output_dir, 'preprocessing_stats.json')}")
        print(f"📄 Identity list saved: {os.path.join(output_dir, 'identity_list.txt')}")
        print(f"\n📈 AdvBiom Paper Comparison:")
        print(f"   Paper target: 9,614 images from 1,680 subjects")
        print(f"   Our result: {self.stats['processed_images']:,} images from {self.stats['filtered_identities']:,} subjects")
        if self.stats['processed_images'] >= 9000:
            print("   ✅ Successfully achieved AdvBiom target scale!")
        else:
            print("   ⚠️  Below AdvBiom target - check dataset completeness")
        print("=" * 80)
def create_lfw_test_splits(processed_dir: str, output_dir: str, test_ratio: float = 0.3):
    Create test splits from processed LFW data for adversarial evaluation.
    Args:
        processed_dir: Directory with processed LFW images
        output_dir: Directory to save test splits
        test_ratio: Ratio of images to use for testing
    print(f"📊 Creating LFW test splits (test ratio: {test_ratio})...")
    os.makedirs(output_dir, exist_ok=True)
    test_dir = os.path.join(output_dir, 'test')
    val_dir = os.path.join(output_dir, 'validation')
    os.makedirs(test_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    test_count = 0
    val_count = 0
    for identity in tqdm(os.listdir(processed_dir), desc="Creating splits"):
        identity_path = os.path.join(processed_dir, identity)
        if not os.path.isdir(identity_path):
            continue
        images = [img for img in os.listdir(identity_path)
                 if img.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if len(images) < 2:
            continue
        np.random.shuffle(images)
        split_idx = max(1, int(len(images) * test_ratio))
        test_images = images[:split_idx]
        val_images = images[split_idx:]
        test_identity_dir = os.path.join(test_dir, identity)
        val_identity_dir = os.path.join(val_dir, identity)
        os.makedirs(test_identity_dir, exist_ok=True)
        os.makedirs(val_identity_dir, exist_ok=True)
        for img in test_images:
            src = os.path.join(identity_path, img)
            dst = os.path.join(test_identity_dir, img)
            shutil.copy2(src, dst)
            test_count += 1
        for img in val_images:
            src = os.path.join(identity_path, img)
            dst = os.path.join(val_identity_dir, img)
            shutil.copy2(src, dst)
            val_count += 1
    print(f"✅ Test splits created:")
    print(f"   Test images: {test_count:,}")
    print(f"   Validation images: {val_count:,}")
    print(f"   Test directory: {test_dir}")
    print(f"   Validation directory: {val_dir}")
if __name__ == "__main__":
    lfw_raw_dir = "data/face/LFW/raw"
    lfw_output_dir = "data/face/LFW-AdvBiom"
    casia_dir = "data/face/CASIA-WebFace/casia dataset"
    print("🎨 LFW AdvBiom Preprocessing Pipeline")
    print("=" * 60)
    print(f"Input directory: {lfw_raw_dir}")
    print(f"Output directory: {lfw_output_dir}")
    print(f"CASIA directory: {casia_dir}")
    print()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    processor = LFWAdvBiomProcessor(device=device)
    stats = processor.process_lfw_dataset(
        lfw_dir=lfw_raw_dir,
        output_dir=lfw_output_dir,
        casia_dir=casia_dir,
        save_stats=True
    )
    print("\n" + "=" * 60)
    print("📊 Creating test splits for adversarial evaluation...")
    splits_dir = os.path.join(lfw_output_dir, "splits")
    create_lfw_test_splits(
        processed_dir=lfw_output_dir,
        output_dir=splits_dir,
        test_ratio=0.3
    )
    print("\n🎯 LFW preprocessing pipeline complete!")
    print(f"📁 Processed dataset: {lfw_output_dir}")
    print(f"📁 Test splits: {splits_dir}")
