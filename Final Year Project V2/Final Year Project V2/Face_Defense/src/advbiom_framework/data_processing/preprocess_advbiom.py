1. MTCNN face detection with 5 landmarks (two eyes, nose, two mouth corners)
import os
import sys
import argparse
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))
from src.data_preprocessing.advbiom_preprocessing import (
    process_casia_webface_advbiom,
    process_lfw_advbiom,
    AdvBiomPreprocessor
)
def main():
    parser = argparse.ArgumentParser(
        description="Preprocess datasets using AdvBiom pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
Examples:
  python scripts/data_processing/preprocess_advbiom.py \\
    --dataset casia \\
    --input_dir data/face/CASIA-WebFace \\
    --output_dir data/face/CASIA-WebFace-AdvBiom
  python scripts/data_processing/preprocess_advbiom.py \\
    --dataset lfw \\
    --input_dir data/face/LFW \\
    --output_dir data/face/LFW-AdvBiom
  python scripts/data_processing/preprocess_advbiom.py \\
    --dataset casia \\
    --input_dir data/face/CASIA-WebFace \\
    --output_dir data/face/CASIA-WebFace-AdvBiom \\
    --device cpu
    )
    parser.add_argument(
        "--dataset",
        choices=["casia", "lfw"],
        required=True,
        help="Dataset to preprocess (casia or lfw)"
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Input directory containing raw dataset"
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Output directory for preprocessed images"
    )
    parser.add_argument(
        "--device",
        default="cuda" if __name__ == "__main__" else "cpu",
        help="Device for MTCNN processing (cuda or cpu)"
    )
    parser.add_argument(
        "--test_single",
        action="store_true",
        help="Test preprocessing on a single image first"
    )
    args = parser.parse_args()
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory does not exist: {args.input_dir}")
        return 1
    os.makedirs(args.output_dir, exist_ok=True)
    print("=" * 60)
    print("AdvBiom Dataset Preprocessing")
    print("=" * 60)
    print(f"Dataset: {args.dataset.upper()}")
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Device: {args.device}")
    print("=" * 60)
    if args.test_single:
        print("\nTesting preprocessing on a single image...")
        preprocessor = AdvBiomPreprocessor(device=args.device)
        test_image = None
        for root, dirs, files in os.walk(args.input_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    test_image = os.path.join(root, file)
                    break
            if test_image:
                break
        if test_image:
            print(f"Testing with: {test_image}")
            result = preprocessor.process_single_image(test_image)
            if result is not None:
                print("✅ Single image test successful!")
                print(f"Output tensor shape: {result.shape}")
                print(f"Output tensor range: [{result.min():.3f}, {result.max():.3f}]")
            else:
                print("❌ Single image test failed!")
                return 1
        else:
            print("No test image found in dataset")
            return 1
        print("\nProceed with full dataset? (y/n): ", end="")
        if input().lower() != 'y':
            print("Preprocessing cancelled.")
            return 0
    try:
        if args.dataset == "casia":
            print("\nProcessing CASIA-WebFace dataset...")
            total, processed = process_casia_webface_advbiom(
                args.input_dir,
                args.output_dir,
                args.device
            )
        elif args.dataset == "lfw":
            print("\nProcessing LFW dataset...")
            total, processed = process_lfw_advbiom(
                args.input_dir,
                args.output_dir,
                args.device
            )
        success_rate = (processed / total * 100) if total > 0 else 0
        print("\n" + "=" * 60)
        print("PREPROCESSING COMPLETE")
        print("=" * 60)
        print(f"Total images: {total:,}")
        print(f"Successfully processed: {processed:,}")
        print(f"Success rate: {success_rate:.2f}%")
        print(f"Output directory: {args.output_dir}")
        if success_rate < 90:
            print("\n⚠️  Warning: Success rate is below 90%")
            print("   This may indicate issues with the input dataset or MTCNN detection.")
            print("   Check the console output for specific error messages.")
        else:
            print("\n✅ Preprocessing completed successfully!")
            print("   You can now use the preprocessed dataset for training.")
        return 0
    except Exception as e:
        print(f"\n❌ Error during preprocessing: {e}")
        import traceback
        traceback.print_exc()
        return 1
def check_dataset_structure(dataset_dir: str) -> bool:
    Check if dataset has the expected structure.
    Args:
        dataset_dir: Path to dataset directory
    Returns:
        True if structure is valid
    if not os.path.exists(dataset_dir):
        return False
    identity_dirs = [d for d in os.listdir(dataset_dir)
                    if os.path.isdir(os.path.join(dataset_dir, d))]
    if len(identity_dirs) == 0:
        print(f"No identity directories found in {dataset_dir}")
        return False
    sample_identity = identity_dirs[0]
    sample_path = os.path.join(dataset_dir, sample_identity)
    image_files = [f for f in os.listdir(sample_path)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if len(image_files) == 0:
        print(f"No image files found in sample identity directory: {sample_path}")
        return False
    print(f"Dataset structure validated: {len(identity_dirs)} identities found")
    return True
def estimate_processing_time(dataset_dir: str, device: str) -> str:
    Estimate processing time based on dataset size.
    Args:
        dataset_dir: Path to dataset directory
        device: Processing device
    Returns:
        Estimated time string
    total_images = 0
    for root, dirs, files in os.walk(dataset_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                total_images += 1
    if device == 'cuda':
        rate = 100
    else:
        rate = 20
    estimated_minutes = total_images / rate
    if estimated_minutes < 60:
        return f"~{estimated_minutes:.0f} minutes"
    else:
        hours = estimated_minutes / 60
        return f"~{hours:.1f} hours"
if __name__ == "__main__":
    exit(main())
