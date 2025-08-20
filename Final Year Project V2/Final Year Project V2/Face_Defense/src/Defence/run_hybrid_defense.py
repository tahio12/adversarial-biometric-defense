#!/usr/bin/env python3

import sys
from pathlib import Path
import argparse
sys.path.append(str(Path(__file__).parent))
from hybrid_face_defense import train_hybrid_defense
def get_default_paths():
    project_root = Path(__file__).parent.parent.parent
    return {
        'project_root': project_root,
        'benign_dir': project_root / 'data' / 'face' / 'CASIA-WebFace',
        'defense_dataset_dir': project_root / 'data' / 'defense_dataset',
        'facenet_model': project_root / 'models' / 'face' / 'facenet_best.pt',
        'output_dir': project_root / 'models' / 'defence' / 'hybrid_defense_output'
    }
def main():
    parser = argparse.ArgumentParser(description="Run Hybrid Adversarial Biometric Defense Training")
    parser.add_argument('--use-defense-dataset', action='store_true',
                       help='Use defense dataset instead of CASIA-WebFace for benign images')
    parser.add_argument('--attacks', nargs='+',
                       choices=['Advbiom', 'fgsm', 'pgd', 'cw', 'deepfool'],
                       default=['Advbiom', 'fgsm', 'pgd'],
                       help='Which adversarial attacks to include in training')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size (reduced default for better memory usage)')
    parser.add_argument('--epochs', type=int, default=25,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--max-samples', type=int, default=5000,
                       help='Maximum samples per category (benign/adversarial)')
    parser.add_argument('--margin', type=float, default=1.0,
                       help='Triplet loss margin')
    parser.add_argument('--consistency-weight', type=float, default=0.5,
                       help='Weight for consistency loss')
    parser.add_argument('--positive-loss-weight', type=float, default=0.5,
                       help='Weight for positive pair loss')
    parser.add_argument('--projection-dim', type=int, default=128,
                       help='Defense projection dimension')
    parser.add_argument('--detection-threshold', type=float, default=1.0,
                       help='Distance threshold for adversarial detection')
    parser.add_argument('--patience', type=int, default=8,
                       help='Early stopping patience')
    parser.add_argument('--num-workers', type=int, default=2,
                       help='Number of data loader workers')
    parser.add_argument('--custom-benign-dir', type=Path,
                       help='Custom path to benign dataset')
    parser.add_argument('--custom-facenet-path', type=Path,
                       help='Custom path to FaceNet model')
    parser.add_argument('--custom-output-dir', type=Path,
                       help='Custom output directory')
    args = parser.parse_args()
    paths = get_default_paths()
    if args.custom_benign_dir:
        benign_dir = args.custom_benign_dir
    elif args.use_defense_dataset:
        benign_dir = paths['defense_dataset_dir']
    else:
        benign_dir = paths['benign_dir']
    adv_dirs = []
    for attack in args.attacks:
        adv_dir = paths['defense_dataset_dir'] / attack
        if adv_dir.exists():
            adv_dirs.append(adv_dir)
            print(f"✓ Including adversarial dataset: {attack}")
        else:
            print(f"⚠ Warning: Adversarial dataset not found: {adv_dir}")
    if not adv_dirs:
        print("❌ Error: No adversarial datasets found!")
        print("Available attack types in defense_dataset:")
        defense_dir = paths['defense_dataset_dir']
        if defense_dir.exists():
            for item in defense_dir.iterdir():
                if item.is_dir():
                    print(f"  - {item.name}")
        return
    facenet_path = args.custom_facenet_path or paths['facenet_model']
    output_dir = args.custom_output_dir or paths['output_dir']
    if not facenet_path.exists():
        print(f"❌ Error: FaceNet model not found at {facenet_path}")
        print("Please ensure the FaceNet model is available or specify --custom-facenet-path")
        return
    if not benign_dir.exists():
        print(f"❌ Error: Benign dataset not found at {benign_dir}")
        print("Please ensure the dataset exists or specify --custom-benign-dir")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    print("\n" + "="*60)
    print("HYBRID DEFENSE TRAINING CONFIGURATION")
    print("="*60)
    print(f"Benign dataset:     {benign_dir}")
    print(f"Adversarial datasets: {len(adv_dirs)} attack types")
    for adv_dir in adv_dirs:
        print(f"  - {adv_dir.name}: {adv_dir}")
    print(f"FaceNet model:      {facenet_path}")
    print(f"Output directory:   {output_dir}")
    print(f"Batch size:         {args.batch_size}")
    print(f"Max samples:        {args.max_samples}")
    print(f"Epochs:             {args.epochs}")
    print(f"Learning rate:      {args.lr}")
    print("="*60)
    training_args = argparse.Namespace(
        benign_dir=benign_dir,
        adv_dirs=adv_dirs,
        adv_weights=None,
        facenet_path=facenet_path,
        output_dir=output_dir,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        margin=args.margin,
        consistency_weight=args.consistency_weight,
        positive_loss_weight=args.positive_loss_weight,
        patience=args.patience,
        max_samples=args.max_samples,
        projection_dim=args.projection_dim,
        detection_threshold=args.detection_threshold
    )
    print("\n🚀 Starting hybrid defense training...")
    try:
        model = train_hybrid_defense(training_args)
        print(f"\n✅ Training completed successfully!")
        print(f"📁 Results saved to: {output_dir}")
        print(f"📊 Best model: {output_dir / 'best_model.pt'}")
        print(f"📈 TensorBoard logs: {output_dir / 'logs'}")
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        raise
if __name__ == "__main__":
    main()
