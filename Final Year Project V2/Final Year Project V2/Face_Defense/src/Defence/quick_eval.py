#!/usr/bin/env python3

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))
from evaluate_hybrid_defense import main as eval_main
import argparse
def quick_eval():
    project_root = Path(__file__).parent.parent.parent
    model_path = project_root / 'models' / 'defence' / 'hybrid_defense_output' / 'best_model.pt'
    if not model_path.exists():
        print("❌ No trained model found!")
        print(f"Expected location: {model_path}")
        print("Please wait for training to complete at least one epoch.")
        return
    print("🚀 Running quick evaluation of hybrid defense model...")
    print(f"📍 Model: {model_path}")
    original_argv = sys.argv
    sys.argv = [
        'evaluate_hybrid_defense.py',
        '--attacks', 'Advbiom', 'pgd', 'fgsm',
        '--max-samples', '500',
        '--output-dir', str(project_root / 'Results' / 'quick_evaluation')
    ]
    try:
        eval_main()
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
    finally:
        sys.argv = original_argv
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quick evaluation of hybrid defense model")
    parser.add_argument('--full', action='store_true',
                       help='Run full evaluation (more samples)')
    args = parser.parse_args()
    if args.full:
        print("🔍 Running FULL evaluation...")
        original_argv = sys.argv
        sys.argv = [
            'evaluate_hybrid_defense.py',
            '--attacks', 'Advbiom', 'pgd', 'fgsm', 'cw',
            '--max-samples', '2000',
            '--output-dir', str(Path(__file__).parent.parent.parent / 'Results' / 'full_evaluation')
        ]
        try:
            eval_main()
        finally:
            sys.argv = original_argv
    else:
        quick_eval()
