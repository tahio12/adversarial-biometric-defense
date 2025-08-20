#!/usr/bin/env python3

import argparse
import logging
import sys
from pathlib import Path
import yaml
import subprocess
import time

# Safe stream handler to avoid BrokenPipeError when output is piped and closed
class SafeStreamHandler(logging.StreamHandler):
    def emit(self, record):
        try:
            super().emit(record)
        except (BrokenPipeError, OSError, ValueError):
            # Silently ignore stream errors (e.g., pipe closed)
            try:
                self.flush()
            except Exception:
                pass

# Configure logging (file + safe stdout)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler('experiment_log.txt')
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
stream_handler = SafeStreamHandler(sys.stdout)
stream_handler.setLevel(logging.INFO)
stream_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.handlers = [file_handler, stream_handler]
logging.raiseExceptions = False
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT / 'src'))
def run_command(command, description=None):
    if description:
        logger.info(f"Starting: {description}")
    logger.info(f"Running: {command}")
    try:
        # Handle command as list for better path handling
        if isinstance(command, str):
            # Split command but preserve quoted paths
            import shlex
            command_list = shlex.split(command)
        else:
            command_list = command
            
        # Stream output live to logger and stdout for visibility
        process = subprocess.Popen(
            command_list,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        try:
            for line in process.stdout:
                if line is None:
                    break
                msg = line.rstrip('\n')
                if msg:
                    try:
                        logger.info(msg)
                    except Exception:
                        pass
            returncode = process.wait()
        except KeyboardInterrupt:
            try:
                process.terminate()
            except Exception:
                pass
            raise
        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, command_list)
        logger.info(f"Success: {description or command}")
        return None
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed: {description or command}")
        logger.error(f"Error: {e.stderr}")
        raise
    except KeyboardInterrupt:
        logger.info("\n⏹️  Experiment interrupted by user")
        raise
def check_environment():
    logger.info("Checking environment setup...")
    required_packages = ['torch', 'torchvision', 'numpy', 'sklearn', 'matplotlib']
    for package in required_packages:
        try:
            __import__(package)
            logger.info(f"✓ {package} is available")
        except ImportError:
            logger.error(f"✗ {package} is not installed")
            logger.error("Please install requirements: pip install -r requirements.txt")
            return False
    data_dir = PROJECT_ROOT / 'data'
    if not data_dir.exists():
        logger.error("Data directory not found. Please run data download first.")
        return False
    logger.info("Environment check passed!")
    return True
def download_and_preprocess_data():
    logger.info("Checking datasets...")
    
    # Check if data already exists
    data_dir = PROJECT_ROOT / 'data'
    if data_dir.exists():
        # Count existing images
        png_count = len(list(data_dir.rglob("*.png")))
        jpg_count = len(list(data_dir.rglob("*.jpg"))) + len(list(data_dir.rglob("*.jpeg")))
        total_images = png_count + jpg_count
        
        if total_images > 1000:  # Reasonable threshold
            logger.info(f"✓ Dataset already available: {total_images} images found")
            logger.info("✓ Skipping download - using existing data")
            return
    
    # If no data found, attempt download
    logger.info("No existing dataset found, attempting download...")
    scripts_dir = PROJECT_ROOT / 'scripts'
    download_script = scripts_dir / 'data_processing' / 'download_datasets.py'
    if download_script.exists():
        try:
            run_command(
                f'python "{download_script}" --datasets lfw',
                "Downloading LFW dataset"
            )
        except:
            logger.warning("Download failed, but continuing with existing data...")
    
    preprocess_script = scripts_dir / 'data_processing' / 'preprocess_datasets.py'
    if preprocess_script.exists():
        try:
            run_command(
                f'python "{preprocess_script}"',
                "Preprocessing datasets"
            )
        except:
            logger.warning("Preprocessing failed, but continuing with existing data...")
def train_face_recognition_model():
    logger.info("Training FaceNet model...")
    train_script = PROJECT_ROOT / 'scripts' / 'models' / 'train_face_model.py'
    if train_script.exists():
        run_command(
            f'python "{train_script}" --dataset casia --epochs 25',
            "Training FaceNet model"
        )
    else:
        logger.warning("FaceNet training script not found, using pretrained model")
def generate_adversarial_attacks():
    logger.info("Generating adversarial attacks...")
    advbiom_script = PROJECT_ROOT / 'src' / 'adversarial_attacks' / 'face' / 'advbiom_obfuscation_eval.py'
    if advbiom_script.exists():
        run_command(
            f'python "{advbiom_script}"',
            "Generating AdvBiom attacks"
        )
    fgsm_script = PROJECT_ROOT / 'src' / 'adversarial_attacks' / 'face' / 'fgsm_obfuscation_eval.py'
    if fgsm_script.exists():
        run_command(
            f'python "{fgsm_script}"',
            "Generating FGSM attacks"
        )
    pgd_script = PROJECT_ROOT / 'src' / 'adversarial_attacks' / 'face' / 'pgd_obfuscation_eval.py'
    if pgd_script.exists():
        run_command(
            f'python "{pgd_script}"',
            "Generating PGD attacks"
        )
def train_hybrid_defense():
    logger.info("Training hybrid defense...")
    defense_script = PROJECT_ROOT / 'src' / 'Defence' / 'run_hybrid_defense.py'
    if defense_script.exists():
        run_command(
            f'python "{defense_script}" --epochs 25 --lr 0.0001',
            "Training hybrid defense"
        )
    else:
        logger.error("Hybrid defense training script not found")
def evaluate_defense():
    logger.info("Evaluating defense performance...")
    eval_script = PROJECT_ROOT / 'src' / 'Defence' / 'evaluate_hybrid_defense.py'
    if eval_script.exists():
        # Use defaults; the evaluator fills paths if not provided
        run_command(
            f'python "{eval_script}"',
            "Evaluating hybrid defense"
        )
    else:
        logger.error("Defense evaluation script not found")
def generate_visualizations():
    logger.info("Generating visualizations...")
    viz_scripts = [
        PROJECT_ROOT / 'visualizations' / 'visualize_attack_results.py',
        PROJECT_ROOT / 'visualizations' / 'plot_error_distributions.py'
    ]
    for script in viz_scripts:
        if script.exists():
            run_command(
                f'python "{script}"',
                f"Running {script.name}"
            )
def run_full_pipeline():
    logger.info("Starting full experimental pipeline...")
    start_time = time.time()
    steps = [
        ("Environment Check", check_environment),
        ("Data Setup", download_and_preprocess_data),
        ("Model Training", train_face_recognition_model),
        ("Attack Generation", generate_adversarial_attacks),
        ("Defense Training", train_hybrid_defense),
        ("Defense Evaluation", evaluate_defense),
        ("Visualization", generate_visualizations)
    ]
    for step_name, step_func in steps:
        logger.info(f"\n{'='*50}")
        logger.info(f"STEP: {step_name}")
        logger.info(f"{'='*50}")
        try:
            if step_name == "Environment Check":
                if not step_func():
                    logger.error("Environment check failed. Please fix issues and retry.")
                    return False
            else:
                step_func()
        except Exception as e:
            logger.error(f"Step '{step_name}' failed: {e}")
            return False
    end_time = time.time()
    logger.info(f"\n{'='*50}")
    logger.info("EXPERIMENT COMPLETED SUCCESSFULLY!")
    logger.info(f"Total time: {(end_time - start_time)/3600:.2f} hours")
    logger.info(f"Results saved in: {PROJECT_ROOT / 'results'}")
    logger.info(f"{'='*50}")
    return True
def run_defense_only():
    logger.info("Running defense-only pipeline...")
    if not check_environment():
        return False
    train_hybrid_defense()
    evaluate_defense()
    generate_visualizations()
    logger.info("Defense pipeline completed!")
def run_quick_test():
    logger.info("Running quick test...")
    if not check_environment():
        return False
    eval_script = PROJECT_ROOT / 'src' / 'Defence' / 'quick_eval.py'
    if eval_script.exists():
        run_command(
            f'python "{eval_script}"',
            "Quick evaluation test"
        )
    else:
        logger.warning("Quick evaluation script not found")
def reproduce_thesis_results():
    logger.info("Reproducing thesis results...")
    models_dir = PROJECT_ROOT / 'models'
    required_models = [
        models_dir / 'face' / 'facenet_best.pt',
        models_dir / 'defence' / 'hybrid_defense_output'
    ]
    for model_path in required_models:
        if not model_path.exists():
            logger.warning(f"Required model not found: {model_path}")
    eval_script = PROJECT_ROOT / 'src' / 'Defence' / 'evaluate_hybrid_defense.py'
    if eval_script.exists():
        run_command(
            f'python "{eval_script}"',
            "Reproducing thesis results"
        )
def main():
    parser = argparse.ArgumentParser(description="Hybrid Adversarial Defense Experiments")
    parser.add_argument('--all', action='store_true', help='Run complete pipeline')
    parser.add_argument('--defense-only', action='store_true', help='Only train and evaluate defense')
    parser.add_argument('--reproduce-thesis', action='store_true', help='Reproduce exact thesis results')
    parser.add_argument('--quick-test', action='store_true', help='Quick test run')
    parser.add_argument('--setup-only', action='store_true', help='Only check environment and download data')
    args = parser.parse_args()
    results_dir = PROJECT_ROOT / 'results'
    results_dir.mkdir(exist_ok=True)
    logger.info("="*70)
    logger.info("HYBRID FACE DEFENSE - ORIGINAL RESEARCH")
    logger.info("="*70)
    logger.info(f"Project root: {PROJECT_ROOT}")
    logger.info(f"Results will be saved to: {results_dir}")
    try:
        if args.all:
            success = run_full_pipeline()
        elif args.defense_only:
            run_defense_only()
            success = True
        elif args.reproduce_thesis:
            reproduce_thesis_results()
            success = True
        elif args.quick_test:
            run_quick_test()
            success = True
        elif args.setup_only:
            success = check_environment()
            if success:
                download_and_preprocess_data()
        else:
            parser.print_help()
            logger.info("\nFor first-time setup, run: python run_experiments.py --all")
            success = True
        if success:
            logger.info("\n🎉 Experiment completed successfully!")
        else:
            logger.error("\n❌ Experiment failed. Check logs for details.")
            sys.exit(1)
    except KeyboardInterrupt:
        try:
            logger.info("\n⏹️  Experiment interrupted by user")
        except Exception:
            pass
        # Shutdown logging and silence stdout to avoid BrokenPipeError on exit
        try:
            for h in list(logger.handlers):
                try:
                    h.flush()
                except Exception:
                    pass
                try:
                    h.close()
                except Exception:
                    pass
                logger.removeHandler(h)
        finally:
            try:
                import os
                sys.stdout = open(os.devnull, 'w')
            except Exception:
                pass
        sys.exit(130)
    except Exception as e:
        logger.error(f"\n💥 Unexpected error: {e}")
        sys.exit(1)
if __name__ == "__main__":
    main()
