#!/usr/bin/env python3

import os
import sys
import argparse
from tqdm import tqdm
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
try:
    from src.helper_utilities.visualization_and_metrics import get_device_info, print_device_info
except ImportError:
    # Fallback device info functions
    def get_device_info():
        import torch
        return {
            "cuda_available": torch.cuda.is_available(),
            "device_name": "CPU" if not torch.cuda.is_available() else torch.cuda.get_device_name(0),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0
        }
    
    def print_device_info():
        info = get_device_info()
        print(f"Device: {'CUDA' if info['cuda_available'] else 'CPU'}")
        if info['cuda_available']:
            print(f"Device Name: {info['device_name']}")
            print(f"Device Count: {info['device_count']}")
def check_dependencies():
    """Check if all required dependencies are installed.
    
    Returns:
        dict: Status of each dependency
    """
    dependencies = {
        "core": ["numpy", "torch", "PIL", "matplotlib", "tqdm"],
        "face": ["cv2", "dlib"],
        "fingerprint": ["cv2"],
        "optional": ["facenet_pytorch"]
    }
    status = {}
    print("\n=== Checking Dependencies ===")
    for dep in dependencies["core"]:
        try:
            if dep == "PIL":
                import PIL
                status[dep] = {"installed": True, "version": PIL.__version__}
            elif dep == "torch":
                import torch
                status[dep] = {
                    "installed": True,
                    "version": torch.__version__,
                    "cuda_available": torch.cuda.is_available()
                }
            else:
                module = __import__(dep)
                status[dep] = {"installed": True, "version": module.__version__}
            print(f"✅ {dep}: Installed (version {status[dep]['version']})")
        except (ImportError, ModuleNotFoundError):
            status[dep] = {"installed": False}
            print(f"❌ {dep}: Not installed")
        except AttributeError:
            status[dep] = {"installed": True, "version": "Unknown"}
            print(f"✅ {dep}: Installed (version unknown)")
    print("\n--- Face Processing Dependencies ---")
    for dep in dependencies["face"]:
        try:
            if dep == "cv2":
                import cv2
                status[dep] = {"installed": True, "version": cv2.__version__}
            elif dep == "dlib":
                import dlib
                status[dep] = {"installed": True, "version": dlib.__version__}
            print(f"✅ {dep}: Installed (version {status[dep]['version']})")
        except (ImportError, ModuleNotFoundError):
            status[dep] = {"installed": False}
            print(f"❌ {dep}: Not installed")
        except AttributeError:
            status[dep] = {"installed": True, "version": "Unknown"}
            print(f"✅ {dep}: Installed (version unknown)")
    print("\n--- Optional Dependencies ---")
    for dep in dependencies["optional"]:
        try:
            if dep == "facenet_pytorch":
                import facenet_pytorch
                status[dep] = {"installed": True}
            print(f"✅ {dep}: Installed")
        except (ImportError, ModuleNotFoundError):
            status[dep] = {"installed": False}
            print(f"ℹ️ {dep}: Not installed (optional)")
    return status
def check_datasets(data_dir="data", quick=False):
    """Check if datasets are present and preprocessed.
    
    Args:
        data_dir: Path to the data directory
        quick: If True, only check existence of directories, not file counts
    
    Returns:
        dict: Status of each dataset
    """
    datasets = {
        "face": {
            "LFW": {
                "raw_dir": os.path.join(data_dir, "face", "LFW", "raw"),
                "processed_dir": os.path.join(data_dir, "face", "LFW", "processed"),
                "min_raw_count": 10,
                "min_processed_count": 10,
            },
            "CelebA": {
                "raw_dir": os.path.join(data_dir, "face", "CelebA", "raw"),
                "processed_dir": os.path.join(data_dir, "face", "CelebA", "processed"),
                "min_raw_count": 100,
                "min_processed_count": 100,
            }
        },
        "fingerprint": {
            "NIST-SD4": {
                "raw_dir": os.path.join(data_dir, "fingerprint", "NIST-SD4", "raw"),
                "processed_dir": os.path.join(data_dir, "fingerprint", "NIST-SD4", "processed"),
                "min_raw_count": 10,
                "min_processed_count": 10,
            },
            "FVC2004": {
                "raw_dir": os.path.join(data_dir, "fingerprint", "FVC2004", "raw"),
                "processed_dir": os.path.join(data_dir, "fingerprint", "FVC2004", "processed"),
                "min_raw_count": 10,
                "min_processed_count": 10,
            }
        }
    }
    status = {}
    print("\n=== Checking Datasets ===")
    for category, category_datasets in datasets.items():
        status[category] = {}
        print(f"\n--- {category.title()} Datasets ---")
        for dataset_name, dataset_info in category_datasets.items():
            status[category][dataset_name] = {
                "raw_exists": os.path.exists(dataset_info["raw_dir"]),
                "processed_exists": os.path.exists(dataset_info["processed_dir"]),
                "raw_count": 0,
                "processed_count": 0,
            }
            if status[category][dataset_name]["raw_exists"]:
                if not quick:
                    if os.path.isdir(dataset_info["raw_dir"]):
                        raw_count = sum([len(files) for _, _, files in os.walk(dataset_info["raw_dir"])])
                        status[category][dataset_name]["raw_count"] = raw_count
                        if raw_count >= dataset_info["min_raw_count"]:
                            raw_status = f"✅ Raw data: Found ({raw_count} files)"
                        else:
                            raw_status = f"⚠️ Raw data: Found but may be incomplete ({raw_count} files, expected at least {dataset_info['min_raw_count']})"
                    else:
                        raw_status = "⚠️ Raw data: Path exists but is not a directory"
                else:
                    raw_status = "✅ Raw data: Directory exists"
            else:
                raw_status = "❌ Raw data: Not found"
            if status[category][dataset_name]["processed_exists"]:
                if not quick:
                    if os.path.isdir(dataset_info["processed_dir"]):
                        processed_count = sum([len(files) for _, _, files in os.walk(dataset_info["processed_dir"])])
                        status[category][dataset_name]["processed_count"] = processed_count
                        if processed_count >= dataset_info["min_processed_count"]:
                            processed_status = f"✅ Processed data: Found ({processed_count} files)"
                        else:
                            processed_status = f"⚠️ Processed data: Found but may be incomplete ({processed_count} files, expected at least {dataset_info['min_processed_count']})"
                    else:
                        processed_status = "⚠️ Processed data: Path exists but is not a directory"
                else:
                    processed_status = "✅ Processed data: Directory exists"
            else:
                processed_status = "❌ Processed data: Not found"
            print(f"{dataset_name}:")
            print(f"  {raw_status}")
            print(f"  {processed_status}")
    return status
def check_cuda_support():
    """Check CUDA support and print device information.
    
    Returns:
        dict: CUDA status information
    """
    print("\n=== Checking CUDA Support ===")
    device_info = get_device_info()
    print_device_info()
    return device_info
def main():
    parser = argparse.ArgumentParser(description="Check AdvBiom project setup")
    parser.add_argument("--skip-deps", action="store_true",
                        help="Skip dependency checks")
    parser.add_argument("--skip-datasets", action="store_true",
                        help="Skip dataset checks")
    parser.add_argument("--skip-cuda", action="store_true",
                        help="Skip CUDA support check")
    parser.add_argument("--quick", action="store_true",
                        help="Perform quick checks (don't count files)")
    args = parser.parse_args()
    print("AdvBiom Replication Project Setup Check")
    results = {}
    if not args.skip_deps:
        results["dependencies"] = check_dependencies()
    if not args.skip_datasets:
        results["datasets"] = check_datasets(quick=args.quick)
    if not args.skip_cuda:
        results["cuda"] = check_cuda_support()
    print("\n=== Summary ===")
    if "dependencies" in results:
        core_deps_ok = all(results["dependencies"][dep]["installed"] for dep in ["numpy", "torch", "PIL", "matplotlib"])
        if core_deps_ok:
            print("✅ Core dependencies: All installed")
        else:
            print("❌ Core dependencies: Some missing (see above)")
    if "datasets" in results:
        any_dataset_ok = False
        for category, datasets in results["datasets"].items():
            for dataset, status in datasets.items():
                if status["raw_exists"]:
                    any_dataset_ok = True
                    break
            if any_dataset_ok:
                break
        if any_dataset_ok:
            print("✅ Datasets: At least one dataset is available")
        else:
            print("❌ Datasets: No datasets found")
    if "cuda" in results:
        if results["cuda"]["cuda_available"]:
            print(f"✅ CUDA: Available ({results['cuda']['device_name']})")
        else:
            print("⚠️ CUDA: Not available, using CPU only")
    print("\nSetup check complete. Address any issues marked with ❌ or ⚠️ before proceeding.")
if __name__ == "__main__":
    main()
