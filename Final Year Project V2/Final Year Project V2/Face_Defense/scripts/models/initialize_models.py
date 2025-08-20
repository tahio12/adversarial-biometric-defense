#!/usr/bin/env python3

import os
import sys
import argparse
import torch
from pathlib import Path
from facenet_pytorch import InceptionResnetV1
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Simple directory creation function
def create_directory(path):
    os.makedirs(path, exist_ok=True)
def parse_args():
    parser = argparse.ArgumentParser(description='Initialize pretrained models')
    parser.add_argument('--save_dir', type=str, default='models',
                        help='Directory to save models')
    parser.add_argument('--face_model', type=str, default='vggface2',
                        choices=['vggface2', 'casia-webface'],
                        help='Pretrained face model to use')
    parser.add_argument('--device', type=str, default='',
                        help='Device to use (empty for auto-detection)')
    args = parser.parse_args()
    if not args.device:
        if torch.cuda.is_available():
            args.device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            args.device = 'mps'
        else:
            args.device = 'cpu'
    return args
def initialize_facenet(args):
    """Initialize and save the FaceNet model.
    
    Args:
        args: Command line arguments
    """
    print(f"Initializing FaceNet model with {args.face_model} weights...")
    face_model_dir = os.path.join(args.save_dir, 'face')
    create_directory(face_model_dir)
    device = torch.device(args.device)
    
    # Use facenet-pytorch directly since it's more reliable
    print(f"Loading InceptionResnetV1 with {args.face_model} weights...")
    model = InceptionResnetV1(pretrained=args.face_model).eval()
    model = model.to(device)
    
    print("Verifying model...")
    dummy_input = torch.randn(1, 3, 160, 160).to(device)
    with torch.no_grad():
        output = model(dummy_input)
    print(f"Model verified! Output shape: {output.shape}")
    
    model_path = os.path.join(face_model_dir, f"facenet_{args.face_model}_pretrained.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_type': 'InceptionResnetV1',
        'pretrained': args.face_model,
        'device': args.device
    }, model_path)
    print(f"FaceNet model saved to {model_path}")
    return model_path
def main():
    args = parse_args()
    create_directory(args.save_dir)
    facenet_path = initialize_facenet(args)
    print("\n=== Model Initialization Complete ===")
    print(f"FaceNet model: {facenet_path}")
    print("\nUse these models for training, evaluation, and adversarial attacks.")
if __name__ == "__main__":
    main()
