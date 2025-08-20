#!/usr/bin/env python3

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
def check_cuda():
    print("\n=== CUDA Information ===")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"Device Count: {torch.cuda.device_count()}")
        print(f"Current Device: {torch.cuda.current_device()}")
        print(f"Device Name: {torch.cuda.get_device_name(0)}")
        print("\n=== GPU Memory ===")
        print(f"Total Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        print(f"Allocated Memory: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
        print(f"Cached Memory: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
    else:
        print("CUDA is not available. Using CPU only.")
    print("=" * 30)
    return torch.cuda.is_available()
def time_function(func, *args, **kwargs):
    start_time = time.time()
    result = func(*args, **kwargs)
    end_time = time.time()
    return result, end_time - start_time
def generate_sample_image(size=(512, 512)):
    img = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    for i in range(size[0]):
        for j in range(size[1]):
            img[i, j, 0] = i % 256
            img[i, j, 1] = j % 256
            img[i, j, 2] = (i + j) % 256
    return Image.fromarray(img)
def process_image_cpu(image, num_repeats=10):
    to_tensor = transforms.ToTensor()
    tensor = to_tensor(image).unsqueeze(0)
    transforms_list = [
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5),
        transforms.GaussianBlur(kernel_size=5)
    ]
    results = []
    for _ in range(num_repeats):
        result = tensor
        for transform in transforms_list:
            result = transform(result)
        results.append(result)
    return torch.cat(results, dim=0)
def process_image_gpu(image, num_repeats=10):
    to_tensor = transforms.ToTensor()
    tensor = to_tensor(image).unsqueeze(0).cuda()
    transforms_list = [
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5),
        transforms.GaussianBlur(kernel_size=5)
    ]
    results = []
    for _ in range(num_repeats):
        result = tensor
        for transform in transforms_list:
            result = transform(result)
        results.append(result)
    return torch.cat(results, dim=0)
def run_test():
    has_cuda = check_cuda()
    print("\nGenerating sample image...")
    image = generate_sample_image(size=(1024, 1024))
    print("\nProcessing image on CPU...")
    cpu_result, cpu_time = time_function(process_image_cpu, image)
    print(f"CPU Processing Time: {cpu_time:.4f} seconds")
    if has_cuda:
        print("\nProcessing image on GPU...")
        _, _ = time_function(process_image_gpu, image, num_repeats=2)
        gpu_result, gpu_time = time_function(process_image_gpu, image)
        print(f"GPU Processing Time: {gpu_time:.4f} seconds")
        speedup = cpu_time / gpu_time
        print(f"\nGPU Speedup: {speedup:.2f}x faster than CPU")
    print("\nTest completed!")
    return has_cuda
if __name__ == "__main__":
    run_test()
