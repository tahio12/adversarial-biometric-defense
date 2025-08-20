import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

def load_and_show_samples(fgsm_path, pgd_path, num_samples=3):
    # Create figure
    fig, axes = plt.subplots(2, num_samples, figsize=(15, 8))
    
    # FGSM samples - different distances
    fgsm_files = sorted(list(Path(fgsm_path).glob('adv_eps*.png')))
    # Get low, medium and high distance samples
    fgsm_distances = [float(f.name.split('dist')[1].split('_')[0]) for f in fgsm_files]
    fgsm_indices = [
        np.argmin(fgsm_distances),  # lowest distance
        len(fgsm_distances)//2,     # median distance
        np.argmax(fgsm_distances)   # highest distance
    ]
    
    # PGD samples
    pgd_files = sorted(list(Path(pgd_path).glob('pgd_eps*.png')))
    pgd_distances = [float(f.name.split('dist')[1].split('_')[0]) for f in pgd_files]
    pgd_indices = [
        np.argmin(pgd_distances),   # lowest distance
        len(pgd_distances)//2,      # median distance
        np.argmax(pgd_distances)    # highest distance
    ]
    
    # Plot FGSM samples
    for i, idx in enumerate(fgsm_indices):
        img_path = fgsm_files[idx]
        try:
            img = np.array(Image.open(img_path).convert('RGB'))
            axes[0, i].imshow(img)
            axes[0, i].set_title(f'FGSM\ndist={fgsm_distances[idx]:.3f}')
            axes[0, i].axis('off')
        except Exception as e:
            print(f"Error loading FGSM image {img_path}: {e}")
    
    # Plot PGD samples
    for i, idx in enumerate(pgd_indices):
        img_path = pgd_files[idx]
        try:
            img = np.array(Image.open(img_path).convert('RGB'))
            axes[1, i].imshow(img)
            axes[1, i].set_title(f'PGD\ndist={pgd_distances[idx]:.3f}')
            axes[1, i].axis('off')
        except Exception as e:
            print(f"Error loading PGD image {img_path}: {e}")
    
    plt.tight_layout()
    plt.savefig('adversarial_samples_visualization.png')
    plt.close()
    
    # Print statistics
    print("\nFGSM Statistics:")
    print(f"Number of samples: {len(fgsm_files)}")
    print(f"Distance range: {min(fgsm_distances):.3f} - {max(fgsm_distances):.3f}")
    print(f"Mean distance: {np.mean(fgsm_distances):.3f}")
    print(f"Median distance: {np.median(fgsm_distances):.3f}")
    
    print("\nPGD Statistics:")
    print(f"Number of samples: {len(pgd_files)}")
    print(f"Distance range: {min(pgd_distances):.3f} - {max(pgd_distances):.3f}")
    print(f"Mean distance: {np.mean(pgd_distances):.3f}")
    print(f"Median distance: {np.median(pgd_distances):.3f}")

# Paths to adversarial samples
fgsm_path = "Final Year Project V2/AdvBiom_Replication_Project/data/defense_dataset_fingerprint/fgsm"
pgd_path = "Final Year Project V2/AdvBiom_Replication_Project/data/defense_dataset_fingerprint/pgd"

# Load and visualize samples
load_and_show_samples(fgsm_path, pgd_path) 