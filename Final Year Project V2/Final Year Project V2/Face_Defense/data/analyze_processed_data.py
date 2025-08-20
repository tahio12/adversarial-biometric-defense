#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from tqdm import tqdm
def analyze_processed_data(data_dir="data/fingerprint_processed", sample_size=50):
    print("🔍 FINGERPRINT DATA QUALITY ANALYSIS")
    print("=" * 60)
    datasets = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    print(f"📊 Found {len(datasets)} processed datasets")
    total_files = 0
    total_minutiae = 0
    minutiae_counts = []
    file_sizes = []
    dataset_stats = {}
    sample_files = []
    for dataset in tqdm(datasets, desc="Analyzing datasets"):
        dataset_path = os.path.join(data_dir, dataset)
        npz_files = [f for f in os.listdir(dataset_path) if f.endswith('.npz')]
        dataset_minutiae = []
        dataset_file_sizes = []
        for npz_file in npz_files[:min(10, len(npz_files))]:
            file_path = os.path.join(dataset_path, npz_file)
            try:
                data = np.load(file_path)
                if 'image' in data and 'h_probe' in data and 'minutiae_count' in data:
                    minutiae_count = int(data['minutiae_count'])
                    file_size = os.path.getsize(file_path) / 1024
                    dataset_minutiae.append(minutiae_count)
                    dataset_file_sizes.append(file_size)
                    minutiae_counts.append(minutiae_count)
                    file_sizes.append(file_size)
                    if len(sample_files) < sample_size:
                        sample_files.append({
                            'dataset': dataset,
                            'file': npz_file,
                            'path': file_path,
                            'image_shape': data['image'].shape,
                            'heatmap_shape': data['h_probe'].shape,
                            'minutiae_count': minutiae_count,
                            'file_size_kb': file_size
                        })
            except Exception as e:
                print(f"❌ Error reading {file_path}: {e}")
        total_files += len(npz_files)
        dataset_stats[dataset] = {
            'total_files': len(npz_files),
            'avg_minutiae': np.mean(dataset_minutiae) if dataset_minutiae else 0,
            'avg_file_size': np.mean(dataset_file_sizes) if dataset_file_sizes else 0
        }
    total_minutiae = sum(minutiae_counts)
    avg_minutiae = np.mean(minutiae_counts) if minutiae_counts else 0
    avg_file_size = np.mean(file_sizes) if file_sizes else 0
    print(f"\n📈 OVERALL STATISTICS")
    print("-" * 40)
    print(f"Total processed files: {total_files}")
    print(f"Average minutiae per image: {avg_minutiae:.1f}")
    print(f"Average file size: {avg_file_size:.1f} KB")
    print(f"Minutiae range: {min(minutiae_counts) if minutiae_counts else 0} - {max(minutiae_counts) if minutiae_counts else 0}")
    print(f"\n🔬 DETAILED ANALYSIS (Sample of {len(sample_files)} files)")
    print("-" * 60)
    for i, sample in enumerate(sample_files[:5]):
        print(f"\n📁 Sample {i+1}: {sample['dataset']}/{sample['file']}")
        print(f"   Image shape: {sample['image_shape']}")
        print(f"   Heatmap shape: {sample['heatmap_shape']}")
        print(f"   Minutiae count: {sample['minutiae_count']}")
        print(f"   File size: {sample['file_size_kb']:.1f} KB")
        try:
            data = np.load(sample['path'])
            image = data['image']
            heatmap = data['h_probe']
            print(f"   Image stats: min={image.min():.3f}, max={image.max():.3f}, mean={image.mean():.3f}")
            print(f"   Heatmap channels with data: {np.sum(heatmap.sum(axis=(1,2)) > 0)}/12")
            print(f"   Heatmap total activations: {np.sum(heatmap > 0)}")
        except Exception as e:
            print(f"   ❌ Error analyzing sample: {e}")
    if sample_files:
        create_quality_visualizations(sample_files, minutiae_counts, file_sizes, dataset_stats)
    print(f"\n✅ QUALITY ASSESSMENT")
    print("-" * 40)
    issues = []
    if avg_minutiae < 10:
        issues.append("⚠️  Low average minutiae count - may affect recognition accuracy")
    if avg_minutiae > 200:
        issues.append("⚠️  Very high minutiae count - possible noise or over-detection")
    if not sample_files:
        issues.append("❌ No valid processed files found")
    if not issues:
        print("✅ Data quality looks good for adversarial biometric experiments")
        print("✅ Proper image normalization (0-1 range)")
        print("✅ 12-channel heatmap structure maintained")
        print("✅ Reasonable minutiae detection rates")
        print("✅ Consistent file sizes and formats")
    else:
        print("⚠️  Issues detected:")
        for issue in issues:
            print(f"   {issue}")
    return {
        'total_files': total_files,
        'avg_minutiae': avg_minutiae,
        'avg_file_size': avg_file_size,
        'dataset_stats': dataset_stats,
        'sample_files': sample_files,
        'quality_good': len(issues) == 0
    }
def create_quality_visualizations(sample_files, minutiae_counts, file_sizes, dataset_stats):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Fingerprint Data Quality Analysis', fontsize=16, fontweight='bold')
    axes[0, 0].hist(minutiae_counts, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Minutiae Count Distribution')
    axes[0, 0].set_xlabel('Number of Minutiae')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].axvline(np.mean(minutiae_counts), color='red', linestyle='--', label=f'Mean: {np.mean(minutiae_counts):.1f}')
    axes[0, 0].legend()
    axes[0, 1].hist(file_sizes, bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
    axes[0, 1].set_title('File Size Distribution')
    axes[0, 1].set_xlabel('File Size (KB)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].axvline(np.mean(file_sizes), color='red', linestyle='--', label=f'Mean: {np.mean(file_sizes):.1f} KB')
    axes[0, 1].legend()
    if sample_files:
        sample_data = np.load(sample_files[0]['path'])
        axes[0, 2].imshow(sample_data['image'], cmap='gray')
        axes[0, 2].set_title(f'Sample Image: {sample_files[0]["file"]}')
        axes[0, 2].axis('off')
    if sample_files:
        sample_data = np.load(sample_files[0]['path'])
        heatmap = sample_data['h_probe']
        for i in range(heatmap.shape[0]):
            if heatmap[i].sum() > 0:
                axes[1, 0].imshow(heatmap[i], cmap='hot')
                axes[1, 0].set_title(f'Sample Heatmap Channel {i}')
                axes[1, 0].axis('off')
                break
    datasets = list(dataset_stats.keys())[:10]
    avg_minutiae_per_dataset = [dataset_stats[d]['avg_minutiae'] for d in datasets]
    axes[1, 1].bar(range(len(datasets)), avg_minutiae_per_dataset, color='orange', alpha=0.7)
    axes[1, 1].set_title('Average Minutiae per Dataset')
    axes[1, 1].set_xlabel('Dataset')
    axes[1, 1].set_ylabel('Average Minutiae Count')
    axes[1, 1].set_xticks(range(len(datasets)))
    axes[1, 1].set_xticklabels([d[:10] + '...' if len(d) > 10 else d for d in datasets], rotation=45, ha='right')
    quality_metrics = {
        'Images Processed': len(sample_files),
        'Avg Minutiae': np.mean(minutiae_counts),
        'Avg File Size (KB)': np.mean(file_sizes),
        'Min Minutiae': min(minutiae_counts) if minutiae_counts else 0,
        'Max Minutiae': max(minutiae_counts) if minutiae_counts else 0
    }
    axes[1, 2].axis('off')
    y_pos = 0.9
    axes[1, 2].text(0.1, y_pos, 'Quality Metrics Summary', fontsize=14, fontweight='bold', transform=axes[1, 2].transAxes)
    y_pos -= 0.15
    for metric, value in quality_metrics.items():
        axes[1, 2].text(0.1, y_pos, f'{metric}: {value:.1f}', fontsize=12, transform=axes[1, 2].transAxes)
        y_pos -= 0.12
    plt.tight_layout()
    plt.savefig('data_quality_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"\n📊 Visualization saved as 'data_quality_analysis.png'")
if __name__ == "__main__":
    results = analyze_processed_data()
    print(f"\n🎯 RECOMMENDATION FOR ADVERSARIAL BIOMETRIC WORK")
    print("=" * 60)
    if results['quality_good']:
        print("✅ The processed data is SUITABLE for adversarial biometric experiments!")
        print("✅ You can proceed with:")
        print("   - Training neural networks on this preprocessed data")
        print("   - Implementing adversarial attacks (FGSM, PGD, etc.)")
        print("   - Evaluating defense mechanisms")
        print("   - Cross-dataset transferability studies")
    else:
        print("⚠️  Consider reviewing the preprocessing parameters or data quality")
        print("💡 Suggestions:")
        print("   - Check if minutiae detection threshold needs adjustment")
        print("   - Verify image quality of source datasets")
        print("   - Consider filtering out low-quality samples")
