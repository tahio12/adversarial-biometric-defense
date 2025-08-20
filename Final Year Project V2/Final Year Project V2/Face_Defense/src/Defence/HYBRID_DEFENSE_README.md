# Hybrid Adversarial Biometric Defense

A state-of-the-art defense system against adversarial attacks on face recognition systems, combining triplet learning with consistency regularization.

## Overview

The Hybrid Adversarial Biometric Defense combines multiple advanced techniques:

- **Frozen FaceNet Backbone**: Preserves original face recognition capabilities
- **Triplet Learning**: Uses anchor-positive-negative triplets for robust feature learning
- **Multi-Augmentation Strategy**: Three different augmentation levels for enhanced robustness
- **Consistency Regularization**: Ensures stable embeddings across transformations
- **Defense-Specific Projection**: Trainable layers specifically for adversarial detection

## Key Features

### 🔒 **Preservation of Recognition Capability**
- FaceNet backbone remains completely frozen
- Original face recognition performance is maintained
- Defense operates as an additional layer

### 🎯 **Enhanced Robustness**
- Multiple positive examples with different augmentation strengths
- AdvBiom-aware transforms designed specifically for adversarial detection
- Consistency loss ensures stable embeddings

### ⚡ **Efficient Training**
- Only defense-specific layers are trainable (~25% of total parameters)
- Fast convergence with early stopping
- TensorBoard integration for monitoring

### 📊 **Comprehensive Evaluation**
- Real-time metrics during training (F1, Precision, Recall, FPR, FNR)
- Distance distribution analysis
- Automatic best model saving

## Quick Start

### 1. Verify Setup
```bash
cd src/Defence
python test_hybrid_defense_setup.py
```

### 2. Basic Training
```bash
python run_hybrid_defense.py
```

### 3. Custom Training
```bash
python run_hybrid_defense.py \
    --attacks Advbiom pgd cw \
    --batch-size 16 \
    --epochs 25 \
    --max-samples 10000
```

## Configuration Options

### Dataset Configuration
- `--use-defense-dataset`: Use defense dataset instead of CASIA-WebFace for benign images
- `--attacks`: Choose from `Advbiom`, `fgsm`, `pgd`, `cw`, `deepfool` (default: `Advbiom pgd`)
- `--max-samples`: Maximum samples per category (default: 5000)

### Training Parameters
- `--batch-size`: Batch size (default: 16)
- `--epochs`: Number of epochs (default: 25)
- `--lr`: Learning rate (default: 1e-4)
- `--patience`: Early stopping patience (default: 8)

### Model Parameters
- `--margin`: Triplet loss margin (default: 1.0)
- `--consistency-weight`: Weight for consistency loss (default: 0.5)
- `--projection-dim`: Defense projection dimension (default: 128)
- `--detection-threshold`: Distance threshold for detection (default: 1.0)

### Custom Paths
- `--custom-benign-dir`: Custom benign dataset path
- `--custom-facenet-path`: Custom FaceNet model path
- `--custom-output-dir`: Custom output directory

## Architecture Details

### Model Components

1. **FaceNet Backbone (Frozen)**
   - InceptionResnetV1 architecture
   - Pre-trained on VGGFace2
   - Outputs 512-dimensional embeddings

2. **Defense Layers (Trainable)**
   - Linear + BatchNorm + ReLU + Dropout
   - Processes FaceNet embeddings

3. **Projection Head (Trainable)**
   - Two-layer projection to defense space
   - L2 normalization for distance computation

4. **Consistency Attention (Trainable)**
   - Attention mechanism for consistency weighting
   - Currently used for feature analysis

### Loss Function

The hybrid loss combines:
- **Triplet Loss**: Learned from three differently augmented positives
- **Consistency Loss**: MSE between different augmentations of the same image

```
Total Loss = Triplet Loss + λ × Consistency Loss
```

Where λ is the consistency weight (default: 0.5).

## Data Augmentation Strategy

### Weak Transform
- Random horizontal flip
- Basic normalization

### Strong Transform  
- Affine transformations (rotation, translation, scaling)
- Color jittering (brightness, contrast, saturation)
- Gaussian blur

### AdvBiom-Aware Transform
- Subtle spatial changes
- Minimal blur and color adjustments
- Designed to be robust against adversarial perturbations

## Training Process

1. **Data Loading**: Balanced sampling from benign and adversarial datasets
2. **Triplet Formation**: Each benign image creates multiple positive pairs
3. **Forward Pass**: Process through frozen FaceNet + trainable defense layers
4. **Loss Computation**: Combined triplet and consistency losses
5. **Validation**: Distance-based metrics computation
6. **Best Model Saving**: Based on F1 score improvement

## Output Structure

```
hybrid_defense_output/
├── best_model.pt                    # Best model checkpoint
├── training_config.json             # Training configuration
├── best_model_benign_distances.npy  # Benign pair distances
├── best_model_adversarial_distances.npy  # Adversarial pair distances
├── checkpoints/                     # Periodic checkpoints
│   ├── epoch_5.pt
│   ├── epoch_10.pt
│   └── ...
└── logs/                           # TensorBoard logs
    └── events.out.tfevents.*
```

## Metrics

### Training Metrics
- **Loss**: Combined triplet + consistency loss
- **Accuracy**: Overall classification accuracy
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1 Score**: Harmonic mean of precision and recall
- **FPR**: False Positive Rate (benign pairs classified as adversarial)
- **FNR**: False Negative Rate (adversarial pairs classified as benign)

### Classification Logic
- **Benign Pair**: Distance < threshold → Correctly identified
- **Adversarial Pair**: Distance ≥ threshold → Correctly identified

## Usage Examples

### Example 1: Quick Test Run
```bash
python run_hybrid_defense.py \
    --batch-size 8 \
    --epochs 5 \
    --max-samples 1000
```

### Example 2: Production Training
```bash
python run_hybrid_defense.py \
    --attacks Advbiom pgd cw deepfool \
    --batch-size 32 \
    --epochs 50 \
    --max-samples 20000 \
    --lr 5e-5
```

### Example 3: Custom Dataset
```bash
python run_hybrid_defense.py \
    --custom-benign-dir /path/to/custom/benign \
    --custom-facenet-path /path/to/facenet.pt \
    --use-defense-dataset
```

## Monitoring Training

### TensorBoard
```bash
tensorboard --logdir models/defence/hybrid_defense_output/logs
```

### Real-time Metrics
Training displays real-time metrics:
- Batch loss during training
- Epoch-level validation metrics
- Best F1 score tracking
- Early stopping notifications

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce `--batch-size` (try 8 or 4)
   - Reduce `--max-samples`

2. **Dataset Not Found**
   - Run `test_hybrid_defense_setup.py` to verify paths
   - Use `--custom-benign-dir` to specify correct path

3. **FaceNet Model Not Found**
   - Ensure `facenet_best.pt` or `facenet_final.pt` exists in `models/face/`
   - Use `--custom-facenet-path` to specify correct model

4. **Import Errors**
   - Run `test_hybrid_defense_setup.py` to check dependencies
   - Install missing packages: `pip install facenet-pytorch pillow numpy tqdm tensorboard`

### Performance Tips

- Use GPU for faster training
- Start with smaller datasets for quick iteration
- Monitor TensorBoard for training progress
- Use early stopping to prevent overfitting

## Research & Development

This implementation incorporates several research improvements:

1. **Fixed Triplet Loss Calculation**: Averages triplet losses from multiple augmentations
2. **Corrected Parameter Selection**: Only trains defense-specific layers
3. **Improved Metrics**: Clear threshold-based classification
4. **Enhanced Augmentation**: AdvBiom-aware transforms

## Future Enhancements

- [ ] Adaptive threshold selection
- [ ] Multi-scale feature fusion
- [ ] Online hard negative mining
- [ ] Cross-attack generalization studies
- [ ] Real-time inference optimization

## Citation

If you use this code in your research, please cite:
```bibtex
@software{hybrid_advbiom_defense,
  title={Hybrid Adversarial Biometric Defense},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo/hybrid-defense}
}
``` 