# FaceNet Model Organization

## 🎯 Production Models
- **facenet_best.pt** (111MB) - Best performing model (90.90% accuracy)
- **facenet_final.pt** (111MB) - Final trained model

## 📁 Training Checkpoints (`training_checkpoints/`)
Contains 25 epoch checkpoints from the training process:
- facenet_epoch_1.pt through facenet_epoch_30.pt
- Useful for analysis, ablation studies, or resuming training
- Total size: ~2.8GB

## 📊 Model Performance
- **Best Model Accuracy**: 90.90% on test set
- **Training Dataset**: CASIA-WebFace (200 identities)
- **Architecture**: InceptionResNet-v1 (FaceNet)
- **Embedding Size**: 512 dimensions

## 🎯 Usage
- Use **facenet_best.pt** for production/evaluation
- Use **facenet_final.pt** for final experiments
- Training checkpoints available for research purposes

## 📋 File Structure
```
models/face/
├── facenet_best.pt          # Best model (recommended)
├── facenet_final.pt         # Final training result
├── training_checkpoints/    # All epoch checkpoints
│   ├── facenet_epoch_1.pt
│   ├── facenet_epoch_2.pt
│   ├── ...
│   └── facenet_epoch_30.pt
└── README.md               # This documentation
```

