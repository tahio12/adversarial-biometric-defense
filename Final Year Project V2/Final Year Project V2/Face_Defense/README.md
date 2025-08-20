# Face Defense - Hybrid Adversarial Defense System

**Novel defense system for face recognition achieving 88.1% F1 score across multiple attack families.**

## 🚀 Quick Start

```bash
# Setup environment
conda env create -f environment.yml
conda activate face-defense

# Reproduce thesis results
python run_experiments.py --reproduce-thesis

# Quick test (10 minutes)
python run_experiments.py --quick-test
```

## 📖 Complete Documentation

**→ See [`README_SUBMISSION.md`](README_SUBMISSION.md) for comprehensive project documentation**

## 🎯 Key Results

- **88.1% F1 Score** across AdvBiom, FGSM, and PGD attacks
- **11ms inference time** - suitable for real-time deployment
- **Novel hybrid approach** combining triplet learning + consistency regularization

## 🔧 Core Components

- `src/Defence/hybrid_face_defense.py` - Main defense algorithm
- `src/Defence/run_hybrid_defense.py` - Training script  
- `src/Defence/evaluate_hybrid_defense.py` - Evaluation framework
- `run_experiments.py` - Complete experimental pipeline

---

**This is original research work implementing a novel adversarial defense system for face recognition.**
