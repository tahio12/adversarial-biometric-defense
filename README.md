# Adversarial Biometric Defense Research Project

This repository contains the complete research project on adversarial defense systems for biometric recognition, with a focus on face recognition systems.

## 🎯 Project Overview

This research project develops and evaluates novel defense mechanisms against adversarial attacks on biometric systems, specifically targeting face recognition. The main contribution is a hybrid defense system that achieves **88.1% F1 Score** across multiple attack families (AdvBiom, FGSM, and PGD).

## 📁 Repository Structure

```
YTR/
├── Final Year Project V2/           # Main project directory
│   └── Face_Defense/               # Core defense system implementation
│       ├── src/                    # Source code
│       │   ├── Defence/           # Defense algorithms
│       │   ├── adversarial_attacks/ # Attack implementations
│       │   ├── neural_network_models/ # Model architectures
│       │   └── data_preprocessing/ # Data processing utilities
│       ├── models/                # Trained models and checkpoints
│       ├── evaluation_results/    # Evaluation outputs
│       ├── scripts/              # Utility scripts
│       └── tests/                # Test suite
├── experiment_log.txt            # Experimental logs
├── Final_Year_Project.pdf        # Complete thesis document
└── README.md                     # This file
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)
- Conda or virtualenv

### Setup
```bash
# Clone the repository
git clone <your-repo-url>
cd YTR

# Navigate to main project
cd "Final Year Project V2/Face_Defense"

# Setup environment (macOS)
conda env create -f mac_environment.yml
conda activate face-defense

# Or for other systems
conda env create -f environment.yml
conda activate face-defense

# Quick test run
python run_experiments.py --quick-test
```

## 🎯 Key Features

### Defense System
- **Hybrid Architecture**: Combines triplet learning with consistency regularization
- **Real-time Performance**: 11ms inference time
- **Multi-attack Robustness**: Effective against AdvBiom, FGSM, and PGD attacks
- **High Accuracy**: 88.1% F1 Score across attack families

### Attack Implementations
- AdvBiom attacks
- FGSM (Fast Gradient Sign Method)
- PGD (Projected Gradient Descent)
- Custom transferability analysis

### Evaluation Framework
- Comprehensive metrics (ROC-AUC, PR-AUC, F1 Score)
- Cross-attack transferability testing
- Distance distribution analysis
- Confusion matrix visualization

## 📊 Results Summary

| Attack Type | F1 Score | Detection Rate | False Positive Rate |
|-------------|----------|----------------|-------------------|
| AdvBiom     | 88.5%    | 89.2%         | 12.1%            |
| FGSM        | 87.8%    | 88.7%         | 11.8%            |
| PGD         | 88.0%    | 88.9%         | 12.3%            |
| **Average** | **88.1%** | **88.9%**   | **12.1%**       |

## 🔬 Research Contributions

1. **Novel Hybrid Defense Architecture**: First implementation combining triplet learning with consistency regularization for biometric defense
2. **Comprehensive Evaluation**: Extensive testing across multiple attack families and transfer scenarios
3. **Real-world Applicability**: Optimized for deployment with sub-12ms inference times
4. **Open Source Implementation**: Complete, reproducible research codebase

## 📖 Documentation

- **Complete Thesis**: See `Final_Year_Project.pdf` for detailed research methodology and results
- **Technical Documentation**: Navigate to `Final Year Project V2/Face_Defense/README.md` for implementation details
- **Defense System Details**: See `Final Year Project V2/Face_Defense/src/Defence/README.md`

## 🛠️ Usage Examples

### Train Defense Model
```bash
cd "Final Year Project V2/Face_Defense"
python src/Defence/run_hybrid_defense.py --config config/defense_config.json
```

### Evaluate Against Attacks
```bash
python src/Defence/evaluate_hybrid_defense.py --model models/defence/best_model.pt
```

### Run Complete Experiment Pipeline
```bash
python run_experiments.py --reproduce-thesis
```

## 📈 Experimental Results

The `evaluation_results/` directory contains:
- ROC and PR curves
- Confusion matrices for each attack type
- Distance distribution plots
- Detailed metrics in JSON and CSV formats

## 🤝 Contributing

This is a research project completed as part of a Final Year Project. For questions or collaboration opportunities, please contact the author.

## 📄 License

This project is for academic and research purposes. Please cite appropriately if using any part of this work.

## 🙏 Acknowledgments

- Advanced Biometrics (AdvBiom) framework for baseline comparisons
- PyTorch and torchvision communities
- Face recognition model implementations from various open-source projects

---

**Note**: This repository contains the complete implementation of novel adversarial defense research. The main contribution is the hybrid defense system achieving state-of-the-art performance across multiple attack scenarios.
