#!/usr/bin/env python3

from setuptools import setup, find_packages
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()
setup(
    name="advbiom",
    version="0.1.0",
    author="AdvBiom Team",
    author_email="advbiom@example.com",
    description="Replication of the AdvBiom framework for adversarial biometric attacks",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/advbiom/advbiom-replication",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Security :: Cryptography",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.22.0",
        "scipy>=1.8.0",
        "matplotlib>=3.5.0",
        "pandas>=1.4.0",
        "pillow>=9.0.0",
        "scikit-image>=0.19.0",
        "scikit-learn>=1.0.0",
        "tensorflow>=2.8.0",
        "torch>=1.11.0",
        "torchvision>=0.12.0",
        "opencv-python>=4.5.5",
        "mtcnn>=0.1.0",
        "facenet-pytorch>=2.5.0",
    ],
)
