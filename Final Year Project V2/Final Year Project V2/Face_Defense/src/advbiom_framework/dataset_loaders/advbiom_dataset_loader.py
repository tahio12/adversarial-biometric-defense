#!/usr/bin/env python3

from the AdvBiom paper, including MTCNN 5-point landmark detection, similarity
transformation alignment, 160×160 resize, and (pixel-127.5)/128 normalization.
import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
from typing import Callable, Dict, List, Optional, Tuple, Union
from collections import defaultdict
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.advbiom_framework.data_processing.advbiom_data_pipeline import AdvBiomPreprocessor, get_advbiom_transform
class AdvBiomCASIADataset(Dataset):
    CASIA-WebFace dataset with AdvBiom preprocessing pipeline.
    Implements the exact preprocessing used in the AdvBiom paper:
    - MTCNN face detection with 5 landmarks
    - Similarity transformation alignment
    - 160×160 resize
    - (pixel - 127.5) / 128 normalization
    def __init__(
        self,
        root_dir: str,
        preprocessed_dir: Optional[str] = None,
        use_preprocessed: bool = True,
        transform: Optional[Callable] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        Initialize CASIA dataset with AdvBiom preprocessing.
        Args:
            root_dir: Root directory of raw CASIA dataset
            preprocessed_dir: Directory containing AdvBiom preprocessed images
            use_preprocessed: Whether to use preprocessed images or process on-the-fly
            transform: Additional transforms (will be applied after AdvBiom preprocessing)
            device: Device for MTCNN processing
        self.root_dir = root_dir
        self.preprocessed_dir = preprocessed_dir
        self.use_preprocessed = use_preprocessed
        self.device = device
        if not use_preprocessed:
            self.preprocessor = AdvBiomPreprocessor(device=device)
        else:
            self.preprocessor = None
        if transform is None:
            if use_preprocessed:
                self.transform = get_advbiom_transform()
            else:
                self.transform = transforms.ToTensor()
        else:
            self.transform = transform
        self.image_paths, self.identities = self._load_dataset()
        unique_identities = sorted(set(self.identities))
        self.identity_to_idx = {identity: i for i, identity in enumerate(unique_identities)}
        self.idx_to_identity = {i: identity for identity, i in self.identity_to_idx.items()}
        self.class_indices = [self.identity_to_idx[identity] for identity in self.identities]
        print(f"CASIA dataset loaded: {len(self.image_paths)} images, {len(unique_identities)} identities")
    def _load_dataset(self) -> Tuple[List[str], List[str]]:
        image_paths = []
        identities = []
        data_dir = self.preprocessed_dir if (self.use_preprocessed and self.preprocessed_dir) else self.root_dir
        if not os.path.exists(data_dir):
            raise ValueError(f"Dataset directory not found: {data_dir}")
        for identity in sorted(os.listdir(data_dir)):
            identity_path = os.path.join(data_dir, identity)
            if not os.path.isdir(identity_path):
                continue
            for img_name in sorted(os.listdir(identity_path)):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(identity_path, img_name)
                    image_paths.append(img_path)
                    identities.append(identity)
        return image_paths, identities
    def __len__(self) -> int:
        return len(self.image_paths)
    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str, int]]:
        img_path = self.image_paths[idx]
        identity = self.identities[idx]
        class_idx = self.class_indices[idx]
        try:
            if self.use_preprocessed and self.preprocessed_dir:
                img = Image.open(img_path).convert('RGB')
                img_tensor = self.transform(img)
            else:
                img_tensor = self.preprocessor.process_single_image(img_path)
                if img_tensor is None:
                    img = Image.open(img_path).convert('RGB')
                    img_tensor = get_advbiom_transform()(img)
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            img_tensor = torch.zeros(3, 160, 160)
        return {
            'image': img_tensor,
            'identity': identity,
            'class_idx': class_idx,
            'path': img_path
        }
class AdvBiomLFWDataset(Dataset):
    LFW dataset with AdvBiom preprocessing pipeline.
    Filters to only include identities with at least 2 images as per AdvBiom paper.
    def __init__(
        self,
        root_dir: str,
        preprocessed_dir: Optional[str] = None,
        use_preprocessed: bool = True,
        min_images_per_identity: int = 2,
        transform: Optional[Callable] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        Initialize LFW dataset with AdvBiom preprocessing.
        Args:
            root_dir: Root directory of raw LFW dataset
            preprocessed_dir: Directory containing AdvBiom preprocessed images
            use_preprocessed: Whether to use preprocessed images
            min_images_per_identity: Minimum images per identity (AdvBiom uses 2)
            transform: Additional transforms
            device: Device for MTCNN processing
        self.root_dir = root_dir
        self.preprocessed_dir = preprocessed_dir
        self.use_preprocessed = use_preprocessed
        self.min_images_per_identity = min_images_per_identity
        self.device = device
        if not use_preprocessed:
            self.preprocessor = AdvBiomPreprocessor(device=device)
        else:
            self.preprocessor = None
        if transform is None:
            if use_preprocessed:
                self.transform = get_advbiom_transform()
            else:
                self.transform = transforms.ToTensor()
        else:
            self.transform = transform
        self.image_paths, self.identities = self._load_and_filter_dataset()
        unique_identities = sorted(set(self.identities))
        self.identity_to_idx = {identity: i for i, identity in enumerate(unique_identities)}
        self.idx_to_identity = {i: identity for identity, i in self.identity_to_idx.items()}
        self.class_indices = [self.identity_to_idx[identity] for identity in self.identities]
        print(f"LFW dataset loaded: {len(self.image_paths)} images, {len(unique_identities)} identities")
        print(f"(Filtered to identities with ≥{min_images_per_identity} images)")
    def _load_and_filter_dataset(self) -> Tuple[List[str], List[str]]:
        data_dir = self.preprocessed_dir if (self.use_preprocessed and self.preprocessed_dir) else self.root_dir
        if not os.path.exists(data_dir):
            raise ValueError(f"Dataset directory not found: {data_dir}")
        identity_counts = defaultdict(int)
        all_paths = defaultdict(list)
        for identity in os.listdir(data_dir):
            identity_path = os.path.join(data_dir, identity)
            if not os.path.isdir(identity_path):
                continue
            for img_name in os.listdir(identity_path):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(identity_path, img_name)
                    identity_counts[identity] += 1
                    all_paths[identity].append(img_path)
        image_paths = []
        identities = []
        for identity, count in identity_counts.items():
            if count >= self.min_images_per_identity:
                for img_path in sorted(all_paths[identity]):
                    image_paths.append(img_path)
                    identities.append(identity)
        return image_paths, identities
    def __len__(self) -> int:
        return len(self.image_paths)
    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str, int]]:
        img_path = self.image_paths[idx]
        identity = self.identities[idx]
        class_idx = self.class_indices[idx]
        try:
            if self.use_preprocessed and self.preprocessed_dir:
                img = Image.open(img_path).convert('RGB')
                img_tensor = self.transform(img)
            else:
                img_tensor = self.preprocessor.process_single_image(img_path)
                if img_tensor is None:
                    img = Image.open(img_path).convert('RGB')
                    img_tensor = get_advbiom_transform()(img)
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            img_tensor = torch.zeros(3, 160, 160)
        return {
            'image': img_tensor,
            'identity': identity,
            'class_idx': class_idx,
            'path': img_path
        }
    def get_verification_pairs(self, num_pairs: int = 1000) -> List[Tuple[int, int, int]]:
        Generate pairs for face verification task.
        Args:
            num_pairs: Number of pairs to generate
        Returns:
            List of (idx1, idx2, is_same) tuples
        pairs = []
        identity_to_indices = defaultdict(list)
        for i, identity in enumerate(self.identities):
            identity_to_indices[identity].append(i)
        identities = list(identity_to_indices.keys())
        for _ in range(num_pairs):
            if np.random.random() < 0.5:
                identity = np.random.choice(identities)
                indices = identity_to_indices[identity]
                if len(indices) >= 2:
                    idx1, idx2 = np.random.choice(indices, 2, replace=False)
                    pairs.append((idx1, idx2, 1))
            else:
                identity1, identity2 = np.random.choice(identities, 2, replace=False)
                idx1 = np.random.choice(identity_to_indices[identity1])
                idx2 = np.random.choice(identity_to_indices[identity2])
                pairs.append((idx1, idx2, 0))
        return pairs
def get_advbiom_casia_dataloader(
    root_dir: str,
    preprocessed_dir: Optional[str] = None,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    use_preprocessed: bool = True,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> Tuple[DataLoader, AdvBiomCASIADataset]:
    Get CASIA dataloader with AdvBiom preprocessing.
    Args:
        root_dir: Root directory of raw CASIA dataset
        preprocessed_dir: Directory containing preprocessed images
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        use_preprocessed: Whether to use preprocessed images
        device: Device for processing
    Returns:
        Tuple of (DataLoader, Dataset)
    dataset = AdvBiomCASIADataset(
        root_dir=root_dir,
        preprocessed_dir=preprocessed_dir,
        use_preprocessed=use_preprocessed,
        device=device
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    return dataloader, dataset
def get_advbiom_lfw_dataloader(
    root_dir: str,
    preprocessed_dir: Optional[str] = None,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 4,
    use_preprocessed: bool = True,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> Tuple[DataLoader, AdvBiomLFWDataset]:
    Get LFW dataloader with AdvBiom preprocessing.
    Args:
        root_dir: Root directory of raw LFW dataset
        preprocessed_dir: Directory containing preprocessed images
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        use_preprocessed: Whether to use preprocessed images
        device: Device for processing
    Returns:
        Tuple of (DataLoader, Dataset)
    dataset = AdvBiomLFWDataset(
        root_dir=root_dir,
        preprocessed_dir=preprocessed_dir,
        use_preprocessed=use_preprocessed,
        device=device
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    return dataloader, dataset
