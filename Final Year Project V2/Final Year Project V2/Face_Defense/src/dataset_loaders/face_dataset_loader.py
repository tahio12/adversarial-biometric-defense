#!/usr/bin/env python3

import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from facenet_pytorch import MTCNN
import numpy as np
from typing import Callable, Dict, List, Optional, Tuple, Union
class LFWDataset(Dataset):
    """Dataset class for the Labeled Faces in the Wild (LFW) dataset."""
    def __init__(
        self,
        root_dir: str,
        processed_dir: Optional[str] = None,
        transform: Optional[Callable] = None,
        face_detection: bool = True,
        mtcnn_device: str = 'cpu'
    ):
        """Initialize the LFW dataset.
        
        Args:
            root_dir: Root directory containing the LFW dataset
            processed_dir: Directory containing preprocessed images (if None, use raw images)
            transform: Transformation to apply to the images
            face_detection: Whether to use MTCNN for face detection/alignment
            mtcnn_device: Device to use for MTCNN ('cpu' or 'cuda')
        """
        self.root_dir = root_dir
        self.processed_dir = processed_dir
        self.transform = transform
        self.face_detection = face_detection
        if face_detection:
            self.mtcnn = MTCNN(
                image_size=160,
                margin=0,
                min_face_size=20,
                thresholds=[0.6, 0.7, 0.7],
                factor=0.709,
                post_process=True,
                device=mtcnn_device
            )
        else:
            self.mtcnn = None
        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((160, 160)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5]
                )
            ])
        self.image_paths, self.identities, self.labels = self._load_dataset()
        self.identity_to_idx = {identity: i for i, identity in enumerate(sorted(set(self.identities)))}
        self.idx_to_identity = {i: identity for identity, i in self.identity_to_idx.items()}
        self.class_indices = [self.identity_to_idx[identity] for identity in self.identities]
    def _load_dataset(self) -> Tuple[List[str], List[str], List[int]]:
        """Load the dataset image paths and labels.
        
        Returns:
            Tuple of (image_paths, identities, labels)
        """
        image_paths = []
        identities = []
        labels = []
        data_dir = self.processed_dir if self.processed_dir is not None else self.root_dir
        for person_dir in sorted(os.listdir(data_dir)):
            person_path = os.path.join(data_dir, person_dir)
            if not os.path.isdir(person_path):
                continue
            for img_name in sorted(os.listdir(person_path)):
                if img_name.endswith(('.jpg', '.png', '.jpeg')):
                    img_path = os.path.join(person_path, img_name)
                    image_paths.append(img_path)
                    identities.append(person_dir)
                    try:
                        label = int(img_name.split('_')[1].split('.')[0])
                    except (IndexError, ValueError):
                        label = len(labels)
                    labels.append(label)
        return image_paths, identities, labels
    def __len__(self) -> int:
        """Get the length of the dataset.
        
        Returns:
            Number of samples in the dataset
        """
        return len(self.image_paths)
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Dictionary containing image, identity, and class index
        """
        img_path = self.image_paths[idx]
        identity = self.identities[idx]
        class_idx = self.class_indices[idx]
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Warning: Could not load image {img_path}: {e}")
            img = Image.new('RGB', (160, 160), color='black')
        if self.face_detection and self.mtcnn is not None:
            try:
                face_tensor = self.mtcnn(img)
                if face_tensor is None:
                    if self.transform:
                        img_tensor = self.transform(img)
                    else:
                        img_tensor = transforms.ToTensor()(img)
                else:
                    img_tensor = face_tensor
            except Exception as e:
                print(f"Face detection failed for {img_path}: {e}")
                if self.transform:
                    img_tensor = self.transform(img)
                else:
                    img_tensor = transforms.ToTensor()(img)
        else:
            if self.transform:
                img_tensor = self.transform(img)
            else:
                img_tensor = transforms.ToTensor()(img)
        return {
            'image': img_tensor,
            'identity': identity,
            'class_idx': class_idx
        }
    def get_pairs(self, num_pairs: int = 1000) -> List[Tuple[int, int, int]]:
        """Generate pairs of images for verification task.
        
        Args:
            num_pairs: Number of pairs to generate
            
        Returns:
            List of (idx1, idx2, is_same) tuples
        """
        pairs = []
        identity_to_indices = {}
        for i, identity in enumerate(self.identities):
            if identity not in identity_to_indices:
                identity_to_indices[identity] = []
            identity_to_indices[identity].append(i)
        identities = list(identity_to_indices.keys())
        same_pairs = 0
        while same_pairs < num_pairs // 2:
            identity = np.random.choice(identities)
            indices = identity_to_indices[identity]
            if len(indices) < 2:
                continue
            idx1, idx2 = np.random.choice(indices, size=2, replace=False)
            pairs.append((idx1, idx2, 1))
            same_pairs += 1
        diff_pairs = 0
        while diff_pairs < num_pairs // 2:
            identity1, identity2 = np.random.choice(identities, size=2, replace=False)
            idx1 = np.random.choice(identity_to_indices[identity1])
            idx2 = np.random.choice(identity_to_indices[identity2])
            pairs.append((idx1, idx2, 0))
            diff_pairs += 1
        return pairs
class CASIAWebFaceDataset(Dataset):
    """Dataset class for the CASIA-WebFace dataset.
    
    This is the primary training dataset for face recognition models.
    """
    def __init__(
        self,
        root_dir: str,
        processed_dir: Optional[str] = None,
        transform: Optional[Callable] = None,
        face_detection: bool = True,
        mtcnn_device: str = 'cpu'
    ):
        """Initialize the CASIA-WebFace dataset.
        
        Args:
            root_dir: Root directory containing the CASIA-WebFace dataset
            processed_dir: Directory containing preprocessed images (if None, use raw images)
            transform: Transformation to apply to the images
            face_detection: Whether to use MTCNN for face detection/alignment
            mtcnn_device: Device to use for MTCNN ('cpu' or 'cuda')
        """
        self.root_dir = root_dir
        self.processed_dir = processed_dir
        self.transform = transform
        self.face_detection = face_detection
        if face_detection:
            self.mtcnn = MTCNN(
                image_size=160,
                margin=0,
                min_face_size=20,
                thresholds=[0.6, 0.7, 0.7],
                factor=0.709,
                post_process=True,
                device=mtcnn_device
            )
        else:
            self.mtcnn = None
        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((160, 160)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5]
                )
            ])
        self.image_paths, self.identities, self.labels = self._load_dataset()
        self.identity_to_idx = {identity: i for i, identity in enumerate(sorted(set(self.identities)))}
        self.idx_to_identity = {i: identity for identity, i in self.identity_to_idx.items()}
        self.class_indices = [self.identity_to_idx[identity] for identity in self.identities]
    def _load_dataset(self) -> Tuple[List[str], List[str], List[int]]:
        """Load the CASIA-WebFace dataset image paths and labels.
        
        Returns:
            Tuple of (image_paths, identities, labels)
        """
        image_paths = []
        identities = []
        labels = []
        data_dir = self.processed_dir if self.processed_dir is not None else self.root_dir
        for person_dir in sorted(os.listdir(data_dir)):
            person_path = os.path.join(data_dir, person_dir)
            if not os.path.isdir(person_path):
                continue
            for img_name in sorted(os.listdir(person_path)):
                if img_name.endswith(('.jpg', '.png', '.jpeg')):
                    img_path = os.path.join(person_path, img_name)
                    image_paths.append(img_path)
                    identities.append(person_dir)
                    labels.append(len(labels))
        return image_paths, identities, labels
    def __len__(self) -> int:
        """Get the length of the dataset.
        
        Returns:
            Number of samples in the dataset
        """
        return len(self.image_paths)
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Dictionary containing image, identity, and class index
        """
        img_path = self.image_paths[idx]
        identity = self.identities[idx]
        class_idx = self.class_indices[idx]
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Warning: Could not load image {img_path}: {e}")
            img = Image.new('RGB', (160, 160), color='black')
        if self.face_detection and self.mtcnn is not None:
            try:
                face_tensor = self.mtcnn(img)
                if face_tensor is None:
                    if self.transform:
                        img_tensor = self.transform(img)
                    else:
                        img_tensor = transforms.ToTensor()(img)
                else:
                    img_tensor = face_tensor
            except Exception as e:
                print(f"Face detection failed for {img_path}: {e}")
                if self.transform:
                    img_tensor = self.transform(img)
                else:
                    img_tensor = transforms.ToTensor()(img)
        else:
            if self.transform:
                img_tensor = self.transform(img)
            else:
                img_tensor = transforms.ToTensor()(img)
        return {
            'image': img_tensor,
            'identity': identity,
            'class_idx': class_idx
        }
    def get_pairs(self, num_pairs: int = 1000) -> List[Tuple[int, int, int]]:
        """Generate pairs of images for verification task.
        
        Args:
            num_pairs: Number of pairs to generate
            
        Returns:
            List of (idx1, idx2, is_same) tuples
        """
        pairs = []
        identity_to_indices = {}
        for i, identity in enumerate(self.identities):
            if identity not in identity_to_indices:
                identity_to_indices[identity] = []
            identity_to_indices[identity].append(i)
        identities = list(identity_to_indices.keys())
        same_pairs = 0
        while same_pairs < num_pairs // 2:
            identity = np.random.choice(identities)
            indices = identity_to_indices[identity]
            if len(indices) < 2:
                continue
            idx1, idx2 = np.random.choice(indices, size=2, replace=False)
            pairs.append((idx1, idx2, 1))
            same_pairs += 1
        diff_pairs = 0
        while diff_pairs < num_pairs // 2:
            identity1, identity2 = np.random.choice(identities, size=2, replace=False)
            idx1 = np.random.choice(identity_to_indices[identity1])
            idx2 = np.random.choice(identity_to_indices[identity2])
            pairs.append((idx1, idx2, 0))
            diff_pairs += 1
        return pairs
def get_lfw_dataloader(
    root_dir: str,
    processed_dir: Optional[str] = None,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    face_detection: bool = True,
    mtcnn_device: str = 'cpu'
) -> Tuple[DataLoader, LFWDataset]:
    """Get a DataLoader for the LFW dataset.
    
    Args:
        root_dir: Root directory containing the LFW dataset
        processed_dir: Directory containing preprocessed images
        batch_size: Batch size
        shuffle: Whether to shuffle the dataset
        num_workers: Number of workers for data loading
        face_detection: Whether to use MTCNN for face detection/alignment
        mtcnn_device: Device to use for MTCNN ('cpu' or 'cuda')
        
    Returns:
        Tuple of (dataloader, dataset)
    """
    dataset = LFWDataset(
        root_dir=root_dir,
        processed_dir=processed_dir,
        face_detection=face_detection,
        mtcnn_device=mtcnn_device
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )
    return dataloader, dataset
def get_casia_dataloader(
    root_dir: str,
    processed_dir: Optional[str] = None,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    face_detection: bool = True,
    mtcnn_device: str = 'cpu'
) -> Tuple[DataLoader, CASIAWebFaceDataset]:
    """Get a DataLoader for the CASIA-WebFace dataset.
    
    Args:
        root_dir: Root directory containing the CASIA-WebFace dataset
        processed_dir: Directory containing preprocessed images
        batch_size: Batch size
        shuffle: Whether to shuffle the dataset
        num_workers: Number of workers for data loading
        face_detection: Whether to use MTCNN for face detection/alignment
        mtcnn_device: Device to use for MTCNN ('cpu' or 'cuda')
        
    Returns:
        Tuple of (dataloader, dataset)
    """
    dataset = CASIAWebFaceDataset(
        root_dir=root_dir,
        processed_dir=processed_dir,
        face_detection=face_detection,
        mtcnn_device=mtcnn_device
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )
    return dataloader, dataset
