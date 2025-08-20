#!/usr/bin/env python3

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1
from PIL import Image
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
class FaceNetModel(nn.Module):
    """FaceNet model for face recognition using InceptionResnetV1 architecture.
    
    This class wraps the pre-trained InceptionResnetV1 model from facenet-pytorch
    and provides additional functionality for the AdvBiom project.
    """
    def __init__(
        self,
        pretrained: str = 'vggface2',
        embedding_size: int = 512,
        device: str = 'cpu'
    ):
        """Initialize the FaceNet model.
        
        Args:
            pretrained: Pre-trained model to use ('vggface2' or 'casia-webface')
            embedding_size: Size of the embedding vector
            device: Device to use ('cpu' or 'cuda')
        """
        super(FaceNetModel, self).__init__()
        self.model = InceptionResnetV1(pretrained=pretrained).to(device)
        layers_to_freeze = list(self.model.children())[:-5]
        for layer in layers_to_freeze:
            for param in layer.parameters():
                param.requires_grad = False
        self.model.eval()
        self.embedding_size = embedding_size
        self.device = device
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 160, 160)
            
        Returns:
            Embedding tensor of shape (batch_size, embedding_size)
        """
        embeddings = self.model(x)
        normalized_embeddings = F.normalize(embeddings, p=2, dim=1)
        return normalized_embeddings
    def compute_similarity(
        self,
        embedding1: torch.Tensor,
        embedding2: torch.Tensor
    ) -> torch.Tensor:
        """Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding tensor
            embedding2: Second embedding tensor
        Returns:
            Cosine similarity score
        """
        if embedding1.dim() == 1:
            embedding1 = embedding1.unsqueeze(0)
        if embedding2.dim() == 1:
            embedding2 = embedding2.unsqueeze(0)
        embedding1 = F.normalize(embedding1, p=2, dim=1)
        embedding2 = F.normalize(embedding2, p=2, dim=1)
        return F.cosine_similarity(embedding1, embedding2)
    def compute_distance(
        self,
        embedding1: torch.Tensor,
        embedding2: torch.Tensor,
        distance_metric: str = 'cosine'
    ) -> torch.Tensor:
        """Compute distance between two embeddings.
        
        Args:
            embedding1: First embedding tensor
            embedding2: Second embedding tensor
            distance_metric: Distance metric to use ('cosine', 'euclidean', or 'l2')
        Returns:
            Distance score (lower means more similar)
        """
        if distance_metric == 'cosine':
            similarity = self.compute_similarity(embedding1, embedding2)
            return 1.0 - similarity
        elif distance_metric in ['euclidean', 'l2']:
            if embedding1.dim() == 1:
                embedding1 = embedding1.unsqueeze(0)
            if embedding2.dim() == 1:
                embedding2 = embedding2.unsqueeze(0)
            embedding1 = F.normalize(embedding1, p=2, dim=1)
            embedding2 = F.normalize(embedding2, p=2, dim=1)
            return torch.norm(embedding1 - embedding2, p=2, dim=1)
        else:
            raise ValueError(f"Unsupported distance metric: {distance_metric}")
    def verify(
        self,
        embedding1: torch.Tensor,
        embedding2: torch.Tensor,
        threshold: float = 0.5,
        distance_metric: str = 'cosine'
    ) -> Tuple[bool, float]:
        """Verify if two face embeddings belong to the same person.
        
        Args:
            embedding1: First embedding tensor
            embedding2: Second embedding tensor
            threshold: Similarity threshold for verification
                       (for cosine: higher value = more similar, threshold typically 0.5-0.7
                        for euclidean: lower value = more similar, threshold typically 0.8-1.2)
            distance_metric: Distance metric to use ('cosine', 'euclidean', or 'l2')
        Returns:
            Tuple of (is_same_person, similarity_score)
        """
        if distance_metric == 'cosine':
            similarity = self.compute_similarity(embedding1, embedding2).item()
            return similarity > threshold, similarity
        else:
            distance = self.compute_distance(embedding1, embedding2, distance_metric).item()
            return distance < threshold, -distance
    def extract_embedding(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Extract face embedding from image tensor.
        
        Args:
            img_tensor: Image tensor of shape (batch_size, 3, 160, 160)
        Returns:
            Face embedding tensor
        """
        with torch.no_grad():
            embedding = self.forward(img_tensor)
        return embedding
    def save_model(self, path: str) -> None:
        """Save the model to a file.
        
        Args:
            path: Path to save the model
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
        }, path)
    def load_model(self, path: str) -> None:
        """Load the model from a file.
        
        Args:
            path: Path to load the model from
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
class FaceVerifier:
    """A class for verifying face identities using the FaceNet model.
    
    This class provides a higher-level interface for face verification.
    """
    def __init__(
        self,
        model: Optional[FaceNetModel] = None,
        threshold: float = 0.5,
        device: str = 'cpu',
        distance_metric: str = 'cosine'
    ):
        """Initialize the face verifier.
        
        Args:
            model: FaceNet model to use (if None, a new model will be created)
            threshold: Similarity threshold for verification
            device: Device to use ('cpu' or 'cuda')
            distance_metric: Distance metric to use ('cosine', 'euclidean', or 'l2')
        """
        self.device = device
        self.threshold = threshold
        self.distance_metric = distance_metric
        if model is None:
            self.model = FaceNetModel(device=device)
        else:
            self.model = model
    def verify_images(
        self,
        img1_tensor: torch.Tensor,
        img2_tensor: torch.Tensor
    ) -> Tuple[bool, float]:
        """Verify if two face images belong to the same person.
        
        Args:
            img1_tensor: First image tensor
            img2_tensor: Second image tensor
            
        Returns:
            Tuple of (is_same_person, similarity_score)
        """
        embedding1 = self.model.extract_embedding(img1_tensor)
        embedding2 = self.model.extract_embedding(img2_tensor)
        return self.model.verify(embedding1, embedding2, self.threshold, self.distance_metric)
    def compare_embedding_to_database(
        self,
        query_embedding: torch.Tensor,
        database_embeddings: List[torch.Tensor],
        return_scores: bool = False
    ) -> Union[int, Tuple[int, List[float]]]:
        """Compare a query embedding to a database of embeddings.
        
        Args:
            query_embedding: Query embedding tensor
            database_embeddings: List of database embedding tensors
            return_scores: Whether to return similarity scores
        Returns:
            Index of the best match or tuple of (index, scores)
        """
        scores = []
        for embedding in database_embeddings:
            if self.distance_metric == 'cosine':
                similarity = self.model.compute_similarity(query_embedding, embedding).item()
                scores.append(similarity)
            else:
                distance = self.model.compute_distance(query_embedding, embedding, self.distance_metric).item()
                scores.append(-distance)
        best_match = np.argmax(scores)
        if return_scores:
            return best_match, scores
        else:
            return best_match
