by Schroff et al. (2015).
This serves as a target model for adversarial attacks in the AdvBiom framework.
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
import numpy as np
from PIL import Image
from torchvision import transforms
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from src.helper_utilities.visualization_and_metrics import create_directory
MODEL_PATHS = {
    'final': '../facenet_final.pt',
    'best': '../facenet_best.pt'
}
DEFAULT_IMAGE_SIZE = 160
class BasicConv2d(nn.Module):
    Basic convolutional layer with batch normalization and ReLU activation.
    def __init__(self, in_channels, out_channels, **kwargs):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001)
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return F.relu(x, inplace=True)
class Block35(nn.Module):
    Inception-ResNet-v1 Block35 module (Inception mixed 5b)
    def __init__(self, scale=1.0):
        super(Block35, self).__init__()
        self.scale = scale
        self.branch0 = BasicConv2d(256, 32, kernel_size=1, stride=1)
        self.branch1 = nn.Sequential(
            BasicConv2d(256, 32, kernel_size=1, stride=1),
            BasicConv2d(32, 32, kernel_size=3, stride=1, padding=1)
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(256, 32, kernel_size=1, stride=1),
            BasicConv2d(32, 32, kernel_size=3, stride=1, padding=1),
            BasicConv2d(32, 32, kernel_size=3, stride=1, padding=1)
        )
        self.conv2d = nn.Conv2d(96, 256, kernel_size=1, stride=1)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        out = torch.cat((x0, x1, x2), 1)
        out = self.conv2d(out)
        out = out * self.scale + x
        out = self.relu(out)
        return out
class Block17(nn.Module):
    Inception-ResNet-v1 Block17 module (Inception mixed 6a)
    def __init__(self, scale=1.0):
        super(Block17, self).__init__()
        self.scale = scale
        self.branch0 = BasicConv2d(896, 128, kernel_size=1, stride=1)
        self.branch1 = nn.Sequential(
            BasicConv2d(896, 128, kernel_size=1, stride=1),
            BasicConv2d(128, 128, kernel_size=(1, 7), stride=1, padding=(0, 3)),
            BasicConv2d(128, 128, kernel_size=(7, 1), stride=1, padding=(3, 0))
        )
        self.conv2d = nn.Conv2d(256, 896, kernel_size=1, stride=1)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        out = torch.cat((x0, x1), 1)
        out = self.conv2d(out)
        out = out * self.scale + x
        out = self.relu(out)
        return out
class Block8(nn.Module):
    Inception-ResNet-v1 Block8 module (Inception mixed 7a)
    def __init__(self, scale=1.0, noReLU=False):
        super(Block8, self).__init__()
        self.scale = scale
        self.noReLU = noReLU
        self.branch0 = BasicConv2d(1792, 192, kernel_size=1, stride=1)
        self.branch1 = nn.Sequential(
            BasicConv2d(1792, 192, kernel_size=1, stride=1),
            BasicConv2d(192, 192, kernel_size=(1, 3), stride=1, padding=(0, 1)),
            BasicConv2d(192, 192, kernel_size=(3, 1), stride=1, padding=(1, 0))
        )
        self.conv2d = nn.Conv2d(384, 1792, kernel_size=1, stride=1)
        if not self.noReLU:
            self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        out = torch.cat((x0, x1), 1)
        out = self.conv2d(out)
        out = out * self.scale + x
        if not self.noReLU:
            out = self.relu(out)
        return out
class Mixed_6a(nn.Module):
    Reduction-A block for Inception-ResNet-v1
    def __init__(self):
        super(Mixed_6a, self).__init__()
        self.branch0 = BasicConv2d(256, 384, kernel_size=3, stride=2)
        self.branch1 = nn.Sequential(
            BasicConv2d(256, 192, kernel_size=1, stride=1),
            BasicConv2d(192, 192, kernel_size=3, stride=1, padding=1),
            BasicConv2d(192, 256, kernel_size=3, stride=2)
        )
        self.branch2 = nn.MaxPool2d(3, stride=2)
    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        out = torch.cat((x0, x1, x2), 1)
        return out
class Mixed_7a(nn.Module):
    Reduction-B block for Inception-ResNet-v1
    def __init__(self):
        super(Mixed_7a, self).__init__()
        self.branch0 = nn.Sequential(
            BasicConv2d(896, 256, kernel_size=1, stride=1),
            BasicConv2d(256, 384, kernel_size=3, stride=2)
        )
        self.branch1 = nn.Sequential(
            BasicConv2d(896, 256, kernel_size=1, stride=1),
            BasicConv2d(256, 256, kernel_size=3, stride=2)
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(896, 256, kernel_size=1, stride=1),
            BasicConv2d(256, 256, kernel_size=3, stride=1, padding=1),
            BasicConv2d(256, 256, kernel_size=3, stride=2)
        )
        self.branch3 = nn.MaxPool2d(3, stride=2)
    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        out = torch.cat((x0, x1, x2, x3), 1)
        return out
class InceptionResnetV1(nn.Module):
    Inception-ResNet-v1 model for FaceNet embeddings.
    Based on the paper:
    "FaceNet: A Unified Embedding for Face Recognition and Clustering" by
    Schroff et al. (2015)
    def __init__(self, pretrained=None, classify=False, num_classes=None, dropout_prob=0.6):
        Args:
            pretrained: str or None, if specified load pretrained weights ('final' or 'best')
            classify: bool, whether to output classification probabilities
            num_classes: int, number of output classes (only relevant if classify=True)
            dropout_prob: float, dropout probability for the final layer
        super(InceptionResnetV1, self).__init__()
        self.conv2d_1a = BasicConv2d(3, 32, kernel_size=3, stride=2)
        self.conv2d_2a = BasicConv2d(32, 32, kernel_size=3, stride=1)
        self.conv2d_2b = BasicConv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.maxpool_3a = nn.MaxPool2d(3, stride=2)
        self.conv2d_3b = BasicConv2d(64, 80, kernel_size=1, stride=1)
        self.conv2d_4a = BasicConv2d(80, 192, kernel_size=3, stride=1)
        self.conv2d_4b = BasicConv2d(192, 256, kernel_size=3, stride=2)
        self.repeat_1 = nn.Sequential(
            Block35(scale=0.17),
            Block35(scale=0.17),
            Block35(scale=0.17),
            Block35(scale=0.17),
            Block35(scale=0.17)
        )
        self.mixed_6a = Mixed_6a()
        self.repeat_2 = nn.Sequential(
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10),
            Block17(scale=0.10)
        )
        self.mixed_7a = Mixed_7a()
        self.repeat_3 = nn.Sequential(
            Block8(scale=0.20),
            Block8(scale=0.20),
            Block8(scale=0.20),
            Block8(scale=0.20),
            Block8(scale=0.20)
        )
        self.block8 = Block8(noReLU=True)
        self.avgpool_1a = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_prob)
        self.last_linear = nn.Linear(1792, 512, bias=False)
        self.last_bn = nn.BatchNorm1d(512, eps=0.001, momentum=0.1, affine=True)
        self.classify = classify
        if self.classify:
            self.logits = nn.Linear(512, num_classes)
        if pretrained is not None:
            self._load_pretrained(pretrained)
    def forward(self, x):
        Forward pass of the model.
        Args:
            x: torch.Tensor, input tensor of shape (batch_size, 3, height, width)
        Returns:
            torch.Tensor, face embeddings of shape (batch_size, 512)
            or class probabilities if classify=True
        x = self.conv2d_1a(x)
        x = self.conv2d_2a(x)
        x = self.conv2d_2b(x)
        x = self.maxpool_3a(x)
        x = self.conv2d_3b(x)
        x = self.conv2d_4a(x)
        x = self.conv2d_4b(x)
        x = self.repeat_1(x)
        x = self.mixed_6a(x)
        x = self.repeat_2(x)
        x = self.mixed_7a(x)
        x = self.repeat_3(x)
        x = self.block8(x)
        x = self.avgpool_1a(x)
        x = x.view(x.shape[0], -1)
        x = self.dropout(x)
        x = self.last_linear(x)
        x = self.last_bn(x)
        x = F.normalize(x, p=2, dim=1)
        if self.classify:
            x = self.logits(x)
        return x
    def _load_pretrained(self, name):
        if name is None:
            return
        if name not in MODEL_PATHS:
            raise ValueError(f'Invalid model name. Expected one of {list(MODEL_PATHS.keys())}')
        model_path = os.path.join(os.path.dirname(__file__), MODEL_PATHS[name])
        if not os.path.exists(model_path):
            raise FileNotFoundError(f'Model file not found: {model_path}')
        state_dict = torch.load(
            model_path,
            map_location=lambda storage, loc: storage
        )
        if 'logits.weight' in state_dict:
            del state_dict['logits.weight']
        if 'logits.bias' in state_dict:
            del state_dict['logits.bias']
        self.load_state_dict(state_dict)
        print(f'Loaded trained model: {name}')
class FaceNetWrapper:
    Wrapper class for FaceNet model with utility functions for face recognition.
    def __init__(self, pretrained='final', device=None):
        Initialize the FaceNet model.
        Args:
            pretrained: str, which model to use ('final' or 'best')
            device: torch.device or str, device to run the model on
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        print(f"Initializing FaceNet model on {self.device} with trained model: {pretrained}")
        self.model = InceptionResnetV1(pretrained=pretrained)
        self.model.eval()
        self.model.to(self.device)
        self.transform = transforms.Compose([
            transforms.Resize((DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    def extract_embedding(self, img, already_cropped=False):
        Extract embedding from an image.
        Args:
            img: PIL.Image or numpy array or torch.Tensor, input image
            already_cropped: bool, whether the image is already cropped and aligned
        Returns:
            numpy array, face embedding vector (512-dimensional)
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        if isinstance(img, Image.Image):
            if not already_cropped:
                img = img.convert('RGB')
            img = self.transform(img)
        if len(img.shape) == 3:
            img = img.unsqueeze(0)
        img = img.to(self.device)
        with torch.no_grad():
            embedding = self.model(img)
        return embedding.cpu().numpy()[0]
    def extract_embeddings_batch(self, img_list, already_cropped=False):
        Extract embeddings from a batch of images.
        Args:
            img_list: list of images (PIL.Image, numpy array, or torch.Tensor)
            already_cropped: bool, whether the images are already cropped and aligned
        Returns:
            numpy array, batch of face embeddings
        batch = []
        for img in img_list:
            if isinstance(img, np.ndarray):
                img = Image.fromarray(img)
            if isinstance(img, Image.Image):
                if not already_cropped:
                    img = img.convert('RGB')
                img = self.transform(img)
            batch.append(img)
        batch = torch.stack(batch).to(self.device)
        with torch.no_grad():
            embeddings = self.model(batch)
        return embeddings.cpu().numpy()
    def verify(self, img1, img2, threshold=0.7, already_cropped=False):
        Verify if two face images belong to the same person.
        Args:
            img1: First face image
            img2: Second face image
            threshold: Similarity threshold (cosine similarity)
            already_cropped: Whether the images are already cropped and aligned
        Returns:
            tuple (is_same_person, similarity_score)
        emb1 = self.extract_embedding(img1, already_cropped)
        emb2 = self.extract_embedding(img2, already_cropped)
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return similarity > threshold, similarity
    def get_model(self):
        Get the underlying PyTorch model.
        Returns:
            InceptionResnetV1 model
        return self.model
def load_facenet(pretrained='final', device=None):
    Utility function to load a trained FaceNet model.
    Args:
        pretrained: str, which model to use ('final' or 'best')
        device: torch.device or str, device to run the model on
    Returns:
        FaceNetWrapper instance
    return FaceNetWrapper(pretrained=pretrained, device=device)
if __name__ == "__main__":
    facenet = load_facenet()
    print(f"Model initialized on {facenet.device}")
    dummy_input = torch.randn(1, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
    dummy_input = dummy_input.to(facenet.device)
    with torch.no_grad():
        output = facenet.model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"FaceNet model is ready for use.")
