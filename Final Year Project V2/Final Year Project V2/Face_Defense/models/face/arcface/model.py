by Deng et al. (2019).
import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch.utils.model_zoo import load_url
from PIL import Image
from torchvision import transforms
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from src.helper_utilities.visualization_and_metrics import create_directory
DEFAULT_IMAGE_SIZE = 112
MODEL_URLS = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}
def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)
def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out
class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out
class ResNet(nn.Module):
    ResNet backbone architecture for ArcFace.
    def __init__(self, block, layers, zero_init_residual=False,
                 groups=1, width_per_group=64, replace_stride_with_dilation=None,
                 norm_layer=None):
        super(ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2])
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)
    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))
        return nn.Sequential(*layers)
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x
class ArcFaceHead(nn.Module):
    ArcFace loss head with additive angular margin.
    def __init__(self, in_features, out_features, s=64.0, m=0.5):
        super(ArcFaceHead, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m
    def forward(self, input, label=None):
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))
        if label is None:
            return cosine * self.s
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        if len(label.shape) == 1:
            one_hot = torch.zeros_like(cosine)
            one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        else:
            one_hot = label
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s
        return output
class ArcFaceModel(nn.Module):
    Complete ArcFace model with ResNet backbone and ArcFace head.
    def __init__(self, block, layers, embedding_size=512, num_classes=None, pretrained=False):
        super(ArcFaceModel, self).__init__()
        self.backbone = ResNet(block, layers)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        block_expansion = 4 if block == Bottleneck else 1
        self.fc = nn.Linear(512 * block_expansion, embedding_size)
        self.bn = nn.BatchNorm1d(embedding_size)
        self.num_classes = num_classes
        if num_classes is not None:
            self.head = ArcFaceHead(embedding_size, num_classes)
        if pretrained:
            self._load_pretrained_backbone(block, layers)
    def _load_pretrained_backbone(self, block, layers):
        if block == BasicBlock:
            if layers == [2, 2, 2, 2]:
                arch = 'resnet18'
            elif layers == [3, 4, 6, 3]:
                arch = 'resnet34'
            else:
                return
        elif block == Bottleneck:
            if layers == [3, 4, 6, 3]:
                arch = 'resnet50'
            elif layers == [3, 4, 23, 3]:
                arch = 'resnet101'
            elif layers == [3, 8, 36, 3]:
                arch = 'resnet152'
            else:
                return
        else:
            return
        state_dict = load_url(MODEL_URLS[arch], progress=True)
        for key in list(state_dict.keys()):
            if key.startswith('conv1') or key.startswith('fc'):
                del state_dict[key]
        self.backbone.load_state_dict(state_dict, strict=False)
        print(f"Loaded pretrained weights from {arch}")
    def forward(self, x, label=None):
        x = self.backbone(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = self.bn(x)
        x = F.normalize(x, p=2, dim=1)
        if label is not None and self.num_classes is not None:
            return self.head(x, label), x
        return x
    def extract_embedding(self, x):
        Extract normalized face embeddings without classification head.
        self.eval()
        with torch.no_grad():
            return self.forward(x)
class ArcFaceWrapper:
    Wrapper class for ArcFace model with utility functions for face recognition.
    def __init__(self, model_type='resnet50', embedding_size=512, pretrained=True, device=None):
        Initialize the ArcFace model.
        Args:
            model_type: str, which architecture to use ('resnet18', 'resnet34', 'resnet50', 'resnet101')
            embedding_size: int, size of the face embedding
            pretrained: bool, whether to load pretrained weights
            device: torch.device or str, device to run the model on
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        print(f"Initializing ArcFace model ({model_type}) on {self.device}")
        if model_type == 'resnet18':
            self.model = ArcFaceModel(BasicBlock, [2, 2, 2, 2], embedding_size, pretrained=pretrained)
        elif model_type == 'resnet34':
            self.model = ArcFaceModel(BasicBlock, [3, 4, 6, 3], embedding_size, pretrained=pretrained)
        elif model_type == 'resnet50':
            self.model = ArcFaceModel(Bottleneck, [3, 4, 6, 3], embedding_size, pretrained=pretrained)
        elif model_type == 'resnet101':
            self.model = ArcFaceModel(Bottleneck, [3, 4, 23, 3], embedding_size, pretrained=pretrained)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        self.model.to(self.device)
        self.model.eval()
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
            numpy array, face embedding vector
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
            embedding = self.model.extract_embedding(img)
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
            embeddings = self.model.extract_embedding(batch)
        return embeddings.cpu().numpy()
    def verify(self, img1, img2, threshold=0.4, already_cropped=False):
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
            ArcFaceModel instance
        return self.model
def load_arcface(model_type='resnet50', embedding_size=512, pretrained=True, device=None):
    Utility function to load a pretrained ArcFace model.
    Args:
        model_type: str, which architecture to use ('resnet18', 'resnet34', 'resnet50', 'resnet101')
        embedding_size: int, size of the face embedding
        pretrained: bool, whether to load pretrained weights
        device: torch.device or str, device to run the model on
    Returns:
        ArcFaceWrapper instance
    return ArcFaceWrapper(model_type, embedding_size, pretrained, device)
if __name__ == "__main__":
    arcface = load_arcface()
    print(f"Model initialized on {arcface.device}")
    dummy_input = torch.randn(1, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
    dummy_input = dummy_input.to(arcface.device)
    with torch.no_grad():
        output = arcface.model.extract_embedding(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output embedding shape: {output.shape}")
    print(f"ArcFace model is ready for use.")
