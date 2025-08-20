#!/usr/bin/env python3

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision import transforms
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
LATENT_DIM = 128
DEFAULT_IMAGE_SIZE = 112
class ConvBlock(nn.Module):
    """Basic convolutional block with batch normalization and LeakyReLU activation."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                padding=1, use_bn=True, activation=True, use_dropout=False):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not use_bn)
        self.use_bn = use_bn
        if use_bn:
            self.bn = nn.BatchNorm2d(out_channels)
        self.activation = activation
        if activation:
            self.act = nn.LeakyReLU(0.2, inplace=True)
        self.use_dropout = use_dropout
        if use_dropout:
            self.dropout = nn.Dropout2d(0.5)
    def forward(self, x):
        x = self.conv(x)
        if self.use_bn:
            x = self.bn(x)
        if self.activation:
            x = self.act(x)
        if self.use_dropout:
            x = self.dropout(x)
        return x
class DownSamplingBlock(nn.Module):
    """Down-sampling block for the U-Net generator."""
    def __init__(self, in_channels, out_channels, use_bn=True):
        super(DownSamplingBlock, self).__init__()
        self.main = nn.Sequential(
            ConvBlock(in_channels, out_channels, kernel_size=4, stride=2, padding=1, use_bn=use_bn),
            ConvBlock(out_channels, out_channels, kernel_size=3, stride=1, padding=1, use_bn=use_bn)
        )
    def forward(self, x):
        return self.main(x)
class UpSamplingBlock(nn.Module):
    """Up-sampling block for the U-Net generator with skip connections."""
    def __init__(self, in_channels, out_channels, use_dropout=False):
        super(UpSamplingBlock, self).__init__()
        self.upconv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            ConvBlock(in_channels, out_channels, kernel_size=3, stride=1, padding=1, use_dropout=use_dropout)
        )
        self.conv = ConvBlock(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
    def forward(self, x, skip_x):
        x = self.upconv(x)
        if x.size() != skip_x.size():
            diffY = skip_x.size()[2] - x.size()[2]
            diffX = skip_x.size()[3] - x.size()[3]
            x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x, skip_x], dim=1)
        x = self.conv(x)
        return x
class AdversarialGenerator(nn.Module):
    """U-Net based generator for creating adversarial face perturbations."""
    def __init__(self, in_channels=3, base_channels=64, latent_dim=LATENT_DIM):
        super(AdversarialGenerator, self).__init__()
        self.latent_dim = latent_dim
        self.encoder1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.encoder2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels*2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels*2),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.encoder3 = nn.Sequential(
            nn.Conv2d(base_channels*2, base_channels*4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels*4),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.encoder4 = nn.Sequential(
            nn.Conv2d(base_channels*4, base_channels*8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels*8),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.encoder5 = nn.Sequential(
            nn.Conv2d(base_channels*8, base_channels*8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels*8),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels*8, base_channels*8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_channels*8),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.decoder5 = nn.Sequential(
            nn.ConvTranspose2d(base_channels*8, base_channels*8, kernel_size=4, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(base_channels*8),
            nn.ReLU(inplace=True)
        )
        self.decoder4 = nn.Sequential(
            nn.ConvTranspose2d(base_channels*16, base_channels*8, kernel_size=4, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(base_channels*8),
            nn.ReLU(inplace=True)
        )
        self.decoder3 = nn.Sequential(
            nn.ConvTranspose2d(base_channels*16, base_channels*4, kernel_size=4, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(base_channels*4),
            nn.ReLU(inplace=True)
        )
        self.decoder2 = nn.Sequential(
            nn.ConvTranspose2d(base_channels*8, base_channels*2, kernel_size=4, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(inplace=True)
        )
        self.decoder1 = nn.Sequential(
            nn.ConvTranspose2d(base_channels*4, base_channels, kernel_size=4, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        self.final_conv = nn.Conv2d(base_channels*2, in_channels, kernel_size=3, stride=1, padding=1)
    def forward(self, x, latent=None):
        print(f"Input size: {x.size()}")
        e1 = self.encoder1(x)
        print(f"e1 size: {e1.size()}")
        e2 = self.encoder2(e1)
        print(f"e2 size: {e2.size()}")
        e3 = self.encoder3(e2)
        print(f"e3 size: {e3.size()}")
        e4 = self.encoder4(e3)
        print(f"e4 size: {e4.size()}")
        e5 = self.encoder5(e4)
        print(f"e5 size: {e5.size()}")
        b = self.bottleneck(e5)
        print(f"b size: {b.size()}")
        d5 = self.decoder5(b)
        print(f"d5 size before crop: {d5.size()}")
        diff_h = d5.size(2) - e5.size(2)
        diff_w = d5.size(3) - e5.size(3)
        d5 = d5[:, :, diff_h//2:-(diff_h-diff_h//2), diff_w//2:-(diff_w-diff_w//2)]
        print(f"d5 size after crop: {d5.size()}, e5 size: {e5.size()}")
        d4 = self.decoder4(torch.cat([d5, e5], dim=1))
        print(f"d4 size before crop: {d4.size()}")
        diff_h = d4.size(2) - e4.size(2)
        diff_w = d4.size(3) - e4.size(3)
        if diff_h > 0 or diff_w > 0:
            d4 = d4[:, :, diff_h//2:-(diff_h-diff_h//2), diff_w//2:-(diff_w-diff_w//2)]
        print(f"d4 size after crop: {d4.size()}, e4 size: {e4.size()}")
        d3 = self.decoder3(torch.cat([d4, e4], dim=1))
        print(f"d3 size before crop: {d3.size()}")
        diff_h = d3.size(2) - e3.size(2)
        diff_w = d3.size(3) - e3.size(3)
        if diff_h > 0 or diff_w > 0:
            d3 = d3[:, :, diff_h//2:-(diff_h-diff_h//2), diff_w//2:-(diff_w-diff_w//2)]
        print(f"d3 size after crop: {d3.size()}, e3 size: {e3.size()}")
        d2 = self.decoder2(torch.cat([d3, e3], dim=1))
        print(f"d2 size before crop: {d2.size()}")
        diff_h = d2.size(2) - e2.size(2)
        diff_w = d2.size(3) - e2.size(3)
        if diff_h > 0 or diff_w > 0:
            d2 = d2[:, :, diff_h//2:-(diff_h-diff_h//2), diff_w//2:-(diff_w-diff_w//2)]
        print(f"d2 size after crop: {d2.size()}, e2 size: {e2.size()}")
        d1 = self.decoder1(torch.cat([d2, e2], dim=1))
        print(f"d1 size before crop: {d1.size()}")
        diff_h = d1.size(2) - e1.size(2)
        diff_w = d1.size(3) - e1.size(3)
        if diff_h > 0 or diff_w > 0:
            d1 = d1[:, :, diff_h//2:-(diff_h-diff_h//2), diff_w//2:-(diff_w-diff_w//2)]
        print(f"d1 size after crop: {d1.size()}, e1 size: {e1.size()}")
        features = torch.cat([d1, e1], dim=1)
        perturbation = torch.tanh(self.final_conv(features))
        print(f"Perturbation size before upsampling: {perturbation.size()}")
        perturbation = perturbation * 0.05
        perturbation = torch.nn.functional.interpolate(perturbation, size=x.shape[2:], mode='bilinear', align_corners=True)
        print(f"Perturbation size after upsampling: {perturbation.size()}")
        adv_img = torch.clamp(x + perturbation, -1, 1)
        print(f"Output size: {adv_img.size()}")
        return perturbation, adv_img
class Discriminator(nn.Module):
    """Discriminator for the adversarial face generator.
    
    This discriminator is used to distinguish between real face images and
    adversarial face images produced by the generator.
    """
    def __init__(self, in_channels=3, base_channels=64):
        super(Discriminator, self).__init__()
        self.conv_in = ConvBlock(in_channels, base_channels, kernel_size=4, stride=2, padding=1, use_bn=False)
        self.conv1 = ConvBlock(base_channels, base_channels*2, kernel_size=4, stride=2, padding=1)
        self.conv2 = ConvBlock(base_channels*2, base_channels*4, kernel_size=4, stride=2, padding=1)
        self.conv3 = ConvBlock(base_channels*4, base_channels*8, kernel_size=4, stride=2, padding=1)
        self.conv_out = nn.Conv2d(base_channels*8, 1, kernel_size=4, stride=1, padding=1)
    def forward(self, x):
        """Forward pass of the discriminator.
        
        Args:
            x: Input image tensor (real or adversarial)
        """
        Returns:
            Tensor with discrimination probabilities
        x = self.conv_in(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv_out(x)
        return x
def gram_matrix(features):
    """Compute the Gram matrix for style loss.
    
    Args:
        features: Feature maps from a layer, shape (batch, channels, height, width)
    """
    Returns:
        Gram matrix of the features
    b, c, h, w = features.size()
    features = features.view(b, c, h * w)
    gram = torch.bmm(features, features.transpose(1, 2))
    return gram.div(c * h * w)
class PerceptualLoss(nn.Module):
    """Perceptual loss for training the adversarial face generator.
    
    This loss combines:
    1. Feature reconstruction loss (content loss)
    """
    2. Style reconstruction loss (for natural appearance)
    3. Total variation loss (for smoothness)
    def __init__(self, feature_extractor, content_layers, style_layers,
                 content_weight=1.0, style_weight=1.0, tv_weight=0.3):
        super(PerceptualLoss, self).__init__()
        self.feature_extractor = feature_extractor
        self.feature_extractor.eval()
        self.content_layers = content_layers
        self.style_layers = style_layers
        self.content_weight = content_weight
        self.style_weight = style_weight
        self.tv_weight = tv_weight
        self.mse_loss = nn.MSELoss()
    def forward(self, adv_imgs, orig_imgs):
        """Compute the perceptual loss between adversarial and original images.
        
        Args:
            adv_imgs: Adversarial images
        """
            orig_imgs: Original images
        Returns:
            Total loss, content loss, style loss, and TV loss
        content_loss = 0.0
        style_loss = 0.0
        orig_features = self.extract_features(orig_imgs)
        adv_features = self.extract_features(adv_imgs)
        for layer in self.content_layers:
            content_loss += self.mse_loss(adv_features[layer], orig_features[layer])
        for layer in self.style_layers:
            orig_gram = gram_matrix(orig_features[layer])
            adv_gram = gram_matrix(adv_features[layer])
            style_loss += self.mse_loss(adv_gram, orig_gram)
        tv_loss = self.total_variation_loss(adv_imgs - orig_imgs)
        total_loss = (self.content_weight * content_loss +
                     self.style_weight * style_loss +
                     self.tv_weight * tv_loss)
        return total_loss, content_loss, style_loss, tv_loss
    def extract_features(self, x):
        """Extract features from the feature extractor.
        
        Args:
            x: Input images
        """
        Returns:
            Dictionary of feature maps
        features = {}
        with torch.no_grad():
            for name, module in self.feature_extractor._modules.items():
                x = module(x)
                if name in self.content_layers or name in self.style_layers:
                    features[name] = x
        return features
    def total_variation_loss(self, x):
        """Compute total variation loss for smoothness.
        
        Args:
            x: Input tensor
        """
        Returns:
            Total variation loss
        h_diff = x[:, :, 1:, :] - x[:, :, :-1, :]
        w_diff = x[:, :, :, 1:] - x[:, :, :, :-1]
        h_loss = torch.sum(h_diff ** 2)
        w_loss = torch.sum(w_diff ** 2)
        return (h_loss + w_loss) / x.numel()
def initialize_weights(model):
    """Initialize weights for the model using He initialization.
    
    Args:
        model: PyTorch model to initialize
    """
    for m in model.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d) or isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
def create_generator(pretrained_path=None, device=None):
    """Create an adversarial face generator.
    
    Args:
        pretrained_path: Path to pretrained weights (if available)
    """
        device: Device to run the model on
    Returns:
        Initialized generator model
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    generator = AdversarialGenerator().to(device)
    initialize_weights(generator)
    if pretrained_path is not None and os.path.exists(pretrained_path):
        state_dict = torch.load(pretrained_path, map_location=device)
        generator.load_state_dict(state_dict)
        print(f"Loaded pretrained generator from {pretrained_path}")
    return generator
def create_discriminator(pretrained_path=None, device=None):
    """Create a discriminator for the adversarial face generator.
    
    Args:
        pretrained_path: Path to pretrained weights (if available)
    """
        device: Device to run the model on
    Returns:
        Initialized discriminator model
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    discriminator = Discriminator().to(device)
    initialize_weights(discriminator)
    if pretrained_path is not None and os.path.exists(pretrained_path):
        state_dict = torch.load(pretrained_path, map_location=device)
        discriminator.load_state_dict(state_dict)
        print(f"Loaded pretrained discriminator from {pretrained_path}")
    return discriminator
if __name__ == "__main__":
    generator = create_generator()
    discriminator = create_discriminator()
    print(generator)
    print(discriminator)
    test_input = torch.randn(2, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
    test_latent = torch.randn(2, LATENT_DIM)
    perturbation, adv_img = generator(test_input, test_latent)
    d_output = discriminator(adv_img)
    print(f"Input shape: {test_input.shape}")
    print(f"Perturbation shape: {perturbation.shape}")
    print(f"Adversarial image shape: {adv_img.shape}")
    print(f"Discriminator output shape: {d_output.shape}")
