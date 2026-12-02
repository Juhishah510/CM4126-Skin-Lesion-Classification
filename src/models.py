"""Model definitions for skin lesion classification.

Provides three entry points:
- ``BaselineCNN`` – a simple ConvNet built from scratch.
- ``get_vgg16`` – VGG‑16 pretrained on ImageNet with a new classifier head.
- ``get_resnet50`` – ResNet‑50 pretrained on ImageNet with a new classifier head.

All models return a ``torch.nn.Module`` ready to be moved to a device (CPU or GPU).
"""
import torch
import torch.nn as nn
import torchvision.models as models

class BaselineCNN(nn.Module):
    """A very small convnet suitable for quick CPU experiments.
    Input: 3×224×224 image.
    Output: logits for the number of classes (determined at runtime).
    """
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def get_vgg16(num_classes: int, pretrained: bool = True, freeze: bool = True):
    """Return a VGG‑16 model with a new classifier head.
    * ``pretrained`` – load ImageNet weights.
    * ``freeze`` – if True, keep convolutional layers frozen.
    """
    model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
    if freeze:
        for param in model.features.parameters():
            param.requires_grad = False
    # Replace the classifier (originally 4096‑4096‑1000)
    model.classifier[6] = nn.Linear(in_features=4096, out_features=num_classes)
    return model

def get_resnet18(num_classes: int, pretrained: bool = True, freeze: bool = True):
    """Return a ResNet-18 model with a new final fully-connected layer.
    * ``pretrained`` – load ImageNet weights.
    * ``freeze`` – if True, keep convolutional layers frozen.
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    if freeze:
        for param in model.parameters():
            param.requires_grad = False
    # Replace the final fully-connected layer (originally 512 -> 1000)
    model.fc = nn.Linear(in_features=512, out_features=num_classes)
    return model

def get_resnet50(num_classes: int, pretrained: bool = True, freeze: bool = True):
    """Return a ResNet‑50 model with a new final fully‑connected layer.
    * ``pretrained`` – load ImageNet weights.
    * ``freeze`` – if True, keep convolutional layers frozen.
    """
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    if freeze:
        for param in model.parameters():
            param.requires_grad = False
    # Replace the final fully‑connected layer (originally 2048→1000)
    model.fc = nn.Linear(in_features=2048, out_features=num_classes)
    return model

