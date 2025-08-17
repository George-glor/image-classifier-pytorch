import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

def get_resnet(num_classes=10, pretrained=False):
    """Load ResNet-18 and modify final layer."""
    if pretrained:
        weights = ResNet18_Weights.DEFAULT
    else:
        weights = None

    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model