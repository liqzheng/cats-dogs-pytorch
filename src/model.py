# src/model.py
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class CatDogCNN(nn.Module):
    """
    A simple custom CNN for cat vs dog binary classification.
    Input size is assumed to be 3 x 128 x 128.
    """
    def __init__(self):
        super().__init__()
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)

        # 128 -> 64 -> 32 -> 16  (three times MaxPool2d(2,2))
        # So the feature map size is 64 x 16 x 16
        self.fc1 = nn.Linear(64 * 16 * 16, 512)
        self.fc2 = nn.Linear(512, 1)  # binary classification (logit)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # [B, 16, 64, 64]
        x = self.pool(F.relu(self.conv2(x)))  # [B, 32, 32, 32]
        x = self.pool(F.relu(self.conv3(x)))  # [B, 64, 16, 16]
        x = x.view(x.size(0), -1)             # flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)                       # output logit, no sigmoid here
        return x


def get_resnet18_binary(pretrained: bool = True, freeze_backbone: bool = True):
    """
    Return a ResNet18 model for binary classification (output dimension = 1).
    """
    model = models.resnet18(pretrained=pretrained)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)

    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False

    return model
