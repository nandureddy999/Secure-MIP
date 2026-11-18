"""
ResNet50 Deep Residual Network for Pediatric Pneumonia Classification.
Implements:
- Pretrained ImageNet ResNet50 backbone.
- Flexible input channel adaptation (1-channel grayscale or 3-channel replicated).
- Regularized dual-layer binary classification head with Dropout.
- Fine-grained freeze strategies (linear_probe, layer4_and_fc, full_finetune).
- Feature extraction capability for downstream latent representation analysis.
"""

from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
import torchvision.models as models


class PneumoniaResNet50(nn.Module):
    """
    ResNet50 binary classification model for Normal vs. Pneumonia detection.
    """
    def __init__(
        self,
        pretrained: bool = True,
        num_classes: int = 2,
        dropout_rate: float = 0.3,
        freeze_strategy: str = "layer4_and_fc",
        in_channels: int = 3
    ):
        super().__init__()
        self.num_classes = num_classes
        self.freeze_strategy = freeze_strategy
        self.in_channels = in_channels

        # Load backbone
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        base_model = models.resnet50(weights=weights)

        # Handle 1-channel input if explicitly requested (otherwise replicates to 3 channels)
        if in_channels == 1:
            orig_conv = base_model.conv1
            self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            if pretrained:
                with torch.no_grad():
                    # Average across RGB channels to initialize single channel
                    self.conv1.weight.copy_(orig_conv.weight.mean(dim=1, keepdim=True))
        else:
            self.conv1 = base_model.conv1

        self.bn1 = base_model.bn1
        self.relu = base_model.relu
        self.maxpool = base_model.maxpool

        self.layer1 = base_model.layer1
        self.layer2 = base_model.layer2
        self.layer3 = base_model.layer3
        self.layer4 = base_model.layer4

        self.avgpool = base_model.avgpool
        num_features = base_model.fc.in_features  # 2048

        # Custom regularized classification head
        self.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.67),
            nn.Linear(512, num_classes)
        )

        self.apply_freeze_strategy(freeze_strategy)

    def apply_freeze_strategy(self, strategy: str):
        """Configure trainable parameters based on the selected freeze strategy."""
        self.freeze_strategy = strategy
        # Unfreeze all initially
        for param in self.parameters():
            param.requires_grad = True

        if strategy == "linear_probe":
            # Freeze entire backbone, only train classification head
            for m in [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4]:
                for param in m.parameters():
                    param.requires_grad = False
        elif strategy == "layer4_and_fc":
            # Freeze low/mid-level feature layers (conv1, layer1, layer2, layer3)
            for m in [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3]:
                for param in m.parameters():
                    param.requires_grad = False
            # layer4 and fc remain trainable
            for param in self.layer4.parameters():
                param.requires_grad = True
            for param in self.fc.parameters():
                param.requires_grad = True
        elif strategy == "full_finetune":
            for param in self.parameters():
                param.requires_grad = True
        else:
            raise ValueError(f"Unknown freeze strategy: {strategy}")

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 2048-dimensional pooled latent embeddings."""
        if self.in_channels == 3 and x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning unnormalized class logits.
        Args:
            x: Input tensor of shape (B, 1, H, W) or (B, 3, H, W)
        Returns:
            logits: Tensor of shape (B, num_classes)
        """
        features = self.extract_features(x)
        logits = self.fc(features)
        return logits

    def count_parameters(self) -> Dict[str, int]:
        """Return counts of total, trainable, and frozen parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "frozen_parameters": frozen
        }
