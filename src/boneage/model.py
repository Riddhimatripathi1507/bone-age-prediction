"""ResNet-50 that looks at the X-ray and is also told the child's sex."""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50


class BoneAgeNet(nn.Module):
    """Image features (2048) and sex features (32) are joined, then turned into one number.

    use_sex=False gives the image-only version used to test whether sex helps.
    """

    def __init__(self, pretrained: bool = True, use_sex: bool = True, dropout: float = 0.3):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.use_sex = use_sex
        self.sex_branch = nn.Sequential(nn.Linear(1, 32), nn.ReLU()) if use_sex else None
        self.head = nn.Sequential(nn.Linear(features + (32 if use_sex else 0), 256), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, image: torch.Tensor, male: torch.Tensor) -> torch.Tensor:
        x = self.backbone(image)
        if self.use_sex:
            x = torch.cat([x, self.sex_branch(male.view(-1, 1).float())], dim=1)
        return self.head(x).squeeze(1)

    def parameter_groups(self, backbone_lr: float, head_lr: float, weight_decay: float) -> list[dict]:
        """Small steps for the pretrained part, larger steps for the new layers. No decay on norms or biases."""
        groups = {}
        for name, parameter in self.named_parameters():
            is_backbone, decay = name.startswith("backbone."), parameter.ndim > 1
            group = groups.setdefault((is_backbone, decay), {
                "params": [], "lr": backbone_lr if is_backbone else head_lr,
                "weight_decay": weight_decay if decay else 0.0})
            group["params"].append(parameter)
        return list(groups.values())
