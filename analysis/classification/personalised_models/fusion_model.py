import torch
import torch.nn as nn


class FusionModel(nn.Module):
    """Fusion of CNN features and morphometric features; without a backbone only the morphometric branch is used."""

    def __init__(self, backbone, cnn_feature_dim, num_classes):
        super().__init__()
        self.backbone = backbone

        self.morphometric_branch = nn.Sequential(
            nn.LazyLinear(128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True)
        )

        self.classifier = nn.Sequential(
            nn.Linear(cnn_feature_dim + 64, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, image, morphometric):
        features = self.morphometric_branch(morphometric)
        if self.backbone is not None:
            features = torch.cat([self.backbone(image), features], dim=1)
        return self.classifier(features)
