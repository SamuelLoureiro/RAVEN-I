"""Multi-head visual perception models for RAVEN-I grayscale panels."""

import torch
import torch.nn as nn
from torchvision.models import resnet18

ATTR_CLASSES = {"type": 5, "size": 6, "color": 10}


def _conv_block(in_ch, out_ch):
    """Create a Conv-BN-ReLU-MaxPool downsampling block."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


def _build_simple_cnn():
    """Build a lightweight 4-block CNN returning a 1024-d spatial feature vector."""
    backbone = nn.Sequential(
        _conv_block(1, 32),
        _conv_block(32, 64),
        _conv_block(64, 128),
        _conv_block(128, 256),
        nn.AdaptiveAvgPool2d((2, 2)),
        nn.Flatten(),
    )
    return backbone, 256 * 2 * 2


def _build_resnet18():
    """Adapt torchvision ResNet-18 to accept 1-channel grayscale panels."""
    net = resnet18(weights=None)
    net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    feat_dim = net.fc.in_features
    net.fc = nn.Identity()
    return net, feat_dim


class PerceptionNet(nn.Module):
    """Shared visual backbone with one linear classification head per attribute."""

    def __init__(self, backbone="cnn", attrs=("type", "size", "color"), dropout=0.2):
        super().__init__()
        if backbone not in {"cnn", "resnet18"}:
            raise ValueError(f"Unsupported backbone: {backbone}")
        invalid = [a for a in attrs if a not in ATTR_CLASSES]
        if invalid:
            raise ValueError(f"Unsupported attributes: {invalid}")

        self.backbone_name = backbone
        self.attrs = tuple(attrs)
        if backbone == "cnn":
            self.backbone, feat_dim = _build_simple_cnn()
        else:
            self.backbone, feat_dim = _build_resnet18()

        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict(
            {f"{a}_head": nn.Linear(feat_dim, ATTR_CLASSES[a]) for a in self.attrs}
        )

    def forward(self, x):
        """Return dict of attribute logits {attr: Tensor(B, num_classes)}."""
        feats = self.drop(self.backbone(x))
        return {a: self.heads[f"{a}_head"](feats) for a in self.attrs}
