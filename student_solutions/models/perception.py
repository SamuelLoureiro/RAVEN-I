import torch
import torch.nn as nn
from torchvision.models import resnet18

SCALAR_CLASSES = {"type": 5, "size": 6, "color": 10, "number": 9}
BINARY_CLASSES = {"position": 9, "uniform": 3}
ATTR_CLASSES = {**SCALAR_CLASSES, **BINARY_CLASSES}
ALL_ATTRS = ("type", "size", "color", "number", "position", "uniform")


def _conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


def _build_simple_cnn(pool_size=3):
    backbone = nn.Sequential(
        _conv_block(1, 32),
        _conv_block(32, 64),
        _conv_block(64, 128),
        _conv_block(128, 256),
        nn.AdaptiveAvgPool2d((pool_size, pool_size)),
        nn.Flatten(),
    )
    return backbone, 256 * pool_size * pool_size


def _build_resnet18(pool_size=3):
    net = resnet18(weights=None)
    net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    net.avgpool = nn.AdaptiveAvgPool2d((pool_size, pool_size))
    feat_dim = 512 * pool_size * pool_size
    net.fc = nn.Identity()
    return net, feat_dim


class PerceptionNet(nn.Module):
    def __init__(self, backbone="resnet18", attrs=ALL_ATTRS, num_components=2, pool_size=3, dropout=0.2):
        super().__init__()
        if backbone not in {"cnn", "resnet18"}:
            raise ValueError(f"Unsupported backbone: {backbone}")
        invalid = [a for a in attrs if a not in ATTR_CLASSES]
        if invalid:
            raise ValueError(f"Unsupported attributes: {invalid}")

        self.backbone_name = backbone
        self.attrs = tuple(attrs)
        self.num_components = num_components
        self.pool_size = pool_size

        if backbone == "cnn":
            self.backbone, feat_dim = _build_simple_cnn(pool_size)
        else:
            self.backbone, feat_dim = _build_resnet18(pool_size)

        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict(
            {f"{a}_head": nn.Linear(feat_dim, num_components * ATTR_CLASSES[a]) for a in self.attrs}
        )

    def forward(self, x):
        feats = self.drop(self.backbone(x))
        out = {}
        for a in self.attrs:
            y = self.heads[f"{a}_head"](feats)
            if self.num_components > 1:
                y = y.view(x.size(0), self.num_components, ATTR_CLASSES[a])
            out[a] = y
        return out
