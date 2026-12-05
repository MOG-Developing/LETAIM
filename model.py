import numpy as np
import torch
import torch.nn as nn


def _conv(i, o, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, stride=s, padding=p, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class TargetHeatmap(nn.Module):
    """Encode a square RGB crop, decode back to a 1/2-resolution heatmap.

    Input : (N, 3, 128, 128) float in [0, 1]
    Output: (N, 1, 64, 64)   sigmoid likelihood of the target per cell
    """

    def __init__(self, base=16):
        super().__init__()
        b = base
        self.enc = nn.Sequential(
            _conv(3, b, 2),
            _conv(b, b * 2, 2),
            _conv(b * 2, b * 4, 2),
            _conv(b * 4, b * 4, 2),
        )
        self.mid = _conv(b * 4, b * 4, 1)
        self.dec = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            _conv(b * 4, b * 2),
            nn.Upsample(scale_factor=2, mode="nearest"),
            _conv(b * 2, b),
            nn.Upsample(scale_factor=2, mode="nearest"),
            _conv(b, b),
        )
        self.head = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        d = self.dec(self.mid(self.enc(x)))
        return torch.sigmoid(self.head(d))


def gaussian_heatmap(cx, cy, size=64, sigma=2.0):
    """Ground-truth heatmap: Gaussian bump centered at (cx, cy) in grid coords."""
    ax = np.arange(size, dtype=np.float32)
    gx = np.exp(-((ax - cx) ** 2) / (2.0 * sigma ** 2))
    gy = np.exp(-((ax - cy) ** 2) / (2.0 * sigma ** 2))
    return np.outer(gy, gx).astype(np.float32)
