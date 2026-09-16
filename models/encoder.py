"""
ObservationEncoder
==================
Encodes a single (1, 84, 84) grayscale image into a fixed-dim feature vector.

Interface contract
------------------
  forward(x: Tensor[B, 1, H, W]) -> Tensor[B, encoding_dim]
"""

import torch
import torch.nn as nn


class ObservationEncoder(nn.Module):
    """
    Three-layer strided ConvNet followed by a fully-connected projection.

    Spatial sizes for 84×84 input (kernel=3, stride=2, padding=1):
        Layer 1: 84  → 42   (16 channels)
        Layer 2: 42  → 21   (32 channels)
        Layer 3: 21  → 11   (64 channels)
    Flat dim: 64 × 11 × 11 = 7744
    """

    _FLAT_DIM = 64 * 11 * 11  # 7744

    def __init__(self, encoding_dim: int = 128, dropout: float = 0.3):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(self._FLAT_DIM, encoding_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 1, 84, 84)  — float32 in [0, 1]
        returns (B, encoding_dim)
        """
        return self.fc(self.conv(x))
