import torch
import torch.nn as nn
import numpy as np

FLAT_DIM = 11 * 11 * 64
INPUT_CH = 64
INPUT_IMG_DIM = 11 

class ObservationDecoder(nn.Module):
    def __init__(self, encoding_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(encoding_dim, FLAT_DIM),
            nn.ReLU(),
            nn.Dropout(p = 0.3),
            nn.Unflatten(dim=2, unflattened_size=(INPUT_CH, INPUT_IMG_DIM, INPUT_IMG_DIM))
        )

        self.conv_transpose = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2, padding=0),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1,  kernel_size=2, stride=2, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x):
        fc_result = self.fc(x)
        if fc_result.ndim == 5:
            B, N, C, W, H = fc_result.shape
            fc_result = fc_result.reshape(B*N, C, W, H)
        return self.conv_transpose(fc_result)
    