"""CNN–Transformer encoder and downstream prediction heads."""
import torch
from torch import nn

class SensorEncoder(nn.Module):
    def __init__(self, n_sensors, d_model=64, nhead=4, layers=2, dropout=0.1, max_len=512):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_sensors, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        block = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4*d_model,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(block, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x shape: [batch, time, sensors]
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h = h + self.pos[:, :h.shape[1], :]
        return self.norm(self.transformer(h))

class MaskedReconstructionModel(nn.Module):
    def __init__(self, n_sensors, d_model=64):
        super().__init__()
        self.encoder = SensorEncoder(n_sensors, d_model=d_model)
        self.decoder = nn.Linear(d_model, n_sensors)
    def forward(self, x):
        return self.decoder(self.encoder(x))

class RULRegressor(nn.Module):
    def __init__(self, encoder, d_model=64):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Linear(d_model, d_model//2), nn.GELU(),
                                  nn.Dropout(.1), nn.Linear(d_model//2, 1))
    def forward(self, x):
        z = self.encoder(x)
        return self.head(z[:, -1]).squeeze(-1)
