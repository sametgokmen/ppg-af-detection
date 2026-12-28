"""A small 1D CNN: it reads one row of numbers per window and estimates the probability of atrial fibrillation."""
import numpy as np
import torch
from torch import nn


class PulseCNN(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.seed = seed
        self.layers = nn.Sequential(
            nn.Conv1d(1, 16, 9, padding=4), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, 9, padding=4), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 32, 9, padding=4), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, x):
        return self.layers(x)[:, 0]

    def fit(self, x, y, steps=300):
        x = torch.tensor(x[:, None], dtype=torch.float32)
        normal, af = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        y = torch.tensor(y, dtype=torch.float32)

        rng = np.random.default_rng(self.seed)
        optimiser = torch.optim.AdamW(self.parameters(), lr=0.001, weight_decay=0.01)
        self.train()
        for _ in range(steps):
            batch = np.concatenate([rng.choice(normal, 32), rng.choice(af, 32)])
            loss = nn.functional.binary_cross_entropy_with_logits(self(x[batch]), y[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        return self

    def predict(self, x):
        """AF probability of every window."""
        self.eval()
        with torch.no_grad():
            return torch.sigmoid(self(torch.tensor(x[:, None], dtype=torch.float32))).numpy()
